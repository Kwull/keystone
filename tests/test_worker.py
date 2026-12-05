import asyncio
import shutil
import subprocess
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from keystone.config import Config
from keystone.history import HistoryStore
from keystone.history_query import HistoryQuery, query_history
from keystone.ram_tags import RamTagVocabulary
from keystone.vlm import VisionResult
from keystone.wildlife import WildlifeResult
from keystone.worker import MediaClip, WorkerService, export_lead_seconds

VECTOR = [1.0] + [0.0] * 767


@pytest.fixture
def worker(tmp_path):
    config = Config(state_dir=tmp_path)
    config.controller.host = "controller.local"
    config.vision.max_frames = 1
    service = WorkerService(
        config,
        SimpleNamespace(mac="abc"),
        SimpleNamespace(
            enabled=True,
            describe=AsyncMock(return_value=VisionResult(description="Motion in the yard.")),
        ),
        SimpleNamespace(
            embed_image_crops=AsyncMock(side_effect=lambda frame, boxes: [VECTOR for _ in boxes])
        ),
        RamTagVocabulary(),
        SimpleNamespace(notify=AsyncMock()),
        client_ssl_context=None,
        media_fingerprint="00" * 32,
    )
    service._post_ram_callback = AsyncMock()
    service._post_json_callback = AsyncMock()
    service._fetch_bytes = AsyncMock(return_value=b"media")
    service._extract_frame = AsyncMock(return_value=b"frame")
    return service


async def execute(worker, command, payload):
    await worker.submit({"command": command, "payload": payload})
    job = worker._queue.get_nowait()
    await worker._execute(job)


@pytest.mark.parametrize("video", [True, False])
async def test_segment_routes(worker, video):
    if video:
        target = ":7445/segment-video"
        payload = {
            "videoUrl": "/internal/aiprocessors/video/export?start=10000&format=ubv",
            "timestamp": 12500,
        }
    else:
        target = ":7445/segment-url"
        payload = {"imageUrl": "/internal/files/image"}
        worker.detector = SimpleNamespace(
            detect=AsyncMock(
                return_value=[
                    SimpleNamespace(object_type="person", box_norm=(0.1, 0.2, 0.4, 0.9)),
                    SimpleNamespace(object_type="animal", box_norm=(0.5, 0.6, 0.7, 0.8)),
                ]
            )
        )
    await execute(
        worker, "RequestAI", {"targetUri": target, "resUrl": "/result", "payload": payload}
    )
    url, data = worker._post_json_callback.await_args.args
    assert url.endswith("/result")
    person = data["results"][0]
    assert person["embedding"] == VECTOR and person["reidEmbedding"] == [50.0] + [0.0] * 1023
    assert person["reidModel"] == "keystone-clip-reid-v1" and person["objectType"] == "person"
    if video:
        worker._extract_frame.assert_awaited_once_with(b"media", 2.5)
        assert "format=mp4" in worker._fetch_bytes.await_args.args[0]
        assert person["bbox"] == [0, 0, 1, 1]
    else:
        worker._extract_frame.assert_not_awaited()
        assert person["bbox"] == [0.1, 0.2, 0.4, 0.9]
        assert person["contour"] == [[0.1, 0.2], [0.4, 0.2], [0.4, 0.9], [0.1, 0.9]]
        assert "reidEmbedding" not in data["results"][1]


EXPORT_START = 1_700_000_010_000
EXPORT_URL = (
    "/internal/aiprocessors/video/export"
    f"?camera=cam&start={EXPORT_START}&end={EXPORT_START + 15_000}&format=ubv"
)


@pytest.fixture
def seeks(monkeypatch):
    """Stand in for ffmpeg and record where each frame extraction seeks to."""
    seen = []

    async def fake_ffmpeg(*args, **_kwargs):
        seen.append(args[args.index("-ss") + 1])
        Path(args[-1]).write_bytes(b"frame")
        return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

    monkeypatch.setattr("keystone.worker.asyncio.create_subprocess_exec", fake_ffmpeg)
    return seen


@pytest.mark.parametrize(
    ("first_frame", "lead"),
    [
        (str(EXPORT_START - 3656), 3.656),  # the keyframe before the requested start
        (str(EXPORT_START), 0.0),
        (str(EXPORT_START + 3000), -3.0),  # the recording itself begins after the start
        (None, 0.0),
        ("soon", 0.0),
        (str(EXPORT_START + 15_000), 0.0),  # not inside the requested window
        (str(EXPORT_START // 1000), 0.0),  # a clock in seconds
    ],
)
def test_export_lead_seconds(first_frame, lead):
    headers = {} if first_frame is None else {"x-start-timestamp": first_frame}
    assert export_lead_seconds(EXPORT_URL, headers) == pytest.approx(lead)
    assert export_lead_seconds("/internal/files/image", headers) == 0.0


async def test_only_video_exports_carry_a_lead(worker):
    del worker._fetch_bytes
    worker._fetch_media = AsyncMock(
        return_value=(b"data", {"x-start-timestamp": str(EXPORT_START - 4000)})
    )
    clip = await worker._fetch_bytes(f"https://controller.local{EXPORT_URL}")
    assert clip == b"data" and clip.lead_s == 4.0
    assert type(await worker._fetch_bytes("https://controller.local/internal/files/image")) is bytes


async def test_extract_frame_seeks_from_the_clips_first_frame(worker, seeks):
    del worker._extract_frame
    late = MediaClip(b"mp4")
    late.lead_s = -3.0
    await worker._extract_frame(late, 2.0)  # before the first frame: the nearest one there is
    await worker._extract_frame(late, 4.5)
    await worker._extract_frame(b"mp4", 2.0)
    assert seeks == ["0.000", "1.500", "2.000"]


async def test_recognize_decodes_key_moments_at_their_real_time(worker, seeks):
    del worker._fetch_bytes, worker._extract_frame
    worker._fetch_media = AsyncMock(
        return_value=(b"mp4", {"x-start-timestamp": str(EXPORT_START - 4000)})
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": EXPORT_URL,
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt",
            "start": EXPORT_START,
            "end": EXPORT_START + 15_000,
            "keyMoments": [EXPORT_START + 3000],
        },
    )
    # 3 s into the event is 7 s into a clip that starts 4 s early.
    assert seeks == ["7.000"]


async def test_recognize_person_and_wildlife(worker):
    worker.wildlife.classify = AsyncMock(return_value=WildlifeResult("hawk", 0.35, True, ("bird",)))
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": [
                        {"trackerId": i, "coord": [500 * i, 0, 400, 400], "objectType": kind}
                        for i, kind in enumerate(("person", "animal"))
                    ],
                }
            ],
        },
    )
    worker.wildlife.classify.assert_awaited_once_with(VECTOR)
    assert "hawk (predator)" in worker.vision.describe.await_args.kwargs["hint"]
    payload = worker._post_ram_callback.await_args.args[1]
    person, animal = payload["thumbnailTags"]
    assert person["reidEmbed"] == [50.0] + [0.0] * 1023
    assert "reidEmbed" not in animal
    assert "bird" in {t["tag"] for t in animal["tags"]}
    assert "bird" not in {t["tag"] for t in person["tags"]}
    assert "bird" in {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    assert "hawk" in payload["description"]
    assert worker.recent_activity[0]["wildlife"] == [{"species": "hawk", "isPredator": True}]


async def test_empty_detection_posts_empty_results(worker):
    worker.detector = SimpleNamespace(detect=AsyncMock(return_value=[]))
    await execute(
        worker,
        "RequestAI",
        {
            "targetUri": ":7445/segment-url",
            "resUrl": "/segments",
            "payload": {"imageUrl": "/image"},
        },
    )
    worker.embedder.embed_image_crops.assert_not_awaited()
    assert worker._post_json_callback.await_args.args[1] == {"results": []}


@pytest.mark.parametrize("use_roi", [True, False])
# With vision off there is no VLM caption to localize, so vision.language must not drop the suffix.
@pytest.mark.parametrize("language", ["", "French"])
async def test_animal_without_indexed_animal_thumbnail(worker, use_roi, language):
    worker.wildlife.classify = AsyncMock(return_value=WildlifeResult("deer", 0.4, False, ("deer",)))
    worker.vision.enabled = False
    worker.config.vision.language = language
    body = {
        "ramType": "video",
        "reqUrl": "/export",
        "camera": "cam",
        "event": "evt",
        "start": 1000,
        "end": 5000,
        "keyMoments": [3000],
        "smartDetectTypes": ["animal"],
        "thumbnailMeta": [
            {"ts": 3000, "roi": {"objectType": "person", "trackerId": 1, "coord": [0, 0, 400, 400]}}
        ],
    }
    if use_roi:
        body["roiMeta"] = [
            {
                "ts": 3200,
                "roi": {"objectType": "animal", "trackerId": 2, "coord": [600, 0, 400, 400]},
            }
        ]
    await execute(worker, "recognizeKeyFrames", body)
    worker.wildlife.classify.assert_awaited_once_with(VECTOR)
    payload = worker._post_ram_callback.await_args.args[1]
    assert "deer" in payload["description"]
    assert "deer" not in {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_vlm_species_overrides_contradicting_clip_wildlife(worker):
    """Regression: CLIP guessing bobcat must not override a VLM caption identifying a deer."""
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("bobcat", 0.29, True, ("animal",), runner_up="deer", margin=0.025)
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Deer stands still on right side of driveway.",
            tags=["deer", "driveway", "stand"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-deer",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [620, 220, 120, 160], "objectType": "animal"},
                }
            ],
        },
    )
    assert "verify visually" in worker.vision.describe.await_args.kwargs["hint"]
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Deer stands still on right side of driveway."
    assert "bobcat" not in payload["description"].lower()
    scene_tags = {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    thumb_tags = {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
    assert "deer" in scene_tags
    assert "deer" in thumb_tags
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_vlm_species_prevents_conflicting_clip_ram_tags(worker):
    """CLIP misclassifying a deer as coyote must not leak a coyote tag into scene or thumbnail tags."""
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("coyote", 0.30, True, ("coyote",))
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Person watches a deer on the driveway.",
            tags=["person", "deer", "driveway"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-mixed",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": [
                        {"trackerId": 0, "coord": [0, 0, 300, 400], "objectType": "person"},
                        {"trackerId": 1, "coord": [500, 0, 300, 400], "objectType": "animal"},
                    ],
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Person watches a deer on the driveway."
    scene_tags = {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    person, animal = payload["thumbnailTags"]
    assert "coyote" not in scene_tags
    assert "coyote" not in {t["tag"] for t in animal["tags"]}
    assert "deer" in {t["tag"] for t in animal["tags"]}
    assert "deer" not in {t["tag"] for t in person["tags"]}
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_plural_vlm_species_does_not_append_redundant_detected_animal(worker):
    worker.wildlife.classify = AsyncMock(return_value=WildlifeResult("dog", 0.34, False, ("dog",)))
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Two dogs walk past the driveway.",
            tags=["dog", "driveway"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-dogs",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [500, 0, 300, 300], "objectType": "animal"},
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Two dogs walk past the driveway."
    assert worker.recent_activity[0]["wildlife"] == [{"species": "dog", "isPredator": False}]


async def test_empty_vlm_scene_discards_clip_wildlife_false_positive(worker):
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("raccoon", 0.30, True, ("raccoon",))
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="No vehicles, people, or animals detected in frames.",
            tags=["driveway", "animal"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-empty",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [500, 0, 300, 300], "objectType": "animal"},
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "No vehicles, people, or animals detected in frames."
    assert "raccoon" not in {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    assert "wildlife" not in worker.recent_activity[0]


@pytest.mark.parametrize("subjects,expected_person", [([], False), (None, True), (["person"], True)])
async def test_person_thumbnail_tag_respects_explicit_empty_scene(worker, subjects, expected_person):
    worker.vision.describe.return_value = VisionResult(
        description="No person visible in the yard." if subjects == [] else "View of the yard.",
        subjects=subjects,
    )
    await execute(worker, "recognizeKeyFrames", {
        "ramType": "video", "reqUrl": "/export", "resUrl": "/result", "camera": "cam",
        "event": "evt", "start": 1000, "end": 5000, "keyMoments": [3000],
        "thumbnailMeta": [{"ts": 3000, "roi": {
            "trackerId": 1, "coord": [300, 300, 300, 400], "objectType": "person",
        }}],
    })
    payload = worker._post_ram_callback.await_args.args[1]
    scene_tags = {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    assert "yard" in scene_tags
    assert "person" not in scene_tags
    thumbnail = payload["thumbnailTags"][0]
    assert ("person" in {t["tag"] for t in thumbnail["tags"]}) == expected_person
    assert thumbnail["imgEmbed"] == VECTOR


async def test_tiny_animal_crop_skips_clip_wildlife_classification(worker):
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("bobcat", 0.29, True, ("animal",))
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-tiny",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [500, 200, 20, 20], "objectType": "animal"},
                }
            ],
        },
    )
    worker.wildlife.classify.assert_not_awaited()
    payload = worker._post_ram_callback.await_args.args[1]
    assert "bobcat" not in payload["description"].lower()


async def test_multi_frame_same_tracker_consolidates_before_vlm_hint(worker):
    worker.wildlife.classify = AsyncMock(
        side_effect=[
            WildlifeResult("deer", 0.31, False, ("deer",)),
            WildlifeResult("deer", 0.29, False, ("deer",)),
            WildlifeResult("bobcat", 0.27, True, ("animal",)),
        ]
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(description="An animal stands on the driveway.", tags=["animal"])
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-track",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": ts,
                    "roi": {"trackerId": 9, "coord": [500, 100, 200, 200], "objectType": "animal"},
                }
                for ts in (1500, 2500, 3500)
            ],
        },
    )
    hint = worker.vision.describe.await_args.kwargs["hint"]
    assert "deer (non-predator)" in hint
    assert "bobcat" not in hint
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "An animal stands on the driveway. Detected animal: deer."
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_structured_vlm_subjects_and_vehicle_interaction_drive_worker_logic(worker):
    from keystone.worker import (
        _description_mentions_class,
        _is_empty_description,
        _is_plausible_vehicle_person_link,
    )

    # Structured subjects=[] marks quiet non-standard captions empty without regex matching.
    assert _is_empty_description("Quiet driveway at night.", subjects=[]) is True
    assert _is_empty_description("Quiet driveway at night.", subjects=["animal"]) is False

    # Multi-subject scenes still require the caption/tags to mention a class before storing it.
    assert (
        _description_mentions_class(
            "White Tesla sedan exits the driveway.",
            ["white", "tesla", "sedan"],
            None,
            "person",
            subjects=["vehicle", "person"],
        )
        is False
    )
    assert (
        _description_mentions_class(
            "White Tesla sedan exits the driveway.",
            ["white", "tesla", "sedan"],
            None,
            "vehicle",
            subjects=["vehicle", "person"],
        )
        is True
    )
    # Fallback vocabulary preserves vehicle types and plural animals without subjects.
    assert _description_mentions_class("Red coupe exits.", [], None, "vehicle") is True
    assert _description_mentions_class("Blue hatchback parks.", [], None, "vehicle") is True
    assert _description_mentions_class("Two foxes walk alongside a man.", [], None, "animal") is True
    assert _description_mentions_class("Raccoons near the porch.", [], None, "animal") is True

    # Structured vehicle_interaction overrides prose verb matching; fallback uses whole tokens.
    assert (
        _is_plausible_vehicle_person_link(
            "Person climbs out of the parked SUV.",
            face_inside_vehicle=False,
            vehicle_interaction="occupant",
        )
        is True
    )
    assert (
        _is_plausible_vehicle_person_link(
            "Person walks past the driver side of the car.",
            face_inside_vehicle=False,
            vehicle_interaction="passing",
        )
        is False
    )
    assert (
        _is_plausible_vehicle_person_link(
            "A person stands on the doorstep in front of a parked car.",
            face_inside_vehicle=False,
        )
        is False
    )

    # Structured animals=["deer"] overrides CLIP bobcat, appends deer to generic prose, and tags thumbnail.
    worker.wildlife.classify = AsyncMock(return_value=None)
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Animal stands still near the right edge of the driveway.",
            tags=["driveway"],
            subjects=["animal"],
            animals=["deer"],
            vehicle_interaction="none",
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-structured",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [600, 200, 150, 180], "objectType": "animal"},
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == (
        "Animal stands still near the right edge of the driveway. Detected animal: deer."
    )
    assert "deer" in {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]
    # Cross-camera sighting also carries the reconciled species for downstream cameras.
    assert "Detected animal: deer." in worker._recent_sightings[-1].description

    # describeImage path also consumes structured animals into description, tags, and sightings.
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="An animal crosses the driveway.",
            tags=["driveway"],
            subjects=["animal"],
            animals=["deer"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "image",
            "reqUrl": "/snapshot.jpg",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-desc-img",
            "start": 6000,
            "end": 6000,
            "keyMoment": 6000,
        },
    )
    desc_payload = worker._post_ram_callback.await_args.args[1]
    assert desc_payload["description"] == "An animal crosses the driveway. Detected animal: deer."
    assert "deer" in {t["tag"] for t in desc_payload["keyMomentsTags"][0]["tags"]}
    assert "Detected animal: deer." in worker._recent_sightings[-1].description


def test_localized_mixed_class_sightings_use_structured_subjects(worker):
    worker.config.vision.language = "French"
    worker._record_sightings(
        camera_id="cam",
        start_ms=1000,
        end_ms=5000,
        description="Une personne marche près d'une voiture brune.",
        queries=[("person", VECTOR), ("vehicle", VECTOR), ("animal", VECTOR)],
        tags=["driveway"],
        attributes={"vehicle_color": "brown"},
        subjects=["person", "vehicle"],
    )

    assert {s.object_class for s in worker._recent_sightings} == {"person", "vehicle"}
    assert all(s.event_classes == {"person", "vehicle"} for s in worker._recent_sightings)


def test_localized_sightings_without_subjects_ignore_prose_class_words(worker):
    worker.config.vision.language = "French"
    worker._record_sightings(
        camera_id="cam",
        start_ms=1000,
        end_ms=5000,
        # French "car" means "because"; it must not mark the caption as a vehicle sighting.
        description="Une femme marche vers la porte car il pleut.",
        queries=[("person", VECTOR), ("vehicle", VECTOR)],
        tags=["person"],
        attributes={"clothing": "red coat"},
    )

    assert {s.object_class for s in worker._recent_sightings} == {"person"}


@pytest.mark.parametrize("ram_type", ["video", "image"])
async def test_localized_description_uses_structured_ram_tags(worker, ram_type):
    worker.config.vision.language = "  French "
    worker.wildlife.classify = AsyncMock(return_value=None)
    description = "Un cerf longe une voiture brune car la voie est fermée pour travaux."
    worker.vision.describe.return_value = VisionResult(
        description=description,
        tags=["driveway"],
        attributes={"vehicle_color": "brown"},
        subjects=["animal", "vehicle"],
        animals=["deer"],
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": ram_type,
            "reqUrl": "/media",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [600, 200, 150, 180], "objectType": "animal"},
                }
            ],
        },
    )

    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == description
    scene_tags = {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    assert {"driveway", "brown", "deer"} <= scene_tags
    assert {"car", "pour"}.isdisjoint(scene_tags)
    if ram_type == "video":
        thumbnail_tags = {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
        assert {"driveway", "deer"} <= thumbnail_tags
        assert {"car", "pour"}.isdisjoint(thumbnail_tags)


@asynccontextmanager
async def running(worker):
    await worker.start()
    try:
        yield
    finally:
        await worker.stop()


def caption_request(event, ram_type="video"):
    return {
        "command": "recognizeKeyFrames",
        "payload": {
            "event": event,
            "camera": f"cam-{event}",
            "ramType": ram_type,
            "reqUrl": "/export",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [{
                "ts": 3000,
                "roi": {"trackerId": 1, "coord": [200, 100, 300, 400], "objectType": "person"},
            }],
        },
    }


@pytest.fixture
async def worker_clock(monkeypatch):
    # Advance admission and asyncio's timeout clock together, keeping real I/O responsive.
    loop = asyncio.get_running_loop()
    real_time = loop.time
    clock = SimpleNamespace(elapsed=0)
    monkeypatch.setattr(loop, "time", lambda: real_time() + clock.elapsed)
    monkeypatch.setattr("keystone.worker.time", SimpleNamespace(monotonic=loop.time, time=time.time))
    return clock


@pytest.mark.parametrize("retain", [True, False])
async def test_caption_burst_shares_one_vision_slot(worker, worker_clock, retain):
    worker.config.vision.process_past_deadline = retain
    started = [asyncio.Event(), asyncio.Event()]
    finish = [asyncio.Event(), asyncio.Event()]

    async def describe(*args, **kwargs):
        idx = worker.vision.describe.await_count - 1
        started[idx].set()
        await finish[idx].wait()
        return VisionResult(description="Person walking.")

    worker.vision.describe.side_effect = describe
    async with running(worker):
        await worker.submit(caption_request("first"))
        await asyncio.wait_for(started[0].wait(), 1)
        worker_clock.elapsed = 18
        await worker.submit(caption_request("second"))
        await asyncio.sleep(0)
        assert not started[1].is_set()
        worker_clock.elapsed = 96
        finish[0].set()
        await asyncio.wait_for(started[1].wait(), 1)
        # The second caption needs 60s of inference, but its admission deadline is t=138.
        worker_clock.elapsed = 156
        asyncio.get_running_loop().call_later(0.001, finish[1].set)
        await asyncio.wait_for(worker._queue.join(), 1)

    expected = ["first", "second"] if retain else ["first"]
    posted = [call.args[1] for call in worker._post_ram_callback.await_args_list]
    assert [payload["eventId"] for payload in posted] == expected
    assert all(payload["thumbnailTags"][0]["imgEmbed"] == VECTOR for payload in posted)
    assert [row["eventId"] for row in reversed(worker.recent_activity)] == expected
    assert (worker.completed, worker.failed) == (len(expected), 2 - len(expected))
    if not retain:
        assert "TimeoutError" in worker.caption_last_error


@pytest.mark.parametrize("ram_type", ["videoWithRecognition", "image"])
async def test_expired_caption_survives_callback_rejection(worker, ram_type, tmp_path):
    with closing(HistoryStore(tmp_path / "history.sqlite")) as history:
        worker.history = history
        worker._post_ram_callback.side_effect = RuntimeError("RAM callback HTTP 410")
        await worker.submit(caption_request("late", ram_type))
        worker._queue._queue[0].deadline = time.monotonic() - 1
        async with running(worker):
            await asyncio.wait_for(worker._queue.join(), 2)

        worker._post_ram_callback.assert_awaited_once()
        assert (worker.completed, worker.failed) == (1, 0)
        [row] = query_history(history, HistoryQuery.parse({"q": "motion in the yard"}))["items"]
        assert row["eventId"] == "late" and row["protectCallbackDelivered"] is False
        if ram_type == "videoWithRecognition":
            assert row["indexedObjects"] == 0
            worker.notifier.notify.assert_awaited_once()


async def test_on_time_caption_callback_failure_surfaces(worker):
    worker._post_ram_callback.side_effect = RuntimeError("RAM callback HTTP 401")
    with pytest.raises(RuntimeError, match="HTTP 401"):
        await execute(worker, "recognizeKeyFrames", caption_request("early")["payload"])


async def test_expired_on_demand_summary_keeps_its_deadline(worker):
    await worker.submit({
        "command": "RequestAI",
        "payload": {"targetUri": ":7968/on_demand_inference", "resUrl": "/result"},
    })
    worker._queue._queue[0].deadline = time.monotonic() - 1
    async with running(worker):
        await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (0, 1)
    assert "expired before it could run" in worker.caption_last_error
    worker.vision.describe.assert_not_awaited()


@pytest.mark.parametrize("ram_type", ["image", "videoWithRecognition"])
async def test_expired_caption_without_vision_keeps_original_deadline(worker, ram_type):
    worker.vision.enabled = False
    await worker.submit(caption_request("late", ram_type))
    worker._queue._queue[0].deadline = time.monotonic() - 1
    async with running(worker):
        await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (0, 1)
    assert "expired before it could run" in worker.caption_last_error
    worker._fetch_bytes.assert_not_awaited()
    worker._post_ram_callback.assert_not_awaited()


async def test_on_demand_summary_gets_next_vision_slot_during_caption_burst(worker, worker_clock):
    started = asyncio.Queue()
    finish = asyncio.Queue()

    async def describe(*args, summary_only=False, **kwargs):
        started.put_nowait("summary" if summary_only else "caption")
        await finish.get()
        return VisionResult(description="Person walking.")

    worker.vision.describe.side_effect = describe
    for event in ("first", "second", "third"):
        await worker.submit(caption_request(event))

    async with running(worker):
        assert await asyncio.wait_for(started.get(), 1) == "caption"
        worker_clock.elapsed = 70
        finish.put_nowait(None)
        assert await asyncio.wait_for(started.get(), 1) == "caption"
        worker_clock.elapsed = 135
        await worker.submit({
            "command": "RequestAI",
            "payload": {
                "targetUri": ":7968/on_demand_inference",
                "resUrl": "/result",
                "timeoutMs": 10_000,
                "payload": {"event": "manual", "reqUrl": "/export"},
            },
        })
        await asyncio.sleep(0)
        worker_clock.elapsed = 140
        finish.put_nowait(None)
        assert await asyncio.wait_for(started.get(), 1) == "summary"
        worker_clock.elapsed = 143
        finish.put_nowait(None)
        assert await asyncio.wait_for(started.get(), 1) == "caption"
        worker_clock.elapsed = 213
        finish.put_nowait(None)
        await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (4, 0)
    assert [item["eventId"] for item in reversed(worker.recent_activity)] == [
        "first", "second", "manual", "third",
    ]


async def test_waiting_caption_leaves_worker_available_for_speech(worker):
    caption_started = asyncio.Event()
    finish_caption = asyncio.Event()
    speech_started = asyncio.Event()
    order = []

    async def execute_job(job):
        order.append(job.payload["event"])
        if job.payload["event"] == "first":
            caption_started.set()
            await finish_caption.wait()
        if job.operation == "speechToText":
            speech_started.set()

    worker._execute = execute_job
    worker.stt = AsyncMock()
    async with running(worker):
        await worker.submit(caption_request("first"))
        await asyncio.wait_for(caption_started.wait(), 1)
        await worker.submit(caption_request("queued"))
        await worker.submit({
            "command": "speechToText",
            "payload": {"event": "speech", "camera": "cam", "reqUrl": "/export"},
        })
        await asyncio.wait_for(speech_started.wait(), 1)
        finish_caption.set()
        await asyncio.wait_for(worker._queue.join(), 1)

    assert order == ["first", "speech", "queued"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
@pytest.mark.parametrize("faces", [False, True])
async def test_one_pass_frame_extraction_matches_per_frame(tmp_path, monkeypatch, faces):
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=15:duration=6",
         "-c:v", "libx264", "-g", "45", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    data = MediaClip(clip.read_bytes())
    data.lead_s = 0.4  # Offsets count from the requested start, after the export's lead-in
    service = WorkerService.__new__(WorkerService)
    service.config = SimpleNamespace(ffmpeg_path="ffmpeg", faces=SimpleNamespace(frame_max_side=2560))
    monkeypatch.setattr(WorkerService, "faces_active", property(lambda _self: faces))
    offsets = {101: 0.5, 102: 2.25, 103: 2.75, 104: 4.9, 105: -1.0}

    single = {key: await service._extract_frame(data, offset) for key, offset in offsets.items()}
    passes = 0
    decode_once = service._decode_frames_once

    async def counted(*args):
        nonlocal passes
        passes += 1
        return await decode_once(*args)

    monkeypatch.setattr(service, "_decode_frames_once", counted)
    assert await service._extract_frames(data, offsets) == single
    assert passes == 1

    # Offsets inside one frame interval, or past the end, fall back to one decode each.
    fallback = {201: 1.0, 202: 1.01, 203: 30.0}
    expected = {key: await service._extract_frame(data, offset) for key, offset in fallback.items()}
    assert await service._extract_frames(data, fallback) == expected
