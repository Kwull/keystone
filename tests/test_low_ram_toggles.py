"""Low-RAM / resource-tuning toggles: CLIP quantization, lazy text encoder, analyzer width cap."""

from __future__ import annotations

import asyncio
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from keystone import embedder as embedder_mod
from keystone.aiport import (
    AiPortService,
    AnalyzerSnapshotFrames,
    PairedCameraState,
    analyzer_video_filter,
    build_analyzer_ffmpeg_args,
    iter_jpeg_frames,
)
from keystone.aiport_camera_clock import CameraClock
from keystone.aiport_detector import (
    SmartDetectTracker,
    SmartZone,
    SnapshotRingBuffer,
    YoloxDetector,
    crop_detection_jpeg,
)
from keystone.config import Config, EmbeddingsConfig, load_config
from keystone.embedder import (
    CLIP_DIM,
    CLIP_QUANTIZATIONS,
    ClipOnnxEmbedder,
    clip_model_files,
    normalize_quantization,
)

# ---------------------------------------------------------------------------
# Config parsing & validation
# ---------------------------------------------------------------------------


def test_resource_tuning_defaults_are_backward_compatible(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state").resolve_defaults()
    assert cfg.embeddings.quantization == "fp32"  # existing installs keep vision_model.onnx
    assert cfg.embeddings.lazy_text_model is True
    assert cfg.embeddings.text_model_idle_unload_seconds == 0
    assert cfg.aiport.analyze_max_width == 960  # identical to the old hardcoded scale=960
    assert cfg.aiport.snapshot_max_width == 1920  # Full HD snapshots, as advertised to Protect


def test_resource_tuning_yaml_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_file = tmp_path / "keystone.yaml"
    cfg_file.write_text(
        f"""
state_dir: {tmp_path / "state"}
device:
  advertise_ip: 127.0.0.1
embeddings:
  quantization: INT8
  lazy_text_model: false
  text_model_idle_unload_seconds: 600
aiport:
  analyze_max_width: 641
  snapshot_max_width: 1281
""",
        encoding="utf-8",
    )
    for name in (
        "KEYSTONE_EMBEDDINGS_QUANTIZATION",
        "KEYSTONE_EMBEDDINGS_LAZY_TEXT_MODEL",
        "KEYSTONE_EMBEDDINGS_TEXT_MODEL_IDLE_UNLOAD_SECONDS",
        "KEYSTONE_AIPORT_ANALYZE_MAX_WIDTH",
        "KEYSTONE_AIPORT_SNAPSHOT_MAX_WIDTH",
    ):
        monkeypatch.delenv(name, raising=False)
    cfg = load_config(cfg_file)
    assert cfg.embeddings.quantization == "int8"
    assert cfg.embeddings.lazy_text_model is False
    assert cfg.embeddings.text_model_idle_unload_seconds == 600
    assert cfg.aiport.analyze_max_width == 640  # rounded down to an even width
    assert cfg.aiport.snapshot_max_width == 1280

    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_QUANTIZATION", "float16")
    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_LAZY_TEXT_MODEL", "yes")
    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_TEXT_MODEL_IDLE_UNLOAD_SECONDS", "120")
    monkeypatch.setenv("KEYSTONE_AIPORT_ANALYZE_MAX_WIDTH", "416")
    monkeypatch.setenv("KEYSTONE_AIPORT_SNAPSHOT_MAX_WIDTH", "0")
    cfg = load_config(cfg_file)
    assert cfg.embeddings.quantization == "fp16"
    assert cfg.embeddings.lazy_text_model is True
    assert cfg.embeddings.text_model_idle_unload_seconds == 120
    assert cfg.aiport.analyze_max_width == 416
    assert cfg.aiport.snapshot_max_width == 0  # 0 turns the snapshot output off


@pytest.mark.parametrize(
    ("section", "attr", "value", "match"),
    [
        ("embeddings", "quantization", "int4", "quantization"),
        ("embeddings", "quantization", "quantized", "quantization"),
        ("embeddings", "text_model_idle_unload_seconds", -1, "idle_unload"),
        ("aiport", "analyze_max_width", 319, "analyze_max_width"),
        ("aiport", "analyze_max_width", 0, "analyze_max_width"),
        ("aiport", "snapshot_max_width", 319, "snapshot_max_width"),
        ("aiport", "snapshot_max_width", -2, "snapshot_max_width"),
    ],
)
def test_resource_tuning_rejects_invalid_values(tmp_path: Path, section, attr, value, match):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    setattr(getattr(cfg, section), attr, value)
    with pytest.raises(ValueError, match=match):
        cfg.resolve_defaults()


def test_quantization_names_and_file_selection():
    assert normalize_quantization("FP32") == "fp32"
    assert normalize_quantization("") == "fp32"
    assert normalize_quantization("float16") == "fp16"
    expected = {
        "fp32": ("onnx/text_model.onnx", "onnx/vision_model.onnx"),
        "fp16": ("onnx/text_model_fp16.onnx", "onnx/vision_model_fp16.onnx"),
        "int8": ("onnx/text_model_int8.onnx", "onnx/vision_model_int8.onnx"),
        "uint8": ("onnx/text_model_uint8.onnx", "onnx/vision_model_uint8.onnx"),
        "q4": ("onnx/text_model_q4.onnx", "onnx/vision_model_q4.onnx"),
        "q4f16": ("onnx/text_model_q4f16.onnx", "onnx/vision_model_q4f16.onnx"),
    }
    assert set(expected) == set(CLIP_QUANTIZATIONS)
    for quant, (text_rel, vision_rel) in expected.items():
        assert clip_model_files(quant) == ("tokenizer.json", text_rel, vision_rel)


# ---------------------------------------------------------------------------
# ClipOnnxEmbedder with a fake onnxruntime / tokenizers
# ---------------------------------------------------------------------------


class _FakeOrt:
    """Minimal onnxruntime stand-in that records which model files get loaded."""

    def __init__(self, load_delay: float = 0.0) -> None:
        self.loads: list[str] = []
        self.load_delay = load_delay
        self._mu = threading.Lock()
        fake = self

        class SessionOptions:
            intra_op_num_threads = 1
            log_severity_level = 0

            def add_session_config_entry(self, key: str, value: str) -> None:
                pass

        class _Input:
            def __init__(self, name: str) -> None:
                self.name = name

        class InferenceSession:
            def __init__(self, path: str, opts=None, providers=None) -> None:
                if fake.load_delay:
                    time.sleep(fake.load_delay)
                with fake._mu:
                    fake.loads.append(Path(path).name)
                self.path = path
                self.is_text = Path(path).name.startswith("text_model")

            def get_providers(self) -> list[str]:
                return ["CPUExecutionProvider"]

            def get_inputs(self):
                return [_Input("input_ids"), _Input("attention_mask")] if self.is_text else [
                    _Input("pixel_values")
                ]

            def run(self, outputs, inputs):
                if self.is_text:
                    vec = np.zeros((1, CLIP_DIM), dtype=np.float32)
                    vec[0, int(inputs["input_ids"].sum()) % CLIP_DIM] = 1.0
                    return [vec]
                n = inputs["pixel_values"].shape[0]
                return [np.ones((n, CLIP_DIM), dtype=np.float32)]

        self.module = types.SimpleNamespace(
            SessionOptions=SessionOptions,
            InferenceSession=InferenceSession,
            get_available_providers=lambda: ["CPUExecutionProvider"],
        )


class _FakeTokenizer:
    @classmethod
    def from_file(cls, path: str) -> _FakeTokenizer:
        return cls()

    def no_padding(self) -> None:
        pass

    def enable_truncation(self, n: int) -> None:
        pass

    def encode(self, text: str):
        return types.SimpleNamespace(ids=[49406, *[ord(c) for c in text[:20]], 49407])


def _install_fakes(monkeypatch: pytest.MonkeyPatch, load_delay: float = 0.0) -> _FakeOrt:
    fake = _FakeOrt(load_delay)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake.module)
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=_FakeTokenizer))
    return fake


def _seed_model_dir(model_dir: Path, quantization: str, *, skip_text: bool = False) -> None:
    for rel in clip_model_files(quantization):
        if skip_text and rel.startswith("onnx/text_model"):
            continue
        target = model_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")


def _jpeg(size: tuple[int, int] = (64, 48)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (10, 120, 200)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("quantization", ["fp32", "int8", "fp16"])
async def test_lazy_text_model_loads_vision_only_then_text_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quantization: str
):
    fake = _install_fakes(monkeypatch, load_delay=0.05)
    model_dir = tmp_path / "clip"
    _seed_model_dir(model_dir, quantization)
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(model_dir), quantization=quantization, lazy_text_model=True)
    )
    suffix = CLIP_QUANTIZATIONS[quantization]

    await emb.prepare()
    assert fake.loads == [f"vision_model{suffix}.onnx"]
    assert emb.text_model_loaded is False
    assert emb.status()["textModelLoaded"] is False
    assert emb.status()["quantization"] == quantization

    # Image embedding (event processing path) never touches the text encoder
    [vec] = await emb.embed_image_crops(_jpeg(), [(0.0, 0.0, 1.0, 1.0)])
    assert len(vec) == CLIP_DIM
    assert fake.loads == [f"vision_model{suffix}.onnx"]

    # 25 concurrent Find Anything / reverification queries -> exactly one text load
    results = await asyncio.gather(*(emb.embed_text(f"query {i}") for i in range(25)))
    assert all(len(r) == CLIP_DIM and math.isclose(sum(v * v for v in r), 1.0) for r in results)
    assert fake.loads.count(f"text_model{suffix}.onnx") == 1
    assert emb.text_model_loads == 1
    assert emb.status()["textModelLoaded"] is True

    await emb.embed_text("again")
    assert emb.text_model_loads == 1
    await emb.close()


async def test_eager_text_model_when_lazy_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake = _install_fakes(monkeypatch)
    model_dir = tmp_path / "clip"
    _seed_model_dir(model_dir, "int8")
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(model_dir), quantization="int8", lazy_text_model=False)
    )
    await emb.prepare()
    assert sorted(fake.loads) == ["text_model_int8.onnx", "vision_model_int8.onnx"]
    assert emb.text_model_loaded is True
    await emb.embed_text("a red car")
    assert emb.text_model_loads == 1


async def test_prepare_downloads_text_model_even_when_lazy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """First text query must never block on a ~120-470 MB download."""
    fake = _install_fakes(monkeypatch)
    model_dir = tmp_path / "clip"
    _seed_model_dir(model_dir, "int8", skip_text=True)
    downloaded: list[tuple[str, str | None]] = []

    def fake_download(url: str, dest: Path, expected_sha256: str | None = None) -> None:
        downloaded.append((url, expected_sha256))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")

    monkeypatch.setattr(embedder_mod, "_download_file", fake_download)
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(model_dir), quantization="int8", lazy_text_model=True)
    )
    await emb.prepare()
    assert downloaded == [
        (
            f"https://huggingface.co/Xenova/clip-vit-large-patch14/resolve/{embedder_mod.CLIP_HF_REVISION}/onnx/text_model_int8.onnx",
            embedder_mod.CLIP_FILE_SHA256["onnx/text_model_int8.onnx"],
        )
    ]
    assert fake.loads == ["vision_model_int8.onnx"]


async def test_missing_quantized_files_fail_fast_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An fp32 install switching to int8 with auto_download off must fail at startup."""
    _install_fakes(monkeypatch)
    model_dir = tmp_path / "clip"
    _seed_model_dir(model_dir, "fp32")
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(model_dir), quantization="int8", auto_download=False)
    )
    with pytest.raises(FileNotFoundError, match="quantization=int8"):
        await emb.prepare()


async def test_idle_unload_and_transparent_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake = _install_fakes(monkeypatch)
    model_dir = tmp_path / "clip"
    _seed_model_dir(model_dir, "int8")
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(
            model_dir=str(model_dir),
            quantization="int8",
            lazy_text_model=True,
            text_model_idle_unload_seconds=1,
        )
    )
    emb.text_idle_unload_seconds = 0.1  # speed the test up
    await emb.prepare()
    first = await emb.embed_text("person at the door")
    assert emb.text_model_loaded is True

    await asyncio.sleep(0.05)
    await emb.embed_text("still active")  # re-arms the idle timer
    await asyncio.sleep(0.07)
    assert emb.text_model_loaded is True  # 0.07s since last use < 0.1s

    await asyncio.sleep(0.15)
    assert emb.text_model_loaded is False
    assert emb.text_model_unloads == 1
    # Vision keeps working while the text encoder is unloaded
    await emb.embed_image_crops(_jpeg(), [(0.0, 0.0, 1.0, 1.0)])

    again = await emb.embed_text("person at the door")
    assert again == first
    assert emb.text_model_loads == 2
    assert fake.loads.count("text_model_int8.onnx") == 2
    await emb.close()


async def test_idle_unload_never_breaks_in_flight_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_fakes(monkeypatch)
    model_dir = tmp_path / "clip"
    _seed_model_dir(model_dir, "int8")
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(model_dir), quantization="int8", lazy_text_model=True)
    )
    await emb.prepare()
    sess = await emb._acquire_text_session()
    await emb._maybe_unload_text()  # idle window 0 -> unloads immediately
    assert emb.text_model_loaded is False
    # The encode that already holds `sess` still completes
    vec = await asyncio.to_thread(emb._encode_text_sync, "late", sess)
    assert len(vec) == CLIP_DIM


async def test_reverification_works_with_lazy_text_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """worker._run_reverify embeds the verify prompts once via embed_text, then caches them."""
    from keystone.worker import _VERIFY_PROMPTS

    _install_fakes(monkeypatch)
    model_dir = tmp_path / "clip"
    _seed_model_dir(model_dir, "int8")
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(model_dir), quantization="int8", lazy_text_model=True)
    )
    await emb.prepare()
    vectors = {kind: await emb.embed_text(prompt) for kind, prompt in _VERIFY_PROMPTS.items()}
    assert set(vectors) == set(_VERIFY_PROMPTS)
    assert emb.text_model_loads == 1


# ---------------------------------------------------------------------------
# AI Port analyzer width
# ---------------------------------------------------------------------------


def test_analyzer_video_filter_strings():
    assert analyzer_video_filter(1.0, 960) == "fps=1.0,scale=w='trunc(min(iw,960)/2)*2':h=-2"
    assert analyzer_video_filter(2, 640) == "fps=2,scale=w='trunc(min(iw,640)/2)*2':h=-2"
    assert analyzer_video_filter(1.0, 417) == "fps=1.0,scale=w='trunc(min(iw,416)/2)*2':h=-2"
    assert (
        analyzer_video_filter(1.0, 960, vaapi=True)
        == "fps=1.0,scale_vaapi=w='trunc(min(iw,960)/2)*2':h=-2:format=nv12,hwdownload,format=nv12"
    )


def test_analyzer_snapshot_filter_graphs():
    det = "scale=w='trunc(min(iw,960)/2)*2':h=-2"
    snap = "scale=w='trunc(min(iw,1920)/2)*2':h=-2"
    assert analyzer_video_filter(1.0, 960, snapshot_max_width=1920) == (
        f"[0:v:0]fps=1.0,split=2[d][s];[d]{det}[det];[s]{snap}[snap]"
    )
    assert analyzer_video_filter(1.0, 960, hwaccel="videotoolbox", snapshot_max_width=1920) == (
        f"[0:v:0]fps=1.0,hwdownload,format=nv12,split=2[d][s];[d]{det}[det];[s]{snap}[snap]"
    )
    # VA-API scales both branches on the GPU and downloads only the two scaled frames
    assert analyzer_video_filter(1.0, 960, hwaccel="vaapi", snapshot_max_width=1920) == (
        "[0:v:0]fps=1.0,split=2[d][s];"
        "[d]scale_vaapi=w='trunc(min(iw,960)/2)*2':h=-2:format=nv12,hwdownload,format=nv12[det];"
        "[s]scale_vaapi=w='trunc(min(iw,1920)/2)*2':h=-2:format=nv12,hwdownload,format=nv12[snap]"
    )


def test_snapshot_output_keeps_detector_output_last_for_camera_clock():
    args = build_analyzer_ffmpeg_args(
        ffmpeg_path="ffmpeg",
        stream_url="rtsp://192.0.2.10/s1",
        detect_fps=1.0,
        analyze_max_width=960,
        snapshot_max_width=1920,
        snapshot_fd=7,
    )
    jpeg = ["-threads", "1", "-f", "image2pipe", "-vcodec", "mjpeg"]
    # One thread per filter graph and encoder, two for the decoder: ffmpeg's per-core
    # defaults cost about 80 MB more per camera for the same frames.
    before_input = args[: args.index("-i")]
    assert before_input[-2:] == ["-threads", "2"]
    assert "-filter_threads" in before_input and "-filter_complex_threads" in before_input
    assert args[args.index("-i") :] == [
        "-i", "rtsp://192.0.2.10/s1",
        "-filter_complex", analyzer_video_filter(1.0, 960, snapshot_max_width=1920),
        "-map", "[snap]", "-q:v", "3", *jpeg, "pipe:7",
        "-an", "-map", "[det]", "-q:v", "4", *jpeg, "pipe:1",
    ]

    clocked = CameraClock.ffmpeg_args(args, 9)
    # The probe output lands between the two JPEG outputs; frame stats stay on the detector output.
    assert clocked.index("pipe:7") < clocked.index("pipe:9") < clocked.index("-an")
    assert clocked[-3:] == ["-stats_mux_pre_fmt", "keystone_frame {pts} {tb}", "pipe:1"]


def _encode(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


async def test_snapshot_frames_pair_by_order_and_time_out():
    frames = AnalyzerSnapshotFrames()
    writer = os.dup(frames.write_fd)  # stands in for ffmpeg's inherited copy
    await frames.start()
    try:
        jpegs = [_encode(Image.new("RGB", (64, 36), (i * 20, 0, 0))) for i in range(10)]
        os.write(writer, jpegs[0] + jpegs[1][:50])  # second frame arrives split across writes
        assert await frames.frame(1) == jpegs[0]
        assert await frames.frame(2, timeout=0.05) is None  # incomplete: wait, then give up
        os.write(writer, jpegs[1][50:] + b"".join(jpegs[2:]))
        # ffmpeg may run well ahead of a slow detector; earlier frames must survive until used.
        assert await frames.frame(2) == jpegs[1]
        assert await frames.frame(10) == jpegs[9]
        frames.advance(5)
        assert await frames.frame(4) is None  # the analyzer moved past it
        assert await frames.frame(5) == jpegs[4]
        frames.advance(12)
        os.write(writer, jpegs[0] + jpegs[1])  # frames 11 and 12
        assert await frames.frame(12) == jpegs[1]
        assert await frames.frame(11) is None  # arrived after the analyzer had moved on
    finally:
        os.close(writer)
    assert await frames.frame(13) is None  # EOF ends the wait without the timeout
    frames.close()


def test_iter_jpeg_frames_keeps_partial_tail():
    a, b = _encode(Image.new("RGB", (8, 8))), _encode(Image.new("RGB", (8, 8), "white"))
    buf = bytearray(b"junk" + a + b[:10])
    assert list(iter_jpeg_frames(buf)) == [a]
    assert bytes(buf) == b[:10]
    buf.extend(b[10:])
    assert list(iter_jpeg_frames(buf)) == [b]
    assert buf == bytearray()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_snapshot_output_pairs_frames_with_real_ffmpeg(tmp_path: Path):
    video = tmp_path / "src.mp4"
    # Uniform frames whose brightness encodes the frame number, upscaled to 1080p.
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
         "color=c=black:s=16x9:r=4,geq=lum='mod(N*29\\,200)+20':cb=128:cr=128,scale=1920:1080",
         "-t", "2", "-y", str(video)],
        check=True,
    )
    snap_path = tmp_path / "snap.mjpeg"
    snap_fd = os.open(snap_path, os.O_WRONLY | os.O_CREAT)
    try:
        args = build_analyzer_ffmpeg_args(
            ffmpeg_path="ffmpeg",
            stream_url=str(video),
            detect_fps=4,
            analyze_max_width=640,
            snapshot_max_width=1920,
            snapshot_fd=snap_fd,
        )
        i = args.index("-rtsp_transport")
        del args[i : i + 2]  # RTSP-only input option
        out = subprocess.run(args, capture_output=True, check=True, pass_fds=(snap_fd,))
    finally:
        os.close(snap_fd)
    det = list(iter_jpeg_frames(bytearray(out.stdout)))
    snap = list(iter_jpeg_frames(bytearray(snap_path.read_bytes())))
    assert len(det) == len(snap) >= 6

    def luma(data: bytes) -> float:
        with Image.open(BytesIO(data)) as img:
            return float(np.asarray(img.convert("L")).mean())

    for d, s in zip(det, snap, strict=True):
        assert _jpeg_size(d) == (640, 360)
        assert _jpeg_size(s) == (1920, 1080)
        assert abs(luma(d) - luma(s)) < 3  # same source frame


def _jpeg_size(data: bytes) -> tuple[int, int]:
    with Image.open(BytesIO(data)) as img:
        return img.size


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize(
    ("src", "max_width", "expected"),
    [
        ("1920x1080", 960, (960, 540)),
        ("1920x1080", 640, (640, 360)),
        ("1920x1080", 416, (416, 234)),
        ("640x360", 960, (640, 360)),  # no upscaling of low-res substreams
        ("641x361", 960, (640, 360)),  # odd sources still yield even MJPEG dimensions
    ],
)
def test_analyzer_filter_with_real_ffmpeg(tmp_path: Path, src: str, max_width: int, expected):
    video = tmp_path / f"{src}.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
         "-i", f"testsrc=size={src}:rate=5", "-t", "1", "-y", str(video)],
        check=True,
    )
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(video), "-an",
         "-vf", analyzer_video_filter(1.0, max_width), "-frames:v", "1", "-q:v", "4",
         "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"],
        capture_output=True,
        check=True,
    )
    assert _jpeg_size(out.stdout) == expected


@pytest.mark.parametrize("snapshot_width", [1920, 416, 0])
async def test_analyzer_loop_uses_configured_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, snapshot_width: int
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration.ffmpeg_hwaccel = "none"
    cfg.aiport.analyze_max_width = 416
    cfg.aiport.snapshot_max_width = snapshot_width
    cfg.resolve_defaults()

    class _NoopDetector:
        async def prepare(self) -> None:
            return None

        async def detect(self, image_bytes: bytes):
            return []

    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_NoopDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = SmartDetectTracker(device_id="CAM1", snapshots=SnapshotRingBuffer())
    svc._cameras["CAM1"] = cam
    captured: list[tuple[str, ...]] = []

    async def fake_exec(*args, **kwargs):
        captured.append(args)
        svc._cameras.pop("CAM1", None)  # end the loop after one attempt
        raise RuntimeError("stop")

    monkeypatch.setattr("keystone.aiport.asyncio.create_subprocess_exec", fake_exec)
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)
    cmd = captured[0]
    if snapshot_width > 416:
        assert "-vf" not in cmd
        assert cmd[cmd.index("-filter_complex") + 1] == (
            "[0:v:0]fps=1.0,split=2[d][s];[d]scale=w='trunc(min(iw,416)/2)*2':h=-2[det];"
            "[s]scale=w='trunc(min(iw,1920)/2)*2':h=-2[snap]"
        )
    else:  # a snapshot cap at or under the analyzer width adds no second output
        assert "-filter_complex" not in cmd
        assert cmd[cmd.index("-vf") + 1] == "fps=1.0,scale=w='trunc(min(iw,416)/2)*2':h=-2"


# ---------------------------------------------------------------------------
# Coordinate / zone / snapshot accuracy across analyzer widths
# ---------------------------------------------------------------------------


class _OneBoxSession:
    """Fake YOLOX session emitting one decoded box given in *input-tensor* pixels."""

    def __init__(self, box_xyxy_input: tuple[float, float, float, float], cls_id: int) -> None:
        x1, y1, x2, y2 = box_xyxy_input
        row = np.zeros((1, 1, 85), dtype=np.float32)
        row[0, 0, 0] = (x1 + x2) / 2
        row[0, 0, 1] = (y1 + y2) / 2
        row[0, 0, 2] = math.log(x2 - x1)
        row[0, 0, 3] = math.log(y2 - y1)
        row[0, 0, 4] = 0.95
        row[0, 0, 5 + cls_id] = 0.95
        self.row = row

    def run(self, outputs, feeds):
        return [self.row.copy()]


def _detector_for_frame(variant: str, frame_w: int, frame_h: int, box_norm, cls_id=0):
    det = YoloxDetector(model_dir=Path("/nonexistent"), variant=variant, auto_download=False)
    # One anchor at grid (0,0) with stride 1: decoded = raw xy, exp(raw wh)
    det._grids = np.zeros((1, 1, 2), dtype=np.float32)
    det._strides = np.ones((1, 1, 1), dtype=np.float32)
    ratio = min(det.input_size / frame_w, det.input_size / frame_h)
    nx1, ny1, nx2, ny2 = box_norm
    det._session = _OneBoxSession(
        (nx1 * frame_w * ratio, ny1 * frame_h * ratio, nx2 * frame_w * ratio, ny2 * frame_h * ratio),
        cls_id,
    )
    return det


def _frame(w: int, h: int) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), (90, 90, 90)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.mark.parametrize("variant", ["yolox_tiny", "yolox_m"])
def test_detection_coordinates_and_zones_identical_across_widths(variant: str):
    box_norm = (0.4125, 0.3, 0.5375, 0.75)  # person-sized box in camera space
    zone = SmartZone(zone_id=2, polygon=[(400.0, 250.0), (600.0, 250.0), (600.0, 800.0), (400.0, 800.0)])
    exclude = SmartZone(zone_id=9, polygon=[(0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0)])
    results = {}
    for width in (416, 640, 960):
        height = round(width * 9 / 16 / 2) * 2
        det = _detector_for_frame(variant, width, height, box_norm)
        [d] = det._detect_sync(_frame(width, height))
        tracker = SmartDetectTracker(
            device_id="CAM", snapshots=SnapshotRingBuffer(), zones=[zone], exclude_zones=[exclude]
        )
        results[width] = (d.box_1000, d.box_norm, tracker._matching_zones(d))
        crop, cw, ch = crop_detection_jpeg(_frame(width, height), d.box_norm)
        assert _jpeg_size(crop) == (cw, ch)
        # Square (Protect lays snapshots out as squares), sized from the box's long side
        bh = (d.box_norm[3] - d.box_norm[1]) * height
        assert cw == ch
        assert abs(cw - min(512, round(bh * 1.3))) <= 2

    ref_box, ref_norm, ref_zones = results[960]
    assert ref_box == (412, 300, 125, 450)
    assert ref_zones == [2]
    for width, (box, norm, zones) in results.items():
        assert all(abs(a - b) <= 1 for a, b in zip(box, ref_box, strict=True)), (width, box)
        assert all(abs(a - b) < 2e-3 for a, b in zip(norm, ref_norm, strict=True))
        assert zones == ref_zones


def test_exclude_zone_holds_at_small_width():
    box_norm = (0.05, 0.05, 0.15, 0.18)  # inside the 0..200 exclude square
    exclude = SmartZone(zone_id=9, polygon=[(0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0)])
    for width in (416, 640, 960):
        height = round(width * 9 / 16 / 2) * 2
        [d] = _detector_for_frame("yolox_m", width, height, box_norm)._detect_sync(_frame(width, height))
        tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer(), exclude_zones=[exclude])
        assert tracker._matching_zones(d) == []


def test_min_box_floor_scales_with_analyzer_width():
    # 1.5% x 3% of frame: 14.4 px wide at 960 (kept) but only 6.2 px at 416. The old fixed
    # 12 px floor silently dropped it at 416; the scaled floor keeps normalized behavior.
    box_norm = (0.5, 0.5, 0.515, 0.53)
    for width in (416, 640, 960):
        height = round(width * 9 / 16 / 2) * 2
        dets = _detector_for_frame("yolox_m", width, height, box_norm)._detect_sync(
            _frame(width, height)
        )
        assert len(dets) == 1, width
    # Still filters genuinely tiny boxes (0.5% of width) at every width
    for width in (416, 640, 960):
        height = round(width * 9 / 16 / 2) * 2
        tiny = (0.5, 0.5, 0.505, 0.51)
        assert _detector_for_frame("yolox_m", width, height, tiny)._detect_sync(_frame(width, height)) == []


# ---------------------------------------------------------------------------
# Optional: real CLIP weights (set KEYSTONE_CLIP_TEST_DIR to a dir with tokenizer.json + onnx/)
# ---------------------------------------------------------------------------

_REAL_DIR = os.environ.get("KEYSTONE_CLIP_TEST_DIR", "")


@pytest.mark.skipif(not _REAL_DIR, reason="KEYSTONE_CLIP_TEST_DIR not set")
async def test_real_int8_stays_compatible_with_fp32():
    def make(quant: str) -> ClipOnnxEmbedder:
        return ClipOnnxEmbedder(
            EmbeddingsConfig(model_dir=_REAL_DIR, quantization=quant, auto_download=False, threads=4)
        )

    fp32, int8 = make("fp32"), make("int8")
    img = _jpeg((320, 240))
    [v32] = await fp32.embed_image_crops(img, [(0, 0, 1, 1)])
    [v8] = await int8.embed_image_crops(img, [(0, 0, 1, 1)])
    t32 = await fp32.embed_text("a person walking a dog")
    t8 = await int8.embed_text("a person walking a dog")
    assert float(np.dot(v32, v8)) > 0.95
    assert float(np.dot(t32, t8)) > 0.98
    await fp32.close()
    await int8.close()


def test_detector_sampling_and_threads_are_validated(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_AIPORT_DETECTOR_THREADS", "1")
    monkeypatch.setenv("KEYSTONE_AIPORT_DETECT_FPS", "0.5")
    cfg = load_config()
    assert (cfg.aiport.detector_threads, cfg.aiport.detect_fps) == (1, 0.5)

    # Zero used to reach ffmpeg as fps=0 and divide by zero in the analyzer loop.
    for name, value, message in (
        ("KEYSTONE_AIPORT_DETECT_FPS", "0", "aiport.detect_fps"),
        ("KEYSTONE_AIPORT_DETECTOR_THREADS", "0", "aiport.detector_threads"),
    ):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=message):
            load_config()
        monkeypatch.setenv(name, "1")


def test_keyframes_only_analysis_skips_decoding_other_frames(monkeypatch):
    def build(**kwargs):
        return build_analyzer_ffmpeg_args(
            ffmpeg_path="ffmpeg", stream_url="rtsp://192.0.2.10/s1", detect_fps=1.0,
            analyze_max_width=960, **kwargs,
        )

    assert "-skip_frame" not in build()
    args = build(keyframes_only=True)
    # A decoder option, so it must come before the input it applies to.
    assert args[args.index("-skip_frame") : args.index("-i")] == ["-skip_frame", "nokey"]

    monkeypatch.setenv("KEYSTONE_AIPORT_ANALYZE_KEYFRAMES_ONLY", "true")
    assert load_config().aiport.analyze_keyframes_only is True
    assert load_config(use_env=False).aiport.analyze_keyframes_only is False
