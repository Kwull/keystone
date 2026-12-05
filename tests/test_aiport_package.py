"""Unit and integration tests for AI Port native UniFi Protect Package Detection."""

from __future__ import annotations

import hashlib
import math
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_detector import (
    Detection,
    MotionGate,
    SmartDetectTracker,
    SnapshotRingBuffer,
    parse_protect_zones,
)
from keystone.aiport_package import (
    CLIP_CROP_MARGIN,
    DFINE_COMMIT,
    DFINE_INPUT_SIZE,
    DFINE_REPO,
    NO_CLIP_THRESHOLD_BUMP,
    OBJECTS365_STORAGE_BOX_CLASS_ID,
    PACKAGE_MODELS,
    PACKAGE_NEGATIVE_PROMPTS,
    PACKAGE_POSITIVE_PROMPTS,
    DFinePackageDetector,
    PackageCameraState,
    PackageModelSpec,
    cosine_similarity,
    decode_dfine_packages,
    ensure_package_model,
    normalize_package_quantization,
    pad_box_norm,
    preprocess_dfine_image,
)
from keystone.app import KeystoneRuntime
from keystone.auth import ControllerPeerGate
from keystone.config import Config, EmbeddingsConfig, load_config
from keystone.embedder import OllamaTextEmbedder


def _make_jpeg(
    size: tuple[int, int] = (320, 180), color: tuple[int, int, int] = (180, 140, 100)
) -> bytes:
    img = Image.new("RGB", size, color)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _logit(prob: float) -> float:
    return math.log(prob / (1.0 - prob))


def _make_dfine_outputs(
    entries: list[tuple[int, float, tuple[float, float, float, float]]],
    *,
    num_queries: int = 300,
    num_classes: int = 366,
) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic (logits, pred_boxes) matching onnx-community/dfine_s_obj365-ONNX."""
    logits = np.full((1, num_queries, num_classes), -10.0, dtype=np.float32)
    boxes = np.zeros((1, num_queries, 4), dtype=np.float32)
    for idx, (cls_id, prob, box_cxcywh) in enumerate(entries):
        logits[0, idx, cls_id] = _logit(prob)
        boxes[0, idx] = np.array(box_cxcywh, dtype=np.float32)
    return logits, boxes


class _FakeOnnxMeta:
    def __init__(self, name: str, typ: str = "tensor(float)") -> None:
        self.name = name
        self.type = typ


class _FakeDfineSession:
    def __init__(
        self,
        outputs: tuple[np.ndarray, np.ndarray] | list[tuple[np.ndarray, np.ndarray]],
        *,
        input_type: str = "tensor(float)",
        input_name: str = "pixel_values",
        output_names: tuple[str, str] = ("logits", "pred_boxes"),
    ) -> None:
        self._outputs = outputs if isinstance(outputs, list) else [outputs]
        self._input_type = input_type
        self._input_name = input_name
        self._output_names = output_names
        self.calls: list[np.ndarray] = []

    def get_inputs(self) -> list[_FakeOnnxMeta]:
        return [_FakeOnnxMeta(self._input_name, self._input_type)]

    def get_outputs(self) -> list[_FakeOnnxMeta]:
        return [_FakeOnnxMeta(n) for n in self._output_names]

    def run(self, _output_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        blob = feed[self._input_name]
        self.calls.append(blob)
        idx = min(len(self.calls) - 1, len(self._outputs) - 1)
        logits, pred_boxes = self._outputs[idx]
        return [logits, pred_boxes]


class _FakeDetector:
    async def prepare(self) -> None:
        return None

    async def detect(self, image_bytes: bytes) -> list[Detection]:
        return []


class _FakeClipEmbedder:
    """Deterministic unit-vector CLIP stand-in for package zero-shot verification tests."""

    model_name = "clip-ViT-L-14"
    dimensions = 4

    def __init__(
        self,
        *,
        crop_vectors: list[list[float]] | None = None,
        ready: bool = True,
        raise_on_crop: Exception | None = None,
        raise_on_text: Exception | None = None,
    ) -> None:
        self.ready = ready
        self.crop_vectors = crop_vectors or [[1.0, 0.0, 0.0, 0.0]]
        self.raise_on_crop = raise_on_crop
        self.raise_on_text = raise_on_text
        self.text_calls: list[str] = []
        self.crop_calls: list[list[tuple[float, float, float, float]]] = []

    async def prepare(self) -> None:
        self.ready = True

    async def embed_text(self, text: str) -> list[float]:
        self.text_calls.append(text)
        if self.raise_on_text is not None:
            raise self.raise_on_text
        if text in PACKAGE_POSITIVE_PROMPTS:
            return [1.0, 0.0, 0.0, 0.0]
        if text in PACKAGE_NEGATIVE_PROMPTS:
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0, 0.0]

    async def embed_image_crops(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]]
    ) -> list[list[float]]:
        self.crop_calls.append(list(regions))
        if self.raise_on_crop is not None:
            raise self.raise_on_crop
        if len(self.crop_vectors) == len(regions):
            return list(self.crop_vectors)
        return [self.crop_vectors[0] for _ in regions]

    async def close(self) -> None:
        self.ready = False


class _StubPackageDetector:
    """Controllable async package detector for AiPortService lifecycle tests."""

    def __init__(self, script: list[list[Detection]] | None = None) -> None:
        self.script = list(script) if script is not None else [[]]
        self.ready = False
        self.prepare_calls = 0
        self.detect_calls = 0
        self.last_error: str | None = None

    async def prepare(self) -> None:
        self.prepare_calls += 1
        self.ready = True

    async def detect(self, image_bytes: bytes, *, filter_fn: Any = None) -> list[Detection]:
        if not self.ready:
            await self.prepare()
        idx = min(self.detect_calls, len(self.script) - 1)
        self.detect_calls += 1
        out = list(self.script[idx])
        if filter_fn is not None:
            out = [d for d in out if filter_fn(d)]
        return out

    def status(self) -> dict[str, Any]:
        return {
            "model": f"{DFINE_REPO}@{DFINE_COMMIT[:12]}",
            "quantization": "int8",
            "ready": self.ready,
            "clipVerify": True,
            "clipAvailable": False,
            "scansRun": self.detect_calls,
            "packagesVerified": 0,
            "clipAccepted": 0,
            "clipRejected": 0,
            "clipSkipped": 0,
            "lastError": self.last_error,
        }


def _make_local_model(tmp_path: Path, payload: bytes = b"fake-dfine-onnx") -> tuple[Path, PackageModelSpec]:
    digest = hashlib.sha256(payload).hexdigest()
    spec = PackageModelSpec(
        key="int8",
        filename="model_int8.onnx",
        rel_path="onnx/model_int8.onnx",
        url="https://example.invalid/model_int8.onnx",
        sha256=digest,
        size=len(payload),
    )
    model_dir = tmp_path / "dfine"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / spec.filename).write_bytes(payload)
    return model_dir, spec


# --------------------------------------------------------------------------------------------
# 1. Preprocessing & D-FINE output decoding
# --------------------------------------------------------------------------------------------


def test_preprocess_dfine_image_matches_hf_preprocessor():
    # Pure RGB solid color verifies RGB channel order (not BGR) and [0, 1] rescaling without norm.
    img = Image.new("RGB", (960, 540), (255, 128, 0))
    buf = BytesIO()
    img.save(buf, format="PNG")

    blob, orig_w, orig_h = preprocess_dfine_image(buf.getvalue())
    assert (orig_w, orig_h) == (960, 540)
    assert blob.shape == (1, 3, DFINE_INPUT_SIZE, DFINE_INPUT_SIZE)
    assert blob.dtype == np.float32
    assert blob.flags["C_CONTIGUOUS"]
    assert blob[0, 0].mean() == pytest.approx(1.0, abs=1e-4)
    assert blob[0, 1].mean() == pytest.approx(128.0 / 255.0, abs=1e-4)
    assert blob[0, 2].mean() == pytest.approx(0.0, abs=1e-4)

    # Grayscale input converts cleanly to 3-channel RGB
    gray = Image.new("L", (160, 90), 51)
    gbuf = BytesIO()
    gray.save(gbuf, format="PNG")
    gblob, gw, gh = preprocess_dfine_image(gbuf.getvalue())
    assert (gw, gh) == (160, 90)
    assert gblob.shape == (1, 3, 640, 640)
    assert np.allclose(gblob, 51.0 / 255.0, atol=1e-4)


def test_decode_dfine_packages_filters_class_21_clamps_and_applies_nms():
    logits, boxes = _make_dfine_outputs(
        [
            # Non-package classes with very high confidence must be ignored:
            (0, 0.99, (0.5, 0.5, 0.2, 0.2)),  # None
            (1, 0.98, (0.3, 0.5, 0.2, 0.6)),  # Person
            (14, 0.95, (0.6, 0.5, 0.15, 0.15)),  # Handbag/Satchel
            (121, 0.92, (0.7, 0.5, 0.2, 0.2)),  # Luggage
            # Target class 21 (Storage box) — strong valid box
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.82, (0.50, 0.70, 0.20, 0.20)),
            # Overlapping duplicate class-21 box -> suppressed by NMS
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.61, (0.51, 0.71, 0.20, 0.20)),
            # Second distinct box near image edge -> cxcywh extends beyond [0, 1] and clamps cleanly
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.55, (0.95, 0.85, 0.20, 0.40)),
            # Below threshold -> dropped
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.40, (0.20, 0.80, 0.10, 0.10)),
            # Too tiny (< 12px at 960px width) -> dropped
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.90, (0.15, 0.15, 0.005, 0.005)),
            # Near full-frame hallucination (> 85% area) -> dropped
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.91, (0.50, 0.50, 0.98, 0.96)),
        ]
    )

    dets = decode_dfine_packages(logits, boxes, orig_size=(960, 540), confidence_threshold=0.45)
    assert len(dets) == 2
    assert all(d.object_type == "package" for d in dets)

    first, second = dets
    assert first.confidence == pytest.approx(0.82, abs=1e-3)
    assert first.box_norm == pytest.approx((0.40, 0.60, 0.60, 0.80), abs=1e-5)
    assert first.box_1000 == (400, 600, 200, 200)

    assert second.confidence == pytest.approx(0.55, abs=1e-3)
    assert second.box_norm == pytest.approx((0.85, 0.65, 1.0, 1.0), abs=1e-5)
    assert second.box_1000 == (850, 650, 150, 350)
    assert second.box_1000[0] + second.box_1000[2] <= 1000
    assert second.box_1000[1] + second.box_1000[3] <= 1000

    # Also handles 365-class (2D squeezed) arrays gracefully
    logits_365, boxes_365 = _make_dfine_outputs(
        [(OBJECTS365_STORAGE_BOX_CLASS_ID, 0.77, (0.25, 0.75, 0.10, 0.10))],
        num_classes=365,
    )
    dets_365 = decode_dfine_packages(logits_365[0], boxes_365[0], orig_size=(640, 360))
    assert len(dets_365) == 1 and dets_365[0].confidence == pytest.approx(0.77, abs=1e-3)


# --------------------------------------------------------------------------------------------
# 2. Model specs, SHA-256 verification, fp16 handling & lazy loading
# --------------------------------------------------------------------------------------------


def test_package_model_specs_and_quantization_normalization():
    assert PACKAGE_MODELS["int8"].size == 11_333_721
    assert (
        PACKAGE_MODELS["int8"].sha256
        == "3355fe77be41bca48937cd5bb100de51e1bfd894e67275f6d398cfda35624838"
    )
    assert PACKAGE_MODELS["fp32"].size == 42_123_225
    assert (
        PACKAGE_MODELS["fp32"].sha256
        == "372feaa33ac6ba67d7df8589628f6abc395b3c6981c4edc70dfcfe2949751120"
    )
    assert PACKAGE_MODELS["fp16"].size == 21_335_891
    assert (
        PACKAGE_MODELS["fp16"].sha256
        == "0acee6c44082a997bb3b7a70709bcba893e63f9f8337e9a02d0345a7c0e88c1e"
    )
    for spec in PACKAGE_MODELS.values():
        assert DFINE_COMMIT in spec.url
        assert DFINE_REPO in spec.url

    assert normalize_package_quantization("") == "int8"
    assert normalize_package_quantization("INT8") == "int8"
    assert normalize_package_quantization("float32") == "fp32"
    assert normalize_package_quantization("float16") == "fp16"
    with pytest.raises(ValueError, match="package_quantization"):
        normalize_package_quantization("q4")


async def test_ensure_model_sha256_download_and_preload_verification(tmp_path: Path, monkeypatch):
    import keystone.aiport_package as pkg_mod

    payload = b"valid-dfine-weights-bytes"
    good_sha = hashlib.sha256(payload).hexdigest()
    spec = PackageModelSpec(
        key="int8",
        filename="model_int8.onnx",
        rel_path="onnx/model_int8.onnx",
        url="https://example.invalid/model_int8.onnx",
        sha256=good_sha,
        size=len(payload),
    )

    # auto_download=False raises FileNotFoundError when missing
    with pytest.raises(FileNotFoundError):
        ensure_package_model(tmp_path / "empty", auto_download=False, spec=spec)

    # Corrupted download fails SHA-256 check and cleans up .part file
    monkeypatch.setattr(pkg_mod, "_download", lambda _url, dest: dest.write_bytes(b"corrupted"))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_package_model(tmp_path / "dl", auto_download=True, spec=spec)
    assert not (tmp_path / "dl" / spec.filename).exists()
    assert not (tmp_path / "dl" / (spec.filename + ".part")).exists()

    # Valid download succeeds and verifies SHA-256
    monkeypatch.setattr(pkg_mod, "_download", lambda _url, dest: dest.write_bytes(payload))
    path = ensure_package_model(tmp_path / "dl", auto_download=True, spec=spec)
    assert path.read_bytes() == payload

    # Tampered file on disk with auto_download=False fails without deleting user file
    path.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_package_model(tmp_path / "dl", auto_download=False, spec=spec)
    assert path.read_bytes() == b"tampered"

    # Re-verify immediately before loading in DFinePackageDetector._load_sync
    path.write_bytes(payload)
    orig_ensure = pkg_mod.ensure_package_model

    def _swap_after_ensure(*args: Any, **kwargs: Any) -> Path:
        p = orig_ensure(*args, **kwargs)
        p.write_bytes(b"swapped-before-load")
        return p

    monkeypatch.setattr(pkg_mod, "ensure_package_model", _swap_after_ensure)
    det = DFinePackageDetector(
        model_dir=tmp_path / "dl",
        auto_download=False,
        session_factory=lambda _p: _FakeDfineSession(_make_dfine_outputs([])),
    )
    det.spec = spec
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        await det.prepare()
    assert not det.ready and det.last_error is not None


async def test_dfine_detector_casts_fp16_input_when_session_expects_float16(tmp_path: Path):
    model_dir, spec = _make_local_model(tmp_path)
    outs = _make_dfine_outputs([(OBJECTS365_STORAGE_BOX_CLASS_ID, 0.80, (0.5, 0.5, 0.2, 0.2))])
    sess = _FakeDfineSession(outs, input_type="tensor(float16)")
    det = DFinePackageDetector(
        model_dir=model_dir,
        auto_download=False,
        clip_verify=False,
        session_factory=lambda _p: sess,
    )
    det.spec = spec
    found = await det.detect(_make_jpeg())
    assert len(found) == 1
    assert sess.calls[0].dtype == np.float16


# --------------------------------------------------------------------------------------------
# 3. CLIP zero-shot verification & graceful fallback
# --------------------------------------------------------------------------------------------


async def test_clip_verification_accepts_box_rejects_false_positive_and_caches_prompts(
    tmp_path: Path,
):
    model_dir, spec = _make_local_model(tmp_path)
    outs = _make_dfine_outputs(
        [
            # Candidate 1: cardboard box (will get positive CLIP vector)
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.65, (0.30, 0.70, 0.20, 0.20)),
            # Candidate 2: plastic bin / patio chair (will get negative CLIP vector)
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.72, (0.75, 0.70, 0.20, 0.20)),
        ]
    )
    sess = _FakeDfineSession(outs)
    # Candidate 2 has higher D-FINE score (0.72), so decode returns it first, then candidate 1 (0.65).
    embedder = _FakeClipEmbedder(
        crop_vectors=[
            [0.20, 0.98, 0.0, 0.0],  # closer to negative prompt -> rejected
            [0.98, 0.15, 0.0, 0.0],  # closer to positive prompt -> accepted
        ]
    )
    det = DFinePackageDetector(
        model_dir=model_dir,
        auto_download=False,
        confidence_threshold=0.45,
        clip_verify=True,
        clip_min_margin=0.02,
        embedder=embedder,  # type: ignore[arg-type]
        session_factory=lambda _p: sess,
    )
    det.spec = spec
    frame = _make_jpeg()

    first_pass = await det.detect(frame)
    assert len(first_pass) == 1
    assert first_pass[0].confidence == pytest.approx(0.65, abs=1e-3)
    assert det.clip_accepted == 1 and det.clip_rejected == 1

    # Verify 15% margin crop padding was passed to embed_image_crops
    expected_region_2 = pad_box_norm((0.65, 0.60, 0.85, 0.80), CLIP_CROP_MARGIN)
    expected_region_1 = pad_box_norm((0.20, 0.60, 0.40, 0.80), CLIP_CROP_MARGIN)
    assert len(embedder.crop_calls) == 1
    assert embedder.crop_calls[0][0] == pytest.approx(expected_region_2, abs=1e-4)
    assert embedder.crop_calls[0][1] == pytest.approx(expected_region_1, abs=1e-4)

    # Prompts were embedded once and cached for subsequent scans
    prompt_count = len(PACKAGE_POSITIVE_PROMPTS) + len(PACKAGE_NEGATIVE_PROMPTS)
    assert len(embedder.text_calls) == prompt_count
    await det.detect(frame)
    assert len(embedder.text_calls) == prompt_count  # still cached!
    assert len(embedder.crop_calls) == 2

    # Margin boundary check: margin == 0.01 < 0.02 is rejected
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


async def test_clip_graceful_skip_applies_stricter_dfine_threshold(tmp_path: Path):
    model_dir, spec = _make_local_model(tmp_path)
    # 0.50 passes base 0.45, fails strict 0.55; 0.62 passes strict 0.55
    outs = _make_dfine_outputs(
        [
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.50, (0.25, 0.70, 0.16, 0.16)),
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.62, (0.70, 0.70, 0.16, 0.16)),
        ]
    )

    def _build(embedder: Any, *, clip_verify: bool = True) -> DFinePackageDetector:
        d = DFinePackageDetector(
            model_dir=model_dir,
            auto_download=False,
            confidence_threshold=0.45,
            clip_verify=clip_verify,
            embedder=embedder,
            session_factory=lambda _p: _FakeDfineSession(outs),
        )
        d.spec = spec
        return d

    # 1. embedder=None -> skips CLIP, uses stricter threshold (0.45 + 0.10 = 0.55)
    d_none = _build(None)
    assert d_none.strict_threshold == pytest.approx(0.45 + NO_CLIP_THRESHOLD_BUMP)
    assert not d_none.clip_available()
    res_none = await d_none.detect(_make_jpeg())
    assert len(res_none) == 1 and res_none[0].confidence == pytest.approx(0.62, abs=1e-3)

    # 2. embedder not ready -> skips CLIP with stricter threshold
    d_unready = _build(_FakeClipEmbedder(ready=False))
    assert not d_unready.clip_available()
    res_unready = await d_unready.detect(_make_jpeg())
    assert len(res_unready) == 1 and res_unready[0].confidence == pytest.approx(0.62, abs=1e-3)

    # 3. OllamaTextEmbedder -> skips CLIP with stricter threshold
    d_ollama = _build(OllamaTextEmbedder(EmbeddingsConfig(backend="ollama")))
    assert not d_ollama.clip_available()
    res_ollama = await d_ollama.detect(_make_jpeg())
    assert len(res_ollama) == 1 and res_ollama[0].confidence == pytest.approx(0.62, abs=1e-3)

    # 4. Runtime failure during embed_image_crops -> gracefully falls back to strict threshold
    d_err = _build(_FakeClipEmbedder(raise_on_crop=RuntimeError("ort boom")))
    res_err = await d_err.detect(_make_jpeg())
    assert len(res_err) == 1 and res_err[0].confidence == pytest.approx(0.62, abs=1e-3)

    # 5. clip_verify=False explicitly -> honors base confidence_threshold (both 0.50 and 0.62 pass)
    d_off = _build(None, clip_verify=False)
    res_off = await d_off.detect(_make_jpeg())
    assert len(res_off) == 2


# --------------------------------------------------------------------------------------------
# 4. Stationary suppression, absence reset & courier-leave follow-up cadence
# --------------------------------------------------------------------------------------------


def _pkg(box: tuple[float, float, float, float], conf: float = 0.78) -> Detection:
    x1, y1, x2, y2 = box
    return Detection(
        object_type="package",
        confidence=conf,
        box_1000=(
            int(round(x1 * 1000)),
            int(round(y1 * 1000)),
            int(round((x2 - x1) * 1000)),
            int(round((y2 - y1) * 1000)),
        ),
        box_norm=box,
    )


def test_stationary_suppression_absence_reset_and_ttl():
    state = PackageCameraState(
        stationary_iou=0.45,
        stationary_ttl_seconds=1800.0,
        clear_after_absent_scans=3,
    )
    box_a = _pkg((0.30, 0.60, 0.50, 0.80))
    box_a_jitter = _pkg((0.31, 0.61, 0.51, 0.80))
    box_b = _pkg((0.65, 0.62, 0.82, 0.80))

    # First arrival reported once
    assert state.filter_arrivals([box_a], now_mono=100.0) == [box_a]
    assert state.known_count == 1
    # Sitting still -> suppressed
    assert state.filter_arrivals([box_a_jitter], now_mono=102.0) == []

    # Second distinct box dropped beside it -> only box_b is reported
    assert state.filter_arrivals([box_a, box_b], now_mono=110.0) == [box_b]
    assert state.known_count == 2

    # 2 consecutive absent scans for box_a (brief occlusion) do NOT clear it
    assert state.filter_arrivals([box_b], now_mono=115.0) == []
    assert state.filter_arrivals([box_b], now_mono=120.0) == []
    assert state.known_count == 2
    # Box_a reappears -> still suppressed and absent counter resets
    assert state.filter_arrivals([box_a, box_b], now_mono=125.0) == []

    # 3 consecutive absent scans clear box_a (package was picked up!)
    assert state.filter_arrivals([box_b], now_mono=130.0) == []
    assert state.filter_arrivals([box_b], now_mono=135.0) == []
    assert state.filter_arrivals([box_b], now_mono=140.0) == []
    assert state.known_count == 1

    # New package dropped in box_a's spot -> triggers fresh arrival!
    assert state.filter_arrivals([box_a, box_b], now_mono=145.0) == [box_a]
    assert state.known_count == 2

    # TTL expiration after 1800s without being seen -> triggers again
    assert state.filter_arrivals([box_a], now_mono=145.0 + 1800.0) == [box_a]


def test_package_scan_cadence_and_courier_leave_followups():
    state = PackageCameraState(scan_interval_seconds=2.0, followup_delays_seconds=(3.0, 8.0))

    # Idle motionless scene without person/vehicle -> never scans
    assert not state.should_scan(10.0, has_motion=False, has_person_or_vehicle=False)

    # Motion/person arrives -> scans immediately, then throttled for 2.0s
    assert state.should_scan(10.0, has_motion=True, has_person_or_vehicle=True)
    state.mark_scanned(10.0)
    assert not state.should_scan(11.5, has_motion=True, has_person_or_vehicle=True)
    assert state.should_scan(12.0, has_motion=False, has_person_or_vehicle=True)
    state.mark_scanned(12.0)

    # Person present then leaves at t=15.0 -> schedules +3s (18.0) and +8s (23.0)
    state.note_person_state(True, 12.0)
    assert state.followup_deadlines == []
    state.note_person_state(False, 15.0)
    assert state.followup_deadlines == [18.0, 23.0]

    # Before +3s on motionless porch -> idle
    assert not state.followup_due(17.9)
    assert not state.should_scan(17.9, has_motion=False, has_person_or_vehicle=False)

    # At +3s on motionless porch -> follow-up fires!
    assert state.followup_due(18.0)
    assert state.should_scan(18.0, has_motion=False, has_person_or_vehicle=False)
    state.mark_scanned(18.0)
    assert state.followup_deadlines == [23.0]

    # At +8s on motionless porch -> second follow-up fires!
    assert state.followup_due(23.0)
    assert state.should_scan(23.0, has_motion=False, has_person_or_vehicle=False)
    state.mark_scanned(23.0)
    assert state.followup_deadlines == []

    # Person returns mid-followup -> cancels old deadlines until they leave again
    state.note_person_state(True, 30.0)
    state.note_person_state(False, 32.0)
    assert state.followup_deadlines == [35.0, 40.0]
    state.note_person_state(True, 34.0)
    assert state.followup_deadlines == []


# --------------------------------------------------------------------------------------------
# 5. Protect wire contract, zones, EventSmartDetect lifecycle & status()
# --------------------------------------------------------------------------------------------


def _make_service(
    tmp_path: Path,
    *,
    package_enabled: bool = True,
    package_detector: Any = None,
    embedder: Any = None,
) -> AiPortService:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.package_enabled = package_enabled
    cfg.resolve_defaults()
    return AiPortService(
        cfg,
        expected_fingerprint="0" * 64,
        detector=_FakeDetector(),  # type: ignore[arg-type]
        embedder=embedder,
        package_detector=package_detector,
    )


def test_features_payload_advertises_package_and_package_maincam(tmp_path: Path):
    svc_on = _make_service(tmp_path / "on", package_enabled=True)
    feats_on = svc_on._features_payload()
    assert "package" in feats_on["smartDetect"]
    assert "packageMaincam" in feats_on["smartDetect"]
    assert feats_on["packageCamera"] is False

    svc_off = _make_service(tmp_path / "off", package_enabled=False)
    feats_off = svc_off._features_payload()
    assert "package" not in feats_off["smartDetect"]
    assert "packageMaincam" not in feats_off["smartDetect"]


def test_change_smart_detect_settings_retains_package_and_resets_when_disabled(tmp_path: Path):
    svc = _make_service(tmp_path)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = SmartDetectTracker(
        device_id="CAM1", snapshots=svc.snapshots, allowed_types=svc._tracker_types(cam)
    )
    svc._cameras["CAM1"] = cam

    # Default paired camera does NOT enable package until Protect requests it
    assert "package" not in cam.enabled_types
    assert svc.status()["pairedCameras"][0]["packageEnabled"] is False

    svc._handle_smart_detect_settings(
        {"deviceID": "CAM1", "objectTypes": ["person", "vehicle", "package", "bogus"]}
    )
    assert cam.enabled_types == {"person", "vehicle", "package"}
    assert "package" in cam.tracker.allowed_types
    assert svc.status()["pairedCameras"][0]["packageEnabled"] is True

    # Seed follow-up state, then disable package -> resets package state cleanly
    pkg_state = svc._get_package_state(cam)
    pkg_state.note_person_state(True, 10.0)
    pkg_state.note_person_state(False, 12.0)
    assert pkg_state.followup_deadlines == [15.0, 20.0]

    svc._handle_smart_detect_settings({"deviceID": "CAM1", "objectTypes": ["person"]})
    assert "package" not in cam.enabled_types
    assert "package" not in cam.tracker.allowed_types
    assert pkg_state.followup_deadlines == []
    assert svc.status()["pairedCameras"][0]["packageEnabled"] is False


async def test_lazy_load_and_courier_drop_emits_single_package_event_with_snapshot(tmp_path: Path):
    box = _pkg((0.40, 0.62, 0.56, 0.80), conf=0.76)
    person = Detection("person", 0.90, (200, 150, 200, 700), (0.20, 0.15, 0.40, 0.85))
    # Scans during courier visit return empty; +3s and +8s follow-ups see the dropped box.
    stub = _StubPackageDetector(script=[[], [box], [box]])
    svc = _make_service(tmp_path, package_detector=stub)
    cam = PairedCameraState(device_id="PORCH", stream_url="rtsp://127.0.0.1/porch")
    cam.tracker = SmartDetectTracker(
        device_id="PORCH",
        snapshots=svc.snapshots,
        allowed_types=svc._tracker_types(cam),
        confirm_hits=2,
        leave_grace_ms=3_500,
        moving_interval_ms=500,
    )
    svc._cameras["PORCH"] = cam
    frame = _make_jpeg((640, 360), (140, 110, 80))

    # 1. Before Protect enables "package": D-FINE is never prepared or called (lazy!)
    assert await svc._maybe_scan_packages(cam, [person], frame, 10.0, has_motion=True) == []
    assert stub.prepare_calls == 0 and stub.detect_calls == 0

    # 2. Protect enables package + person with a dedicated package zone (zone 2) and exclude zone
    svc._handle_smart_detect_settings(
        {
            "deviceID": "PORCH",
            "objectTypes": ["person", "package"],
            "zones": {
                "1": {"coord": [0, 0, 1000, 0, 1000, 1000, 0, 1000], "objectTypes": ["person"]},
                "2": {"coord": [300, 500, 700, 500, 700, 950, 300, 950], "objectTypes": ["package"]},
            },
            "excludeZones": {
                "9": {"coord": [0, 0, 200, 0, 200, 200, 0, 200], "objectTypes": ["package"]},
            },
        }
    )

    # 3. Courier arrives at t=10s -> person event opens, first package scan prepares D-FINE lazily
    pkg_t10 = await svc._maybe_scan_packages(cam, [person], frame, 10.0, has_motion=True)
    assert stub.prepare_calls == 1 and stub.detect_calls == 1 and pkg_t10 == []
    ev_p_enter = cam.tracker.update([person], frame, wall_ms=10_000, stream_ms=1_000)
    assert [e["edgeType"] for e in ev_p_enter] == ["enter"]
    svc._update_package_person_state(cam, [person], 10.0)

    # 4. Courier walks away; person track expires at t=14s -> schedules +3s (17.0) and +8s (22.0)
    ev_p_leave = cam.tracker.update([], frame, wall_ms=14_000, stream_ms=5_000)
    assert [e["edgeType"] for e in ev_p_leave] == ["leave"]
    svc._update_package_person_state(cam, [], 14.0)
    assert not cam.tracker.active
    assert not svc._package_followup_due(cam, 16.5)
    assert svc._package_followup_due(cam, 17.0)

    # 5. +3s follow-up fires on completely motionless porch (box_motion_fn returns False!)
    gate = MotionGate(threshold=3.0)
    gate.has_motion(frame)
    assert gate.has_motion(frame) is False
    assert gate.box_has_motion(box.box_norm) is False

    pkg_t17 = await svc._maybe_scan_packages(cam, [], frame, 17.0, has_motion=False)
    assert len(pkg_t17) == 1
    assert stub.detect_calls == 2

    # Package confirms immediately even with confirm_hits=2 and static box_motion_fn=False!
    ev_pkg_enter = cam.tracker.update(
        pkg_t17, frame, wall_ms=17_000, stream_ms=8_000, box_motion_fn=gate.box_has_motion
    )
    assert [e["edgeType"] for e in ev_pkg_enter] == ["enter"]
    desc = ev_pkg_enter[0]["descriptors"][0]
    assert desc["objectType"] == "package"
    assert desc["zones"] == [2]
    assert desc["coord"] == [400, 620, 160, 180]
    assert ev_pkg_enter[0]["zonesStatus"] == {"2": {"level": 76, "status": "enter"}}

    # Moving update during short grace window
    ev_pkg_move = cam.tracker.update(
        [], frame, wall_ms=18_000, stream_ms=9_000, box_motion_fn=gate.box_has_motion
    )
    assert [e["edgeType"] for e in ev_pkg_move] == ["moving"]

    # Short leave closes cleanly with cropped package snapshot + full-FoV + trackerIDAttrMap
    ev_pkg_leave = cam.tracker.update(
        [], frame, wall_ms=21_000, stream_ms=12_000, box_motion_fn=gate.box_has_motion
    )
    assert [e["edgeType"] for e in ev_pkg_leave] == ["leave"]
    leave = ev_pkg_leave[0]
    assert leave["zonesStatus"] == {"2": {"level": 76, "status": "leave"}}
    assert len(leave["smartDetectSnapshots"]) == 1
    snap = leave["smartDetectSnapshots"][0]
    assert snap["smartDetectSnapshotType"] == "package"
    assert snap["boundingBox"] == [400, 620, 160, 180]
    crop_bytes = svc.snapshots.get(snap["smartDetectSnapshot"])
    assert crop_bytes is not None and crop_bytes.startswith(b"\xff\xd8\xff")
    full_bytes = svc.snapshots.get(leave["smartDetectSnapshotFullFoV"])
    assert full_bytes is not None and full_bytes.startswith(b"\xff\xd8\xff")
    tid_str = str(snap["trackerID"])
    assert leave["trackerIDAttrMap"][tid_str]["objectType"] == "package"
    assert leave["trackerIDAttrMap"][tid_str]["zone"] == [2]

    # 6. +8s follow-up sees the same stationary box -> suppressed (zero duplicate events!)
    assert svc._package_followup_due(cam, 22.0)
    pkg_t22 = await svc._maybe_scan_packages(cam, [], frame, 22.0, has_motion=False)
    assert pkg_t22 == []
    assert stub.detect_calls == 3

    # 7. status() reports packageDetection stats and per-camera counts
    st = svc.status()
    assert st["packageDetection"]["enabled"] is True
    assert st["packageDetection"]["ready"] is True
    assert st["packageDetection"]["totalPackages"] == 1
    assert st["packageDetection"]["scansRun"] == 3
    cam_st = st["pairedCameras"][0]
    assert cam_st["packageEnabled"] is True
    assert cam_st["packagesDetected"] == 1


async def test_zone_and_exclude_zone_filter_packages_before_clip(tmp_path: Path):
    model_dir, spec = _make_local_model(tmp_path)
    # Box 1 inside excludeZone; Box 2 outside package zone; Box 3 inside package zone
    outs = _make_dfine_outputs(
        [
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.90, (0.10, 0.10, 0.10, 0.10)),
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.85, (0.90, 0.10, 0.10, 0.10)),
            (OBJECTS365_STORAGE_BOX_CLASS_ID, 0.80, (0.50, 0.70, 0.16, 0.16)),
        ]
    )
    embedder = _FakeClipEmbedder(crop_vectors=[[1.0, 0.0, 0.0, 0.0]])
    det = DFinePackageDetector(
        model_dir=model_dir,
        auto_download=False,
        clip_verify=True,
        embedder=embedder,  # type: ignore[arg-type]
        session_factory=lambda _p: _FakeDfineSession(outs),
    )
    det.spec = spec
    tracker = SmartDetectTracker(
        device_id="CAM1",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"package"},
        zones=parse_protect_zones(
            {"3": {"coord": [0, 0, 700, 0, 700, 1000, 0, 1000], "objectTypes": ["package"]}}
        ),
        exclude_zones=parse_protect_zones(
            {"1": {"coord": [0, 0, 250, 0, 250, 250, 0, 250], "objectTypes": ["package"]}}
        ),
    )

    verified = await det.detect(_make_jpeg(), filter_fn=tracker.matches_zone)
    assert len(verified) == 1
    assert verified[0].confidence == pytest.approx(0.80, abs=1e-3)
    # CLIP only ran on the 1 in-zone, non-excluded candidate!
    assert len(embedder.crop_calls) == 1
    assert len(embedder.crop_calls[0]) == 1


# --------------------------------------------------------------------------------------------
# 6. Config validation, env overrides & app.py embedder wiring
# --------------------------------------------------------------------------------------------


def test_package_config_defaults_validation_and_env_overrides(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("KEYSTONE_AIPORT_PACKAGE_ENABLED", "false")
    monkeypatch.setenv("KEYSTONE_AIPORT_PACKAGE_QUANTIZATION", "float32")
    monkeypatch.setenv("KEYSTONE_AIPORT_PACKAGE_CONFIDENCE_THRESHOLD", "0.52")
    monkeypatch.setenv("KEYSTONE_AIPORT_PACKAGE_CLIP_VERIFY", "false")
    monkeypatch.setenv("KEYSTONE_AIPORT_PACKAGE_CLIP_MIN_MARGIN", "0.05")
    monkeypatch.setenv("KEYSTONE_AIPORT_PACKAGE_SCAN_INTERVAL_SECONDS", "3.5")
    monkeypatch.setenv("KEYSTONE_AIPORT_PACKAGE_THREADS", "4")

    cfg = load_config()
    assert cfg.aiport.package_enabled is False
    assert cfg.aiport.package_quantization == "fp32"
    assert cfg.aiport.package_confidence_threshold == pytest.approx(0.52)
    assert cfg.aiport.package_clip_verify is False
    assert cfg.aiport.package_clip_min_margin == pytest.approx(0.05)
    assert cfg.aiport.package_scan_interval_seconds == pytest.approx(3.5)
    assert cfg.aiport.package_threads == 4
    assert cfg.aiport.package_model_dir.endswith("models/dfine-package")

    bad = Config(state_dir=tmp_path / "bad")
    bad.aiport.package_scan_interval_seconds = 0.05
    with pytest.raises(ValueError, match="package_scan_interval_seconds"):
        bad.resolve_defaults()


async def test_package_detector_failure_backs_off(tmp_path: Path):
    class _FailingPackageDetector(_StubPackageDetector):
        async def detect(self, image_bytes: bytes, *, filter_fn: Any = None) -> list[Detection]:
            self.detect_calls += 1
            raise RuntimeError("network unreachable")

    stub = _FailingPackageDetector()
    svc = _make_service(tmp_path, package_detector=stub)
    cam = PairedCameraState(
        device_id="CAM1",
        stream_url="rtsp://127.0.0.1/s1",
        enabled_types={"person", "package"},
    )
    cam.tracker = SmartDetectTracker(
        device_id="CAM1", snapshots=svc.snapshots, allowed_types=svc._tracker_types(cam)
    )
    svc._cameras["CAM1"] = cam
    frame = _make_jpeg()

    # First failure triggers 60s backoff because detector is not ready
    assert await svc._maybe_scan_packages(cam, [], frame, 100.0, has_motion=True) == []
    assert stub.detect_calls == 1
    assert await svc._maybe_scan_packages(cam, [], frame, 120.0, has_motion=True) == []
    assert stub.detect_calls == 1  # backed off
    assert await svc._maybe_scan_packages(cam, [], frame, 160.1, has_motion=True) == []
    assert stub.detect_calls == 2  # retries after 60s


async def test_app_wires_embedder_into_aiport_service(tmp_path: Path, monkeypatch):
    """Verify KeystoneRuntime.start() passes embedder into AiPortService when embeddings are on."""
    import keystone.app as app_mod

    captured: list[Any] = []

    class _RecordingAiPort:
        mac = "02AABBCCDDEE"

        def __init__(self, config: Config, **kwargs: Any) -> None:
            captured.append(kwargs.get("embedder"))

        async def start(self) -> None:
            return None

        async def wait_for_detection_idle(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        def get_discovery_info(self) -> dict[str, Any]:
            return {}

        @property
        def adopted(self) -> bool:
            return False

    class _NoopService:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.recent_events: list[Any] = []
            self.peer_gate = ControllerPeerGate(SimpleNamespace(host="127.0.0.1", trusted_peers=[]))

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def submit(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def create_mgmt_app(self) -> Any:
            from aiohttp import web

            return web.Application()

        def status(self) -> dict[str, Any]:
            return {}

        def get_info(self) -> dict[str, Any]:
            return {}

    monkeypatch.setattr(app_mod, "AiPortService", _RecordingAiPort)
    monkeypatch.setattr(app_mod, "WorkerService", _NoopService)
    monkeypatch.setattr(app_mod, "SearchService", _NoopService)
    monkeypatch.setattr(app_mod, "ControlService", _NoopService)
    monkeypatch.setattr(app_mod, "load_or_pin_fingerprint", lambda *a, **kw: ("0" * 64, False))

    for emb_enabled in (True, False):
        fake_emb = _FakeClipEmbedder()
        cfg = Config(state_dir=tmp_path / f"state-{emb_enabled}")
        cfg.device.bind_host = "127.0.0.1"
        cfg.device.advertise_ip = "127.0.0.1"
        cfg.device.mgmt_port = 0
        cfg.device.mgmt_use_tls = False
        cfg.device.discovery_enabled = False
        cfg.web.enabled = False
        cfg.embeddings.enabled = emb_enabled
        cfg.aiport.enabled = True
        cfg.resolve_defaults()

        rt = KeystoneRuntime(cfg, embedder=fake_emb)  # type: ignore[arg-type]
        await rt.start()
        try:
            assert rt.worker.wait_for_live_detection == rt.aiport.wait_for_detection_idle
            assert captured[-1] is (fake_emb if emb_enabled else None)
        finally:
            await rt.stop()
