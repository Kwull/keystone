"""Local license plate recognition (plate detector + plate OCR) for native UniFi Protect LPR.

Pure ONNX pipeline (``onnxruntime`` + ``numpy`` + ``Pillow``), shared by the AI Key worker
(``supportLicensePlateRecognition`` / ``recognize-anything`` ``lpr`` multipart part) and the
virtual AI Port (``EventSmartDetect`` vehicle ``matchedName``).

Models (both permissively licensed, downloaded at runtime, SHA-256 pinned, never in git):

* Plate detector: YOLOX (Megvii-BaseDetection/YOLOX, Apache-2.0) single-class plate detectors.
  ``yolox_tiny`` = open-lpr ``plate_yolox_tiny_640.onnx`` (faisalthaheem/open-lpr-models,
  Apache-2.0, trained with the YOLOX codebase; Ultralytics/GPL YOLO code is not used).
  ``yolox_s`` = Autolane ``yolox_plates_s.onnx`` (autolane/yolox-s-alpr, Apache-2.0, YOLOX-S
  fine-tuned on ~20k US plates).
* Plate OCR: fast-plate-ocr ``cct-*-v2-global`` (ankandrew/fast-plate-ocr, MIT): fixed 10-slot
  classifier over ``0-9A-Z_``; input uint8 RGB NHWC ``[N, 64, 128, 3]``; outputs ``plate``
  ``[N, 10, 37]`` softmax probabilities and ``region`` ``[N, 66]``.

The YOLOv9 plate detectors from ankandrew/open-image-models are intentionally NOT used: their
maintainer confirmed they were trained/exported with a fork of the GPL-3.0 WongKinYiu/yolov9 code.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import time
import urllib.request
from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from .config import AccelerationConfig, LprConfig

from .enhancer import enhance_plate_crop, laplacian_variance
from .imaging import open_image
from .ort_runtime import create_onnx_session, session_provider_label

LOG = logging.getLogger(__name__)

USER_AGENT = "keystone-lpr/1.0"

# Plate snapshot tracker IDs uploaded in the ``lpr`` multipart part. Kept far away from Protect's
# own tracker IDs, the ``ram`` searchSnapshots keys, and face snapshots (910_000+).
LPR_TRACKER_ID_BASE = 920_000
# AI Port stops re-scanning a vehicle track once a read at least this confident is locked in.
LPR_LOCK_CONFIDENCE = 0.88
LPR_TOP_K = 3


@dataclass(frozen=True)
class LprModelSpec:
    key: str
    filename: str
    url: str
    sha256: str
    size: int
    license: str
    source: str
    input_size: int = 640
    decoded: bool = True  # YOLOX export already applied grid/stride decoding


# --------------------------------------------------------------------------------------------
# Pinned plate detectors. Hugging Face ``resolve/<commit>`` URLs are immutable.
# --------------------------------------------------------------------------------------------
_OPEN_LPR_COMMIT = "aed0df35ec2891c5a90437041ebeadb592cc516b"
_AUTOLANE_COMMIT = "72332940134a1afd244576e09f84dc8fe94414a2"

PLATE_DETECTORS: dict[str, LprModelSpec] = {
    "yolox_tiny": LprModelSpec(
        key="yolox_tiny",
        filename="plate_yolox_tiny_640.onnx",
        url=(
            "https://huggingface.co/faisalthaheem/open-lpr-models/resolve/"
            f"{_OPEN_LPR_COMMIT}/onnx/plate_yolox_tiny_640.onnx"
        ),
        sha256="e5350bb2152eb44fa129b2438d1e39bbbf3c27accfe51cd893ce6e17d028d0b9",
        size=20_183_226,
        license="Apache-2.0",
        source=f"faisalthaheem/open-lpr-models@{_OPEN_LPR_COMMIT[:12]}",
        decoded=True,
    ),
    "yolox_s": LprModelSpec(
        key="yolox_s",
        filename="yolox_plates_s.onnx",
        url=(
            "https://huggingface.co/autolane/yolox-s-alpr/resolve/"
            f"{_AUTOLANE_COMMIT}/yolox_plates_s.onnx"
        ),
        sha256="f9302f8c9a951861cf5e1266951d3962ce299b6636e73fa32032ffe38fe90ee7",
        size=35_753_707,
        license="Apache-2.0",
        source=f"autolane/yolox-s-alpr@{_AUTOLANE_COMMIT[:12]}",
        decoded=False,
    ),
}

# --------------------------------------------------------------------------------------------
# Pinned plate OCR models (GitHub release assets, immutability enforced by SHA-256; the digests
# match the release's published asset digests).
# --------------------------------------------------------------------------------------------
_FPO_RELEASE = "https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates"

PLATE_OCR_MODELS: dict[str, LprModelSpec] = {
    "cct_s_v2": LprModelSpec(
        key="cct_s_v2",
        filename="cct_s_v2_global.onnx",
        url=f"{_FPO_RELEASE}/cct_s_v2_global.onnx",
        sha256="384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b",
        size=5_262_230,
        license="MIT",
        source="ankandrew/fast-plate-ocr@arg-plates",
    ),
    "cct_xs_v2": LprModelSpec(
        key="cct_xs_v2",
        filename="cct_xs_v2_global.onnx",
        url=f"{_FPO_RELEASE}/cct_xs_v2_global.onnx",
        sha256="8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44",
        size=3_344_292,
        license="MIT",
        source="ankandrew/fast-plate-ocr@arg-plates",
    ),
}

# cct_*_v2_global_plate_config.yaml (identical for s/xs)
OCR_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
OCR_PAD_CHAR = "_"
OCR_MAX_SLOTS = 10
OCR_IMG_H = 64
OCR_IMG_W = 128

DEFAULT_DETECTOR = "yolox_tiny"
DEFAULT_OCR_MODEL = "cct_s_v2"


def normalize_detector(name: str) -> str:
    key = (name or DEFAULT_DETECTOR).strip().lower().replace("-", "_")
    if key not in PLATE_DETECTORS:
        raise ValueError(f"lpr.detector must be one of {sorted(PLATE_DETECTORS)} (got {name!r})")
    return key


def normalize_ocr_model(name: str) -> str:
    key = (name or DEFAULT_OCR_MODEL).strip().lower().replace("-", "_")
    if key not in PLATE_OCR_MODELS:
        raise ValueError(f"lpr.ocr_model must be one of {sorted(PLATE_OCR_MODELS)} (got {name!r})")
    return key


# --------------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------------


def normalize_plate_text(raw: str, *, min_chars: int = 3, max_chars: int = 10) -> str:
    """Uppercase alphanumerics only; ``""`` for too-short/too-long or single-repeated-char noise."""
    text = "".join(ch for ch in str(raw or "").upper() if ch.isascii() and ch.isalnum())
    if not min_chars <= len(text) <= max_chars:
        return ""
    if len(set(text)) == 1:
        return ""
    return text


def plate_names_top_k(candidates: Sequence[tuple[str, float]]) -> list[str]:
    """Protect ``namesTopK``: flat ``[plate1, "0.920000", plate2, "0.051000", ...]`` (strings only)."""
    out: list[str] = []
    for name, conf in candidates:
        out.append(str(name))
        out.append(f"{float(conf):.6f}")
    return out


def plate_top_k_candidates(candidates: Sequence[tuple[str, float]]) -> list[dict[str, Any]]:
    """Protect ``topKCandidate``: ``[{"name": plate, "confidence": 0..1 float}, ...]``."""
    return [
        {"name": str(name), "confidence": round(float(conf), 6)} for name, conf in candidates
    ]


def plate_recognition_attrs(
    object_type: str,
    text: str,
    candidates: Sequence[tuple[str, float]],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attribute block understood by Protect's ``VehicleRecognizer`` (``matchedName`` etc.)."""
    attrs: dict[str, Any] = {
        "matchedName": text,
        "namesTopK": plate_names_top_k(candidates),
        "objectType": object_type,
        "topKCandidate": plate_top_k_candidates(candidates),
    }
    if extra:
        attrs.update(extra)
    return attrs


def decode_plate_slots(
    probs: np.ndarray,
    *,
    top_k: int = LPR_TOP_K,
    beam_width: int = 8,
    min_chars: int = 3,
    max_chars: int = 10,
) -> list[tuple[str, float]]:
    """Beam-search the per-slot softmax ``[slots, len(alphabet)]`` into top-K plate strings.

    Confidence is the geometric mean of the chosen slot probabilities (pad slots included,
    so the predicted *length* is part of the confidence). Candidates that normalize to the
    same text are merged (highest confidence wins); invalid strings are dropped.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != len(OCR_ALPHABET):
        raise ValueError(f"unexpected OCR output shape {p.shape}")
    logp = np.log(np.clip(p, 1e-9, 1.0))
    beams: list[tuple[float, str]] = [(0.0, "")]
    per_slot = min(len(OCR_ALPHABET), max(2, beam_width))
    for slot in range(p.shape[0]):
        top = np.argsort(-logp[slot])[:per_slot]
        grown = [(score + float(logp[slot, ci]), seq + OCR_ALPHABET[ci]) for score, seq in beams for ci in top]
        grown.sort(key=lambda b: -b[0])
        beams = grown[:beam_width]
    n_slots = max(1, p.shape[0])
    merged: dict[str, float] = {}
    for score, seq in beams:
        text = normalize_plate_text(seq.replace(OCR_PAD_CHAR, ""), min_chars=min_chars, max_chars=max_chars)
        if not text:
            continue
        conf = math.exp(score / n_slots)
        if conf > merged.get(text, -1.0):
            merged[text] = conf
    ranked = sorted(merged.items(), key=lambda kv: -kv[1])
    return [(t, float(c)) for t, c in ranked[: max(1, top_k)]]


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------


@dataclass
class PlateDetection:
    text: str
    confidence: float  # OCR confidence 0..1
    det_score: float  # plate detector score 0..1
    box_norm: tuple[float, float, float, float]  # x1, y1, x2, y2 in 0..1 of the full frame
    box_1000: tuple[int, int, int, int]  # x, y, w, h in Protect 0..1000 coords
    candidates: list[tuple[str, float]] = field(default_factory=list)
    crop_jpeg: bytes = b""
    timestamp_ms: int | None = None
    vehicle_tracker_id: int | None = None
    crop_quality: float | None = None  # measured before thumbnail compression or enhancement

    def to_dict(self) -> dict[str, Any]:
        return {
            "plate": self.text,
            "confidence": round(self.confidence, 4),
            "detScore": round(self.det_score, 4),
            "coord": list(self.box_1000),
            "candidates": [[t, round(c, 4)] for t, c in self.candidates],
            "timestamp": self.timestamp_ms,
            "vehicleTrackerId": self.vehicle_tracker_id,
        }


_SERIAL_FORMAT = re.compile(r"(?:[0-9][A-Z]{3}[0-9]{3}|[0-9][A-Z]{2}[0-9]{4}|[0-9][A-Z][0-9]{5}|[A-Z]{3}[0-9]{4})")
_CONFUSABLE = dict(zip("0O1I8B5S2Z6G", "O0I1B8S5Z2G6", strict=True))


def _crop_quality(crop: Image.Image) -> float:
    # Saturating factors keep very large crops or compression noise from dominating.
    sharpness = min(1.0, math.sqrt(laplacian_variance(crop) / 400))
    area = min(1.0, math.sqrt(crop.width * crop.height / (140 * 36)))
    return (0.25 + 0.75 * sharpness) * (0.25 + 0.75 * area)


def _vote_weight(read: PlateDetection) -> float:
    quality = read.crop_quality
    if quality is None and read.crop_jpeg:
        try:
            with Image.open(BytesIO(read.crop_jpeg)) as crop:
                quality = _crop_quality(crop)
        except OSError:
            pass
    return read.det_score * read.confidence * (quality if quality is not None else 0.25)


def _disambiguate(text: str, slots: list[Counter[str]]) -> str:
    """Break a close, evidenced one-character tie only for a unique standard serial."""
    if _SERIAL_FORMAT.fullmatch(text):
        return text
    corrections = []
    for i, char in enumerate(text):
        alt = _CONFUSABLE.get(char)
        if not alt or not slots[i][alt] or slots[i][alt] < 0.8 * max(slots[i].values()):
            continue
        corrected = text[:i] + alt + text[i + 1:]
        if _SERIAL_FORMAT.fullmatch(corrected):
            corrections.append(corrected)
    return corrections[0] if len(corrections) == 1 else text


def _consensus(votes: Sequence[tuple[PlateDetection, float]]) -> PlateDetection | None:
    if not votes:
        return None
    lengths = Counter()
    for read, weight in votes:
        lengths[len(read.text)] += weight
    length = max(lengths, key=lengths.get)
    group = [(read, w) for read, w in votes if len(read.text) == length]
    totals: Counter[str] = Counter()
    slots: list[Counter[str]] = [Counter() for _ in range(length)]
    # Keep beam alternatives out of the independent frame count and the majority vote.
    alternatives: list[Counter[str]] = [Counter() for _ in range(length)]
    for read, weight in group:
        totals[read.text] += weight
        for i, char in enumerate(read.text):
            slots[i][char] += weight
        for alt, confidence in read.candidates:
            if len(alt) != length or alt == read.text:
                continue
            diff = [i for i in range(length) if read.text[i] != alt[i]]
            if len(diff) == 1 and _CONFUSABLE.get(read.text[diff[0]]) == alt[diff[0]]:
                # Beam scores are geometric means over ten slots. Undo the root so
                # a very unlikely slot can't masquerade as a close whole-string score.
                ratio = min(1.0, confidence / read.confidence) ** OCR_MAX_SLOTS
                alternatives[diff[0]][alt[diff[0]]] += weight * ratio

    whole = max(totals, key=totals.get)
    chars = list(whole)
    for i, slot in enumerate(slots):
        char, support = slot.most_common(1)[0]
        if support > lengths[length] / 2:
            chars[i] = char
        slot.update(alternatives[i])
    text = _disambiguate("".join(chars), slots)

    # Keep a real observation's crop, timestamp and geometry together. Prefer an
    # exact read, or the closest supporting frame for a reconstructed string.
    def matches(read: PlateDetection) -> int:
        return sum(a == b for a, b in zip(read.text, text, strict=True))

    best, _ = max(group, key=lambda pair: (matches(pair[0]), pair[1]))
    agreement = sum(w * matches(read) / length for read, w in group) / sum(lengths.values())
    confidence = best.confidence * agreement
    # Modest, bounded corroboration bonus for repeated independent whole-string reads.
    exact = sum(read.text == text for read, _ in group)
    share = totals[text] / sum(lengths.values())
    if exact >= 2 and share > 0.5:
        confidence = best.confidence + (1 - best.confidence) * share * min(0.45, (exact - 1) * 0.20)
    confidence = min(1.0, confidence)
    candidates: dict[str, float] = {}
    for read, _ in votes:
        for name, score in [(read.text, read.confidence), *read.candidates]:
            candidates[name] = max(score, candidates.get(name, 0.0))
    ranked = sorted(candidates.items(), key=lambda item: -item[1])
    top = [(text, confidence)] + [(alt, c) for alt, c in ranked if alt != text][:LPR_TOP_K - 1]
    return replace(best, text=text, confidence=confidence, candidates=top)


def aggregate_plate_reads(reads: Iterable[PlateDetection]) -> PlateDetection | None:
    """Vote observations of one vehicle, one read per frame. Return None without evidence."""
    votes = [(read, _vote_weight(read)) for read in reads if read.text]
    return _consensus([(read, w) for read, w in votes if w > 0])


class PlateVoteTracker:
    """Rolling window for one tracked vehicle. Call add once per frame."""

    def __init__(self, max_reads: int = 16) -> None:
        if max_reads < 1:
            raise ValueError("max_reads must be positive")
        self._votes: deque[tuple[PlateDetection, float]] = deque(maxlen=max_reads)

    def add(self, read: PlateDetection) -> None:
        weight = _vote_weight(read)
        if read.text and weight > 0:
            self._votes.append((read, weight))

    def consensus(self) -> PlateDetection | None:
        return _consensus(list(self._votes))


@dataclass
class PlateEventResult:
    plates: list[PlateDetection] = field(default_factory=list)
    frames_scanned: int = 0
    detections: int = 0
    infer_ms: int = 0
    pre_process_ms: int = 0
    elapsed_ms: int = 0

    @property
    def best(self) -> PlateDetection | None:
        return max(self.plates, key=lambda p: p.confidence, default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "framesScanned": self.frames_scanned,
            "detections": self.detections,
            "plates": [p.to_dict() for p in self.plates],
            "elapsedMs": self.elapsed_ms,
        }


# --------------------------------------------------------------------------------------------
# Model download / verification
# --------------------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def ensure_lpr_model(
    spec: LprModelSpec,
    model_dir: Path,
    *,
    auto_download: bool,
    downloader: Callable[[str, Path], None] | None = None,
) -> Path:
    """Return a SHA-256-verified model path, downloading atomically (``.part`` -> rename)."""
    target = Path(model_dir) / spec.filename
    if target.is_file():
        digest = _sha256_file(target)
        if digest == spec.sha256:
            return target
        LOG.warning("LPR model %s has unexpected SHA-256 %s; re-fetching", target, digest)
        target.unlink()
    if not auto_download:
        raise FileNotFoundError(f"Missing LPR model {target} (lpr.auto_download is false)")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    LOG.info("Downloading LPR model %s -> %s", spec.url, target)
    try:
        (downloader or _download)(spec.url, part)
        digest = _sha256_file(part)
        if digest != spec.sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {spec.filename}: got {digest}, expected {spec.sha256}"
            )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


# --------------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------------


def _norm_box(box: Sequence[float]) -> tuple[float, float, float, float] | None:
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    x1, x2 = max(0.0, min(x1, x2)), min(1.0, max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(1.0, max(y1, y2))
    if x2 - x1 <= 0.0 or y2 - y1 <= 0.0:
        return None
    return x1, y1, x2, y2


def _pad_box(box: tuple[float, float, float, float], pad_x: float, pad_y: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    dx = (x2 - x1) * pad_x
    dy = (y2 - y1) * pad_y
    return max(0.0, x1 - dx), max(0.0, y1 - dy), min(1.0, x2 + dx), min(1.0, y2 + dy)


def _box_to_1000(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x = min(999, max(0, int(round(x1 * 1000.0))))
    y = min(999, max(0, int(round(y1 * 1000.0))))
    w = max(1, min(1000 - x, int(round((x2 - x1) * 1000.0))))
    h = max(1, min(1000 - y, int(round((y2 - y1) * 1000.0))))
    return x, y, w, h


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _px_box(box: tuple[float, float, float, float], w: int, h: int) -> tuple[int, int, int, int]:
    x1 = int(math.floor(box[0] * w))
    y1 = int(math.floor(box[1] * h))
    x2 = max(x1 + 1, int(math.ceil(box[2] * w)))
    y2 = max(y1 + 1, int(math.ceil(box[3] * h)))
    return x1, y1, min(w, x2), min(h, y2)


# --------------------------------------------------------------------------------------------
# Recognizer
# --------------------------------------------------------------------------------------------

_VEHICLE_PAD = 0.06
_PLATE_PAD_X = 0.06
_PLATE_PAD_Y = 0.10
_PLATE_NMS_IOU = 0.4
_MAX_PLATES_PER_REGION = 3
_MIN_ASPECT = 0.8  # w/h; motorcycle plates are close to square
_MAX_ASPECT = 6.5
_CROP_JPEG_MAX_SIDE = 320

FrameInput = tuple[int | None, bytes, Sequence[tuple[int, tuple[float, float, float, float]]]]


class LicensePlateRecognizer:
    """Shared plate detector + OCR. One instance serves both the AI Key worker and the AI Port."""

    def __init__(
        self,
        config: LprConfig,
        *,
        acceleration: AccelerationConfig | None = None,
        session_factory: Callable[[Path, int], Any] | None = None,
        downloader: Callable[[str, Path], None] | None = None,
    ) -> None:
        self.config = config
        self.acceleration = acceleration
        self.detector_spec = PLATE_DETECTORS[normalize_detector(getattr(config, "detector", DEFAULT_DETECTOR))]
        self.ocr_spec = PLATE_OCR_MODELS[normalize_ocr_model(getattr(config, "ocr_model", DEFAULT_OCR_MODEL))]
        self.model_dir = Path(config.model_dir) if config.model_dir else Path("./state/models/lpr")
        self._session_factory = session_factory
        self._downloader = downloader
        self._det_session: Any = None
        self._ocr_session: Any = None
        self._det_input = "images"
        self._ocr_input = "input"
        self._grids: np.ndarray | None = None
        self._strides: np.ndarray | None = None
        self._prepare_lock = asyncio.Lock()
        self._infer_sem = asyncio.Semaphore(1)  # bound CPU: one LPR inference at a time
        self.last_error: str | None = None
        self.frames_scanned = 0
        self.plates_detected = 0
        self.plates_recognized = 0
        self.events_analyzed = 0
        self.last_infer_ms = 0

    # ---------------------------------------------------------------- lifecycle

    @property
    def ready(self) -> bool:
        return self._det_session is not None and self._ocr_session is not None

    @property
    def detector_provider(self) -> str:
        return session_provider_label(self._det_session) if self._det_session is not None else "unloaded"

    @property
    def ocr_provider(self) -> str:
        return session_provider_label(self._ocr_session) if self._ocr_session is not None else "unloaded"

    def _load_verified(
        self,
        spec: LprModelSpec,
        *,
        label: str,
        allow_coreml: bool = False,
        allow_migraphx: bool = False,
    ) -> Any:
        path = ensure_lpr_model(
            spec, self.model_dir, auto_download=bool(self.config.auto_download), downloader=self._downloader
        )
        # Re-verify immediately before load so a file swapped after the check is never trusted.
        digest = _sha256_file(path)
        if digest != spec.sha256:
            raise RuntimeError(f"SHA-256 mismatch for {path}: got {digest}, expected {spec.sha256}")
        threads = max(1, int(self.config.threads))
        if self._session_factory is not None:
            return self._session_factory(path, threads)
        sess, _ = create_onnx_session(
            path,
            threads=threads,
            acceleration=self.acceleration,
            allow_openvino=True,
            allow_cuda=True,
            allow_migraphx=allow_migraphx,
            allow_coreml=allow_coreml,
            label=label,
        )
        return sess

    def _load_sync(self) -> None:
        det = self._load_verified(
            self.detector_spec,
            label=f"lpr:det:{self.detector_spec.key}",
            # OCR batches a varying number of plates, and MIGraphX recompiles for each shape
            allow_migraphx=True,
            allow_coreml=self.acceleration is not None and self.acceleration.coreml_compute_units == "ALL",
        )
        ocr = self._load_verified(
            self.ocr_spec, label=f"lpr:ocr:{self.ocr_spec.key}"
        )
        det_inputs = det.get_inputs()
        ocr_inputs = ocr.get_inputs()
        if len(det_inputs) != 1 or len(ocr_inputs) != 1:
            raise RuntimeError("Unexpected LPR model inputs")
        self._det_input = det_inputs[0].name
        self._ocr_input = ocr_inputs[0].name
        if not self.detector_spec.decoded:
            from .aiport_detector import _build_yolox_grids

            self._grids, self._strides = _build_yolox_grids(self.detector_spec.input_size)
        self._det_session = det
        self._ocr_session = ocr

    async def prepare(self) -> None:
        async with self._prepare_lock:
            if self.ready:
                return
            try:
                await asyncio.to_thread(self._load_sync)
                self.last_error = None
                LOG.info(
                    "License plate recognition ready (detector=%s [%s], ocr=%s [%s], %d threads)",
                    self.detector_spec.key,
                    self.detector_provider,
                    self.ocr_spec.key,
                    self.ocr_provider,
                    max(1, int(self.config.threads)),
                )
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise

    # ---------------------------------------------------------------- inference

    def _detect_plates_raw(self, rgb: Image.Image) -> list[tuple[tuple[float, float, float, float], float]]:
        """Run the plate detector on an RGB crop; return ((x1,y1,x2,y2) in crop px, score)."""
        size = self.detector_spec.input_size
        w, h = rgb.size
        ratio = min(size / w, size / h)
        nw, nh = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
        resized = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
        # Official YOLOX preprocessing: BGR, 0..255 float32, top-left letterbox padded with 114
        canvas = np.full((size, size, 3), 114.0, dtype=np.float32)
        canvas[:nh, :nw, :] = np.asarray(resized, dtype=np.float32)[:, :, ::-1]
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...])
        raw = np.asarray(self._det_session.run(None, {self._det_input: blob})[0], dtype=np.float32)
        if raw.ndim != 3 or raw.shape[-1] < 6:
            raise RuntimeError(f"Unexpected plate detector output shape {raw.shape}")
        pred = raw[0].copy()
        if not self.detector_spec.decoded:
            assert self._grids is not None and self._strides is not None
            pred[:, :2] = (pred[:, :2] + self._grids[0]) * self._strides[0]
            pred[:, 2:4] = np.exp(np.clip(pred[:, 2:4], -10.0, 10.0)) * self._strides[0]
        scores = pred[:, 4] * pred[:, 5:].max(axis=1)
        keep = np.nonzero(scores >= float(self.config.min_det_score))[0]
        if keep.size == 0:
            return []
        order = keep[np.argsort(-scores[keep])]
        out: list[tuple[tuple[float, float, float, float], float]] = []
        for i in order:
            cx, cy, bw, bh = (float(v) for v in pred[i, :4])
            box = (
                max(0.0, (cx - bw / 2) / ratio),
                max(0.0, (cy - bh / 2) / ratio),
                min(float(w), (cx + bw / 2) / ratio),
                min(float(h), (cy + bh / 2) / ratio),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if any(_iou(box, kept) > _PLATE_NMS_IOU for kept, _ in out):
                continue
            out.append((box, float(scores[i])))
            if len(out) >= _MAX_PLATES_PER_REGION:
                break
        return out

    def _ocr(self, crops: list[Image.Image]) -> list[list[tuple[str, float]]]:
        batch = np.stack(
            [
                np.asarray(c.resize((OCR_IMG_W, OCR_IMG_H), Image.Resampling.BILINEAR), dtype=np.uint8)
                for c in crops
            ]
        )
        outputs = self._ocr_session.run(None, {self._ocr_input: batch})
        probs = np.asarray(outputs[0], dtype=np.float32)
        if probs.ndim != 3 or probs.shape[1:] != (OCR_MAX_SLOTS, len(OCR_ALPHABET)):
            raise RuntimeError(f"Unexpected plate OCR output shape {probs.shape}")
        return [
            decode_plate_slots(
                p,
                min_chars=int(self.config.min_plate_chars),
                max_chars=int(self.config.max_plate_chars),
            )
            for p in probs
        ]

    def detect_plates_in_frame_sync(
        self,
        image_bytes: bytes,
        vehicle_regions: Sequence[tuple[float, float, float, float]] | None = None,
        *,
        timestamp_ms: int | None = None,
        vehicle_tracker_ids: Sequence[int | None] | None = None,
    ) -> list[PlateDetection]:
        """Detect + read plates inside each vehicle region (or the full frame when none)."""
        if not self.ready:
            raise RuntimeError("License plate recognizer is not prepared")
        with open_image(image_bytes) as img:
            frame = img.convert("RGB")
        fw, fh = frame.size
        if fw <= 1 or fh <= 1:
            return []
        regions: list[tuple[tuple[float, float, float, float], int | None]] = []
        if vehicle_regions:
            tids = list(vehicle_tracker_ids or [])
            for idx, raw in enumerate(vehicle_regions):
                box = _norm_box(raw)
                if box is not None:
                    regions.append((_pad_box(box, _VEHICLE_PAD, _VEHICLE_PAD), tids[idx] if idx < len(tids) else None))
        else:
            regions.append(((0.0, 0.0, 1.0, 1.0), None))

        found: list[tuple[tuple[float, float, float, float], float, int | None]] = []
        for region, tid in regions:
            rx1, ry1, rx2, ry2 = _px_box(region, fw, fh)
            if rx2 - rx1 < 16 or ry2 - ry1 < 16:
                continue
            crop = frame.crop((rx1, ry1, rx2, ry2))
            for (bx1, by1, bx2, by2), score in self._detect_plates_raw(crop):
                box_px = (rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2)
                pw, ph = box_px[2] - box_px[0], box_px[3] - box_px[1]
                if min(pw, ph) < int(self.config.min_plate_px) or not _MIN_ASPECT <= pw / ph <= _MAX_ASPECT:
                    continue
                norm = (box_px[0] / fw, box_px[1] / fh, box_px[2] / fw, box_px[3] / fh)
                dup = next((i for i, f in enumerate(found) if _iou(f[0], norm) > _PLATE_NMS_IOU), None)
                if dup is not None:
                    if score > found[dup][1]:
                        found[dup] = (norm, score, found[dup][2] if found[dup][2] is not None else tid)
                    continue
                found.append((norm, score, tid))
        self.frames_scanned += 1
        if not found:
            return []
        self.plates_detected += len(found)

        crops: list[Image.Image] = []
        for norm, _score, _tid in found:
            padded = _pad_box(norm, _PLATE_PAD_X, _PLATE_PAD_Y)
            crops.append(frame.crop(_px_box(padded, fw, fh)))
        small = [i for i, crop in enumerate(crops) if crop.width < 140 or crop.height < 36]
        enhanced = [enhance_plate_crop(crops[i]) for i in small]
        batch_reads = self._ocr(crops + enhanced)
        reads = batch_reads[:len(crops)]
        for i, alt in zip(small, batch_reads[len(crops):], strict=True):
            if alt and (not reads[i] or alt[0][1] > reads[i][0][1]):
                reads[i] = alt

        out: list[PlateDetection] = []
        for (norm, score, tid), crop, cands in zip(found, crops, reads, strict=True):
            if not cands or cands[0][1] < float(self.config.min_ocr_confidence):
                continue
            thumb = crop.copy()
            thumb.thumbnail((_CROP_JPEG_MAX_SIDE, _CROP_JPEG_MAX_SIDE))
            buf = BytesIO()
            thumb.save(buf, format="JPEG", quality=90)
            out.append(
                PlateDetection(
                    text=cands[0][0],
                    confidence=cands[0][1],
                    det_score=score,
                    box_norm=norm,
                    box_1000=_box_to_1000(norm),
                    candidates=cands,
                    crop_jpeg=buf.getvalue(),
                    crop_quality=_crop_quality(crop),
                    timestamp_ms=timestamp_ms,
                    vehicle_tracker_id=tid,
                )
            )
        self.plates_recognized += len(out)
        return out

    async def _ensure_ready(self) -> None:
        if not self.ready:
            await self.prepare()

    async def detect_plates_in_frame(
        self,
        image_bytes: bytes,
        vehicle_regions: Sequence[tuple[float, float, float, float]] | None = None,
        *,
        timestamp_ms: int | None = None,
        vehicle_tracker_ids: Sequence[int | None] | None = None,
    ) -> list[PlateDetection]:
        await self._ensure_ready()
        async with self._infer_sem:
            started = time.monotonic()
            try:
                return await asyncio.to_thread(
                    self.detect_plates_in_frame_sync,
                    image_bytes,
                    vehicle_regions,
                    timestamp_ms=timestamp_ms,
                    vehicle_tracker_ids=vehicle_tracker_ids,
                )
            finally:
                self.last_infer_ms = round((time.monotonic() - started) * 1000)

    def analyze_frames_sync(self, frames: Sequence[FrameInput]) -> PlateEventResult:
        """Scan ``(ts, jpeg, [(vehicle_tracker_id, (x1,y1,x2,y2)), ...])`` frames; vote per vehicle.

        Reads are grouped per vehicle tracker (or per text when no tracker is known). Within a
        group, vote by detector, OCR and original crop quality. Later frames skip vehicles
        with a locked read (>= ``LPR_LOCK_CONFIDENCE``).
        """
        started = time.monotonic()
        result = PlateEventResult()
        votes: dict[int | str, list[PlateDetection]] = {}
        locked: set[int] = set()
        for ts, data, regions in list(frames)[: max(1, int(self.config.max_frames))]:
            todo = [(tid, box) for tid, box in regions if tid not in locked]
            if regions and not todo:
                continue
            try:
                dets = self.detect_plates_in_frame_sync(
                    data,
                    [box for _tid, box in todo] or None,
                    timestamp_ms=ts,
                    vehicle_tracker_ids=[tid for tid, _box in todo],
                )
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                LOG.debug("LPR frame failed: %s", exc)
                continue
            result.frames_scanned += 1
            result.detections += len(dets)
            # Nearby vehicles can yield multiple boxes inside the same padded ROI.
            # Each frame may contribute at most one observation per group.
            frame_best: dict[int | str, PlateDetection] = {}
            for det in dets:
                group = det.vehicle_tracker_id if det.vehicle_tracker_id is not None else f"text:{det.text}"
                if group not in frame_best or _vote_weight(det) > _vote_weight(frame_best[group]):
                    frame_best[group] = det
            for group, det in frame_best.items():
                votes.setdefault(group, []).append(det)
                if det.vehicle_tracker_id is not None and det.confidence >= LPR_LOCK_CONFIDENCE:
                    locked.add(det.vehicle_tracker_id)

        for reads in votes.values():
            winner = aggregate_plate_reads(reads)
            if winner is not None:
                result.plates.append(winner)
        result.plates.sort(key=lambda d: -d.confidence)
        result.elapsed_ms = round((time.monotonic() - started) * 1000)
        result.infer_ms = result.elapsed_ms
        self.events_analyzed += 1
        return result

    async def analyze_frames(self, frames: Sequence[FrameInput]) -> PlateEventResult:
        await self._ensure_ready()
        async with self._infer_sem:
            return await asyncio.to_thread(self.analyze_frames_sync, frames)

    async def recognize_frames_voted(
        self, frames: Iterable[bytes], *, vehicle_region: tuple[float, float, float, float] | None = None,
    ) -> PlateDetection | None:
        """Vote JPEG frames of the same vehicle, optionally within a normalized ROI.

        Frames containing multiple detections in the selected region are ambiguous and skipped.
        For multiple tracked vehicles with moving regions use analyze_frames instead.
        """
        reads = []
        for frame in frames:
            detections = await self.detect_plates_in_frame(frame, [vehicle_region] if vehicle_region else None)
            if len(detections) == 1:
                reads.append(detections[0])
        return aggregate_plate_reads(reads)

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "ready": self.ready,
            "nativeProtect": bool(self.config.native_protect),
            "detector": f"{self.detector_spec.key} ({self.detector_spec.source}, {self.detector_spec.license})",
            "ocr": f"{self.ocr_spec.key} ({self.ocr_spec.source}, {self.ocr_spec.license})",
            "detectorProvider": self.detector_provider,
            "ocrProvider": self.ocr_provider,
            "framesScanned": self.frames_scanned,
            "platesDetected": self.plates_detected,
            "platesRecognized": self.plates_recognized,
            "eventsAnalyzed": self.events_analyzed,
            "lastInferMs": self.last_infer_ms,
            "lastError": self.last_error,
        }


# --------------------------------------------------------------------------------------------
# Protect 7.4.112 ``lpr`` multipart part (lprInferenceSchema / saveLicensePlateRecognition)
# --------------------------------------------------------------------------------------------

_PROTECT_COLORS = {
    "black": "black", "white": "white", "gray": "gray", "grey": "gray", "silver": "gray",
    "red": "red", "maroon": "red", "blue": "blue", "navy": "blue", "green": "green",
    "yellow": "yellow", "gold": "yellow", "orange": "orange", "brown": "brown", "beige": "brown",
    "tan": "brown", "purple": "purple", "pink": "pink",
}  # fmt: skip
_PROTECT_VEHICLE_TYPES = {
    "car": "car", "sedan": "car", "suv": "car", "coupe": "car", "hatchback": "car",
    "wagon": "car", "convertible": "car", "crossover": "car", "truck": "truck",
    "pickup": "truck", "pickup truck": "truck", "van": "van", "minivan": "van",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "scooter": "motorcycle", "bus": "bus",
}  # fmt: skip


def vehicle_attrs_from_vlm(attributes: dict[str, Any] | None) -> dict[str, Any]:
    """Map VLM ``vehicle_color`` / ``vehicle_type`` onto Protect ``color`` / ``vehicleType``."""
    out: dict[str, Any] = {}
    if not attributes:
        return out
    color = str(attributes.get("vehicle_color") or "").strip().lower()
    if color in _PROTECT_COLORS:
        out["color"] = {"val": _PROTECT_COLORS[color], "confidence": 75}
    vtype = str(attributes.get("vehicle_type") or "").strip().lower()
    if vtype in _PROTECT_VEHICLE_TYPES:
        out["vehicleType"] = {"val": _PROTECT_VEHICLE_TYPES[vtype], "confidence": 75}
    return out


def build_lpr_inference_payload(
    camera_id: str,
    event_id: str,
    plates: Sequence[PlateDetection],
    *,
    infer_ms: int = 0,
    pre_process_ms: int = 0,
    elapsed_ms: int | None = None,
    vehicle_attrs: dict[int, dict[str, Any]] | None = None,
    now_ms: int | None = None,
    tracker_id_base: int = LPR_TRACKER_ID_BASE,
) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
    """Build the ``lpr`` JSON part + ``[(str(plate_tid), jpeg)]`` multipart image parts.

    ``lprAttrs`` carries both the existing vehicle tracker (``objectType: "vehicle"``, so
    Protect attaches ``matchedName`` to the vehicle smartDetectObject and ``VehicleRecognizer``
    joins the ``vehicle_LPR-<PLATE>`` group) and the 920_000+ plate snapshot tracker
    (``objectType: "licensePlate"``, which creates the licensePlate smartDetectObject).
    """
    wall_now = int(now_ms if now_ms is not None else time.time() * 1000)
    event_tracks: list[dict[str, Any]] = []
    lpr_attrs: dict[str, dict[str, Any]] = {}
    snapshots: list[dict[str, Any]] = []
    images: list[tuple[str, bytes]] = []
    for idx, plate in enumerate(p for p in plates if p.text and p.crop_jpeg):
        tid = tracker_id_base + idx + 1
        ts = int(plate.timestamp_ms) if plate.timestamp_ms is not None else wall_now
        candidates = plate.candidates or [(plate.text, plate.confidence)]
        event_tracks.append(
            {
                "timestamp": ts,
                "descriptors": [
                    {
                        "attributes": {},
                        "boxColor": "#ffffff",
                        "confidenceLevel": max(0, min(100, int(round(plate.confidence * 100)))),
                        "coord": [int(v) for v in plate.box_1000],
                        "coord3d": [0, 0, 0],
                        "lines": [],
                        "name": plate.text,
                        "objectType": "licensePlate",
                        "stationary": False,
                        "tag": "",
                        "trackerID": tid,
                        "zones": [],
                    }
                ],
            }
        )
        if plate.vehicle_tracker_id is not None:
            vid = str(int(plate.vehicle_tracker_id))
            prev = lpr_attrs.get(vid)
            if prev is None or float(prev["topKCandidate"][0]["confidence"]) < plate.confidence:
                lpr_attrs[vid] = plate_recognition_attrs(
                    "vehicle",
                    plate.text,
                    candidates,
                    extra=(vehicle_attrs or {}).get(int(plate.vehicle_tracker_id)),
                )
        lpr_attrs[str(tid)] = plate_recognition_attrs("licensePlate", plate.text, candidates)
        snapshots.append(
            {
                "clockBestMonotonic": ts,
                "clockBestWall": ts,
                "smartDetectHeatmap": "",
                "smartDetectSnapshot": f"{tid}.jpg",
                "smartDetectSnapshotName": plate.text,
                "smartDetectSnapshotType": "licensePlate",
                "trackerID": tid,
            }
        )
        images.append((str(tid), plate.crop_jpeg))
    total = int(elapsed_ms if elapsed_ms is not None else infer_ms + pre_process_ms)
    payload: dict[str, Any] = {
        "cameraId": str(camera_id),
        "eventId": str(event_id),
        "eventTracks": event_tracks,
        "lprAttrs": lpr_attrs,
        "lprSnapshots": snapshots,
        "inferMs": int(infer_ms),
        "preProcessMs": int(pre_process_ms),
        "status": "ok",
        "timeElapsedMs": total,
    }
    return payload, images
