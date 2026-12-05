"""Native UniFi Protect package detection (``package`` / ``packageMaincam``) via D-FINE + CLIP.

Pure ONNX pipeline (``onnxruntime`` + ``numpy`` + ``Pillow``), zero extra dependencies:

* Detector: Apache-2.0 D-FINE Small trained on Objects365 (``ustc-community/dfine_s_obj365``,
  ONNX export at ``onnx-community/dfine_s_obj365-ONNX`` pinned to an immutable commit and verified
  by SHA-256 on download and again before every load). Targets Objects365 class ``21``
  (``Storage box`` — index 0 is ``None``, 366 logits total).
* Optional CLIP zero-shot verifier: reuses Keystone's shared CLIP ViT-L/14 embedder to check a
  15%-padded crop of each D-FINE candidate against cached positive parcel prompts vs. common
  porch false-positive prompts (plastic bins, trash cans, patio furniture, planters, empty floor).
  Gracefully skipped when no ready CLIP embedder is attached, falling back to a stricter D-FINE
  score floor.
* Per-camera scheduler & arrival filter (:class:`PackageCameraState`): throttles scans during
  motion or person/vehicle activity, schedules ``+3s`` and ``+8s`` follow-up scans after a person
  track leaves (catching the courier-drops-box-and-walks-away flow), and remembers already-reported
  static boxes by IoU (TTL 1800s, cleared after 3 consecutive absent scans) so each delivered box
  emits one crisp Protect ``EventSmartDetect`` arrival event instead of repeating while parked.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .aiport_detector import Detection, _iou_norm, _nms
from .brand import USER_AGENT
from .embedder import Embedder, OllamaTextEmbedder
from .ort_runtime import guard_session, release_idle_threads

LOG = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------
# Pinned Apache-2.0 D-FINE Small Objects365 ONNX models.
# Verified against preprocessor_config.json & config.json at DFINE_COMMIT:
#   preprocessing: direct resize to 640x640 (BILINEAR / resample=2), do_pad=false,
#                  rescale 1/255.0 -> [0, 1], do_normalize=false, RGB float32 NCHW.
#   inputs : pixel_values [batch_size, 3, height, width] float32 (or float16 on fp16 exports)
#   outputs: logits     [batch_size, 300, 366] raw logits (sigmoid -> probabilities; 0="None",
#                        21="Storage box")
#            pred_boxes [batch_size, 300, 4]   normalized [cx, cy, w, h] in [0, 1]
# --------------------------------------------------------------------------------------------
DFINE_REPO = "onnx-community/dfine_s_obj365-ONNX"
DFINE_UPSTREAM_REPO = "ustc-community/dfine_s_obj365"
DFINE_COMMIT = "a61e4cdfe4f9d3188a305d91e37dbf38688ffbb8"
DFINE_INPUT_SIZE = 640
OBJECTS365_STORAGE_BOX_CLASS_ID = 21

DEFAULT_PACKAGE_QUANTIZATION = "int8"
DEFAULT_FOLLOWUP_DELAYS_S: tuple[float, ...] = (3.0, 8.0)
DEFAULT_STATIONARY_IOU = 0.45
DEFAULT_STATIONARY_TTL_S = 1800.0
DEFAULT_ABSENT_SCANS_TO_CLEAR = 3
CLIP_CROP_MARGIN = 0.15
NO_CLIP_THRESHOLD_BUMP = 0.10
MAX_PACKAGE_AREA_FRACTION = 0.85
_REF_ANALYZE_WIDTH = 960.0
_MIN_BOX_PX_AT_REF_WIDTH = 12.0


@dataclass(frozen=True)
class PackageModelSpec:
    key: str
    filename: str
    rel_path: str
    url: str
    sha256: str
    size: int


PACKAGE_MODELS: dict[str, PackageModelSpec] = {
    "int8": PackageModelSpec(
        key="int8",
        filename="model_int8.onnx",
        rel_path="onnx/model_int8.onnx",
        url=f"https://huggingface.co/{DFINE_REPO}/resolve/{DFINE_COMMIT}/onnx/model_int8.onnx",
        sha256="3355fe77be41bca48937cd5bb100de51e1bfd894e67275f6d398cfda35624838",
        size=11_333_721,
    ),
    "fp32": PackageModelSpec(
        key="fp32",
        filename="model.onnx",
        rel_path="onnx/model.onnx",
        url=f"https://huggingface.co/{DFINE_REPO}/resolve/{DFINE_COMMIT}/onnx/model.onnx",
        sha256="372feaa33ac6ba67d7df8589628f6abc395b3c6981c4edc70dfcfe2949751120",
        size=42_123_225,
    ),
    "fp16": PackageModelSpec(
        key="fp16",
        filename="model_fp16.onnx",
        rel_path="onnx/model_fp16.onnx",
        url=f"https://huggingface.co/{DFINE_REPO}/resolve/{DFINE_COMMIT}/onnx/model_fp16.onnx",
        sha256="0acee6c44082a997bb3b7a70709bcba893e63f9f8337e9a02d0345a7c0e88c1e",
        size=21_335_891,
    ),
}
_QUANTIZATION_ALIASES = {"float32": "fp32", "float16": "fp16", "": DEFAULT_PACKAGE_QUANTIZATION}

# Zero-shot CLIP verification prompts (cached once per process on the first candidate box).
PACKAGE_POSITIVE_PROMPTS: tuple[str, ...] = (
    "a cardboard shipping box",
    "a delivery package on a porch or doorstep",
    "an Amazon or courier parcel box",
    "a sealed mail parcel or shipping carton",
)
PACKAGE_NEGATIVE_PROMPTS: tuple[str, ...] = (
    "a plastic storage bin or cooler",
    "a trash can or recycling bin",
    "outdoor patio furniture or chair",
    "a planter pot or wooden crate",
    "empty concrete floor or wall",
    "a doormat or welcome mat",
)


def normalize_package_quantization(value: str) -> str:
    """Return the canonical ``aiport.package_quantization`` name or raise ValueError."""
    key = str(value or "").strip().lower()
    key = _QUANTIZATION_ALIASES.get(key, key)
    if key not in PACKAGE_MODELS:
        raise ValueError(
            f"Unsupported aiport.package_quantization {value!r}; "
            f"choose one of {', '.join(PACKAGE_MODELS)}"
        )
    return key


# --------------------------------------------------------------------------------------------
# SHA-256 verified model download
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


def ensure_package_model(
    model_dir: Path,
    *,
    quantization: str = DEFAULT_PACKAGE_QUANTIZATION,
    auto_download: bool = True,
    spec: PackageModelSpec | None = None,
) -> Path:
    """Return a SHA-256-verified local D-FINE ONNX file, downloading atomically if allowed."""
    resolved = spec or PACKAGE_MODELS[normalize_package_quantization(quantization)]
    target = Path(model_dir) / resolved.filename
    if target.is_file():
        digest = _sha256_file(target)
        if digest == resolved.sha256:
            return target
        if not auto_download:
            raise RuntimeError(
                f"SHA-256 mismatch for {target}: got {digest}, expected {resolved.sha256}"
            )
        LOG.warning("D-FINE package model %s has unexpected SHA-256 %s; re-fetching", target, digest)
        target.unlink()
    if not auto_download:
        raise FileNotFoundError(
            f"Missing D-FINE package model {target} (aiport.package_auto_download is false)"
        )
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    LOG.info("Downloading Apache-2.0 D-FINE package detector (%s) -> %s", resolved.key, target)
    try:
        _download(resolved.url, part)
        digest = _sha256_file(part)
        if digest != resolved.sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {resolved.filename}: got {digest}, expected {resolved.sha256}"
            )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


# --------------------------------------------------------------------------------------------
# Preprocessing, decoding, and CLIP helpers
# --------------------------------------------------------------------------------------------


def preprocess_dfine_image(
    image_bytes: bytes, *, input_size: int = DFINE_INPUT_SIZE
) -> tuple[np.ndarray, int, int]:
    """Preprocess image bytes for D-FINE Small Objects365 ONNX.

    Follows ``preprocessor_config.json``: RGB, direct resize to ``640x640`` with bilinear
    resampling (no padding), rescale by ``1/255`` into ``[0, 1]`` without ImageNet mean/std
    normalization, returning contiguous float32 NCHW ``[1, 3, 640, 640]`` and ``(orig_w, orig_h)``.
    """
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        if orig_w <= 0 or orig_h <= 0:
            raise ValueError(f"Invalid image dimensions: {orig_w}x{orig_h}")
        resized = rgb.resize((input_size, input_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
    blob = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])
    return blob, orig_w, orig_h


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(x, dtype=np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def decode_dfine_packages(
    logits: np.ndarray,
    pred_boxes: np.ndarray,
    *,
    orig_size: tuple[int, int] = (960, 540),
    confidence_threshold: float = 0.45,
    nms_threshold: float = 0.45,
    target_class_id: int = OBJECTS365_STORAGE_BOX_CLASS_ID,
    max_area_fraction: float = MAX_PACKAGE_AREA_FRACTION,
) -> list[Detection]:
    """Decode D-FINE ``logits`` and ``pred_boxes`` into Protect ``package`` detections.

    ``logits`` has shape ``(1, Q, C)`` or ``(Q, C)`` of raw pre-sigmoid class logits (where class
    ``21`` is Objects365 ``Storage box``). ``pred_boxes`` has shape ``(1, Q, 4)`` or ``(Q, 4)`` of
    normalized ``[cx, cy, w, h]`` boxes in ``[0, 1]``.
    """
    logits_arr = np.asarray(logits, dtype=np.float32)
    boxes_arr = np.asarray(pred_boxes, dtype=np.float32)
    if logits_arr.ndim == 3:
        logits_arr = logits_arr[0]
    if boxes_arr.ndim == 3:
        boxes_arr = boxes_arr[0]
    if logits_arr.ndim != 2 or boxes_arr.ndim != 2:
        raise ValueError(
            f"Unexpected D-FINE output shapes: logits={logits_arr.shape}, boxes={boxes_arr.shape}"
        )
    if logits_arr.shape[0] != boxes_arr.shape[0] or boxes_arr.shape[1] != 4:
        raise ValueError(
            f"Mismatched D-FINE outputs: logits={logits_arr.shape}, boxes={boxes_arr.shape}"
        )
    if target_class_id < 0 or target_class_id >= logits_arr.shape[1]:
        return []

    scores = _sigmoid(logits_arr[:, target_class_id])
    mask = scores >= confidence_threshold
    if not np.any(mask):
        return []

    scores_f = scores[mask]
    boxes_f = boxes_arr[mask]

    cx, cy, bw, bh = boxes_f[:, 0], boxes_f[:, 1], boxes_f[:, 2], boxes_f[:, 3]
    nx1 = np.clip(cx - bw * 0.5, 0.0, 1.0)
    ny1 = np.clip(cy - bh * 0.5, 0.0, 1.0)
    nx2 = np.clip(cx + bw * 0.5, 0.0, 1.0)
    ny2 = np.clip(cy + bh * 0.5, 0.0, 1.0)
    xyxy = np.stack((nx1, ny1, nx2, ny2), axis=1)

    orig_w, orig_h = max(1, int(orig_size[0])), max(1, int(orig_size[1]))
    min_side_px = _MIN_BOX_PX_AT_REF_WIDTH * min(1.0, orig_w / _REF_ANALYZE_WIDTH)
    keep = _nms(xyxy, scores_f, nms_threshold)

    out: list[Detection] = []
    for idx in keep:
        x1, y1, x2, y2 = (float(v) for v in xyxy[idx].tolist())
        w_norm = x2 - x1
        h_norm = y2 - y1
        if w_norm <= 0.0 or h_norm <= 0.0:
            continue
        if (w_norm * orig_w) < min_side_px or (h_norm * orig_h) < min_side_px:
            continue
        if (w_norm * h_norm) > max_area_fraction:
            continue
        bx = min(999, max(0, int(round(x1 * 1000.0))))
        by = min(999, max(0, int(round(y1 * 1000.0))))
        b_w = min(1000 - bx, max(1, int(round(w_norm * 1000.0))))
        b_h = min(1000 - by, max(1, int(round(h_norm * 1000.0))))
        out.append(
            Detection(
                object_type="package",
                confidence=float(scores_f[idx]),
                box_1000=(bx, by, b_w, b_h),
                box_norm=(x1, y1, x2, y2),
            )
        )
    return out


def pad_box_norm(
    box_norm: tuple[float, float, float, float], margin: float = CLIP_CROP_MARGIN
) -> tuple[float, float, float, float]:
    """Expand a normalized ``(x1, y1, x2, y2)`` box by ``margin`` on each side, clamped to [0, 1]."""
    x1, y1, x2, y2 = box_norm
    dx = max(0.0, x2 - x1) * margin
    dy = max(0.0, y2 - y1) * margin
    return (
        max(0.0, x1 - dx),
        max(0.0, y1 - dy),
        min(1.0, x2 + dx),
        min(1.0, y2 + dy),
    )


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two equal-length vectors (0.0 on degenerate inputs)."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0 or not math.isfinite(dot):
        return 0.0
    return dot / (na * nb)


# --------------------------------------------------------------------------------------------
# Lazy D-FINE detector + optional CLIP zero-shot verification
# --------------------------------------------------------------------------------------------


class DFinePackageDetector:
    """Lazy Apache-2.0 D-FINE Small Objects365 ONNX package detector + optional CLIP verifier."""

    def __init__(
        self,
        *,
        model_dir: Path,
        quantization: str = DEFAULT_PACKAGE_QUANTIZATION,
        auto_download: bool = True,
        threads: int = 2,
        confidence_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        clip_verify: bool = True,
        clip_min_margin: float = 0.02,
        embedder: Embedder | None = None,
        positive_prompts: Sequence[str] = PACKAGE_POSITIVE_PROMPTS,
        negative_prompts: Sequence[str] = PACKAGE_NEGATIVE_PROMPTS,
        session_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.quantization = normalize_package_quantization(quantization)
        self.spec = PACKAGE_MODELS[self.quantization]
        self.auto_download = bool(auto_download)
        self.threads = max(1, int(threads))
        self.confidence_threshold = float(confidence_threshold)
        self.nms_threshold = float(nms_threshold)
        self.clip_verify = bool(clip_verify)
        self.clip_min_margin = float(clip_min_margin)
        self.embedder = embedder
        self.positive_prompts = tuple(positive_prompts)
        self.negative_prompts = tuple(negative_prompts)
        self._session_factory = session_factory

        self._session: Any = None
        self._input_name = "pixel_values"
        self._input_fp16 = False
        self._prepare_lock = asyncio.Lock()
        self._prompt_lock = asyncio.Lock()
        self._pos_vectors: list[list[float]] | None = None
        self._neg_vectors: list[list[float]] | None = None
        self._clip_unsupported = False

        self.last_error: str | None = None
        self.scans_run = 0
        self.packages_verified = 0
        self.clip_accepted = 0
        self.clip_rejected = 0
        self.clip_skipped = 0

    @property
    def model_path(self) -> Path:
        return self.model_dir / self.spec.filename

    @property
    def ready(self) -> bool:
        return self._session is not None

    @property
    def strict_threshold(self) -> float:
        """Stricter D-FINE score floor used when CLIP verification is unavailable."""
        return min(0.95, self.confidence_threshold + NO_CLIP_THRESHOLD_BUMP)

    def clip_available(self) -> bool:
        """True when CLIP zero-shot verification is enabled and backed by a ready image embedder."""
        if not self.clip_verify or self.embedder is None or self._clip_unsupported:
            return False
        if isinstance(self.embedder, OllamaTextEmbedder):
            return False
        if not callable(getattr(self.embedder, "embed_image_crops", None)):
            return False
        if not callable(getattr(self.embedder, "embed_text", None)):
            return False
        if hasattr(self.embedder, "ready"):
            return bool(self.embedder.ready)
        if hasattr(self.embedder, "_ready"):
            return bool(self.embedder._ready)
        return True

    def _create_session(self, path: Path) -> Any:
        if self._session_factory is not None:
            return self._session_factory(path)
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        release_idle_threads(opts)
        # onnxruntime's extended QDQ optimizer aborts on dfine_s_obj365 int8; BASIC runs cleanly.
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        return guard_session(session, label="aiport:package", provider="CPUExecutionProvider")

    def _load_sync(self) -> None:
        path = ensure_package_model(
            self.model_dir,
            quantization=self.quantization,
            auto_download=self.auto_download,
            spec=self.spec,
        )
        # Re-verify immediately before loading so a swapped file on disk is never trusted.
        digest = _sha256_file(path)
        if digest != self.spec.sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {path}: got {digest}, expected {self.spec.sha256}"
            )
        session = self._create_session(path)
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        in_names = {i.name for i in inputs}
        out_names = {o.name for o in outputs}
        if "pixel_values" not in in_names:
            raise RuntimeError(f"Unexpected D-FINE inputs {sorted(in_names)}")
        if not {"logits", "pred_boxes"} <= out_names:
            raise RuntimeError(f"Unexpected D-FINE outputs {sorted(out_names)}")
        self._input_name = "pixel_values"
        in_meta = next(i for i in inputs if i.name == "pixel_values")
        self._input_fp16 = "float16" in str(getattr(in_meta, "type", "")).lower()
        self._session = session

    async def prepare(self) -> None:
        async with self._prepare_lock:
            if self._session is not None:
                return
            try:
                await asyncio.to_thread(self._load_sync)
                self.last_error = None
                LOG.info(
                    "D-FINE package detector ready (%s@%s, quant=%s, threads=%d, clip=%s)",
                    DFINE_REPO,
                    DFINE_COMMIT[:12],
                    self.quantization,
                    self.threads,
                    "on" if self.clip_available() else "off",
                )
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise

    def detect_raw_sync(
        self, image_bytes: bytes, *, threshold: float | None = None
    ) -> list[Detection]:
        """Run D-FINE on ``image_bytes`` synchronously and return raw ``package`` detections."""
        if self._session is None:
            raise RuntimeError("D-FINE package detector is not prepared")
        blob, orig_w, orig_h = preprocess_dfine_image(image_bytes)
        if self._input_fp16:
            blob = blob.astype(np.float16)
        logits, pred_boxes = self._session.run(["logits", "pred_boxes"], {self._input_name: blob})
        return decode_dfine_packages(
            logits,
            pred_boxes,
            orig_size=(orig_w, orig_h),
            confidence_threshold=(
                self.confidence_threshold if threshold is None else float(threshold)
            ),
            nms_threshold=self.nms_threshold,
        )

    async def detect_raw(
        self, image_bytes: bytes, *, threshold: float | None = None
    ) -> list[Detection]:
        await self.prepare()
        return await asyncio.to_thread(self.detect_raw_sync, image_bytes, threshold=threshold)

    async def _ensure_prompt_embeddings(self) -> tuple[list[list[float]], list[list[float]]]:
        if self._pos_vectors is not None and self._neg_vectors is not None:
            return self._pos_vectors, self._neg_vectors
        async with self._prompt_lock:
            if self._pos_vectors is not None and self._neg_vectors is not None:
                return self._pos_vectors, self._neg_vectors
            assert self.embedder is not None
            pos = [await self.embedder.embed_text(p) for p in self.positive_prompts]
            neg = [await self.embedder.embed_text(p) for p in self.negative_prompts]
            self._pos_vectors = pos
            self._neg_vectors = neg
            return pos, neg

    async def verify_candidates(
        self, image_bytes: bytes, candidates: list[Detection]
    ) -> list[Detection]:
        """Filter D-FINE package candidates with CLIP zero-shot cosine margin when available."""
        if not candidates:
            return []
        if not self.clip_verify:
            return list(candidates)
        if not self.clip_available():
            self.clip_skipped += len(candidates)
            return [d for d in candidates if d.confidence >= self.strict_threshold]

        assert self.embedder is not None
        try:
            pos_vecs, neg_vecs = await self._ensure_prompt_embeddings()
            regions = [pad_box_norm(d.box_norm, CLIP_CROP_MARGIN) for d in candidates]
            crop_vecs = await self.embedder.embed_image_crops(image_bytes, regions)
        except NotImplementedError:
            self._clip_unsupported = True
            self.clip_skipped += len(candidates)
            LOG.info("Embedder does not support image crops; skipping CLIP package verification")
            return [d for d in candidates if d.confidence >= self.strict_threshold]
        except Exception as exc:
            self.clip_skipped += len(candidates)
            LOG.warning(
                "CLIP package verification failed (%s); falling back to D-FINE threshold %.2f",
                exc,
                self.strict_threshold,
            )
            return [d for d in candidates if d.confidence >= self.strict_threshold]

        if len(crop_vecs) != len(candidates):
            self.clip_skipped += len(candidates)
            return [d for d in candidates if d.confidence >= self.strict_threshold]

        accepted: list[Detection] = []
        for det, vec in zip(candidates, crop_vecs, strict=True):
            best_pos = max(cosine_similarity(vec, pv) for pv in pos_vecs)
            best_neg = max(cosine_similarity(vec, nv) for nv in neg_vecs)
            margin = best_pos - best_neg
            if margin >= self.clip_min_margin:
                accepted.append(det)
                self.clip_accepted += 1
            else:
                self.clip_rejected += 1
                LOG.debug(
                    "CLIP rejected package candidate (dfine=%.2f pos=%.3f neg=%.3f margin=%.3f)",
                    det.confidence,
                    best_pos,
                    best_neg,
                    margin,
                )
        return accepted

    async def detect(
        self,
        image_bytes: bytes,
        *,
        filter_fn: Callable[[Detection], bool] | None = None,
    ) -> list[Detection]:
        """Run D-FINE (+ optional zone pre-filter + optional CLIP verification) on one frame."""
        use_strict_directly = self.clip_verify and not self.clip_available()
        threshold = self.strict_threshold if use_strict_directly else self.confidence_threshold
        raw = await self.detect_raw(image_bytes, threshold=threshold)
        self.scans_run += 1
        if filter_fn is not None and raw:
            raw = [d for d in raw if filter_fn(d)]
        if not raw:
            return []
        if use_strict_directly:
            self.clip_skipped += len(raw)
            verified = raw
        else:
            verified = await self.verify_candidates(image_bytes, raw)
        self.packages_verified += len(verified)
        return verified

    def status(self) -> dict[str, Any]:
        return {
            "model": f"{DFINE_REPO}@{DFINE_COMMIT[:12]}",
            "quantization": self.quantization,
            "ready": self.ready,
            "clipVerify": self.clip_verify,
            "clipAvailable": self.clip_available(),
            "scansRun": self.scans_run,
            "packagesVerified": self.packages_verified,
            "clipAccepted": self.clip_accepted,
            "clipRejected": self.clip_rejected,
            "clipSkipped": self.clip_skipped,
            "lastError": self.last_error,
        }


# --------------------------------------------------------------------------------------------
# Per-camera cadence scheduler & arrival-only stationary package suppression
# --------------------------------------------------------------------------------------------


@dataclass
class _StaticPackage:
    box_norm: tuple[float, float, float, float]
    first_reported_mono: float
    last_seen_mono: float
    absent_scans: int = 0


@dataclass
class PackageCameraState:
    """Per-camera package scan throttle, courier-leave follow-ups, and stationary suppression."""

    scan_interval_seconds: float = 2.0
    followup_delays_seconds: tuple[float, ...] = DEFAULT_FOLLOWUP_DELAYS_S
    stationary_iou: float = DEFAULT_STATIONARY_IOU
    stationary_ttl_seconds: float = DEFAULT_STATIONARY_TTL_S
    clear_after_absent_scans: int = DEFAULT_ABSENT_SCANS_TO_CLEAR

    last_scan_mono: float | None = None
    person_present: bool = False
    followup_deadlines: list[float] = field(default_factory=list)
    _known: list[_StaticPackage] = field(default_factory=list)

    def reset(self) -> None:
        self.last_scan_mono = None
        self.person_present = False
        self.followup_deadlines.clear()
        self._known.clear()

    @property
    def known_count(self) -> int:
        return len(self._known)

    def note_person_state(self, person_active: bool, now_mono: float) -> None:
        """Schedule courier-leave follow-up scans when a person track transitions active -> gone."""
        if person_active:
            self.person_present = True
            if self.followup_deadlines:
                self.followup_deadlines.clear()
        elif self.person_present:
            self.person_present = False
            self.followup_deadlines = sorted(
                now_mono + float(delay) for delay in self.followup_delays_seconds if delay > 0.0
            )

    def followup_due(self, now_mono: float) -> bool:
        """True when a scheduled courier-leave follow-up scan is due now."""
        return bool(self.followup_deadlines and now_mono >= self.followup_deadlines[0])

    def should_scan(
        self,
        now_mono: float,
        *,
        has_motion: bool,
        has_person_or_vehicle: bool,
    ) -> bool:
        """True when a package scan should execute on the current frame."""
        if self.followup_due(now_mono):
            return True
        if not (has_motion or has_person_or_vehicle):
            return False
        if self.last_scan_mono is None:
            return True
        return (now_mono - self.last_scan_mono) >= self.scan_interval_seconds

    def mark_scanned(self, now_mono: float) -> None:
        """Record that a scan ran at ``now_mono`` and consume any due follow-up deadlines."""
        self.last_scan_mono = now_mono
        if self.followup_deadlines:
            self.followup_deadlines = [d for d in self.followup_deadlines if d > now_mono]

    def filter_arrivals(
        self, detections: Sequence[Detection], now_mono: float
    ) -> list[Detection]:
        """Return only newly arrived packages; suppress already-reported static boxes by IoU.

        Known static boxes expire after ``stationary_ttl_seconds`` without being seen, or once
        absent for ``clear_after_absent_scans`` consecutive scans (handling brief occlusions).
        """
        # Drop TTL-expired entries first
        self._known = [
            pkg
            for pkg in self._known
            if (now_mono - pkg.last_seen_mono) < self.stationary_ttl_seconds
        ]

        pre_existing_count = len(self._known)
        matched_indices: set[int] = set()
        arrivals: list[Detection] = []

        for det in sorted(detections, key=lambda d: -d.confidence):
            best_idx: int | None = None
            best_iou = self.stationary_iou
            for idx, known in enumerate(self._known):
                iou = _iou_norm(known.box_norm, det.box_norm)
                if iou >= best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx is not None:
                matched_indices.add(best_idx)
                self._known[best_idx].last_seen_mono = now_mono
                self._known[best_idx].absent_scans = 0
            else:
                arrivals.append(det)
                self._known.append(
                    _StaticPackage(
                        box_norm=det.box_norm,
                        first_reported_mono=now_mono,
                        last_seen_mono=now_mono,
                        absent_scans=0,
                    )
                )

        kept: list[_StaticPackage] = []
        for idx, pkg in enumerate(self._known):
            if idx < pre_existing_count and idx not in matched_indices:
                pkg.absent_scans += 1
                if pkg.absent_scans >= self.clear_after_absent_scans:
                    continue
            kept.append(pkg)
        self._known = kept
        return arrivals
