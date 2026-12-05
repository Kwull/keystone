"""768-dim CLIP ViT-L/14 ONNX embedder (with auto-download) + optional Ollama text embedder."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import aiohttp
import numpy as np
from PIL import Image

from .brand import USER_AGENT
from .config import AccelerationConfig, EmbeddingsConfig
from .coreai_clip import (
    CLIP_DIM,
    CLIP_IMAGE_SIZE,
    CLIP_MAX_BATCH,
    COREAI_PROVIDER,
    CoreAIVisionSession,
)
from .imaging import open_image
from .ort_runtime import (
    CPU_EP,
    MIGRAPHX_EP,
    GuardedSession,
    create_onnx_session,
    extract_openvino_device,
    outputs_are_finite,
    session_provider_label,
)

LOG = logging.getLogger(__name__)

CLIP_MODEL_NAME = "clip-ViT-L-14"
DEFAULT_CLIP_HF_REPO = "Xenova/clip-vit-large-patch14"
CLIP_HF_REVISION = "c307790166907339eed5a9a53a249af534102536"
CLIP_FILE_SHA256: dict[str, str] = {
    "tokenizer.json": "72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85",
    "onnx/text_model.onnx": "a86051a90491b97e2ea1d0351ef664926735bca7536034384f901915ee91fd69",
    "onnx/vision_model.onnx": "ff49f8aa57c7abfd26e382eb083e4dbf988505223a9bd3767dbfd4e729206709",
    "onnx/text_model_fp16.onnx": "643d385d6adbc4b9067f3f94384cc63a8409accb1bfd414496d17df84b161032",
    "onnx/vision_model_fp16.onnx": "6e6b9e280b73bdc432b6c3b1c05f33596bbe5570f6825f1174eaa207fc1d22dc",
    "onnx/text_model_int8.onnx": "10b25d20d2649b01f9cf244c741849c7d72fb15b9fe1ff594c11bbb78b1e18dc",
    "onnx/vision_model_int8.onnx": "d6eac98fc74a89ef2e50ba635c6b4c7f005dd324dcc6aeb6be89872f58d7b3fd",
    "onnx/text_model_uint8.onnx": "077a7465c2ba220652730ecbe6dba495d83f636020dff15dc2ebbc11bf07c5ba",
    "onnx/vision_model_uint8.onnx": "1bffe274bab282da1c079be283a63a065abaaa94dcf44516029c46dbd98ecf8a",
    "onnx/text_model_q4.onnx": "d8e9252842c59ee28957f6ae30c3c69a5f7376710dc8e71fd9530e4a8deadb0e",
    "onnx/vision_model_q4.onnx": "44b58d41e61a6307ca4984ab5029ea28f3a1669a1d2b189d478dfbe8d86bc192",
    "onnx/text_model_q4f16.onnx": "664ff30b5aec9a7733cc4ff5cdd78747723657e78a56a8c6175da767731a386c",
    "onnx/vision_model_q4f16.onnx": "46c54f1fdabca466ed8f02967347d5070c8a05211f93f2e390140befc26c441f",
}
_CLIP_CONTEXT = 77
_CLIP_MAX_ASPECT = 8  # Long side kept per unit of short side before the centre crop
_CLIP_MEAN = np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
_CLIP_STD = np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)

# embeddings.quantization -> ONNX filename suffix in the Xenova/clip-vit-large-patch14 repo.
# Benchmarked on onnxruntime CPUExecutionProvider (see README "Resource tuning"):
#   fp32  - reference weights (vision 1160 MB + text 472 MB on disk)
#   fp16  - numerically ~identical, but the CPU EP upcasts it: MORE RAM and slower than fp32;
#           only worth it on a GPU execution provider
#   int8  - ~4x smaller, ~74% less RSS, same CPU latency, ranks stay compatible with fp32 vectors
#   uint8 - same size as int8 but noticeably less faithful; prefer int8
#   q4 / q4f16 - smallest vision weights, ~4x slower vision inference on CPU
CLIP_QUANTIZATIONS: dict[str, str] = {
    "fp32": "",
    "fp16": "_fp16",
    "int8": "_int8",
    "uint8": "_uint8",
    "q4": "_q4",
    "q4f16": "_q4f16",
}
_QUANTIZATION_ALIASES = {"float32": "fp32", "float16": "fp16", "": "fp32"}


def normalize_quantization(value: str) -> str:
    """Return the canonical embeddings.quantization name or raise ValueError."""
    key = str(value or "").strip().lower()
    key = _QUANTIZATION_ALIASES.get(key, key)
    if key not in CLIP_QUANTIZATIONS:
        raise ValueError(
            f"Unsupported embeddings.quantization {value!r}; "
            f"choose one of {', '.join(CLIP_QUANTIZATIONS)}"
        )
    return key


def clip_model_files(quantization: str) -> tuple[str, str, str]:
    """Relative repo paths (tokenizer, text model, vision model) for a quantization mode."""
    suffix = CLIP_QUANTIZATIONS[normalize_quantization(quantization)]
    return (
        "tokenizer.json",
        f"onnx/text_model{suffix}.onnx",
        f"onnx/vision_model{suffix}.onnx",
    )


class Embedder(Protocol):
    model_name: str
    dimensions: int

    async def prepare(self) -> None: ...
    async def embed_text(self, text: str) -> list[float]: ...
    async def embed_image_crops(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]]
    ) -> list[list[float]]: ...
    async def close(self) -> None: ...


class BatchImageEmbedder(Protocol):
    """Optional extension: whole-image embeddings for many images in one forward pass.

    Returns one entry per input, in order; None marks an image that could not be decoded.
    Callers must fall back to Embedder.embed_image_crops when an embedder lacks this method.
    """

    async def embed_images_batch(self, images: list[bytes]) -> list[list[float] | None]: ...


class BatchTextEmbedder(Protocol):
    """Optional extension: batched text embeddings in a single forward pass."""

    async def embed_texts_batch(
        self, texts: Sequence[str], *, batch_size: int = 128
    ) -> list[list[float]]: ...


def l2_normalize(values: Any, expected_dim: int = CLIP_DIM) -> list[float]:
    arr = [float(v) for v in values]
    if len(arr) != expected_dim:
        raise ValueError(f"Expected {expected_dim}-dim vector, got {len(arr)}")
    if any(not math.isfinite(v) for v in arr):
        raise ValueError("Embedding contains non-finite values")
    norm = math.sqrt(math.fsum(v * v for v in arr))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("Embedding has zero norm")
    return [v / norm for v in arr]


def preprocess_clip_image(img: Image.Image) -> np.ndarray:
    """CLIP ViT-L/14 preprocessing: shortest side 224 bicubic, center crop, normalize CHW."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    # Only the centre square survives the crop below. Trim the ends of an extreme strip
    # first: resized as is, a 1 x 20000 image would become a 224 x 4,480,000 one.
    span = min(w, h) * _CLIP_MAX_ASPECT
    if max(w, h) > span:
        left, top = max(0, (w - span) // 2), max(0, (h - span) // 2)
        rgb = rgb.crop((left, top, left + min(w, span), top + min(h, span)))
        w, h = rgb.size
    scale = CLIP_IMAGE_SIZE / min(w, h)
    rgb = rgb.resize(
        (max(CLIP_IMAGE_SIZE, round(w * scale)), max(CLIP_IMAGE_SIZE, round(h * scale))),
        Image.Resampling.BICUBIC,
    )
    rw, rh = rgb.size
    left = (rw - CLIP_IMAGE_SIZE) // 2
    top = (rh - CLIP_IMAGE_SIZE) // 2
    rgb = rgb.crop((left, top, left + CLIP_IMAGE_SIZE, top + CLIP_IMAGE_SIZE))
    pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    pixels = (pixels - _CLIP_MEAN) / _CLIP_STD
    return pixels.transpose(2, 0, 1)


def _download_file(url: str, dest: Path, expected_sha256: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    LOG.info("Downloading %s -> %s", url, dest)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                hasher.update(chunk)
                out.write(chunk)
        digest = hasher.hexdigest()
        if expected_sha256 and digest != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {digest}"
            )
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


class ClipOnnxEmbedder:
    """Local CLIP ViT-L/14 ONNX embedder (768-dim joint image+text space).

    The vision encoder and tokenizer load in prepare(). With embeddings.lazy_text_model the
    text encoder is only loaded on the first embed_text() call (Find Anything NL_PARSE or the
    first reverification job) and can be unloaded again after
    embeddings.text_model_idle_unload_seconds of inactivity. All model files, including the text
    encoder, are still downloaded during prepare() so the first text query never waits on the
    network and offline hosts fail fast at startup instead of at query time.
    """

    model_name = CLIP_MODEL_NAME
    dimensions = CLIP_DIM

    def __init__(
        self,
        config: EmbeddingsConfig,
        *,
        acceleration: AccelerationConfig | None = None,
    ) -> None:
        self.config = config
        self.acceleration = acceleration
        self.model_dir = Path(config.model_dir)
        self.quantization = normalize_quantization(getattr(config, "quantization", "fp32"))
        self.lazy_text_model = bool(getattr(config, "lazy_text_model", False))
        self.text_idle_unload_seconds = max(
            0.0, float(getattr(config, "text_model_idle_unload_seconds", 0) or 0)
        )
        tok_rel, text_rel, vision_rel = clip_model_files(self.quantization)
        self._files = (tok_rel, text_rel, vision_rel)
        self._text_path = self.model_dir / text_rel
        self._vision_path = self.model_dir / vision_rel
        self._text_sess: Any = None
        self._vision_sess: Any = None
        self._tokenizer: Any = None
        self._lock = asyncio.Lock()  # guards prepare()/vision load
        self._text_lock = asyncio.Lock()  # guards lazy text load/unload
        self._ready = False
        self._text_last_used = 0.0
        self._unload_handle: asyncio.TimerHandle | None = None
        self._unload_task: asyncio.Task[None] | None = None
        self.text_model_loads = 0
        self.text_model_unloads = 0

    @property
    def _openvino_device(self) -> str | None:
        return extract_openvino_device(self.active_provider)

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def text_model_loaded(self) -> bool:
        return self._text_sess is not None

    @property
    def active_provider(self) -> str:
        return session_provider_label(self._vision_sess) if self._vision_sess is not None else "unloaded"

    @property
    def text_active_provider(self) -> str:
        return session_provider_label(self._text_sess) if self._text_sess is not None else "unloaded"

    @property
    def _vision_model_name(self) -> str:
        if self.active_provider == COREAI_PROVIDER:
            return Path(self.config.coreai_vision_model).name
        return self._vision_path.name

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.active_provider,
            "textProvider": self.text_active_provider,
            "openvinoDevice": self._openvino_device,
            "quantization": self.quantization,
            "visionModel": self._vision_model_name,
            "textModel": self._text_path.name,
            "textModelLoaded": self.text_model_loaded,
            "lazyTextModel": self.lazy_text_model,
            "textModelIdleUnloadSeconds": self.text_idle_unload_seconds,
            "textModelLoads": self.text_model_loads,
            "textModelUnloads": self.text_model_unloads,
        }

    async def prepare(self) -> None:
        if self._ready:
            return
        async with self._lock:
            if self._ready:
                return
            await asyncio.to_thread(self._ensure_and_load_sync)
            self._ready = True

    def _ensure_files_sync(self) -> None:
        is_default_repo = self.config.hf_repo == DEFAULT_CLIP_HF_REPO
        revision = CLIP_HF_REVISION if is_default_repo else "main"
        for rel in self._files:
            target = self.model_dir / rel
            if not target.is_file():
                if not self.config.auto_download:
                    raise FileNotFoundError(
                        f"Missing CLIP model file for quantization={self.quantization}: {target}"
                    )
                expected_sha256 = CLIP_FILE_SHA256.get(rel) if is_default_repo else None
                if not is_default_repo:
                    LOG.warning(
                        "Custom embeddings.hf_repo=%s: skipping pinned SHA-256 check for %s",
                        self.config.hf_repo,
                        rel,
                    )
                url = f"https://huggingface.co/{self.config.hf_repo}/resolve/{revision}/{rel}"
                _download_file(url, target, expected_sha256=expected_sha256)

    def _load_clip_session(self, path: Path, *, encoder: str) -> tuple[GuardedSession, str]:
        sess, provider = create_onnx_session(
            path,
            threads=self.config.threads,
            acceleration=self.acceleration,
            allow_cuda=True,
            # MIGraphX recompiles for each input shape, and text inputs vary in length
            allow_migraphx=encoder == "vision",
            label=f"clip:{encoder}",
        )
        if provider == CPU_EP:
            return sess, provider
        try:
            inputs = sess.get_inputs()
            if encoder == "vision":
                sample = np.zeros((1, 3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE), dtype=np.float32)
                feed = {inputs[0].name: sample}
            else:
                ids = np.zeros((1, _CLIP_CONTEXT), dtype=np.int64)
                ids[0, :2] = (49406, 49407)
                mask = np.zeros_like(ids)
                mask[0, :2] = 1
                feed = {inp.name: mask if "mask" in inp.name.lower() else ids for inp in inputs}
            if outputs_are_finite(sess.run(None, feed)):
                return sess, session_provider_label(sess)
            reason = "CLIP sanity check produced non-finite output."
            LOG.warning("CLIP %s on %s produced non-finite output", encoder, provider)
        except Exception as exc:
            reason = f"CLIP sanity check failed: {exc}"
            LOG.warning("CLIP %s sanity check failed on %s: %s", encoder, provider, exc)
        cpu, active = create_onnx_session(
            path,
            threads=self.config.threads,
            acceleration=self.acceleration,
            allow_openvino=False,
            label=f"clip:{encoder}",
        )
        cpu.record_cpu_fallback(sess.requested_provider or provider, reason)
        return cpu, active

    def _load_vision_session(self) -> GuardedSession:
        if not self.config.coreai_vision_model or (
            self.acceleration is not None and (
                not self.acceleration.enabled
                or self.acceleration.provider != "auto"
                or "clip:vision" in self.acceleration.cpu_models
            )
        ):
            return self._load_clip_session(self._vision_path, encoder="vision")[0]
        if self.quantization != "fp32" or self.config.hf_repo != DEFAULT_CLIP_HF_REPO:
            LOG.warning("Core AI CLIP requires the default CLIP repo and fp32 profile; using ONNX")
            return self._load_clip_session(self._vision_path, encoder="vision")[0]

        def load_cpu() -> GuardedSession:
            return create_onnx_session(
                self._vision_path, threads=self.config.threads, allow_openvino=False, label="clip:vision"
            )[0]

        try:
            session = CoreAIVisionSession(Path(self.config.coreai_vision_model), self.config.coreai_python)
        except Exception as exc:
            LOG.warning("Could not start Core AI CLIP vision: %s; using CPU", exc)
            cpu = load_cpu()
            cpu.record_cpu_fallback(COREAI_PROVIDER, f"Core AI initialization failed: {exc}")
            return cpu

        return GuardedSession(
            session, label="clip:vision", provider=COREAI_PROVIDER, cpu_fallback=lambda: load_cpu().wrapped
        )

    def _ensure_and_load_sync(self) -> None:
        self._ensure_files_sync()

        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(_CLIP_CONTEXT)
        vision = self._load_vision_session()
        try:
            if not self.lazy_text_model:
                self._text_sess = self._load_text_session_sync()
        except BaseException:
            if isinstance(vision.wrapped, CoreAIVisionSession):
                vision.close()
            raise
        self._vision_sess = vision
        LOG.info(
            "Loaded CLIP ViT-L/14 (ONNX cache=%s, quantization=%s, vision=%s, text=%s, "
            "provider=%s, threads=%d)",
            self.model_dir,
            self.quantization,
            self._vision_model_name,
            "loaded" if self._text_sess is not None else "lazy (loads on first text query)",
            self.active_provider,
            self.config.threads,
        )

    def _load_text_session_sync(self) -> Any:
        if not self._text_path.is_file():
            # Files are fetched in prepare(); re-check in case the cache was pruned since.
            self._ensure_files_sync()
        started = time.monotonic()
        sess, provider = self._load_clip_session(self._text_path, encoder="text")
        self.text_model_loads += 1
        LOG.info(
            "Loaded CLIP text encoder %s in %.2fs (provider=%s, load #%d)",
            self._text_path.name,
            time.monotonic() - started,
            provider,
            self.text_model_loads,
        )
        return sess

    async def _acquire_text_session(self) -> Any:
        await self.prepare()
        async with self._text_lock:
            if self._text_sess is None:
                self._text_sess = await asyncio.to_thread(self._load_text_session_sync)
            self._text_last_used = time.monotonic()
            self._arm_idle_unload()
            return self._text_sess

    def _arm_idle_unload(self) -> None:
        if not self.lazy_text_model or self.text_idle_unload_seconds <= 0:
            return
        if self._unload_handle is not None:
            self._unload_handle.cancel()
        loop = asyncio.get_running_loop()
        self._unload_handle = loop.call_later(self.text_idle_unload_seconds, self._spawn_unload)

    def _spawn_unload(self) -> None:
        self._unload_handle = None
        self._unload_task = asyncio.get_running_loop().create_task(self._maybe_unload_text())

    async def _maybe_unload_text(self) -> None:
        async with self._text_lock:
            if self._text_sess is None:
                return
            idle = time.monotonic() - self._text_last_used
            if idle + 1e-3 < self.text_idle_unload_seconds:
                self._arm_idle_unload()
                return
            # In-flight encodes hold their own session reference, so dropping ours is safe.
            self._text_sess = None
            self.text_model_unloads += 1
            LOG.info("Unloaded idle CLIP text encoder after %.0fs without text queries", idle)

    def _encode_text_sync(self, text: str, sess: Any = None) -> list[float]:
        return self._encode_texts_sync([text], sess=sess, batch_size=1)[0]

    def _encode_texts_sync(
        self, texts: Sequence[str], *, sess: Any = None, batch_size: int = 128
    ) -> list[list[float]]:
        if not texts:
            return []
        sess = sess if sess is not None else self._text_sess
        input_names = {inp.name for inp in sess.get_inputs()}
        token_to_id = getattr(self._tokenizer, "token_to_id", None)
        eos_id = token_to_id("<|endoftext|>") if callable(token_to_id) else None
        if eos_id is None:
            eos_id = 49407
        encode_batch = getattr(self._tokenizer, "encode_batch", None)
        step = max(1, int(batch_size))
        results: list[list[float]] = []
        for start in range(0, len(texts), step):
            chunk = [str(t).lower() for t in texts[start : start + step]]
            encodings = (
                encode_batch(chunk)
                if callable(encode_batch)
                else [self._tokenizer.encode(t) for t in chunk]
            )
            max_len = max(max(len(enc.ids) for enc in encodings), 1)
            ids = np.full((len(chunk), max_len), eos_id, dtype=np.int64)
            mask = np.zeros((len(chunk), max_len), dtype=np.int64)
            for row_idx, enc in enumerate(encodings):
                seq = enc.ids
                n = len(seq)
                if n:
                    ids[row_idx, :n] = seq
                    mask[row_idx, :n] = 1
            inputs: dict[str, Any] = {"input_ids": ids}
            if "attention_mask" in input_names:
                inputs["attention_mask"] = mask
            embeds = sess.run(["text_embeds"], inputs)[0]
            for row in embeds:
                results.append(l2_normalize(row.tolist(), CLIP_DIM))
        return results

    def _encode_image_crops_sync(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]]
    ) -> list[list[float]]:
        with open_image(image_bytes) as img:
            img.load()
            w, h = img.size
            tensors = []
            for x1, y1, x2, y2 in regions or [(0.0, 0.0, 1.0, 1.0)]:
                left = max(0, min(w - 1, int(x1 * w)))
                top = max(0, min(h - 1, int(y1 * h)))
                right = max(left + 1, min(w, round(x2 * w)))
                bottom = max(top + 1, min(h, round(y2 * h)))
                tensors.append(preprocess_clip_image(img.crop((left, top, right, bottom))))
        embeds = self._run_vision(np.stack(tensors).astype(np.float32))
        return [l2_normalize(row.tolist(), CLIP_DIM) for row in embeds]

    def _run_vision(self, batch: np.ndarray) -> np.ndarray:
        sess = self._vision_sess
        if len(batch) > 1 and session_provider_label(sess) == MIGRAPHX_EP:
            # MIGraphX compiles a program per input shape, so keep the batch size at 1
            return np.concatenate(
                [sess.run(["image_embeds"], {"pixel_values": image[None]})[0] for image in batch]
            )
        return sess.run(["image_embeds"], {"pixel_values": batch})[0]

    def _encode_images_sync(self, images: list[bytes]) -> list[list[float] | None]:
        """Embed whole images in batched forward passes; undecodable images map to None."""
        tensors: list[np.ndarray] = []
        slots: list[int] = []
        for idx, data in enumerate(images):
            try:
                with open_image(data) as img:
                    img.load()
                    tensors.append(preprocess_clip_image(img))
                slots.append(idx)
            except Exception as exc:  # PIL raises many types for truncated/corrupt bytes
                LOG.debug("Skipping undecodable image #%d (%d bytes): %s", idx, len(data), exc)
        out: list[list[float] | None] = [None] * len(images)
        for start in range(0, len(tensors), CLIP_MAX_BATCH):
            batch = np.stack(tensors[start : start + CLIP_MAX_BATCH]).astype(np.float32)
            embeds = self._run_vision(batch)
            for offset, row in enumerate(embeds):
                out[slots[start + offset]] = l2_normalize(row.tolist(), CLIP_DIM)
        return out

    async def embed_images_batch(self, images: list[bytes]) -> list[list[float] | None]:
        if not images:
            return []
        await self.prepare()
        return await asyncio.to_thread(self._encode_images_sync, images)

    async def embed_text(self, text: str) -> list[float]:
        sess = await self._acquire_text_session()
        return await asyncio.to_thread(self._encode_text_sync, text, sess)

    async def embed_texts_batch(
        self, texts: Sequence[str], *, batch_size: int = 128
    ) -> list[list[float]]:
        if not texts:
            return []
        sess = await self._acquire_text_session()
        return await asyncio.to_thread(
            self._encode_texts_sync, list(texts), sess=sess, batch_size=batch_size
        )

    async def embed_image_crops(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]]
    ) -> list[list[float]]:
        await self.prepare()
        return await asyncio.to_thread(self._encode_image_crops_sync, image_bytes, regions)

    async def close(self) -> None:
        if self._unload_handle is not None:
            self._unload_handle.cancel()
            self._unload_handle = None
        if self._unload_task is not None and not self._unload_task.done():
            self._unload_task.cancel()
        self._unload_task = None
        self._text_sess = None
        vision = getattr(self._vision_sess, "wrapped", None)
        if isinstance(vision, CoreAIVisionSession):
            await asyncio.to_thread(vision.close)
        self._vision_sess = None
        self._tokenizer = None
        self._ready = False


class OllamaTextEmbedder:
    """Optional zero-download 768-dim embedder backed by Ollama (e.g., nomic-embed-text)."""

    model_name = CLIP_MODEL_NAME  # Protect basic Find Anything expects this model label for 768-dim
    dimensions = CLIP_DIM

    def __init__(self, config: EmbeddingsConfig) -> None:
        self.config = config
        self._session: aiohttp.ClientSession | None = None
        self.active_provider = f"ollama:{config.ollama_model}"

    async def prepare(self) -> None:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30),
                headers={"User-Agent": USER_AGENT},
            )

    async def embed_text(self, text: str) -> list[float]:
        await self.prepare()
        assert self._session is not None
        base = self.config.ollama_base_url.rstrip("/")
        url = f"{base}/embed" if base.endswith("/api") else f"{base}/api/embed"
        async with self._session.post(
            url, json={"model": self.config.ollama_model, "input": text}, allow_redirects=False
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Ollama embed HTTP {resp.status}")
            data = await resp.json()
        embeddings = data.get("embeddings") or []
        if not embeddings:
            raise RuntimeError("Ollama returned no embeddings")
        return l2_normalize(embeddings[0], CLIP_DIM)

    async def embed_image_crops(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]]
    ) -> list[list[float]]:
        raise NotImplementedError(
            "Ollama text embedder cannot directly embed raw images; use backend='clip' for image crops."
        )

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None


def create_embedder(
    config: EmbeddingsConfig, *, acceleration: AccelerationConfig | None = None
) -> Embedder:
    backend = config.backend.lower()
    if backend == "clip":
        return ClipOnnxEmbedder(config, acceleration=acceleration)
    if backend == "ollama":
        return OllamaTextEmbedder(config)
    raise ValueError(f"Unsupported embeddings backend: {config.backend!r}")
