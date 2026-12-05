"""Bounds on bytes and text that arrive from the controller, cameras and model endpoints."""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone import imaging
from keystone.embedder import CLIP_IMAGE_SIZE, preprocess_clip_image
from keystone.imaging import open_image
from keystone.tls import read_limited
from keystone.vlm import _strip_fences, _strip_think_and_fences
from keystone.worker import WorkerService


def _encoded(size: tuple[int, int], fmt: str) -> bytes:
    out = BytesIO()
    Image.new("RGB", size, (10, 120, 200)).save(out, format=fmt)
    return out.getvalue()


def test_open_image_takes_raster_formats_and_bounds_the_canvas(monkeypatch: pytest.MonkeyPatch):
    for fmt in ("JPEG", "PNG", "WEBP"):
        with open_image(_encoded((32, 16), fmt)) as img:
            assert img.size == (32, 16)
    # Pillow would open these by default; TIFF and PPM are not what Protect or ffmpeg send.
    for fmt in ("TIFF", "PPM"):
        with pytest.raises(OSError):
            open_image(_encoded((32, 16), fmt))
    monkeypatch.setattr(imaging, "MAX_IMAGE_PIXELS", 32 * 16 - 1)
    with pytest.raises(Image.DecompressionBombError):
        open_image(_encoded((32, 16), "PNG"))


def test_clip_preprocessing_trims_an_extreme_strip_before_resizing(monkeypatch: pytest.MonkeyPatch):
    resized: list[tuple[int, int]] = []
    original = Image.Image.resize

    def spy(self, size, *args, **kwargs):
        resized.append(size)
        return original(self, size, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "resize", spy)
    for size in ((1, 20_000), (20_000, 1)):
        tensor = preprocess_clip_image(Image.new("RGB", size, (10, 120, 200)))
        assert tensor.shape == (3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE)
    assert max(max(size) for size in resized) == CLIP_IMAGE_SIZE * 8

    # Ordinary aspect ratios take the same path as before.
    rng = np.random.default_rng(0)
    wide = Image.fromarray(rng.integers(0, 255, (90, 400, 3), dtype=np.uint8))
    resized.clear()
    preprocess_clip_image(wide)
    assert resized == [(996, CLIP_IMAGE_SIZE)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('```JSON{"a": 1}```', '{"a": 1}'),
        ('  ```\n{"a": 1}  ', '{"a": 1}'),
        ('{"a": 1}\n```', '{"a": 1}'),
        ("```", ""),
        ("plain text", "plain text"),
    ],
)
def test_strip_fences(text: str, expected: str):
    assert _strip_fences(text) == expected
    assert _strip_think_and_fences(f"<think>hmm</think>{text}") == expected


def test_strip_fences_is_linear_in_whitespace():
    # The old trailing-fence regex took minutes on input like this.
    assert _strip_fences("x" + " " * 2_000_000 + "y").startswith("x ")


async def test_read_limited_stops_at_the_limit():
    async def handler(request: web.Request) -> web.StreamResponse:
        size = int(request.query["size"])
        if "declared" in request.query:
            return web.Response(body=b"x" * size)
        resp = web.StreamResponse()
        await resp.prepare(request)
        for _ in range(size // 1024):
            await resp.write(b"x" * 1024)
        return resp

    app = web.Application()
    app.router.add_get("/", handler)
    async with TestClient(TestServer(app)) as client:
        for query in ("size=4096&declared=1", "size=4096"):
            async with client.get(f"/?{query}") as resp:
                assert await read_limited(resp, 4096) == b"x" * 4096
            async with client.get(f"/?{query}") as resp:
                with pytest.raises(ValueError, match="4095-byte limit"):
                    await read_limited(resp, 4095)


@pytest.mark.parametrize(
    ("raw", "resolved"),
    [
        ("/api/video/export?camera=1", "https://192.0.2.10:7444/api/video/export?camera=1"),
        ("https://192.0.2.10:7444/x", "https://192.0.2.10:7444/x"),
        ("HTTPS://192.0.2.10:7444/x", "HTTPS://192.0.2.10:7444/x"),
        ("https://192.0.2.66/x", None),
        ("HTTPS://192.0.2.66/x", None),
        (" https://192.0.2.66/x", None),
        ("ftp://192.0.2.10/x", None),
    ],
)
def test_controller_urls_must_name_the_controller(raw: str, resolved: str | None):
    worker = SimpleNamespace(
        config=SimpleNamespace(controller=SimpleNamespace(host="192.0.2.10")),
        media_origin="https://192.0.2.10:7444",
    )
    if resolved is None:
        with pytest.raises(ValueError, match="non-controller"):
            WorkerService._resolve_controller_url(worker, raw)
    else:
        assert WorkerService._resolve_controller_url(worker, raw) == resolved
