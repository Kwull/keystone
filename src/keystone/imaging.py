"""Decoding of image bytes that arrive over the network."""

from __future__ import annotations

from io import BytesIO

from PIL import Image

# What Protect, ffmpeg and cameras produce. Left to itself Pillow tries every plugin it
# ships, including ones that hand the bytes to an external program (EPS to Ghostscript).
# Multi-picture JPEGs (MPO) open through the JPEG plugin.
RASTER_FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "GIF")
# A decoded canvas costs 3-4 bytes per pixel however small the file; 50 MP covers 8K frames.
MAX_IMAGE_PIXELS = 50_000_000


def open_image(data: bytes) -> Image.Image:
    """Open untrusted image bytes without decoding them: raster formats, bounded canvas."""
    img = Image.open(BytesIO(data), formats=RASTER_FORMATS)
    width, height = img.size
    if width * height > MAX_IMAGE_PIXELS:
        img.close()
        raise Image.DecompressionBombError(f"Image canvas too large ({width}x{height})")
    return img
