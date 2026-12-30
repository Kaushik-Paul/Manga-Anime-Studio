"""Shared pytest fixtures for offline unit tests (no GPU, no network)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def sample_manga_zip(tmp_path: Path) -> Path:
    """Create a lightweight synthetic ZIP/CBZ with 1 colored cover + 2 grayscale pages."""
    zip_path = tmp_path / "[Group] Test Chapter (01) [EN].cbz"
    with zipfile.ZipFile(zip_path, "w") as zf:
        # Colored cover (natural warm skin tones + blue hair)
        cover = Image.new("RGB", (256, 384), (235, 195, 165))
        for x in range(256):
            for y in range(120):
                cover.putpixel((x, y), (40, 80, 190))
        buf = io.BytesIO()
        cover.save(buf, format="PNG")
        zf.writestr("001_cover.png", buf.getvalue())

        # B&W page 2 and page 10 (to test natural sorting)
        for name in ("page_10.png", "page_2.png"):
            img = Image.new("L", (256, 384), 245)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            zf.writestr(name, buf.getvalue())

        # Noise entries that must be skipped safely
        zf.writestr("__MACOSX/._001_cover.png", b"junk")
        zf.writestr("ComicInfo.xml", b"<ComicInfo/>")
        zf.writestr("../escape.png", b"evil")
    return zip_path
