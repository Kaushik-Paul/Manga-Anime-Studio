"""Detect already-colored pages & color covers (reusing Manga-Colorization heuristics).

Used in two ways:
1. Auto-skip Cobra colorization when an uploaded archive is already colored (e.g., outputs
   from `kaushikpaul/manga-colorization` or full-color chapters).
2. Select clean colored covers as series color references for B&W chapters.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

THUMB = 256
PARTIAL_COLOR_MID_SHARE = 0.20
PARTIAL_COLOR_THRESHOLD = 0.60
NATURAL_SKIN_THRESHOLD = 0.05
BOOTSTRAP_REFERENCES = 4


def color_fraction(img: Image.Image) -> float:
    thumb = img.convert("RGB")
    thumb.thumbnail((THUMB, THUMB))
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.float32) / 255.0
    s, v = hsv[..., 1], hsv[..., 2]
    return float(((s > 0.25) & (v > 0.15) & (v < 0.97)).mean())


def natural_skin_fraction(img: Image.Image) -> float:
    thumb = img.convert("RGB")
    thumb.thumbnail((THUMB, THUMB))
    hsv_s = np.asarray(thumb.convert("HSV"), dtype=np.float32)[..., 1] / 255.0
    ycc = np.asarray(thumb.convert("YCbCr"), dtype=np.float32)
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    return float(((cr > 4.0) & (cb < -2.0) & (y > 80.0) & (y < 248.0) & (hsv_s < 0.65)).mean())


def grayscale_midtone_fraction(img: Image.Image) -> float:
    thumb = img.convert("RGB")
    thumb.thumbnail((THUMB, THUMB))
    ycc = np.asarray(thumb.convert("YCbCr"), dtype=np.float32)
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    mid = (y >= 45.0) & (y <= 238.0)
    if float(mid.mean()) < PARTIAL_COLOR_MID_SHARE:
        return 0.0
    return float((np.hypot(cb[mid], cr[mid]) < 5.0).mean())


def is_partial_color(img: Image.Image) -> bool:
    return grayscale_midtone_fraction(img) >= PARTIAL_COLOR_THRESHOLD


def is_spot_color_manga(img: Image.Image) -> bool:
    return is_partial_color(img) and natural_skin_fraction(img) < 0.03


def is_color_page(img: Image.Image, threshold: float = 0.02) -> bool:
    """Return True if a page/panel is already genuinely colored (not B&W with spot-color bubbles)."""
    return color_fraction(img) >= threshold and not is_spot_color_manga(img)


def is_monochrome_tint(img: Image.Image) -> bool:
    thumb = img.convert("RGB")
    thumb.thumbnail((THUMB, THUMB))
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    colored = (s > 0.25) & (v > 0.15) & (v < 0.97)
    if int(colored.sum()) < 20:
        return False
    white_paper = float(((v > 0.90) & (s < 0.15)).mean())
    if white_paper < 0.30:
        return False
    neutral_black = float(((v < 0.25) & (s < 0.25)).mean())
    if neutral_black >= 0.001:
        return False
    dark = v <= max(float(np.percentile(v, 5)), 0.35)
    if not dark.any() or float(np.median(s[dark])) < 0.30:
        return False
    hist, _ = np.histogram(h[colored], bins=36, range=(0.0, 1.0))
    dom_h = (int(hist.argmax()) + 0.5) / 36.0
    dh = np.abs(h[colored] - dom_h)
    dh = np.minimum(dh, 1.0 - dh)
    return float((dh <= 20.0 / 360.0).mean()) >= 0.85


def is_graphic_banner(img: Image.Image) -> bool:
    thumb = img.convert("RGB")
    thumb.thumbnail((THUMB, THUMB))
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.float32) / 255.0
    s, v = hsv[..., 1], hsv[..., 2]
    colored = (s > 0.25) & (v > 0.15)
    if not colored.any():
        return False
    white_paper = float(((v > 0.90) & (s < 0.15)).mean())
    hi_sat = float((s[colored] > 0.65).mean())
    return white_paper >= 0.30 and hi_sat >= 0.40 and natural_skin_fraction(thumb) < 0.02


def filter_reference_pages(pages: list[tuple[int, Image.Image]]) -> list[int]:
    """Return indices of clean colored pages suitable as Cobra color references."""
    kept = [
        (i, img)
        for i, img in pages
        if is_color_page(img)
        and not is_monochrome_tint(img)
        and not is_graphic_banner(img)
        and not is_partial_color(img)
    ]
    if not kept:
        return []
    with_skin = [i for i, img in kept if natural_skin_fraction(img) >= NATURAL_SKIN_THRESHOLD]
    return with_skin if with_skin else [i for i, _ in kept]


def bootstrap_score(img: Image.Image) -> float:
    """Score a colorized page as a synthetic reference when an archive has no color cover."""
    thumb = img.convert("RGB")
    thumb.thumbnail((384, 384))
    cf = color_fraction(thumb)
    if cf < 0.05:
        return -1.0
    ycc = np.asarray(thumb.convert("YCbCr"), dtype=np.float32)
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    ch = np.hypot(cb, cr)
    warm = float(((cr > 6.0) & (cb < 2.0) & (y > 90.0) & (y < 245.0)).mean())
    if warm < 0.08:
        return -1.0
    cool = float((((cr < -6.0) | ((cb > 8.0) & (cr < 4.0))) & (ch > 10.0)).mean())
    if cool > 0.06:
        return -1.0
    return warm + 0.5 * min(cf, 0.5) - 4.0 * cool


def pick_bootstrap_references(images: list[Image.Image], max_refs: int = BOOTSTRAP_REFERENCES) -> list[Image.Image]:
    scored = [(bootstrap_score(img), i, img) for i, img in enumerate(images)]
    kept = [item for item in scored if item[0] > 0.1]
    kept.sort(key=lambda item: (-item[0], item[1]))
    return [img for _, _, img in kept[:max_refs]]
