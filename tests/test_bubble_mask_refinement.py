"""Offline unit tests for Stage 2 bubble mask refinement and Stage 3 divisible-by-32 canvas framing."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from main.contracts import select_target_canvas
from main.pipeline.s2_inpaint import build_bubble_removal_mask, compute_context_boxes
from main.pipeline.s3_colorize import normalize_panel_canvas


def test_bounded_flood_fill_captures_enclosed_bubble_and_blocks_leak() -> None:
    # Dark anime scene (gray=70) with a closed white speech bubble drawn in black ink
    img = np.full((300, 300, 3), 70, dtype=np.uint8)
    cv2.ellipse(img, (100, 100), (50, 35), 0, 0, 360, (255, 255, 255), thickness=-1)
    cv2.ellipse(img, (100, 100), (50, 35), 0, 0, 360, (10, 10, 10), thickness=3)
    # Text strokes inside the bubble
    cv2.putText(img, "HI!", (75, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2)

    # Box slightly smaller than the full ellipse -> flood fill + dilation should cover full bubble
    mask = build_bubble_removal_mask(img, bubble_boxes=[[70, 80, 130, 120]], dilation_px=7)
    assert mask[100, 100] == 255
    assert mask[100, 148] == 255  # bubble outline consumed
    assert mask[250, 250] == 0  # background untouched


def test_flood_fill_rejects_unbounded_white_page_leak() -> None:
    # Pure white panel (open borderless background) -> flood fill must NOT wipe >42% of panel
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    mask = build_bubble_removal_mask(img, bubble_boxes=[[20, 20, 60, 60]], dilation_px=3, max_flood_area_share=0.42)
    covered_share = float((mask > 0).mean())
    assert covered_share < 0.20


def test_context_boxes_merge_overlapping_regions() -> None:
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[20:40, 20:40] = 255
    mask[35:55, 35:55] = 255
    mask[160:180, 160:180] = 255
    boxes = compute_context_boxes(mask, (200, 200))
    assert len(boxes) == 2


def test_normalize_panel_canvas_divisible_by_32() -> None:
    for w, h in [(1000, 600), (600, 1100), (180, 1200), (700, 720)]:
        img = Image.new("RGB", (w, h), (180, 140, 120))
        res, strat = select_target_canvas(w, h, tier="720p")
        out = normalize_panel_canvas(img, res, strat)
        assert out.size == res
        assert out.width % 32 == 0 and out.height % 32 == 0
