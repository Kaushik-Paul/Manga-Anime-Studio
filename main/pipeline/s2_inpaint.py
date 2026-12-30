"""Stage 2: Speech-bubble detection, bounded interior flood-fill mask refinement, and LaMa inpainting."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from main.contracts import load_manifest, save_manifest_atomic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

# Maximum share of a panel a single flood-filled bubble may cover before rejecting as a leak
MAX_FLOOD_AREA_SHARE = 0.42
MASK_DILATION_PX = 7
CONTEXT_SHARE = 0.5
MIN_CONTEXT_PX = 32


def build_bubble_removal_mask(
    image_rgb: np.ndarray,
    bubble_boxes: list[list[int]],
    text_free_boxes: list[list[int]] | None = None,
    *,
    dilation_px: int = MASK_DILATION_PX,
    max_flood_area_share: float = MAX_FLOOD_AREA_SHARE,
) -> np.ndarray:
    """Build a binary (0/255 uint8) inpaint mask that erases speech bubbles, tails, and free text.

    For each detected speech bubble box:
    1. Marks the box interior.
    2. Seeds a bounded flood-fill from bright pixels near the box center so white bubble
       interiors (including curved tails) expand to their ink outlines.
    3. Rejects any flood-fill whose area exceeds `max_flood_area_share * panel_area` so an
       open/borderless bubble never leaks across a white background.
    4. Dilates by `dilation_px` so dark ink bubble outlines are completely consumed by LaMa.
    """
    h, w = image_rgb.shape[:2]
    panel_area = max(1, h * w)
    mask = np.zeros((h, w), dtype=np.uint8)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # Free-floating SFX / narration text boxes (no flood-fill)
    for box in text_free_boxes or []:
        x1, y1, x2, y2 = (
            max(0, min(w - 1, int(box[0]))),
            max(0, min(h - 1, int(box[1]))),
            max(1, min(w, int(box[2]))),
            max(1, min(h, int(box[3]))),
        )
        mask[y1:y2, x1:x2] = 255

    for box in bubble_boxes:
        x1, y1, x2, y2 = (
            max(0, min(w - 1, int(box[0]))),
            max(0, min(h - 1, int(box[1]))),
            max(1, min(w, int(box[2]))),
            max(1, min(h, int(box[3]))),
        )
        if x2 <= x1 or y2 <= y1:
            continue

        # Always include the detected bubble box
        mask[y1:y2, x1:x2] = 255

        # Find bright interior seeds inside the bubble box for bounded flood-fill
        sub_gray = gray[y1:y2, x1:x2]
        bright_ys, bright_xs = np.where(sub_gray >= 220)
        if len(bright_xs) == 0:
            continue

        # Pick up to 3 seeds near the box center
        cx, cy = (x2 - x1) * 0.5, (y2 - y1) * 0.5
        dists = (bright_xs - cx) ** 2 + (bright_ys - cy) ** 2
        order = np.argsort(dists)[:3]

        # Restrict flood-fill to a generous bounding ROI around the bubble to cap leak radius
        pad_x = max(24, int((x2 - x1) * 0.6))
        pad_y = max(24, int((y2 - y1) * 0.6))
        rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        roi_gray = gray[ry1:ry2, rx1:rx2]

        # Edge barrier: dark ink pixels (< 140) stop flood fill
        interior = (roi_gray >= 200).astype(np.uint8)
        roi_h, roi_w = interior.shape
        flood_accum = np.zeros((roi_h, roi_w), dtype=np.uint8)

        for idx in order:
            sx = int(bright_xs[idx] + x1 - rx1)
            sy = int(bright_ys[idx] + y1 - ry1)
            if not (0 <= sx < roi_w and 0 <= sy < roi_h) or interior[sy, sx] == 0:
                continue
            ff_mask = np.zeros((roi_h + 2, roi_w + 2), dtype=np.uint8)
            work = interior.copy()
            cv2.floodFill(work, ff_mask, (sx, sy), 2)
            region = (work == 2).astype(np.uint8)
            area = int(region.sum())
            if area <= max_flood_area_share * panel_area:
                flood_accum = np.maximum(flood_accum, region * 255)

        if flood_accum.any():
            # Close small text holes inside the flooded bubble interior
            close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            flood_accum = cv2.morphologyEx(flood_accum, cv2.MORPH_CLOSE, close_k)
            mask[ry1:ry2, rx1:rx2] = np.maximum(mask[ry1:ry2, rx1:rx2], flood_accum)

    if mask.any() and dilation_px > 0:
        k = max(3, dilation_px * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)

    return mask


def compute_context_boxes(mask: np.ndarray, shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """Compute merged context crop boxes around masked regions (mirrors Manga-Translator-OCR)."""
    page_h, page_w = shape
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    boxes: list[list[int]] = []
    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i, :4])
        margin = max(MIN_CONTEXT_PX, int(max(w, h) * CONTEXT_SHARE))
        boxes.append(
            [
                max(0, x - margin),
                max(0, y - margin),
                min(page_w, x + w + margin),
                min(page_h, y + h + margin),
            ]
        )
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [(b[0], b[1], b[2], b[3]) for b in boxes]


def _inpaint_opencv_fallback(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    healed = cv2.inpaint(bgr, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return cv2.cvtColor(healed, cv2.COLOR_BGR2RGB)


def _detect_bubbles_rtdetr(
    processor, model, device: str, pil_img: Image.Image
) -> tuple[list[list[int]], list[list[int]]]:
    import torch

    inputs = processor(images=pil_img, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([[pil_img.height, pil_img.width]], device=device)
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.35)[0]

    bubbles: list[list[int]] = []
    text_free: list[list[int]] = []
    for _score, label, box in zip(results["scores"], results["labels"], results["boxes"], strict=False):
        coords = [int(round(x)) for x in box.tolist()]
        lbl = int(label.item())
        if lbl == 0:
            bubbles.append(coords)
        elif lbl == 2:
            text_free.append(coords)
    return bubbles, text_free


def _inpaint_lama_onnx(session, crop_rgb: np.ndarray, crop_mask: np.ndarray, max_side: int = 1024) -> np.ndarray:
    """Inpaint RGB crop using manga-tuned LaMa ONNX (`ogkalu/lama-manga-onnx-dynamic`)."""
    h, w = crop_mask.shape
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        small = cv2.resize(crop_rgb, size, interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(crop_mask, size, interpolation=cv2.INTER_NEAREST)
    else:
        small, small_mask = crop_rgb, crop_mask

    sh, sw = small_mask.shape
    pad_h, pad_w = (-sh) % 8, (-sw) % 8
    padded_rgb = np.pad(small, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
    padded_mask = np.pad(small_mask, ((0, pad_h), (0, pad_w)), mode="symmetric")

    image_in = padded_rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    mask_in = (padded_mask > 127).astype(np.float32)[None, None]
    inputs = session.get_inputs()
    out = session.run(None, {inputs[0].name: image_in, inputs[1].name: mask_in})[0]
    out = np.clip(out[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)[:sh, :sw]
    if scale < 1.0:
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    keep = (crop_mask > 127)[..., None]
    return np.where(keep, out, crop_rgb)


def _load_lama_onnx_session():
    import onnxruntime as ort  # type: ignore[import-not-found]

    from main.worker_envs.download_weights import ensure_model

    model_dir = ensure_model("lama_manga")
    onnx_path = model_dir / "lama-manga-dynamic.onnx"
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Speech-bubble mask refinement and LaMa inpainting.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--telemetry-out", type=Path, default=None)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    masks_dir = args.work_dir / "masks"
    clean_dir = args.work_dir / "cleaned"
    masks_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    processor = model = lama = None
    device = "cpu"
    if not args.fake:
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        processor = AutoImageProcessor.from_pretrained("ogkalu/comic-text-and-bubble-detector")
        model = AutoModelForObjectDetection.from_pretrained("ogkalu/comic-text-and-bubble-detector").to(device).eval()
        try:
            lama = _load_lama_onnx_session()
        except Exception as exc:
            log.warning("LaMa ONNX unavailable (%s); falling back to OpenCV Telea inpainting.", exc)

    for panel in manifest.panels:
        raw_img = Image.open(args.work_dir / panel.raw_crop_path).convert("RGB")
        rgb_arr = np.asarray(raw_img)

        bubble_boxes = [line.bubble_bbox_xyxy for line in panel.dialogue_lines]
        text_free_boxes: list[list[int]] = []
        if not args.fake and processor is not None and model is not None:
            det_bubbles, det_free = _detect_bubbles_rtdetr(processor, model, device, raw_img)
            bubble_boxes.extend(det_bubbles)
            text_free_boxes.extend(det_free)

        mask = build_bubble_removal_mask(rgb_arr, bubble_boxes, text_free_boxes)
        mask_rel = f"masks/{panel.panel_id}.png"
        Image.fromarray(mask).save(args.work_dir / mask_rel)
        panel.bubble_mask_path = mask_rel

        if not mask.any():
            healed_arr = rgb_arr
        elif args.fake or lama is None:
            healed_arr = _inpaint_opencv_fallback(rgb_arr, mask)
        else:
            healed_arr = rgb_arr.copy()
            for x1, y1, x2, y2 in compute_context_boxes(mask, rgb_arr.shape[:2]):
                healed_crop = _inpaint_lama_onnx(lama, rgb_arr[y1:y2, x1:x2], mask[y1:y2, x1:x2])
                healed_arr[y1:y2, x1:x2] = healed_crop

        clean_rel = f"cleaned/{panel.panel_id}.png"
        Image.fromarray(healed_arr).save(args.work_dir / clean_rel)
        panel.cleaned_path = clean_rel

    save_manifest_atomic(manifest, args.manifest)

    meta: dict = {
        "model_variant": "fake_inpaint" if args.fake else ("rtdetr+lama_onnx" if lama is not None else "rtdetr+telea"),
        "panels_processed": len(manifest.panels),
    }
    if not args.fake:
        import torch

        if torch.cuda.is_available():
            meta["peak_vram_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            meta["peak_vram_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    if args.telemetry_out:
        args.telemetry_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Stage 2 complete: cleaned %d panels (%s)", len(manifest.panels), meta["model_variant"])


if __name__ == "__main__":
    main()
