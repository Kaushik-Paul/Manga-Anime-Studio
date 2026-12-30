"""Stage 1: Archive unpack, already-colored detection, and Magi v2 layout/OCR/character diarization."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from main.archive import read_folder_or_archive
from main.contracts import (
    CharacterProfile,
    DialogueLine,
    PanelRecord,
    load_manifest,
    save_manifest_atomic,
)
from main.references import filter_reference_pages, is_color_page

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


def _clip_box(box: list[float], w: int, h: int) -> list[int]:
    x1 = max(0, min(w - 1, int(round(box[0]))))
    y1 = max(0, min(h - 1, int(round(box[1]))))
    x2 = max(x1 + 1, min(w, int(round(box[2]))))
    y2 = max(y1 + 1, min(h, int(round(box[3]))))
    return [x1, y1, x2, y2]


def _box_center_inside(inner: list[int], outer: list[int]) -> bool:
    cx = (inner[0] + inner[2]) * 0.5
    cy = (inner[1] + inner[3]) * 0.5
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _relative_box(box: list[int], panel_box: list[int]) -> list[int]:
    px1, py1, px2, py2 = panel_box
    pw, ph = max(1, px2 - px1), max(1, py2 - py1)
    return [
        max(0, min(pw - 1, box[0] - px1)),
        max(0, min(ph - 1, box[1] - py1)),
        max(1, min(pw, box[2] - px1)),
        max(1, min(ph, box[3] - py1)),
    ]


def _run_fake_layout(
    pages: list[tuple[int, str, Image.Image]], work_dir: Path
) -> tuple[list[PanelRecord], dict[str, CharacterProfile]]:
    panels_dir = work_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    records: list[PanelRecord] = []
    chars = {
        "char_01": CharacterProfile(cluster_id="char_01", display_name="Speaker 1", gender_hint="female"),
        "narrator": CharacterProfile(cluster_id="narrator", display_name="Narrator", gender_hint="narrator"),
    }
    order = 0
    for page_idx, page_name, img in pages:
        rgb = img.convert("RGB")
        w, h = rgb.size
        colored = is_color_page(rgb)
        panel_id = f"p{page_idx:03d}_00"
        crop_rel = f"panels/{panel_id}.png"
        rgb.save(work_dir / crop_rel)
        line = DialogueLine(
            line_id=f"{panel_id}_l00",
            speaker_cluster_id="char_01",
            bubble_bbox_xyxy=[int(w * 0.08), int(h * 0.08), int(w * 0.45), int(h * 0.25)],
            speaker_face_xyxy=[int(w * 0.35), int(h * 0.25), int(w * 0.65), int(h * 0.55)],
            raw_ocr_text="Wait, don't go yet!",
            spoken_text="Wait, don't go yet!",
            lang="EN",
        )
        records.append(
            PanelRecord(
                panel_id=panel_id,
                page_name=page_name,
                page_index=page_idx,
                reading_order=order,
                panel_bbox_xyxy=[0, 0, w, h],
                raw_crop_path=crop_rel,
                already_colored=colored,
                scene_type="single_speaker",
                dialogue_lines=[line],
            )
        )
        chars["char_01"].sample_panel_ids.append(panel_id)
        order += 1
    return records, chars


def _run_magiv2_layout(
    pages: list[tuple[int, str, Image.Image]],
    work_dir: Path,
) -> tuple[list[PanelRecord], dict[str, CharacterProfile], dict]:
    import torch
    from transformers import AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model = AutoModel.from_pretrained("ragavsachdeva/magiv2", trust_remote_code=True).to(device).eval()

    # Magi v2 expects grayscale images converted to 3-channel RGB numpy arrays
    magi_inputs = [np.array(img.convert("L").convert("RGB")) for _, _, img in pages]
    chapter_pages = {"images": magi_inputs}
    with torch.no_grad():
        per_page_results = model.do_chapter_wide_prediction(
            chapter_pages["images"],
            character_bank={"images": [], "names": []},
            use_tqdm=False,
            do_ocr=True,
        )

    panels_dir = work_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    records: list[PanelRecord] = []
    characters: dict[str, CharacterProfile] = {
        "narrator": CharacterProfile(cluster_id="narrator", display_name="Narrator", gender_hint="narrator")
    }
    reading_order = 0

    for (page_idx, page_name, orig_img), res in zip(pages, per_page_results, strict=False):
        rgb = orig_img.convert("RGB")
        w, h = rgb.size
        colored = is_color_page(rgb)

        raw_panels = res.get("panels") or []
        if not raw_panels:
            raw_panels = [[0, 0, w, h]]

        raw_texts = res.get("texts") or []
        ocr_strings = res.get("ocr") or [""] * len(raw_texts)
        is_essential = res.get("is_essential_text") or [True] * len(raw_texts)
        raw_chars = res.get("characters") or []
        cluster_labels = res.get("character_cluster_labels") or list(range(len(raw_chars)))
        char_names = res.get("character_names") or []
        t2c_links = res.get("text_character_associations") or []
        text_to_char_idx = {int(t_idx): int(c_idx) for t_idx, c_idx in t2c_links}

        for p_local_idx, p_box_raw in enumerate(raw_panels):
            p_box = _clip_box(p_box_raw, w, h)
            # Skip tiny spurious boxes (< 4% of page width or height)
            if (p_box[2] - p_box[0]) < max(48, int(w * 0.06)) or (p_box[3] - p_box[1]) < max(48, int(h * 0.06)):
                continue

            panel_id = f"p{page_idx:03d}_{p_local_idx:02d}"
            crop_rel = f"panels/{panel_id}.png"
            crop = rgb.crop(tuple(p_box))
            crop.save(work_dir / crop_rel)

            panel_lines: list[DialogueLine] = []
            speakers_in_panel: set[str] = set()
            for t_idx, t_box_raw in enumerate(raw_texts):
                if t_idx < len(is_essential) and not is_essential[t_idx]:
                    continue
                t_box = _clip_box(t_box_raw, w, h)
                if not _box_center_inside(t_box, p_box):
                    continue
                ocr_text = (ocr_strings[t_idx] if t_idx < len(ocr_strings) else "").strip()
                if not ocr_text:
                    continue

                c_idx = text_to_char_idx.get(t_idx)
                speaker_body_rel: list[int] | None = None
                if c_idx is not None and 0 <= c_idx < len(raw_chars):
                    named = str(char_names[c_idx]).strip() if c_idx < len(char_names) else ""
                    if named and named.lower() != "other":
                        cluster_id = named if named.startswith("char_") else f"char_{named}"
                    else:
                        lbl = int(cluster_labels[c_idx]) if c_idx < len(cluster_labels) else c_idx
                        cluster_id = f"char_{lbl + 1:02d}"
                    c_box = _clip_box(raw_chars[c_idx], w, h)
                    if _box_center_inside(c_box, p_box):
                        speaker_body_rel = _relative_box(c_box, p_box)
                else:
                    cluster_id = "narrator"

                if cluster_id not in characters:
                    characters[cluster_id] = CharacterProfile(cluster_id=cluster_id, display_name=cluster_id)
                if panel_id not in characters[cluster_id].sample_panel_ids:
                    characters[cluster_id].sample_panel_ids.append(panel_id)
                if cluster_id != "narrator":
                    speakers_in_panel.add(cluster_id)

                panel_lines.append(
                    DialogueLine(
                        line_id=f"{panel_id}_l{len(panel_lines):02d}",
                        speaker_cluster_id=cluster_id,
                        bubble_bbox_xyxy=_relative_box(t_box, p_box),
                        speaker_body_xyxy=speaker_body_rel,
                        raw_ocr_text=ocr_text,
                        spoken_text=ocr_text,
                    )
                )

            scene_type = "pure_action"
            if len(speakers_in_panel) >= 2:
                scene_type = "multi_speaker"
            elif len(speakers_in_panel) == 1:
                scene_type = "single_speaker"
            elif panel_lines:
                scene_type = "offscreen_dialogue"

            records.append(
                PanelRecord(
                    panel_id=panel_id,
                    page_name=page_name,
                    page_index=page_idx,
                    reading_order=reading_order,
                    panel_bbox_xyxy=p_box,
                    raw_crop_path=crop_rel,
                    already_colored=colored,
                    scene_type=scene_type,
                    dialogue_lines=panel_lines,
                )
            )
            reading_order += 1

    peak_alloc = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / 1e9, 2) if device == "cuda" else 0.0
    meta = {
        "model_variant": "magiv2",
        "panels_processed": len(records),
        "peak_vram_allocated_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_res,
    }
    return records, characters, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Layout, OCR, and speaker diarization.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--telemetry-out", type=Path, default=None)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    entries = read_folder_or_archive(args.input)
    pages = [(e.index, e.name, e.open()) for e in entries]
    color_indices = filter_reference_pages([(idx, img) for idx, _, img in pages])
    input_is_colored = len(pages) > 0 and (sum(1 for _, _, img in pages if is_color_page(img)) / len(pages)) >= 0.6

    # Persist reference covers for Stage 3 Cobra colorization
    refs_dir = args.work_dir / "color_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    for idx, _, img in pages:
        if idx in color_indices:
            img.convert("RGB").save(refs_dir / f"ref_{idx:03d}.png")

    if args.fake:
        records, characters = _run_fake_layout(pages, args.work_dir)
        meta = {"model_variant": "fake_layout", "panels_processed": len(records)}
    else:
        records, characters, meta = _run_magiv2_layout(pages, args.work_dir)

    manifest = load_manifest(args.manifest)
    manifest.page_count = len(pages)
    manifest.input_is_colored = input_is_colored
    manifest.characters = characters
    manifest.panels = records
    save_manifest_atomic(manifest, args.manifest)

    if args.telemetry_out:
        args.telemetry_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Stage 1 complete: %d pages -> %d panels (colored=%s)", len(pages), len(records), input_is_colored)


if __name__ == "__main__":
    main()
