"""Offline tests for Pydantic contracts, DiT frame math, canvas selection, and atomic manifest IO."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from main.contracts import (
    ChapterManifest,
    DialogueLine,
    PanelRecord,
    align_dit_frames,
    load_manifest,
    save_manifest_atomic,
    select_target_canvas,
)


@pytest.mark.parametrize(
    ("duration_sec", "fps", "expected"),
    [
        (0.0, 24, 33),
        (1.0, 24, 41),  # (1.0 + 0.25 + 0.35) * 24 = 38.4 -> ceil 39 -> next 4k+1 is 41
        (2.5, 24, 77),  # 3.1 * 24 = 74.4 -> 75 -> 77
        (3.0, 24, 89),  # 3.6 * 24 = 86.4 -> 87 -> 89
        (15.0, 24, 241),  # clamped at max_frames
    ],
)
def test_align_dit_frames(duration_sec: float, fps: int, expected: int) -> None:
    frames = align_dit_frames(duration_sec, fps=fps)
    assert frames == expected
    assert (frames - 1) % 4 == 0


def test_align_dit_frames_invalid_args() -> None:
    with pytest.raises(ValueError):
        align_dit_frames(1.0, fps=0)
    with pytest.raises(ValueError):
        align_dit_frames(1.0, min_frames=32)


def test_select_target_canvas_all_aspects() -> None:
    assert select_target_canvas(1400, 800, tier="720p") == ((1280, 704), "landscape_pad")
    assert select_target_canvas(700, 1200, tier="720p") == ((704, 1280), "portrait_pad")
    assert select_target_canvas(900, 900, tier="720p") == ((768, 768), "landscape_pad")
    assert select_target_canvas(200, 1200, tier="720p") == ((704, 1280), "smart_crop_pan")
    assert select_target_canvas(1400, 800, tier="480p") == ((832, 480), "landscape_pad")
    assert select_target_canvas(600, 1000, square_mode=True) == ((768, 768), "landscape_pad")


def test_contracts_validation_and_atomic_roundtrip(tmp_path: Path) -> None:
    line = DialogueLine(
        line_id="p01_l01",
        speaker_cluster_id="char_01",
        bubble_bbox_xyxy=[10, 20, 110, 90],
        raw_ocr_text="HEY!",
        spoken_text="Hey!",
        emo_vector=[0.0, 1.5, -0.2, 0.0, 0.0, 0.0, 0.3, 0.0],
        duration_factor=3.5,
    )
    assert line.emo_vector[1] == 1.0
    assert line.emo_vector[2] == 0.0
    assert line.duration_factor == 2.0

    panel = PanelRecord(
        panel_id="p001_00",
        page_name="001.png",
        page_index=1,
        reading_order=0,
        panel_bbox_xyxy=[0, 0, 512, 512],
        raw_crop_path="panels/p001_00.png",
        target_resolution=(1280, 704),
        target_frames=81,
        dialogue_lines=[line],
    )
    manifest = ChapterManifest(job_id="job-1", source_archive_name="test.cbz", page_count=1, panels=[panel])
    dest = tmp_path / "manifest.json"
    save_manifest_atomic(manifest, dest)
    loaded = load_manifest(dest)
    assert loaded.job_id == "job-1"
    assert loaded.panels[0].dialogue_lines[0].spoken_text == "Hey!"
    assert not (tmp_path / "manifest.json.tmp").exists()


def test_invalid_resolution_or_frames_rejected() -> None:
    with pytest.raises(ValidationError):
        PanelRecord(
            panel_id="bad_res",
            page_name="1.png",
            page_index=1,
            reading_order=0,
            panel_bbox_xyxy=[0, 0, 100, 100],
            raw_crop_path="a.png",
            target_resolution=(1000, 700),
        )
    with pytest.raises(ValidationError):
        PanelRecord(
            panel_id="bad_frames",
            page_name="1.png",
            page_index=1,
            reading_order=0,
            panel_bbox_xyxy=[0, 0, 100, 100],
            raw_crop_path="a.png",
            target_frames=80,
        )
