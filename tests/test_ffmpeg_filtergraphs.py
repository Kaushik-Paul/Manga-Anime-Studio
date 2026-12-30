"""Offline unit tests for FFmpeg filtergraphs, sidechain ducking, .ass subtitles, and fake E2E run."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from main.contracts import ChapterManifest, DialogueLine, PanelRecord
from main.pipeline.s5_voice import write_wav_pcm16
from main.pipeline.s6a_dialogue_anim import render_kenburns_video
from main.pipeline.s7_mastering import (
    build_ass_subtitles,
    build_episode_concat_command,
    build_panel_mux_command,
)


def test_ass_subtitle_generation_and_sidechain_filtergraph(tmp_path: Path) -> None:
    panel = PanelRecord(
        panel_id="p001_00",
        page_name="001.png",
        page_index=1,
        reading_order=0,
        panel_bbox_xyxy=[0, 0, 1280, 704],
        raw_crop_path="p.png",
        target_resolution=(1280, 704),
        dialogue_lines=[
            DialogueLine(
                line_id="p001_00_l00",
                speaker_cluster_id="char_01",
                bubble_bbox_xyxy=[10, 10, 100, 50],
                raw_ocr_text="HELLO!",
                spoken_text="Hello there!",
                audio_duration_sec=1.5,
            )
        ],
    )
    manifest = ChapterManifest(job_id="j1", source_archive_name="t.cbz", panels=[panel])
    ass = build_ass_subtitles(panel, manifest, tmp_path / "p001_00.ass")
    assert ass is not None and ass.is_file()
    content = ass.read_text(encoding="utf-8")
    assert "AnimeDialogue" in content
    assert "Hello there!" in content

    raw_vid = tmp_path / "raw.mp4"
    voice = tmp_path / "voice.wav"
    foley = tmp_path / "foley.wav"
    for p in (raw_vid, voice, foley):
        p.write_bytes(b"stub")

    cmd = build_panel_mux_command(raw_vid, tmp_path / "out.mp4", voice_wav=voice, foley_wav=foley, ass_path=ass)
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "sidechaincompress" in fc
    assert "amix=inputs=2" in fc
    assert "fps=24" in fc
    assert "ass=" in fc

    concat_cmd = build_episode_concat_command([tmp_path / "c1.mp4", tmp_path / "c2.mp4"], tmp_path / "ep.mp4")
    assert "concat=n=2:v=1:a=1" in concat_cmd[concat_cmd.index("-filter_complex") + 1]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_real_ffmpeg_kenburns_and_sidechain_mux(tmp_path: Path) -> None:
    img_path = tmp_path / "panel.png"
    Image.new("RGB", (640, 352), (180, 120, 140)).save(img_path)
    raw_mp4 = render_kenburns_video(
        img_path, tmp_path / "raw.mp4", num_frames=33, fps=24, resolution=(640, 352)
    )
    assert raw_mp4.is_file() and raw_mp4.stat().st_size > 1000

    t = np.linspace(0, 1.375, int(24000 * 1.375), dtype=np.float32)
    voice = tmp_path / "voice.wav"
    foley = tmp_path / "foley.wav"
    write_wav_pcm16(voice, 0.2 * np.sin(2 * np.pi * 300 * t), 24000)
    write_wav_pcm16(foley, 0.1 * np.sin(2 * np.pi * 110 * t), 24000)

    out_mp4 = tmp_path / "mastered.mp4"
    cmd = build_panel_mux_command(
        raw_mp4, out_mp4, voice_wav=voice, foley_wav=foley, target_fps=24, burn_subtitles=False
    )
    subprocess.run(cmd, check=True, capture_output=True, timeout=15)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000

    # Regression: silent panels (no voice, no foley) must terminate quickly at video EOF
    silent_mp4 = tmp_path / "silent_mastered.mp4"
    silent_cmd = build_panel_mux_command(
        raw_mp4, silent_mp4, voice_wav=None, foley_wav=None, target_fps=24, burn_subtitles=False
    )
    subprocess.run(silent_cmd, check=True, capture_output=True, timeout=15)
    assert silent_mp4.is_file() and silent_mp4.stat().st_size > 1000
