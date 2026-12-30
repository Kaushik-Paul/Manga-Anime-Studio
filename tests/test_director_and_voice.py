"""Offline tests for Stage 4 VLM Director JSON parsing/archetypes and Stage 5 audio framing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from main.contracts import ChapterManifest, CharacterProfile, DialogueLine, PanelRecord
from main.pipeline.s4_director import (
    apply_director_payload,
    assign_cast_archetypes,
    clean_manga_ocr_text,
    detect_vlm_refusal,
    extract_json_object,
)
from main.pipeline.s5_voice import (
    TARGET_SR,
    pad_audio_to_dit_frames,
    read_wav_float32,
    render_voice_matrix_html,
    write_wav_pcm16,
)


def test_vlm_json_extraction_and_refusal_detection() -> None:
    raw = '```json\n{"scene_type": "single_speaker", "camera_motion": "push_in"}\n```'
    parsed = extract_json_object(raw)
    assert parsed is not None
    assert parsed["scene_type"] == "single_speaker"
    assert detect_vlm_refusal("I cannot assist with explicit sexual content.")
    assert not detect_vlm_refusal(raw)
    assert clean_manga_ocr_text("WAIT... I'M COMING TOO!") == "Wait... I'm coming too!"


def test_cast_archetype_assignment_unique_per_speaker() -> None:
    manifest = ChapterManifest(
        job_id="j1",
        source_archive_name="a.cbz",
        characters={
            "narrator": CharacterProfile(cluster_id="narrator", gender_hint="narrator"),
            "char_01": CharacterProfile(cluster_id="char_01", gender_hint="female", sample_panel_ids=["p1", "p2"]),
            "char_02": CharacterProfile(cluster_id="char_02", gender_hint="female", sample_panel_ids=["p1"]),
            "char_03": CharacterProfile(cluster_id="char_03", gender_hint="male", sample_panel_ids=["p2"]),
        },
        panels=[
            PanelRecord(
                panel_id="p1",
                page_name="1.png",
                page_index=1,
                reading_order=0,
                panel_bbox_xyxy=[0, 0, 512, 512],
                raw_crop_path="p1.png",
                dialogue_lines=[
                    DialogueLine(
                        line_id="p1_l0",
                        speaker_cluster_id="char_01",
                        bubble_bbox_xyxy=[0, 0, 50, 50],
                        raw_ocr_text="HELLO!",
                    )
                ],
            )
        ],
    )
    apply_director_payload(manifest.panels[0], {"scene_type": "single_speaker", "sfx_prompt": "wind"}, manifest)
    assign_cast_archetypes(manifest)
    ids = [c.archetype_id for c in manifest.characters.values()]
    assert len(set(ids)) == len(ids)
    assert manifest.characters["narrator"].archetype_id == "cinematic_narrator"
    assert manifest.panels[0].dialogue_lines[0].spoken_text == "Hello!"


def test_director_filters_visual_sfx_captions_from_tts() -> None:
    panel = PanelRecord(
        panel_id="p2",
        page_name="2.png",
        page_index=2,
        reading_order=0,
        panel_bbox_xyxy=[0, 0, 512, 512],
        raw_crop_path="p2.png",
        scene_type="single_speaker",
        dialogue_lines=[
            DialogueLine(
                line_id="p2_l0",
                speaker_cluster_id="char_01",
                bubble_bbox_xyxy=[0, 0, 40, 40],
                raw_ocr_text="Twitch",
            ),
            DialogueLine(
                line_id="p2_l1",
                speaker_cluster_id="char_01",
                bubble_bbox_xyxy=[40, 0, 90, 40],
                raw_ocr_text="Don't move!",
            ),
        ],
    )
    manifest = ChapterManifest(job_id="j2", source_archive_name="b.cbz", panels=[panel])
    apply_director_payload(panel, None, manifest)
    assert [ln.spoken_text for ln in panel.dialogue_lines] == ["Don't move!"]
    assert "twitch" in panel.sfx_prompt.lower()

    # Hallucinated dialogue rewrite with zero word overlap should be rejected
    apply_director_payload(
        panel,
        {"lines": [{"line_id": "p2_l1", "spoken_text": "Totally invented unrelated line."}]},
        manifest,
    )
    assert panel.dialogue_lines[0].spoken_text == "Don't move!"


def test_audio_padding_matches_dit_4k_plus_1_and_voice_matrix(tmp_path: Path) -> None:
    raw = np.zeros(int(TARGET_SR * 1.4), dtype=np.float32)
    padded, frames = pad_audio_to_dit_frames(raw, TARGET_SR, fps=24)
    assert (frames - 1) % 4 == 0
    assert len(padded) == int(round((frames / 24.0) * TARGET_SR))

    wav_path = tmp_path / "test.wav"
    dur = write_wav_pcm16(wav_path, padded, TARGET_SR)
    loaded, sr = read_wav_float32(wav_path)
    assert sr == TARGET_SR
    assert len(loaded) == len(padded)
    assert dur > 1.9

    manifest = ChapterManifest(
        job_id="voice-test",
        source_archive_name="t.cbz",
        characters={"char_01": CharacterProfile(cluster_id="char_01", anchor_wav_path="voice_anchors/char_01.wav")},
    )
    html_path = render_voice_matrix_html(manifest, tmp_path / "voice_matrix.html")
    assert html_path.is_file()
    assert "char_01" in html_path.read_text(encoding="utf-8")
