"""Shared Pydantic v2 data contracts, DiT frame math, and atomic manifest persistence."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# Standard divisible-by-32 video canvas buckets (width, height)
RESOLUTION_LANDSCAPE_720P: tuple[int, int] = (1280, 704)
RESOLUTION_PORTRAIT_720P: tuple[int, int] = (704, 1280)
RESOLUTION_SQUARE_768: tuple[int, int] = (768, 768)
RESOLUTION_LANDSCAPE_480P: tuple[int, int] = (832, 480)
RESOLUTION_PORTRAIT_480P: tuple[int, int] = (480, 832)

DEFAULT_NEGATIVE_MOTION_PROMPT = (
    "speech bubbles, text overlay, watermark, 3d render, photorealistic, "
    "deformed jaw, extra fingers, flickering outlines, low quality"
)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def align_dit_frames(
    duration_sec: float,
    fps: int = 24,
    *,
    lead_pad_sec: float = 0.25,
    tail_pad_sec: float = 0.35,
    min_frames: int = 33,
    max_frames: int = 241,
) -> int:
    """Compute DiT-valid frame count satisfying F = 4k + 1 (e.g. 33, 49, 81, 121).

    Always rounds UP so spoken audio + lead/tail padding never clips.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if min_frames < 5 or (min_frames - 1) % 4 != 0:
        raise ValueError(f"min_frames must satisfy 4k + 1 >= 5, got {min_frames}")
    if max_frames < min_frames or (max_frames - 1) % 4 != 0:
        raise ValueError(f"max_frames must satisfy 4k + 1 >= min_frames, got {max_frames}")

    total_sec = max(0.0, duration_sec) + max(0.0, lead_pad_sec) + max(0.0, tail_pad_sec)
    raw_frames = math.ceil(total_sec * fps)
    k = math.ceil(max(0, raw_frames - 1) / 4)
    aligned = 4 * k + 1
    return max(min_frames, min(max_frames, aligned))


def select_target_canvas(
    width: int,
    height: int,
    *,
    tier: Literal["720p", "480p"] = "720p",
    square_mode: bool = False,
) -> tuple[tuple[int, int], Literal["landscape_pad", "portrait_pad", "smart_crop_pan"]]:
    """Select divisible-by-32 canvas and framing strategy from panel dimensions."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid panel size: {width}x{height}")

    aspect = width / height
    if square_mode:
        strategy: Literal["landscape_pad", "portrait_pad", "smart_crop_pan"] = (
            "smart_crop_pan" if (aspect < 0.45 or aspect > 2.25) else "landscape_pad"
        )
        return RESOLUTION_SQUARE_768, strategy

    landscape = RESOLUTION_LANDSCAPE_720P if tier == "720p" else RESOLUTION_LANDSCAPE_480P
    portrait = RESOLUTION_PORTRAIT_720P if tier == "720p" else RESOLUTION_PORTRAIT_480P

    if aspect < 0.45 or aspect > 2.25:
        target = portrait if aspect < 1.0 else landscape
        return target, "smart_crop_pan"
    if aspect >= 1.12:
        return landscape, "landscape_pad"
    if aspect <= 0.88:
        return portrait, "portrait_pad"
    return RESOLUTION_SQUARE_768 if tier == "720p" else (512, 512), "landscape_pad"


class DialogueLine(BaseModel):
    line_id: str
    speaker_cluster_id: str = "unknown_01"
    bubble_bbox_xyxy: list[int]
    speaker_face_xyxy: list[int] | None = None
    speaker_body_xyxy: list[int] | None = None
    raw_ocr_text: str = ""
    spoken_text: str = ""
    lang: Literal["EN", "JA", "ZH"] = "EN"
    # IndexTTS-2.5 8D emotion order:
    # [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
    emo_vector: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8])
    emo_text: str = "calm steady anime delivery"
    duration_factor: float = 1.0
    audio_path: str | None = None
    audio_duration_sec: float | None = None

    @field_validator("bubble_bbox_xyxy")
    @classmethod
    def _validate_bbox(cls, v: list[int]) -> list[int]:
        if len(v) != 4:
            raise ValueError(f"bbox must have 4 coordinates [x1, y1, x2, y2], got {len(v)}")
        if v[2] < v[0] or v[3] < v[1]:
            raise ValueError(f"Invalid bbox coordinates: {v}")
        return v

    @field_validator("emo_vector")
    @classmethod
    def _validate_emo_vector(cls, v: list[float]) -> list[float]:
        if len(v) != 8:
            raise ValueError(f"emo_vector must have 8 floats, got {len(v)}")
        return [max(0.0, min(1.0, float(x))) for x in v]

    @field_validator("duration_factor")
    @classmethod
    def _validate_duration_factor(cls, v: float) -> float:
        return max(0.5, min(2.0, float(v)))


class CharacterProfile(BaseModel):
    cluster_id: str
    display_name: str = ""
    archetype_id: str = "calm_protagonist"
    voice_prompt: str = ""
    anchor_wav_path: str | None = None
    sample_panel_ids: list[str] = Field(default_factory=list)
    gender_hint: Literal["female", "male", "neutral", "narrator"] = "neutral"


class PanelRecord(BaseModel):
    panel_id: str
    page_name: str
    page_index: int
    reading_order: int
    panel_bbox_xyxy: list[int]
    raw_crop_path: str
    bubble_mask_path: str | None = None
    cleaned_path: str | None = None
    colored_norm_path: str | None = None
    already_colored: bool = False
    target_resolution: tuple[int, int] = RESOLUTION_LANDSCAPE_720P
    aspect_strategy: Literal["landscape_pad", "portrait_pad", "smart_crop_pan"] = "landscape_pad"
    scene_type: Literal[
        "single_speaker", "multi_speaker", "offscreen_dialogue", "pure_action", "transition_pair"
    ] = "pure_action"
    transition_next_panel_id: str | None = None
    visual_motion_prompt: str = ""
    negative_motion_prompt: str = DEFAULT_NEGATIVE_MOTION_PROMPT
    camera_motion: Literal["static", "push_in", "pull_out", "pan_lr", "pan_tb", "shake"] = "static"
    sfx_prompt: str = ""
    dialogue_lines: list[DialogueLine] = Field(default_factory=list)
    combined_audio_path: str | None = None
    combined_audio_duration_sec: float | None = None
    target_fps: int = 24
    target_frames: int = 81
    dialogue_backend_used: str | None = None
    action_backend_used: str | None = None
    raw_video_path: str | None = None
    foley_audio_path: str | None = None
    final_panel_clip_path: str | None = None
    vlm_refused: bool = False
    benchmark_tags: list[str] = Field(default_factory=list)

    @field_validator("target_resolution")
    @classmethod
    def _validate_resolution(cls, v: tuple[int, int]) -> tuple[int, int]:
        w, h = int(v[0]), int(v[1])
        if w <= 0 or h <= 0 or w % 32 != 0 or h % 32 != 0:
            raise ValueError(f"target_resolution must be positive multiples of 32, got {(w, h)}")
        return (w, h)

    @field_validator("target_frames")
    @classmethod
    def _validate_frames(cls, v: int) -> int:
        if v < 5 or (v - 1) % 4 != 0:
            raise ValueError(f"target_frames must satisfy 4k + 1 >= 5, got {v}")
        return v

    @model_validator(mode="after")
    def _validate_panel_bbox(self) -> PanelRecord:
        if len(self.panel_bbox_xyxy) != 4:
            raise ValueError(f"panel_bbox_xyxy must have 4 ints, got {self.panel_bbox_xyxy}")
        return self


class StageTelemetry(BaseModel):
    run_id: str
    gpu_name: str
    vram_total_gb: float
    sys_ram_total_gb: float
    stage_name: str
    model_variant: str
    panels_processed: int
    wall_time_sec: float
    setup_time_sec: float = 0.0
    peak_vram_allocated_gb: float = 0.0
    peak_vram_reserved_gb: float = 0.0
    peak_sys_ram_gb: float = 0.0
    oom_recovered: bool = False
    notes: str = ""
    recorded_at: str = Field(default_factory=utc_now_iso)


class ChapterManifest(BaseModel):
    schema_version: str = "1.0"
    job_id: str
    source_archive_name: str
    reading_direction: Literal["rtl", "ltr"] = "rtl"
    input_is_colored: bool = False
    page_count: int = 0
    characters: dict[str, CharacterProfile] = Field(default_factory=dict)
    panels: list[PanelRecord] = Field(default_factory=list)
    telemetry: list[StageTelemetry] = Field(default_factory=list)
    completed_stages: list[str] = Field(default_factory=list)
    final_episode_path: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


class JobRecord(BaseModel):
    job_id: str
    file_name: str
    status: Literal["queued", "running", "awaiting_review", "done", "failed", "cancelled"] = "queued"
    current_stage: str = "queued"
    progress_pct: float = 0.0
    message: str = ""
    gpu_profile: Literal["L4", "A100", "HYBRID"] = "L4"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    output_key: str | None = None
    error: str | None = None


def save_manifest_atomic(manifest: ChapterManifest, path: Path) -> None:
    """Atomically write ChapterManifest JSON (`manifest.json.tmp` -> `os.replace`)."""
    manifest.updated_at = utc_now_iso()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_manifest(path: Path) -> ChapterManifest:
    """Load and validate a ChapterManifest from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ChapterManifest.model_validate(raw)
