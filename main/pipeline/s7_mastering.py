"""Stage 7: MMAudio synchronized foley, FFmpeg sidechain ducking, .ass anime subtitles, and episode mux."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from pathlib import Path

from main.contracts import ChapterManifest, PanelRecord, load_manifest, save_manifest_atomic
from main.pipeline.s5_voice import INTER_LINE_PAUSE_SEC, LEAD_PAD_SEC

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

ANTI_SPEECH_NEGATIVE_PROMPT = "speech, talking, human voice, vocals, singing, music, radio, narration"


def _fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h = cs_total // 360000
    m = (cs_total % 360000) // 6000
    s = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass_subtitles(panel: PanelRecord, manifest: ChapterManifest, out_ass: Path) -> Path | None:
    """Write styled anime `.ass` subtitles synced to panel dialogue timings."""
    if not panel.dialogue_lines:
        return None
    w, h = panel.target_resolution
    font_size = max(24, int(round(min(w, h) * 0.055)))
    style_fmt = (
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
    )
    dlg_style = (
        f"Style: AnimeDialogue,DejaVu Sans,{font_size},&H00FFFFFF,&H0000FFFF,&H00101010,"
        "&H80000000,-1,0,0,0,100,100,0,0,1,3,1.5,2,36,36,28,1"
    )
    nar_style = (
        f"Style: AnimeNarrator,DejaVu Sans,{max(22, font_size - 4)},&H00D8F0FF,&H0000FFFF,"
        "&H00101010,&H80000000,0,-1,0,0,100,100,0,0,1,2.5,1,8,36,36,24,1"
    )
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {w}\n"
        f"PlayResY: {h}\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        f"{style_fmt}\n"
        f"{dlg_style}\n"
        f"{nar_style}\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    cursor = LEAD_PAD_SEC
    events: list[str] = []
    for ln in panel.dialogue_lines:
        dur = ln.audio_duration_sec or 1.6
        start = _fmt_ass_time(cursor)
        end = _fmt_ass_time(cursor + dur)
        style = "AnimeNarrator" if ln.speaker_cluster_id == "narrator" else "AnimeDialogue"
        text = (ln.spoken_text or ln.raw_ocr_text).replace("\n", "\\N").replace("{", "(").replace("}", ")")
        events.append(f"Dialogue: 0,{start},{end},{style},{ln.speaker_cluster_id},0,0,0,,{text}")
        cursor += dur + INTER_LINE_PAUSE_SEC

    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_ass


def build_panel_mux_command(
    raw_video: Path,
    out_mp4: Path,
    *,
    voice_wav: Path | None = None,
    foley_wav: Path | None = None,
    ass_path: Path | None = None,
    target_fps: int = 24,
    burn_subtitles: bool = True,
) -> list[str]:
    """Build deterministic FFmpeg command with sidechain ducking, 24 FPS normalize, and .ass burn."""
    cmd = ["ffmpeg", "-y", "-i", str(raw_video)]
    voice_idx: int | None = None
    foley_idx: int | None = None

    next_idx = 1
    if voice_wav and voice_wav.is_file():
        cmd.extend(["-i", str(voice_wav)])
        voice_idx = next_idx
        next_idx += 1
    if foley_wav and foley_wav.is_file():
        cmd.extend(["-i", str(foley_wav)])
        foley_idx = next_idx
        next_idx += 1

    # Video filter chain: normalize to 24 FPS + optional burned anime .ass subtitles
    v_filters = [f"fps={target_fps}", "format=yuv420p"]
    if burn_subtitles and ass_path and ass_path.is_file():
        escaped = str(ass_path).replace("\\", "/").replace(":", "\\:")
        v_filters.insert(1, f"ass='{escaped}'")
    vf_chain = ",".join(v_filters)

    filter_parts = [f"[0:v]{vf_chain}[vout]"]
    audio_map: str

    if voice_idx is not None and foley_idx is not None:
        # Sidechain compress foley under speech so voice always stays crisp & intelligible
        filter_parts.append(
            f"[{voice_idx}:a]aresample=48000,asplit=2[v_sc][v_mix];"
            f"[{foley_idx}:a]aresample=48000,volume=0.55[f_lvl];"
            f"[f_lvl][v_sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[f_duck];"
            f"[v_mix][f_duck]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[aout]"
        )
        audio_map = "[aout]"
    elif voice_idx is not None:
        filter_parts.append(f"[{voice_idx}:a]aresample=48000[aout]")
        audio_map = "[aout]"
    elif foley_idx is not None:
        filter_parts.append(f"[{foley_idx}:a]aresample=48000,volume=0.75[aout]")
        audio_map = "[aout]"
    else:
        # Inject silent stereo audio track as a separate lavfi input so `-shortest` terminates at video EOF
        cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
        audio_map = f"{next_idx}:a"

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            audio_map,
            "-shortest",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )
    return cmd


def build_episode_concat_command(
    clip_paths: list[Path],
    out_mp4: Path,
    *,
    canvas: tuple[int, int] = (1280, 704),
    fps: int = 24,
) -> list[str]:
    """Concatenate normalized panel clips into one seamless 16:9 / 720p episode MP4."""
    w, h = canvas
    cmd = ["ffmpeg", "-y"]
    for cp in clip_paths:
        cmd.extend(["-i", str(cp)])
    filters: list[str] = []
    concat_inputs: list[str] = []
    for idx in range(len(clip_paths)):
        filters.append(
            f"[{idx}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps={fps}[v{idx}]"
        )
        filters.append(f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo[a{idx}]")
        concat_inputs.append(f"[v{idx}][a{idx}]")
    filters.append(f"{''.join(concat_inputs)}concat=n={len(clip_paths)}:v=1:a=1[vout][aout]")
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )
    return cmd


def _generate_mmaudio_foley(manifest: ChapterManifest, work_dir: Path) -> str:
    """Run MMAudio v2 foley generation for each panel with anti-speech negative prompt."""
    try:
        import torch
        import torchaudio  # type: ignore[import-not-found]
        from mmaudio.eval_utils import ModelConfig, generate, load_video  # type: ignore[import-not-found]
        from mmaudio.model.flow_matching import FlowMatching  # type: ignore[import-not-found]
        from mmaudio.model.networks import MMAudio, get_my_mmaudio  # type: ignore[import-not-found]
        from mmaudio.model.utils.features_utils import FeaturesUtils  # type: ignore[import-not-found]

        from main.worker_envs.download_weights import ensure_model

        wdir = ensure_model("mmaudio_v2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        cfg = ModelConfig(
            model_name="large_44k_v2",
            model_path=wdir / "weights" / "mmaudio_large_44k_v2.pth",
            vae_path=wdir / "ext_weights" / "v1-44.pth",
            bigvgan_16k_path=None,
            mode="44k",
            synchformer_ckpt=wdir / "ext_weights" / "synchformer_state_dict.pth",
        )
        net: MMAudio = get_my_mmaudio(cfg.model_name).to(device, dtype).eval()
        net.load_weights(torch.load(cfg.model_path, map_location=device, weights_only=True))
        fm = FlowMatching(min_sigma=0, inference_mode="euler", num_steps=25)
        feat_utils = FeaturesUtils(
            tod_vae_ckpt=cfg.vae_path,
            synchformer_ckpt=cfg.synchformer_ckpt,
            enable_conditions=True,
            mode=cfg.mode,
            bigvgan_vocoder_ckpt=None,
            need_vae_encoder=False,
        ).to(device, dtype).eval()

        foley_dir = work_dir / "foley"
        foley_dir.mkdir(parents=True, exist_ok=True)
        for panel in manifest.panels:
            if not panel.raw_video_path:
                continue
            vid_abs = work_dir / panel.raw_video_path
            dur = panel.target_frames / float(panel.target_fps)
            video_info = load_video(vid_abs, dur)
            clip_frames = video_info.clip_frames.unsqueeze(0)
            sync_frames = video_info.sync_frames.unsqueeze(0)
            seq_cfg = cfg.seq_cfg
            seq_cfg.duration = video_info.duration_sec
            net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)
            with torch.inference_mode():
                audios = generate(
                    clip_frames,
                    sync_frames,
                    [panel.sfx_prompt or "subtle room ambience"],
                    negative_text=[ANTI_SPEECH_NEGATIVE_PROMPT],
                    feature_utils=feat_utils,
                    net=net,
                    fm=fm,
                    rng=torch.Generator(device=device).manual_seed(42),
                    cfg_strength=4.5,
                )
            audio = audios.float().cpu()[0]
            rel = f"foley/{panel.panel_id}.wav"
            torchaudio.save(str(work_dir / rel), audio, seq_cfg.sampling_rate)
            panel.foley_audio_path = rel
        return "mmaudio_large_44k_v2"
    except Exception as exc:
        log.warning("MMAudio foley skipped (%s); mastering with voice track only.", exc)
        return "ffmpeg_voice_only"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 7: Foley, sidechain mastering, .ass subtitles, and episode mux."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--skip-foley", action="store_true")
    parser.add_argument("--telemetry-out", type=Path, default=None)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    subs_dir = args.work_dir / "subs"
    clips_dir = args.work_dir / "final_clips"
    subs_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    foley_variant = "fake_ffmpeg"
    if not args.fake and not args.skip_foley:
        foley_variant = _generate_mmaudio_foley(manifest, args.work_dir)

    final_clip_paths: list[Path] = []
    for panel in manifest.panels:
        if not panel.raw_video_path:
            continue
        raw_abs = args.work_dir / panel.raw_video_path
        voice_abs = (args.work_dir / panel.combined_audio_path) if panel.combined_audio_path else None
        foley_abs = (args.work_dir / panel.foley_audio_path) if panel.foley_audio_path else None
        ass_path = build_ass_subtitles(panel, manifest, subs_dir / f"{panel.panel_id}.ass")

        out_rel = f"final_clips/{panel.panel_id}.mp4"
        out_abs = args.work_dir / out_rel
        cmd = build_panel_mux_command(
            raw_abs,
            out_abs,
            voice_wav=voice_abs,
            foley_wav=foley_abs,
            ass_path=ass_path,
            target_fps=panel.target_fps,
            burn_subtitles=not args.fake,
        )
        subprocess.run(cmd, check=True, capture_output=True)
        panel.final_panel_clip_path = out_rel
        final_clip_paths.append(out_abs)

    if final_clip_paths:
        ep_rel = "episode_final.mp4"
        concat_cmd = build_episode_concat_command(final_clip_paths, args.work_dir / ep_rel)
        subprocess.run(concat_cmd, check=True, capture_output=True)
        manifest.final_episode_path = ep_rel

    save_manifest_atomic(manifest, args.manifest)
    meta = {
        "model_variant": foley_variant,
        "panels_processed": len(final_clip_paths),
    }
    if args.telemetry_out:
        args.telemetry_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Stage 7 complete: mastered %d panel clips + episode (%s)", len(final_clip_paths), foley_variant)


if __name__ == "__main__":
    main()
