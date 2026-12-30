"""Stage 5: Cast VoiceDesign anchors (Qwen3-TTS) + emotional dubbing (IndexTTS-2.5 / Qwen3-TTS).

Supports two backends for Phase 0 A/B comparison:
- `qwen_indextts`: Qwen3-TTS-12Hz-1.7B-VoiceDesign 5s neutral anchors -> IndexTTS-2.5 emotional lines.
- `qwen3_tts_direct`: Single-model Qwen3-TTS-12Hz-1.7B-VoiceDesign with natural-language emotion control.

Always pads lead/tail silence to match `align_dit_frames(duration, fps=24)` (`F = 4k + 1`)
and writes `voice_matrix.html` for rapid auditioning.
"""

from __future__ import annotations

import argparse
import gc
import html
import json
import logging
import math
import sys
import time
import wave
from pathlib import Path

import numpy as np

from main.contracts import ChapterManifest, align_dit_frames, load_manifest, save_manifest_atomic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

TARGET_SR = 24000
LEAD_PAD_SEC = 0.25
TAIL_PAD_SEC = 0.35
INTER_LINE_PAUSE_SEC = 0.22


def write_wav_pcm16(path: Path, audio: np.ndarray, sample_rate: int = TARGET_SR) -> float:
    """Write mono float32 [-1, 1] waveform to 16-bit PCM WAV and return duration in seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return round(len(pcm) / float(sample_rate), 3)


def read_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    return pcm, sr


def normalize_lufs_or_rms(audio: np.ndarray, sample_rate: int = TARGET_SR, target_lufs: float = -18.0) -> np.ndarray:
    """Normalize speech waveform to target LUFS (using pyloudnorm when installed, else RMS)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or float(np.max(np.abs(arr))) < 1e-6:
        return arr
    try:
        import pyloudnorm as pyln  # type: ignore[import-not-found]

        if len(arr) >= int(sample_rate * 0.45):
            meter = pyln.Meter(sample_rate)
            loudness = meter.integrated_loudness(arr)
            if math.isfinite(loudness):
                arr = pyln.normalize.loudness(arr, loudness, target_lufs)
                return np.clip(arr, -0.98, 0.98).astype(np.float32)
    except Exception:
        pass
    rms = float(np.sqrt(np.mean(arr**2)) + 1e-8)
    target_rms = 10 ** (target_lufs / 20.0)
    return np.clip(arr * (target_rms / rms), -0.98, 0.98).astype(np.float32)


def pad_audio_to_dit_frames(
    audio: np.ndarray,
    sample_rate: int = TARGET_SR,
    fps: int = 24,
    *,
    lead_pad_sec: float = LEAD_PAD_SEC,
    tail_pad_sec: float = TAIL_PAD_SEC,
) -> tuple[np.ndarray, int]:
    """Pad speech audio with lead/tail silence to exactly match DiT frame count F = 4k + 1."""
    raw_dur = len(audio) / float(sample_rate)
    target_frames = align_dit_frames(raw_dur, fps=fps, lead_pad_sec=lead_pad_sec, tail_pad_sec=tail_pad_sec)
    target_samples = int(round((target_frames / float(fps)) * sample_rate))
    lead_samples = int(round(lead_pad_sec * sample_rate))
    padded = np.zeros(max(target_samples, lead_samples + len(audio)), dtype=np.float32)
    padded[lead_samples : lead_samples + len(audio)] = audio
    return padded[:target_samples], target_frames


def render_voice_matrix_html(manifest: ChapterManifest, out_html: Path) -> Path:
    """Write a self-contained HTML audition grid for character anchors and panel lines."""
    rows: list[str] = []
    for char in manifest.characters.values():
        audio_html = (
            f'<audio controls preload="none" src="{html.escape(char.anchor_wav_path)}"></audio>'
            if char.anchor_wav_path
            else "<em>no anchor</em>"
        )
        rows.append(
            f"<tr><td><strong>{html.escape(char.cluster_id)}</strong><br/>{html.escape(char.display_name)}</td>"
            f"<td>{html.escape(char.archetype_id)}</td>"
            f"<td>{html.escape(char.voice_prompt)}</td>"
            f"<td>{audio_html}</td></tr>"
        )

    line_rows: list[str] = []
    for panel in manifest.panels:
        for ln in panel.dialogue_lines:
            audio_html = (
                f'<audio controls preload="none" src="{html.escape(ln.audio_path)}"></audio>'
                if ln.audio_path
                else "<em>missing</em>"
            )
            line_rows.append(
                f"<tr><td>{html.escape(panel.panel_id)}</td>"
                f"<td>{html.escape(ln.speaker_cluster_id)}</td>"
                f"<td>{html.escape(ln.spoken_text)}</td>"
                f"<td>{html.escape(ln.emo_text)}<br/><code>{[round(x, 2) for x in ln.emo_vector]}</code></td>"
                f"<td>{audio_html}</td></tr>"
            )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Voice Matrix — {html.escape(manifest.job_id)}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; background: #111; color: #eee; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 32px; }}
th, td {{ border: 1px solid #333; padding: 8px 10px; text-align: left; vertical-align: top; }}
th {{ background: #222; }}
audio {{ width: 240px; }}
code {{ font-size: 11px; color: #9ecbff; }}
</style></head><body>
<h1>Anime Voice Matrix — {html.escape(manifest.job_id)}</h1>
<h2>Character Voice Anchors</h2>
<table><thead><tr><th>Character</th><th>Archetype</th><th>Voice Prompt</th><th>Anchor Audio</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
<h2>Synthesized Panel Dialogue Lines</h2>
<table><thead><tr><th>Panel</th><th>Speaker</th><th>Spoken Line</th><th>Emotion</th><th>Audio</th></tr></thead>
<tbody>{"".join(line_rows)}</tbody></table>
</body></html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def _synth_fake_tone(text: str, seed_idx: int, sample_rate: int = TARGET_SR) -> np.ndarray:
    dur = max(0.8, min(5.0, 0.06 * max(12, len(text))))
    t = np.linspace(0.0, dur, int(dur * sample_rate), endpoint=False, dtype=np.float32)
    freq = 220.0 + (seed_idx % 8) * 35.0
    env = np.minimum(1.0, np.minimum(t * 15.0, (dur - t) * 15.0))
    return (0.15 * np.sin(2.0 * np.pi * freq * t) * env).astype(np.float32)


def _resample_if_needed(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return np.asarray(audio, dtype=np.float32)
    new_len = max(1, int(round(len(audio) * target_sr / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _synthesize_real_voices(manifest: ChapterManifest, work_dir: Path, backend: str) -> dict:
    import torch

    from main.worker_envs.download_weights import ensure_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    anchors_dir = work_dir / "voice_anchors"
    lines_dir = work_dir / "voice_lines"
    anchors_dir.mkdir(parents=True, exist_ok=True)
    lines_dir.mkdir(parents=True, exist_ok=True)

    # Phase A: Qwen3-TTS-12Hz-1.7B-VoiceDesign for character anchors (and direct lines if selected)
    t_setup = time.perf_counter()
    qwen_dir = ensure_model("qwen3_tts_voicedesign")
    from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

    amp_dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    qwen_tts = Qwen3TTSModel.from_pretrained(
        str(qwen_dir),
        device_map="cuda:0" if device == "cuda" else "cpu",
        dtype=amp_dtype,
    )
    setup_sec = time.perf_counter() - t_setup

    anchor_line = (
        "Today feels calm and quiet, so let us take a steady breath and speak clearly together."
    )
    anchor_cache: dict[str, tuple[np.ndarray, int]] = {}
    for cid, char in manifest.characters.items():
        wavs, sr = qwen_tts.generate_voice_design(
            text=anchor_line,
            language="English",
            instruct=char.voice_prompt or "Clear anime voice actor, calm natural delivery.",
        )
        raw_wav = np.asarray(wavs[0], dtype=np.float32)
        wav = normalize_lufs_or_rms(_resample_if_needed(raw_wav, int(sr)))
        rel = f"voice_anchors/{cid}.wav"
        write_wav_pcm16(work_dir / rel, wav, TARGET_SR)
        char.anchor_wav_path = rel
        anchor_cache[cid] = (wav, TARGET_SR)

    lang_map = {"EN": "English", "JA": "Japanese", "ZH": "Chinese"}
    used_variant = "qwen3_tts_direct"
    if backend == "qwen3_tts_direct":
        for panel in manifest.panels:
            for ln in panel.dialogue_lines:
                char = manifest.characters.get(ln.speaker_cluster_id)
                prompt = f"{char.voice_prompt if char else 'Anime voice actor'} Delivery: {ln.emo_text}"
                wavs, sr = qwen_tts.generate_voice_design(
                    text=ln.spoken_text or ln.raw_ocr_text,
                    language=lang_map.get(ln.lang, "English"),
                    instruct=prompt,
                )
                wav = normalize_lufs_or_rms(_resample_if_needed(np.asarray(wavs[0], dtype=np.float32), int(sr)))
                rel = f"voice_lines/{ln.line_id}.wav"
                dur = write_wav_pcm16(work_dir / rel, wav, TARGET_SR)
                ln.audio_path = rel
                ln.audio_duration_sec = dur
    elif backend == "qwen3_tts_clone":
        del qwen_tts
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        t_base = time.perf_counter()
        base_dir = ensure_model("qwen3_tts_base")
        clone_model = Qwen3TTSModel.from_pretrained(
            str(base_dir),
            device_map="cuda:0" if device == "cuda" else "cpu",
            dtype=amp_dtype,
        )
        setup_sec += time.perf_counter() - t_base
        clone_prompts = {}
        for cid, (ref_wav, ref_sr) in anchor_cache.items():
            clone_prompts[cid] = clone_model.create_voice_clone_prompt(
                ref_audio=(ref_wav, ref_sr),
                ref_text=anchor_line,
            )
        used_variant = "qwen3_voicedesign+qwen3_base_clone"
        fallback_cid = next(iter(clone_prompts))
        for panel in manifest.panels:
            for ln in panel.dialogue_lines:
                prompt_item = clone_prompts.get(ln.speaker_cluster_id, clone_prompts[fallback_cid])
                wavs, sr = clone_model.generate_voice_clone(
                    text=ln.spoken_text or ln.raw_ocr_text,
                    language=lang_map.get(ln.lang, "English"),
                    voice_clone_prompt=prompt_item,
                )
                wav = normalize_lufs_or_rms(_resample_if_needed(np.asarray(wavs[0], dtype=np.float32), int(sr)))
                rel = f"voice_lines/{ln.line_id}.wav"
                dur = write_wav_pcm16(work_dir / rel, wav, TARGET_SR)
                ln.audio_path = rel
                ln.audio_duration_sec = dur
    else:
        # Unload Qwen3-TTS cleanly before loading IndexTTS-2.5
        del qwen_tts
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        idx_repo = Path("/content/vendor/index-tts")
        if idx_repo.is_dir() and str(idx_repo) not in sys.path:
            sys.path.insert(0, str(idx_repo))
        idx_weights = ensure_model("indextts_2_5")
        try:
            from indextts.infer_v2_5 import IndexTTS2  # type: ignore[import-not-found]
        except ImportError:
            from indextts.infer_v2 import IndexTTS2  # type: ignore[import-not-found]

        cfg_path = idx_weights / "config.yaml"
        tts2 = IndexTTS2(
            cfg_path=str(cfg_path),
            model_dir=str(idx_weights),
            use_fp16=(device == "cuda"),
            use_cuda_kernel=False,
        )
        used_variant = "qwen3_voicedesign+indextts_2_5"

        for panel in manifest.panels:
            for ln in panel.dialogue_lines:
                char = manifest.characters.get(ln.speaker_cluster_id)
                anchor_abs = (
                    work_dir / char.anchor_wav_path
                    if (char and char.anchor_wav_path)
                    else next(anchors_dir.glob("*.wav"))
                )
                rel = f"voice_lines/{ln.line_id}.wav"
                out_abs = work_dir / rel
                tts2.infer(
                    spk_audio_prompt=str(anchor_abs),
                    text=ln.spoken_text or ln.raw_ocr_text,
                    output_path=str(out_abs),
                    emo_vector=ln.emo_vector,
                    use_qwen_emo=True,
                    emo_text=ln.emo_text,
                    use_random=False,
                )
                wav, sr = read_wav_float32(out_abs)
                wav = normalize_lufs_or_rms(_resample_if_needed(wav, sr))
                dur = write_wav_pcm16(out_abs, wav, TARGET_SR)
                ln.audio_path = rel
                ln.audio_duration_sec = dur

    return {
        "model_variant": used_variant,
        "panels_processed": len(manifest.panels),
        "setup_time_sec": round(setup_sec, 2),
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else 0.0,
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2) if device == "cuda" else 0.0,
    }


def _assemble_panel_audio(manifest: ChapterManifest, work_dir: Path) -> None:
    panel_audio_dir = work_dir / "panel_audio"
    panel_audio_dir.mkdir(parents=True, exist_ok=True)
    pause = np.zeros(int(round(INTER_LINE_PAUSE_SEC * TARGET_SR)), dtype=np.float32)

    for panel in manifest.panels:
        if not panel.dialogue_lines:
            # Pure action panel: default 81 frames (~3.38s at 24fps)
            panel.target_frames = align_dit_frames(2.75, fps=panel.target_fps)
            continue

        segments: list[np.ndarray] = []
        for idx, ln in enumerate(panel.dialogue_lines):
            if ln.audio_path and (work_dir / ln.audio_path).is_file():
                wav, sr = read_wav_float32(work_dir / ln.audio_path)
                wav = _resample_if_needed(wav, sr)
                if idx > 0:
                    segments.append(pause)
                segments.append(wav)
        if not segments:
            panel.target_frames = align_dit_frames(2.75, fps=panel.target_fps)
            continue

        merged = np.concatenate(segments)
        padded, target_frames = pad_audio_to_dit_frames(merged, TARGET_SR, fps=panel.target_fps)
        rel = f"panel_audio/{panel.panel_id}.wav"
        dur = write_wav_pcm16(work_dir / rel, padded, TARGET_SR)
        panel.combined_audio_path = rel
        panel.combined_audio_duration_sec = dur
        panel.target_frames = target_frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: Character voice design and emotional TTS.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--tts-backend",
        type=str,
        default="qwen3_tts_clone",
        choices=("qwen3_tts_clone", "qwen3_tts_direct", "qwen_indextts"),
    )
    parser.add_argument("--telemetry-out", type=Path, default=None)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    if args.fake:
        for idx, (cid, char) in enumerate(manifest.characters.items()):
            rel = f"voice_anchors/{cid}.wav"
            write_wav_pcm16(args.work_dir / rel, _synth_fake_tone("anchor sample", idx))
            char.anchor_wav_path = rel
        for p_idx, panel in enumerate(manifest.panels):
            for l_idx, ln in enumerate(panel.dialogue_lines):
                rel = f"voice_lines/{ln.line_id}.wav"
                dur = write_wav_pcm16(
                    args.work_dir / rel, _synth_fake_tone(ln.spoken_text or ln.raw_ocr_text, p_idx + l_idx)
                )
                ln.audio_path = rel
                ln.audio_duration_sec = dur
        meta = {"model_variant": "fake_tts", "panels_processed": len(manifest.panels)}
    else:
        meta = _synthesize_real_voices(manifest, args.work_dir, args.tts_backend)

    _assemble_panel_audio(manifest, args.work_dir)
    render_voice_matrix_html(manifest, args.work_dir / "voice_matrix.html")
    save_manifest_atomic(manifest, args.manifest)
    if args.telemetry_out:
        args.telemetry_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Stage 5 complete: synthesized voices (%s)", meta["model_variant"])


if __name__ == "__main__":
    main()
