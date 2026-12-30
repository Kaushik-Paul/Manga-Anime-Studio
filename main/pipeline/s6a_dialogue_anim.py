"""Stage 6A: Pluggable audio-driven dialogue / lip-sync animation adapters.

Adapters:
- `echomimic_v3_flash`: BadToBest/EchoMimicV3 (`echomimicv3-flash-pro`) — fast 8-step on L4.
- `wan22_s2v_14b`: Wan-AI/Wan2.2-S2V-14B — expressive upper-body + lip-sync (L4 offloaded / A100).
- `longcat_avatar_1_6`: Selective INT8 LongCat-Video-Avatar-1.6 (A100 contender).
- `kenburns_fallback`: Smooth CPU/FFmpeg motion fallback for `--fake` or OOM recovery.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

from main.contracts import PanelRecord, load_manifest, save_manifest_atomic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


def render_kenburns_video(
    image_path: Path,
    out_mp4: Path,
    *,
    num_frames: int,
    fps: int = 24,
    resolution: tuple[int, int] = (1280, 704),
    camera_motion: str = "push_in",
) -> Path:
    """Fast deterministic FFmpeg Ken Burns animation (used for --fake and OOM fallback)."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    w, h = resolution
    dur = max(0.5, num_frames / float(fps))
    if camera_motion == "pull_out":
        zoom_expr = "max(1.0,1.08-0.0012*on)"
    elif camera_motion == "pan_lr":
        zoom_expr = "1.06"
    else:
        zoom_expr = "min(1.08,1.0+0.0012*on)"
    x_expr = "iw/2-(iw/zoom/2)"
    if camera_motion == "pan_lr":
        x_expr = f"(iw-iw/zoom)*on/{max(1, num_frames)}"
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
        f"zoompan=z='{zoom_expr}':x='{x_expr}':y='ih/2-(ih/zoom/2)':d={num_frames}:s={w}x{h}:fps={fps},"
        f"format=yuv420p"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-i",
            str(image_path),
            "-vf",
            vf,
            "-t",
            f"{dur:.3f}",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )
    return out_mp4


def _run_wan22_s2v_panel(
    panel: PanelRecord,
    img_path: Path,
    audio_path: Path,
    out_mp4: Path,
    ckpt_dir: Path,
    offload: bool,
) -> Path:
    gen_py = Path("/content/vendor/Wan2.2/generate.py")
    if not gen_py.is_file():
        raise FileNotFoundError(f"Wan2.2 repo not bootstrapped at {gen_py}")
    w, h = panel.target_resolution
    size_arg = "1024*704" if w >= h else "704*1024"
    if offload:
        size_arg = "832*480" if w >= h else "480*832"
    cmd = [
        sys.executable,
        str(gen_py),
        "--task",
        "s2v-14B",
        "--size",
        size_arg,
        "--ckpt_dir",
        str(ckpt_dir),
        "--image",
        str(img_path),
        "--audio",
        str(audio_path),
        "--prompt",
        panel.visual_motion_prompt or "2D cel-shaded anime character speaking expressively",
        "--sample_steps",
        "20",
        "--start_from_ref",
        "--save_file",
        str(out_mp4),
    ]
    if offload:
        cmd.extend(["--offload_model", "True", "--convert_model_dtype", "--t5_cpu"])
    subprocess.run(cmd, cwd=str(gen_py.parent), check=True)
    return out_mp4


def _run_echomimic_v3_panel(
    panel: PanelRecord,
    img_path: Path,
    audio_path: Path,
    out_mp4: Path,
    weights_dir: Path,
    base_model_dir: Path,
    wav2vec_dir: Path,
) -> Path:
    """Invoke EchoMimicV3 Flash Pro (`infer_flash.py`) matching upstream `run_flash.sh`."""
    repo = Path("/content/vendor/echomimic_v3")
    infer_script = repo / "infer_flash.py"
    if not infer_script.is_file():
        raise FileNotFoundError(f"EchoMimicV3 infer_flash.py not found under {repo}")
    save_dir = out_mp4.parent / f"_em3_{panel.panel_id}"
    save_dir.mkdir(parents=True, exist_ok=True)
    transformer_path = weights_dir / "echomimicv3-flash-pro" / "diffusion_pytorch_model.safetensors"
    cmd = [
        sys.executable,
        str(infer_script),
        "--image_path",
        str(img_path),
        "--audio_path",
        str(audio_path),
        "--prompt",
        panel.visual_motion_prompt or "2D anime character talking naturally, crisp ink lines",
        "--num_inference_steps",
        "8",
        "--config_path",
        "config/config.yaml",
        "--model_name",
        str(base_model_dir),
        "--transformer_path",
        str(transformer_path),
        "--save_path",
        str(save_dir),
        "--wav2vec_model_dir",
        str(wav2vec_dir),
        "--sampler_name",
        "Flow_Unipc",
        "--video_length",
        str(min(panel.target_frames, 121)),
        "--guidance_scale",
        "6.0",
        "--audio_guidance_scale",
        "3.0",
        "--enable_teacache",
        "--weight_dtype",
        "bfloat16",
        "--sample_size",
        "768",
        "768",
        "--fps",
        "24",
    ]
    subprocess.run(cmd, cwd=str(repo), check=True)
    produced = sorted(save_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not produced:
        raise FileNotFoundError(f"EchoMimicV3 produced no .mp4 under {save_dir}")
    shutil.copyfile(produced[0], out_mp4)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6A: Audio-driven dialogue & lip-sync animation.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--backend",
        type=str,
        default="echomimic_v3_flash",
        choices=("echomimic_v3_flash", "wan22_s2v_14b", "longcat_avatar_1_6", "kenburns_fallback"),
    )
    parser.add_argument("--telemetry-out", type=Path, default=None)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    raw_vid_dir = args.work_dir / "raw_video"
    raw_vid_dir.mkdir(parents=True, exist_ok=True)

    dialogue_panels = [
        p for p in manifest.panels if p.scene_type in {"single_speaker", "multi_speaker"} and p.combined_audio_path
    ]
    if not dialogue_panels:
        log.info("Stage 6A: no on-screen dialogue panels to animate.")
        if args.telemetry_out:
            args.telemetry_out.write_text(
                json.dumps({"model_variant": args.backend, "panels_processed": 0}, indent=2),
                encoding="utf-8",
            )
        return

    peak_alloc = 0.0
    peak_res = 0.0
    setup_sec = 0.0
    oom_recovered = False
    weights_dir: Path | None = None
    em3_base_dir: Path | None = None
    em3_wav2vec_dir: Path | None = None
    offload = True

    if not args.fake and args.backend != "kenburns_fallback":
        t_setup = time.perf_counter()
        import torch

        from main.worker_envs.download_weights import ensure_model

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            offload = vram_gb < 36.0
        key_map = {
            "echomimic_v3_flash": "echomimic_v3_flash",
            "wan22_s2v_14b": "wan22_s2v_14b",
            "longcat_avatar_1_6": "longcat_avatar_int8",
        }
        weights_dir = ensure_model(key_map[args.backend])
        if args.backend == "echomimic_v3_flash":
            em3_base_dir = ensure_model("wan21_fun_1_3b_inp")
            em3_wav2vec_dir = ensure_model("chinese_wav2vec2_base")
        setup_sec = round(time.perf_counter() - t_setup, 2)

    rendered = 0
    for panel in dialogue_panels:
        img_rel = panel.colored_norm_path or panel.cleaned_path or panel.raw_crop_path
        img_abs = args.work_dir / img_rel
        audio_abs = args.work_dir / str(panel.combined_audio_path)
        out_rel = f"raw_video/{panel.panel_id}_{args.backend}.mp4"
        out_abs = args.work_dir / out_rel

        if args.fake or args.backend == "kenburns_fallback":
            render_kenburns_video(
                img_abs,
                out_abs,
                num_frames=panel.target_frames,
                fps=panel.target_fps,
                resolution=panel.target_resolution,
                camera_motion=panel.camera_motion,
            )
            panel.dialogue_backend_used = "kenburns_fallback"
        else:
            try:
                if args.backend == "wan22_s2v_14b" and weights_dir is not None:
                    _run_wan22_s2v_panel(panel, img_abs, audio_abs, out_abs, weights_dir, offload=offload)
                elif (
                    args.backend == "echomimic_v3_flash"
                    and weights_dir is not None
                    and em3_base_dir is not None
                    and em3_wav2vec_dir is not None
                ):
                    _run_echomimic_v3_panel(
                        panel,
                        img_abs,
                        audio_abs,
                        out_abs,
                        weights_dir,
                        em3_base_dir,
                        em3_wav2vec_dir,
                    )
                else:
                    raise NotImplementedError(f"Adapter {args.backend} requires remote vendor runner; using fallback")
                panel.dialogue_backend_used = args.backend
            except Exception as exc:
                log.warning(
                    "Stage 6A %s failed on %s (%s); falling back to Ken Burns.",
                    args.backend,
                    panel.panel_id,
                    exc,
                )
                oom_recovered = True
                render_kenburns_video(
                    img_abs,
                    out_abs,
                    num_frames=panel.target_frames,
                    fps=panel.target_fps,
                    resolution=panel.target_resolution,
                    camera_motion=panel.camera_motion,
                )
                panel.dialogue_backend_used = f"{args.backend}_fallback"

        panel.raw_video_path = out_rel
        rendered += 1

    if not args.fake and args.backend != "kenburns_fallback":
        import torch

        if torch.cuda.is_available():
            peak_alloc = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            peak_res = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        gc.collect()

    save_manifest_atomic(manifest, args.manifest)
    meta = {
        "model_variant": "fake_kenburns" if args.fake else args.backend,
        "panels_processed": rendered,
        "setup_time_sec": setup_sec,
        "peak_vram_allocated_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_res,
        "oom_recovered": oom_recovered,
    }
    if args.telemetry_out:
        args.telemetry_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Stage 6A complete: %d dialogue panels (%s)", rendered, meta["model_variant"])


if __name__ == "__main__":
    main()
