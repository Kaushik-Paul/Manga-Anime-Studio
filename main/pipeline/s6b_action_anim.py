"""Stage 6B: Pluggable Image-to-Video action & atmospheric panel animation adapters.

Adapters:
- `wan22_ti2v_5b`: Wan-AI/Wan2.2-TI2V-5B-Diffusers (720p @ 24 FPS, L4 + A100 baseline).
- `wan22_i2v_a14b_lightx2v`: Wan2.2-I2V-A14B + LightX2V 4-step rank-64 High/Low noise LoRAs
  (CFG=1.0, 4 steps -> ~6-8x faster than 40-step A14B!).
- `wan22_i2v_a14b`: Standard Wan2.2-I2V-A14B (A100 full-step quality reference).
- `kenburns_fallback`: Fast deterministic FFmpeg motion for `--fake` or OOM recovery.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path

from PIL import Image

from main.contracts import load_manifest, save_manifest_atomic
from main.pipeline.s6a_dialogue_anim import render_kenburns_video

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


def _load_wan22_pipeline(backend: str):
    import torch
    from diffusers import WanImageToVideoPipeline  # type: ignore[import-not-found]

    from main.worker_envs.download_weights import ensure_model

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    use_offload = vram_gb < (75.0 if backend.startswith("wan22_i2v_a14b") else 44.0)
    amp_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
        else torch.float16
    )

    if backend == "wan22_ti2v_5b":
        model_dir = ensure_model("wan22_ti2v_5b")
        pipe = WanImageToVideoPipeline.from_pretrained(str(model_dir), torch_dtype=amp_dtype)
        steps = 24
        guidance = 5.0
    elif backend in {"wan22_i2v_a14b_lightx2v", "wan22_i2v_a14b"}:
        model_dir = ensure_model("wan22_i2v_a14b")
        pipe = WanImageToVideoPipeline.from_pretrained(str(model_dir), torch_dtype=amp_dtype)
        if backend == "wan22_i2v_a14b_lightx2v":
            lora_dir = ensure_model("wan22_lightx2v_loras")
            high_lora = next(lora_dir.glob("*high_noise*.safetensors"))
            low_lora = next(lora_dir.glob("*low_noise*.safetensors"))
            pipe.load_lora_weights(str(high_lora), adapter_name="high_noise")
            pipe.load_lora_weights(str(low_lora), adapter_name="low_noise", load_into_transformer_2=True)
            pipe.set_adapters(["high_noise", "low_noise"], adapter_weights=[1.0, 1.0])
            steps = 4
            guidance = 1.0
        else:
            steps = 30
            guidance = 4.0
    else:
        raise ValueError(f"Unsupported Wan2.2 backend: {backend}")

    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if use_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    return pipe, steps, guidance


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6B: Action & atmospheric I2V animation.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--backend",
        type=str,
        default="wan22_ti2v_5b",
        choices=("wan22_ti2v_5b", "wan22_i2v_a14b_lightx2v", "wan22_i2v_a14b", "kenburns_fallback"),
    )
    parser.add_argument("--force-all", action="store_true", help="Render even panels already animated by Stage 6A.")
    parser.add_argument("--telemetry-out", type=Path, default=None)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    raw_vid_dir = args.work_dir / "raw_video"
    raw_vid_dir.mkdir(parents=True, exist_ok=True)

    targets = [p for p in manifest.panels if args.force_all or not p.raw_video_path]
    if not targets:
        log.info("Stage 6B: all panels already have raw video.")
        if args.telemetry_out:
            args.telemetry_out.write_text(
                json.dumps({"model_variant": args.backend, "panels_processed": 0}, indent=2),
                encoding="utf-8",
            )
        return

    pipe = None
    steps = 28
    guidance = 5.0
    oom_recovered = False
    setup_sec = 0.0
    peak_alloc = 0.0
    peak_res = 0.0

    if not args.fake and args.backend != "kenburns_fallback":
        t_setup = time.perf_counter()
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        pipe, steps, guidance = _load_wan22_pipeline(args.backend)
        setup_sec = round(time.perf_counter() - t_setup, 2)

    rendered = 0
    for panel in targets:
        img_rel = panel.colored_norm_path or panel.cleaned_path or panel.raw_crop_path
        img_abs = args.work_dir / img_rel
        out_rel = f"raw_video/{panel.panel_id}_{args.backend}.mp4"
        out_abs = args.work_dir / out_rel

        if args.fake or args.backend == "kenburns_fallback" or pipe is None:
            render_kenburns_video(
                img_abs,
                out_abs,
                num_frames=panel.target_frames,
                fps=panel.target_fps,
                resolution=panel.target_resolution,
                camera_motion=panel.camera_motion,
            )
            panel.action_backend_used = "kenburns_fallback"
        else:
            import torch
            from diffusers.utils import export_to_video  # type: ignore[import-not-found]

            w, h = panel.target_resolution
            pil_img = Image.open(img_abs).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
            anchored_prompt = (
                "Faithful 2D cel-shaded Japanese anime animation preserving the exact starting illustration, "
                "character faces, and crisp ink line art, subtle natural motion, "
                f"{panel.visual_motion_prompt}"
            )
            try:
                with torch.inference_mode():
                    result = pipe(
                        image=pil_img,
                        prompt=anchored_prompt,
                        negative_prompt=panel.negative_motion_prompt,
                        width=w,
                        height=h,
                        num_frames=min(panel.target_frames, 121),
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                    )
                export_to_video(result.frames[0], str(out_abs), fps=panel.target_fps)
                panel.action_backend_used = args.backend
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    log.warning("OOM on %s at %dx%d; clearing GPU hooks and retrying at 480p.", panel.panel_id, w, h)
                    oom_recovered = True
                    if hasattr(pipe, "maybe_free_model_hooks"):
                        pipe.maybe_free_model_hooks()
                    for comp_name in ("transformer", "transformer_2", "text_encoder", "vae"):
                        comp = getattr(pipe, comp_name, None)
                        if comp is not None and hasattr(comp, "to"):
                            comp.to("cpu")
                    gc.collect()
                    torch.cuda.empty_cache()
                    pipe.enable_model_cpu_offload()
                    rw, rh = (832, 480) if w >= h else (480, 832)
                    pil_small = pil_img.resize((rw, rh), Image.Resampling.LANCZOS)
                    with torch.inference_mode():
                        result = pipe(
                            image=pil_small,
                            prompt=anchored_prompt,
                            negative_prompt=panel.negative_motion_prompt,
                            width=rw,
                            height=rh,
                            num_frames=min(panel.target_frames, 81),
                            num_inference_steps=steps,
                            guidance_scale=guidance,
                        )
                    export_to_video(result.frames[0], str(out_abs), fps=panel.target_fps)
                    panel.action_backend_used = f"{args.backend}_480p_oom"
                else:
                    raise

        panel.raw_video_path = out_rel
        rendered += 1

    if not args.fake and pipe is not None:
        import torch

        if torch.cuda.is_available():
            peak_alloc = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            peak_res = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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
    log.info("Stage 6B complete: %d panels rendered (%s)", rendered, meta["model_variant"])


if __name__ == "__main__":
    main()
