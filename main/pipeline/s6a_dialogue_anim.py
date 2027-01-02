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


class Wan22S2VRunner:
    """In-process Wan2.2-S2V-14B runner: loads weights once and patches SDPA fallback when flash-attn is absent."""

    def __init__(self, ckpt_dir: Path, *, offload: bool = True) -> None:
        import torch

        repo = Path("/content/vendor/Wan2.2")
        if not repo.is_dir():
            raise FileNotFoundError(f"Wan2.2 repo not bootstrapped at {repo}")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        # Patch wan.modules.attention.flash_attention -> PyTorch native SDPA when flash_attn is unavailable
        import wan.modules.attention as wan_attn  # type: ignore[import-not-found]

        has_fa = getattr(wan_attn, "FLASH_ATTN_2_AVAILABLE", False) or getattr(
            wan_attn, "FLASH_ATTN_3_AVAILABLE", False
        )
        if not has_fa:
            log.info("flash_attn not installed; patching Wan2.2 flash_attention -> PyTorch native SDPA.")

            def _sdpa_flash_fallback(
                q,
                k,
                v,
                q_lens=None,
                k_lens=None,
                dropout_p=0.0,
                softmax_scale=None,
                q_scale=None,
                causal=False,
                window_size=(-1, -1),
                deterministic=False,
                dtype=torch.bfloat16,
                version=None,
            ):
                out_dtype = q.dtype
                q_t = q.to(dtype)
                k_t = k.to(dtype)
                v_t = v.to(dtype)
                if q_scale is not None:
                    q_t = q_t * q_scale
                if q_t.shape[0] == 1 and k_lens is not None:
                    kl = int(k_lens[0].item())
                    k_t = k_t[:, :kl]
                    v_t = v_t[:, :kl]
                ql = int(q_lens[0].item()) if (q_t.shape[0] == 1 and q_lens is not None) else None
                q_in = q_t[:, :ql] if ql is not None else q_t
                out = (
                    torch.nn.functional.scaled_dot_product_attention(
                        q_in.transpose(1, 2),
                        k_t.transpose(1, 2),
                        v_t.transpose(1, 2),
                        attn_mask=None,
                        is_causal=causal,
                        dropout_p=dropout_p,
                        scale=softmax_scale,
                    )
                    .transpose(1, 2)
                    .contiguous()
                )
                if ql is not None and ql < q_t.shape[1]:
                    pad = torch.zeros(
                        (1, q_t.shape[1] - ql, out.shape[2], out.shape[3]),
                        dtype=out.dtype,
                        device=out.device,
                    )
                    out = torch.cat([out, pad], dim=1)
                return out.to(out_dtype)

            orig_fa = wan_attn.flash_attention
            wan_attn.flash_attention = _sdpa_flash_fallback
            for mod_name, mod in list(sys.modules.items()):
                if mod_name.startswith("wan") and getattr(mod, "flash_attention", None) is orig_fa:
                    mod.flash_attention = _sdpa_flash_fallback  # type: ignore[attr-defined]

        import wan  # type: ignore[import-not-found]
        from wan.configs import WAN_CONFIGS  # type: ignore[import-not-found]
        from wan.utils.utils import save_video  # type: ignore[import-not-found]

        self.cfg = WAN_CONFIGS["s2v-14B"]
        self.save_video = save_video
        self.offload = offload
        self.pipeline = wan.WanS2V(
            config=self.cfg,
            checkpoint_dir=str(ckpt_dir),
            device_id=0,
            rank=0,
            t5_fsdp=False,
            dit_fsdp=False,
            use_sp=False,
            t5_cpu=offload,
            convert_model_dtype=True,
        )

    def render_panel(self, panel: PanelRecord, img_path: Path, audio_path: Path, out_mp4: Path) -> Path:
        import torch

        anchored_prompt = (
            "Faithful 2D cel-shaded Japanese anime talking scene preserving exact character faces and ink lines, "
            f"{panel.visual_motion_prompt or 'character speaking expressively with natural lip-sync'}"
        )
        max_area = (832 * 480) if self.offload else (1024 * 704)
        video = self.pipeline.generate(
            input_prompt=anchored_prompt,
            ref_image_path=str(img_path),
            audio_path=str(audio_path),
            enable_tts=False,
            tts_prompt_audio=None,
            tts_prompt_text=None,
            tts_text=None,
            num_repeat=None,
            pose_video=None,
            max_area=max_area,
            infer_frames=48 if self.offload else 80,
            shift=3.0,
            sample_solver="unipc",
            sampling_steps=20,
            guide_scale=4.5,
            seed=43,
            offload_model=self.offload,
            init_first_frame=True,
        )
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        self.save_video(
            tensor=video[None],
            save_file=str(out_mp4),
            fps=self.cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )
        del video
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out_mp4


class EchoMimicV3FlashRunner:
    """In-process EchoMimicV3 Flash Pro runner: loads weights once and supports L4 CPU offload."""

    def __init__(
        self,
        weights_dir: Path,
        base_model_dir: Path,
        wav2vec_dir: Path,
        *,
        offload: bool = True,
    ) -> None:
        import os

        import torch
        from omegaconf import OmegaConf  # type: ignore[import-not-found]
        from safetensors.torch import load_file  # type: ignore[import-not-found]
        from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor  # type: ignore[import-not-found]

        repo = Path("/content/vendor/echomimic_v3")
        if not repo.is_dir():
            raise FileNotFoundError(f"EchoMimicV3 repo not found under {repo}")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        from src.cache_utils import get_teacache_coefficients  # type: ignore[import-not-found]
        from src.fm_solvers_unipc import FlowUniPCMultistepScheduler  # type: ignore[import-not-found]
        from src.pipeline_wan_fun_inpaint_audio_2512 import (  # type: ignore[import-not-found]
            WanFunInpaintAudioPipeline,
        )
        from src.utils import filter_kwargs  # type: ignore[import-not-found]
        from src.wan_image_encoder import CLIPModel  # type: ignore[import-not-found]
        from src.wan_text_encoder import WanT5EncoderModel  # type: ignore[import-not-found]
        from src.wan_transformer3d_audio_2512 import (  # type: ignore[import-not-found]
            WanTransformerAudioMask3DModel,
        )
        from src.wan_vae import AutoencoderKLWan  # type: ignore[import-not-found]
        from src.wav2vec2 import Wav2Vec2Model  # type: ignore[import-not-found]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.weight_dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
            else torch.float16
        )

        self.audio_encoder = Wav2Vec2Model.from_pretrained(str(wav2vec_dir), local_files_only=True).to("cpu")
        self.audio_encoder.feature_extractor._freeze_parameters()
        self.wav2vec_fe = Wav2Vec2FeatureExtractor.from_pretrained(str(wav2vec_dir), local_files_only=True)

        config = OmegaConf.load(str(repo / "config" / "config.yaml"))
        tr_sub = config["transformer_additional_kwargs"].get("transformer_subpath", "transformer")
        transformer = WanTransformerAudioMask3DModel.from_pretrained(
            os.path.join(str(base_model_dir), tr_sub),
            transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
            low_cpu_mem_usage=False,
            torch_dtype=self.weight_dtype,
        )
        ckpt_path = weights_dir / "echomimicv3-flash-pro" / "diffusion_pytorch_model.safetensors"
        state_dict = load_file(str(ckpt_path))
        state_dict = state_dict.get("state_dict", state_dict)
        missing, unexpected = transformer.load_state_dict(state_dict, strict=False)
        log.info(
            "Loaded EchoMimicV3 Flash Pro transformer (missing=%d, unexpected=%d)",
            len(missing),
            len(unexpected),
        )

        vae = AutoencoderKLWan.from_pretrained(
            os.path.join(str(base_model_dir), config["vae_kwargs"].get("vae_subpath", "vae")),
            additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
        ).to(self.weight_dtype)
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(str(base_model_dir), config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer"))
        )
        te_sub = config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")
        text_encoder = (
            WanT5EncoderModel.from_pretrained(
                os.path.join(str(base_model_dir), te_sub),
                additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
                low_cpu_mem_usage=False,
                torch_dtype=self.weight_dtype,
            )
            .to(dtype=self.weight_dtype)
            .eval()
        )
        clip_image_encoder = CLIPModel.from_pretrained(
            os.path.join(
                str(base_model_dir), config["image_encoder_kwargs"].get("image_encoder_subpath", "image_encoder")
            )
        ).to(self.weight_dtype).eval()

        sched_cfg = OmegaConf.to_container(config["scheduler_kwargs"])
        sched_cfg["shift"] = 1
        scheduler = FlowUniPCMultistepScheduler(**filter_kwargs(FlowUniPCMultistepScheduler, sched_cfg))

        self.pipeline = WanFunInpaintAudioPipeline(
            transformer=transformer,
            vae=vae,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            scheduler=scheduler,
            clip_image_encoder=clip_image_encoder,
        )
        self.offload = offload
        if offload and torch.cuda.is_available():
            log.info("Enabling staged GPU residency for EchoMimicV3 Flash Pro (fits 24 GB L4 VRAM).")
            # Keep WanT5 (11.4 GB BF16) and transformer (3.7 GB) mutually exclusive on GPU
            self.pipeline.text_encoder.to("cpu")
            self.pipeline.transformer.to("cpu")
            self.pipeline.vae.to(self.device)
            self.pipeline.clip_image_encoder.to(self.device)
            orig_encode_prompt = self.pipeline.encode_prompt

            def _offloaded_encode_prompt(*ep_args, **ep_kwargs):
                self.pipeline.transformer.to("cpu")
                torch.cuda.empty_cache()
                self.pipeline.text_encoder.to(self.device, dtype=self.weight_dtype)
                try:
                    return orig_encode_prompt(*ep_args, **ep_kwargs)
                finally:
                    self.pipeline.text_encoder.to("cpu")
                    torch.cuda.empty_cache()
                    self.pipeline.transformer.to(self.device)

            self.pipeline.encode_prompt = _offloaded_encode_prompt
        else:
            self.pipeline.to(device=self.device)

        coefficients = get_teacache_coefficients("Wan2.1-Fun-V1.1-1.3B-InP")
        if coefficients is not None:
            log.info("Enabling TeaCache on EchoMimicV3 Flash Pro (threshold=0.1, skip=5).")
            self.pipeline.transformer.enable_teacache(coefficients, 8, 0.1, num_skip_start_steps=5, offload=False)
        self.vae = vae

    def render_panel(
        self,
        panel: PanelRecord,
        img_path: Path,
        audio_path: Path,
        out_mp4: Path,
        *,
        sample_size: tuple[int, int] = (768, 768),
        steps: int = 8,
    ) -> Path:
        import math

        import librosa  # type: ignore[import-not-found]
        import numpy as np
        import pyloudnorm as pyln  # type: ignore[import-not-found]
        import torch
        from einops import rearrange  # type: ignore[import-not-found]
        from PIL import Image
        from src.utils import get_image_to_video_latent2, save_videos_grid  # type: ignore[import-not-found]

        fps = panel.target_fps
        eff_sample_size = (640, 640) if self.offload else sample_size
        ref_image = Image.open(img_path).convert("RGB")
        w, h = ref_image.size
        ori_a = w * h
        default_a = eff_sample_size[0] * eff_sample_size[1]
        if default_a < ori_a:
            ratio_a = math.sqrt(ori_a / float(default_a))
            sh, sw = int(h / ratio_a // 16 * 16), int(w / ratio_a // 16 * 16)
        else:
            sh, sw = int(h // 16 * 16), int(w // 16 * 16)

        mel_input, sr = librosa.load(str(audio_path), sr=16000)
        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(mel_input)
        if abs(loudness) <= 100:
            mel_input = pyln.normalize.loudness(mel_input, loudness, -23.0)

        tcr = int(self.vae.config.temporal_compression_ratio)
        raw_frames = min(int(round((len(mel_input) / float(sr)) * fps)), min(panel.target_frames, 181))
        video_length = max(5, ((max(1, raw_frames) - 1) // tcr) * tcr + 1)
        mel_input = mel_input[: int((video_length / float(fps)) * sr)]

        audio_feat = np.squeeze(self.wav2vec_fe(mel_input, sampling_rate=sr).input_values)
        audio_tensor = torch.from_numpy(audio_feat).float().unsqueeze(0)
        with torch.no_grad():
            emb_out = self.audio_encoder(audio_tensor, seq_len=int(video_length), output_hidden_states=True)
        audio_emb = rearrange(torch.stack(emb_out.hidden_states[1:], dim=1).squeeze(0), "b s d -> s b d")
        audio_embeds = audio_emb.to(device=self.device, dtype=self.weight_dtype)

        offsets = torch.arange(-2, 3, 1, device=self.device)
        frame_idx = torch.arange(0, video_length, 1, device=self.device).unsqueeze(1) + offsets.unsqueeze(0)
        idx = torch.clamp(frame_idx, 0, audio_embeds.shape[0] - 1)
        audio_embeds = audio_embeds[idx].unsqueeze(0)

        latent_frames = (video_length - 1) // tcr + 1
        if video_length > 81 and hasattr(self.pipeline.transformer, "enable_riflex"):
            self.pipeline.transformer.enable_riflex(k=6, L_test=latent_frames)

        input_video, input_video_mask, clip_image = get_image_to_video_latent2(
            ref_image, None, video_length=video_length, sample_size=[sh, sw]
        )
        prompt = (
            f"Faithful 2D cel-shaded Japanese anime talking scene preserving exact face and ink lines, "
            f"{panel.visual_motion_prompt or 'expressive natural mouth lip-sync and subtle breathing'}"
        )
        neg = (
            panel.negative_motion_prompt
            or "deformed jaw, twisted hands, blurry face, 3d render, photorealistic, flickering outlines"
        )
        generator = torch.Generator(device=self.device).manual_seed(43)
        with torch.inference_mode():
            sample = self.pipeline(
                prompt,
                num_frames=video_length,
                negative_prompt=neg,
                audio_embeds=audio_embeds,
                audio_scale=1.0,
                ip_mask=None,
                use_un_ip_mask=False,
                height=sh,
                width=sw,
                generator=generator,
                neg_scale=1.0,
                neg_steps=0,
                use_dynamic_cfg=False,
                use_dynamic_acfg=False,
                guidance_scale=6.0,
                audio_guidance_scale=3.0,
                num_inference_steps=steps,
                video=input_video,
                mask_video=input_video_mask,
                clip_image=clip_image,
                cfg_skip_ratio=0.0,
                shift=5.0,
            ).videos

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        save_videos_grid(sample[:, :, :video_length], str(out_mp4), fps=fps)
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
    em3_runner: EchoMimicV3FlashRunner | None = None
    s2v_runner: Wan22S2VRunner | None = None
    offload = True

    if not args.fake and args.backend != "kenburns_fallback":
        t_setup = time.perf_counter()
        import torch

        from main.worker_envs.download_weights import ensure_model

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            offload = vram_gb < (72.0 if args.backend == "wan22_s2v_14b" else 36.0)
        key_map = {
            "echomimic_v3_flash": "echomimic_v3_flash",
            "wan22_s2v_14b": "wan22_s2v_14b",
            "longcat_avatar_1_6": "longcat_avatar_int8",
        }
        weights_dir = ensure_model(key_map[args.backend])
        if args.backend == "echomimic_v3_flash":
            em3_base_dir = ensure_model("wan21_fun_1_3b_inp")
            em3_wav2vec_dir = ensure_model("chinese_wav2vec2_base")
            em3_runner = EchoMimicV3FlashRunner(
                weights_dir, em3_base_dir, em3_wav2vec_dir, offload=offload
            )
        elif args.backend == "wan22_s2v_14b":
            s2v_runner = Wan22S2VRunner(weights_dir, offload=offload)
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
                if args.backend == "wan22_s2v_14b" and s2v_runner is not None:
                    s2v_runner.render_panel(panel, img_abs, audio_abs, out_abs)
                elif args.backend == "echomimic_v3_flash" and em3_runner is not None:
                    em3_runner.render_panel(panel, img_abs, audio_abs, out_abs)
                else:
                    raise NotImplementedError(f"Adapter {args.backend} requires remote vendor runner; using fallback")
                panel.dialogue_backend_used = args.backend
            except Exception as exc:
                log.warning(
                    "Stage 6A %s failed on %s (%r); falling back to Ken Burns.",
                    args.backend,
                    panel.panel_id,
                    exc,
                    exc_info=True,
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
