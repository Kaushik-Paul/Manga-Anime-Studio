"""Disk-aware selective Hugging Face weight downloader for remote Colab VMs.

Downloads ONLY the required files per model variant (avoiding multi-checkpoint bloat like
54 GB MMAudio or 77 GB LongCat FP16) and enforces free-space guards before pulling.
NEVER run this locally on the developer laptop — runs exclusively on Colab GPU VMs.
"""

from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

WEIGHTS_ROOT = Path("/content/weights")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo_id: str
    allow_patterns: tuple[str, ...] = ()
    ignore_patterns: tuple[str, ...] = ("*.msgpack", "*.h5", "*.ot", "*.onnx_data")
    est_gb: float = 4.0


MODEL_MANIFEST: dict[str, ModelSpec] = {
    "magiv2": ModelSpec(
        key="magiv2",
        repo_id="ragavsachdeva/magiv2",
        est_gb=2.1,
    ),
    "bubble_rtdetr": ModelSpec(
        key="bubble_rtdetr",
        repo_id="ogkalu/comic-text-and-bubble-detector",
        est_gb=0.4,
    ),
    "lama_manga": ModelSpec(
        key="lama_manga",
        repo_id="ogkalu/lama-manga-onnx-dynamic",
        allow_patterns=("lama-manga-dynamic.onnx",),
        est_gb=0.25,
    ),
    "cobra": ModelSpec(
        key="cobra",
        repo_id="JunhaoZhuang/Cobra",
        allow_patterns=("LE/*", "image_encoder/*", "shadow_GSRP/*", "shadow_ckpt/*"),
        est_gb=3.2,
    ),
    "pixart_no_t5": ModelSpec(
        key="pixart_no_t5",
        repo_id="PixArt-alpha/PixArt-XL-2-1024-MS",
        allow_patterns=(
            "model_index.json",
            "scheduler/*",
            "vae/*",
            "transformer/config.json",
            "transformer/*.safetensors",
        ),
        est_gb=3.0,
    ),
    "qwen25_vl_abliterated": ModelSpec(
        key="qwen25_vl_abliterated",
        repo_id="huihui-ai/Qwen2.5-VL-7B-Instruct-abliterated",
        est_gb=16.6,
    ),
    "qwen3_vl_abliterated": ModelSpec(
        key="qwen3_vl_abliterated",
        repo_id="huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated",
        est_gb=17.6,
    ),
    "qwen3_tts_voicedesign": ModelSpec(
        key="qwen3_tts_voicedesign",
        repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        est_gb=4.6,
    ),
    "qwen3_tts_base": ModelSpec(
        key="qwen3_tts_base",
        repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        est_gb=4.6,
    ),
    "indextts_2_5": ModelSpec(
        key="indextts_2_5",
        repo_id="IndexTeam/IndexTTS-2.5",
        est_gb=5.5,
    ),
    "echomimic_v3_flash": ModelSpec(
        key="echomimic_v3_flash",
        repo_id="BadToBest/EchoMimicV3",
        allow_patterns=("echomimicv3-flash-pro/*", "README.md"),
        est_gb=3.8,
    ),
    "wan21_fun_1_3b_inp": ModelSpec(
        key="wan21_fun_1_3b_inp",
        repo_id="alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP",
        est_gb=19.8,
    ),
    "chinese_wav2vec2_base": ModelSpec(
        key="chinese_wav2vec2_base",
        repo_id="TencentGameMate/chinese-wav2vec2-base",
        allow_patterns=("*.json", "*.safetensors", "*.bin", "*.txt"),
        est_gb=0.5,
    ),
    "wan22_ti2v_5b": ModelSpec(
        key="wan22_ti2v_5b",
        repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        est_gb=34.2,
    ),
    "wan22_i2v_a14b": ModelSpec(
        key="wan22_i2v_a14b",
        repo_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        est_gb=126.2,
    ),
    "wan22_lightx2v_loras": ModelSpec(
        key="wan22_lightx2v_loras",
        repo_id="lightx2v/Wan2.2-Distill-Loras",
        allow_patterns=("*i2v_A14b*",),
        est_gb=1.4,
    ),
    "wan22_s2v_14b": ModelSpec(
        key="wan22_s2v_14b",
        repo_id="Wan-AI/Wan2.2-S2V-14B",
        ignore_patterns=("*.msgpack", "*/pytorch_model.bin", "*.h5"),
        est_gb=46.5,
    ),
    "longcat_avatar_int8": ModelSpec(
        key="longcat_avatar_int8",
        repo_id="meituan-longcat/LongCat-Video-Avatar-1.6",
        allow_patterns=(
            "base_model_int8/*",
            "audio_encoder/*",
            "whisper-large-v3/model.safetensors*",
            "whisper-large-v3/*.json",
            "*.json",
        ),
        ignore_patterns=("base_model/*", "*.msgpack", "*.fp32*"),
        est_gb=29.0,
    ),
    "mmaudio_v2": ModelSpec(
        key="mmaudio_v2",
        repo_id="hkchengrex/MMAudio",
        allow_patterns=(
            "weights/mmaudio_large_44k_v2.pth",
            "ext_weights/v1-44.pth",
            "ext_weights/synchformer_state_dict.pth",
            "ext_weights/best_netG.pt",
        ),
        est_gb=6.3,
    ),
}


def free_disk_gb(path: Path = WEIGHTS_ROOT) -> float:
    target = path if path.exists() else path.parent
    usage = shutil.disk_usage(target)
    return usage.free / 1e9


def evict_models(keys: list[str], root: Path = WEIGHTS_ROOT) -> float:
    """Delete cached model directories to reclaim Colab VM disk space."""
    reclaimed = 0.0
    for key in keys:
        d = root / key
        if d.exists():
            size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e9
            shutil.rmtree(d, ignore_errors=True)
            reclaimed += size
            log.info("Evicted cached weights %s (%.2f GB freed)", key, size)
    return reclaimed


def ensure_model(key: str, *, root: Path = WEIGHTS_ROOT, min_headroom_gb: float = 10.0) -> Path:
    """Download model `key` selectively into `<root>/<key>` with retry and disk check."""
    if key not in MODEL_MANIFEST:
        raise KeyError(f"Unknown model key: {key}. Available: {sorted(MODEL_MANIFEST)}")
    spec = MODEL_MANIFEST[key]
    local_dir = root / spec.key
    marker = local_dir / ".complete"
    if marker.is_file():
        return local_dir

    root.mkdir(parents=True, exist_ok=True)
    free_gb = free_disk_gb(root)
    if free_gb < spec.est_gb + min_headroom_gb:
        raise RuntimeError(
            f"Insufficient disk for {key}: need ~{spec.est_gb + min_headroom_gb:.1f} GB, "
            f"only {free_gb:.1f} GB free under {root}. Evict earlier stage weights first."
        )

    from huggingface_hub import snapshot_download

    for attempt in range(1, 5):
        try:
            log.info("Downloading %s (%s, ~%.1f GB)...", key, spec.repo_id, spec.est_gb)
            snapshot_download(
                repo_id=spec.repo_id,
                local_dir=str(local_dir),
                allow_patterns=list(spec.allow_patterns) if spec.allow_patterns else None,
                ignore_patterns=list(spec.ignore_patterns) if spec.ignore_patterns else None,
                token=False,
            )
            marker.write_text(spec.repo_id, encoding="utf-8")
            return local_dir
        except Exception as exc:
            if attempt == 4:
                raise
            wait = 10 * attempt
            log.warning("Download %s failed (%s); retrying in %ds (%d/4)", key, exc, wait, attempt)
            time.sleep(wait)
    raise AssertionError("unreachable")
