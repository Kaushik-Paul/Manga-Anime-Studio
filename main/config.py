"""Typed runtime settings loaded from environment variables (and local `.env`)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in {"1", "true", "on", "yes"}


ColabBackend = Literal["off", "l4", "a100", "hybrid"]
ColabAuthMode = Literal["adc", "oauth2", "auto"]


@dataclass(frozen=True)
class Settings:
    # Hugging Face Space & optional private storage bucket
    hf_space_id: str = field(default_factory=lambda: os.environ.get("HF_SPACE_ID", ""))
    hf_token: str = field(default_factory=lambda: os.environ.get("HF_TOKEN", ""), repr=False)
    hf_bucket_id: str = field(default_factory=lambda: os.environ.get("HF_BUCKET_ID", ""))

    # Google Cloud Storage backend (optional; falls back to LocalStorage when unset)
    gcp_credentials_b64: str = field(
        default_factory=lambda: os.environ.get("GCP_SERVICE_ACCOUNT_BASE64", ""), repr=False
    )
    gcp_bucket: str = field(default_factory=lambda: os.environ.get("GCP_BUCKET_NAME", ""))
    storage_prefix: str = field(default_factory=lambda: os.environ.get("STORAGE_PREFIX", "anime-studio"))
    local_storage: str = field(default_factory=lambda: os.environ.get("LOCAL_STORAGE_DIR", "output/storage"))

    # Gradio Space password auth (fail-closed when empty)
    app_password: str = field(default_factory=lambda: os.environ.get("APP_PASSWORD", ""), repr=False)

    # Google Colab CLI orchestration (`google-colab-cli`)
    colab_adc_b64: str = field(default_factory=lambda: os.environ.get("COLAB_ADC_BASE64", ""), repr=False)
    colab_auth_mode: ColabAuthMode = field(
        default_factory=lambda: os.environ.get("COLAB_AUTH_MODE", "auto").strip().lower()  # type: ignore[return-value]
    )
    colab_backend: ColabBackend = field(
        default_factory=lambda: os.environ.get("COLAB_BACKEND", "l4").strip().lower()  # type: ignore[return-value]
    )
    colab_allow_tier_fallback: bool = field(default_factory=lambda: _bool("COLAB_ALLOW_TIER_FALLBACK", True))
    colab_max_concurrent_vms: int = 1
    colab_poll_interval_sec: int = field(default_factory=lambda: _int("COLAB_POLL_INTERVAL_SEC", 35))
    colab_poll_timeout_sec: int = field(default_factory=lambda: _int("COLAB_POLL_TIMEOUT_SEC", 45))
    colab_max_remote_seconds: int = field(default_factory=lambda: _int("COLAB_MAX_REMOTE_SECONDS", 10800))
    colab_deadman_idle_sec: int = field(default_factory=lambda: _int("COLAB_DEADMAN_IDLE_SEC", 600))
    colab_config_dir: str = field(default_factory=lambda: os.environ.get("COLAB_CONFIG_DIR", "/tmp/colab_cli_state"))

    # Compute Unit burn rates per hour for benchmark cost projections
    cu_rate_l4: float = field(default_factory=lambda: _float("CU_RATE_L4", 4.82))
    cu_rate_a100: float = field(default_factory=lambda: _float("CU_RATE_A100", 11.77))
    cu_rate_g4: float = field(default_factory=lambda: _float("CU_RATE_G4", 6.50))

    # Runtime workspace & limits
    work_dir: str = field(default_factory=lambda: os.environ.get("WORK_DIR", "/tmp/manga-anime-studio"))
    max_upload_mb: int = field(default_factory=lambda: _int("MAX_UPLOAD_MB", 1024))
    max_image_pixels: int = field(default_factory=lambda: _int("MAX_IMAGE_PIXELS", 40_000_000))


def load_settings() -> Settings:
    """Create a fresh Settings snapshot from the current process environment."""
    return Settings()


settings = load_settings()
