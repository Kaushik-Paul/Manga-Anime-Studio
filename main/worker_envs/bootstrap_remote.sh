#!/usr/bin/env bash
# Bootstrap isolated uv virtual environments on the remote Colab GPU VM.
# Usage: bash main/worker_envs/bootstrap_remote.sh [vision_prep|vlm_tts|video_gen|audio_post|all]
set -euo pipefail

GROUP="${1:-all}"
ENV_ROOT="${ENV_ROOT:-/content/envs}"
STUDIO_ROOT="${STUDIO_ROOT:-/content/studio}"
unset UV_SYSTEM_PYTHON
export UV_LINK_MODE=copy

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Ensure ffmpeg is present for audio/video stages
if ! command -v ffmpeg >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq ffmpeg libgl1 libsndfile1 >/dev/null 2>&1 || true
fi

mkdir -p "$ENV_ROOT"

create_env() {
    local name="$1"
    local env_dir="$ENV_ROOT/$name"
    local req_file="$STUDIO_ROOT/main/worker_envs/$name/pyproject.toml"
    local stamp="$env_dir/.bootstrapped"
    local req_hash
    req_hash="$(sha256sum "$req_file" | awk '{print $1}')"

    if [ -f "$stamp" ] && [ "$(cat "$stamp" 2>/dev/null || true)" = "$req_hash" ]; then
        echo "[bootstrap] $name already ready at $env_dir"
        return 0
    fi

    if [ ! -x "$env_dir/bin/python" ]; then
        echo "[bootstrap] Creating isolated venv $name at $env_dir ..."
        uv venv "$env_dir" --python 3.12 --clear
    else
        echo "[bootstrap] Updating isolated venv $name deps at $env_dir ..."
    fi
    uv pip install --python "$env_dir/bin/python" --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        -r "$req_file"

    # Stage-specific lightweight git helpers (no weights downloaded here)
    if [ "$name" = "video_gen" ]; then
        mkdir -p /content/vendor
        if [ ! -d /content/vendor/echomimic_v3 ]; then
            git clone --depth 1 https://github.com/antgroup/echomimic_v3.git /content/vendor/echomimic_v3 || true
        fi
        if [ ! -d /content/vendor/Wan2.2 ]; then
            git clone --depth 1 https://github.com/Wan-Video/Wan2.2.git /content/vendor/Wan2.2 || true
        fi
    elif [ "$name" = "vlm_tts" ]; then
        mkdir -p /content/vendor
        if [ ! -d /content/vendor/index-tts ]; then
            git clone --depth 1 https://github.com/index-tts/index-tts.git /content/vendor/index-tts || true
        fi
    elif [ "$name" = "audio_post" ]; then
        mkdir -p /content/vendor
        if [ ! -d /content/vendor/MMAudio ]; then
            git clone --depth 1 https://github.com/hkchengrex/MMAudio.git /content/vendor/MMAudio || true
            uv pip install --python "$env_dir/bin/python" --no-deps -e /content/vendor/MMAudio || true
        fi
    elif [ "$name" = "vision_prep" ]; then
        mkdir -p /content/vendor
        if [ ! -d /content/vendor/Cobra ]; then
            git clone --depth 1 https://github.com/zhuang2002/Cobra.git /content/vendor/Cobra || true
        fi
    fi

    printf '%s\n' "$req_hash" > "$stamp"
    echo "[bootstrap] $name ready."
}

case "$GROUP" in
    all)
        create_env vision_prep
        create_env vlm_tts
        create_env video_gen
        create_env audio_post
        ;;
    vision_prep|vlm_tts|video_gen|audio_post)
        create_env "$GROUP"
        ;;
    *)
        echo "Unknown env group: $GROUP" >&2
        exit 1
        ;;
esac
