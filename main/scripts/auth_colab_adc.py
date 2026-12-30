"""One-time developer setup helper to mint `COLAB_ADC_BASE64` for headless Spaces.

Usage:
    uv run python -m main.scripts.auth_colab_adc
    uv run python -m main.scripts.auth_colab_adc --login   # runs gcloud interactive browser login first
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

REQUIRED_SCOPES = (
    "openid",
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/colaboratory",
)
DEFAULT_ADC_PATH = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"


def gcloud_login_command() -> list[str]:
    return [
        "gcloud",
        "auth",
        "application-default",
        "login",
        f"--scopes={','.join(REQUIRED_SCOPES)}",
    ]


def validate_adc_file(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"ADC credentials not found at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("refresh_token"):
        raise ValueError(f"{path} is missing a 'refresh_token'.")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--login", action="store_true", help="Run `gcloud auth application-default login` first.")
    parser.add_argument("--adc-path", type=Path, default=DEFAULT_ADC_PATH)
    parser.add_argument("--skip-verify", action="store_true", help="Skip `colab --auth=adc sessions` check.")
    args = parser.parse_args()

    cmd = gcloud_login_command()
    if args.login:
        subprocess.run(cmd, check=True)
    elif not args.adc_path.is_file():
        print("ADC file not found. Run this command once in your terminal:\n")
        print("  " + " ".join(cmd))
        print("\nThen re-run: uv run python -m main.scripts.auth_colab_adc")
        sys.exit(1)

    validate_adc_file(args.adc_path)
    if not args.skip_verify:
        env = {**os.environ, "GOOGLE_APPLICATION_CREDENTIALS": str(args.adc_path)}
        proc = subprocess.run(
            ["colab", "--auth=adc", "sessions"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            print("`colab --auth=adc sessions` failed. Your ADC token likely lacks the colaboratory scope.")
            print("Run:\n  " + " ".join(cmd))
            print(f"\nDetails: {(proc.stderr or proc.stdout).strip()[:400]}")
            sys.exit(1)

    encoded = base64.b64encode(args.adc_path.read_bytes()).decode("ascii")
    print("# Paste into .env and your private Hugging Face Space Secrets:")
    print(f'COLAB_ADC_BASE64="{encoded}"')


if __name__ == "__main__":
    main()
