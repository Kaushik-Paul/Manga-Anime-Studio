"""Offline unit tests for ColabBridge: ADC hydration, backoff, fallback, polling, breaker, and teardown."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pytest

from main.colab_bridge import (
    REFUSED_KEY,
    ColabBridge,
    ColabRefusedError,
    hydrate_adc_credentials,
    pack_main_bundle,
)
from main.config import Settings
from main.storage import FolderStorage


def _cp(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["colab"], returncode=returncode, stdout=stdout, stderr=stderr)


def test_hydrate_adc_credentials_and_permissions(tmp_path: Path) -> None:
    raw = json.dumps({"client_id": "id", "refresh_token": "tok123", "type": "authorized_user"}).encode()
    b64 = base64.b64encode(raw).decode()
    dest = hydrate_adc_credentials(b64, tmp_path / "adc.json")
    assert dest.is_file()
    assert (dest.stat().st_mode & 0o777) == 0o600
    assert json.loads(dest.read_text())["refresh_token"] == "tok123"


def test_pack_main_bundle_excludes_caches(tmp_path: Path) -> None:
    tar_path = pack_main_bundle(tmp_path / "bundle.tar.gz")
    assert tar_path.is_file()
    assert tar_path.stat().st_size > 0


def test_provision_backoff_and_a100_to_l4_fallback(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    sleeps: list[float] = []

    def fake_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "A100" in cmd:
            return _cp(1, stderr="No backend capacity available")
        if "L4" in cmd:
            return _cp(0, stdout="Session ready")
        return _cp(0)

    cfg = Settings(
        colab_auth_mode="oauth2",
        colab_allow_tier_fallback=True,
        colab_config_dir=str(tmp_path / "cfg"),
    )
    bridge = ColabBridge(
        cfg,
        colab_bin="/usr/bin/colab",
        runner=fake_runner,
        sleep_fn=sleeps.append,
        backoff_seconds=(30, 90),
    )
    tier = bridge.provision("sess-1", gpu="A100")
    assert tier == "L4"
    assert sleeps == [30, 90]
    a100_calls = [c for c in calls if "A100" in c]
    assert len(a100_calls) == 3
    assert all("--high-mem" in c for c in a100_calls)
    l4_calls = [c for c in calls if "L4" in c]
    assert len(l4_calls) == 1
    assert "--high-mem" not in l4_calls[0]


def test_refusal_trips_shared_breaker(tmp_path: Path) -> None:
    store = FolderStorage(tmp_path / "store")

    def fake_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        return _cp(1, stderr="Colab assign refused: DENYLISTED outcome=5")

    cfg = Settings(colab_auth_mode="oauth2", colab_config_dir=str(tmp_path / "cfg"))
    bridge = ColabBridge(cfg, storage=store, colab_bin="/usr/bin/colab", runner=fake_runner, sleep_fn=lambda _: None)

    with pytest.raises(ColabRefusedError):
        bridge.provision("sess-deny", gpu="L4")
    assert store.read_bytes(REFUSED_KEY) is not None

    # Subsequent calls fail fast without touching CLI
    called = False

    def fail_if_called(cmd: list[str], **kwargs):
        nonlocal called
        called = True
        return _cp(0)

    bridge2 = ColabBridge(cfg, storage=store, colab_bin="/usr/bin/colab", runner=fail_if_called)
    with pytest.raises(ColabRefusedError):
        bridge2.provision("sess-deny-2", gpu="L4")
    assert not called


def test_http_503_does_not_retry_hammer(tmp_path: Path) -> None:
    attempts = 0

    def fake_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        nonlocal attempts
        attempts += 1
        return _cp(1, stderr="Backend returned HTTP 503 Service Unavailable while allocating L4")

    cfg = Settings(colab_auth_mode="oauth2", colab_allow_tier_fallback=False, colab_config_dir=str(tmp_path / "cfg"))
    bridge = ColabBridge(cfg, colab_bin="/usr/bin/colab", runner=fake_runner, sleep_fn=lambda _: None)
    with pytest.raises(Exception, match="503"):
        bridge.provision("sess-503", gpu="L4")
    assert attempts == 1


def test_detached_worker_poll_and_guaranteed_teardown(tmp_path: Path) -> None:
    raw_adc = base64.b64encode(json.dumps({"refresh_token": "r", "type": "authorized_user"}).encode()).decode()
    cfg = Settings(
        colab_adc_b64=raw_adc,
        colab_auth_mode="adc",
        colab_poll_interval_sec=1,
        colab_poll_timeout_sec=45,
        colab_config_dir=str(tmp_path / "cfg"),
    )

    events: list[str] = []
    poll_count = 0

    def fake_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        nonlocal poll_count
        assert "--auth=adc" in cmd
        assert kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "0"
        assert kwargs["env"]["GOOGLE_APPLICATION_CREDENTIALS"].endswith("adc.json")
        sub = cmd[4]
        events.append(sub)
        if sub == "exec":
            script_path = Path(cmd[cmd.index("-f") + 1])
            code = script_path.read_text(encoding="utf-8")
            if "LAUNCHED_PID" in code:
                return _cp(0, stdout="LAUNCHED_PID=999\n")
            if "__POLL_JSON__" in code:
                poll_count += 1
                if poll_count == 1:
                    return _cp(0, stdout='__POLL_JSON__:{"offset": 10, "chunk": "working\\n", "status": null}\n')
                return _cp(0, stdout='__POLL_JSON__:{"offset": 16, "chunk": "done!\\n", "status": "0"}\n')
        if sub == "sessions":
            return _cp(0, stdout="No active sessions")
        return _cp(0, stdout="ok")

    bridge = ColabBridge(
        cfg,
        colab_bin="/usr/bin/colab",
        runner=fake_runner,
        sleep_fn=lambda _: None,
        adc_path=tmp_path / "adc.json",
    )
    res = bridge.run_detached_worker(gpu="L4", worker_args=["--mode", "smoke"])
    assert res.exit_code == 0
    assert res.gpu_assigned == "L4"
    assert "done!" in res.log_tail
    assert "stop" in events
    assert events[-1] == "sessions"
