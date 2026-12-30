"""Automated Google Colab GPU bridge powered by `google-colab-cli`.

Enforces:
- Single active Colab VM mutex (`MAX_CONCURRENT_COLAB_VMS = 1`).
- Headless `--auth=adc` hydration from `COLAB_ADC_BASE64` (chmod 0600) or local `oauth2`.
- Isolated `--config` session state file and `COLAB_CLI_ASSIGN_RETRIES=0`.
- Shared refusal circuit breaker (`colab-pool/refused.json`) to prevent hammering on refusal.
- Detached remote execution under Linux `timeout` with short-poll `--timeout 45` watchdog.
- Dual teardown guarantee (`finally: colab stop` with retry + remote dead-man unassign).
"""

from __future__ import annotations

import base64
import json
import logging
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from main.config import Settings, load_settings
from main.storage import Storage

log = logging.getLogger(__name__)

MAX_CONCURRENT_COLAB_VMS = 1
REFUSED_KEY = "colab-pool/refused.json"
DEFAULT_BACKOFF_SECONDS: tuple[int, ...] = (30, 90, 180)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_GLOBAL_VM_LOCK = threading.Lock()


class ColabBridgeError(RuntimeError):
    """Base error raised by ColabBridge."""


class ColabCapacityError(ColabBridgeError):
    """Colab temporarily has no capacity for the requested GPU tier."""


class ColabRefusedError(ColabBridgeError):
    """Colab refused allocation (denylisted / 403 / outcome=5) or refusal breaker is active."""


@dataclass(frozen=True)
class RemoteRunResult:
    session_id: str
    gpu_assigned: str
    exit_code: int
    wall_time_sec: float
    log_tail: str = ""
    artifacts_fetched: list[str] = field(default_factory=list)


def _find_colab_binary() -> str:
    found = shutil.which("colab")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "colab"
    if candidate.is_file():
        return str(candidate)
    raise ColabBridgeError("`colab` CLI not found in PATH. Install with `uv tool install google-colab-cli`.")


def hydrate_adc_credentials(adc_b64: str, target_path: Path = Path("/tmp/colab_adc.json")) -> Path:
    """Decode `COLAB_ADC_BASE64` to disk with 0600 permissions and validate JSON structure."""
    try:
        raw = base64.b64decode(adc_b64.strip())
        parsed = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ColabBridgeError("COLAB_ADC_BASE64 is not valid base64-encoded JSON.") from exc
    if not isinstance(parsed, dict) or not parsed.get("refresh_token"):
        raise ColabBridgeError("Decoded COLAB_ADC_BASE64 is missing required 'refresh_token'.")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_path.with_name(f"{target_path.name}.tmp")
    tmp.write_bytes(raw)
    os.chmod(tmp, 0o600)
    os.replace(tmp, target_path)
    os.chmod(target_path, 0o600)
    return target_path


def pack_main_bundle(dest_tar_gz: Path, project_root: Path = PROJECT_ROOT) -> Path:
    """Pack `main/` (excluding caches, weights, and secrets) into a reproducible `.tar.gz`."""
    main_dir = project_root / "main"
    if not main_dir.is_dir():
        raise ColabBridgeError(f"Expected main/ directory at {main_dir}")
    dest_tar_gz.parent.mkdir(parents=True, exist_ok=True)

    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(ti.name).parts
        if any(p in {"__pycache__", ".pytest_cache", ".ruff_cache", "weights"} for p in parts):
            return None
        if ti.name.endswith((".pyc", ".pyo", ".env")):
            return None
        return ti

    with tarfile.open(dest_tar_gz, "w:gz") as tf:
        tf.add(main_dir, arcname="main", filter=_filter)
    return dest_tar_gz


def _looks_like_refusal(text: str) -> bool:
    upper = text.upper()
    return any(
        marker in upper
        for marker in (
            "DENYLISTED",
            "OUTCOME=5",
            "OUTCOME: 5",
            "HTTP 403",
            "403 FORBIDDEN",
            "UNAUTHORIZED",
            "ACCOUNT RESTRICTED",
        )
    )


def _looks_like_capacity_error(text: str) -> bool:
    upper = text.upper()
    # Note: Do NOT auto-retry HTTP 503 on /tun/m/assign (google-colab-cli #273/#398):
    # rapid retries on 503 risk triggering Google's outcome=5 account denylist.
    if "503" in upper or "SERVICE UNAVAILABLE" in upper:
        return False
    return any(
        marker in upper
        for marker in (
            "CAPACITY",
            "NO BACKEND",
            "412",
            "TOO MANY ASSIGNMENTS",
            "QUOTA",
            "TRY AGAIN LATER",
        )
    )


class ColabBridge:
    """Drives a single ephemeral Colab GPU VM via `google-colab-cli` with dual teardown."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        storage: Storage | None = None,
        colab_bin: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        sleep_fn: Callable[[float], None] = time.sleep,
        backoff_seconds: tuple[int, ...] = DEFAULT_BACKOFF_SECONDS,
        adc_path: Path = Path("/tmp/colab_adc.json"),
    ) -> None:
        self.settings = settings or load_settings()
        self.storage = storage
        self._colab_bin = colab_bin
        self._runner = runner
        self._sleep = sleep_fn
        self._backoff_seconds = backoff_seconds
        self._adc_path = adc_path
        self._config_path = Path(self.settings.colab_config_dir) / "sessions.json"
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        self._env = self._build_env()

    @property
    def colab_bin(self) -> str:
        if self._colab_bin is None:
            self._colab_bin = _find_colab_binary()
        return self._colab_bin

    @property
    def resolved_auth_mode(self) -> Literal["adc", "oauth2"]:
        mode = self.settings.colab_auth_mode
        if mode == "adc":
            return "adc"
        if mode == "oauth2":
            return "oauth2"
        return "adc" if bool(self.settings.colab_adc_b64.strip()) else "oauth2"

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        # Never allow colab-cli to silently retry /tun/m/assign behind our back
        env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
        if self.resolved_auth_mode == "adc":
            if self.settings.colab_adc_b64.strip():
                hydrated = hydrate_adc_credentials(self.settings.colab_adc_b64, self._adc_path)
                env["GOOGLE_APPLICATION_CREDENTIALS"] = str(hydrated)
            elif not env.get("GOOGLE_APPLICATION_CREDENTIALS"):
                default_adc = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
                if default_adc.is_file():
                    env["GOOGLE_APPLICATION_CREDENTIALS"] = str(default_adc)
        return env

    def _base_cmd(self) -> list[str]:
        cmd = [
            self.colab_bin,
            f"--auth={self.resolved_auth_mode}",
            "--config",
            str(self._config_path),
        ]
        if os.environ.get("COLAB_CLI_PUBLIC_API", "").strip().lower() in {"1", "true", "on", "yes"}:
            cmd.append("--public-api")
        return cmd

    def _run_cli(
        self,
        args: list[str],
        *,
        timeout: float = 120.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [*self._base_cmd(), *args]
        log.debug("Running Colab CLI: %s", " ".join(shlex.quote(c) for c in cmd))
        proc = self._runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=self._env,
            check=False,
        )
        if check and proc.returncode != 0:
            detail = "\n".join(p.strip() for p in (proc.stderr, proc.stdout) if p and p.strip())
            raise ColabBridgeError(f"colab {' '.join(args[:2])} failed (exit {proc.returncode}): {detail[:500]}")
        return proc

    def check_refusal_breaker(self) -> None:
        if self.storage is None:
            return
        raw = self.storage.read_bytes(REFUSED_KEY)
        if raw is not None:
            raise ColabRefusedError(
                f"Shared Colab circuit breaker {REFUSED_KEY} is active. "
                "Verify Colab in browser before clearing the lock."
            )

    def trip_refusal_breaker(self, reason: str) -> None:
        if self.storage is None:
            return
        payload = json.dumps(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source": "manga-anime-studio",
                "reason": reason[:500],
            },
            indent=2,
        ).encode("utf-8")
        try:
            self.storage.write_bytes(REFUSED_KEY, payload, "application/json")
        except Exception as exc:
            log.error("Failed to write refusal breaker %s: %s", REFUSED_KEY, exc)

    def attach_active_server_session(
        self,
        preferred_gpu: str | None = None,
        session_name: str = "attached-gpu",
    ) -> tuple[str, str]:
        """Discover a live Colab runtime via `list_assignments()` and register it in local CLI state.

        Enables attaching cleanly to an L4/A100/G4 runtime started in Colab Web UI when the
        legacy `/tun/m/assign` tunnel endpoint returns HTTP 503.
        Returns `(session_name, accelerator_name)`.
        """
        from colab_cli.auth import AuthProvider, get_credentials  # type: ignore[import-not-found]
        from colab_cli.client import Client, Prod  # type: ignore[import-not-found]
        from colab_cli.state import SessionState, StateStore  # type: ignore[import-not-found]

        provider = AuthProvider.ADC if self.resolved_auth_mode == "adc" else AuthProvider.OAUTH2
        if provider == AuthProvider.ADC and self._env.get("GOOGLE_APPLICATION_CREDENTIALS"):
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self._env["GOOGLE_APPLICATION_CREDENTIALS"]
        creds = get_credentials(os.path.expanduser("~/.colab-cli-oauth-config.json"), provider=provider)
        client = Client(Prod(), creds)
        assignments = client.list_assignments()
        if not assignments:
            raise ColabBridgeError(
                "No active Colab sessions found on server. "
                "Connect a runtime in https://colab.research.google.com first."
            )

        chosen = assignments[0]
        if preferred_gpu:
            want = preferred_gpu.upper()
            for item in assignments:
                acc_val = getattr(item.accelerator, "value", str(item.accelerator)).upper()
                if acc_val == want:
                    chosen = item
                    break

        acc_name = getattr(chosen.accelerator, "value", str(chosen.accelerator)).upper()
        proxy = chosen.runtime_proxy_info
        existing_kernel_id: str | None = None
        try:
            import requests  # type: ignore[import-not-found]

            r = requests.get(
                f"{proxy.url.rstrip('/')}/api/kernels",
                params={"authuser": "0", "colab-runtime-proxy-token": proxy.token},
                headers={"X-Colab-Runtime-Proxy-Token": proxy.token, "X-Colab-Client-Agent": "colab-cli"},
                timeout=15,
            )
            if r.status_code == 200:
                kernels = r.json()
                if isinstance(kernels, list) and kernels:
                    existing_kernel_id = str(kernels[0].get("id") or "") or None
        except Exception as exc:
            log.debug("Could not query existing kernels on %s: %s", chosen.endpoint, exc)

        store = StateStore(str(self._config_path))
        store.add(
            SessionState(
                name=session_name,
                token=proxy.token,
                url=proxy.url,
                endpoint=chosen.endpoint,
                token_expires_at=proxy.expires_at(),
                variant=getattr(chosen.variant, "name", str(chosen.variant)),
                accelerator=acc_name,
                machine_shape=getattr(chosen.machine_shape, "name", str(chosen.machine_shape)),
                kernel_id=existing_kernel_id,
            )
        )
        log.info(
            "Attached to live Colab server runtime %s (accelerator=%s, kernel=%s)",
            chosen.endpoint,
            acc_name,
            existing_kernel_id or "new",
        )
        return session_name, acc_name

    def _poll_via_contents(self, session_id: str, log_offset: int) -> dict[str, Any]:
        """Poll worker log/status and touch heartbeat via HTTPS Jupyter Contents REST API (no WebSocket)."""
        from colab_cli.contents import ContentsClient  # type: ignore[import-not-found]
        from colab_cli.state import StateStore  # type: ignore[import-not-found]

        sess = StateStore(str(self._config_path)).get(session_id)
        cc = ContentsClient(sess)
        hb_b64 = base64.b64encode(str(time.time()).encode("utf-8")).decode("ascii")
        cc._request(
            "PUT",
            "/content/space_heartbeat.ts",
            json_data={
                "name": "space_heartbeat.ts",
                "path": "/content/space_heartbeat.ts",
                "type": "file",
                "format": "base64",
                "content": hb_b64,
                "chunk": 1,
            },
        )
        chunk = ""
        new_offset = log_offset
        try:
            data = cc._request("GET", "/content/worker.log", params={"content": "1", "format": "base64"})
            raw_bytes = (
                base64.b64decode(data.get("content", ""))
                if data.get("format") == "base64"
                else str(data.get("content", "")).encode("utf-8")
            )
            if len(raw_bytes) > log_offset:
                slice_bytes = raw_bytes[log_offset : min(len(raw_bytes), log_offset + 32768)]
                chunk = slice_bytes.decode("utf-8", errors="replace")
                new_offset = log_offset + len(slice_bytes)
        except FileNotFoundError:
            pass
        status = None
        try:
            st_data = cc._request("GET", "/content/worker.status", params={"content": "1"})
            status = str(st_data.get("content", "")).strip() or None
        except FileNotFoundError:
            pass
        return {"offset": new_offset, "chunk": chunk, "status": status}

    def list_sessions_text(self) -> str:
        proc = self._run_cli(["sessions"], timeout=45.0, check=False)
        return f"{proc.stdout}\n{proc.stderr}".strip()

    def provision(
        self,
        session_id: str,
        gpu: Literal["L4", "A100", "T4", "G4", "H100"] = "L4",
        *,
        allow_tier_fallback: bool | None = None,
    ) -> str:
        """Provision a Colab GPU VM with polite backoff and optional A100 -> L4 fallback."""
        self.check_refusal_breaker()
        fallback = (
            self.settings.colab_allow_tier_fallback if allow_tier_fallback is None else allow_tier_fallback
        )
        tiers: list[str] = [gpu]
        if fallback and gpu == "A100":
            tiers.append("L4")

        last_error = ""
        for tier in tiers:
            max_attempts = len(self._backoff_seconds) + 1
            for attempt in range(1, max_attempts + 1):
                args = ["new", "-s", session_id, "--gpu", tier]
                if tier == "A100":
                    args.append("--high-mem")
                proc = self._run_cli(args, timeout=180.0, check=False)
                combined = "\n".join(p.strip() for p in (proc.stdout, proc.stderr) if p and p.strip())
                if proc.returncode == 0:
                    log.info("Provisioned Colab %s session %s", tier, session_id)
                    return tier

                last_error = combined or f"colab new exited {proc.returncode}"
                if _looks_like_refusal(last_error):
                    self.trip_refusal_breaker(last_error)
                    raise ColabRefusedError(f"Colab refused allocation for {tier}: {last_error[:300]}")

                if attempt < max_attempts and _looks_like_capacity_error(last_error):
                    delay = self._backoff_seconds[attempt - 1]
                    log.warning(
                        "Colab %s unavailable (attempt %d/%d); backing off %ds: %s",
                        tier,
                        attempt,
                        max_attempts,
                        delay,
                        last_error[:200],
                    )
                    self._sleep(delay)
                    continue
                break

            if tier != tiers[-1]:
                log.warning("Falling back from %s to %s after capacity exhaustion.", tier, tiers[-1])

        raise ColabCapacityError(f"Unable to provision Colab GPU ({'/'.join(tiers)}): {last_error[:300]}")

    def upload(self, session_id: str, local_path: Path, remote_path: str, timeout: float = 300.0) -> None:
        self._run_cli(["upload", "-s", session_id, str(local_path), remote_path], timeout=timeout, check=True)

    def exec_python(self, session_id: str, code: str, *, timeout: int | None = None) -> str:
        cli_timeout = timeout if timeout is not None else self.settings.colab_poll_timeout_sec
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(code)
            script_path = Path(tmp.name)
        try:
            proc = self._run_cli(
                ["exec", "-s", session_id, "--timeout", str(cli_timeout), "-f", str(script_path)],
                timeout=float(cli_timeout) + 30.0,
                check=True,
            )
            return proc.stdout
        finally:
            script_path.unlink(missing_ok=True)

    def download_file(self, session_id: str, remote_path: str, local_path: Path) -> Path:
        """Download a remote file from the Colab VM via `colab download` (with base64 exec fallback)."""
        local_path.parent.mkdir(parents=True, exist_ok=True)
        proc = self._run_cli(
            ["download", "-s", session_id, remote_path, str(local_path)],
            timeout=300.0,
            check=False,
        )
        if proc.returncode == 0 and local_path.is_file():
            return local_path

        # Fallback: base64-encode small/medium files over exec if `colab download` is unavailable
        code = (
            "import base64, pathlib; "
            f"p = pathlib.Path({remote_path!r}); "
            "print('__B64_START__'); "
            "print(base64.b64encode(p.read_bytes()).decode('ascii')); "
            "print('__B64_END__')"
        )
        out = self.exec_python(session_id, code, timeout=120)
        if "__B64_START__" not in out or "__B64_END__" not in out:
            raise ColabBridgeError(f"Failed to download {remote_path} from session {session_id}")
        b64 = out.split("__B64_START__", 1)[1].split("__B64_END__", 1)[0].strip()
        local_path.write_bytes(base64.b64decode(b64))
        return local_path

    def stop_session(self, session_id: str, retries: int = 2) -> None:
        """Always stop the Colab session and verify it disappears from `colab sessions`."""
        for attempt in range(1, retries + 2):
            proc = self._run_cli(["stop", "-s", session_id], timeout=60.0, check=False)
            if proc.returncode == 0:
                break
            log.warning("colab stop -s %s attempt %d failed: %s", session_id, attempt, proc.stderr.strip())
            if attempt <= retries:
                self._sleep(5.0)
        sessions_text = self.list_sessions_text()
        if session_id in sessions_text:
            log.warning("Session %s still reported after stop; issuing final stop.", session_id)
            self._run_cli(["stop", "-s", session_id], timeout=60.0, check=False)

    def run_detached_worker(
        self,
        *,
        gpu: Literal["L4", "A100", "T4", "G4", "H100"] = "L4",
        worker_args: list[str],
        extra_uploads: dict[Path, str] | None = None,
        fetch_remote_files: dict[str, Path] | None = None,
        env_vars: dict[str, str] | None = None,
        on_log: Callable[[str], None] | None = None,
        allow_tier_fallback: bool | None = None,
        session_prefix: str = "anime",
        attach_session_id: str | None = None,
        attach_server: bool = False,
    ) -> RemoteRunResult:
        """Acquire single-VM lock, boot/attach GPU, upload bundle, run worker, poll, fetch, teardown."""
        with _GLOBAL_VM_LOCK:
            t0 = time.monotonic()
            keep_alive = False
            if attach_server:
                session_id, assigned_gpu = self.attach_active_server_session(preferred_gpu=gpu)
                keep_alive = True
            elif attach_session_id:
                session_id = attach_session_id
                assigned_gpu = gpu
                keep_alive = True
            else:
                session_id = f"{session_prefix}-{gpu.lower()}-{uuid.uuid4().hex[:8]}"
                assigned_gpu = self.provision(session_id, gpu=gpu, allow_tier_fallback=allow_tier_fallback)
            fetched: list[str] = []
            log_lines: list[str] = []

            try:
                with tempfile.TemporaryDirectory(prefix="colab_bundle_") as td:
                    bundle_path = pack_main_bundle(Path(td) / "main_bundle.tar.gz")
                    self.upload(session_id, bundle_path, "/content/main_bundle.tar.gz")

                    if env_vars:
                        env_file = Path(td) / "worker.env"
                        env_lines = [f"{k}={v}" for k, v in env_vars.items() if v is not None]
                        env_file.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
                        self.upload(session_id, env_file, "/content/worker.env")

                for local_file, remote_dest in (extra_uploads or {}).items():
                    self.upload(session_id, local_file, remote_dest)

                # Launch detached worker inside bounded Linux `timeout`
                worker_cmd_json = json.dumps(worker_args)
                max_sec = int(self.settings.colab_max_remote_seconds)
                launch_code = f"""
import json, os, shlex, subprocess, tarfile, time
from pathlib import Path

root = Path("/content/studio")
root.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/main_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(root)

Path("/content/space_heartbeat.ts").write_text(str(time.time()))
for p in ("/content/worker.log", "/content/worker.status"):
    Path(p).unlink(missing_ok=True)

worker_args = json.loads({worker_cmd_json!r})
inner = " ".join(shlex.quote(a) for a in ["python3", "-m", "main.colab_remote_worker", *worker_args])
shell_cmd = (
    "cd /content/studio && "
    f"timeout {max_sec} {{inner}} > /content/worker.log 2>&1; "
    "rc=$?; echo $rc > /content/worker.status"
)
env = dict(os.environ)
env["PYTHONPATH"] = "/content/studio"
env["PYTHONUNBUFFERED"] = "1"
env_path = Path("/content/worker.env")
if env_path.is_file():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()

proc = subprocess.Popen(
    ["bash", "-lc", shell_cmd],
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
print(f"LAUNCHED_PID={{proc.pid}}")
"""
                launch_out = self.exec_python(session_id, launch_code, timeout=60)
                log.info("Detached worker started on %s: %s", session_id, launch_out.strip())

                # Short-poll watchdog loop (`--timeout 45`)
                log_offset = 0
                exit_code: int | None = None
                deadline = t0 + max_sec + 300
                while exit_code is None:
                    if time.monotonic() > deadline:
                        raise ColabBridgeError(f"Remote worker on {session_id} exceeded wall timeout ({max_sec}s).")
                    self._sleep(self.settings.colab_poll_interval_sec)
                    poll_code = f"""
import json, time
from pathlib import Path

Path("/content/space_heartbeat.ts").write_text(str(time.time()))
log_p = Path("/content/worker.log")
status_p = Path("/content/worker.status")
offset = {log_offset}
chunk = ""
new_offset = offset
if log_p.is_file():
    data = log_p.read_bytes()
    new_offset = len(data)
    if new_offset > offset:
        chunk = data[offset:min(new_offset, offset + 16384)].decode("utf-8", errors="replace")
        new_offset = offset + len(chunk.encode("utf-8", errors="ignore"))
status = status_p.read_text().strip() if status_p.is_file() else None
print("__POLL_JSON__:" + json.dumps({{"offset": new_offset, "chunk": chunk, "status": status}}))
"""
                    payload: dict[str, Any] = {}
                    if attach_server:
                        try:
                            payload = self._poll_via_contents(session_id, log_offset)
                        except Exception as poll_exc:
                            log.warning(
                                "REST poll error on attached server (%s); refreshing token and retrying...",
                                poll_exc,
                            )
                            self.attach_active_server_session(preferred_gpu=gpu, session_name=session_id)
                            payload = self._poll_via_contents(session_id, log_offset)
                    else:
                        poll_out = self.exec_python(
                            session_id, poll_code, timeout=self.settings.colab_poll_timeout_sec
                        )
                        for line in poll_out.splitlines():
                            if line.startswith("__POLL_JSON__:"):
                                payload = json.loads(line.split("__POLL_JSON__:", 1)[1])
                    log_offset = int(payload.get("offset", log_offset))
                    chunk = str(payload.get("chunk", ""))
                    if chunk:
                        log_lines.append(chunk)
                        if on_log is not None:
                            on_log(chunk)
                        else:
                            for ln in chunk.splitlines():
                                log.info("[%s] %s", session_id, ln)
                    raw_status = payload.get("status")
                    if raw_status is not None and str(raw_status).strip() != "":
                        exit_code = int(str(raw_status).strip())

                for remote_file, local_dest in (fetch_remote_files or {}).items():
                    try:
                        self.download_file(session_id, remote_file, local_dest)
                        fetched.append(str(local_dest))
                    except Exception as exc:
                        log.warning("Could not fetch %s from %s: %s", remote_file, session_id, exc)

                return RemoteRunResult(
                    session_id=session_id,
                    gpu_assigned=assigned_gpu,
                    exit_code=exit_code,
                    wall_time_sec=round(time.monotonic() - t0, 2),
                    log_tail="".join(log_lines)[-4000:],
                    artifacts_fetched=fetched,
                )
            finally:
                if not keep_alive:
                    log.info("Tearing down Colab session %s...", session_id)
                    self.stop_session(session_id)
                else:
                    log.info("Detaching from pre-existing session %s (leaving it running).", session_id)
