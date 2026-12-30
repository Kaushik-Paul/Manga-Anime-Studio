"""Fail-closed password protection and signed session cookies mirroring Manga-Colorization."""

from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field

SESSION_DAYS = 30
_TOKEN_VERSION = "v1"
_DERIVED: dict[tuple[str, str], bytes] = {}


def _password() -> str:
    return os.environ.get("APP_PASSWORD", "")


def configured() -> bool:
    return bool(_password())


def _derive(password: str, purpose: str) -> bytes:
    key = (password, purpose)
    if key not in _DERIVED:
        for old in [k for k in _DERIVED if k[0] != password]:
            del _DERIVED[old]
        salt = f"manga-anime-studio/{purpose}".encode()
        _DERIVED[key] = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return _DERIVED[key]


def check_password(candidate: str) -> bool:
    password = _password()
    if not password or not candidate:
        return False
    return hmac.compare_digest(candidate.encode(), password.encode())


def _sign(payload: str) -> str:
    return hmac.new(_derive(_password(), "session"), payload.encode(), hashlib.sha256).hexdigest()


def issue_session(now: float | None = None) -> str:
    payload = f"{_TOKEN_VERSION}.{int(now if now is not None else time.time())}"
    return f"{payload}.{_sign(payload)}"


def verify_session(token: str | None, now: float | None = None) -> bool:
    if not configured() or not token or not isinstance(token, str):
        return False
    try:
        version, issued, signature = token.split(".")
        issued_at = int(issued)
    except ValueError:
        return False
    if version != _TOKEN_VERSION:
        return False
    age = (now if now is not None else time.time()) - issued_at
    if age < -300 or age > SESSION_DAYS * 86400:
        return False
    return hmac.compare_digest(signature, _sign(f"{version}.{issued}"))


@dataclass
class LoginLimiter:
    """Per-client brute-force lockout limiter."""

    max_failures: int = 5
    window: float = 300.0
    lockout: float = 120.0
    _failures: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    _locked_until: dict[str, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def retry_after(self, client: str, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        with self._lock:
            return max(0.0, self._locked_until.get(client, 0.0) - now)

    def record(self, client: str, success: bool, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            if success:
                self._failures.pop(client, None)
                self._locked_until.pop(client, None)
                return
            recent = [t for t in self._failures[client] if now - t < self.window] + [now]
            self._failures[client] = recent
            if len(recent) >= self.max_failures:
                self._locked_until[client] = now + self.lockout
                self._failures[client] = []
