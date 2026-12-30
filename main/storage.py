"""Pluggable object storage for uploads, job manifests, checkpoints, and finished videos.

Mirrors `Manga-Colorization/main/storage.py` conventions:
- `FolderStorage` (alias `LocalStorage`): local filesystem backend for dev and tests.
- `GCSStorage`: Google Cloud Storage backend via base64 service-account JSON.
- `HFBucketStorage`: Hugging Face private dataset/bucket adapter via `HfApi`.
"""

from __future__ import annotations

import base64
import json
import logging
import shutil
import time
import unicodedata
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Protocol
from urllib.parse import quote

log = logging.getLogger(__name__)


class StorageError(RuntimeError):
    """Raised on invalid object keys or backend I/O failures."""


def check_file_name(name: str) -> str:
    """Validate an archive/file name without stripping brackets, spaces, or unicode."""
    if not name or name in {".", ".."}:
        raise StorageError("File name is empty.")
    if "/" in name or "\\" in name:
        raise StorageError(f"File name must not contain path separators: {name!r}")
    if any(unicodedata.category(c) == "Cc" for c in name):
        raise StorageError(f"File name contains control characters: {name!r}")
    if len(name.encode()) > 512:
        raise StorageError("File name is too long (max 512 bytes).")
    return name


def episode_name(file_name: str) -> str:
    """Derive MP4 output filename while preserving original unicode/bracket stem."""
    stem, dot, _ = file_name.rpartition(".")
    base = stem if (dot and stem) else file_name
    return f"{base} (anime).mp4"


def content_disposition(file_name: str) -> str:
    """RFC 6266 / 5987 attachment header preserving exact unicode filenames."""
    fallback = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else "_" for c in file_name)
    return f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(file_name, safe='')}"


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    size: int
    created: float


class Storage(Protocol):
    prefix: str

    def upload_file(self, key: str, path: Path, content_type: str | None = None) -> None: ...
    def download_file(self, key: str, path: Path) -> None: ...
    def write_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None: ...
    def read_bytes(self, key: str) -> bytes | None: ...
    def list(self, prefix: str) -> list[str]: ...
    def list_objects(self, prefix: str) -> list[ObjectInfo]: ...
    def size(self, key: str) -> int | None: ...
    def delete(self, key: str) -> bool: ...
    def delete_prefix(self, prefix: str) -> int: ...
    def download_url(self, key: str, file_name: str, ttl: timedelta) -> str: ...
    def usage_bytes(self) -> int: ...


class Layout:
    """Canonical object key layout under a single storage prefix."""

    def __init__(self, prefix: str = "anime-studio") -> None:
        self.prefix = prefix.strip("/")

    def raw(self, job_id: str, file_name: str) -> str:
        return f"{self.prefix}/raw/{job_id}/{check_file_name(file_name)}"

    def output_video(self, job_id: str, file_name: str) -> str:
        return f"{self.prefix}/episodes/{job_id}/{check_file_name(episode_name(file_name))}"

    def job(self, job_id: str) -> str:
        return f"{self.prefix}/jobs/{job_id}/status.json"

    def manifest(self, job_id: str) -> str:
        return f"{self.prefix}/jobs/{job_id}/manifest.json"

    def artifacts(self, job_id: str, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        return f"{self.prefix}/jobs/{job_id}/artifacts/{clean}"

    def jobs_root(self) -> str:
        return f"{self.prefix}/jobs/"

    def job_prefixes(self, job_id: str) -> list[str]:
        return [f"{self.prefix}/{part}/{job_id}/" for part in ("raw", "episodes", "jobs")]


def read_json(storage: Storage, key: str) -> dict | None:
    data = storage.read_bytes(key)
    return None if data is None else json.loads(data)


def write_json(storage: Storage, key: str, value: dict) -> None:
    storage.write_bytes(key, json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8"), "application/json")


class FolderStorage:
    """Local filesystem storage matching the cloud Storage protocol."""

    def __init__(self, root: Path, prefix: str = "anime-studio") -> None:
        self.root = Path(root)
        self.prefix = prefix

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise StorageError(f"Key escapes storage root: {key!r}")
        return path

    def upload_file(self, key: str, path: Path, content_type: str | None = None) -> None:
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)

    def download_file(self, key: str, path: Path) -> None:
        src = self._path(key)
        if not src.is_file():
            raise StorageError(f"Not found: {key}")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, path)

    def write_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None:
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)

    def read_bytes(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.is_file() else None

    def list(self, prefix: str) -> list[str]:
        base = self._path(prefix.rstrip("/")) if prefix.strip("/") else self.root
        if not base.exists():
            return []
        root = self.root.resolve()
        return sorted(p.resolve().relative_to(root).as_posix() for p in base.rglob("*") if p.is_file())

    def list_objects(self, prefix: str) -> list[ObjectInfo]:
        out: list[ObjectInfo] = []
        for key in self.list(prefix):
            st = self._path(key).stat()
            out.append(ObjectInfo(key=key, size=st.st_size, created=st.st_mtime))
        return out

    def size(self, key: str) -> int | None:
        path = self._path(key)
        return path.stat().st_size if path.is_file() else None

    def delete(self, key: str) -> bool:
        path = self._path(key)
        if path.is_file():
            path.unlink()
            return True
        return False

    def delete_prefix(self, prefix: str) -> int:
        keys = self.list(prefix)
        for key in keys:
            self._path(key).unlink(missing_ok=True)
        return len(keys)

    def download_url(self, key: str, file_name: str, ttl: timedelta) -> str:
        return self._path(key).as_uri()

    def usage_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file()) if self.root.exists() else 0


LocalStorage = FolderStorage


class GCSStorage:
    """Google Cloud Storage backend authenticated by base64 service-account JSON."""

    USAGE_CACHE_SECONDS = 600

    def __init__(self, bucket: str, credentials_b64: str, prefix: str = "anime-studio") -> None:
        from google.cloud import storage
        from google.oauth2 import service_account

        try:
            info = json.loads(base64.b64decode(credentials_b64))
        except ValueError as exc:
            raise StorageError("GCP_SERVICE_ACCOUNT_BASE64 is not valid base64 JSON.") from exc
        self._credentials = service_account.Credentials.from_service_account_info(info)
        self._client = storage.Client(credentials=self._credentials, project=self._credentials.project_id)
        self._bucket = self._client.bucket(bucket)
        self.prefix = prefix
        self._usage: tuple[float, int] | None = None

    def upload_file(self, key: str, path: Path, content_type: str | None = None) -> None:
        self._bucket.blob(key).upload_from_filename(str(path), content_type=content_type, timeout=600)

    def download_file(self, key: str, path: Path) -> None:
        from google.api_core.exceptions import NotFound

        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._bucket.blob(key).download_to_filename(str(path), timeout=600)
        except NotFound as exc:
            path.unlink(missing_ok=True)
            raise StorageError(f"Not found: {key}") from exc

    def write_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None:
        self._bucket.blob(key).upload_from_string(data, content_type=content_type or "application/octet-stream")

    def read_bytes(self, key: str) -> bytes | None:
        from google.api_core.exceptions import NotFound

        try:
            return self._bucket.blob(key).download_as_bytes()
        except NotFound:
            return None

    def list(self, prefix: str) -> list[str]:
        return sorted(b.name for b in self._client.list_blobs(self._bucket, prefix=prefix))

    def list_objects(self, prefix: str) -> list[ObjectInfo]:
        return sorted(
            (
                ObjectInfo(
                    key=b.name,
                    size=b.size or 0,
                    created=b.time_created.timestamp() if b.time_created else 0.0,
                )
                for b in self._client.list_blobs(self._bucket, prefix=prefix)
            ),
            key=lambda o: o.key,
        )

    def size(self, key: str) -> int | None:
        blob = self._bucket.get_blob(key)
        return None if blob is None else blob.size

    def delete(self, key: str) -> bool:
        from google.api_core.exceptions import NotFound

        try:
            self._bucket.blob(key).delete()
            return True
        except NotFound:
            return False

    def delete_prefix(self, prefix: str) -> int:
        if not prefix.strip("/"):
            raise StorageError("Refusing to delete the entire bucket.")
        blobs = list(self._client.list_blobs(self._bucket, prefix=prefix))
        for blob in blobs:
            blob.delete()
        return len(blobs)

    def download_url(self, key: str, file_name: str, ttl: timedelta) -> str:
        return self._bucket.blob(key).generate_signed_url(
            version="v4",
            expiration=ttl,
            method="GET",
            credentials=self._credentials,
            response_disposition=content_disposition(file_name),
        )

    def usage_bytes(self) -> int:
        now = time.monotonic()
        if self._usage is None or now - self._usage[0] > self.USAGE_CACHE_SECONDS:
            self._usage = (now, sum(b.size or 0 for b in self._client.list_blobs(self._bucket)))
        return self._usage[1]


class HFBucketStorage:
    """Private Hugging Face dataset repo storage adapter (always private=True)."""

    def __init__(self, repo_id: str, token: str, prefix: str = "anime-studio") -> None:
        from huggingface_hub import HfApi

        self.repo_id = repo_id
        self.prefix = prefix
        self._token = token
        self._api = HfApi(token=token)
        self._api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)

    def upload_file(self, key: str, path: Path, content_type: str | None = None) -> None:
        self._api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=key,
            repo_id=self.repo_id,
            repo_type="dataset",
        )

    def download_file(self, key: str, path: Path) -> None:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=self.repo_id,
            filename=key,
            repo_type="dataset",
            token=self._token,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, path)

    def write_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None:
        self._api.upload_file(
            path_or_fileobj=data,
            path_in_repo=key,
            repo_id=self.repo_id,
            repo_type="dataset",
        )

    def read_bytes(self, key: str) -> bytes | None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError

        try:
            cached = hf_hub_download(
                repo_id=self.repo_id,
                filename=key,
                repo_type="dataset",
                token=self._token,
            )
        except EntryNotFoundError:
            return None
        return Path(cached).read_bytes()

    def list(self, prefix: str) -> list[str]:
        files = self._api.list_repo_files(repo_id=self.repo_id, repo_type="dataset")
        return sorted(f for f in files if f.startswith(prefix))

    def list_objects(self, prefix: str) -> list[ObjectInfo]:
        return [ObjectInfo(key=k, size=0, created=0.0) for k in self.list(prefix)]

    def size(self, key: str) -> int | None:
        data = self.read_bytes(key)
        return None if data is None else len(data)

    def delete(self, key: str) -> bool:
        try:
            self._api.delete_file(path_in_repo=key, repo_id=self.repo_id, repo_type="dataset")
            return True
        except Exception:
            return False

    def delete_prefix(self, prefix: str) -> int:
        keys = self.list(prefix)
        for key in keys:
            self.delete(key)
        return len(keys)

    def download_url(self, key: str, file_name: str, ttl: timedelta) -> str:
        return f"https://huggingface.co/datasets/{self.repo_id}/resolve/main/{quote(key, safe='/')}"

    def usage_bytes(self) -> int:
        return 0


def from_settings() -> Storage:
    """Resolve storage backend from environment: GCS -> HF private bucket -> Local FolderStorage."""
    from main.config import load_settings

    cfg = load_settings()
    if cfg.gcp_credentials_b64 and cfg.gcp_bucket:
        return GCSStorage(cfg.gcp_bucket, cfg.gcp_credentials_b64, cfg.storage_prefix)
    if cfg.hf_bucket_id and cfg.hf_token:
        return HFBucketStorage(cfg.hf_bucket_id, cfg.hf_token, cfg.storage_prefix)
    log.warning("Cloud storage credentials not set: using FolderStorage at %s", cfg.local_storage)
    return FolderStorage(Path(cfg.local_storage), cfg.storage_prefix)
