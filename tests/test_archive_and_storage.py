"""Offline tests for safe archive reading, color page detection, FolderStorage, and auth."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from PIL import Image

from main import auth
from main.archive import ArchiveError, page_names, read_folder_or_archive, read_pages
from main.references import filter_reference_pages, is_color_page
from main.storage import FolderStorage, Layout, StorageError, check_file_name, episode_name, read_json, write_json


def test_archive_natural_sort_and_safety(sample_manga_zip: Path) -> None:
    names = page_names(sample_manga_zip)
    assert names == ["001_cover.png", "page_2.png", "page_10.png"]
    pages = read_pages(sample_manga_zip)
    assert len(pages) == 3
    assert [p.index for p in pages] == [1, 2, 3]
    assert is_color_page(pages[0].open())
    assert not is_color_page(pages[1].open())
    refs = filter_reference_pages([(p.index, p.open()) for p in pages])
    assert refs == [1]


def test_archive_bad_zip_and_folder_input(tmp_path: Path) -> None:
    bad = tmp_path / "broken.zip"
    bad.write_bytes(b"not-a-zip")
    with pytest.raises(ArchiveError):
        read_pages(bad)

    folder = tmp_path / "pages"
    folder.mkdir()
    Image.new("RGB", (64, 64), (200, 150, 120)).save(folder / "p10.png")
    Image.new("RGB", (64, 64), (200, 150, 120)).save(folder / "p2.png")
    entries = read_folder_or_archive(folder)
    assert [e.name for e in entries] == ["p2.png", "p10.png"]


def test_folder_storage_and_layout(tmp_path: Path) -> None:
    st = FolderStorage(tmp_path / "store", prefix="anime-studio")
    layout = Layout("anime-studio")
    fname = "[Group] Chapter 01 (日本語).cbz"
    assert check_file_name(fname) == fname
    assert episode_name(fname) == "[Group] Chapter 01 (日本語) (anime).mp4"

    raw_key = layout.raw("job-1", fname)
    src = tmp_path / "in.cbz"
    src.write_bytes(b"payload")
    st.upload_file(raw_key, src)
    assert st.size(raw_key) == 7
    assert st.download_url(raw_key, fname, timedelta(hours=1)).startswith("file://")

    write_json(st, layout.job("job-1"), {"status": "queued"})
    assert read_json(st, layout.job("job-1")) == {"status": "queued"}
    assert st.list(layout.jobs_root()) == [layout.job("job-1")]
    assert st.delete_prefix("anime-studio/jobs/job-1/") == 1
    assert st.read_bytes(layout.job("job-1")) is None

    with pytest.raises(StorageError):
        check_file_name("../bad.zip")
    with pytest.raises(StorageError):
        st.read_bytes("../../etc/passwd")


def test_auth_fail_closed_and_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    assert not auth.configured()
    assert not auth.check_password("anything")
    assert not auth.verify_session("v1.1000.deadbeef")

    monkeypatch.setenv("APP_PASSWORD", "super-secret-pass")
    assert auth.configured()
    assert auth.check_password("super-secret-pass")
    assert not auth.check_password("wrong")
    tok = auth.issue_session(now=1_000_000)
    assert auth.verify_session(tok, now=1_000_100)
    assert not auth.verify_session(tok, now=1_000_000 + 31 * 86400)

    limiter = auth.LoginLimiter(max_failures=2, window=60.0, lockout=30.0)
    limiter.record("ip1", False, now=10.0)
    assert limiter.retry_after("ip1", now=11.0) == 0.0
    limiter.record("ip1", False, now=12.0)
    assert limiter.retry_after("ip1", now=15.0) == pytest.approx(27.0)
    limiter.record("ip1", True, now=50.0)
    assert limiter.retry_after("ip1", now=50.0) == 0.0
