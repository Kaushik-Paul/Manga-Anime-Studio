"""Safe ZIP/CBZ archive reader mirroring Manga-Colorization conventions.

Entries are read into memory by name and never extracted using archive-supplied paths,
preventing ZIP-slip attacks and zip-bombs while preserving exact unicode/bracket names.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_ENTRY_BYTES = 64 * 1024 * 1024  # 64 MiB uncompressed per page
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB uncompressed per archive
MAX_COMPRESSION_RATIO = 200  # zip-bomb guard


class ArchiveError(ValueError):
    """Raised when a manga ZIP/CBZ archive is malformed or exceeds safety bounds."""


@dataclass(frozen=True)
class PageEntry:
    index: int  # 1-based position in natural page order
    name: str  # original POSIX path inside the archive
    data: bytes

    @property
    def ext(self) -> str:
        return PurePosixPath(self.name).suffix.lower()

    def open(self) -> Image.Image:
        img = Image.open(io.BytesIO(self.data))
        img.load()
        return img


def natural_key(name: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _open_zip(path: Path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"Not a valid ZIP/CBZ archive: {path.name}") from exc


def _page_infos(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    infos: list[zipfile.ZipInfo] = []
    total = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        p = PurePosixPath(info.filename)
        if p.is_absolute() or ".." in p.parts:
            continue
        if p.name.startswith(".") or "__MACOSX" in p.parts or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if info.file_size > MAX_ENTRY_BYTES:
            raise ArchiveError(f"Page exceeds {MAX_ENTRY_BYTES} bytes: {info.filename}")
        if info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
            raise ArchiveError(f"Suspicious compression ratio: {info.filename}")
        total += info.file_size
        if total > MAX_TOTAL_BYTES:
            raise ArchiveError("Archive exceeds maximum uncompressed size")
        infos.append(info)

    infos.sort(key=lambda i: natural_key(i.filename))
    return infos


def page_names(path: Path) -> list[str]:
    """Return image entry names in natural order without loading bytes into memory."""
    with _open_zip(path) as zf:
        return [info.filename for info in _page_infos(zf)]


def read_page(path: Path, name: str) -> bytes:
    with _open_zip(path) as zf:
        return zf.read(name)


def read_pages(path: Path) -> list[PageEntry]:
    """Return all safe image pages from a ZIP/CBZ in natural order."""
    with _open_zip(path) as zf:
        return [
            PageEntry(index=idx, name=info.filename, data=zf.read(info))
            for idx, info in enumerate(_page_infos(zf), start=1)
        ]


def read_folder_or_archive(path: Path) -> list[PageEntry]:
    """Load pages from either a ZIP/CBZ archive or a directory of image files."""
    if path.is_dir():
        files = sorted(
            (p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=lambda p: natural_key(p.name),
        )
        if not files:
            raise ArchiveError(f"No image files found in directory: {path}")
        return [PageEntry(index=idx, name=f.name, data=f.read_bytes()) for idx, f in enumerate(files, start=1)]
    return read_pages(path)
