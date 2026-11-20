"""Source -> raw: land the NTSB download in the raw landing directory (D-31, D-35).

Landing dir: `/Volumes/ntsb/bronze/raw` on Databricks, under `./data/` locally. Each distinct
download is kept once, as `avall_YYYY-MM-DD.zip` (UTC download date; the NTSB sends no
Last-Modified header). A download identical to the latest landed file is not kept again, and
the result says so, so the job can skip bronze.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

MDB_NAME = "avall.mdb"
_CHUNK = 1 << 20

Downloader = Callable[[str, Path], None]


@dataclass(frozen=True)
class RawFile:
    path: str  # the landed zip; bronze records it as _source_file
    sha256: str
    is_new: bool  # False when the download matched the latest landed file


def http_download(url: str, dest: Path) -> None:
    """Stream `url` to `dest`, failing on any non-2xx response."""
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in response.iter_content(_CHUNK):
                f.write(chunk)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_is_avall_zip(path: Path) -> None:
    """Raise unless `path` is a zip holding avall.mdb (e.g. an HTML error page served as 200)."""
    if not zipfile.is_zipfile(path):
        raise ValueError(f"download is not a zip file ({path.stat().st_size} bytes)")
    with zipfile.ZipFile(path) as z:
        if MDB_NAME not in z.namelist():
            raise ValueError(f"zip has no {MDB_NAME}; contains {z.namelist()}")


def latest_landed(landing_dir: Path) -> Path | None:
    """Most recent landed zip. Names sort chronologically: `avall_2026-11-20.zip` sorts before
    a same-day `avall_2026-11-20_101500.zip`, and both before the next day's."""
    landed = sorted(landing_dir.glob("avall_*.zip"))
    return landed[-1] if landed else None


def land_raw(
    url: str,
    landing_dir: str | Path,
    now: datetime | None = None,
    download: Downloader = http_download,
) -> RawFile:
    """Download `url` and keep it in `landing_dir` unless it matches the latest landed file."""
    landing_dir = Path(landing_dir)
    landing_dir.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now(timezone.utc)

    with tempfile.TemporaryDirectory() as tmp:
        downloaded = Path(tmp) / "avall.zip"
        download(url, downloaded)
        check_is_avall_zip(downloaded)
        sha = sha256_of(downloaded)

        latest = latest_landed(landing_dir)
        if latest is not None and sha256_of(latest) == sha:
            return RawFile(str(latest), sha, is_new=False)

        target = landing_dir / f"avall_{now:%Y-%m-%d}.zip"
        if target.exists():  # a different file already landed today
            target = landing_dir / f"avall_{now:%Y-%m-%d_%H%M%S}.zip"
        shutil.copyfile(downloaded, target)

    if sha256_of(target) != sha:
        raise OSError(f"landed copy {target} does not match the download; remove it and re-run")
    return RawFile(str(target), sha, is_new=True)
