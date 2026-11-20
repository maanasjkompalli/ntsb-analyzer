"""land_raw (source -> raw) with the download replaced by small in-test zips."""

import io
import zipfile
from datetime import datetime, timezone

import pytest

from ntsb.bronze import raw as raw_module
from ntsb.bronze.raw import land_raw

URL = "https://data.ntsb.gov/avdata/FileDirectory/DownloadFile?fileID=avall.zip"
DAY1 = datetime(2026, 11, 20, 16, 0, 0, tzinfo=timezone.utc)
DAY2 = datetime(2026, 12, 20, 16, 0, 0, tzinfo=timezone.utc)


def avall_zip(mdb_bytes: bytes, name: str = "avall.mdb") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, mdb_bytes)
    return buf.getvalue()


def serving(payload: bytes):
    """A downloader that writes `payload`, standing in for the NTSB server."""
    def download(url, dest):
        assert url == URL
        dest.write_bytes(payload)
    return download


def landed_files(d):
    return sorted(p.name for p in d.iterdir())


def test_first_download_is_landed_with_dated_name(tmp_path):
    payload = avall_zip(b"november")
    result = land_raw(URL, tmp_path / "raw", DAY1, serving(payload))
    assert result.is_new
    assert result.path == str(tmp_path / "raw" / "avall_2026-11-20.zip")
    assert (tmp_path / "raw" / "avall_2026-11-20.zip").read_bytes() == payload


def test_unchanged_download_is_not_kept_again(tmp_path):
    raw = tmp_path / "raw"
    first = land_raw(URL, raw, DAY1, serving(avall_zip(b"november")))
    again = land_raw(URL, raw, DAY2, serving(avall_zip(b"november")))
    assert not again.is_new
    assert again.path == first.path and again.sha256 == first.sha256
    assert landed_files(raw) == ["avall_2026-11-20.zip"]


def test_changed_download_is_landed_as_a_new_file(tmp_path):
    raw = tmp_path / "raw"
    land_raw(URL, raw, DAY1, serving(avall_zip(b"november")))
    result = land_raw(URL, raw, DAY2, serving(avall_zip(b"december")))
    assert result.is_new
    assert landed_files(raw) == ["avall_2026-11-20.zip", "avall_2026-12-20.zip"]


def test_second_different_file_on_the_same_day_gets_a_time_suffix(tmp_path):
    raw = tmp_path / "raw"
    land_raw(URL, raw, DAY1, serving(avall_zip(b"morning")))
    later = DAY1.replace(hour=18, minute=5, second=9)
    result = land_raw(URL, raw, later, serving(avall_zip(b"evening")))
    assert result.path.endswith("avall_2026-11-20_180509.zip")
    assert raw_module.latest_landed(raw).name == "avall_2026-11-20_180509.zip"


def test_only_compares_against_the_latest_file(tmp_path):
    # Re-serving an older snapshot is a change relative to the latest one, so it is landed.
    raw = tmp_path / "raw"
    land_raw(URL, raw, DAY1, serving(avall_zip(b"november")))
    land_raw(URL, raw, DAY2, serving(avall_zip(b"december")))
    result = land_raw(URL, raw, DAY2.replace(day=21), serving(avall_zip(b"november")))
    assert result.is_new


def test_html_error_page_is_rejected_and_nothing_landed(tmp_path):
    with pytest.raises(ValueError, match="not a zip"):
        land_raw(URL, tmp_path / "raw", DAY1, serving(b"<html>Service unavailable</html>"))
    assert landed_files(tmp_path / "raw") == []


def test_zip_without_avall_mdb_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no avall.mdb"):
        land_raw(URL, tmp_path / "raw", DAY1, serving(avall_zip(b"x", name="other.mdb")))
    assert landed_files(tmp_path / "raw") == []


def test_failed_download_lands_nothing(tmp_path):
    def broken(url, dest):
        raise ConnectionError("network down")
    with pytest.raises(ConnectionError):
        land_raw(URL, tmp_path / "raw", DAY1, broken)
    assert landed_files(tmp_path / "raw") == []


def test_partial_copy_is_detected(tmp_path, monkeypatch):
    # A real copy can't be made to fail on demand, so swap in one that writes truncated bytes
    # (as an interrupted copy to a Volume would) and check the post-copy hash catches it.
    def interrupted_copy(src, dst):
        dst.write_bytes(b"truncated")
    monkeypatch.setattr(raw_module.shutil, "copyfile", interrupted_copy)
    with pytest.raises(OSError, match="does not match"):
        land_raw(URL, tmp_path / "raw", DAY1, serving(avall_zip(b"november")))
