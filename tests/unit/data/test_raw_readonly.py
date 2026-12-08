"""Raw data is never modified by the loader, manifest or CLI."""

from __future__ import annotations

import datetime as dt
import os
import re
from pathlib import Path

import pytest

import ms_trend.data.raw as raw_module
from ms_trend.core.errors import DataValidationError
from ms_trend.data.dataset_manifest import build_manifest, write_manifest
from ms_trend.data.raw import ensure_not_in_raw, load_raw, lock_raw_dir

FIXTURE = Path(__file__).resolve().parents[3] / "fixtures" / "raw" / "sample_minutes.csv"
T0 = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)


def _snapshot(directory: Path) -> dict[str, tuple[bytes, int, int]]:
    return {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode)
        for p in sorted(directory.iterdir())
    }


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "sample_minutes.csv").write_bytes(FIXTURE.read_bytes())
    return directory


def test_load_and_manifest_do_not_touch_raw(raw_dir: Path, tmp_path: Path) -> None:
    before = _snapshot(raw_dir)
    dir_mtime = raw_dir.stat().st_mtime_ns
    load_raw(raw_dir)
    manifest = build_manifest(raw_dir, created_at=T0, code_version="x")
    write_manifest(manifest, tmp_path / "out" / "m.json", raw_dir=raw_dir)
    assert _snapshot(raw_dir) == before
    assert raw_dir.stat().st_mtime_ns == dir_mtime


def test_ensure_not_in_raw(raw_dir: Path, tmp_path: Path) -> None:
    ensure_not_in_raw(tmp_path / "elsewhere.json", raw_dir)
    for bad in (raw_dir / "m.json", raw_dir / "a" / ".." / "m.json", raw_dir):
        with pytest.raises(DataValidationError):
            ensure_not_in_raw(bad, raw_dir)
    link = tmp_path / "alias"
    link.symlink_to(raw_dir, target_is_directory=True)
    with pytest.raises(DataValidationError):
        ensure_not_in_raw(link / "m.json", raw_dir)
    sibling = tmp_path / "raw2"
    sibling.mkdir()
    ensure_not_in_raw(sibling / "m.json", raw_dir)


def test_ensure_not_in_raw_case_variant(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    if not (tmp_path / "RAW").exists():
        pytest.skip("case-sensitive filesystem")
    with pytest.raises(DataValidationError):
        ensure_not_in_raw(tmp_path / "RAW" / "m.json", raw_dir)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permission bits")
def test_locked_raw_blocks_writes_but_allows_reads(raw_dir: Path, tmp_path: Path) -> None:
    csv_path = raw_dir / "sample_minutes.csv"
    try:
        lock_raw_dir(raw_dir)
        assert csv_path.stat().st_mode & 0o777 == 0o444
        assert raw_dir.stat().st_mode & 0o777 == 0o555
        with pytest.raises(PermissionError):
            (raw_dir / "new.csv").write_text("x", encoding="utf-8")
        with pytest.raises(PermissionError), csv_path.open("a", encoding="utf-8") as handle:
            handle.write("x")
        assert len(load_raw(raw_dir).frame) > 0
        manifest = build_manifest(raw_dir, created_at=T0, code_version="x")
        assert write_manifest(manifest, tmp_path / "m.json", raw_dir=raw_dir)
    finally:
        raw_dir.chmod(0o755)
        csv_path.chmod(0o644)


def test_lock_errors(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="not found"):
        lock_raw_dir(tmp_path / "nope")
    directory = tmp_path / "raw"
    directory.mkdir()
    target = tmp_path / "t.txt"
    target.write_text("x", encoding="utf-8")
    (directory / "l.csv").symlink_to(target)
    with pytest.raises(DataValidationError, match="symlink"):
        lock_raw_dir(directory)
    assert target.stat().st_mode & 0o777 != 0o444


_WRITE_PATTERNS = (
    re.compile(r"""open\([^)]*["'][wax+][b]?["']"""),
    re.compile(r"""\.open\(\s*["'][wax+]"""),
    re.compile(r"write_text|write_bytes|\.unlink\(|\.rename\(|\.replace\(|shutil|os\.remove"),
)


def test_raw_module_has_no_write_calls() -> None:
    source = Path(raw_module.__file__).read_text(encoding="utf-8")
    code = "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith(("#", '"""'))
    )
    for pattern in _WRITE_PATTERNS:
        assert pattern.search(code) is None, pattern.pattern
