"""`ms-trend data ...` commands."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from ms_trend.cli import app
from ms_trend.core.types import RAW_COLUMNS

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "raw" / "sample_minutes.csv"
HEADER = ",".join(RAW_COLUMNS)

runner = CliRunner()


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "sample_minutes.csv").write_bytes(FIXTURE.read_bytes())
    return directory


def _manifest(raw_dir: Path, out: Path, *extra: str) -> Result:
    return runner.invoke(
        app, ["data", "manifest", "--raw-dir", str(raw_dir), "--out", str(out), *extra]
    )


def _strip_volatile(path: Path) -> dict[str, object]:
    data: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    data.pop("created_at")
    data.pop("code_version")
    return data


def test_manifest_twice_identical_modulo_created_at(raw_dir: Path, tmp_path: Path) -> None:
    first, second = tmp_path / "m1.json", tmp_path / "m2.json"
    r1 = _manifest(raw_dir, first)
    r2 = _manifest(raw_dir, second)
    assert r1.exit_code == 0, r1.output
    assert r2.exit_code == 0
    assert r1.stdout.startswith("OK 1 files 20777 rows ->")
    assert _strip_volatile(first) == _strip_volatile(second)


def test_manifest_rerun_unchanged_and_verify(raw_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "m.json"
    assert _manifest(raw_dir, out).exit_code == 0
    before = out.read_bytes()
    again = _manifest(raw_dir, out)
    assert again.exit_code == 0
    assert again.stdout.strip() == "UNCHANGED"
    assert out.read_bytes() == before
    ok = runner.invoke(app, ["data", "verify", "--raw-dir", str(raw_dir), "--manifest", str(out)])
    assert ok.exit_code == 0
    assert ok.stdout.strip() == "OK"


def test_flipped_byte_fails_verify_and_manifest(raw_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "m.json"
    _manifest(raw_dir, out)
    before = out.read_bytes()
    path = raw_dir / "sample_minutes.csv"
    data = bytearray(path.read_bytes())
    data[300] ^= 0x01
    path.write_bytes(bytes(data))
    verify = runner.invoke(
        app, ["data", "verify", "--raw-dir", str(raw_dir), "--manifest", str(out)]
    )
    assert verify.exit_code == 1
    assert "sample_minutes.csv" in verify.output
    rerun = _manifest(raw_dir, out)
    assert rerun.exit_code == 1
    assert "sample_minutes.csv" in rerun.output
    assert out.read_bytes() == before


def test_critical_schema_diff_exit_2_and_allow(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    cols = [c for c in RAW_COLUMNS if c != "close"]
    (directory / "a.csv").write_text(",".join(cols) + "\n", encoding="utf-8")
    out = tmp_path / "m.json"
    result = _manifest(directory, out)
    assert result.exit_code == 2
    assert "missing critical column: close" in result.output
    assert not out.exists()
    allowed = _manifest(directory, out, "--allow-schema-diff")
    assert allowed.exit_code == 0
    assert out.exists()


def test_non_critical_diff_warns_and_writes(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    cols = [c for c in RAW_COLUMNS if c != "signal_barrier"]
    row = "1767225600000,BTC,0.5,1,2,0.5,1.5,3"
    (directory / "a.csv").write_text(",".join(cols) + f"\n{row}\n", encoding="utf-8")
    out = tmp_path / "m.json"
    result = _manifest(directory, out, "--source", "api")
    assert result.exit_code == 0
    assert "missing column: signal_barrier" in result.output
    assert json.loads(out.read_text(encoding="utf-8"))["source"] == "api"


def test_out_inside_raw_rejected(raw_dir: Path) -> None:
    result = _manifest(raw_dir, raw_dir / "m.json")
    assert result.exit_code == 1
    assert sorted(p.name for p in raw_dir.iterdir()) == ["sample_minutes.csv"]


def test_missing_raw_dir_and_manifest(tmp_path: Path) -> None:
    result = _manifest(tmp_path / "nope", tmp_path / "m.json")
    assert result.exit_code == 1
    verify = runner.invoke(
        app, ["data", "verify", "--raw-dir", str(tmp_path), "--manifest", str(tmp_path / "x.json")]
    )
    assert verify.exit_code == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permission bits")
def test_lock(raw_dir: Path) -> None:
    csv_path = raw_dir / "sample_minutes.csv"
    try:
        result = runner.invoke(app, ["data", "lock", "--raw-dir", str(raw_dir)])
        assert result.exit_code == 0
        assert csv_path.stat().st_mode & 0o777 == 0o444
    finally:
        raw_dir.chmod(0o755)
        csv_path.chmod(0o644)
    missing = runner.invoke(app, ["data", "lock", "--raw-dir", str(raw_dir / "nope")])
    assert missing.exit_code == 1
