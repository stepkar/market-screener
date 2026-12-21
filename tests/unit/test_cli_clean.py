"""Команда `ms-trend data clean`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from ms_trend.cli import app
from ms_trend.core.types import RAW_COLUMNS
from ms_trend.data.clean import read_clean
from ms_trend.data.derived_manifest import read_derived_manifest

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "raw" / "sample_minutes.csv"
HEADER = ",".join(RAW_COLUMNS)

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Относительные пути по умолчанию (манифест, выводы) не должны затрагивать репозиторий."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "sample_minutes.csv").write_bytes(FIXTURE.read_bytes())
    return directory


def _clean(raw_dir: Path, tmp_path: Path, *extra: str) -> Result:
    return runner.invoke(
        app,
        [
            "data",
            "clean",
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(tmp_path / "out" / "v1"),
            "--derived-manifest",
            str(tmp_path / "out" / "clean-v1.json"),
            *extra,
        ],
    )


def test_clean_writes_dataset_and_manifest(raw_dir: Path, tmp_path: Path) -> None:
    result = _clean(raw_dir, tmp_path)
    assert result.exit_code == 0, result.output
    assert "OK 3 symbols 20756 rows kept, 21 excluded" in result.output
    assert "(written)" in result.output
    assert "warning: manifest manifests/dataset-manifest.json not found" in result.output
    manifest = read_derived_manifest(tmp_path / "out" / "clean-v1.json")
    assert manifest.details["dataset_manifest_verified"] is False
    assert sorted(read_clean(tmp_path / "out" / "v1")) == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    again = _clean(raw_dir, tmp_path)
    assert again.exit_code == 0
    assert "(unchanged)" in again.output


def test_clean_verifies_default_dataset_manifest(raw_dir: Path, tmp_path: Path) -> None:
    made = runner.invoke(app, ["data", "manifest", "--raw-dir", str(raw_dir)])
    assert made.exit_code == 0, made.output
    assert _clean(raw_dir, tmp_path).exit_code == 0
    manifest = json.loads((tmp_path / "out" / "clean-v1.json").read_text(encoding="utf-8"))
    assert manifest["details"]["dataset_manifest_verified"] is True
    with (raw_dir / "sample_minutes.csv").open("a", encoding="utf-8") as handle:
        handle.write("1767225600000,BTCUSDT,0,1,1,1,1,1,0\n")
    result = _clean(raw_dir, tmp_path / "again")
    assert result.exit_code == 1
    assert "raw data changed" in result.output


def test_options_reach_the_config(raw_dir: Path, tmp_path: Path) -> None:
    result = _clean(raw_dir, tmp_path, "--stale-min-run", "25", "--outlier-k", "3")
    assert result.exit_code == 0, result.output
    params = read_derived_manifest(tmp_path / "out" / "clean-v1.json").params
    assert (params["stale_min_run"], params["outlier_k"]) == (25, 3.0)
    bars = read_clean(tmp_path / "out" / "v1")
    assert not any(frame["stale_run"].any() for frame in bars.values())  # в фикстурах серии по 20
    assert runner.invoke(app, ["data", "clean", "--stale-min-run", "2"]).exit_code != 0


def test_critical_schema_exits_2_unless_allowed(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "a.csv").write_text(
        HEADER + "\nnot-a-timestamp,AAA,1,1,1,1,1,1,0\n", encoding="utf-8"
    )
    result = _clean(directory, tmp_path)
    assert result.exit_code == 2
    assert "timestamp" in result.output
    assert not (tmp_path / "out").exists()
    allowed = _clean(directory, tmp_path, "--allow-schema-diff")
    assert allowed.exit_code == 1  # ни в одной строке нет timestamp
    assert "no usable rows" in allowed.output


def test_errors_exit_1(tmp_path: Path) -> None:
    result = _clean(tmp_path / "missing", tmp_path)
    assert result.exit_code == 1
    assert "raw directory not found" in result.output
