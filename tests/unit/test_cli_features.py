"""`ms-trend features` commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from ms_trend.cli import app
from ms_trend.data.clean import build_clean
from ms_trend.data.derived_manifest import read_derived_manifest, verify_outputs
from ms_trend.features.schema import build_feature_schema, read_feature_schema

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
CONFIG = ROOT / "configs" / "features" / "window_v1.yaml"

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)


@pytest.fixture
def clean_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "sample_minutes.csv").write_bytes(FIXTURE.read_bytes())
    build_clean(
        raw, out_dir=tmp_path / "clean" / "v1", manifest_out=tmp_path / "clean" / "clean.json"
    )
    return tmp_path / "clean" / "v1"


def _build(clean_dir: Path, tmp_path: Path, *extra: str) -> Result:
    return runner.invoke(
        app,
        [
            "features",
            "build",
            "--tf",
            "1m",
            "--config",
            str(CONFIG),
            "--clean-dir",
            str(clean_dir),
            "--clean-manifest",
            str(clean_dir.parent / "clean.json"),
            "--out",
            str(tmp_path / "features"),
            "--manifest-out",
            str(tmp_path / "manifests" / "features.json"),
            "--schema-out",
            str(tmp_path / "manifests" / "feature-schema.json"),
            *extra,
        ],
    )


def test_build_writes_matrix_manifest_and_schema(clean_dir: Path, tmp_path: Path) -> None:
    result = _build(clean_dir, tmp_path)
    assert result.exit_code == 0, result.output
    assert "OK 3 symbols" in result.output
    assert "56 features" in result.output
    assert "(written)" in result.output
    out = tmp_path / "features" / "1m" / "v1"
    assert sorted(p.name for p in out.glob("*.parquet")) == [
        "BTCUSDT.parquet",
        "ETHUSDT.parquet",
        "SOLUSDT.parquet",
    ]
    manifest = read_derived_manifest(tmp_path / "manifests" / "features.json")
    verify_outputs(manifest, out)
    schema = read_feature_schema(tmp_path / "manifests" / "feature-schema.json")
    assert schema == build_feature_schema()
    assert manifest.params["schema_hash"] == schema["schema_hash"]
    assert result.output.count("unchanged") == 0
    again = _build(clean_dir, tmp_path, "--chunk-size", "500")
    assert again.exit_code == 0, again.output
    assert "(unchanged)" in again.output


def test_symbol_option_restricts_the_build(clean_dir: Path, tmp_path: Path) -> None:
    result = _build(clean_dir, tmp_path, "--symbol", "ETHUSDT")
    assert result.exit_code == 0, result.output
    assert "OK 1 symbols" in result.output
    out = tmp_path / "features" / "1m" / "v1"
    assert [p.name for p in out.glob("*.parquet")] == ["ETHUSDT.parquet"]


def test_defaults_in_cwd_and_warning_without_clean_manifest(
    clean_dir: Path, tmp_path: Path
) -> None:
    result = runner.invoke(
        app,
        [
            "features",
            "build",
            "--config",
            str(CONFIG),
            "--clean-dir",
            str(clean_dir),
            "--out",
            str(tmp_path / "features"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "warning: no --clean-manifest given" in result.output
    data = json.loads(Path("manifests/derived/features-1m-v1.json").read_text(encoding="utf-8"))
    assert data["details"]["clean_manifest_verified"] is False
    assert Path("manifests/feature-schema.json").is_file()


def test_errors_exit_1(clean_dir: Path, tmp_path: Path) -> None:
    missing = runner.invoke(
        app,
        ["features", "build", "--config", str(CONFIG), "--clean-dir", str(tmp_path / "nope")],
    )
    assert missing.exit_code == 1
    assert "clean directory not found" in missing.output
    tiny = tmp_path / "tiny.yaml"
    tiny.write_text("groups: [rd_value]\nwindow_length: 2\n", encoding="utf-8")
    bad = runner.invoke(
        app,
        ["features", "build", "--config", str(tiny), "--clean-dir", str(clean_dir)],
    )
    assert bad.exit_code == 1
    assert "window_length" in bad.output
    unknown = _build(clean_dir, tmp_path, "--symbol", "NOPE")
    assert unknown.exit_code == 1
    assert "no valid windows" in unknown.output
    assert runner.invoke(app, ["features", "build", "--tf", "5m"]).exit_code == 2
    assert runner.invoke(app, ["features", "build", "--chunk-size", "0"]).exit_code == 2


def test_schema_command_writes_the_committed_schema(tmp_path: Path) -> None:
    out = tmp_path / "schema.json"
    model_features = ROOT / "configs" / "features" / "window_v1_rdlag5.yaml"
    result = runner.invoke(
        app, ["features", "schema", "--config", str(model_features), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "56 features" in result.output
    assert out.read_text(encoding="utf-8") == (
        ROOT / "manifests" / "feature-schema.json"
    ).read_text(encoding="utf-8")
    again = runner.invoke(
        app, ["features", "schema", "--config", str(model_features), "--out", str(out)]
    )
    assert "(unchanged)" in again.output
    tiny = tmp_path / "tiny.yaml"
    tiny.write_text("groups: [rd_value]\nwindow_length: 2\n", encoding="utf-8")
    bad = runner.invoke(app, ["features", "schema", "--config", str(tiny), "--out", str(out)])
    assert bad.exit_code == 1
