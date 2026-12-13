"""`ms-trend labels build` command."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from ms_trend.cli import app
from ms_trend.core.config import DirectionStateLabelerConfig, load_config
from ms_trend.data.clean import build_clean
from ms_trend.data.derived_manifest import read_derived_manifest, verify_outputs
from ms_trend.labels.definition import read_label_definition

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
CONFIG = ROOT / "configs" / "labels" / "direction_state" / "1m.yaml"

LABEL_VERSION = load_config(CONFIG, DirectionStateLabelerConfig).label_version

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
            "labels",
            "build",
            "--task",
            "direction_state",
            "--tf",
            "1m",
            "--clean-dir",
            str(clean_dir),
            "--clean-manifest",
            str(clean_dir.parent / "clean.json"),
            "--out",
            str(tmp_path / "labels"),
            "--manifest-out",
            str(tmp_path / "manifests" / "labels.json"),
            "--definition-out",
            str(tmp_path / "manifests" / "label-definition.json"),
            *extra,
        ],
    )


def test_build_writes_labels_manifest_and_definition(clean_dir: Path, tmp_path: Path) -> None:
    result = _build(clean_dir, tmp_path, "--config", str(CONFIG))
    assert result.exit_code == 0, result.output
    assert "OK 3 symbols" in result.output
    assert "BUY_HOLD" in result.output
    assert "(written)" in result.output
    out = tmp_path / "labels" / "direction_state" / "1m" / LABEL_VERSION
    assert sorted(p.name for p in out.glob("*.parquet")) == [
        "BTCUSDT.parquet",
        "ETHUSDT.parquet",
        "SOLUSDT.parquet",
    ]
    manifest = read_derived_manifest(tmp_path / "manifests" / "labels.json")
    verify_outputs(manifest, out)
    definition = read_label_definition(
        tmp_path / "manifests" / "label-definition.json", "direction_state", "1m"
    )
    assert definition.signal_barrier_used is False
    assert definition.params_hash == manifest.params["params_hash"]
    again = _build(clean_dir, tmp_path, "--config", str(CONFIG))
    assert again.exit_code == 0
    assert "(unchanged)" in again.output


def test_defaults_in_cwd_and_warning_without_clean_manifest(
    clean_dir: Path, tmp_path: Path
) -> None:
    result = runner.invoke(
        app,
        [
            "labels",
            "build",
            "--clean-dir",
            str(clean_dir),
            "--out",
            str(tmp_path / "labels"),
            "--manifest-out",
            str(tmp_path / "m.json"),
            "--definition-out",
            str(tmp_path / "d.json"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "warning: no --clean-manifest given" in result.output
    assert "warning: configs/labels/direction_state/1m.yaml not found" in result.output
    data = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert data["details"]["clean_manifest_verified"] is False


def test_manifest_path_defaults_to_version_name(clean_dir: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "labels",
            "build",
            "--clean-dir",
            str(clean_dir),
            "--clean-manifest",
            str(clean_dir.parent / "clean.json"),
            "--out",
            str(tmp_path / "labels"),
            "--definition-out",
            str(tmp_path / "d.json"),
            "--config",
            str(CONFIG),
        ],
    )
    assert result.exit_code == 0, result.output
    assert Path(f"manifests/derived/labels-direction_state-1m-{LABEL_VERSION}.json").is_file()


def test_errors_exit_1_and_unknown_task_or_tf_is_a_usage_error(
    clean_dir: Path, tmp_path: Path
) -> None:
    missing = _build(tmp_path / "missing", tmp_path, "--config", str(CONFIG))
    assert missing.exit_code == 1
    assert "not found" in missing.output
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("kind: direction_state\nhorizon: 0\n", encoding="utf-8")
    invalid = _build(clean_dir, tmp_path, "--config", str(bad_config))
    assert invalid.exit_code == 1
    assert runner.invoke(app, ["labels", "build", "--tf", "5m"]).exit_code == 2
    assert runner.invoke(app, ["labels", "build", "--task", "turn_detection"]).exit_code == 2


def test_custom_clean_dir_does_not_pick_up_the_default_manifest(
    clean_dir: Path, tmp_path: Path
) -> None:
    Path("manifests/derived").mkdir(parents=True)
    Path("manifests/derived/clean-v1.json").write_text("{}", encoding="utf-8")  # would not verify
    result = runner.invoke(
        app,
        [
            "labels",
            "build",
            "--clean-dir",
            str(clean_dir),
            "--out",
            str(tmp_path / "labels"),
            "--manifest-out",
            str(tmp_path / "m.json"),
            "--definition-out",
            str(tmp_path / "d.json"),
            "--config",
            str(CONFIG),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "no --clean-manifest given" in result.output


def test_default_clean_dir_warns_when_its_manifest_is_missing(
    clean_dir: Path, tmp_path: Path
) -> None:
    shutil.copytree(clean_dir, Path("data/interim/clean/v1"))
    result = runner.invoke(
        app,
        [
            "labels",
            "build",
            "--out",
            str(tmp_path / "labels"),
            "--manifest-out",
            str(tmp_path / "m.json"),
            "--definition-out",
            str(tmp_path / "d.json"),
            "--config",
            str(CONFIG),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "warning: manifest manifests/derived/clean-v1.json not found" in result.output
    Path("manifests/derived").mkdir(parents=True)
    shutil.copy(clean_dir.parent / "clean.json", "manifests/derived/clean-v1.json")
    verified = runner.invoke(
        app,
        [
            "labels",
            "build",
            "--out",
            str(tmp_path / "labels"),
            "--manifest-out",
            str(tmp_path / "m2.json"),
            "--definition-out",
            str(tmp_path / "d.json"),
            "--config",
            str(CONFIG),
        ],
    )
    assert verified.exit_code == 0, verified.output
    assert "warning" not in verified.output
    data = json.loads((tmp_path / "m2.json").read_text(encoding="utf-8"))
    assert data["details"]["clean_manifest_verified"] is True
