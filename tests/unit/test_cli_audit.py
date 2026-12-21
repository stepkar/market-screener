"""Команда `ms-trend data audit`."""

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


@pytest.fixture
def outputs(tmp_path: Path) -> dict[str, Path]:
    return {
        "json": tmp_path / "out" / "audit.json",
        "report": tmp_path / "out" / "report.md",
        "figures": tmp_path / "out" / "figs",
    }


def _audit(raw_dir: Path, outputs: dict[str, Path], *extra: str) -> Result:
    return runner.invoke(
        app,
        [
            "data",
            "audit",
            "--raw-dir",
            str(raw_dir),
            "--out-json",
            str(outputs["json"]),
            "--report",
            str(outputs["report"]),
            "--figures-dir",
            str(outputs["figures"]),
            *extra,
        ],
    )


def test_one_command_writes_both_files(
    raw_dir: Path, outputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # здесь нет дефолтного манифеста
    result = _audit(raw_dir, outputs, "--no-figures")
    assert result.exit_code == 0, result.output
    assert f"OK 3 symbols 20777 rows -> {outputs['json']}, {outputs['report']}" in result.output
    data = json.loads(outputs["json"].read_text(encoding="utf-8"))
    assert data["audit_version"] == 1
    assert data["inputs"]["manifest_verified"] is False
    report = outputs["report"].read_text(encoding="utf-8")
    assert report.startswith("# Data audit")
    assert "Figures: not generated" in report
    assert not outputs["figures"].exists()


def test_figures_are_written_and_linked(raw_dir: Path, outputs: dict[str, Path]) -> None:
    pytest.importorskip("matplotlib")
    result = _audit(raw_dir, outputs)
    assert result.exit_code == 0, result.output
    assert (outputs["figures"] / "rd_value.png").is_file()
    assert "![rd_value distribution](figs/rd_value.png)" in outputs["report"].read_text(
        encoding="utf-8"
    )


def test_rerun_keeps_analyst_text(raw_dir: Path, outputs: dict[str, Path]) -> None:
    assert _audit(raw_dir, outputs, "--no-figures").exit_code == 0
    report = outputs["report"]
    report.write_text(
        report.read_text(encoding="utf-8").replace(
            "<!-- ANALYST:begin gaps -->\n_TODO analyst_", "<!-- ANALYST:begin gaps -->\nMine."
        ),
        encoding="utf-8",
    )
    assert _audit(raw_dir, outputs, "--no-figures").exit_code == 0
    assert "<!-- ANALYST:begin gaps -->\nMine.\n" in report.read_text(encoding="utf-8")


def test_critical_schema_exit_2_and_nothing_written(
    tmp_path: Path, outputs: dict[str, Path]
) -> None:
    directory = tmp_path / "bad"
    directory.mkdir()
    (directory / "a.csv").write_text(f"{HEADER}\nabc,AAA,1,1,1,1,1,1,0\n", encoding="utf-8")
    result = _audit(directory, outputs, "--no-figures")
    assert result.exit_code == 2
    assert "non-numeric values in timestamp" in result.output
    assert not outputs["json"].exists()
    assert not outputs["report"].exists()
    assert not outputs["json"].parent.exists()


def test_allow_schema_diff_writes_anyway(tmp_path: Path, outputs: dict[str, Path]) -> None:
    directory = tmp_path / "bad"
    directory.mkdir()
    (directory / "a.csv").write_text(f"{HEADER}\nabc,AAA,1,1,1,1,1,1,0\n", encoding="utf-8")
    result = _audit(directory, outputs, "--no-figures", "--allow-schema-diff")
    assert result.exit_code == 0, result.output
    assert "non-numeric values in timestamp" in result.output
    assert json.loads(outputs["json"].read_text(encoding="utf-8"))["schema"]["critical"] is True
    assert outputs["report"].is_file()


def test_changed_raw_vs_manifest_exit_1(
    raw_dir: Path, outputs: dict[str, Path], tmp_path: Path
) -> None:
    manifest = tmp_path / "m.json"
    made = runner.invoke(
        app, ["data", "manifest", "--raw-dir", str(raw_dir), "--out", str(manifest)]
    )
    assert made.exit_code == 0, made.output
    ok = _audit(raw_dir, outputs, "--no-figures", "--manifest", str(manifest))
    assert ok.exit_code == 0, ok.output
    assert json.loads(outputs["json"].read_text(encoding="utf-8"))["inputs"]["manifest_verified"]
    outputs["json"].unlink()
    outputs["report"].unlink()
    with (raw_dir / "sample_minutes.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    bad = _audit(raw_dir, outputs, "--no-figures", "--manifest", str(manifest))
    assert bad.exit_code == 1
    assert "raw data changed" in bad.output
    assert not outputs["json"].exists()
    assert not outputs["report"].exists()


def test_explicit_missing_manifest_exit_1(
    raw_dir: Path, outputs: dict[str, Path], tmp_path: Path
) -> None:
    result = _audit(raw_dir, outputs, "--no-figures", "--manifest", str(tmp_path / "nope.json"))
    assert result.exit_code == 1
    assert "manifest not found" in result.output
    assert not outputs["json"].exists()


def test_missing_default_manifest_warns_and_continues(
    raw_dir: Path, outputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = _audit(raw_dir, outputs, "--no-figures")
    assert result.exit_code == 0, result.output
    assert "warning: manifest manifests/dataset-manifest.json not found" in result.output
    assert (
        json.loads(outputs["json"].read_text(encoding="utf-8"))["inputs"]["manifest_path"] is None
    )


def test_default_manifest_is_used_when_present(
    raw_dir: Path, outputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    made = runner.invoke(
        app,
        ["data", "manifest", "--raw-dir", str(raw_dir), "--out", "manifests/dataset-manifest.json"],
    )
    assert made.exit_code == 0, made.output
    result = _audit(raw_dir, outputs, "--no-figures")
    assert result.exit_code == 0, result.output
    assert "warning" not in result.output
    inputs = json.loads(outputs["json"].read_text(encoding="utf-8"))["inputs"]
    assert inputs["manifest_verified"] is True
    assert inputs["manifest_path"] == "manifests/dataset-manifest.json"


@pytest.mark.parametrize("target", ["json", "report", "figures"])
def test_output_inside_raw_dir_is_rejected(
    raw_dir: Path, outputs: dict[str, Path], target: str
) -> None:
    outputs[target] = raw_dir / "nested" / "x"
    result = _audit(raw_dir, outputs, "--no-figures")
    assert result.exit_code == 1
    assert "raw data directory" in result.output
    assert [p.name for p in raw_dir.iterdir()] == ["sample_minutes.csv"]


def test_raw_files_unchanged(raw_dir: Path, outputs: dict[str, Path], tmp_path: Path) -> None:
    target = raw_dir / "sample_minutes.csv"
    os.chmod(target, 0o444)  # noqa: PTH101
    before = (target.read_bytes(), target.stat().st_mtime_ns, target.stat().st_mode)
    result = _audit(
        raw_dir, outputs, "--no-figures", "--manifest", str(_manifest(raw_dir, tmp_path))
    )
    assert result.exit_code == 0, result.output
    assert (target.read_bytes(), target.stat().st_mtime_ns, target.stat().st_mode) == before
    assert [p.name for p in raw_dir.iterdir()] == ["sample_minutes.csv"]


def _manifest(raw_dir: Path, tmp_path: Path) -> Path:
    path = tmp_path / "manifest.json"
    assert (
        runner.invoke(
            app, ["data", "manifest", "--raw-dir", str(raw_dir), "--out", str(path)]
        ).exit_code
        == 0
    )
    return path


def test_missing_raw_dir_exit_1(outputs: dict[str, Path], tmp_path: Path) -> None:
    result = _audit(tmp_path / "absent", outputs, "--no-figures")
    assert result.exit_code == 1


def test_two_runs_identical_modulo_created_at(
    raw_dir: Path, outputs: dict[str, Path], tmp_path: Path
) -> None:
    assert _audit(raw_dir, outputs, "--no-figures").exit_code == 0
    first = json.loads(outputs["json"].read_text(encoding="utf-8"))
    first_report = outputs["report"].read_text(encoding="utf-8")
    assert _audit(raw_dir, outputs, "--no-figures").exit_code == 0
    second = json.loads(outputs["json"].read_text(encoding="utf-8"))
    for doc in (first, second):
        del doc["created_at"]
    assert first == second
    second_report = outputs["report"].read_text(encoding="utf-8")
    assert [line for line in first_report.splitlines() if "created" not in line] == [
        line for line in second_report.splitlines() if "created" not in line
    ]
