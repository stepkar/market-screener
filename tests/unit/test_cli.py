"""Tests for the ms-trend CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.service.app import export_openapi_text
from ms_trend.service.contract import export_json_schemas

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0


def test_contracts_export_then_check(tmp_path: Path) -> None:
    out = tmp_path / "c"
    exported = runner.invoke(app, ["contracts", "export", "--out", str(out)])
    assert exported.exit_code == 0
    assert {p.name for p in out.iterdir()} == {*export_json_schemas(), "openapi.json"}
    assert (out / "openapi.json").read_text(encoding="utf-8") == export_openapi_text()
    checked = runner.invoke(app, ["contracts", "check", "--dir", str(out)])
    assert checked.exit_code == 0


def test_contracts_check_detects_modified_file(tmp_path: Path) -> None:
    runner.invoke(app, ["contracts", "export", "--out", str(tmp_path)])
    target = tmp_path / "ms-result.v1.schema.json"
    target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")
    result = runner.invoke(app, ["contracts", "check", "--dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "ms-result.v1.schema.json" in result.output
    assert "ds-window-envelope" not in result.output


def test_contracts_check_detects_missing_file(tmp_path: Path) -> None:
    result = runner.invoke(app, ["contracts", "check", "--dir", str(tmp_path / "none")])
    assert result.exit_code == 1
    assert "make contracts" in result.output
