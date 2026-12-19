"""Smoke tests for the package and CLI."""

from __future__ import annotations

from typer.testing import CliRunner

import ms_trend
from ms_trend.cli import app

runner = CliRunner()


def test_version_is_non_empty_string() -> None:
    assert isinstance(ms_trend.__version__, str)
    assert ms_trend.__version__


def test_cli_version_prints_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert ms_trend.__version__ in result.stdout
