"""CLI: ``ms-trend serve`` и часть OpenAPI команд ``contracts export|check``."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.models.dummy import make_dummy_artifact
from ms_trend.models.registry import Registry
from ms_trend.service.app import export_openapi_text
from ms_trend.transport.recorder import iter_records

runner = CliRunner()
ROOT = Path(__file__).resolve().parents[2]
CONTOUR = ROOT / "fixtures" / "streams" / "contour.jsonl"
READY = ROOT / "fixtures" / "streams" / "ready_sequence.jsonl"


@pytest.fixture
def serve_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    artifacts = tmp_path / "artifacts"
    path = make_dummy_artifact(artifacts, created_at=dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC))
    Registry(artifacts).activate("direction_state/1m", path.name)
    for name in (
        "MS_SOURCE",
        "MS_SOURCE_URL",
        "MS_SOURCE_TOKEN",
        "MS_PUBLISHER_URL",
        "MS_RETRY_MAX_ATTEMPTS",
        "MS_SOURCE_RECORD_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MS_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("MS_STATE_DB", str(tmp_path / "state" / "ms.sqlite"))
    monkeypatch.setenv("MS_ALLOWED_SYMBOLS", "BTCUSDT,ETHUSDT")
    monkeypatch.setenv("MS_MODE", "dry_run")
    monkeypatch.setenv("MS_PUBLISHER", "http")  # в dry_run запись всё равно идёт в файл
    monkeypatch.setenv("MS_PUBLISHER_URL", "https://receiver.invalid/never")
    return tmp_path


def test_serve_fixture_once_prints_summary_and_writes_file(serve_env: Path) -> None:
    result = runner.invoke(
        app, ["serve", "--source", "fixture", "--stream", str(CONTOUR), "--once"]
    )
    assert result.exit_code == 0, result.output
    assert "processed=9 items=12 published=11 duplicates=1 no_signal=8 pending=0" in result.output
    out = serve_env / "state" / "dry_run_results.jsonl"
    statuses = [json.loads(line)["status"] for line in out.read_text("utf-8").splitlines()]
    assert statuses.count("OK") == 3


def test_serve_default_stream_and_source_from_env(
    serve_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("MS_SOURCE", "fixture")
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 0, result.output
    assert "processed=9" in result.output


def test_serve_ready_sequence(serve_env: Path) -> None:
    result = runner.invoke(app, ["serve", "--stream", str(READY)])
    assert result.exit_code == 0, result.output
    assert "published=10" in result.output


def test_serve_api_source_unreachable_api_skips_the_poll(
    serve_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MS_SOURCE_URL", "http://127.0.0.1:9/windows")
    monkeypatch.setenv("MS_SOURCE_TOKEN", "tok")
    monkeypatch.setenv("MS_SOURCE_RECORD_DIR", str(serve_env / "raw"))
    monkeypatch.setenv("MS_RETRY_MAX_ATTEMPTS", "1")
    result = runner.invoke(app, ["serve", "--source", "api"])
    assert result.exit_code == 0, result.output
    assert "processed=0" in result.output
    (record,) = list(iter_records(serve_env / "raw"))
    assert (record["body"], record["error"]) == (None, "retries_exhausted")


def test_serve_api_source_without_credentials(
    serve_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MS_SOURCE_URL", "https://ds.example/api")
    result = runner.invoke(app, ["serve", "--source", "api"])
    assert result.exit_code == 1
    assert "source_token" in result.output


def test_serve_api_source_without_url(serve_env: Path) -> None:
    result = runner.invoke(app, ["serve", "--source", "api"])
    assert result.exit_code == 1
    assert "source_url" in result.output


def test_serve_missing_stream_and_missing_model(
    serve_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = runner.invoke(app, ["serve", "--stream", str(serve_env / "none.jsonl")])
    assert missing.exit_code == 1
    assert "stream file not found" in missing.output
    monkeypatch.setenv("MS_ARTIFACTS_DIR", str(serve_env / "empty"))
    nomodel = runner.invoke(app, ["serve", "--stream", str(CONTOUR)])
    assert nomodel.exit_code == 1
    assert "no usable model" in nomodel.output


def test_serve_invalid_settings(serve_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MS_MODE", "production")
    result = runner.invoke(app, ["serve", "--stream", str(CONTOUR)])
    assert result.exit_code == 1


def test_contracts_export_writes_openapi_and_check_passes(tmp_path: Path) -> None:
    exported = runner.invoke(app, ["contracts", "export", "--out", str(tmp_path)])
    assert exported.exit_code == 0
    assert (tmp_path / "openapi.json").read_text(encoding="utf-8") == export_openapi_text()
    checked = runner.invoke(app, ["contracts", "check", "--dir", str(tmp_path)])
    assert checked.exit_code == 0


def test_contracts_check_fails_on_drifted_or_missing_openapi(tmp_path: Path) -> None:
    runner.invoke(app, ["contracts", "export", "--out", str(tmp_path)])
    target = tmp_path / "openapi.json"
    target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")
    drifted = runner.invoke(app, ["contracts", "check", "--dir", str(tmp_path)])
    assert drifted.exit_code == 1
    assert "openapi.json" in drifted.output
    assert "schema.json" not in drifted.output
    target.unlink()
    missing = runner.invoke(app, ["contracts", "check", "--dir", str(tmp_path)])
    assert missing.exit_code == 1
    assert "openapi.json" in missing.output


def test_committed_contracts_are_current() -> None:
    result = runner.invoke(app, ["contracts", "check", "--dir", str(ROOT / "contracts")])
    assert result.exit_code == 0, result.output
