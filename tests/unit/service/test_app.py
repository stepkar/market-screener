"""HTTP-приложение: эндпоинты, readiness, идемпотентные POST, JSON-логи, снапшот OpenAPI."""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ms_trend import __version__
from ms_trend.core.config import ServiceSettings
from ms_trend.core.types import ReasonCode, ResultStatus
from ms_trend.models.dummy import make_dummy_artifact
from ms_trend.models.registry import Registry
from ms_trend.service.app import MAX_BODY_BYTES, _safe_symbol, create_app, export_openapi_text
from ms_trend.service.clock import FixedClock, ms_to_datetime
from ms_trend.service.contract import MsResult
from ms_trend.service.logging_json import JsonFormatter
from ms_trend.service.metrics import ServiceMetrics
from ms_trend.service.pipeline import Pipeline
from ms_trend.service.state import StateStore

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "fixtures" / "windows"
_NOW = re.search(r"now=(\d+)", (FIXTURES / "EXPECTED.md").read_text(encoding="utf-8"))
assert _NOW is not None
NOW_MS = int(_NOW.group(1))
KEY = "direction_state/1m"
SOURCE_MARK = "SOURCE_TOKEN_ZZZ_91f3c"
PUBLISHER_MARK = "PUBLISHER_TOKEN_QQQ_91f3c"
WINDOW_MARK = "60568.26"


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / f"{name}.json").read_bytes()


def _activate(root: Path) -> str:
    path = make_dummy_artifact(root, created_at=dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC))
    Registry(root).activate(KEY, path.name)
    return path.name


def _settings(
    tmp_path: Path,
    artifacts: Path,
    *,
    tokens: tuple[str | None, str | None] = (None, None),
    latency_budget_ms: float = 100.0,
    enabled_tasks: tuple[str, ...] = ("direction_state:1m",),
) -> ServiceSettings:
    source_token, publisher_token = tokens
    return ServiceSettings(
        artifacts_dir=artifacts,
        state_db=tmp_path / "state" / "ms.sqlite",
        enabled_tasks=enabled_tasks,
        allowed_symbols=("BTCUSDT", "ETHUSDT"),
        max_staleness_s=900.0,
        log_format="json",
        log_level="INFO",
        latency_budget_ms=latency_budget_ms,
        source_token=None if source_token is None else SecretStr(source_token),
        publisher_token=None if publisher_token is None else SecretStr(publisher_token),
    )


def _clock() -> FixedClock:
    return FixedClock(ms_to_datetime(NOW_MS))


def _two_items() -> bytes:
    ready: Any = json.loads(fixture_bytes("ready"))
    warmup: Any = json.loads(fixture_bytes("warmup"))
    ready["items"] = [ready["items"][0], warmup["items"][0]]
    encoded: bytes = json.dumps(ready).encode()
    return encoded


def _obj(response: Any) -> dict[str, Any]:
    payload: Any = response.json()
    assert isinstance(payload, dict)
    return payload


def _list(response: Any) -> list[Any]:
    payload: Any = response.json()
    assert isinstance(payload, list)
    return payload


@dataclass
class Running:
    client: TestClient
    version: str
    artifacts: Path


@pytest.fixture
def running(tmp_path: Path) -> Iterator[Running]:
    artifacts = tmp_path / "artifacts"
    version = _activate(artifacts)
    app = create_app(_settings(tmp_path, artifacts), clock=_clock())
    with TestClient(app) as client:
        yield Running(client, version, artifacts)


@pytest.fixture
def bare(tmp_path: Path) -> Iterator[TestClient]:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    app = create_app(_settings(tmp_path, artifacts), clock=_clock())
    with TestClient(app) as client:
        yield client


def test_health_ready_models_metrics_and_window(running: Running) -> None:
    client = running.client
    health = _obj(client.get("/health"))
    assert client.get("/health").status_code == 200
    assert health == {"status": "ok", "version": __version__}

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert _obj(ready) == {"ready": True, "reasons": []}

    models = _list(client.get("/v1/models"))
    assert len(models) == 1
    model = models[0]
    assert model["task"] == "direction_state"
    assert model["timeframe"] == "1m"
    assert model["version"] == running.version
    assert model["feature_schema_hash"] == model["manifest"]["feature_schema"]["hash"]
    assert model["manifest"]["model_name"] == "dummy-direction"
    blob = json.dumps(models)
    assert str(running.artifacts) not in blob
    assert "path" not in model

    posted = client.post("/v1/windows", content=fixture_bytes("ready"))
    assert posted.status_code == 200
    body = _obj(posted)
    assert body["envelope_reason"] is None
    assert len(body["results"]) == 1
    assert len(body["items"]) == 1
    result = MsResult.model_validate(body["results"][0])
    assert result.status is ResultStatus.OK
    assert result.reason is None
    assert result.symbol == "BTCUSDT"
    assert result.model is not None
    assert result.model.version == running.version
    assert body["items"][0]["duplicate"] is False
    assert body["items"][0]["processing_id"] == result.processing_id

    text = client.get("/metrics").text
    assert 'ms_windows_total{status="OK",reason=""} 1' in text
    assert "ms_duplicates_total 0" in text
    assert "ms_published_total 1" in text
    assert "ms_service_faults_total 0" in text
    assert "ms_window_latency_ms_sum " in text
    assert "ms_window_latency_ms_count 1" in text
    assert 'ms_window_latency_ms_bucket{le="5"}' in text
    assert 'ms_window_latency_ms_bucket{le="10"}' in text
    assert 'ms_window_latency_ms_bucket{le="25"}' in text
    assert 'ms_window_latency_ms_bucket{le="50"}' in text
    assert 'ms_window_latency_ms_bucket{le="100"}' in text
    assert 'ms_window_latency_ms_bucket{le="250"}' in text
    assert 'ms_window_latency_ms_bucket{le="500"}' in text
    assert 'ms_window_latency_ms_bucket{le="+Inf"}' in text
    assert "ms_latency_budget_exceeded_total 0" in text
    assert "ms_models_loaded 1" in text
    assert str(running.artifacts) not in text


def test_starts_without_models(bare: TestClient) -> None:
    assert _obj(bare.get("/health"))["status"] == "ok"
    ready = bare.get("/ready")
    assert ready.status_code == 503
    assert _obj(ready) == {
        "ready": False,
        "reasons": ["model_unavailable:direction_state/1m"],
    }
    assert _list(bare.get("/v1/models")) == []
    posted = bare.post("/v1/windows", content=fixture_bytes("ready"))
    assert posted.status_code == 200
    body = _obj(posted)
    assert body["envelope_reason"] is None
    result = MsResult.model_validate(body["results"][0])
    assert result.status is ResultStatus.NO_SIGNAL
    assert result.reason is ReasonCode.MODEL_UNAVAILABLE


def test_ready_lists_each_missing_task(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    settings = _settings(
        tmp_path,
        artifacts,
        enabled_tasks=("direction_state:1m", "turn_detection:1m"),
    )
    app = create_app(settings, clock=_clock())
    with TestClient(app) as client:
        ready = client.get("/ready")
    assert ready.status_code == 503
    assert _obj(ready)["reasons"] == [
        "model_unavailable:direction_state/1m",
        "model_unavailable:turn_detection/1m",
    ]


def test_multi_item_preserves_order(running: Running) -> None:
    body = _obj(running.client.post("/v1/windows", content=_two_items()))
    assert body["envelope_reason"] is None
    assert [row["status"] for row in body["results"]] == ["OK", "NO_SIGNAL"]
    assert [row["symbol"] for row in body["results"]] == ["BTCUSDT", "BTCUSDT"]
    assert body["results"][1]["reason"] == "WARMUP"
    assert [item["reason"] for item in body["items"]] == [None, "WARMUP"]
    assert [item["duplicate"] for item in body["items"]] == [False, False]


def test_duplicate_post_keeps_processing_id(running: Running) -> None:
    first = _obj(running.client.post("/v1/windows", content=fixture_bytes("duplicate_a")))
    second = _obj(running.client.post("/v1/windows", content=fixture_bytes("duplicate_b")))
    assert first["items"][0]["duplicate"] is False
    assert second["items"][0]["duplicate"] is True
    assert second["items"][0]["reason"] == "DUPLICATE"
    assert first["items"][0]["processing_id"] == second["items"][0]["processing_id"]
    assert first["results"][0]["processing_id"] == second["results"][0]["processing_id"]
    assert second["results"][0]["status"] == "OK"
    text = running.client.get("/metrics").text
    assert "ms_duplicates_total 1" in text
    assert "ms_published_total 1" in text


def test_malformed_empty_and_oversize_are_not_5xx(running: Running) -> None:
    malformed = running.client.post("/v1/windows", content=b"{")
    assert malformed.status_code == 200
    assert _obj(malformed)["envelope_reason"] == "SCHEMA_ERROR"
    assert _obj(malformed)["results"] == []
    empty = running.client.post("/v1/windows", content=b"")
    assert empty.status_code == 200
    assert _obj(empty)["envelope_reason"] == "SCHEMA_ERROR"
    assert _obj(empty)["results"] == []
    exact = running.client.post("/v1/windows", content=b"x" * MAX_BODY_BYTES)
    assert exact.status_code == 200
    assert _obj(exact)["envelope_reason"] == "SCHEMA_ERROR"
    over = running.client.post("/v1/windows", content=b"x" * (MAX_BODY_BYTES + 1))
    assert over.status_code == 413
    assert over.status_code < 500


def test_publish_hook_once_and_hook_errors_stay_200(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    artifacts = tmp_path / "artifacts"
    _activate(artifacts)
    seen: list[str] = []

    def hook(result: MsResult) -> None:
        seen.append(result.processing_id)

    app = create_app(_settings(tmp_path, artifacts), clock=_clock(), publish_hook=hook)
    with TestClient(app) as client:
        first = client.post("/v1/windows", content=fixture_bytes("ready"))
        second = client.post("/v1/windows", content=fixture_bytes("ready"))
    assert first.status_code == 200
    assert second.status_code == 200
    assert len(seen) == 1
    assert seen[0] == _obj(first)["items"][0]["processing_id"]

    def boom(_result: MsResult) -> None:
        raise RuntimeError(SOURCE_MARK)

    app_boom = create_app(
        _settings(tmp_path / "b", artifacts, tokens=(SOURCE_MARK, None)),
        clock=_clock(),
        publish_hook=boom,
    )
    with TestClient(app_boom) as client:
        posted = client.post("/v1/windows", content=fixture_bytes("ready"))
    assert posted.status_code == 200
    err = capfd.readouterr().err
    assert SOURCE_MARK not in err
    for line in err.splitlines():
        if line.strip():
            json.loads(line)


def test_logs_are_json_and_hide_secrets(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    artifacts = tmp_path / "artifacts"
    _activate(artifacts)
    app = create_app(
        _settings(
            tmp_path,
            artifacts,
            tokens=(SOURCE_MARK, PUBLISHER_MARK),
        ),
        clock=_clock(),
    )
    with TestClient(app) as client:
        posted = client.post("/v1/windows", content=fixture_bytes("ready"))
        ready = client.get("/ready")
        models = client.get("/v1/models")
        metrics = client.get("/metrics")
    err = capfd.readouterr().err
    lines = [line for line in err.splitlines() if line.strip()]
    assert lines
    events = [json.loads(line)["event"] for line in lines]
    assert "window.processed" in events
    processed = json.loads(next(line for line in lines if '"window.processed"' in line))
    assert processed["symbol"] == "BTCUSDT"
    assert processed["status"] == "OK"
    assert "features" not in processed
    assert WINDOW_MARK not in err
    blob = "\n".join([err, posted.text, ready.text, models.text, metrics.text])
    assert SOURCE_MARK not in blob
    assert PUBLISHER_MARK not in blob
    assert str(artifacts) not in blob


def test_latency_budget_warning(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    artifacts = tmp_path / "artifacts"
    _activate(artifacts)
    app = create_app(
        _settings(tmp_path, artifacts, latency_budget_ms=1e-9),
        clock=_clock(),
    )
    with TestClient(app) as client:
        assert client.post("/v1/windows", content=fixture_bytes("ready")).status_code == 200
        text = client.get("/metrics").text
    assert "ms_latency_budget_exceeded_total 1" in text
    err = capfd.readouterr().err
    lines = [line for line in err.splitlines() if line.strip()]
    assert any(json.loads(line)["event"] == "latency.budget_exceeded" for line in lines)


def test_ready_when_state_is_closed(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    _activate(artifacts)
    state = StateStore(tmp_path / "state" / "ms.sqlite")
    pipeline = Pipeline(
        artifacts_dir=artifacts,
        state=state,
        clock=_clock(),
        allowed_symbols=("BTCUSDT", "ETHUSDT"),
        max_staleness_s=900,
    )
    state.close()
    app = create_app(_settings(tmp_path, artifacts), clock=_clock(), pipeline=pipeline)
    with TestClient(app) as client:
        ready = client.get("/ready")
    assert ready.status_code == 503
    assert _obj(ready)["reasons"] == ["state_unavailable"]


def test_export_openapi_matches_commit_and_does_not_touch_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    text = export_openapi_text()
    assert not (tmp_path / "state").exists()
    committed = (ROOT / "contracts" / "openapi.json").read_text(encoding="utf-8")
    assert committed == text


def test_formatter_redacts_secret() -> None:
    formatter = JsonFormatter((SOURCE_MARK,))
    record = logging.LogRecord(
        name="ms_trend",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="token %s",
        args=(SOURCE_MARK,),
        exc_info=None,
    )
    line = formatter.format(record)
    parsed = json.loads(line)
    assert SOURCE_MARK not in line
    assert parsed["event"] == "token ***"
    assert parsed["level"] == "INFO"
    assert "ts" in parsed


def test_metric_labels_and_histogram_buckets() -> None:
    metrics = ServiceMetrics()
    metrics.inc_window('OK"\n', "A\\B")
    metrics.observe_latency(10)
    metrics.observe_latency(3)
    text = metrics.render(service_faults=2, models_loaded=0)
    assert 'status="OK\\"\\n"' in text
    assert 'reason="A\\\\B"' in text
    assert 'ms_window_latency_ms_bucket{le="5"} 1' in text
    assert 'ms_window_latency_ms_bucket{le="10"} 2' in text
    assert 'ms_window_latency_ms_bucket{le="+Inf"} 2' in text
    assert "ms_window_latency_ms_count 2" in text
    assert "ms_service_faults_total 2" in text
    assert "ms_models_loaded 0" in text


def test_safe_symbol_under_wildcard() -> None:
    assert _safe_symbol("1000PEPE", ("*",)) == "1000PEPE"
    assert _safe_symbol("A\nB", ("*",)) == "<unlisted>"
    assert _safe_symbol("1000PEPE", ("BTCUSDT",)) == "<unlisted>"
    assert _safe_symbol(None, ("*",)) is None
