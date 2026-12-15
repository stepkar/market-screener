"""Stage latency (validate / features / predict / postprocess / publish): logs and metrics."""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ms_trend.core.config import ServiceSettings
from ms_trend.models.dummy import make_dummy_artifact
from ms_trend.models.registry import Registry
from ms_trend.service.app import create_app
from ms_trend.service.clock import FixedClock, ms_to_datetime
from ms_trend.service.contract import MsResult
from ms_trend.service.logging_json import JsonFormatter
from ms_trend.service.metrics import STAGES, ServiceMetrics

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "fixtures" / "windows"
_NOW = re.search(r"now=(\d+)", (FIXTURES / "EXPECTED.md").read_text(encoding="utf-8"))
assert _NOW is not None
KEY = "direction_state/1m"
LOGGED = ("validate_ms", "features_ms", "predict_ms", "postprocess_ms", "other_ms")


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[dict[str, object]] = []
        self._formatter = JsonFormatter(())

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(json.loads(self._formatter.format(record)))


def _client(tmp_path: Path, hook: object = None) -> TestClient:
    artifacts = tmp_path / "artifacts"
    path = make_dummy_artifact(artifacts, created_at=dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC))
    Registry(artifacts).activate(KEY, path.name)
    settings = ServiceSettings(
        artifacts_dir=artifacts,
        state_db=tmp_path / "state" / "ms.sqlite",
        allowed_symbols=("BTCUSDT", "ETHUSDT"),
        log_format="json",
    )
    clock = FixedClock(ms_to_datetime(int(_NOW.group(1))))  # type: ignore[union-attr]
    return TestClient(create_app(settings, clock=clock, publish_hook=hook))  # type: ignore[arg-type]


def _post(client: TestClient, name: str) -> None:
    assert client.post("/v1/windows", content=(FIXTURES / f"{name}.json").read_bytes()).is_success


def test_stage_fields_in_the_json_log_add_up_to_latency(tmp_path: Path) -> None:
    capture = _Capture()
    logging.getLogger("ms_trend").addHandler(capture)
    try:
        with _client(tmp_path, hook=lambda _r: time.sleep(0.002)) as client:
            _post(client, "ready")
    finally:
        logging.getLogger("ms_trend").removeHandler(capture)
    lines = [x for x in capture.lines if x["event"] == "window.processed"]
    assert len(lines) == 1
    line = lines[0]
    latency = line["latency_ms"]
    assert isinstance(latency, float)
    stages = [float(str(line[name])) for name in LOGGED]
    assert all(v >= 0.0 for v in stages)
    assert sum(stages) == pytest.approx(latency, abs=1e-6) or sum(stages) > latency
    assert sum(stages) < latency + 1.0  # the stages cover the latency, not a part of it
    publish = line["publish_ms"]
    assert isinstance(publish, float)
    assert publish >= 2.0  # the hook slept 2 ms and sits outside latency_ms


def test_rejected_and_duplicate_windows_carry_no_stage_fields(tmp_path: Path) -> None:
    capture = _Capture()
    logging.getLogger("ms_trend").addHandler(capture)
    try:
        with _client(tmp_path) as client:
            _post(client, "stale")
            _post(client, "ready")
            _post(client, "ready")
    finally:
        logging.getLogger("ms_trend").removeHandler(capture)
    lines = [x for x in capture.lines if x["event"] == "window.processed"]
    assert len(lines) == 3
    stale, fresh, duplicate = lines
    assert "predict_ms" not in stale
    assert "predict_ms" in fresh
    assert "predict_ms" not in duplicate  # stored result replayed, nothing was computed


def test_stage_histograms_in_metrics(tmp_path: Path) -> None:
    with _client(tmp_path, hook=lambda _r: None) as client:
        _post(client, "ready")
        _post(client, "ready")  # duplicate: not observed again
        text = client.get("/metrics").text
    for stage in STAGES:
        assert f'ms_stage_latency_ms_count{{stage="{stage}"}} 1' in text
        assert f'ms_stage_latency_ms_bucket{{stage="{stage}",le="+Inf"}} 1' in text
    assert 'ms_stage_latency_ms_bucket{stage="predict",le="100"} 1' in text


def test_stage_metric_rejects_unknown_stage_and_clamps_values() -> None:
    metrics = ServiceMetrics()
    with pytest.raises(ValueError, match="unknown stage"):
        metrics.observe_stage("bogus", 1.0)
    metrics.observe_stage("predict", -3.0)
    metrics.observe_stage("predict", float("nan"))
    text = metrics.render(service_faults=0, models_loaded=0)
    assert 'ms_stage_latency_ms_count{stage="predict"} 2' in text
    assert 'ms_stage_latency_ms_bucket{stage="predict",le="0.1"} 1' in text
    assert 'ms_stage_latency_ms_sum{stage="predict"} 0' in text


def test_result_type_is_unchanged_by_stage_fields(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        body = client.post("/v1/windows", content=(FIXTURES / "ready.json").read_bytes()).json()
    result = MsResult.model_validate(body["results"][0])
    assert "validate_ms" not in body["results"][0]
    assert result.latency_ms is not None
