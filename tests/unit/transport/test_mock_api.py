"""Мок клиентского API (deployment/mock_api): свежие окна, заголовок X-Mock, авторизация."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from ms_trend.service.clock import ReplayClock, ms_to_datetime
from ms_trend.service.pipeline import Pipeline
from ms_trend.service.state import StateStore

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import ModuleType

    from ms_trend.core.config import ServiceSettings

ROOT = Path(__file__).resolve().parents[3]
SERVER_PY = ROOT / "deployment" / "mock_api" / "server.py"
SAMPLE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
BAR = 60_000
NOW_MS = 1_797_524_400_000 + 17_000  # 17-я секунда минуты


@pytest.fixture(scope="module")
def mock() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mock_api_server", SERVER_PY)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["mock_api_server"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runs(mock: ModuleType) -> dict[str, list[list[float]]]:
    return mock.load_runs(SAMPLE)  # type: ignore[no-any-return]


def test_runs_are_consecutive_and_cover_the_sample_symbols(
    runs: dict[str, list[list[float]]], mock: ModuleType
) -> None:
    assert set(runs) == {"BTCUSDT", "ETHUSDT", "SOLUSDT"}
    assert all(len(rows) >= 64 and len(rows[0]) == 6 for rows in runs.values())
    assert set(mock.load_runs(SAMPLE, ("ETHUSDT",))) == {"ETHUSDT"}


def test_window_end_is_the_newest_bar_closed_at_least_delay_ago(mock: ModuleType) -> None:
    for delay in (0.0, 4.0, 6.0):
        end = mock.window_end_ms(NOW_MS, delay)
        age_from_close = NOW_MS - end - BAR
        assert end % BAR == 0
        assert delay * BAR <= age_from_close < (delay + 1) * BAR


def test_envelope_shape_and_honest_generated_at(
    runs: dict[str, list[list[float]]], mock: ModuleType
) -> None:
    envelope = mock.build_envelope(runs, NOW_MS, mock.Settings(warmup_share=0.0), ready_only=False)
    assert envelope["contractVersion"] == "model-window-64x6-v1"
    assert envelope["featureColumns"] == ["rd_value", "open", "high", "low", "close", "volume"]
    assert envelope["generatedAt"] == ms_to_datetime(NOW_MS).strftime("%Y-%m-%dT%H:%M:%SZ")
    items = envelope["items"]
    assert [item["symbol"] for item in items] == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    for item in items:
        assert item["state"] == "READY"
        assert len(item["features"]) == 64
        assert item["windowEndTimestamp"] - item["windowStartTimestamp"] == 63 * BAR


def test_warmup_items_and_ready_only(runs: dict[str, list[list[float]]], mock: ModuleType) -> None:
    everything = mock.build_envelope(
        runs, NOW_MS, mock.Settings(warmup_share=1.0), ready_only=False
    )
    for item in everything["items"]:
        assert (item["state"], item["reason"], item["features"]) == (
            "WARMUP",
            "not_enough_points",
            [],
        )
        assert item["pointsCollected"] == 40
    ready = mock.build_envelope(runs, NOW_MS, mock.Settings(warmup_share=1.0), ready_only=True)
    assert ready["items"] == []


def test_same_minute_same_windows_next_minute_new_windows(
    runs: dict[str, list[list[float]]], mock: ModuleType
) -> None:
    cfg = mock.Settings()
    first = mock.build_envelope(runs, NOW_MS, cfg, ready_only=True)
    again = mock.build_envelope(runs, NOW_MS + 30_000, cfg, ready_only=True)
    later = mock.build_envelope(runs, NOW_MS + BAR, cfg, ready_only=True)
    assert [i["windowEndTimestamp"] for i in first["items"]] == [
        i["windowEndTimestamp"] for i in again["items"]
    ]
    assert first["items"] == again["items"]
    assert first["items"][0]["windowEndTimestamp"] + BAR == later["items"][0]["windowEndTimestamp"]


def test_pipeline_accepts_the_mock_windows_as_fresh(
    runs: dict[str, list[list[float]]],
    mock: ModuleType,
    make_settings: Callable[..., ServiceSettings],
) -> None:
    settings = make_settings(allowed_symbols=("*",))
    envelope = mock.build_envelope(runs, NOW_MS, mock.Settings(warmup_share=0.0), ready_only=True)
    with StateStore(":memory:") as store:
        pipeline = Pipeline(
            artifacts_dir=settings.artifacts_dir,
            state=store,
            clock=ReplayClock(ms_to_datetime(NOW_MS)),
            allowed_symbols=settings.allowed_symbols,
            max_staleness_s=settings.max_staleness_s,
        )
        outcome = pipeline.process(json.dumps(envelope))
        assert [i.result.status.value for i in outcome.items if i.result] == ["OK"] * 3
        again = pipeline.process(json.dumps(envelope))
        assert [i.duplicate for i in again.items] == [True] * 3


def test_authorized(mock: ModuleType) -> None:
    assert mock.authorized({}, None)
    assert mock.authorized({"Authorization": "Bearer t"}, "t")
    assert mock.authorized({"x-api-key": "t"}, "t")
    assert not mock.authorized({"Authorization": "Bearer x"}, "t")
    assert not mock.authorized({}, "t")


@pytest.fixture
def server(runs: dict[str, list[list[float]]], mock: ModuleType) -> Iterator[Callable[..., str]]:
    started: list[ThreadingHTTPServer] = []

    def start(token: str | None = None) -> str:
        cfg = mock.Settings(delay_min=4.0, warmup_share=0.0, token=token)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), mock.make_handler(runs, cfg))
        started.append(httpd)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in started:
        httpd.shutdown()
        httpd.server_close()


def _get(url: str, headers: dict[str, str] | None = None) -> tuple[int, Any, str | None]:
    request = urllib.request.Request(url, headers=headers or {})  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310
            return response.status, json.load(response), response.headers.get("X-Mock")
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc), exc.headers.get("X-Mock")


def test_http_front(server: Callable[..., str]) -> None:
    base = server()
    status, body, flag = _get(f"{base}/health")
    assert (status, body["mock"], flag) == (200, True, "1")
    status, body, flag = _get(f"{base}/windows?readyOnly=true")
    assert (status, flag) == (200, "1")
    assert len(body["items"]) == 3
    assert _get(f"{base}/nope")[0] == 404


def test_http_auth(server: Callable[..., str]) -> None:
    base = server(token="sekret")  # noqa: S106
    status, _, flag = _get(f"{base}/windows")
    assert (status, flag) == (401, "1")
    assert _get(f"{base}/windows", {"Authorization": "Bearer sekret"})[0] == 200
    assert _get(f"{base}/windows", {"X-API-Key": "sekret"})[0] == 200
