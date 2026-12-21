"""Воркер (ветка api): опрос по системным часам, запись, идемпотентность, стоп, реплей."""

from __future__ import annotations

import datetime as dt
import json
import logging
import signal
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import httpx
import pytest
from pydantic import SecretStr

from ms_trend.core.errors import ConfigError
from ms_trend.service.clock import ReplayClock, SystemClock, datetime_to_ms
from ms_trend.service.pipeline import Pipeline
from ms_trend.service.state import StateStore
from ms_trend.transport import worker
from ms_trend.transport.recorder import iter_records
from ms_trend.transport.sources import RecordedSource, recorded_start

if TYPE_CHECKING:
    from collections.abc import Callable

    from ms_trend.core.config import ServiceSettings
    from transport.conftest import FakeApi

BAR_MS = 60_000
TOKEN = "WORKER_TOKEN_123"  # noqa: S105


def now_ms() -> int:
    return datetime_to_ms(dt.datetime.now(dt.UTC))


def fresh_end(minutes_ago: int = 5) -> int:
    """Время открытия бара, закрывшегося ``minutes_ago`` - 1 мин назад (свежий и закрытый)."""
    return now_ms() // BAR_MS * BAR_MS - minutes_ago * BAR_MS


@pytest.fixture
def api_settings(make_settings: Callable[..., ServiceSettings], tmp_path: Path) -> ServiceSettings:
    return make_settings(
        source="api",
        source_url="https://ds.example/api/windows",
        source_token=SecretStr(TOKEN),
        source_record_dir=tmp_path / "raw",
        source_poll_s=5.0,
    )


class Loop:
    """``should_stop`` срабатывает через ``passes`` опросов; ``sleep`` копит паузы."""

    def __init__(self, passes: int) -> None:
        self.passes = passes
        self.checks = 0
        self.sleeps: list[float] = []

    def should_stop(self) -> bool:
        self.checks += 1
        return self.checks >= self.passes

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


def outbox_rows(settings: ServiceSettings) -> int:
    conn = sqlite3.connect(settings.state_db.with_suffix(".outbox.sqlite"))
    try:
        return int(conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0])
    finally:
        conn.close()


def dry_run_lines(settings: ServiceSettings) -> list[dict[str, object]]:
    path = settings.state_db.parent / "dry_run_results.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_one_poll_processes_records_and_publishes(
    api_settings: ServiceSettings,
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
) -> None:
    fake_api.default = make_envelope(fresh_end(), ("BTCUSDT", "ETHUSDT"))
    counters = worker.run_source(api_settings, Path("unused"), client=fake_api.client())
    assert (counters.lines, counters.items, counters.published) == (1, 2, 2)
    assert counters.pending == 0
    assert [line["status"] for line in dry_run_lines(api_settings)] == ["OK", "OK"]
    request = fake_api.requests[0]
    assert request.url.params["readyOnly"] == "true"
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    (record,) = list(iter_records(api_settings.source_record_dir or Path()))
    assert record["body"] == fake_api.default
    assert abs(int(str(record["receive_ts_ms"])) - now_ms()) < 60_000  # системные часы


class _Spy(SystemClock):
    """Системные часы со сдвигом на час вперёд и подсчётом обращений."""

    instances: ClassVar[list[_Spy]] = []

    def __init__(self) -> None:
        self.calls = 0
        _Spy.instances.append(self)

    def now(self) -> dt.datetime:
        self.calls += 1
        return super().now() + dt.timedelta(hours=1)


def test_system_clock_drives_the_pipeline(
    api_settings: ServiceSettings,
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Spy.instances.clear()
    monkeypatch.setattr(worker, "SystemClock", _Spy)
    fake_api.default = make_envelope(fresh_end())
    counters = worker.run_source(api_settings, Path("unused"), client=fake_api.client())
    assert len(_Spy.instances) == 1
    assert _Spy.instances[0].calls >= 3  # источник (дважды за опрос) и пайплайн на одних часах
    # сдвинутые часы превращают 5-минутное окно в 65-минутное: решает только clock пайплайна
    assert counters.published == 1
    assert [line["reason"] for line in dry_run_lines(api_settings)] == ["STALE"]
    (poll,) = list(iter_records(api_settings.source_record_dir or Path()))
    assert int(str(poll["receive_ts_ms"])) - now_ms() > 55 * 60_000


def test_repeated_poll_is_a_duplicate_and_does_not_grow_the_outbox(
    api_settings: ServiceSettings,
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
) -> None:
    fake_api.default = make_envelope(fresh_end())
    loop = Loop(passes=3)
    counters = worker.run_source(
        api_settings,
        Path("unused"),
        once=False,
        should_stop=loop.should_stop,
        sleep=loop.sleep,
        client=fake_api.client(),
    )
    assert len(fake_api.requests) == 3
    assert (counters.published, counters.duplicates) == (1, 2)
    assert loop.sleeps == [5.0, 5.0]  # idle_s берётся из MS_SOURCE_POLL_S
    assert outbox_rows(api_settings) == 1
    assert len(dry_run_lines(api_settings)) == 1


def test_failed_polls_are_skipped_and_the_loop_goes_on(
    api_settings: ServiceSettings,
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
) -> None:
    fake_api.script = [httpx.Response(404), httpx.Response(200, text="not json")]
    fake_api.default = make_envelope(fresh_end())
    loop = Loop(passes=3)
    counters = worker.run_source(
        api_settings,
        Path("unused"),
        once=False,
        should_stop=loop.should_stop,
        sleep=loop.sleep,
        client=fake_api.client(),
    )
    assert counters.lines == 2  # опрос с 404 ничего не возвращает
    assert counters.no_signal == 1  # не-JSON тело: NO_SIGNAL (SCHEMA_ERROR), без публикации
    assert counters.published == 1


def test_auth_failure_stops_the_worker(
    api_settings: ServiceSettings, fake_api: FakeApi, caplog: pytest.LogCaptureFixture
) -> None:
    fake_api.script = [httpx.Response(401)]
    loop = Loop(passes=5)
    with caplog.at_level(logging.ERROR), pytest.raises(ConfigError, match="auth failed"):
        worker.run_source(
            api_settings,
            Path("unused"),
            once=False,
            should_stop=loop.should_stop,
            sleep=loop.sleep,
            client=fake_api.client(),
        )
    assert len(fake_api.requests) == 1
    assert caplog.text.count("api.auth_failed") == 1
    assert TOKEN not in caplog.text


def test_window_log_has_age_from_close_and_no_secrets(
    api_settings: ServiceSettings,
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    end = fresh_end(6)
    fake_api.default = make_envelope(end)
    with caplog.at_level(logging.INFO):
        worker.run_source(api_settings, Path("unused"), client=fake_api.client())
    (record,) = [r for r in caplog.records if r.__dict__.get("event") == "api.window"]
    extra = record.__dict__
    assert extra["symbol"] == "BTCUSDT"
    assert extra["window_end_ts"] == end
    assert extra["item_state"] == "READY"
    assert extra["status"] == "OK"
    (poll,) = list(iter_records(api_settings.source_record_dir or Path()))
    assert extra["age_from_close_ms"] == int(str(poll["receive_ts_ms"])) - end - BAR_MS
    assert 4 * BAR_MS < extra["age_from_close_ms"] < 6 * BAR_MS
    assert TOKEN not in caplog.text


def test_window_log_for_stale_and_unreadable_items(
    api_settings: ServiceSettings,
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_api.script = [
        httpx.Response(200, text=make_envelope(fresh_end(40))),
        httpx.Response(200, text=json.dumps({"contractVersion": "x"})),
    ]
    loop = Loop(passes=2)
    with caplog.at_level(logging.INFO):
        worker.run_source(
            api_settings,
            Path("unused"),
            once=False,
            should_stop=loop.should_stop,
            sleep=loop.sleep,
            client=fake_api.client(),
        )
    windows = [r.__dict__ for r in caplog.records if r.__dict__.get("event") == "api.window"]
    assert [(w["status"], w["reason"]) for w in windows] == [("NO_SIGNAL", "STALE")]
    assert windows[0]["age_from_close_ms"] > 15 * BAR_MS
    assert "api.envelope_rejected" in caplog.text


def test_sigterm_stops_the_loop_after_the_current_pass(
    api_settings: ServiceSettings,
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
) -> None:
    fake_api.default = make_envelope(fresh_end())
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    slept: list[float] = []

    def sleep_and_term(seconds: float) -> None:
        slept.append(seconds)
        signal.raise_signal(signal.SIGTERM)

    counters = worker.run_source(
        api_settings,
        Path("unused"),
        once=False,
        sleep=sleep_and_term,
        client=fake_api.client(),
    )
    assert slept == [5.0]
    assert len(fake_api.requests) == 1  # после запроса остановки опросов нет
    assert counters.published == 1
    assert {sig: signal.getsignal(sig) for sig in before} == before  # обработчики восстановлены


def test_default_sleep_waits_poll_interval(
    api_settings: ServiceSettings,
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
) -> None:
    fake_api.default = make_envelope(fresh_end())
    settings = api_settings.model_copy(update={"source_poll_s": 0.05})
    loop = Loop(passes=2)
    counters = worker.run_source(
        settings,
        Path("unused"),
        once=False,
        should_stop=loop.should_stop,
        client=fake_api.client(),
    )
    assert counters.lines == 2


def test_recorded_replay_reproduces_the_live_results(
    api_settings: ServiceSettings,
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
) -> None:
    fake_api.script = [
        httpx.Response(200, text=make_envelope(fresh_end(5))),
        httpx.Response(200, text=make_envelope(fresh_end(40))),
        httpx.Response(200, text=make_envelope(fresh_end(5), ("ETHUSDT",))),
    ]
    loop = Loop(passes=3)
    worker.run_source(
        api_settings,
        Path("unused"),
        once=False,
        should_stop=loop.should_stop,
        sleep=loop.sleep,
        client=fake_api.client(),
    )
    live = [(r["processing_id"], r["status"], r["reason"]) for r in dry_run_lines(api_settings)]
    assert [status for _, status, _ in live] == ["OK", "NO_SIGNAL", "OK"]
    recorded = api_settings.source_record_dir or Path()
    clock = ReplayClock(recorded_start(recorded))
    replayed: list[tuple[str, str, str | None]] = []
    with StateStore(":memory:") as store:
        pipeline = Pipeline(
            artifacts_dir=api_settings.artifacts_dir,
            state=store,
            clock=clock,
            allowed_symbols=api_settings.allowed_symbols,
            max_staleness_s=api_settings.max_staleness_s,
        )
        for body in RecordedSource(recorded, clock):
            for item in pipeline.process(body).items:
                assert item.result is not None
                reason = None if item.result.reason is None else item.result.reason.value
                replayed.append((item.result.processing_id, item.result.status.value, reason))
    assert replayed == live


def test_sigterm_during_retries_exits_without_more_requests(
    api_settings: ServiceSettings, fake_api: FakeApi
) -> None:
    fake_api.script = [httpx.Response(500)] * 10
    slept: list[float] = []

    def sleep_and_term(seconds: float) -> None:
        slept.append(seconds)
        signal.raise_signal(signal.SIGTERM)

    counters = worker.run_source(
        api_settings,
        Path("unused"),
        once=False,
        sleep=sleep_and_term,
        client=fake_api.client(),
    )
    assert len(fake_api.requests) == 1  # пауза ретрая увидела стоп и прервалась
    assert len(slept) == 1
    assert counters.lines == 0


def test_stop_on_signals_restores_default_when_previous_handler_was_not_python() -> None:
    guard = worker._stop_on_signals(threading.Event(), enabled=False)
    guard._previous = {signal.SIGUSR1: None}
    original = signal.getsignal(signal.SIGUSR1)
    signal.signal(signal.SIGUSR1, lambda *_: None)
    try:
        guard.__exit__(None, None, None)
        assert signal.getsignal(signal.SIGUSR1) == signal.SIG_DFL
    finally:
        signal.signal(signal.SIGUSR1, original)
