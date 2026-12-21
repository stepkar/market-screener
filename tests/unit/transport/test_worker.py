"""Диспетчер, цикл воркера и сборка приложения: рестарт, дедупликация, dry-run, метрики."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ms_trend.core.errors import ConfigError, PublishError
from ms_trend.service.clock import FixedClock, ms_to_datetime
from ms_trend.service.contract import MsResult
from ms_trend.service.pipeline import Pipeline
from ms_trend.service.state import StateStore
from ms_trend.transport.outbox import Outbox, OutboxError
from ms_trend.transport.publishers import FilePublisher, HttpPublisher, build_publisher
from ms_trend.transport.retry import RetryPolicy
from ms_trend.transport.worker import (
    OutboxDispatcher,
    create_service_app,
    run_source,
    run_worker,
    service_app_from_env,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ms_trend.core.config import ServiceSettings
    from ms_trend.transport.sources import FixtureSource

ROOT = Path(__file__).resolve().parents[3]
STREAMS_DIR = ROOT / "fixtures" / "streams"
URL = "https://receiver.example/v1/results"
_NOW = re.search(r"now=(\d+)", (ROOT / "fixtures" / "windows" / "EXPECTED.md").read_text("utf-8"))
assert _NOW is not None
NOW_MS = int(_NOW.group(1))


class Receiver:
    """Приёмник MockTransport: сохраняет Idempotency-Key; ответ задаётся через ``mode``."""

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.ok_keys: list[str] = []
        self.mode = "ok"
        self.reject: set[str] = set()
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        key = request.headers["Idempotency-Key"]
        with self._lock:
            self.calls += 1
            if self.mode == "503":
                return httpx.Response(503)
            if self.mode == "reject":
                return httpx.Response(422)
            if self.mode == "drop":
                raise httpx.ConnectError("dropped")
            if key in self.reject:
                return httpx.Response(422)
            self.keys.append(key)
            if json.loads(request.content)["status"] == "OK":
                self.ok_keys.append(key)
        return httpx.Response(200)

    def publisher(self, attempts: int = 2) -> HttpPublisher:
        return HttpPublisher(
            URL,
            client=httpx.Client(transport=httpx.MockTransport(self)),
            policy=RetryPolicy(max_attempts=attempts, max_elapsed_s=1000.0),
            sleep=lambda _s: None,
        )


class ScriptedPublisher:
    def __init__(self, *errors: Exception | None) -> None:
        self.script = list(errors)
        self.published: list[str] = []
        self.statuses: list[str] = []
        self.closed = False

    def publish(self, result: MsResult) -> None:
        if self.script:
            error = self.script.pop(0)
            if error is not None:
                raise error
        self.published.append(result.processing_id)
        self.statuses.append(result.status.value)

    def close(self) -> None:
        self.closed = True


def row_count(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0])
    finally:
        conn.close()


# --- Диспетчер ---------------------------------------------------------------------------


def test_enqueue_persists_then_sends(results: list[MsResult]) -> None:
    receiver = Receiver()
    dispatcher = OutboxDispatcher(Outbox(":memory:"), receiver.publisher())
    dispatcher.enqueue(results[0])
    assert receiver.keys == [results[0].processing_id]
    assert dispatcher.pending_count() == 0
    dispatcher.enqueue(results[0])  # повторный результат не отправляется
    assert receiver.keys == [results[0].processing_id]
    dispatcher.close()


def test_publish_failure_leaves_row_pending_and_does_not_raise(results: list[MsResult]) -> None:
    receiver = Receiver()
    receiver.mode = "503"
    errors: list[int] = []
    dispatcher = OutboxDispatcher(
        Outbox(":memory:"), receiver.publisher(), on_publish_error=lambda: errors.append(1)
    )
    dispatcher.enqueue(results[0])
    assert dispatcher.pending_count() == 1
    assert errors == [1]
    assert receiver.calls == 2  # лимит max_attempts
    receiver.mode = "ok"
    report = dispatcher.flush()
    assert (report.sent, report.failed, report.pending) == (1, 0, 0)
    assert receiver.keys == [results[0].processing_id]


def test_enqueue_sends_only_the_new_row_not_the_backlog(results: list[MsResult]) -> None:
    receiver = Receiver()
    receiver.mode = "503"
    dispatcher = OutboxDispatcher(Outbox(":memory:"), receiver.publisher())
    dispatcher.enqueue(results[0])
    receiver.mode = "ok"
    dispatcher.enqueue(results[1])
    assert receiver.keys == [results[1].processing_id]
    assert dispatcher.pending_count() == 1


def test_fatal_item_does_not_block_the_queue(results: list[MsResult]) -> None:
    receiver = Receiver()
    receiver.mode = "503"
    dispatcher = OutboxDispatcher(Outbox(":memory:"), receiver.publisher())
    for result in results[:3]:
        dispatcher.enqueue(result)  # все падают и остаются в pending
    receiver.mode = "ok"
    receiver.reject = {results[0].processing_id}
    report = dispatcher.flush()
    assert (report.sent, report.failed, report.pending) == (2, 1, 1)
    assert receiver.keys == [results[1].processing_id, results[2].processing_id]


def test_outage_stops_the_pass_after_first_exhausted_item(results: list[MsResult]) -> None:
    receiver = Receiver()
    receiver.mode = "503"
    dispatcher = OutboxDispatcher(Outbox(":memory:"), receiver.publisher(attempts=3))
    for result in results[:4]:
        dispatcher.enqueue(result)
    receiver.calls = 0
    report = dispatcher.flush()
    assert receiver.calls == 3  # бюджет ретраев одной записи, а не четырёх
    assert (report.sent, report.failed, report.pending) == (0, 1, 4)


def test_invalid_stored_payload_is_failed_not_fatal(results: list[MsResult]) -> None:
    outbox = Outbox(":memory:")
    outbox.enqueue(results[0])
    assert outbox._conn is not None
    outbox._conn.execute("UPDATE outbox SET payload_json = 'garbage'")
    publisher = ScriptedPublisher()
    dispatcher = OutboxDispatcher(outbox, publisher)
    report = dispatcher.flush()
    assert (report.sent, report.failed, report.pending) == (0, 1, 1)
    assert publisher.published == []
    assert outbox.pending()[0].attempts == 1


def test_outbox_storage_error_propagates(results: list[MsResult]) -> None:
    outbox = Outbox(":memory:")
    dispatcher = OutboxDispatcher(outbox, ScriptedPublisher())
    outbox.close()
    with pytest.raises(OutboxError):
        dispatcher.enqueue(results[0])


def test_close_closes_publisher_and_outbox() -> None:
    publisher = ScriptedPublisher()
    outbox = Outbox(":memory:")
    OutboxDispatcher(outbox, publisher).close()
    assert publisher.closed
    with pytest.raises(OutboxError):
        outbox.pending_count()


def test_failure_log_has_no_error_text(
    results: list[MsResult], caplog: pytest.LogCaptureFixture
) -> None:
    dispatcher = OutboxDispatcher(
        Outbox(":memory:"), ScriptedPublisher(PublishError("SECRET_BODY_TEXT"))
    )
    with caplog.at_level(logging.DEBUG):
        dispatcher.enqueue(results[0])
    record = next(r for r in caplog.records if r.getMessage() == "publish.failed")
    assert record.__dict__["reason"] == "PublishError"
    assert "SECRET_BODY_TEXT" not in caplog.text


def test_concurrent_enqueue_of_same_result_sends_once(results: list[MsResult]) -> None:
    publisher = ScriptedPublisher()
    dispatcher = OutboxDispatcher(Outbox(":memory:"), publisher)
    threads = [threading.Thread(target=dispatcher.enqueue, args=(results[0],)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert publisher.published == [results[0].processing_id]


def test_flush_skips_a_row_being_sent_by_another_thread(results: list[MsResult]) -> None:
    entered = threading.Event()
    release = threading.Event()

    class Blocking(ScriptedPublisher):
        def publish(self, result: MsResult) -> None:
            entered.set()
            assert release.wait(5)
            super().publish(result)

    publisher = Blocking()
    dispatcher = OutboxDispatcher(Outbox(":memory:"), publisher)
    worker = threading.Thread(target=dispatcher.enqueue, args=(results[0],))
    worker.start()
    assert entered.wait(5)
    report = dispatcher.flush()
    assert (report.sent, report.failed, report.pending) == (0, 0, 1)
    release.set()
    worker.join()
    assert publisher.published == [results[0].processing_id]
    assert dispatcher.pending_count() == 0


# --- Рестарт и at-least-once -------------------------------------------------------------


@pytest.mark.parametrize("mode", ["503", "drop"])
def test_restart_delivers_leftovers_without_duplicates(
    tmp_path: Path, results: list[MsResult], mode: str
) -> None:
    path = tmp_path / "o.sqlite"
    receiver = Receiver()
    receiver.mode = mode
    first = OutboxDispatcher(Outbox(path), receiver.publisher())
    for result in results[:3]:
        first.enqueue(result)
    assert first.pending_count() == 3
    assert receiver.keys == []
    first.close()  # имитация падения

    receiver.mode = "ok"
    second = OutboxDispatcher(Outbox(path), receiver.publisher())
    report = second.flush_on_start()
    assert (report.sent, report.failed, report.pending) == (3, 0, 0)
    assert receiver.keys == [r.processing_id for r in results[:3]]
    for result in results[:3]:  # тот же логический результат повторно не шлётся
        second.enqueue(result)
    assert receiver.keys == [r.processing_id for r in results[:3]]
    assert len(set(receiver.keys)) == len(receiver.keys)
    assert row_count(path) == 3
    second.close()


def test_crash_between_publish_and_mark_sent_resends_once_receiver_dedups(
    tmp_path: Path, results: list[MsResult]
) -> None:
    """At-least-once: доставленная запись остаётся pending после сбоя и отправляется снова.

    Приёмник получает тот же ``Idempotency-Key`` повторно и дедуплицирует по нему.
    """
    path = tmp_path / "o.sqlite"
    receiver = Receiver()
    outbox = Outbox(path)

    def crash(processing_id: str) -> None:
        raise OutboxError("simulated crash before mark_sent")

    outbox.mark_sent = crash  # type: ignore[method-assign,assignment]
    first = OutboxDispatcher(outbox, receiver.publisher())
    with pytest.raises(OutboxError):
        first.enqueue(results[0])
    first.close()
    assert receiver.keys == [results[0].processing_id]

    second = OutboxDispatcher(Outbox(path), receiver.publisher())
    assert second.flush_on_start().sent == 1
    second.enqueue(results[0])
    assert receiver.keys == [results[0].processing_id] * 2  # не более двух отправок
    assert set(receiver.keys) == {results[0].processing_id}  # дедупликация по ключу на приёмнике
    assert second.pending_count() == 0
    second.close()


# --- End-to-end dry-run и shadow ---------------------------------------------------------


def test_dry_run_end_to_end_writes_only_the_file(
    make_settings: Callable[..., ServiceSettings],
    replay: Callable[[str], tuple[Pipeline, FixtureSource, StateStore]],
    tmp_path: Path,
) -> None:
    receiver = Receiver()
    settings = make_settings(mode="dry_run", publisher="http", publisher_url=URL)
    publisher = build_publisher(
        settings, client=httpx.Client(transport=httpx.MockTransport(receiver))
    )
    assert isinstance(publisher, FilePublisher)
    pipeline, source, _ = replay("ready_sequence.jsonl")
    dispatcher = OutboxDispatcher(Outbox(tmp_path / "o.sqlite"), publisher)
    counters = run_worker(source, pipeline, dispatcher)
    dispatcher.close()
    assert receiver.calls == 0
    lines = publisher.path.read_text(encoding="utf-8").splitlines()
    assert counters.published == len(lines) == 10
    assert all(MsResult.model_validate_json(line).status.value == "OK" for line in lines)


def test_shadow_http_posts_end_to_end(
    make_settings: Callable[..., ServiceSettings],
    replay: Callable[[str], tuple[Pipeline, FixtureSource, StateStore]],
) -> None:
    receiver = Receiver()
    settings = make_settings(mode="shadow", publisher="http", publisher_url=URL)
    publisher = build_publisher(
        settings, client=httpx.Client(transport=httpx.MockTransport(receiver))
    )
    pipeline, source, _ = replay("ready_sequence.jsonl")
    dispatcher = OutboxDispatcher(Outbox(":memory:"), publisher)
    counters = run_worker(source, pipeline, dispatcher)
    dispatcher.close()
    assert len(receiver.keys) == counters.published == 10


# --- Потоки фикстур с реальным пайплайном ------------------------------------------------


def test_contour_stream_counts_and_no_duplicates(
    replay: Callable[[str], tuple[Pipeline, FixtureSource, StateStore]], tmp_path: Path
) -> None:
    receiver = Receiver()
    pipeline, source, _ = replay("contour.jsonl")
    dispatcher = OutboxDispatcher(Outbox(tmp_path / "o.sqlite"), receiver.publisher())
    counters = run_worker(source, pipeline, dispatcher)
    dispatcher.close()
    # По EXPECTED.md: OK в строках 0, 6 и 8/0; один DUPLICATE (строка 7, не публикуется);
    # восемь NO_SIGNAL — они тоже публикуются (publish=True) со статусом NO_SIGNAL.
    assert counters.lines == 9
    assert counters.items == 12
    assert counters.published == 11
    assert counters.duplicates == 1
    assert counters.no_signal == 8
    assert len(receiver.ok_keys) == 3
    assert counters.pipeline_failures == 0
    assert counters.sent == 0  # уже доставлено при enqueue
    assert counters.pending == 0
    # Ключ записи — delivery_key (для NO_SIGNAL включает status и reason). В строке 8 повторяются
    # WARMUP (BTC) и UNKNOWN_SYMBOL (DOGE) из строк 1 и 5 для того же окна: логически те же
    # результаты, поэтому из 11 публикаций получается 9 уникальных доставок.
    assert len(receiver.keys) == len(set(receiver.keys)) == row_count(tmp_path / "o.sqlite") == 9


def test_ready_sequence_all_published_once(
    replay: Callable[[str], tuple[Pipeline, FixtureSource, StateStore]], tmp_path: Path
) -> None:
    receiver = Receiver()
    pipeline, source, _ = replay("ready_sequence.jsonl")
    dispatcher = OutboxDispatcher(Outbox(tmp_path / "o.sqlite"), receiver.publisher())
    counters = run_worker(source, pipeline, dispatcher)
    assert counters.published == len(receiver.keys) == row_count(tmp_path / "o.sqlite") == 10
    assert len(set(receiver.keys)) == len(receiver.ok_keys) == 10
    # повторный прогон при сдвинутых часах: OK повторно не доставляются
    before = set(receiver.ok_keys)
    again = run_worker(source, pipeline, dispatcher)
    dispatcher.close()
    assert again.duplicates > 0
    assert receiver.ok_keys == list(before) or set(receiver.ok_keys) == before
    assert len(receiver.keys) == len(set(receiver.keys))


def test_run_worker_flushes_leftovers_at_the_end_of_a_pass(
    replay: Callable[[str], tuple[Pipeline, FixtureSource, StateStore]],
) -> None:
    receiver = Receiver()
    receiver.mode = "503"
    pipeline, source, _ = replay("ready_sequence.jsonl")
    dispatcher = OutboxDispatcher(Outbox(":memory:"), receiver.publisher())
    first = run_worker(source, pipeline, dispatcher)
    assert (first.published, first.pending, len(receiver.keys)) == (10, 10, 0)
    receiver.mode = "ok"
    second = run_worker(source, pipeline, dispatcher)  # всё дубликаты, flush досылает хвост
    assert second.sent == 10
    assert second.pending == 0
    assert len(set(receiver.ok_keys)) == len(receiver.ok_keys) == 10


def test_loop_mode_replays_until_should_stop(
    replay: Callable[[str], tuple[Pipeline, FixtureSource, StateStore]],
) -> None:
    pipeline, source, _ = replay("ready_sequence.jsonl")
    publisher = ScriptedPublisher()
    dispatcher = OutboxDispatcher(Outbox(":memory:"), publisher)
    stops = iter([False, True])
    sleeps: list[float] = []
    counters = run_worker(
        source,
        pipeline,
        dispatcher,
        once=False,
        should_stop=lambda: next(stops),
        sleep=sleeps.append,
        idle_s=0.25,
    )
    assert sleeps == [0.25]
    assert counters.lines == 20
    assert publisher.statuses.count("OK") == 10  # повтор не публикует вторые OK
    assert counters.duplicates > 0
    assert len(publisher.published) == len(set(publisher.published))


def test_pipeline_exception_does_not_kill_the_loop(
    replay: Callable[[str], tuple[Pipeline, FixtureSource, StateStore]],
) -> None:
    real, source, _ = replay("ready_sequence.jsonl")

    class Flaky:
        def __init__(self) -> None:
            self.calls = 0

        def process(self, raw: Any) -> Any:
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("boom")
            return real.process(raw)

    dispatcher = OutboxDispatcher(Outbox(":memory:"), ScriptedPublisher())
    counters = run_worker(source, cast("Pipeline", Flaky()), dispatcher)
    assert counters.lines == 10
    assert counters.pipeline_failures == 1
    assert counters.published == 9


def test_envelope_rejection_counts_as_no_signal(
    replay: Callable[[str], tuple[Pipeline, FixtureSource, StateStore]],
) -> None:
    pipeline, _, _ = replay("ready_sequence.jsonl")

    class Garbage:
        def read(self) -> Any:
            return iter(["not json", "{}"])

    dispatcher = OutboxDispatcher(Outbox(":memory:"), ScriptedPublisher())
    counters = run_worker(cast("Any", Garbage()), pipeline, dispatcher)
    assert (counters.lines, counters.items, counters.published, counters.no_signal) == (2, 0, 0, 2)


def test_outbox_error_propagates_from_worker(
    replay: Callable[[str], tuple[Pipeline, FixtureSource, StateStore]],
) -> None:
    pipeline, source, _ = replay("ready_sequence.jsonl")
    outbox = Outbox(":memory:")
    dispatcher = OutboxDispatcher(outbox, ScriptedPublisher())
    outbox.close()
    with pytest.raises(OutboxError):
        run_worker(source, pipeline, dispatcher)


# --- run_source --------------------------------------------------------------------------


def test_run_source_api_requires_url_and_credentials(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    settings = make_settings(
        source="api", source_url="https://ds.example", source_token=SecretStr("t")
    )
    with pytest.raises(ConfigError, match="source_url"):
        run_source(settings.model_copy(update={"source_url": None}), Path("x"))
    with pytest.raises(ConfigError, match="source_token"):
        run_source(settings.model_copy(update={"source_token": None}), Path("x"))


def test_run_source_errors(make_settings: Callable[..., ServiceSettings], tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="stream file not found"):
        run_source(make_settings(), tmp_path / "none.jsonl")
    empty = make_settings(artifacts_dir=tmp_path / "no-artifacts")
    with pytest.raises(ConfigError, match="no usable model"):
        run_source(empty, ROOT / "fixtures" / "streams" / "contour.jsonl")


def test_run_source_fixture_dry_run(
    make_settings: Callable[..., ServiceSettings], tmp_path: Path
) -> None:
    settings = make_settings(mode="dry_run")
    stream = ROOT / "fixtures" / "streams" / "contour.jsonl"
    counters = run_source(settings, stream)
    assert (counters.published, counters.duplicates, counters.pending) == (11, 1, 0)
    out = settings.state_db.parent / "dry_run_results.jsonl"
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 9  # уникальные delivery_key, см. test_contour_stream_counts
    assert sum(json.loads(line)["status"] == "OK" for line in lines) == 3
    assert row_count(settings.state_db.with_suffix(".outbox.sqlite")) == 9
    run_source(settings, stream)  # новый запуск с той же БД состояния: новых доставок нет
    again_lines = out.read_text(encoding="utf-8").splitlines()
    assert again_lines == lines


# --- Сборка приложения -------------------------------------------------------------------


def _ready_body() -> bytes:
    return (ROOT / "fixtures" / "windows" / "ready.json").read_bytes()


def _metric(text: str, name: str) -> int:
    match = re.search(rf"^{name} (\d+)$", text, re.MULTILINE)
    assert match is not None, name
    return int(match.group(1))


def test_app_post_enqueues_and_delivers(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    receiver = Receiver()
    outbox = Outbox(":memory:")
    app = create_service_app(
        make_settings(),
        clock=FixedClock(ms_to_datetime(NOW_MS)),
        publisher=receiver.publisher(),
        outbox=outbox,
    )
    with TestClient(app) as client:
        response = client.post("/v1/windows", content=_ready_body())
        assert response.status_code == 200
        assert len(receiver.keys) == 1
        assert response.json()["results"][0]["processing_id"] == receiver.keys[0]
        again = client.post("/v1/windows", content=_ready_body())
        assert again.status_code == 200
        assert len(receiver.keys) == 1  # дубликат повторно не публикуется
        text = client.get("/metrics").text
        assert _metric(text, "ms_outbox_pending") == 0
        assert _metric(text, "ms_publish_errors_total") == 0
        assert _metric(text, "ms_published_total") == 1


def test_app_publish_outage_keeps_200_and_counts_errors(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    receiver = Receiver()
    receiver.mode = "503"
    app = create_service_app(
        make_settings(),
        clock=FixedClock(ms_to_datetime(NOW_MS)),
        publisher=receiver.publisher(),
        outbox=Outbox(":memory:"),
    )
    with TestClient(app) as client:
        assert client.post("/v1/windows", content=_ready_body()).status_code == 200
        text = client.get("/metrics").text
        assert _metric(text, "ms_outbox_pending") == 1
        assert _metric(text, "ms_publish_errors_total") == 1


def test_app_hook_storage_failure_still_200(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    outbox = Outbox(":memory:")
    app = create_service_app(
        make_settings(),
        clock=FixedClock(ms_to_datetime(NOW_MS)),
        publisher=ScriptedPublisher(),
        outbox=outbox,
    )
    with TestClient(app) as client:
        outbox.close()
        assert client.post("/v1/windows", content=_ready_body()).status_code == 200
        text = client.get("/metrics").text
        assert _metric(text, "ms_publish_errors_total") == 1
        assert _metric(text, "ms_outbox_pending") == 0  # недоступный outbox даёт 0


def test_app_startup_flushes_leftovers_and_shutdown_closes(
    make_settings: Callable[..., ServiceSettings], results: list[MsResult]
) -> None:
    receiver = Receiver()
    outbox = Outbox(":memory:")
    outbox.enqueue(results[0])
    publisher = receiver.publisher()
    app = create_service_app(
        make_settings(),
        clock=FixedClock(ms_to_datetime(NOW_MS)),
        publisher=publisher,
        outbox=outbox,
    )
    with TestClient(app):
        assert receiver.keys == [results[0].processing_id]
    with pytest.raises(OutboxError):
        outbox.pending_count()


def test_app_startup_survives_flush_failure(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    outbox = Outbox(":memory:")
    app = create_service_app(
        make_settings(),
        clock=FixedClock(ms_to_datetime(NOW_MS)),
        publisher=ScriptedPublisher(),
        outbox=outbox,
    )
    outbox.close()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200


def test_app_default_wiring_uses_state_db_outbox_and_shadow_publisher(
    make_settings: Callable[..., ServiceSettings], tmp_path: Path
) -> None:
    settings = make_settings(mode="shadow", publisher="file")
    app = create_service_app(settings, clock=FixedClock(ms_to_datetime(NOW_MS)))
    with TestClient(app) as client:
        assert client.post("/v1/windows", content=_ready_body()).status_code == 200
    out = settings.state_db.parent / "dry_run_results.jsonl"
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "OK"
    assert row_count(settings.state_db.with_suffix(".outbox.sqlite")) == 1


def test_secret_never_in_dispatcher_artifacts(
    results: list[MsResult], caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    token = "TOKEN_zz_91f3c"  # noqa: S105
    receiver = Receiver()
    receiver.mode = "503"
    publisher = HttpPublisher(
        URL,
        token=SecretStr(token),
        client=httpx.Client(transport=httpx.MockTransport(receiver)),
        policy=RetryPolicy(max_attempts=2, max_elapsed_s=9.0),
        sleep=lambda _s: None,
    )
    path = tmp_path / "o.sqlite"
    dispatcher = OutboxDispatcher(Outbox(path), publisher)
    with caplog.at_level(logging.DEBUG):
        dispatcher.enqueue(results[0])
    dispatcher.close()
    assert token not in caplog.text
    assert token.encode() not in path.read_bytes()


# --- Ключи доставки, dead-записи, устаревшие снапшоты, фоновый flush ---------------------


def test_model_error_then_ok_with_same_processing_id_are_both_delivered(
    results: list[MsResult], as_no_signal: Callable[[MsResult, str], MsResult]
) -> None:
    ok = results[0]
    failed = as_no_signal(ok, "MODEL_ERROR")
    receiver = Receiver()
    dispatcher = OutboxDispatcher(Outbox(":memory:"), receiver.publisher())
    dispatcher.enqueue(failed)
    dispatcher.enqueue(ok)
    dispatcher.enqueue(failed)  # тот же логический результат повторно не шлётся
    dispatcher.enqueue(ok)
    assert receiver.keys == [f"{ok.processing_id}:NO_SIGNAL:MODEL_ERROR", ok.processing_id]
    assert receiver.ok_keys == [ok.processing_id]  # для OK в заголовке чистый processing_id
    assert dispatcher.pending_count() == 0


def test_fatal_row_goes_dead_after_max_fatal_attempts_and_is_logged_once(
    results: list[MsResult], caplog: pytest.LogCaptureFixture
) -> None:
    receiver = Receiver()
    receiver.reject = {results[0].processing_id}
    dispatcher = OutboxDispatcher(Outbox(":memory:"), receiver.publisher(), max_fatal_attempts=3)
    with caplog.at_level(logging.DEBUG):
        dispatcher.enqueue(results[0])  # попытка 1
        dispatcher.enqueue(results[1])
        assert dispatcher.flush().failed == 1  # попытка 2
        report = dispatcher.flush()  # попытка 3 -> dead
        assert (report.failed, report.pending) == (1, 0)
        assert dispatcher.dead_count() == 1
        calls = receiver.calls
        assert dispatcher.flush() == type(report)(0, 0, 0)  # отправлять больше нечего
        assert receiver.calls == calls
    assert [r.getMessage() for r in caplog.records].count("publish.dead") == 1
    assert receiver.keys == [results[1].processing_id]


def test_outage_failures_never_make_a_row_dead(results: list[MsResult]) -> None:
    receiver = Receiver()
    receiver.mode = "503"
    dispatcher = OutboxDispatcher(Outbox(":memory:"), receiver.publisher(), max_fatal_attempts=1)
    dispatcher.enqueue(results[0])
    for _ in range(3):
        dispatcher.flush()
    assert (dispatcher.pending_count(), dispatcher.dead_count()) == (1, 0)


def test_invalid_stored_payload_goes_dead(results: list[MsResult]) -> None:
    outbox = Outbox(":memory:")
    outbox.enqueue(results[0])
    assert outbox._conn is not None
    outbox._conn.execute("UPDATE outbox SET payload_json = 'garbage'")
    dispatcher = OutboxDispatcher(outbox, ScriptedPublisher(), max_fatal_attempts=2)
    dispatcher.flush()
    assert dispatcher.dead_count() == 0
    dispatcher.flush()
    assert (dispatcher.pending_count(), dispatcher.dead_count()) == (0, 1)


def test_max_fatal_attempts_validated() -> None:
    with pytest.raises(ValueError, match="max_fatal_attempts"):
        OutboxDispatcher(Outbox(":memory:"), ScriptedPublisher(), max_fatal_attempts=0)


def test_flush_rechecks_rows_of_a_stale_snapshot(
    results: list[MsResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    receiver = Receiver()
    receiver.mode = "503"
    outbox = Outbox(":memory:")
    dispatcher = OutboxDispatcher(outbox, receiver.publisher())
    dispatcher.enqueue(results[0])
    dispatcher.enqueue(results[1])
    receiver.mode = "ok"
    snapshot = outbox.pending(10)
    outbox.mark_sent(snapshot[0].delivery_key)  # запись успел доставить «другой поток»
    monkeypatch.setattr(outbox, "pending", lambda limit=100: snapshot)
    report = dispatcher.flush()
    assert report.sent == 1
    assert receiver.keys == [results[1].processing_id]


def test_http_idempotency_key_is_delivery_key(
    results: list[MsResult], as_no_signal: Callable[[MsResult, str], MsResult]
) -> None:
    receiver = Receiver()
    publisher = receiver.publisher()
    publisher.publish(results[0])
    publisher.publish(as_no_signal(results[0], "WARMUP"))
    assert receiver.keys == [
        results[0].processing_id,
        f"{results[0].processing_id}:NO_SIGNAL:WARMUP",
    ]


def test_app_periodic_flush_delivers_backlog_without_restart(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    receiver = Receiver()
    receiver.mode = "drop"
    app = create_service_app(
        make_settings(),
        clock=FixedClock(ms_to_datetime(NOW_MS)),
        publisher=receiver.publisher(),
        outbox=Outbox(":memory:"),
        flush_interval_s=0.02,
    )
    with TestClient(app) as client:
        assert client.post("/v1/windows", content=_ready_body()).status_code == 200
        assert _metric(client.get("/metrics").text, "ms_outbox_pending") == 1
        receiver.mode = "ok"
        for _ in range(200):
            if receiver.keys:
                break
            threading.Event().wait(0.02)
        assert len(receiver.keys) == 1
        assert _metric(client.get("/metrics").text, "ms_outbox_pending") == 0


def test_app_periodic_flush_survives_failing_passes_and_stops_on_shutdown(
    make_settings: Callable[..., ServiceSettings], caplog: pytest.LogCaptureFixture
) -> None:
    outbox = Outbox(":memory:")
    app = create_service_app(
        make_settings(),
        clock=FixedClock(ms_to_datetime(NOW_MS)),
        publisher=ScriptedPublisher(),
        outbox=outbox,
        flush_interval_s=0.01,
    )
    with caplog.at_level(logging.WARNING), TestClient(app) as client:
        outbox.close()  # теперь каждый периодический flush бросает OutboxError
        for _ in range(200):
            if (
                sum(
                    r.getMessage().startswith("worker.periodic_flush_failed")
                    for r in caplog.records
                )
                >= 2
            ):
                break
            threading.Event().wait(0.01)
        assert client.get("/health").status_code == 200
    failures = [r for r in caplog.records if r.getMessage().startswith("worker.periodic_flush")]
    assert len(failures) >= 2  # цикл продолжился после первой ошибки


@pytest.mark.parametrize("interval", [0.0, -1.0, float("nan")])
def test_flush_interval_validated(
    make_settings: Callable[..., ServiceSettings], interval: float
) -> None:
    with pytest.raises(ConfigError, match="flush_interval_s"):
        create_service_app(make_settings(), outbox=Outbox(":memory:"), flush_interval_s=interval)


def test_app_dead_metric_and_no_periodic_flush(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    receiver = Receiver()
    receiver.mode = "reject"
    app = create_service_app(
        make_settings(),
        clock=FixedClock(ms_to_datetime(NOW_MS)),
        publisher=receiver.publisher(),
        outbox=Outbox(":memory:"),
        flush_interval_s=None,
        max_fatal_attempts=1,
    )
    with TestClient(app) as client:
        assert client.post("/v1/windows", content=_ready_body()).status_code == 200
        text = client.get("/metrics").text
        assert _metric(text, "ms_outbox_dead") == 1
        assert _metric(text, "ms_outbox_pending") == 0
        assert _metric(text, "ms_publish_errors_total") == 1


# --- Сверка state -> outbox --------------------------------------------------------------


def _store_without_outbox(settings: ServiceSettings) -> MsResult:
    """Записать ``ready.json`` только в state DB: имитация сбоя до постановки в outbox."""
    with StateStore(settings.state_db) as store:
        pipeline = Pipeline(
            artifacts_dir=settings.artifacts_dir,
            state=store,
            clock=FixedClock(ms_to_datetime(NOW_MS)),
            allowed_symbols=settings.allowed_symbols,
            max_staleness_s=settings.max_staleness_s,
        )
        item = pipeline.process(_ready_body()).items[0]
    assert item.publish
    assert item.result is not None
    return item.result


def test_reconcile_enqueues_stored_results_missing_in_outbox(
    make_settings: Callable[..., ServiceSettings], results: list[MsResult]
) -> None:
    settings = make_settings()
    stored = _store_without_outbox(settings)
    receiver = Receiver()
    dispatcher = OutboxDispatcher(Outbox(":memory:"), receiver.publisher())
    with StateStore(settings.state_db) as store:
        assert dispatcher.reconcile(store) == 1
        assert dispatcher.reconcile(store) == 0
    assert dispatcher.pending_count() == 1
    assert dispatcher.flush().sent == 1
    assert receiver.keys == [stored.processing_id]
    dispatcher.close()


def test_reconcile_skips_unreadable_stored_payload(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    settings = make_settings()
    _store_without_outbox(settings)
    conn = sqlite3.connect(settings.state_db)
    conn.execute("UPDATE processed SET result_json = '{broken'")
    conn.commit()
    conn.close()
    dispatcher = OutboxDispatcher(Outbox(":memory:"), ScriptedPublisher())
    with StateStore(settings.state_db) as store:
        assert dispatcher.reconcile(store) == 0
    dispatcher.close()


def test_app_restart_reconciles_lost_result_and_never_resends(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    """Сбой между БД: результат в state, но не в outbox. 1-й старт доставит, 2-й — нет."""
    settings = make_settings()
    stored = _store_without_outbox(settings)
    receiver = Receiver()
    clock = FixedClock(ms_to_datetime(NOW_MS))

    first = create_service_app(settings, clock=clock, publisher=receiver.publisher())
    with TestClient(first) as client:
        assert receiver.keys == [stored.processing_id]
        replay = client.post("/v1/windows", content=_ready_body()).json()
        assert replay["items"][0]["duplicate"] is True
        assert _metric(client.get("/metrics").text, "ms_outbox_pending") == 0
    assert row_count(settings.state_db.with_suffix(".outbox.sqlite")) == 1

    second = create_service_app(settings, clock=clock, publisher=receiver.publisher())
    with TestClient(second):
        pass
    assert receiver.keys == [stored.processing_id]  # по-прежнему ровно одна доставка
    assert row_count(settings.state_db.with_suffix(".outbox.sqlite")) == 1


def test_run_source_reconciles_before_the_pass(
    make_settings: Callable[..., ServiceSettings], tmp_path: Path
) -> None:
    settings = make_settings(mode="dry_run", publisher="file")
    stored = _store_without_outbox(settings)
    run_source(settings, STREAMS_DIR / "ready_sequence.jsonl", once=True)
    out = settings.state_db.parent / "dry_run_results.jsonl"
    ids = [json.loads(line)["processing_id"] for line in out.read_text("utf-8").splitlines()]
    assert ids.count(stored.processing_id) == 1
    assert len(ids) == len(set(ids))


# --- Фабрика без аргументов --------------------------------------------------------------


def _env(monkeypatch: pytest.MonkeyPatch, settings: ServiceSettings, **extra: str) -> None:
    for key, value in {
        "MS_ARTIFACTS_DIR": str(settings.artifacts_dir),
        "MS_STATE_DB": str(settings.state_db),
        "MS_ALLOWED_SYMBOLS": "BTCUSDT,ETHUSDT",
        "MS_MODE": "dry_run",
        "MS_PUBLISHER": "file",
        **extra,
    }.items():
        monkeypatch.setenv(key, value)


def test_service_app_from_env_reads_only_env_and_is_ready(
    make_settings: Callable[..., ServiceSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    _env(monkeypatch, make_settings())
    with TestClient(service_app_from_env()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.get("/v1/models").json()[0]["task"] == "direction_state"


def test_service_app_from_env_without_model_is_503_not_a_crash(
    make_settings: Callable[..., ServiceSettings],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = make_settings()
    _env(monkeypatch, settings, MS_ARTIFACTS_DIR=str(tmp_path / "no-artifacts"))
    with TestClient(service_app_from_env()) as client:
        assert client.get("/health").status_code == 200
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["reasons"] == ["model_unavailable:direction_state/1m"]
        assert client.get("/metrics").status_code == 200
        out = client.post("/v1/windows", content=_ready_body()).json()
        assert out["results"][0]["status"] == "NO_SIGNAL"  # системные часы: фикстура STALE
