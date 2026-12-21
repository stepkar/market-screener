"""In-process тест контура: воркер / сервис -> HttpPublisher -> mock-приёмник (без Docker).

Приёмник — ``deployment/mock_receiver/receiver.py`` за ``httpx.MockTransport``, входной поток —
``fixtures/streams/contour.jsonl``. Тот же сценарий в Docker — в ``test_contour.py`` (``e2e``).
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from fastapi.testclient import TestClient

from ms_trend.service.app import build_pipeline
from ms_trend.service.clock import ReplayClock
from ms_trend.service.state import StateStore
from ms_trend.transport.outbox import Outbox, outbox_path
from ms_trend.transport.publishers import HttpPublisher
from ms_trend.transport.retry import RetryPolicy
from ms_trend.transport.sources import FixtureSource, line_clock_target, stream_start
from ms_trend.transport.worker import (
    OutboxDispatcher,
    WorkerCounters,
    create_service_app,
    run_source,
    run_worker,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from e2e.conftest import Contour, Prepared, ReceiverLike
    from ms_trend.core.config import ServiceSettings

ENQUEUED = 11  # 12 элементов - 1 DUPLICATE; два NO_SIGNAL схлопываются в outbox по ключу
DELIVERED = 9


@pytest.fixture
def via_mock(monkeypatch: pytest.MonkeyPatch) -> Callable[[httpx.MockTransport], None]:
    """Направляет каждый ``httpx.Client`` издателя через ``transport``."""
    real = httpx.Client

    def install(transport: httpx.MockTransport) -> None:
        def factory(**kwargs: Any) -> httpx.Client:
            return real(transport=transport, **kwargs)

        monkeypatch.setattr(httpx, "Client", factory)

    return install


def _run_worker(
    settings: ServiceSettings,
    contour: type[Contour],
    transport: httpx.MockTransport,
) -> WorkerCounters:
    """Воркер с явной сборкой зависимостей: без реальных пауз между ретраями."""
    clock = ReplayClock(stream_start(contour.stream))
    with StateStore(settings.state_db) as store:
        pipeline = build_pipeline(settings, store, clock)
        publisher = HttpPublisher(
            contour.url,
            client=httpx.Client(transport=transport),
            policy=RetryPolicy(max_attempts=3, max_elapsed_s=5.0),
            sleep=lambda _s: None,
        )
        dispatcher = OutboxDispatcher(Outbox(outbox_path(settings.state_db)), publisher)
        try:
            return run_worker(FixtureSource(contour.stream, clock), pipeline, dispatcher)
        finally:
            dispatcher.close()


def test_worker_contour_matches_golden(
    prepared: Prepared,
    contour: type[Contour],
    via_mock: Callable[[httpx.MockTransport], None],
) -> None:
    receiver = contour.make_receiver()
    via_mock(contour.transport_for(receiver))
    counters = run_source(prepared.settings(), contour.stream)
    assert counters.published == ENQUEUED
    assert counters.duplicates == 1
    assert counters.failed == 0
    assert counters.pending == 0
    report = receiver.received()
    assert report["count"] == DELIVERED
    messages = contour.check_contour(report)
    contour.assert_matches_golden(messages)
    assert messages[0]["window_end_ts"] == "2026-01-01T01:22:00Z"


def test_mifi_signal_contour_delivers_only_ok_once(
    prepared: Prepared,
    contour: type[Contour],
    via_mock: Callable[[httpx.MockTransport], None],
) -> None:
    """``MS_OUTPUT_FORMAT=mifi-signal.v0``: приёмник получает ровно 3 OK-окна и ничего лишнего."""
    receiver = contour.make_receiver()
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response | None:
        seen.append(request)
        return None

    via_mock(contour.transport_for(receiver, fault=record))
    settings = prepared.settings(output_format="mifi-signal.v0")
    counters = run_source(settings, contour.stream)
    assert counters.published == ENQUEUED
    assert counters.failed == 0
    assert counters.pending == 0
    report = receiver.received()
    assert (report["count"], report["duplicates"], report["rejected"]) == (3, 0, 0)
    assert {r.headers["X-Schema-Version"] for r in seen} == {"mifi-signal.v0"}
    assert len(seen) == 3
    payloads = [entry["payload"] for entry in report["items"]]
    assert {p["contract_version"] for p in payloads} == {"mifi-signal.v0"}
    assert {p["status"] for p in payloads} == {"OK"}
    ok_golden = [m for m in contour.golden() if m["status"] == "OK"]
    # формат не меняет ключ идемпотентности: это по-прежнему processing_id из ms-result
    assert [e["idempotency_key"] for e in report["items"]] == [
        m["processing_id"] for m in ok_golden
    ]
    assert [p["processing_id"] for p in payloads] == [m["processing_id"] for m in ok_golden]
    again = run_source(settings, contour.stream)
    assert again.duplicates == 4
    assert receiver.received()["count"] == 3


def test_service_app_contour_matches_golden(prepared: Prepared, contour: type[Contour]) -> None:
    receiver = contour.make_receiver()
    settings = prepared.settings()
    clock = ReplayClock(stream_start(contour.stream))
    publisher = HttpPublisher(
        contour.url,
        client=httpx.Client(transport=contour.transport_for(receiver)),
        policy=RetryPolicy(max_attempts=3, max_elapsed_s=5.0),
        sleep=lambda _s: None,
    )
    app = create_service_app(settings, clock=clock, publisher=publisher, flush_interval_s=None)
    statuses: list[int] = []
    with TestClient(app) as client:
        for line in contour.stream.read_text(encoding="utf-8").splitlines():
            target = line_clock_target(line)
            assert target is not None
            if target > clock.now():
                clock.set(target)
            statuses.append(client.post("/v1/windows", content=line).status_code)
        metrics = client.get("/metrics").text
    assert statuses == [200] * 9
    assert "ms_outbox_pending 0" in metrics
    contour.assert_matches_golden(contour.check_contour(receiver.received()))


def test_second_pass_adds_nothing(
    prepared: Prepared,
    contour: type[Contour],
    via_mock: Callable[[httpx.MockTransport], None],
) -> None:
    """Повторный запуск с тем же state: новых сообщений и дубликатов на приёмнике нет."""
    receiver = contour.make_receiver()
    via_mock(contour.transport_for(receiver))
    settings = prepared.settings()
    run_source(settings, contour.stream)
    first = receiver.received()
    again = run_source(settings, contour.stream)
    second = receiver.received()
    assert again.duplicates == 4  # 3 OK-окна из хранилища состояния + duplicate_b
    assert second["count"] == first["count"] == DELIVERED
    assert second["duplicates"] == 0
    assert second["items"] == first["items"]


def test_lost_ack_is_deduplicated_by_receiver(prepared: Prepared, contour: type[Contour]) -> None:
    """Запрос дошёл, но ответ потерян (503): ретрай шлёт тот же ключ, приёмник оставляет один."""
    receiver = contour.make_receiver()
    lost: list[str] = []

    def lose_first_ack(request: httpx.Request) -> httpx.Response | None:
        key = request.headers["Idempotency-Key"]
        if lost:
            return None
        lost.append(key)
        receiver.handle_post(dict(request.headers), request.content)
        return httpx.Response(503)

    counters = _run_worker(
        prepared.settings(), contour, contour.transport_for(receiver, fault=lose_first_ack)
    )
    report = receiver.received()
    assert counters.pending == 0
    assert report["duplicates"] == 1  # повтор замечен и отброшен
    assert report["count"] == DELIVERED
    contour.assert_matches_golden([e["payload"] for e in report["items"]])


def test_receiver_outage_then_recovery_delivers_everything_once(
    prepared: Prepared, contour: type[Contour]
) -> None:
    """Приёмник недоступен (503): записи ждут в outbox, следующий запуск доставляет их по разу."""
    receiver = contour.make_receiver()
    settings = prepared.settings()
    down = _run_worker(
        settings, contour, contour.transport_for(receiver, fault=lambda _r: httpx.Response(503))
    )
    assert receiver.received()["count"] == 0
    assert down.pending > 0

    up = _run_worker(settings, contour, contour.transport_for(receiver))
    report = receiver.received()
    assert up.pending == 0
    assert report["count"] == DELIVERED
    assert report["duplicates"] == 0
    contour.assert_matches_golden([e["payload"] for e in report["items"]])


def test_contract_violation_is_not_retried(prepared: Prepared, contour: type[Contour]) -> None:
    """Приёмник требует токен (401): фатально, без ретраев в вызове, ничего не сохранено."""
    receiver: ReceiverLike = contour.make_receiver(token="secret")  # noqa: S106
    calls: list[str] = []

    def count(request: httpx.Request) -> httpx.Response | None:
        calls.append(request.headers["Idempotency-Key"])
        return None

    counters = _run_worker(
        prepared.settings(), contour, contour.transport_for(receiver, fault=count)
    )
    report = receiver.received()
    assert report["count"] == 0
    assert report["rejected"] == len(calls)
    # по вызову на постановку и финальный flush на запись; цикл ретраев дал бы 3 (max_attempts)
    assert set(Counter(calls).values()) == {2}
    assert len(set(calls)) == DELIVERED
    assert counters.failed >= DELIVERED
