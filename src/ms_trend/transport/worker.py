"""Связка компонентов: диспетчер outbox, цикл воркера и приложение сервиса с outbox.

Поток данных: результат с ``publish=True`` СНАЧАЛА надёжно сохраняется в outbox, затем сразу
отправляется. При неудаче строка остаётся в ожидании; позже её досылают ``flush`` и
``flush_on_start``. Доставка — at-least-once, получатель дедуплицирует по ``Idempotency-Key``
(= ``delivery_key`` из outbox, совпадающему с ``processing_id`` для ``OK``; см. ``outbox``).
На шаге до outbox есть зазор: падение после записи ``OK`` в хранилище состояния и до ``enqueue``
потеряло бы результат. При старте этот зазор закрывает :meth:`OutboxDispatcher.reconcile`: он
добавляет в outbox все сохранённые результаты, о которых outbox ещё не знает
(``INSERT OR IGNORE``; уже отправленные строки сохраняются, поэтому повторной доставки не будет).

Проектные решения:

* ``enqueue`` отправляет только ту строку, которую сам записал, а не весь бэклог — чтобы один
  запрос не платил за N старых строк во время сбоя получателя. Уже поставленные строки повторно
  им не отправляются. Отправка выполняется синхронно в потоке вызывающего (запроса) и может
  блокироваться до бюджета повторов (``MS_RETRY_MAX_ELAPSED_S``); бэклог досылается фоновой
  задачей в lifespan приложения.
* Строка, которую получатель окончательно отклонил (неповторяемый 4xx или битый сохранённый
  payload), помечается как dead после ``max_fatal_attempts`` таких отказов: она покидает бэклог
  и один раз логируется.
* Перед отправкой строка перепроверяется в outbox (``is_pending``), чтобы устаревший снимок
  ``pending`` не отправил повторно строку, уже доставленную другим потоком.
* ``flush`` обходит бэклог от старых к новым. Фатальный отказ (неповторяемый 4xx) фиксируется, и
  проход продолжается; исчерпание повторов (получатель недоступен) прерывает проход, чтобы не
  жечь бюджет повторов на каждой оставшейся строке. Они остаются в ожидании.
* Диспетчер владеет публикатором и outbox и закрывает оба в :meth:`close`.
* Ошибки публикации не пробрасываются вызывающему ``enqueue``; ошибки хранилища outbox — да.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import signal
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from ms_trend.core.config import ServiceSettings
from ms_trend.core.errors import ConfigError, MarketScreenerError, PublishError
from ms_trend.core.types import ResultStatus
from ms_trend.evaluation.online_paper import OnlinePaperTrader
from ms_trend.service.app import build_pipeline, create_app, model_problems
from ms_trend.service.clock import ReplayClock, SystemClock
from ms_trend.service.contract import MsResult
from ms_trend.service.logging_json import install_service_logging
from ms_trend.service.metrics import ServiceMetrics
from ms_trend.service.state import StateStore
from ms_trend.transport.live_status import (
    LiveMonitor,
    StatusServer,
    rd_provenance_summary,
    snapshot_path,
)
from ms_trend.transport.outbox import Outbox, OutboxItem, delivery_key, outbox_path
from ms_trend.transport.publishers import ResultPublisher, build_publisher
from ms_trend.transport.recorder import PollRecorder
from ms_trend.transport.retry import FatalPublishError, RetryExhaustedError
from ms_trend.transport.sources import (
    ApiSource,
    ApiSourceConfig,
    FixtureSource,
    stream_start,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path
    from types import FrameType

    import httpx
    from fastapi import FastAPI

    from ms_trend.core.protocols import Clock
    from ms_trend.service.pipeline import Pipeline, PipelineOutcome
    from ms_trend.transport.sources import WindowSource

_log = logging.getLogger(__name__)

FLUSH_LIMIT: Final = 1000
MAX_FATAL_ATTEMPTS: Final = 3
FLUSH_INTERVAL_S: Final = 5.0
_IDLE_S: Final = 1.0
_BAR_MS: Final = 60_000
_SAFE_SYMBOL: Final = re.compile(r"^[A-Za-z0-9._-]{1,32}$")
_SAFE_STATE: Final = re.compile(r"^[A-Z_]{1,16}$")
__all__ = [
    "FlushReport",
    "OutboxDispatcher",
    "WorkerCounters",
    "build_publisher",
    "create_service_app",
    "run_source",
    "run_worker",
    "service_app_from_env",
]


class _Outcome(Enum):
    SENT = "sent"
    FAILED = "failed"
    OUTAGE = "outage"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class FlushReport:
    """Результат одного прохода flush; ``pending`` — размер outbox после прохода."""

    sent: int
    failed: int
    pending: int


@dataclass(slots=True)
class WorkerCounters:
    """Итоги запуска воркера. ``pending`` — размер outbox в конце работы."""

    lines: int = 0
    items: int = 0
    published: int = 0
    duplicates: int = 0
    no_signal: int = 0
    pipeline_failures: int = 0
    sent: int = 0
    failed: int = 0
    pending: int = 0


class OutboxDispatcher:
    """Сохраняет результаты в outbox и доставляет их через публикатор. Потокобезопасен."""

    def __init__(
        self,
        outbox: Outbox,
        publisher: ResultPublisher,
        *,
        on_publish_error: Callable[[], None] | None = None,
        max_fatal_attempts: int = MAX_FATAL_ATTEMPTS,
    ) -> None:
        if max_fatal_attempts < 1:
            msg = "max_fatal_attempts must be >= 1"
            raise ValueError(msg)
        self._max_fatal = max_fatal_attempts
        self._outbox = outbox
        self._publisher = publisher
        self._on_error = on_publish_error
        self._lock = threading.Lock()
        self._inflight: set[str] = set()

    def enqueue(self, result: MsResult) -> None:
        """Записать ``result`` и один раз попробовать отправить. Бросает только ошибки outbox."""
        if not self._outbox.enqueue(result):
            return
        item = OutboxItem(
            delivery_key(result), result.processing_id, result.model_dump_json(), "", 0, None
        )
        self._send(item)

    def flush(self, limit: int = FLUSH_LIMIT) -> FlushReport:
        """Отправить ожидающие строки от старых к новым; правило остановки — в докстринге модуля."""
        sent = 0
        failed = 0
        for item in self._outbox.pending(limit):
            outcome = self._send(item)
            if outcome is _Outcome.SENT:
                sent += 1
            elif outcome is not _Outcome.SKIPPED:
                failed += 1
                if outcome is _Outcome.OUTAGE:
                    break
        return FlushReport(sent, failed, self._outbox.pending_count())

    def reconcile(self, store: StateStore) -> int:
        """Поставить в outbox сохранённые ``OK``-результаты, которых там нет; вернуть их число.

        Закрывает зазор между хранилищем состояния и outbox (падение между ``put_if_absent`` и
        ``enqueue``). Строки, уже имеющиеся в outbox (pending, sent или dead), не трогаются,
        поэтому рестарт не приводит к повторной доставке. Нечитаемый payload логируется и
        пропускается. Отправка здесь не выполняется — доставляет ``flush``.
        """
        added = 0
        for stored in store.iter_results():
            try:
                result = MsResult.model_validate_json(stored.result_json)
            except ValidationError:
                _log.error(
                    "worker.reconcile_invalid_payload",
                    extra={"event": "worker.reconcile_invalid_payload"},
                )
                continue
            if self._outbox.enqueue(result):
                added += 1
        if added:
            _log.warning(
                "worker.reconciled",
                extra={"event": "worker.reconciled", "count": added},
            )
        return added

    def flush_on_start(self) -> FlushReport:
        """Дослать то, что осталось в ожидании от предыдущего запуска."""
        return self.flush()

    def pending_count(self) -> int:
        """Строки, ожидающие доставки."""
        return self._outbox.pending_count()

    def dead_count(self) -> int:
        """Строки, по которым прекращены попытки после серии неповторяемых отказов."""
        return self._outbox.dead_count()

    def close(self) -> None:
        """Закрыть публикатор и outbox."""
        try:
            self._publisher.close()
        finally:
            self._outbox.close()

    # --- внутренние методы ------------------------------------------------------------------

    def _send(self, item: OutboxItem) -> _Outcome:
        with self._lock:
            if item.delivery_key in self._inflight:
                return _Outcome.SKIPPED
            self._inflight.add(item.delivery_key)
        try:
            if not self._outbox.is_pending(item.delivery_key):
                return _Outcome.SKIPPED
            return self._deliver(item)
        finally:
            with self._lock:
                self._inflight.discard(item.delivery_key)

    def _deliver(self, item: OutboxItem) -> _Outcome:
        try:
            result = MsResult.model_validate_json(item.payload_json)
        except ValidationError:
            self._fail(item, "stored payload is not a valid ms-result.v1", fatal=True)
            return _Outcome.FAILED
        try:
            self._publisher.publish(result)
        except PublishError as exc:
            self._fail(
                item, f"{type(exc).__name__}: {exc}", fatal=isinstance(exc, FatalPublishError)
            )
            return _Outcome.OUTAGE if isinstance(exc, RetryExhaustedError) else _Outcome.FAILED
        self._outbox.mark_sent(item.delivery_key)
        return _Outcome.SENT

    def _fail(self, item: OutboxItem, error: str, *, fatal: bool = False) -> None:
        fatal_attempts = self._outbox.mark_failed(item.delivery_key, error, fatal=fatal)
        if self._on_error is not None:
            self._on_error()
        _log.warning(
            "publish.failed",
            extra={
                "event": "publish.failed",
                "processing_id": item.processing_id,
                "reason": error.split(":", 1)[0],
            },
        )
        if fatal and fatal_attempts >= self._max_fatal:
            self._outbox.mark_dead(item.delivery_key)
            _log.error(
                "publish.dead",
                extra={
                    "event": "publish.dead",
                    "processing_id": item.processing_id,
                    "reason": error.split(":", 1)[0],
                },
            )


def run_worker(  # noqa: PLR0913 # явная передача зависимостей
    source: WindowSource,
    pipeline: Pipeline,
    dispatcher: OutboxDispatcher,
    *,
    once: bool = True,
    should_stop: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    idle_s: float = _IDLE_S,
    on_outcome: Callable[[str, PipelineOutcome], None] | None = None,
) -> WorkerCounters:
    """Прогнать все строки источника через пайплайн и передать публикуемые результаты диспетчеру.

    При ``once=True`` выполняется один проход; иначе источник опрашивается, пока ``should_stop``
    не вернёт true (проверяется после каждого прохода, пауза ``idle_s`` между проходами).
    Исключение пайплайна логируется и учитывается, цикл продолжается; ошибка хранилища outbox
    пробрасывается наверх. ``on_outcome(raw, outcome)`` получает каждую обработанную строку
    (хук наблюдаемости; не должен выбрасывать исключений).
    """
    counters = WorkerCounters()
    while True:
        for raw in source.read():
            _process_line(raw, pipeline, dispatcher, counters, on_outcome)
        report = dispatcher.flush()
        counters.sent += report.sent
        counters.failed += report.failed
        if once or (should_stop is not None and should_stop()):
            break
        sleep(idle_s)
    counters.pending = dispatcher.pending_count()
    return counters


def _process_line(
    raw: str,
    pipeline: Pipeline,
    dispatcher: OutboxDispatcher,
    counters: WorkerCounters,
    on_outcome: Callable[[str, PipelineOutcome], None] | None = None,
) -> None:
    counters.lines += 1
    try:
        outcome = pipeline.process(raw)
    except Exception as exc:  # цикл должен пережить битую строку
        counters.pipeline_failures += 1
        _log.error("worker.pipeline_failure exc=%s", type(exc).__name__)
        return
    if on_outcome is not None:
        on_outcome(raw, outcome)
    if not outcome.items:
        counters.no_signal += 1
        return
    for item in outcome.items:
        counters.items += 1
        if item.duplicate:
            counters.duplicates += 1
        elif item.result is None or item.result.status is ResultStatus.NO_SIGNAL:
            counters.no_signal += 1
        if item.publish and item.result is not None:
            counters.published += 1
            dispatcher.enqueue(item.result)


def run_source(  # noqa: PLR0913 # явная передача зависимостей для тестов
    settings: ServiceSettings,
    stream: Path,
    *,
    once: bool = True,
    should_stop: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] | None = None,
    client: httpx.Client | None = None,
) -> WorkerCounters:
    """Запустить воркер для ``settings.source``: хранилище состояния, пайплайн, outbox, публикатор.

    ``fixture`` проигрывает ``stream`` на :class:`ReplayClock`. ``api`` опрашивает
    ``MS_SOURCE_URL`` по системным часам (:class:`SystemClock`) каждые ``MS_SOURCE_POLL_S``
    секунд и записывает ответы; при ``once=False`` работает до SIGTERM/SIGINT (или
    ``should_stop``). Выбрасывает :class:`ConfigError` при отсутствии файла потока, битых
    настройках API, отклонённых учётных данных или отсутствии рабочей модели. ``sleep`` и
    ``client`` — тестовые хуки для API-источника.
    """
    if settings.source == "api":
        return _run_api(settings, once, should_stop, sleep, client)
    if not stream.is_file():
        msg = f"stream file not found: {stream}"
        raise ConfigError(msg)
    clock = ReplayClock(stream_start(stream))
    return _run_pipeline(settings, clock, FixtureSource(stream, clock), once=once)


def _run_pipeline(  # noqa: PLR0913 # общая обвязка для обеих веток источников
    settings: ServiceSettings,
    clock: Clock,
    source: WindowSource,
    *,
    once: bool,
    should_stop: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    idle_s: float = _IDLE_S,
    on_outcome: Callable[[str, PipelineOutcome], None] | None = None,
) -> WorkerCounters:
    settings.state_db.parent.mkdir(parents=True, exist_ok=True)
    with StateStore(settings.state_db) as store:
        pipeline = build_pipeline(settings, store, clock)
        problems = model_problems(pipeline)
        if problems:
            msg = f"no usable model: {', '.join(problems)}"
            raise ConfigError(msg)
        dispatcher = OutboxDispatcher(
            Outbox(outbox_path(settings.state_db)), build_publisher(settings)
        )
        try:
            dispatcher.reconcile(store)
            dispatcher.flush_on_start()
            return run_worker(
                source,
                pipeline,
                dispatcher,
                once=once,
                should_stop=should_stop,
                sleep=sleep,
                idle_s=idle_s,
                on_outcome=on_outcome,
            )
        finally:
            dispatcher.close()


def _run_api(
    settings: ServiceSettings,
    once: bool,  # внутренний помощник run_source
    should_stop: Callable[[], bool] | None,
    sleep: Callable[[float], None] | None,
    client: httpx.Client | None,
) -> WorkerCounters:
    config = ApiSourceConfig.from_settings(settings)
    install_service_logging(settings.log_level, settings.log_format, _source_secrets(settings))
    recorder = (
        None if settings.source_record_dir is None else PollRecorder(settings.source_record_dir)
    )
    clock = SystemClock()
    stop = threading.Event()

    def interruptible_sleep(seconds: float) -> None:
        stop.wait(seconds)  # завершается досрочно при SIGTERM

    wait = sleep if sleep is not None else interruptible_sleep
    source = ApiSource(
        config,
        client=client,
        clock=clock,
        sleep=wait,
        recorder=recorder,
        should_stop=stop.is_set,
    )
    guarded = _Stoppable(source, stop, should_stop)
    log_window = _window_logger(source)
    monitor = LiveMonitor(
        clock=clock,
        trader=OnlinePaperTrader(source=settings.status_kind),
        kind=settings.status_kind,
        url=settings.source_url,
        poll_stats=source.stats,
        snapshot=snapshot_path(settings.state_db),
    )

    def on_outcome(raw: str, outcome: PipelineOutcome) -> None:
        log_window(raw, outcome)
        monitor.observe(raw, outcome, source.last_receive_ts_ms)

    server = _start_status_server(settings, monitor)
    with _stop_on_signals(stop, enabled=not once and should_stop is None):
        try:
            return _run_pipeline(
                settings,
                clock,
                guarded,
                once=once,
                should_stop=guarded.stopped,
                sleep=wait,
                idle_s=settings.source_poll_s,
                on_outcome=on_outcome,
            )
        finally:
            if server is not None:
                server.stop()
            monitor.write_snapshot()
            source.close()


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _start_status_server(settings: ServiceSettings, monitor: LiveMonitor) -> StatusServer | None:
    """Запустить read-only сервер статуса, если задан ``MS_STATUS_PORT``."""
    if settings.status_port is None:
        return None
    try:
        server = StatusServer(monitor, settings.status_host, settings.status_port)
    except OSError as exc:
        msg = f"cannot bind the status port {settings.status_port}: {type(exc).__name__}"
        raise ConfigError(msg) from exc
    if not _is_loopback(settings.status_host):
        _log.warning(
            "live.status_not_loopback",
            extra={"event": "live.status_not_loopback", "host": settings.status_host[:64]},
        )
    server.start()
    _log.info("live.status_listening", extra={"event": "live.status_listening"})
    return server


class _Stoppable:
    """Обёртка источника: после остановки ``read`` ничего не отдаёт (без опроса на SIGTERM)."""

    def __init__(
        self, source: ApiSource, stop: threading.Event, should_stop: Callable[[], bool] | None
    ) -> None:
        self._source = source
        self._stop = stop
        self._external = should_stop

    def stopped(self) -> bool:
        return self._stop.is_set() or (self._external is not None and self._external())

    def read(self) -> Iterator[str]:
        if self._stop.is_set():
            return iter(())
        return self._source.read()

    def __iter__(self) -> Iterator[str]:
        return self.read()


class _stop_on_signals:  # noqa: N801 # контекстный менеджер, используемый как функция
    """Выставляет ``stop`` по SIGTERM/SIGINT (только главный поток); восстанавливает обработчики."""

    def __init__(self, stop: threading.Event, *, enabled: bool) -> None:
        self._stop = stop
        self._enabled = enabled and threading.current_thread() is threading.main_thread()
        self._previous: dict[int, object] = {}

    def _handler(self, _signum: int, _frame: FrameType | None) -> None:
        self._stop.set()

    def __enter__(self) -> None:
        if self._enabled:
            for signum in (signal.SIGTERM, signal.SIGINT):
                self._previous[signum] = signal.signal(signum, self._handler)

    def __exit__(self, *_exc: object) -> None:
        for signum, previous in self._previous.items():
            # ``None`` означает, что обработчик задан вне Python; ближайшее действие — SIG_DFL
            signal.signal(signum, signal.SIG_DFL if previous is None else previous)  # type: ignore[arg-type]


def _source_secrets(settings: ServiceSettings) -> tuple[str, ...]:
    values = [
        secret.get_secret_value()
        for secret in (settings.source_token, settings.source_password, settings.publisher_token)
        if secret is not None
    ]
    return tuple(sorted({value for value in values if value}, key=len, reverse=True))


def _window_logger(source: ApiSource) -> Callable[[str, PipelineOutcome], None]:
    """Хук логирования ``api.window``: возраст от закрытия = receive - windowEnd - 60 s."""

    def log(raw: str, outcome: PipelineOutcome) -> None:
        receive_ts = source.last_receive_ts_ms
        if outcome.envelope_reason is not None:
            _log.warning(
                "api.envelope_rejected",
                extra={"event": "api.envelope_rejected", "reason": outcome.envelope_reason.value},
            )
            return
        raw_items = _raw_items(raw)
        for item in outcome.items:
            raw_item = raw_items[item.item_index] if item.item_index < len(raw_items) else {}
            end = raw_item.get("windowEndTimestamp")
            state = raw_item.get("state")
            symbol = raw_item.get("symbol")
            end_ms = end if isinstance(end, int) and not isinstance(end, bool) else None
            age = None if end_ms is None or receive_ts is None else receive_ts - end_ms - _BAR_MS
            rd = rd_provenance_summary(raw_item)
            _log.info(
                "api.window",
                extra={
                    "event": "api.window",
                    "symbol": symbol
                    if isinstance(symbol, str) and _SAFE_SYMBOL.match(symbol)
                    else "?",
                    "window_end_ts": end_ms,
                    "age_from_close_ms": age,
                    "item_state": state
                    if isinstance(state, str) and _SAFE_STATE.match(state)
                    else "?",
                    "status": None if item.result is None else item.result.status.value,
                    "reason": None if item.reason is None else item.reason.value,
                    "rd_version": None if rd is None else rd["rd_version"],
                    "rd_observation_mode": None if rd is None else rd["observation_mode"],
                    "rd_delay_ms": None if rd is None else rd["last_bar_delay_ms"],
                    "rd_max_row_delay_ms": None if rd is None else rd["max_row_delay_ms"],
                },
            )

    return log


def _raw_items(raw: str) -> list[dict[str, object]]:
    try:
        payload: object = json.loads(raw)
    except ValueError:
        return []
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []
    return [item if isinstance(item, dict) else {} for item in items]


def create_service_app(  # noqa: PLR0913 # явная передача зависимостей
    settings: ServiceSettings,
    *,
    clock: Clock | None = None,
    pipeline: Pipeline | None = None,
    publisher: ResultPublisher | None = None,
    outbox: Outbox | None = None,
    outbox_file: Path | None = None,
    flush_interval_s: float | None = FLUSH_INTERVAL_S,
    max_fatal_attempts: int = MAX_FATAL_ATTEMPTS,
) -> FastAPI:
    """Приложение сервиса, чей ``publish_hook`` сохраняет результаты в outbox и доставляет их.

    По умолчанию публикатор создаётся через ``build_publisher(settings)``, а outbox открывается
    по ``outbox_path(settings.state_db)``. При старте досылаются ожидающие строки; при остановке
    диспетчер (а вместе с ним публикатор и outbox) закрывается. Во время работы приложения
    фоновая задача чистит бэклог каждые ``flush_interval_s`` секунд (``None`` отключает её);
    неудачный проход логируется, и задача продолжает работу. ``max_fatal_attempts`` задаёт число
    неповторяемых отказов, после которого строка помечается как dead.
    """
    if flush_interval_s is not None and not flush_interval_s > 0:
        msg = "flush_interval_s must be positive or None"
        raise ConfigError(msg)
    metrics = ServiceMetrics()
    dispatcher = OutboxDispatcher(
        Outbox(outbox_file if outbox_file is not None else outbox_path(settings.state_db))
        if outbox is None
        else outbox,
        build_publisher(settings) if publisher is None else publisher,
        on_publish_error=metrics.inc_publish_error,
        max_fatal_attempts=max_fatal_attempts,
    )
    app = create_app(
        settings,
        clock=clock,
        pipeline=pipeline,
        publish_hook=dispatcher.enqueue,
        metrics=metrics,
        outbox_pending=dispatcher.pending_count,
        outbox_dead=dispatcher.dead_count,
    )
    inner = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        task: asyncio.Task[None] | None = None
        try:
            async with inner(application):
                await _flush_on_start(dispatcher, _state_of(application))
                if flush_interval_s is not None:
                    task = asyncio.create_task(_flush_periodically(dispatcher, flush_interval_s))
                try:
                    yield
                finally:
                    if task is not None:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
        finally:
            dispatcher.close()

    app.router.lifespan_context = lifespan
    return app


async def _flush_periodically(dispatcher: OutboxDispatcher, interval_s: float) -> None:
    """Периодически чистить бэклог; сбой прохода логируется, останавливается только по отмене."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            await asyncio.to_thread(dispatcher.flush)
        except Exception as exc:  # цикл должен пережить неудачный проход
            _log.warning("worker.periodic_flush_failed exc=%s", type(exc).__name__)


def _state_of(application: FastAPI) -> StateStore | None:
    pipeline = application.state.ctx.pipeline
    return None if pipeline is None else pipeline._state  # публичного аксессора нет


async def _flush_on_start(dispatcher: OutboxDispatcher, store: StateStore | None) -> None:
    if store is not None:
        try:
            await asyncio.to_thread(dispatcher.reconcile, store)
        except MarketScreenerError as exc:
            _log.warning("worker.reconcile_failed exc=%s", type(exc).__name__)
    try:
        await asyncio.to_thread(dispatcher.flush_on_start)
    except MarketScreenerError as exc:
        _log.warning("worker.flush_on_start_failed exc=%s", type(exc).__name__)


def service_app_from_env() -> FastAPI:
    """Фабрика без аргументов для ``uvicorn --factory``: настройки берутся из ``MS_*`` env.

    Приложение подключено к outbox (``create_service_app``). Отсутствующая или битая модель не
    роняет процесс: ``/ready`` отвечает 503, а на окна выдаётся ``NO_SIGNAL``.
    """
    return create_service_app(ServiceSettings())
