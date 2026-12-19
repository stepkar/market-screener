"""Glue: outbox dispatcher, worker loop, and the service app wired to the outbox.

Flow: a result with ``publish=True`` is stored in the outbox FIRST (durable), then sent right away.
A failed send leaves the row pending; ``flush`` / ``flush_on_start`` retry it later. Delivery is
at-least-once, the receiver dedups by ``Idempotency-Key`` (= the outbox ``delivery_key``, which
is the ``processing_id`` for ``OK`` results; see ``outbox``). The step before the outbox has a gap:
a crash after the state store kept an ``OK`` result and before ``enqueue`` would lose it. Startup
closes the gap: :meth:`OutboxDispatcher.reconcile` enqueues every stored result the outbox does
not know (``INSERT OR IGNORE``; rows already sent are kept, so nothing is delivered twice).

Decisions:

* ``enqueue`` sends only the row it just stored, never the backlog, so one request does not pay
  for N old rows during an outage. Rows that were already enqueued are not sent again by it.
  It sends synchronously in the caller's (request) thread and can block for up to the retry
  budget (``MS_RETRY_MAX_ELAPSED_S``); the app lifespan flushes the backlog in the background.
* A row the receiver rejects for good (non-retryable 4xx or an invalid stored payload) is marked
  dead after ``max_fatal_attempts`` such failures: it leaves the backlog and is logged once.
* Before sending, a row is re-checked in the outbox (``is_pending``), so a stale snapshot of
  ``pending`` never re-sends a row that another thread delivered meanwhile.
* ``flush`` walks the backlog oldest first. A fatal rejection (non-retryable 4xx) is recorded and
  the pass continues; an exhausted retry (receiver unreachable) stops the pass, because the
  remaining rows would burn the same retry budget one by one. They stay pending.
* The dispatcher owns the publisher and the outbox and closes both in :meth:`close`.
* Publish failures never reach the caller of ``enqueue``; outbox storage errors do.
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
    """Result of one flush pass; ``pending`` is the outbox size after the pass."""

    sent: int
    failed: int
    pending: int


@dataclass(slots=True)
class WorkerCounters:
    """Totals of a worker run. ``pending`` is the outbox size at the end."""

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
    """Persist results in the outbox and deliver them through a publisher. Thread-safe."""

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
        """Store ``result`` and try to send it once. Raises only on outbox storage errors."""
        if not self._outbox.enqueue(result):
            return
        item = OutboxItem(
            delivery_key(result), result.processing_id, result.model_dump_json(), "", 0, None
        )
        self._send(item)

    def flush(self, limit: int = FLUSH_LIMIT) -> FlushReport:
        """Send pending rows, oldest first; see the module docstring for the stop rule."""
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
        """Enqueue stored ``OK`` results that are missing in the outbox; return how many.

        Closes the state -> outbox gap (a crash between ``put_if_absent`` and ``enqueue``).
        Rows the outbox already holds (pending, sent or dead) are left alone, so a restart never
        re-delivers what was sent. An unreadable stored payload is logged and skipped. Nothing
        is sent here; ``flush`` delivers.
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
        """Re-send what a previous run left pending."""
        return self.flush()

    def pending_count(self) -> int:
        """Rows waiting for delivery."""
        return self._outbox.pending_count()

    def dead_count(self) -> int:
        """Rows given up on after repeated non-retryable rejections."""
        return self._outbox.dead_count()

    def close(self) -> None:
        """Close the publisher and the outbox."""
        try:
            self._publisher.close()
        finally:
            self._outbox.close()

    # --- internals --------------------------------------------------------------------------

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


def run_worker(  # noqa: PLR0913 # explicit wiring of collaborators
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
    """Feed every source line to the pipeline and every publishable result to the dispatcher.

    ``once`` makes a single pass; otherwise the source is replayed until ``should_stop`` returns
    true (checked after each pass, with ``idle_s`` between passes). A pipeline exception is logged
    and counted, the loop goes on; an outbox storage error propagates. ``on_outcome(raw, outcome)``
    sees every processed line (observability hook; it must not raise).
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
    except Exception as exc:  # the loop must survive a bad line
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


def run_source(  # noqa: PLR0913 # explicit wiring, injectable for tests
    settings: ServiceSettings,
    stream: Path,
    *,
    once: bool = True,
    should_stop: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] | None = None,
    client: httpx.Client | None = None,
) -> WorkerCounters:
    """Run the worker for ``settings.source``: state store, pipeline, outbox and publisher.

    ``fixture`` replays ``stream`` on a :class:`ReplayClock`. ``api`` polls ``MS_SOURCE_URL``
    on the wall clock (:class:`SystemClock`) every ``MS_SOURCE_POLL_S`` seconds and records each
    response; with ``once=False`` it runs until SIGTERM/SIGINT (or ``should_stop``). Raises
    :class:`ConfigError` for a missing stream, bad API settings, rejected credentials, or when no
    model is usable. ``sleep``/``client`` are test hooks for the api source.
    """
    if settings.source == "api":
        return _run_api(settings, once, should_stop, sleep, client)
    if not stream.is_file():
        msg = f"stream file not found: {stream}"
        raise ConfigError(msg)
    clock = ReplayClock(stream_start(stream))
    return _run_pipeline(settings, clock, FixtureSource(stream, clock), once=once)


def _run_pipeline(  # noqa: PLR0913 # shared wiring of both source branches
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
    once: bool,  # private helper of run_source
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
        stop.wait(seconds)  # returns early on SIGTERM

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
    """Start the read-only status server when ``MS_STATUS_PORT`` is set."""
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
    """Source wrapper: after a stop request ``read`` yields nothing (no poll after SIGTERM)."""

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


class _stop_on_signals:  # noqa: N801 # context manager used like a function
    """Set ``stop`` on SIGTERM/SIGINT while active (main thread only); restores the handlers."""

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
            # ``None`` = handler not installed from Python; the default action is the closest
            signal.signal(signum, signal.SIG_DFL if previous is None else previous)  # type: ignore[arg-type]


def _source_secrets(settings: ServiceSettings) -> tuple[str, ...]:
    values = [
        secret.get_secret_value()
        for secret in (settings.source_token, settings.source_password, settings.publisher_token)
        if secret is not None
    ]
    return tuple(sorted({value for value in values if value}, key=len, reverse=True))


def _window_logger(source: ApiSource) -> Callable[[str, PipelineOutcome], None]:
    """Hook that logs ``api.window`` per item: age from close = receive - windowEnd - 60 s."""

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


def create_service_app(  # noqa: PLR0913 # explicit wiring of collaborators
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
    """Service app whose ``publish_hook`` stores results in the outbox and delivers them.

    The publisher defaults to ``build_publisher(settings)`` and the outbox to
    ``outbox_path(settings.state_db)``. Pending rows are re-sent on startup; the dispatcher
    (and with it the publisher and the outbox) is closed on shutdown. While the app runs, a
    background task flushes the backlog every ``flush_interval_s`` seconds (``None`` disables
    it); a failing pass is logged and the task keeps going. ``max_fatal_attempts`` is the number
    of non-retryable rejections after which a row is marked dead.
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
    """Flush the backlog forever; a failed pass is logged, only cancellation ends the loop."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            await asyncio.to_thread(dispatcher.flush)
        except Exception as exc:  # the loop must outlive a bad pass
            _log.warning("worker.periodic_flush_failed exc=%s", type(exc).__name__)


def _state_of(application: FastAPI) -> StateStore | None:
    pipeline = application.state.ctx.pipeline
    return None if pipeline is None else pipeline._state  # no public accessor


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
    """Zero-argument factory for ``uvicorn --factory``: settings come only from ``MS_*`` env.

    The app is wired to the outbox (``create_service_app``). A missing or broken model does not
    fail the process: ``/ready`` answers 503 and windows get ``NO_SIGNAL``.
    """
    return create_service_app(ServiceSettings())
