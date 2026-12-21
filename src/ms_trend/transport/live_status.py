"""Live-статус API-воркера: счётчики в памяти, кольцевые буферы, online paper trading, HTTP.

``LiveMonitor.observe(raw, outcome, receive_ts_ms)`` — хук ``on_outcome`` воркера: он считает
конверты, состояния элементов, результаты и возраст окна от закрытия бара
(``receive - windowEnd - 60 s``), хранит последние результаты в ограниченных кольцевых буферах и
передаёт данные в online paper trading (``evaluation.online_paper``). ``StatusServer`` отдаёт их
в JSON в режиме только чтения из daemon-потока (stdlib ``http.server``): ``/live/status``,
``/live/recent?limit=N``, ``/live/paper``. Секреты здесь не хранятся: ни токенов, ни путей или
query-параметров URL, ни сырых тел ответов. Цены берутся только из окон, прошедших валидацию
(без причины отказа, DUPLICATE или ошибка модели); STALE, GAP, NON_FINITE, UNKNOWN_SYMBOL и
аналогичные окна цен не дают намеренно: их барам доверять нельзя, поэтому такой участок
трактуется как разрыв (позиция закрывается по последнему корректному close). Хук observe никогда
не выбрасывает исключений (сбой логируется, воркер продолжает работу).
"""

from __future__ import annotations

import json
import logging
import math
import re
import statistics
import threading
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import parse_qs, urlsplit

import numpy as np

from ms_trend.core.types import ReasonCode, ResultStatus, WindowState
from ms_trend.service.clock import datetime_to_ms

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from ms_trend.core.protocols import Clock
    from ms_trend.evaluation.online_paper import OnlinePaperTrader
    from ms_trend.service.pipeline import ItemOutcome, PipelineOutcome
    from ms_trend.transport.sources import PollStats

_log = logging.getLogger(__name__)

BAR_MS: Final = 60_000
AGE_LIMIT_MS: Final = 900_000
RECENT_MAX: Final = 2000
AGE_WINDOW: Final = 500
SNAPSHOT_EVERY_S: Final = 60.0
_N_DIMS: Final = 2
_N_COLUMNS: Final = 6  # rd_value, open, high, low, close, volume
_SAFE_SYMBOL: Final = re.compile(r"^[A-Za-z0-9._-]{1,32}$")
_SAFE_LABEL: Final = re.compile(r"^[A-Za-z0-9_ .:-]{1,40}$")
_OTHER: Final = "other"
MAX_KEYS: Final = 50
REQUEST_TIMEOUT_S: Final = 5.0
MAX_CONNECTIONS: Final = 16
_TRANSIENT_REASONS: Final = frozenset(
    {
        ReasonCode.UNCLOSED_BAR,
        ReasonCode.MODEL_UNAVAILABLE,
        ReasonCode.MODEL_INCOMPATIBLE,
        ReasonCode.MODEL_ERROR,
    }
)
_PRICE_REASONS: Final = frozenset(
    {
        None,
        ReasonCode.DUPLICATE,
        ReasonCode.MODEL_UNAVAILABLE,
        ReasonCode.MODEL_INCOMPATIBLE,
        ReasonCode.MODEL_ERROR,
    }
)

__all__ = ["LiveMonitor", "StatusServer", "snapshot_path"]


def snapshot_path(state_db: Path) -> Path:
    """Путь к ``live-paper.json`` рядом с БД состояния."""
    return state_db.parent / "live-paper.json"


def _label(value: object) -> str:
    return value if isinstance(value, str) and _SAFE_LABEL.match(value) else _OTHER


def _bump(counter: Counter[str], key: str) -> None:
    """Увеличить счётчик ``key``; сверх :data:`MAX_KEYS` уникальных ключей всё идёт в ``other``."""
    if key not in counter and len(counter) >= MAX_KEYS:
        key = _OTHER
    counter[key] += 1


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _host(url: str | None) -> str | None:
    if not url:
        return None
    parts = urlsplit(url)
    if parts.hostname is None:
        return None
    return parts.hostname if parts.port is None else f"{parts.hostname}:{parts.port}"


def _raw_items(raw: str) -> list[dict[str, Any]]:
    try:
        payload: object = json.loads(raw)
    except ValueError:
        return []
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []
    return [item if isinstance(item, dict) else {} for item in items]


def rd_provenance_summary(raw_item: dict[str, Any]) -> dict[str, Any] | None:
    """Сводка ``rdProvenance`` элемента: версия RD, режим наблюдения и момент доступности RD.

    ``last_bar_delay_ms`` = ``availableAt`` последней строки минус закрытие последнего бара
    (``windowEnd + 60 s``); ``max_row_delay_ms`` = максимальная такая задержка по всем строкам
    (строка i закрывается в ``windowStart + (i + 1) * 60 s``). ``None``, если поля нет или оно
    невалидно.
    """
    provenance = raw_item.get("rdProvenance")
    start = _int(raw_item.get("windowStartTimestamp"))
    if not isinstance(provenance, list) or not provenance or start is None:
        return None
    versions: set[str] = set()
    modes: set[str] = set()
    delays: list[int] = []
    for index, entry in enumerate(provenance):
        if not isinstance(entry, dict):
            return None
        versions.add(_label(entry.get("rdVersion")))
        modes.add(_label(entry.get("observationMode")))
        available = _int(entry.get("availableAt"))
        if available is not None:
            delays.append(available - (start + (index + 1) * BAR_MS))
    last = _int(provenance[-1].get("availableAt"))
    return {
        "rd_version": ",".join(sorted(versions)),
        "observation_mode": ",".join(sorted(modes)),
        "last_bar_delay_ms": None if last is None else last - (start + len(provenance) * BAR_MS),
        "max_row_delay_ms": max(delays) if delays else None,
    }


def _delay_stats(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median_ms": None, "p95_ms": None, "max_ms": None}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)],
        "max_ms": ordered[-1],
    }


class LiveMonitor:
    """Потокобезопасное live-состояние одного запуска воркера."""

    def __init__(  # noqa: PLR0913 # явная передача зависимостей для внедрения в тестах
        self,
        *,
        clock: Clock,
        trader: OnlinePaperTrader,
        kind: str = "api",
        url: str | None = None,
        poll_stats: Callable[[], PollStats] | None = None,
        snapshot: Path | None = None,
        snapshot_every_s: float = SNAPSHOT_EVERY_S,
        recent_max: int = RECENT_MAX,
        age_window: int = AGE_WINDOW,
    ) -> None:
        self._clock = clock
        self._trader = trader
        self._kind = kind
        self._host = _host(url)
        self._poll_stats = poll_stats
        self._snapshot = snapshot
        self._snapshot_every_ms = int(snapshot_every_s * 1000)
        self._started_ms = self._now_ms()
        self._last_snapshot_ms = self._started_ms
        self._lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._recent: deque[dict[str, Any]] = deque(maxlen=recent_max)
        self._ages: deque[int] = deque(maxlen=age_window)
        self._envelopes = 0
        self._envelopes_rejected: Counter[str] = Counter()
        self._states: Counter[str] = Counter()
        self._warmup_reasons: Counter[str] = Counter()
        self._results: Counter[str] = Counter()
        self._model_version: str | None = None
        self._last_envelope_ms: int | None = None
        self._rd_versions: Counter[str] = Counter()
        self._rd_modes: Counter[str] = Counter()
        self._rd_last_delays: deque[int] = deque(maxlen=age_window)
        self._rd_max_delays: deque[int] = deque(maxlen=age_window)

    def _now_ms(self) -> int:
        return datetime_to_ms(self._clock.now())

    # --- приём данных -----------------------------------------------------------------------

    def observe(self, raw: str, outcome: PipelineOutcome, receive_ts_ms: int | None) -> None:
        """Учесть один обработанный конверт. Никогда не выбрасывает исключений."""
        try:
            receive = self._now_ms() if receive_ts_ms is None else receive_ts_ms
            self._observe(raw, outcome, receive)
            self.maybe_snapshot()
        except Exception as exc:  # наблюдаемость не должна останавливать воркер
            _log.error(
                "live.observe_failed",
                extra={"event": "live.observe_failed", "reason": type(exc).__name__},
            )

    def _observe(self, raw: str, outcome: PipelineOutcome, receive_ts_ms: int) -> None:
        with self._lock:
            self._envelopes += 1
            self._last_envelope_ms = receive_ts_ms
            if outcome.envelope_reason is not None:
                self._envelopes_rejected[outcome.envelope_reason.value] += 1
                return
        raw_items = _raw_items(raw)
        with self._lock:
            for raw_item in raw_items:
                state = _label(raw_item.get("state"))
                _bump(self._states, state)
                if state == WindowState.WARMUP.value:
                    _bump(self._warmup_reasons, _label(raw_item.get("reason")))
        for item in outcome.items:
            raw_item = raw_items[item.item_index] if item.item_index < len(raw_items) else {}
            self._observe_item(item, raw_item, receive_ts_ms)

    def _observe_item(
        self, item: ItemOutcome, raw_item: dict[str, Any], receive_ts_ms: int
    ) -> None:
        result = item.result
        status = "NONE" if result is None else result.status.value
        reason = None if item.reason is None else item.reason.value
        end = _int(raw_item.get("windowEndTimestamp"))
        symbol = raw_item.get("symbol")
        safe_symbol = symbol if isinstance(symbol, str) and _SAFE_SYMBOL.match(symbol) else None
        ready = raw_item.get("state") == WindowState.READY.value
        age = None if end is None else receive_ts_ms - end - BAR_MS
        prediction = None if result is None else result.prediction
        rd = rd_provenance_summary(raw_item) if ready else None
        with self._lock:
            _bump(self._results, status if reason is None else f"{status}/{reason}")
            if result is not None and result.model is not None and result.model.version:
                self._model_version = result.model.version
            if not item.duplicate:
                if age is not None and ready:
                    self._ages.append(age)
                if rd is not None:
                    _bump(self._rd_versions, rd["rd_version"])
                    _bump(self._rd_modes, rd["observation_mode"])
                    if rd["last_bar_delay_ms"] is not None:
                        self._rd_last_delays.append(rd["last_bar_delay_ms"])
                    if rd["max_row_delay_ms"] is not None:
                        self._rd_max_delays.append(rd["max_row_delay_ms"])
                self._recent.append(
                    {
                        "symbol": safe_symbol or "?",
                        "window_end_ts": end,
                        "receive_ts": receive_ts_ms,
                        "age_from_close_ms": age,
                        "status": status,
                        "reason": reason,
                        "label": None if prediction is None else prediction.label,
                        "probabilities": None if prediction is None else prediction.probabilities,
                        "confidence": None if prediction is None else prediction.confidence,
                        "rd_version": None if rd is None else rd["rd_version"],
                        "rd_delay_ms": None if rd is None else rd["last_bar_delay_ms"],
                    }
                )
        if safe_symbol is None or end is None or not ready:
            return
        if item.reason in _PRICE_REASONS:
            self._add_prices(safe_symbol, end, raw_item)
        if not item.duplicate:
            code = 0
            if (
                result is not None
                and result.status is ResultStatus.OK
                and prediction is not None
                and not prediction.abstained
            ):
                code = prediction.code
            self._trader.add_signal(
                safe_symbol,
                end,
                receive_ts_ms,
                code if code in (-1, 0, 1) else 0,
                terminal=item.reason not in _TRANSIENT_REASONS,
            )

    def _add_prices(self, symbol: str, end: int, raw_item: dict[str, Any]) -> None:
        features = raw_item.get("features")
        try:
            table = np.asarray(features, dtype=np.float64)
        except (TypeError, ValueError):
            return
        if table.ndim != _N_DIMS or table.shape[1] != _N_COLUMNS:
            return
        self._trader.add_window(symbol, end, table[:, 1], table[:, 4])

    # --- представления ----------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Состояние подключения, качество данных и счётчики результатов (без секретов)."""
        now = self._now_ms()
        stats = None if self._poll_stats is None else self._poll_stats()
        with self._lock:
            ages = list(self._ages)
            body: dict[str, Any] = {
                "source": self._kind,
                "api_host": self._host,
                "model_version": self._model_version,
                "uptime_s": max(0, (now - self._started_ms) // 1000),
                "now_ms": now,
                "last_envelope_ms": self._last_envelope_ms,
                "envelopes": self._envelopes,
                "envelopes_rejected": dict(sorted(self._envelopes_rejected.items())),
                "items_by_state": dict(sorted(self._states.items())),
                "warmup_reasons": dict(sorted(self._warmup_reasons.items())),
                "results": dict(sorted(self._results.items())),
                "age_from_close": _age_stats(ages),
                "rd_provenance": {
                    "rd_versions": dict(sorted(self._rd_versions.items())),
                    "observation_modes": dict(sorted(self._rd_modes.items())),
                    "last_bar_delay_from_close": _delay_stats(list(self._rd_last_delays)),
                    "max_row_delay_from_close": _delay_stats(list(self._rd_max_delays)),
                },
            }
        body["poll"] = (
            None
            if stats is None
            else {
                "last_poll_ts_ms": stats.last_poll_ts_ms,
                "last_http_status": stats.last_status,
                "last_latency_ms": stats.last_latency_ms,
                "polls_ok": stats.polls_ok,
                "polls_failed": stats.polls_failed,
                "auth_ok": False if stats.auth_failed else (True if stats.polls_ok else None),
            }
        )
        return body

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Последние результаты, новые первыми."""
        with self._lock:
            rows = list(self._recent)
        return rows[::-1][: max(0, limit)]

    def paper(self) -> dict[str, Any]:
        """Состояние online paper trading (см. ``OnlinePaperTrader.report``)."""
        return self._trader.report(self._now_ms())

    # --- снапшот ----------------------------------------------------------------------------

    def maybe_snapshot(self) -> bool:
        """Записать снапшот, если со времени предыдущего прошло ``snapshot_every_s``."""
        if self._snapshot is None:
            return False
        now = self._now_ms()
        with self._lock:
            if now - self._last_snapshot_ms < self._snapshot_every_ms:
                return False
            self._last_snapshot_ms = now
        return self.write_snapshot()

    def write_snapshot(self) -> bool:
        """Атомарно записать ``live-paper.json``; ``False`` (и запись в лог) при ошибке диска."""
        if self._snapshot is None:
            return False
        report = self.paper()
        report["written_at_ms"] = report["generated_at_ms"]
        tmp = self._snapshot.with_name(self._snapshot.name + ".tmp")
        try:
            with self._snapshot_lock:  # один писатель одновременно: имя tmp-файла общее
                self._snapshot.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(
                    json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                tmp.replace(self._snapshot)
        except OSError as exc:
            _log.error(
                "live.snapshot_failed",
                extra={"event": "live.snapshot_failed", "reason": type(exc).__name__},
            )
            return False
        return True


def _age_stats(ages: list[int]) -> dict[str, Any]:
    if not ages:
        return {
            "n": 0,
            "median_ms": None,
            "p95_ms": None,
            "max_ms": None,
            "share_over_15min": None,
        }
    ordered = sorted(ages)
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    return {
        "n": len(ages),
        "median_ms": statistics.median(ordered),
        "p95_ms": p95,
        "max_ms": ordered[-1],
        "share_over_15min": round(sum(1 for a in ages if a > AGE_LIMIT_MS) / len(ages), 4),
    }


class _BoundedServer(ThreadingHTTPServer):
    """Многопоточный сервер, сбрасывающий новые соединения сверх лимита ``max_connections``."""

    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        max_connections: int,
    ) -> None:
        super().__init__(address, handler)
        self._slots = threading.BoundedSemaphore(max_connections)

    def process_request(self, request: Any, client_address: Any) -> None:  # noqa: ANN401 # API socketserver
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:  # noqa: ANN401 # API socketserver
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class StatusServer:
    """JSON-сервер только для чтения поверх :class:`LiveMonitor`, один daemon-поток.

    На каждый запрос ставится таймаут сокета (:data:`REQUEST_TIMEOUT_S`), одновременно
    обслуживается не более ``max_connections`` соединений; остальные сразу закрываются.
    """

    def __init__(
        self,
        monitor: LiveMonitor,
        host: str,
        port: int,
        *,
        max_connections: int = MAX_CONNECTIONS,
    ) -> None:
        self._monitor = monitor
        self._server = _BoundedServer((host, port), _handler(monitor), max_connections)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        """Занятый порт (удобно при указании порта 0)."""
        return int(self._server.server_address[1])

    def start(self) -> None:
        """Запустить обслуживание запросов в daemon-потоке."""
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._server.serve_forever, name="live-status", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        """Остановить сервер и освободить порт."""
        if self._thread is not None:
            self._server.shutdown()
            self._thread.join(timeout=5.0)
            self._thread = None
        self._server.server_close()


def _handler(monitor: LiveMonitor) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ms-live-status"
        timeout = REQUEST_TIMEOUT_S

        def do_GET(self) -> None:  # API http.server
            parts = urlsplit(self.path)
            if parts.path == "/live/status":
                self._send(200, monitor.status())
            elif parts.path == "/live/paper":
                self._send(200, monitor.paper())
            elif parts.path == "/live/recent":
                limit = _limit(parse_qs(parts.query).get("limit", ["50"])[0])
                if limit is None:
                    self._send(400, {"error": "limit must be an integer in 1..2000"})
                else:
                    self._send(200, monitor.recent(limit))
            else:
                self._send(404, {"error": "not found"})

        def _send(self, code: int, payload: object) -> None:
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # без access-лога: из запроса нечего выводить, чтобы не было утечек

    return Handler


def _limit(text: str) -> int | None:
    try:
        value = int(text)
    except ValueError:
        return None
    return value if 1 <= value <= RECENT_MAX else None
