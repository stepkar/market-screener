"""Источники окон: сырые строки DS-конвертов для воркера.

``FixtureSource`` проигрывает JSONL-файл и управляет :class:`ReplayClock`: перед каждой строкой
часы переводятся на ``max(windowEnd) + 60 s`` по элементам этой строки, но никогда назад (строка
с более ранней целевой меткой оставляет часы на месте). Нераспарсившаяся строка не двигает часы,
но всё равно отдаётся наружу, чтобы пайплайн ответил NO_SIGNAL.

``ApiSource`` — HTTP-клиент API заказчика: один вызов ``read()`` равен одному опросу, который
возвращает тело ответа целиком (один конверт, возможно многострочный) либо ничего при сбое.
Каждый опрос записывается с нашим временем приёма (``recorder``). ``RecordedSource`` проигрывает
эти записи и переводит :class:`ReplayClock` на каждый ``receive_ts_ms``, так что решения
STALE/UNCLOSED воспроизводятся точно как в боевом прогоне.

Повторы переиспользуют примитивы публикатора (``RetryableError``, ``RetryExhaustedError``,
``call_with_retry``): в их именах фигурирует «publish», но семантика та же. Секреты (токен,
пароль) никогда не попадают в логи, ``repr``, исключения или записи; URL не содержит учётных
данных.

Часы: в live-режиме решение STALE/UNCLOSED использует ``SystemClock.now()`` в момент обработки,
чуть позже чтения тела ответа; при реплее используется записанный ``receive_ts_ms``. Поэтому
элемент ровно на границе 15 мин / 60 с может чуть отличаться между live-прогоном и реплеем.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Final, Literal, Protocol
from urllib.parse import parse_qsl, urlsplit

import httpx

from ms_trend.core.errors import ConfigError
from ms_trend.service.clock import SystemClock, datetime_to_ms, ms_to_datetime
from ms_trend.transport.publishers import _retry_after
from ms_trend.transport.recorder import PollRecord, body_digest, iter_records
from ms_trend.transport.retry import (
    RetryableError,
    RetryExhaustedError,
    RetryPolicy,
    call_with_retry,
    classify_status,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from pydantic import SecretStr

    from ms_trend.core.config import ServiceSettings
    from ms_trend.core.protocols import Clock
    from ms_trend.service.clock import ReplayClock
    from ms_trend.transport.recorder import PollRecorder

_log = logging.getLogger(__name__)

CLOCK_LEAD: Final = dt.timedelta(seconds=60)
_EPOCH: Final = ms_to_datetime(0)


class WindowSource(Protocol):
    """Итерируемый источник сырых строк конвертов (один JSON-документ на строку)."""

    def read(self) -> Iterator[str]:
        """Сырые строки по порядку."""
        ...

    def __iter__(self) -> Iterator[str]:
        """То же, что :meth:`read`."""
        ...


def line_clock_target(line: str) -> dt.datetime | None:
    """``max(windowEndTimestamp) + 60 s`` по элементам строки конверта, иначе ``None``."""
    try:
        payload: object = json.loads(line)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    items: object = payload.get("items")
    if not isinstance(items, list):
        return None
    ends: list[int] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        end: object = item.get("windowEndTimestamp")
        if isinstance(end, int) and not isinstance(end, bool) and end >= 0:
            ends.append(end)
    if not ends:
        return None
    try:
        return ms_to_datetime(max(ends)) + CLOCK_LEAD
    except OverflowError:
        return None


def _lines(path: Path) -> Iterator[str]:
    try:
        with path.open(encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if line:
                    yield line
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"cannot read stream {path}: {type(exc).__name__}"
        raise ConfigError(msg) from exc


def stream_start(path: Path) -> dt.datetime:
    """Целевое время часов по первой разбираемой строке (эпоха, если таких нет)."""
    for line in _lines(path):
        target = line_clock_target(line)
        if target is not None:
            return target
    return _EPOCH


class FixtureSource:
    """Реплей JSONL-потока; сдвигает ``clock`` вперёд перед каждой строкой."""

    def __init__(self, path: Path, clock: ReplayClock) -> None:
        if not path.is_file():
            msg = f"stream file not found: {path}"
            raise ConfigError(msg)
        self._path = path
        self._clock = clock

    def read(self) -> Iterator[str]:
        """Отдавать непустые строки, предварительно переводя часы."""
        for line in _lines(self._path):
            target = line_clock_target(line)
            if target is not None and target > self._clock.now():
                self._clock.set(target)
            yield line

    def __iter__(self) -> Iterator[str]:
        return self.read()


_AUTH_FAILED: Final = frozenset({401, 403})
_MAX_LOGGED_KEYS: Final = 20
_MAX_KEY_CHARS: Final = 40
_ENDPOINT_PARAM_READY_ONLY: Final = "readyOnly"


@dataclass(frozen=True, slots=True)
class ApiSourceConfig:
    """Настройки одного API-эндпоинта. ``params`` — итоговые query-пары (без секретов)."""

    url: str
    auth: Literal["bearer", "header", "basic", "none"] = "bearer"
    token: SecretStr | None = field(default=None, repr=False)
    auth_header: str = "X-API-Key"
    user: str | None = None
    password: SecretStr | None = field(default=None, repr=False)
    params: tuple[tuple[str, str], ...] = ()
    timeout_s: float = 20.0
    max_bytes: int = 32 * 1024 * 1024
    policy: RetryPolicy = field(default_factory=RetryPolicy)

    def __post_init__(self) -> None:
        if not self.url:
            msg = "source_url is required for the api source"
            raise ConfigError(msg)
        if self.timeout_s <= 0 or self.max_bytes <= 0:
            msg = "timeout_s and max_bytes must be positive"
            raise ConfigError(msg)

    @classmethod
    def from_settings(cls, settings: ServiceSettings) -> ApiSourceConfig:
        """Собрать из ``MS_SOURCE_*``; при отсутствии учётных данных для auth — ConfigError."""
        if not settings.source_url:
            msg = "source_url is required for the api source"
            raise ConfigError(msg)
        try:
            settings.check_source_auth()
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        extra = tuple(parse_qsl(settings.source_params, keep_blank_values=True))
        params = extra
        if settings.source_ready_only and not any(
            key == _ENDPOINT_PARAM_READY_ONLY for key, _ in extra
        ):
            params = ((_ENDPOINT_PARAM_READY_ONLY, "true"), *extra)
        return cls(
            url=settings.source_url,
            auth=settings.source_auth,
            token=settings.source_token,
            auth_header=settings.source_auth_header,
            user=settings.source_user,
            password=settings.source_password,
            params=params,
            timeout_s=settings.source_timeout_s,
            max_bytes=settings.source_max_bytes,
            policy=RetryPolicy(
                max_attempts=settings.retry_max_attempts,
                max_elapsed_s=settings.retry_max_elapsed_s,
            ),
        )

    def headers(self) -> dict[str, str]:
        """Заголовки авторизации (режим ``basic`` идёт через :meth:`httpx_auth`)."""
        if self.token is None:
            return {}
        if self.auth == "bearer":
            return {"Authorization": f"Bearer {self.token.get_secret_value()}"}
        if self.auth == "header":
            return {self.auth_header: self.token.get_secret_value()}
        return {}

    def httpx_auth(self) -> httpx.BasicAuth | None:
        """Объект Basic Auth для режима ``basic``."""
        if self.auth == "basic" and self.user is not None and self.password is not None:
            return httpx.BasicAuth(self.user, self.password.get_secret_value())
        return None


@dataclass(frozen=True, slots=True)
class _Reply:
    status: int
    body: bytes
    truncated: bool
    size: int
    started_ms: int
    received_ms: int
    attempts: int = 1


class _PollAborted(Exception):  # noqa: N818 # внутренний сигнал остановки, не покидает ApiSource
    """Запрошена остановка во время повторов опроса."""


@dataclass(frozen=True, slots=True)
class PollStats:
    """Счётчики :class:`ApiSource` (read-only снимок для эндпоинта live-статуса).

    ``last_poll_ts_ms`` — наши часы в момент завершения последнего опроса; ``auth_failed``
    выставляется при 401/403.
    """

    polls_ok: int = 0
    polls_failed: int = 0
    last_status: int | None = None
    last_latency_ms: int | None = None
    last_poll_ts_ms: int | None = None
    auth_failed: bool = False


class ApiSource:
    """Клиент опроса: ``read()`` делает один GET и отдаёт тело (или ничего при сбое)."""

    def __init__(  # noqa: PLR0913 # явная передача зависимостей для внедрения в тестах
        self,
        config: ApiSourceConfig,
        *,
        client: httpx.Client | None = None,
        clock: Clock | None = None,
        sleep: Callable[[float], None] = time.sleep,
        recorder: PollRecorder | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self._config = config
        self._owns_client = client is None
        self._client = httpx.Client(timeout=config.timeout_s) if client is None else client
        self._clock: Clock = SystemClock() if clock is None else clock
        self._sleep = sleep
        self._should_stop = should_stop
        self._recorder = recorder
        self._path = urlsplit(config.url).path
        self._stats_lock = threading.Lock()
        self.polls_ok = 0
        self.polls_failed = 0
        self.last_status: int | None = None
        self.last_receive_ts_ms: int | None = None
        self.last_latency_ms: int | None = None
        self.last_poll_ts_ms: int | None = None
        self.auth_failed = False
        self._attempt_status: int | None = None
        self._attempts = 0

    def __repr__(self) -> str:
        secret = "unset" if self._config.token is None else "set"
        return f"ApiSource(auth={self._config.auth}, token={secret})"

    def stats(self) -> PollStats:
        """Снимок счётчиков опроса (без секретов)."""
        with self._stats_lock:
            return PollStats(
                self.polls_ok,
                self.polls_failed,
                self.last_status,
                self.last_latency_ms,
                self.last_poll_ts_ms,
                self.auth_failed,
            )

    def _count(self, *, failed: bool, auth_failed: bool = False) -> None:
        with self._stats_lock:
            if failed:
                self.polls_failed += 1
            else:
                self.polls_ok += 1
            self.auth_failed = self.auth_failed or auth_failed

    def close(self) -> None:
        """Закрыть собственный HTTP-клиент (переданный извне остаётся открытым)."""
        if self._owns_client:
            self._client.close()

    def read(self) -> Iterator[str]:
        """Один опрос: отдать тело ответа либо ничего при сбое.

        При 401/403 выбрасывает :class:`ConfigError` (неверные учётные данные должны остановить
        воркер).
        """
        body = self._poll()
        if body is not None:
            yield body

    def __iter__(self) -> Iterator[str]:
        return self.read()

    # --- внутренние методы ------------------------------------------------------------------

    def _now_ms(self) -> int:
        return datetime_to_ms(self._clock.now())

    def _retry_sleep(self, seconds: float) -> None:
        self._sleep(seconds)
        self._check_stop()

    def _check_stop(self) -> None:
        if self._should_stop is not None and self._should_stop():
            raise _PollAborted

    def _poll(self) -> str | None:
        started_ms = self._now_ms()
        self._attempt_status = None
        self._attempts = 0
        try:
            reply = call_with_retry(
                self._attempt, policy=self._config.policy, sleep=self._retry_sleep
            )
        except _PollAborted:
            _log.warning("api.poll_aborted", extra={"event": "api.poll_aborted"})
            return None
        except RetryExhaustedError as exc:
            _log.error(
                "api.poll_failed",
                extra={
                    "event": "api.poll_failed",
                    "http_status": self._attempt_status,
                    "reason": str(exc).split(":", 1)[0],
                },
            )
            self._fail(started_ms, self._attempt_status, "retries_exhausted")
            return None
        with self._stats_lock:
            self.last_status = reply.status
            self.last_receive_ts_ms = reply.received_ms
            self.last_poll_ts_ms = reply.received_ms
            self.last_latency_ms = max(0, reply.received_ms - started_ms)
        reply = replace(reply, started_ms=started_ms, attempts=self._attempts)
        verdict = classify_status(reply.status)
        if verdict != "ok":
            self._reject(reply)
            return None
        if reply.truncated:
            _log.error(
                "api.body_too_large",
                extra={"event": "api.body_too_large", "http_status": reply.status},
            )
            self._write(reply, None, "body_too_large")
            self._count(failed=True)
            return None
        try:
            text = reply.body.decode("utf-8")
        except UnicodeDecodeError:
            _log.error("api.bad_body", extra={"event": "api.bad_body", "reason": "not_utf8"})
            self._write(reply, None, "not_utf8")
            self._count(failed=True)
            return None
        self._write(reply, text, None)
        self._count(failed=False)
        _check_shape(text)
        return text

    def _reject(self, reply: _Reply) -> None:
        self._count(failed=True, auth_failed=reply.status in _AUTH_FAILED)
        self._write(reply, None, f"http_{reply.status}")
        if reply.status in _AUTH_FAILED:
            _log.error(
                "api.auth_failed",
                extra={"event": "api.auth_failed", "http_status": reply.status},
            )
            msg = f"api auth failed: HTTP {reply.status}"
            raise ConfigError(msg)
        _log.error("api.http_error", extra={"event": "api.http_error", "http_status": reply.status})

    def _attempt(self) -> _Reply:
        cfg = self._config
        self._check_stop()
        self._attempts += 1
        started_ms = self._now_ms()
        try:
            with self._client.stream(
                "GET",
                cfg.url,
                params=list(cfg.params),
                headers=cfg.headers(),
                auth=cfg.httpx_auth() or httpx.USE_CLIENT_DEFAULT,
                timeout=cfg.timeout_s,
            ) as response:
                code = response.status_code
                self._attempt_status = code
                if classify_status(code) == "retry":
                    msg = f"HTTP {code}"
                    raise RetryableError(
                        msg, retry_after_s=_retry_after(response.headers.get("Retry-After"))
                    )
                chunks: list[bytes] = []
                size = 0
                truncated = False
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > cfg.max_bytes:
                        truncated = True
                        break
                    chunks.append(chunk)
        except httpx.RequestError as exc:
            msg = f"transport error: {type(exc).__name__}"
            raise RetryableError(msg) from exc
        return _Reply(code, b"".join(chunks), truncated, size, started_ms, self._now_ms())

    def _fail(self, started_ms: int, status: int | None, error: str) -> None:
        now = self._now_ms()
        with self._stats_lock:
            self.polls_failed += 1
            self.last_status = status
            self.last_poll_ts_ms = now
            self.last_latency_ms = max(0, now - started_ms)
        self._record(
            PollRecord(
                now,
                started_ms,
                status,
                self._path,
                self._config.params,
                None,
                error,
                attempts=self._attempts,
            )
        )

    def _write(self, reply: _Reply, text: str | None, error: str | None) -> None:
        self._record(
            PollRecord(
                reply.received_ms,
                reply.started_ms,
                reply.status,
                self._path,
                self._config.params,
                text,
                error,
                size=reply.size,
                sha256=None if reply.truncated else body_digest(reply.body),
                attempts=reply.attempts,
            )
        )

    def _record(self, record: PollRecord) -> None:
        if self._recorder is not None:
            self._recorder.write(record)


def _check_shape(text: str) -> None:
    """Предупредить, если тело не похоже на конверт; само тело при этом передаётся как есть."""
    try:
        payload: object = json.loads(text)
    except ValueError:
        _log.warning(
            "api.unexpected_shape",
            extra={"event": "api.unexpected_shape", "top_level_keys": "not-json"},
        )
        return
    if not isinstance(payload, dict):
        _log.warning(
            "api.unexpected_shape",
            extra={"event": "api.unexpected_shape", "top_level_keys": "not-an-object"},
        )
    elif "items" not in payload:
        keys = ",".join(str(key)[:_MAX_KEY_CHARS] for key in list(payload)[:_MAX_LOGGED_KEYS])
        _log.warning(
            "api.unexpected_shape",
            extra={"event": "api.unexpected_shape", "top_level_keys": keys},
        )


def recorded_start(path: Path) -> dt.datetime:
    """Время приёма первого записанного опроса с телом ответа (эпоха, если таких нет)."""
    for record in iter_records(path):
        ts = record.get("receive_ts_ms")
        if isinstance(record.get("body"), str) and isinstance(ts, int):
            return ms_to_datetime(ts)
    return _EPOCH


class RecordedSource:
    """Реплей файлов рекордера: отдаёт тела ответов, переводя часы на их время приёма.

    ``path`` — один файл ``api-*.jsonl.gz`` или каталог рекордера. Опросы без тела пропускаются,
    а оборванный последний gzip-блок отбрасывается с предупреждением (см. ``iter_records``).
    Часы никогда не идут назад (скачок системного времени назад в записи оставляет часы на месте).
    """

    def __init__(self, path: Path, clock: ReplayClock) -> None:
        if not path.exists():
            msg = f"recording not found: {path}"
            raise ConfigError(msg)
        self._path = path
        self._clock = clock

    def read(self) -> Iterator[str]:
        """Отдавать записанные тела ответов по порядку, предварительно переводя часы."""
        try:
            for record in iter_records(self._path):
                body = record.get("body")
                ts = record.get("receive_ts_ms")
                if not isinstance(body, str) or not isinstance(ts, int):
                    continue
                target = ms_to_datetime(ts)
                if target > self._clock.now():
                    self._clock.set(target)
                yield body
        except (OSError, ValueError) as exc:
            msg = f"cannot read recording {self._path}: {type(exc).__name__}"
            raise ConfigError(msg) from exc

    def __iter__(self) -> Iterator[str]:
        return self.read()
