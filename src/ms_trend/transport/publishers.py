"""Публикаторы результатов: файловый (dry_run), HTTP (shadow), пустой (null).

Все публикаторы синхронные и принимают ``MsResult`` (каноническую форму ``ms-result.v1``,
которую хранит ``StateStore``). Файловый и HTTP-публикаторы сериализуют его в формате
``MS_OUTPUT_FORMAT`` (``ms-result.v1`` или черновое представление ``mifi-signal.v0``, см.
``transport.formats``); ключ идемпотентности от формата не зависит. Ошибки заворачиваются в
:class:`PublishError`; секреты (bearer-токен, URL с учётными данными) никогда не попадают в
сообщения, ``repr`` или логи. Режим ``MS_MODE=dry_run`` всегда пишет в файл и никогда не ходит
в сеть.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import TYPE_CHECKING, Final, Protocol, Self, runtime_checkable

import httpx

from ms_trend.core.errors import ConfigError, PublishError
from ms_trend.core.types import RunMode
from ms_trend.service.contract import MS_RESULT_VERSION
from ms_trend.transport.formats import render_output
from ms_trend.transport.outbox import delivery_key
from ms_trend.transport.retry import (
    FatalPublishError,
    RetryableError,
    RetryPolicy,
    call_with_retry,
    classify_status,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from types import TracebackType

    from pydantic import SecretStr

    from ms_trend.core.config import ServiceSettings
    from ms_trend.service.contract import MsResult

_log = logging.getLogger(__name__)

DRY_RUN_FILE: Final = "dry_run_results.jsonl"
DEFAULT_TIMEOUT_S: Final = 5.0


@runtime_checkable
class ResultPublisher(Protocol):
    """Синхронный приёмник ``MsResult``; при ошибке бросает :class:`PublishError`."""

    def publish(self, result: MsResult) -> None:
        """Доставить один результат."""
        ...

    def close(self) -> None:
        """Освободить ресурсы; идемпотентно."""
        ...


class FilePublisher:
    """Дописывает по одной канонической JSON-строке на результат (дедупликацию делает outbox)."""

    def __init__(self, path: Path, *, output_format: str = MS_RESULT_VERSION) -> None:
        self._path = path
        self._format = output_format
        self._lock = threading.Lock()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            msg = f"cannot create publish directory: {type(exc).__name__}"
            raise PublishError(msg) from exc

    @property
    def path(self) -> Path:
        """Целевой файл."""
        return self._path

    def publish(self, result: MsResult) -> None:
        """Дописать строку и сделать fsync; результат без формы в нужном формате пропускается."""
        text = render_output(result, self._format)
        if text is None:
            return
        line = text + "\n"
        with self._lock:
            try:
                with self._path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError as exc:
                msg = f"cannot write result file: {type(exc).__name__}"
                raise PublishError(msg) from exc

    def close(self) -> None:
        """Открытых ресурсов не удерживает."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class NullPublisher:
    """Отбрасывает все результаты и считает число вызовов."""

    def __init__(self) -> None:
        self._calls = 0
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        """Число вызовов ``publish`` с момента создания."""
        with self._lock:
            return self._calls

    def publish(self, result: MsResult) -> None:
        """Учесть вызов и отбросить результат."""
        with self._lock:
            self._calls += 1

    def close(self) -> None:
        """Освобождать нечего."""


class HttpPublisher:
    """POST JSON с ``Idempotency-Key`` для каждого результата; повторы по :class:`RetryPolicy`."""

    def __init__(  # noqa: PLR0913 # явная передача параметров
        self,
        url: str,
        *,
        token: SecretStr | None = None,
        client: httpx.Client | None = None,
        policy: RetryPolicy | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        sleep: Callable[[float], None] = time.sleep,
        output_format: str = MS_RESULT_VERSION,
    ) -> None:
        if not url:
            msg = "publisher url is required"
            raise ConfigError(msg)
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            msg = "timeout_s must be a positive finite number"
            raise ConfigError(msg)
        self._url = url
        self._format = output_format
        self._token = token
        self._policy = RetryPolicy() if policy is None else policy
        self._timeout_s = timeout_s
        self._owns_client = client is None
        self._client = httpx.Client(timeout=timeout_s) if client is None else client
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"HttpPublisher(token={'set' if self._token is not None else 'unset'})"

    def publish(self, result: MsResult) -> None:
        """Отправить результат POST; при 4xx или исчерпании попыток — :class:`PublishError`.

        Результат без представления в выходном формате (``NO_SIGNAL`` в ``mifi-signal.v0``) не
        отправляется; вызывающий считает его доставленным.
        """
        text = render_output(result, self._format)
        if text is None:
            return
        body = text.encode("utf-8")
        headers = self._headers(delivery_key(result))
        call_with_retry(
            lambda: self._attempt(body, headers, result.processing_id),
            policy=self._policy,
            sleep=self._sleep,
        )

    def close(self) -> None:
        """Закрыть собственный HTTP-клиент (переданный извне остаётся открытым)."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _headers(self, key: str) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": key,
            "X-Schema-Version": self._format,
        }
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token.get_secret_value()}"
        return headers

    def _attempt(self, body: bytes, headers: dict[str, str], processing_id: str) -> None:
        try:
            response = self._client.post(
                self._url, content=body, headers=headers, timeout=self._timeout_s
            )
        except httpx.TransportError as exc:
            msg = f"transport error: {type(exc).__name__}"
            raise RetryableError(msg) from exc
        code = response.status_code
        verdict = classify_status(code)
        if verdict == "ok":
            return
        if verdict == "retry":
            msg = f"HTTP {code}"
            raise RetryableError(
                msg, retry_after_s=_retry_after(response.headers.get("Retry-After"))
            )
        _log.error(
            "publish.contract_error",
            extra={
                "event": "publish.contract_error",
                "status": code,
                "processing_id": processing_id,
            },
        )
        msg = f"receiver rejected result: HTTP {code} (processing_id={processing_id})"
        raise FatalPublishError(msg)


def _retry_after(value: str | None) -> float | None:
    """``Retry-After`` в секундах; HTTP-дата и мусор игнорируются (``None``)."""
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def dry_run_path(settings: ServiceSettings) -> Path:
    """Файл dry_run по умолчанию: рядом с БД состояния."""
    return settings.state_db.parent / DRY_RUN_FILE


def build_publisher(
    settings: ServiceSettings,
    *,
    dry_run_file: Path | None = None,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> ResultPublisher:
    """Создать публикатор для текущего режима запуска.

    ``dry_run`` всегда возвращает :class:`FilePublisher`, независимо от ``MS_PUBLISHER``.
    ``shadow`` следует ``MS_PUBLISHER``; ``http`` без URL даёт :class:`ConfigError`.
    """
    if settings.mode is RunMode.DRY_RUN:
        return FilePublisher(
            dry_run_file if dry_run_file is not None else dry_run_path(settings),
            output_format=settings.output_format,
        )
    if settings.publisher == "null":
        return NullPublisher()
    if settings.publisher == "file":
        return FilePublisher(
            dry_run_file if dry_run_file is not None else dry_run_path(settings),
            output_format=settings.output_format,
        )
    if not settings.publisher_url:
        msg = "MS_PUBLISHER_URL is required when MS_PUBLISHER=http"
        raise ConfigError(msg)
    policy = RetryPolicy(
        max_attempts=settings.retry_max_attempts, max_elapsed_s=settings.retry_max_elapsed_s
    )
    return HttpPublisher(
        settings.publisher_url,
        token=settings.publisher_token,
        client=client,
        policy=policy,
        sleep=sleep,
        output_format=settings.output_format,
    )
