"""Result publishers: file (dry run), HTTP (shadow), null.

All publishers are synchronous and take an ``MsResult`` (the canonical ``ms-result.v1`` form
``StateStore`` keeps). File and HTTP publishers render it in ``MS_OUTPUT_FORMAT``
(``ms-result.v1`` or the draft view ``mifi-signal.v0``, see ``transport.formats``); the
idempotency key never depends on the format. A failure is a
:class:`PublishError`; secrets (the bearer token, URLs with credentials) never reach messages,
``repr`` or logs. ``MS_MODE=dry_run`` always writes to a file, never to the network.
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
    """Sync sink of ``MsResult``; raises :class:`PublishError` on failure."""

    def publish(self, result: MsResult) -> None:
        """Deliver one result."""
        ...

    def close(self) -> None:
        """Release resources; idempotent."""
        ...


class FilePublisher:
    """Append one canonical JSON line per result (a log; no dedup, the outbox dedups)."""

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
        """Target file."""
        return self._path

    def publish(self, result: MsResult) -> None:
        """Append and fsync one line; a result with no form in the output format is skipped."""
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
        """Nothing is held open."""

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
    """Drops every result and counts the calls."""

    def __init__(self) -> None:
        self._calls = 0
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        """Number of ``publish`` calls so far."""
        with self._lock:
            return self._calls

    def publish(self, result: MsResult) -> None:
        """Count and drop."""
        with self._lock:
            self._calls += 1

    def close(self) -> None:
        """Nothing to release."""


class HttpPublisher:
    """POST each result as JSON with an ``Idempotency-Key``; retries per :class:`RetryPolicy`."""

    def __init__(  # noqa: PLR0913 # explicit wiring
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
        """POST the result; raises :class:`PublishError` (fatal 4xx or retries exhausted).

        A result with no form in the output format (``NO_SIGNAL`` in ``mifi-signal.v0``) is not
        sent; the caller treats it as delivered.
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
        """Close the owned HTTP client (an injected client stays open)."""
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
    """``Retry-After`` in seconds; the HTTP-date form and junk are ignored (``None``)."""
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
    """Default dry-run file: next to the state database."""
    return settings.state_db.parent / DRY_RUN_FILE


def build_publisher(
    settings: ServiceSettings,
    *,
    dry_run_file: Path | None = None,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> ResultPublisher:
    """Publisher for the run mode.

    ``dry_run`` always yields a :class:`FilePublisher`, whatever ``MS_PUBLISHER`` says.
    ``shadow`` follows ``MS_PUBLISHER``; ``http`` without a URL is a :class:`ConfigError`.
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
