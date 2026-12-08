"""Retry with exponential backoff and jitter for result publishing (architecture 11.7).

``call_with_retry`` is HTTP-agnostic: the publisher turns a retryable failure into
:class:`RetryableError` and a non-retryable one into :class:`PublishError`. Time and randomness are
injected, so tests never sleep. The total time budget (``max_elapsed_s``) is never exceeded by a
sleep: when the next sleep does not fit, the call gives up instead.
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from ms_trend.core.errors import MarketScreenerError, PublishError

if TYPE_CHECKING:
    from collections.abc import Callable

_log = logging.getLogger(__name__)

_HTTP_OK_MIN: Final = 200
_HTTP_OK_MAX: Final = 299
_HTTP_TOO_MANY: Final = 429
_HTTP_SERVER_MIN: Final = 500
_HTTP_SERVER_MAX: Final = 599


class RetryableError(MarketScreenerError):
    """A publish attempt failed in a way that may succeed later.

    ``retry_after_s`` is the receiver's hint (``Retry-After`` seconds) or ``None``.
    """

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class FatalPublishError(PublishError):
    """The receiver rejected the result for good (non-retryable HTTP status)."""


class RetryExhaustedError(PublishError):
    """Retryable failures used up the attempts or the time budget."""


def classify_status(code: int) -> Literal["ok", "retry", "fatal"]:
    """2xx ok; 429 and 5xx retry; everything else (other 4xx, 1xx, 3xx) is fatal."""
    if _HTTP_OK_MIN <= code <= _HTTP_OK_MAX:
        return "ok"
    if code == _HTTP_TOO_MANY or _HTTP_SERVER_MIN <= code <= _HTTP_SERVER_MAX:
        return "retry"
    return "fatal"


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Backoff parameters. ``jitter`` is the random fraction of each delay (1.0 = full jitter)."""

    max_attempts: int = 5
    max_elapsed_s: float = 30.0
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    jitter: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or self.max_attempts < 1:
            msg = "max_attempts must be >= 1"
            raise ValueError(msg)
        for name in ("max_elapsed_s", "base_delay_s", "max_delay_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                msg = f"{name} must be a positive finite number"
                raise ValueError(msg)
        if not math.isfinite(self.jitter) or not 0.0 <= self.jitter <= 1.0:
            msg = "jitter must be within [0, 1]"
            raise ValueError(msg)

    def backoff(self, attempt: int, rand: float) -> float:
        """Delay after the ``attempt``-th failure (1-based): capped exponential, jittered."""
        ceiling = min(self.max_delay_s, self.base_delay_s * 2.0 ** (attempt - 1))
        return ceiling * (1.0 - self.jitter * rand)


def call_with_retry[T](
    fn: Callable[[], T],
    *,
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    rand: Callable[[], float] = random.random,
) -> T:
    """Call ``fn`` until it returns, retrying :class:`RetryableError` per ``policy``.

    :class:`PublishError` from ``fn`` propagates at once (not retryable). When attempts or the
    time budget run out, :class:`RetryExhaustedError` is raised, chained to the last failure.
    """
    started = monotonic()
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except RetryableError as exc:
            if attempt >= policy.max_attempts:
                msg = f"publish failed after {attempt} attempts: {exc}"
                raise RetryExhaustedError(msg) from exc
            remaining = policy.max_elapsed_s - (monotonic() - started)
            delay = _next_delay(policy, exc, attempt, remaining, rand())
            if delay is None:
                msg = f"publish retry budget exhausted after {attempt} attempts: {exc}"
                raise RetryExhaustedError(msg) from exc
            _log.warning(
                "publish.retry",
                extra={"event": "publish.retry", "attempt": attempt, "delay_s": delay},
            )
            sleep(delay)


def _next_delay(
    policy: RetryPolicy, exc: RetryableError, attempt: int, remaining: float, rand: float
) -> float | None:
    """Seconds to sleep, or ``None`` when the budget does not allow another attempt."""
    if remaining <= 0:
        return None
    hint = exc.retry_after_s
    if hint is not None and math.isfinite(hint) and hint >= 0:
        return min(hint, remaining)
    delay = policy.backoff(attempt, min(max(rand, 0.0), 1.0))
    if delay > remaining:
        return None
    return delay
