"""Повторы с экспоненциальным backoff и джиттером для публикации результатов.

``call_with_retry`` не привязан к HTTP: публикатор превращает временный сбой в
:class:`RetryableError`, а фатальный — в :class:`PublishError`. Время и генератор случайных
чисел внедряются, поэтому тесты не ждут в ``sleep``. Общий бюджет времени (``max_elapsed_s``)
никогда не превышается ожиданием: если следующая пауза не укладывается в остаток, попытки
прекращаются.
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
    """Попытка публикации сорвалась, но повтор может оказаться успешным.

    ``retry_after_s`` — подсказка получателя (секунды из ``Retry-After``) или ``None``.
    """

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class FatalPublishError(PublishError):
    """Получатель окончательно отклонил результат (неповторяемый HTTP-статус)."""


class RetryExhaustedError(PublishError):
    """Временные ошибки исчерпали число попыток или бюджет времени."""


def classify_status(code: int) -> Literal["ok", "retry", "fatal"]:
    """2xx — ok; 429 и 5xx — retry; всё остальное (прочие 4xx, 1xx, 3xx) — fatal."""
    if _HTTP_OK_MIN <= code <= _HTTP_OK_MAX:
        return "ok"
    if code == _HTTP_TOO_MANY or _HTTP_SERVER_MIN <= code <= _HTTP_SERVER_MAX:
        return "retry"
    return "fatal"


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Параметры backoff. ``jitter`` — случайная доля задержки (1.0 = полный джиттер)."""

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
        """Задержка после ``attempt``-й неудачи (с 1): ограниченный экспоненциальный backoff."""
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
    """Вызывать ``fn`` до успеха, повторяя при :class:`RetryableError` по политике ``policy``.

    :class:`PublishError` из ``fn`` пробрасывается сразу (без повторов). Когда исчерпаны попытки
    или бюджет времени, выбрасывается :class:`RetryExhaustedError` с привязкой к последней ошибке.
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
    """Секунды ожидания или ``None``, если остаток бюджета не позволяет новую попытку."""
    if remaining <= 0:
        return None
    hint = exc.retry_after_s
    if hint is not None and math.isfinite(hint) and hint >= 0:
        return min(hint, remaining)
    delay = policy.backoff(attempt, min(max(rand, 0.0), 1.0))
    if delay > remaining:
        return None
    return delay
