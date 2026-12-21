"""Реализации часов, удовлетворяющие :class:`ms_trend.core.protocols.Clock`.

Все часы возвращают timezone-aware значения ``datetime`` в UTC.
"""

from __future__ import annotations

import datetime as dt
from typing import Final

_EPOCH: Final = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_MS: Final = dt.timedelta(milliseconds=1)


def ms_to_datetime(ms: int) -> dt.datetime:
    """UTC ``datetime`` по Unix-метке времени в миллисекундах."""
    return _EPOCH + dt.timedelta(milliseconds=ms)


def datetime_to_ms(value: dt.datetime) -> int:
    """Unix-метка времени в целых миллисекундах (округление вниз) для aware ``datetime``."""
    if value.tzinfo is None or value.utcoffset() is None:
        msg = "datetime must be timezone-aware"
        raise ValueError(msg)
    return (value - _EPOCH) // _MS


def _require_aware_utc(value: dt.datetime) -> dt.datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        msg = "datetime must be timezone-aware"
        raise ValueError(msg)
    return value.astimezone(dt.UTC)


class SystemClock:
    """Системные часы (wall clock)."""

    def now(self) -> dt.datetime:
        """Текущее время в UTC."""
        return dt.datetime.now(dt.UTC)


class FixedClock:
    """Часы, замороженные на заданном моменте времени."""

    def __init__(self, now: dt.datetime) -> None:
        self._now = _require_aware_utc(now)

    def now(self) -> dt.datetime:
        """Зафиксированный момент времени (UTC)."""
        return self._now


class ReplayClock:
    """Управляемые вручную часы для реплея; время не может идти назад."""

    def __init__(self, start: dt.datetime) -> None:
        self._now = _require_aware_utc(start)

    def now(self) -> dt.datetime:
        """Текущее время реплея (UTC)."""
        return self._now

    def set(self, ts: dt.datetime) -> None:
        """Перевести часы на ``ts``; значение не может быть раньше текущего времени."""
        value = _require_aware_utc(ts)
        if value < self._now:
            msg = "replay clock cannot go backwards"
            raise ValueError(msg)
        self._now = value

    def advance(self, delta: dt.timedelta) -> None:
        """Сдвинуть часы вперёд на неотрицательную ``delta``."""
        if delta < dt.timedelta(0):
            msg = "replay clock cannot go backwards"
            raise ValueError(msg)
        self._now = self._now + delta
