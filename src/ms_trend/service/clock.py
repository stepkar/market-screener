"""Clock implementations satisfying :class:`ms_trend.core.protocols.Clock`.

All clocks return timezone-aware UTC datetimes.
"""

from __future__ import annotations

import datetime as dt
from typing import Final

_EPOCH: Final = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_MS: Final = dt.timedelta(milliseconds=1)


def ms_to_datetime(ms: int) -> dt.datetime:
    """UTC datetime of a Unix timestamp in milliseconds."""
    return _EPOCH + dt.timedelta(milliseconds=ms)


def datetime_to_ms(value: dt.datetime) -> int:
    """Unix timestamp in whole milliseconds (floor) of an aware datetime."""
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
    """Wall clock."""

    def now(self) -> dt.datetime:
        """Current UTC time."""
        return dt.datetime.now(dt.UTC)


class FixedClock:
    """Clock frozen at a given instant."""

    def __init__(self, now: dt.datetime) -> None:
        self._now = _require_aware_utc(now)

    def now(self) -> dt.datetime:
        """The fixed instant (UTC)."""
        return self._now


class ReplayClock:
    """Manually driven clock for replays; time never goes backwards."""

    def __init__(self, start: dt.datetime) -> None:
        self._now = _require_aware_utc(start)

    def now(self) -> dt.datetime:
        """Current replay time (UTC)."""
        return self._now

    def set(self, ts: dt.datetime) -> None:
        """Jump to ``ts``; must not be earlier than the current time."""
        value = _require_aware_utc(ts)
        if value < self._now:
            msg = "replay clock cannot go backwards"
            raise ValueError(msg)
        self._now = value

    def advance(self, delta: dt.timedelta) -> None:
        """Move forward by a non-negative ``delta``."""
        if delta < dt.timedelta(0):
            msg = "replay clock cannot go backwards"
            raise ValueError(msg)
        self._now = self._now + delta
