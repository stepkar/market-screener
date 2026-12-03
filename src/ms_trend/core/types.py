"""Shared enums, aliases and constants."""

from __future__ import annotations

import datetime as dt
from enum import IntEnum, StrEnum
from typing import Final, NewType


class Timeframe(StrEnum):
    """Supported bar aggregation timeframes."""

    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"

    @property
    def minutes(self) -> int:
        """Length of the timeframe in minutes."""
        return _MINUTES[self]

    @property
    def pandas_rule(self) -> str:
        """Pandas offset alias usable in ``resample``."""
        return _PANDAS_RULES[self]

    @property
    def timedelta(self) -> dt.timedelta:
        """Length of the timeframe as ``datetime.timedelta``."""
        return dt.timedelta(minutes=self.minutes)

    @classmethod
    def ordered(cls) -> tuple[Timeframe, ...]:
        """All timeframes ascending by length."""
        return tuple(sorted(cls, key=lambda tf: tf.minutes))

    def is_multiple_of(self, other: Timeframe) -> bool:
        """Whether this timeframe is a whole multiple of ``other``."""
        return self.minutes % other.minutes == 0


_MINUTES: Final[dict[Timeframe, int]] = {
    Timeframe.M1: 1,
    Timeframe.M5: 5,
    Timeframe.M15: 15,
    Timeframe.H1: 60,
    Timeframe.H4: 240,
    Timeframe.D1: 1440,
}

_PANDAS_RULES: Final[dict[Timeframe, str]] = {
    Timeframe.M1: "1min",
    Timeframe.M5: "5min",
    Timeframe.M15: "15min",
    Timeframe.H1: "1h",
    Timeframe.H4: "4h",
    Timeframe.D1: "1D",
}


class Direction(IntEnum):
    """Trend direction class."""

    DOWN = -1
    FLAT = 0
    UP = 1


class ReversalType(IntEnum):
    """Reversal class; TOP means a rise turning down."""

    NONE = 0
    TOP = 1
    BOTTOM = 2


class Task(StrEnum):
    """Prediction task."""

    DIRECTION = "direction"
    REVERSAL = "reversal"


class Device(StrEnum):
    """Compute device."""

    AUTO = "auto"
    CPU = "cpu"
    MPS = "mps"


class Profile(StrEnum):
    """Service deployment profile."""

    LITE = "lite"
    FULL = "full"


class SignalLabel(StrEnum):
    """Final fused signal label."""

    STRONG_UP = "strong_up"
    UP = "up"
    NEUTRAL = "neutral"
    DOWN = "down"
    STRONG_DOWN = "strong_down"
    REVERSAL_UP = "reversal_up"
    REVERSAL_DOWN = "reversal_down"


Symbol = NewType("Symbol", str)
ModelVersion = NewType("ModelVersion", str)

TIMESTAMP: Final = "timestamp"
OHLCV_COLUMNS: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")
