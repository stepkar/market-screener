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


class DirectionState(IntEnum):
    """Persistent market state class (direction_state task)."""

    SELL_HOLD = -1
    NEUTRAL = 0
    BUY_HOLD = 1


class TurnSignal(IntEnum):
    """Turn event class (turn_detection task)."""

    TURN_DOWN = -1
    NO_TURN = 0
    TURN_UP = 1


class DecisionSignal(IntEnum):
    """Final decision class (decision task)."""

    SELL = -1
    NO_SIGNAL = 0
    BUY = 1


class Task(StrEnum):
    """Prediction task."""

    DIRECTION_STATE = "direction_state"
    TURN_DETECTION = "turn_detection"
    DECISION = "decision"

    @property
    def classes(self) -> type[DirectionState] | type[TurnSignal] | type[DecisionSignal]:
        """Label enum of this task."""
        return _TASK_CLASSES[self]


_TASK_CLASSES: Final[dict[Task, type[DirectionState] | type[TurnSignal] | type[DecisionSignal]]] = {
    Task.DIRECTION_STATE: DirectionState,
    Task.TURN_DETECTION: TurnSignal,
    Task.DECISION: DecisionSignal,
}


class ResultStatus(StrEnum):
    """Outcome of one inference."""

    OK = "OK"
    NO_SIGNAL = "NO_SIGNAL"


class ReasonCode(StrEnum):
    """Why no signal was produced.

    Declaration order is the fixed validation order (architecture section 11.3):
    the first failing check determines the code.
    """

    NOT_READY = "NOT_READY"
    WARMUP = "WARMUP"
    SCHEMA_ERROR = "SCHEMA_ERROR"
    WRONG_SHAPE = "WRONG_SHAPE"
    NON_FINITE = "NON_FINITE"
    INVALID_VALUES = "INVALID_VALUES"
    UNKNOWN_SYMBOL = "UNKNOWN_SYMBOL"
    GAP = "GAP"
    UNCLOSED_BAR = "UNCLOSED_BAR"
    STALE = "STALE"
    DUPLICATE = "DUPLICATE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    MODEL_INCOMPATIBLE = "MODEL_INCOMPATIBLE"
    MODEL_ERROR = "MODEL_ERROR"


class WindowState(StrEnum):
    """Readiness of an input window."""

    READY = "READY"
    WARMUP = "WARMUP"
    NOT_READY = "NOT_READY"


class RunMode(StrEnum):
    """Service run mode."""

    DRY_RUN = "dry_run"
    SHADOW = "shadow"


Symbol = NewType("Symbol", str)
ModelVersion = NewType("ModelVersion", str)

TIMESTAMP: Final = "timestamp"
DS_COLUMNS: Final = ("rd_value", "open", "high", "low", "close", "volume")
OHLCV_COLUMNS: Final = ("open", "high", "low", "close", "volume")
LOOKBACK_STEPS: Final = 64
ALL_SYMBOLS: Final = "*"  # allowed-symbols wildcard: the watchlist is dynamic
RAW_COLUMNS: Final = (
    "timestamp",
    "symbol",
    "rd_value",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "signal_barrier",
)
MARKET_BARS_COLUMNS: Final = ("timestamp", "symbol", *DS_COLUMNS)
RAW_ONLY_COLUMNS: Final = frozenset({"signal_barrier"})
FORBIDDEN_MODEL_INPUTS: Final = frozenset({"signal_barrier", "rating"})


def class_names(enum_cls: type[IntEnum]) -> tuple[str, ...]:
    """Member names of a label enum ordered by code ascending."""
    return tuple(m.name for m in sorted(enum_cls, key=int))
