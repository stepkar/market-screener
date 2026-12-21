"""Общие перечисления, псевдонимы типов и константы."""

from __future__ import annotations

import datetime as dt
from enum import IntEnum, StrEnum
from typing import Final, NewType


class Timeframe(StrEnum):
    """Поддерживаемые таймфреймы агрегации баров."""

    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"

    @property
    def minutes(self) -> int:
        """Длительность таймфрейма в минутах."""
        return _MINUTES[self]

    @property
    def pandas_rule(self) -> str:
        """Строка смещения pandas для ``resample``."""
        return _PANDAS_RULES[self]

    @property
    def timedelta(self) -> dt.timedelta:
        """Длительность таймфрейма в виде ``datetime.timedelta``."""
        return dt.timedelta(minutes=self.minutes)

    @classmethod
    def ordered(cls) -> tuple[Timeframe, ...]:
        """Все таймфреймы по возрастанию длительности."""
        return tuple(sorted(cls, key=lambda tf: tf.minutes))

    def is_multiple_of(self, other: Timeframe) -> bool:
        """Кратен ли текущий таймфрейм таймфрейму ``other``."""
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
    """Класс устойчивого состояния рынка (задача direction_state)."""

    SELL_HOLD = -1
    NEUTRAL = 0
    BUY_HOLD = 1


class TurnSignal(IntEnum):
    """Класс события разворота (задача turn_detection)."""

    TURN_DOWN = -1
    NO_TURN = 0
    TURN_UP = 1


class DecisionSignal(IntEnum):
    """Итоговый класс решения (задача decision)."""

    SELL = -1
    NO_SIGNAL = 0
    BUY = 1


class Task(StrEnum):
    """Задача предсказания."""

    DIRECTION_STATE = "direction_state"
    TURN_DETECTION = "turn_detection"
    DECISION = "decision"

    @property
    def classes(self) -> type[DirectionState] | type[TurnSignal] | type[DecisionSignal]:
        """Перечисление классов для данной задачи."""
        return _TASK_CLASSES[self]


_TASK_CLASSES: Final[dict[Task, type[DirectionState] | type[TurnSignal] | type[DecisionSignal]]] = {
    Task.DIRECTION_STATE: DirectionState,
    Task.TURN_DETECTION: TurnSignal,
    Task.DECISION: DecisionSignal,
}


class ResultStatus(StrEnum):
    """Исход одного инференса."""

    OK = "OK"
    NO_SIGNAL = "NO_SIGNAL"


class ReasonCode(StrEnum):
    """Причина отсутствия сигнала.

    Порядок объявления задаёт фиксированный порядок проверок: первая не пройденная проверка
    определяет итоговый код.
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
    """Готовность входного окна."""

    READY = "READY"
    WARMUP = "WARMUP"
    NOT_READY = "NOT_READY"


class RunMode(StrEnum):
    """Режим работы сервиса."""

    DRY_RUN = "dry_run"
    SHADOW = "shadow"


Symbol = NewType("Symbol", str)
ModelVersion = NewType("ModelVersion", str)

TIMESTAMP: Final = "timestamp"
DS_COLUMNS: Final = ("rd_value", "open", "high", "low", "close", "volume")
OHLCV_COLUMNS: Final = ("open", "high", "low", "close", "volume")
LOOKBACK_STEPS: Final = 64
ALL_SYMBOLS: Final = "*"  # маска разрешённых тикеров: список наблюдения динамический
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
    """Имена элементов перечисления классов по возрастанию числового кода."""
    return tuple(m.name for m in sorted(enum_cls, key=int))
