"""Internal domain objects."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from ms_trend.core.types import Direction, ReversalType, SignalLabel, Symbol, Timeframe

if TYPE_CHECKING:
    from collections.abc import Mapping

_PROBA_TOL = 1e-6


def _in_unit(value: float) -> bool:
    return math.isfinite(value) and 0.0 <= value <= 1.0


@dataclass(frozen=True, slots=True)
class AnalyticSignal:
    """Fused signal for one symbol, timeframe and bar timestamp."""

    symbol: Symbol
    timeframe: Timeframe
    timestamp: dt.datetime
    direction: Direction
    direction_proba: Mapping[Direction, float]
    reversal: ReversalType
    reversal_proba: float
    label: SignalLabel
    confidence: float
    model_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            msg = "timestamp must be timezone-aware"
            raise ValueError(msg)
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(dt.UTC))

        if set(self.direction_proba) != set(Direction):
            msg = "direction_proba must have exactly one key per Direction"
            raise ValueError(msg)
        if not all(_in_unit(p) for p in self.direction_proba.values()):
            msg = "direction_proba values must be in [0, 1]"
            raise ValueError(msg)
        if abs(sum(self.direction_proba.values()) - 1.0) > _PROBA_TOL:
            msg = "direction_proba must sum to 1"
            raise ValueError(msg)
        if not _in_unit(self.reversal_proba):
            msg = "reversal_proba must be in [0, 1]"
            raise ValueError(msg)
        if not _in_unit(self.confidence):
            msg = "confidence must be in [0, 1]"
            raise ValueError(msg)

        object.__setattr__(self, "direction_proba", MappingProxyType(dict(self.direction_proba)))
        object.__setattr__(self, "model_versions", MappingProxyType(dict(self.model_versions)))

    @property
    def direction_confidence(self) -> float:
        """Probability of the chosen direction."""
        return self.direction_proba[self.direction]
