"""HTTP boundary schemas."""

from __future__ import annotations

import datetime as dt
import math
from enum import IntEnum
from itertools import pairwise
from typing import TYPE_CHECKING, Annotated, Literal, Self

import numpy as np
import pandas as pd
from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PlainSerializer,
    PositiveFloat,
    StringConstraints,
    field_validator,
    model_validator,
)

from ms_trend.core.types import (
    OHLCV_COLUMNS,
    TIMESTAMP,
    Direction,
    Profile,
    ReversalType,
    SignalLabel,
    Task,
    Timeframe,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ms_trend.core.domain import AnalyticSignal

_PROBA_TOL = 1e-6


def _parse_int_enum[E: IntEnum](enum_cls: type[E], value: object) -> object:
    """Parse an IntEnum from a member, case-insensitive name, or int; else pass through."""
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls[value.strip().upper()]
        except KeyError:
            msg = f"unknown {enum_cls.__name__} name: {value!r}"
            raise ValueError(msg) from None
    if isinstance(value, bool):
        msg = f"{enum_cls.__name__} must not be a bool"
        raise ValueError(msg)
    if isinstance(value, int):
        try:
            return enum_cls(value)
        except ValueError:
            msg = f"unknown {enum_cls.__name__} value: {value!r}"
            raise ValueError(msg) from None
    return value


def _parse_direction(value: object) -> object:
    return _parse_int_enum(Direction, value)


def _parse_reversal(value: object) -> object:
    return _parse_int_enum(ReversalType, value)


def _enum_name(value: IntEnum) -> str:
    return value.name


DirectionField = Annotated[
    Direction,
    BeforeValidator(_parse_direction),
    PlainSerializer(_enum_name, return_type=str, when_used="json"),
]
ReversalField = Annotated[
    ReversalType,
    BeforeValidator(_parse_reversal),
    PlainSerializer(_enum_name, return_type=str, when_used="json"),
]

Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class ApiModel(BaseModel):
    """Base class for API models: immutable, strict about extras, finite floats."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


def _check_proba_sum(values: tuple[float, ...]) -> None:
    if not math.isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=_PROBA_TOL):
        msg = "probabilities must sum to 1"
        raise ValueError(msg)


class Bar(ApiModel):
    """One minute OHLCV bar."""

    timestamp: AwareDatetime
    open: PositiveFloat
    high: PositiveFloat
    low: PositiveFloat
    close: PositiveFloat
    volume: NonNegativeFloat

    @field_validator("timestamp")
    @classmethod
    def _utc_minute_aligned(cls, value: dt.datetime) -> dt.datetime:
        value = value.astimezone(dt.UTC)
        if value.second != 0 or value.microsecond != 0:
            msg = "timestamp must be aligned to a whole minute"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _check_ohlc(self) -> Self:
        if self.high < max(self.open, self.close):
            msg = "high must be >= max(open, close)"
            raise ValueError(msg)
        if self.low > min(self.open, self.close):
            msg = "low must be <= min(open, close)"
            raise ValueError(msg)
        return self


class BarsRequest(ApiModel):
    """Request carrying 1m bars and the timeframes to predict."""

    symbol: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    timeframes: Annotated[list[Timeframe], Field(min_length=1)]
    bars: Annotated[list[Bar], Field(min_length=1)]

    @field_validator("timeframes")
    @classmethod
    def _unique_timeframes(cls, value: list[Timeframe]) -> list[Timeframe]:
        if len(set(value)) != len(value):
            msg = "timeframes must be unique"
            raise ValueError(msg)
        return value

    @field_validator("bars")
    @classmethod
    def _increasing_bars(cls, value: list[Bar]) -> list[Bar]:
        for prev, cur in pairwise(value):
            if cur.timestamp <= prev.timestamp:
                msg = "bar timestamps must be strictly increasing"
                raise ValueError(msg)
        return value

    def to_frame(self) -> pd.DataFrame:
        """OHLCV frame indexed by UTC timestamp, float64 columns."""
        index = pd.DatetimeIndex([b.timestamp for b in self.bars], tz="UTC", name=TIMESTAMP)
        data = np.array(
            [[b.open, b.high, b.low, b.close, b.volume] for b in self.bars], dtype=float
        )
        return pd.DataFrame(data, index=index, columns=list(OHLCV_COLUMNS))


class DirectionProba(ApiModel):
    """Direction class probabilities."""

    down: Probability
    flat: Probability
    up: Probability

    @model_validator(mode="after")
    def _sums_to_one(self) -> Self:
        _check_proba_sum((self.down, self.flat, self.up))
        return self

    @classmethod
    def from_mapping(cls, m: Mapping[Direction, float]) -> Self:
        """Build from a ``Direction`` keyed mapping."""
        return cls(down=m[Direction.DOWN], flat=m[Direction.FLAT], up=m[Direction.UP])

    def to_mapping(self) -> dict[Direction, float]:
        """Convert to a ``Direction`` keyed dict."""
        return {Direction.DOWN: self.down, Direction.FLAT: self.flat, Direction.UP: self.up}


class ReversalProba(ApiModel):
    """Reversal class probabilities."""

    none: Probability
    top: Probability
    bottom: Probability

    @model_validator(mode="after")
    def _sums_to_one(self) -> Self:
        _check_proba_sum((self.none, self.top, self.bottom))
        return self

    @classmethod
    def from_mapping(cls, m: Mapping[ReversalType, float]) -> Self:
        """Build from a ``ReversalType`` keyed mapping."""
        return cls(
            none=m[ReversalType.NONE], top=m[ReversalType.TOP], bottom=m[ReversalType.BOTTOM]
        )

    def to_mapping(self) -> dict[ReversalType, float]:
        """Convert to a ``ReversalType`` keyed dict."""
        return {
            ReversalType.NONE: self.none,
            ReversalType.TOP: self.top,
            ReversalType.BOTTOM: self.bottom,
        }


class DirectionPrediction(ApiModel):
    """Direction prediction for one timeframe."""

    timeframe: Timeframe
    timestamp: AwareDatetime
    direction: DirectionField
    proba: DirectionProba


class ReversalPrediction(ApiModel):
    """Reversal prediction for one timeframe."""

    timeframe: Timeframe
    timestamp: AwareDatetime
    reversal: ReversalField
    proba: ReversalProba


class DirectionResponse(ApiModel):
    """Response of the direction endpoint."""

    symbol: str
    predictions: list[DirectionPrediction]
    model_versions: dict[str, str]


class ReversalResponse(ApiModel):
    """Response of the reversal endpoint."""

    symbol: str
    predictions: list[ReversalPrediction]
    model_versions: dict[str, str]


class SignalOut(ApiModel):
    """Fused signal for one timeframe."""

    timeframe: Timeframe
    timestamp: AwareDatetime
    direction: DirectionField
    direction_proba: DirectionProba
    reversal: ReversalField
    reversal_proba: Probability
    label: SignalLabel
    confidence: Probability

    @classmethod
    def from_domain(cls, signal: AnalyticSignal) -> Self:
        """Build from the internal domain signal."""
        return cls(
            timeframe=signal.timeframe,
            timestamp=signal.timestamp,
            direction=signal.direction,
            direction_proba=DirectionProba.from_mapping(signal.direction_proba),
            reversal=signal.reversal,
            reversal_proba=signal.reversal_proba,
            label=signal.label,
            confidence=signal.confidence,
        )


class SignalResponse(ApiModel):
    """Response of the signal endpoint."""

    symbol: str
    signals: list[SignalOut]
    model_versions: dict[str, str]


class ModelInfo(ApiModel):
    """Metadata of a loaded model."""

    task: Task
    timeframe: Timeframe
    version: str
    kind: str
    metrics: dict[str, float] = {}
    trained_at: AwareDatetime | None = None


class HealthResponse(ApiModel):
    """Service health."""

    status: Literal["ok", "degraded"]
    profile: Profile
    models_loaded: Annotated[int, Field(ge=0)]
    version: str


class ErrorResponse(ApiModel):
    """Error payload."""

    error: str
    detail: str
