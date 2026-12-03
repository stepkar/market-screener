"""Tests for core.schemas."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from ms_trend.core.domain import AnalyticSignal
from ms_trend.core.schemas import (
    Bar,
    BarsRequest,
    DirectionPrediction,
    DirectionProba,
    DirectionResponse,
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    ReversalPrediction,
    ReversalProba,
    ReversalResponse,
    SignalOut,
    SignalResponse,
)
from ms_trend.core.types import (
    OHLCV_COLUMNS,
    Direction,
    Profile,
    ReversalType,
    SignalLabel,
    Symbol,
    Task,
    Timeframe,
)

T0 = dt.datetime(2024, 1, 1, 12, 0, tzinfo=dt.UTC)


def bar_dict(minute: int = 0, /, **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "timestamp": T0 + dt.timedelta(minutes=minute),
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "volume": 10.0,
    }
    data.update(overrides)
    return data


def request_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "symbol": "BTCUSDT",
        "timeframes": ["1m", "15m"],
        "bars": [bar_dict(0), bar_dict(1), bar_dict(5)],
    }
    data.update(overrides)
    return data


# --- Bar -------------------------------------------------------------------------------------


def test_bar_valid() -> None:
    bar = Bar.model_validate(bar_dict())
    assert bar.timestamp == T0
    assert bar.volume == 10.0


def test_bar_zero_volume_ok() -> None:
    assert Bar.model_validate(bar_dict(volume=0.0)).volume == 0.0


def test_bar_normalizes_to_utc() -> None:
    tz = dt.timezone(dt.timedelta(hours=5, minutes=30))
    bar = Bar.model_validate(bar_dict(timestamp=dt.datetime(2024, 1, 1, 17, 30, tzinfo=tz)))
    assert bar.timestamp == T0
    assert bar.timestamp.utcoffset() == dt.timedelta(0)


def test_bar_parses_iso_string() -> None:
    bar = Bar.model_validate(bar_dict(timestamp="2024-01-01T15:00:00+03:00"))
    assert bar.timestamp == T0


@pytest.mark.parametrize(
    "overrides",
    [
        {"high": 100.0},  # below close
        {"high": 100.0, "close": 100.0, "open": 100.5},  # below open
        {"low": 100.6},  # above close and open
    ],
)
def test_bar_ohlc_consistency(overrides: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        Bar.model_validate(bar_dict(**overrides))


def test_bar_low_above_open() -> None:
    with pytest.raises(ValidationError, match="low must be"):
        Bar.model_validate(bar_dict(low=100.2, open=100.0, close=100.5))


def test_bar_naive_datetime_rejected() -> None:
    with pytest.raises(ValidationError):
        Bar.model_validate(bar_dict(timestamp=dt.datetime(2024, 1, 1, 12, 0)))


@pytest.mark.parametrize(
    "ts",
    [
        dt.datetime(2024, 1, 1, 12, 0, 30, tzinfo=dt.UTC),
        dt.datetime(2024, 1, 1, 12, 0, 0, 1, tzinfo=dt.UTC),
    ],
)
def test_bar_not_minute_aligned(ts: dt.datetime) -> None:
    with pytest.raises(ValidationError, match="whole minute"):
        Bar.model_validate(bar_dict(timestamp=ts))


@pytest.mark.parametrize("field", ["open", "high", "low", "close", "volume"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_bar_rejects_non_finite(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        Bar.model_validate(bar_dict(**{field: value}))


def test_bar_rejects_negative_volume_and_non_positive_price() -> None:
    with pytest.raises(ValidationError):
        Bar.model_validate(bar_dict(volume=-1.0))
    with pytest.raises(ValidationError):
        Bar.model_validate(bar_dict(low=0.0))


def test_bar_forbids_extra_and_is_frozen() -> None:
    with pytest.raises(ValidationError):
        Bar.model_validate(bar_dict(extra=1))
    bar = Bar.model_validate(bar_dict())
    with pytest.raises(ValidationError):
        bar.volume = 5.0  # type: ignore[misc]  # frozen model


# --- BarsRequest -----------------------------------------------------------------------------


def test_request_valid_with_gaps() -> None:
    req = BarsRequest.model_validate(request_dict(symbol="  BTCUSDT "))
    assert req.symbol == "BTCUSDT"
    assert req.timeframes == [Timeframe.M1, Timeframe.M15]
    assert len(req.bars) == 3


@pytest.mark.parametrize("symbol", ["", "   ", "x" * 65])
def test_request_symbol_length(symbol: str) -> None:
    with pytest.raises(ValidationError):
        BarsRequest.model_validate(request_dict(symbol=symbol))


def test_request_duplicate_timeframes() -> None:
    with pytest.raises(ValidationError, match="unique"):
        BarsRequest.model_validate(request_dict(timeframes=["1m", "1m"]))


def test_request_empty_lists() -> None:
    with pytest.raises(ValidationError):
        BarsRequest.model_validate(request_dict(timeframes=[]))
    with pytest.raises(ValidationError):
        BarsRequest.model_validate(request_dict(bars=[]))


def test_request_unknown_timeframe() -> None:
    with pytest.raises(ValidationError):
        BarsRequest.model_validate(request_dict(timeframes=["2m"]))


@pytest.mark.parametrize("minutes", [[0, 0], [1, 0], [0, 2, 1]])
def test_request_bars_must_increase(minutes: list[int]) -> None:
    bars = [bar_dict(m) for m in minutes]
    with pytest.raises(ValidationError, match="strictly increasing"):
        BarsRequest.model_validate(request_dict(bars=bars))


def test_to_frame() -> None:
    frame = BarsRequest.model_validate(request_dict()).to_frame()
    assert list(frame.columns) == list(OHLCV_COLUMNS)
    assert (frame.dtypes == "float64").all()
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert str(frame.index.tz) == "UTC"
    assert frame.index.name == "timestamp"
    assert frame.index.is_monotonic_increasing
    assert list(frame.index) == [T0, T0 + dt.timedelta(minutes=1), T0 + dt.timedelta(minutes=5)]
    assert frame.iloc[0].tolist() == [100.0, 101.0, 99.0, 100.5, 10.0]


# --- Probabilities ---------------------------------------------------------------------------


def test_direction_proba_roundtrip() -> None:
    mapping = {Direction.DOWN: 0.1, Direction.FLAT: 0.2, Direction.UP: 0.7}
    proba = DirectionProba.from_mapping(mapping)
    assert (proba.down, proba.flat, proba.up) == (0.1, 0.2, 0.7)
    assert proba.to_mapping() == mapping


def test_reversal_proba_roundtrip() -> None:
    mapping = {ReversalType.NONE: 0.8, ReversalType.TOP: 0.1, ReversalType.BOTTOM: 0.1}
    proba = ReversalProba.from_mapping(mapping)
    assert (proba.none, proba.top, proba.bottom) == (0.8, 0.1, 0.1)
    assert proba.to_mapping() == mapping


def test_proba_validation() -> None:
    with pytest.raises(ValidationError, match="sum to 1"):
        DirectionProba(down=0.5, flat=0.5, up=0.5)
    with pytest.raises(ValidationError):
        DirectionProba(down=-0.1, flat=0.6, up=0.5)
    with pytest.raises(ValidationError, match="sum to 1"):
        ReversalProba(none=0.1, top=0.1, bottom=0.1)
    with pytest.raises(ValidationError):
        ReversalProba(none=1.5, top=-0.5, bottom=0.0)
    DirectionProba(down=0.2, flat=0.3, up=0.5 + 1e-8)


# --- Predictions / Direction fields ----------------------------------------------------------


def direction_prediction(direction: object) -> dict[str, Any]:
    return {
        "timeframe": "1m",
        "timestamp": T0.isoformat(),
        "direction": direction,
        "proba": {"down": 0.1, "flat": 0.2, "up": 0.7},
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("UP", Direction.UP),
        ("up", Direction.UP),
        (" Down ", Direction.DOWN),
        ("flat", Direction.FLAT),
        (1, Direction.UP),
        (-1, Direction.DOWN),
        (0, Direction.FLAT),
        (Direction.UP, Direction.UP),
    ],
)
def test_direction_field_parsing(raw: object, expected: Direction) -> None:
    pred = DirectionPrediction.model_validate(direction_prediction(raw))
    assert pred.direction is expected


@pytest.mark.parametrize("raw", ["sideways", 2, True, None, 1.5])
def test_direction_field_rejects(raw: object) -> None:
    with pytest.raises(ValidationError):
        DirectionPrediction.model_validate(direction_prediction(raw))


def test_direction_serializes_by_name_in_json_only() -> None:
    pred = DirectionPrediction.model_validate(direction_prediction(1))
    assert json.loads(pred.model_dump_json())["direction"] == "UP"
    assert pred.model_dump()["direction"] is Direction.UP
    assert pred.model_dump(mode="python")["direction"] == 1


def test_direction_json_roundtrip() -> None:
    response = DirectionResponse(
        symbol="BTCUSDT",
        predictions=[DirectionPrediction.model_validate(direction_prediction("DOWN"))],
        model_versions={"direction/1m": "v1"},
    )
    again = DirectionResponse.model_validate_json(response.model_dump_json())
    assert again == response
    assert json.loads(response.model_dump_json())["predictions"][0]["direction"] == "DOWN"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("TOP", ReversalType.TOP), ("bottom", ReversalType.BOTTOM), (0, ReversalType.NONE)],
)
def test_reversal_response_roundtrip(raw: object, expected: ReversalType) -> None:
    response = ReversalResponse(
        symbol="ETHUSDT",
        predictions=[
            ReversalPrediction.model_validate(
                {
                    "timeframe": "5m",
                    "timestamp": T0,
                    "reversal": raw,
                    "proba": {"none": 0.8, "top": 0.1, "bottom": 0.1},
                }
            )
        ],
        model_versions={},
    )
    assert response.predictions[0].reversal is expected
    data = json.loads(response.model_dump_json())
    assert data["predictions"][0]["reversal"] == expected.name
    assert ReversalResponse.model_validate_json(response.model_dump_json()) == response


# --- Signal ----------------------------------------------------------------------------------


def domain_signal() -> AnalyticSignal:
    return AnalyticSignal(
        symbol=Symbol("BTCUSDT"),
        timeframe=Timeframe.H1,
        timestamp=T0,
        direction=Direction.UP,
        direction_proba={Direction.DOWN: 0.1, Direction.FLAT: 0.2, Direction.UP: 0.7},
        reversal=ReversalType.TOP,
        reversal_proba=0.65,
        label=SignalLabel.REVERSAL_DOWN,
        confidence=0.7,
        model_versions={"direction/1h": "v1"},
    )


def test_signal_out_from_domain() -> None:
    out = SignalOut.from_domain(domain_signal())
    assert out.timeframe is Timeframe.H1
    assert out.timestamp == T0
    assert out.direction is Direction.UP
    assert out.direction_proba.up == 0.7
    assert out.reversal is ReversalType.TOP
    assert out.reversal_proba == 0.65
    assert out.label is SignalLabel.REVERSAL_DOWN
    assert out.confidence == 0.7


def test_signal_response_json() -> None:
    response = SignalResponse(
        symbol="BTCUSDT",
        signals=[SignalOut.from_domain(domain_signal())],
        model_versions={"direction/1h": "v1"},
    )
    data = json.loads(response.model_dump_json())
    signal = data["signals"][0]
    assert signal["direction"] == "UP"
    assert signal["reversal"] == "TOP"
    assert signal["label"] == "reversal_down"
    assert signal["timeframe"] == "1h"
    assert SignalResponse.model_validate_json(response.model_dump_json()) == response


def test_signal_out_range_checks() -> None:
    data = SignalOut.from_domain(domain_signal()).model_dump()
    with pytest.raises(ValidationError):
        SignalOut.model_validate({**data, "confidence": 1.5})
    with pytest.raises(ValidationError):
        SignalOut.model_validate({**data, "reversal_proba": -0.1})


# --- Misc models -----------------------------------------------------------------------------


def test_model_info_defaults() -> None:
    info = ModelInfo(task=Task.DIRECTION, timeframe=Timeframe.M1, version="v1", kind="lightgbm")
    assert info.metrics == {}
    assert info.trained_at is None
    with pytest.raises(ValidationError):
        ModelInfo(
            task=Task.DIRECTION,
            timeframe=Timeframe.M1,
            version="v1",
            kind="lightgbm",
            trained_at=dt.datetime(2024, 1, 1),
        )


def test_health_response() -> None:
    health = HealthResponse(status="ok", profile=Profile.LITE, models_loaded=0, version="0.1.0")
    assert health.status == "ok"
    with pytest.raises(ValidationError):
        HealthResponse(status="bad", profile=Profile.LITE, models_loaded=0, version="x")  # type: ignore[arg-type]  # invalid on purpose
    with pytest.raises(ValidationError):
        HealthResponse(status="ok", profile=Profile.LITE, models_loaded=-1, version="x")


def test_error_response() -> None:
    err = ErrorResponse(error="bad_request", detail="oops")
    assert json.loads(err.model_dump_json()) == {"error": "bad_request", "detail": "oops"}
