"""Tests for core.types."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from ms_trend.core.types import (
    DS_COLUMNS,
    FORBIDDEN_MODEL_INPUTS,
    LOOKBACK_STEPS,
    MARKET_BARS_COLUMNS,
    OHLCV_COLUMNS,
    RAW_COLUMNS,
    RAW_ONLY_COLUMNS,
    DecisionSignal,
    DirectionState,
    ReasonCode,
    ResultStatus,
    RunMode,
    Task,
    Timeframe,
    TurnSignal,
    WindowState,
    class_names,
)

EXPECTED = [
    (Timeframe.M1, 1, "1min"),
    (Timeframe.M5, 5, "5min"),
    (Timeframe.M15, 15, "15min"),
    (Timeframe.H1, 60, "1h"),
    (Timeframe.H4, 240, "4h"),
    (Timeframe.D1, 1440, "1D"),
]


@pytest.mark.parametrize(("tf", "minutes", "rule"), EXPECTED)
def test_timeframe_properties(tf: Timeframe, minutes: int, rule: str) -> None:
    assert tf.minutes == minutes
    assert tf.pandas_rule == rule
    assert tf.timedelta == dt.timedelta(minutes=minutes)
    assert pd.Timedelta(rule) == pd.Timedelta(minutes=minutes)


def test_timeframe_values_and_parsing() -> None:
    assert Timeframe("1h") is Timeframe.H1
    assert [tf.value for tf in Timeframe] == ["1m", "5m", "15m", "1h", "4h", "1d"]


def test_ordered_is_ascending() -> None:
    ordered = Timeframe.ordered()
    assert ordered == tuple(Timeframe)
    assert [tf.minutes for tf in ordered] == sorted(tf.minutes for tf in ordered)


def test_is_multiple_of() -> None:
    assert Timeframe.H1.is_multiple_of(Timeframe.M15)
    assert Timeframe.D1.is_multiple_of(Timeframe.H4)
    assert Timeframe.M5.is_multiple_of(Timeframe.M5)
    assert not Timeframe.M5.is_multiple_of(Timeframe.M15)
    assert not Timeframe.H4.is_multiple_of(Timeframe.D1)


@pytest.mark.parametrize("tf", list(Timeframe))
def test_pandas_rule_resamples(tf: Timeframe) -> None:
    index = pd.date_range("2024-01-01", periods=3 * tf.minutes, freq="1min", tz="UTC")
    frame = pd.DataFrame({"close": range(len(index))}, index=index)
    out = frame.resample(tf.pandas_rule).last()
    assert len(out) == 3
    assert (out.index[1] - out.index[0]) == tf.timedelta


def test_numeric_codes_are_frozen() -> None:
    assert [(m.name, m.value) for m in DirectionState] == [
        ("SELL_HOLD", -1),
        ("NEUTRAL", 0),
        ("BUY_HOLD", 1),
    ]
    assert [(m.name, m.value) for m in TurnSignal] == [
        ("TURN_DOWN", -1),
        ("NO_TURN", 0),
        ("TURN_UP", 1),
    ]
    assert [(m.name, m.value) for m in DecisionSignal] == [
        ("SELL", -1),
        ("NO_SIGNAL", 0),
        ("BUY", 1),
    ]


def test_task_values_and_classes() -> None:
    assert [t.value for t in Task] == ["direction_state", "turn_detection", "decision"]
    assert Task.DIRECTION_STATE.classes is DirectionState
    assert Task.TURN_DETECTION.classes is TurnSignal
    assert Task.DECISION.classes is DecisionSignal


def test_reason_codes_exact_and_ordered() -> None:
    expected = [
        "NOT_READY",
        "WARMUP",
        "SCHEMA_ERROR",
        "WRONG_SHAPE",
        "NON_FINITE",
        "INVALID_VALUES",
        "UNKNOWN_SYMBOL",
        "GAP",
        "UNCLOSED_BAR",
        "STALE",
        "DUPLICATE",
        "MODEL_UNAVAILABLE",
        "MODEL_INCOMPATIBLE",
        "MODEL_ERROR",
    ]
    assert [r.name for r in ReasonCode] == expected
    assert [r.value for r in ReasonCode] == expected


def test_status_state_mode_values() -> None:
    assert [(m.name, m.value) for m in ResultStatus] == [("OK", "OK"), ("NO_SIGNAL", "NO_SIGNAL")]
    assert [m.value for m in WindowState] == ["READY", "WARMUP", "NOT_READY"]
    assert [m.name for m in WindowState] == ["READY", "WARMUP", "NOT_READY"]
    assert RunMode.DRY_RUN.value == "dry_run"
    assert RunMode.SHADOW.value == "shadow"


def test_class_names_ordered_by_code() -> None:
    assert class_names(DirectionState) == ("SELL_HOLD", "NEUTRAL", "BUY_HOLD")
    assert class_names(TurnSignal) == ("TURN_DOWN", "NO_TURN", "TURN_UP")
    assert class_names(DecisionSignal) == ("SELL", "NO_SIGNAL", "BUY")


def test_column_constants() -> None:
    assert OHLCV_COLUMNS == ("open", "high", "low", "close", "volume")
    assert ("rd_value", *OHLCV_COLUMNS) == DS_COLUMNS
    assert LOOKBACK_STEPS == 64
    assert RAW_COLUMNS == (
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
    assert ("timestamp", "symbol", *DS_COLUMNS) == MARKET_BARS_COLUMNS
    assert frozenset({"signal_barrier"}) == RAW_ONLY_COLUMNS
    assert frozenset({"signal_barrier", "rating"}) == FORBIDDEN_MODEL_INPUTS
