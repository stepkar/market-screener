"""Tests for core.types."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from ms_trend.core.types import (
    OHLCV_COLUMNS,
    Direction,
    ReversalType,
    SignalLabel,
    Timeframe,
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


def test_int_enums() -> None:
    assert [d.value for d in Direction] == [-1, 0, 1]
    assert int(ReversalType.TOP) == 1
    assert int(ReversalType.BOTTOM) == 2
    assert SignalLabel.STRONG_UP.value == "strong_up"
    assert len(SignalLabel) == 7


def test_ohlcv_columns() -> None:
    assert OHLCV_COLUMNS == ("open", "high", "low", "close", "volume")
