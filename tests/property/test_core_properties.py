"""Property-based tests for core."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

from hypothesis import given
from hypothesis import strategies as st

from ms_trend.core.config import deep_merge
from ms_trend.core.schemas import Bar, BarsRequest
from ms_trend.core.types import OHLCV_COLUMNS, Timeframe

if TYPE_CHECKING:
    from pydantic import JsonValue

T0 = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
price = st.floats(min_value=0.01, max_value=1e6, allow_nan=False, allow_infinity=False)
volume = st.floats(min_value=0.0, max_value=1e9, allow_nan=False, allow_infinity=False)


@st.composite
def bars(draw: st.DrawFn, minute: int) -> Bar:
    o, c, extra_hi, extra_lo = draw(price), draw(price), draw(volume), draw(volume)
    high = max(o, c) + extra_hi % 100
    low = max(min(o, c) - extra_lo % 100, 0.005)
    low = min(low, o, c)
    return Bar(
        timestamp=T0 + dt.timedelta(minutes=minute),
        open=o,
        high=high,
        low=low,
        close=c,
        volume=draw(volume),
    )


@st.composite
def bar_series(draw: st.DrawFn) -> list[Bar]:
    steps = draw(st.lists(st.integers(min_value=1, max_value=30), min_size=1, max_size=40))
    minutes: list[int] = []
    total = 0
    for step in steps:
        total += step
        minutes.append(total)
    return [draw(bars(m)) for m in minutes]


@given(bar_series())
def test_generated_bars_satisfy_ohlc_invariants(series: list[Bar]) -> None:
    for bar in series:
        assert bar.low <= min(bar.open, bar.close)
        assert bar.high >= max(bar.open, bar.close)
        assert bar.high >= bar.low


@given(bar_series(), st.lists(st.sampled_from(list(Timeframe)), min_size=1, unique=True))
def test_to_frame_preserves_length_and_order(series: list[Bar], tfs: list[Timeframe]) -> None:
    frame = BarsRequest(symbol="X", timeframes=tfs, bars=series).to_frame()
    assert len(frame) == len(series)
    assert list(frame.columns) == list(OHLCV_COLUMNS)
    assert frame.index.is_monotonic_increasing
    assert frame.index.is_unique
    assert frame["close"].tolist() == [b.close for b in series]
    assert [ts.to_pydatetime() for ts in frame.index] == [b.timestamp for b in series]


json_values: st.SearchStrategy[JsonValue] = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=5),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=3), inner),
    max_leaves=10,
)
mappings = st.dictionaries(st.text(max_size=3), json_values, max_size=5)


@given(mappings)
def test_deep_merge_identities(data: dict[str, JsonValue]) -> None:
    assert deep_merge(data, {}) == data
    assert deep_merge({}, data) == data
    assert deep_merge(data, data) == data


@given(mappings, mappings)
def test_deep_merge_override_keys_win(
    base: dict[str, JsonValue], override: dict[str, JsonValue]
) -> None:
    merged = deep_merge(base, override)
    assert set(merged) == set(base) | set(override)
    for key, value in override.items():
        if not isinstance(value, dict) or not isinstance(base.get(key), dict):
            assert merged[key] == value
    for key in set(base) - set(override):
        assert merged[key] == base[key]
