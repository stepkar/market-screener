"""Causality of the features (hypothesis): they read the window up to t and nothing else."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from ms_trend.core.config import FeatureSetConfig
from ms_trend.core.types import DS_COLUMNS
from ms_trend.data.sampling import sample_symbol
from ms_trend.features.window import GROUP_ORDER, build_window_features

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

Array = np.ndarray[Any, Any]
ROWS = 300
L = 64
LF = 48
MINUTE = 60_000
DAY = 86_400_000
START_TS = 1_790_890_200_000
COLUMN = {name: i for i, name in enumerate(DS_COLUMNS)}
SETTINGS = settings(max_examples=80, deadline=None)

seeds = st.integers(0, 5_000)
offsets = st.integers(0, 1439)  # start minute of the UTC day: midnight lands anywhere
ends = st.integers(L - 1, ROWS - 1)
lags = st.sampled_from([0, 1, 2, 5, 16])


def _config(lag: int) -> FeatureSetConfig:
    return FeatureSetConfig(groups=GROUP_ORDER[:-1], rd_lag_bars=lag)


def _features_at(frame: pd.DataFrame, end_row: int, lag: int = 0) -> Array:
    """Features of the window ending at ``end_row`` through the sampler (as offline)."""
    sw = sample_symbol("AAA", frame)
    which = np.array([end_row - (L - 1)])
    matrix: Array = build_window_features(sw.gather(which), sw.timestamps[which], _config(lag))
    row: Array = matrix[0]
    return row


def _rewrite(frame: pd.DataFrame, other: pd.DataFrame, rows: slice) -> pd.DataFrame:
    changed = frame.copy()
    changed.loc[changed.index[rows], list(DS_COLUMNS)] = other.loc[
        other.index[rows], list(DS_COLUMNS)
    ].to_numpy()
    return changed


@SETTINGS
@given(seed=seeds, offset=offsets, end=ends)
def test_future_rows_and_rows_outside_the_window_do_not_change_features(
    make_series: Callable[..., pd.DataFrame], seed: int, offset: int, end: int
) -> None:
    start = START_TS + offset * MINUTE
    frame = make_series(seed, ROWS, start_ts=start)
    other = make_series(seed + 1, ROWS, start_ts=start)  # a different, valid market
    base = _features_at(frame, end)
    future = _rewrite(frame, other, slice(end + 1, None))
    assert np.array_equal(_features_at(future, end), base)
    past = _rewrite(frame, other, slice(0, end - (L - 1)))
    assert np.array_equal(_features_at(past, end), base)
    unread = _rewrite(frame, other, slice(end - (L - 1), end - LF + 1))  # window rows 0..15
    assert np.array_equal(_features_at(unread, end), base)
    everything_else = _rewrite(
        _rewrite(_rewrite(frame, other, slice(0, end - (L - 1))), other, slice(end + 1, None)),
        other,
        slice(end - (L - 1), end - LF + 1),
    )
    assert np.array_equal(_features_at(everything_else, end), base)


def _perturb(frame: pd.DataFrame, row: int, column: str, size: float) -> pd.DataFrame:
    changed = frame.copy()
    at = changed.index[row]
    value = float(changed.loc[at, column])
    if column == "rd_value":
        value += 0.5 + 50.0 * size
    elif column == "volume":
        value = 2.0 * value + 1.0 + 10.0 * size
    elif column == "low":
        value *= 1.0 - (0.001 + 0.05 * size)
    else:
        value *= 1.0 + (0.001 + 0.05 * size)
    changed.loc[at, column] = value
    return changed


def _must_change(position: int, column: str, lag: int, timestamps: Array) -> bool:
    """Whether the row at window position ``position`` is read by some feature (by design)."""
    if column == "rd_value":
        first, last = L - LF - lag, L - 1 - lag  # rd block window
        if not first <= position <= last:
            return False
        # rd of the row just before a 00:00 UTC row only enters the masked step
        return not (position == first and timestamps[position + 1] % DAY == 0)
    if column == "open":
        return position >= L - 5  # candle features: last 5 bars
    if column == "close":
        return position >= L - LF - lag  # price block, plus the close of the rd block
    return position >= L - LF


@SETTINGS
@given(
    seed=seeds,
    offset=offsets,
    end=ends,
    position=st.integers(0, L - 1),
    column=st.sampled_from(DS_COLUMNS),
    size=st.floats(0.0, 1.0),
    lag=lags,
)
def test_a_changed_row_changes_features_exactly_when_the_design_reads_it(  # noqa: PLR0913, PLR0917
    make_series: Callable[..., pd.DataFrame],
    seed: int,
    offset: int,
    end: int,
    position: int,
    column: str,
    size: float,
    lag: int,
) -> None:
    frame = make_series(seed, ROWS, start_ts=START_TS + offset * MINUTE)
    row = end - (L - 1) + position
    window_ts = frame["timestamp"].to_numpy()[end - (L - 1) : end + 1]
    if column == "open" and frame["high"].iloc[row] == frame["low"].iloc[row]:
        return  # a bar without range has zero candle ratios whatever its open is
    base = _features_at(frame, end, lag)
    changed = _features_at(_perturb(frame, row, column, size), end, lag)
    if _must_change(position, column, lag, window_ts):
        assert not np.array_equal(changed, base), (position, column, lag)
    else:
        assert np.array_equal(changed, base), (position, column, lag)


@SETTINGS
@given(seed=seeds, offset=offsets, end=ends, lag=st.integers(1, 16), size=st.floats(0.0, 1.0))
def test_rd_lag_hides_the_last_k_rd_rows(  # noqa: PLR0913, PLR0917
    make_series: Callable[..., pd.DataFrame],
    seed: int,
    offset: int,
    end: int,
    lag: int,
    size: float,
) -> None:
    frame = make_series(seed, ROWS, start_ts=START_TS + offset * MINUTE)
    base = _features_at(frame, end, lag)
    for age in range(lag):  # rows t, t-1, ..., t-k+1
        changed = _perturb(frame, end - age, "rd_value", size)
        assert np.array_equal(_features_at(changed, end, lag), base), age
    visible = _perturb(frame, end - lag, "rd_value", size)  # row t-k is the newest rd row
    assert not np.array_equal(_features_at(visible, end, lag), base)


@SETTINGS
@given(seed=seeds, offset=offsets, end=ends)
def test_features_of_t_do_not_depend_on_how_many_rows_follow(
    make_series: Callable[..., pd.DataFrame], seed: int, offset: int, end: int
) -> None:
    frame = make_series(seed, ROWS, start_ts=START_TS + offset * MINUTE)
    truncated = frame.iloc[: end + 1].reset_index(drop=True)
    assert np.array_equal(_features_at(truncated, end), _features_at(frame, end))
