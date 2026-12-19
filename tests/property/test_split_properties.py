"""Property tests of the split rules against a loop oracle (S2.3)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ms_trend.core.config import SplitConfig
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.data.splits import SplitError, build_split, to_ms

START = to_ms(dt.datetime(2026, 10, 1, tzinfo=dt.UTC))
TRAIN_END = START + 6 * 86_400_000
VAL_END = START + 9 * 86_400_000
SPAN_MINUTES = 12 * 1440


@st.composite
def examples(draw: st.DrawFn) -> pd.DataFrame:
    n_symbols = draw(st.integers(1, 3))
    frames = []
    for code in range(n_symbols):
        minutes = draw(
            st.lists(st.integers(0, SPAN_MINUTES - 1), min_size=1, max_size=120, unique=True)
        )
        ts = START + np.sort(np.array(minutes, dtype=np.int64)) * MINUTE_MS
        lag = draw(st.integers(1, 90))
        frames.append(
            pd.DataFrame(
                {
                    "symbol": f"S{code}",
                    "timestamp": ts,
                    "label": np.int8(0),
                    "label_available_ts": ts + lag * MINUTE_MS,
                }
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    frame["symbol"] = frame["symbol"].astype("category")
    return frame


def _oracle(ts: int, avail: int, start: int | None, end: int | None, embargo: int) -> bool:
    if start is not None and ts < start:
        return False
    if end is not None and (ts >= end or avail > end):
        return False
    return not (start is not None and ts < start + embargo)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(frame=examples(), embargo_bars=st.integers(0, 200), n_folds=st.integers(2, 5))
def test_selection_matches_the_loop_oracle(
    frame: pd.DataFrame, embargo_bars: int, n_folds: int
) -> None:
    cfg = SplitConfig(
        train_end=dt.datetime(2026, 10, 7, tzinfo=dt.UTC),
        val_end=dt.datetime(2026, 10, 10, tzinfo=dt.UTC),
        embargo_bars=embargo_bars,
        n_folds=n_folds,
    )
    ts = frame["timestamp"].to_numpy()
    if ts.min() >= TRAIN_END or not (ts < VAL_END).any():
        return  # degenerate draw: no train data / no pre-test data (covered by unit tests)
    try:
        result = build_split(frame, cfg, labeler_purge_bars=1)
    except SplitError:
        return  # pre-test data shorter than n_folds + 1 minutes: nothing to fold
    avail = frame["label_available_ts"].to_numpy()
    embargo = embargo_bars * MINUTE_MS
    bounds = {
        "train": (None, TRAIN_END),
        "val": (TRAIN_END, VAL_END),
        "test": (VAL_END, None),
    }
    for name, (start, end) in bounds.items():
        expected = [
            _oracle(int(t), int(a), start, end, embargo) for t, a in zip(ts, avail, strict=True)
        ]
        assert result.parts[name].mask.tolist() == expected
    test = result.parts["test"].mask
    for fs in result.folds:
        used = fs.train.mask | fs.val.mask
        assert not (used & test).any()
        assert not used.any() or avail[used].max() <= VAL_END
        expected_val = [
            _oracle(int(t), int(a), fs.fold.val_start_ms, fs.fold.val_end_ms, embargo)
            for t, a in zip(ts, avail, strict=True)
        ]
        assert fs.val.mask.tolist() == expected_val
