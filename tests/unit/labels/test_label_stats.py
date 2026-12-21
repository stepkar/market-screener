"""Статистика меток: ручной баланс классов, длины серий, переключения, маски периодов."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.errors import DataValidationError
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.labels.direction_state import UNDEFINED_REASONS
from ms_trend.labels.stats import direction_label_stats, event_period_mask

T0 = 1_767_225_600_000


def label_frame(
    labels: list[int | None],
    reasons: dict[int, str] | None = None,
    *,
    segments: list[int] | None = None,
    t0: int = T0,
) -> pd.DataFrame:
    n = len(labels)
    ts = t0 + np.arange(n, dtype=np.int64) * MINUTE_MS
    reason = [
        None if v is not None else (reasons or {}).get(i, "tail_no_future")
        for i, v in enumerate(labels)
    ]
    return pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(ts.astype("datetime64[ms]")).tz_localize("UTC"),
            "symbol": pd.Series(["AAA"] * n, dtype="string"),
            "segment_id": np.asarray(segments if segments is not None else [0] * n, np.int32),
            "label": pd.array(labels, dtype="Int8"),
            "reason": pd.array(reason, dtype="string"),
            "event_ts": pd.DatetimeIndex(ts.astype("datetime64[ms]")).tz_localize("UTC"),
        }
    )


# NA(прогрев), BUY x3, NEUTRAL x2, SELL x2, NEUTRAL, NA(хвост)
LABELS = [None, 1, 1, 1, 0, 0, -1, -1, 0, None]
REASONS = {0: "vol_warmup", 9: "tail_no_future"}


def test_balance_series_and_switches_by_hand() -> None:
    stats = direction_label_stats(label_frame(LABELS, REASONS))
    assert (stats.rows, stats.defined) == (10, 8)
    assert stats.class_counts == {"SELL_HOLD": 2, "NEUTRAL": 3, "BUY_HOLD": 3}
    assert stats.class_share == {"SELL_HOLD": 0.25, "NEUTRAL": 0.375, "BUY_HOLD": 0.375}
    assert stats.undefined == {
        "vol_warmup": 1,
        "tail_no_future": 1,
        "gap_in_horizon": 0,
        "stale_in_horizon": 0,
        "duration_censored": 0,
    }
    assert list(stats.undefined) == [r.value for r in UNDEFINED_REASONS]
    buy, neutral, sell = stats.runs["BUY_HOLD"], stats.runs["NEUTRAL"], stats.runs["SELL_HOLD"]
    assert (buy.count, buy.mean, buy.median, buy.max) == (1, 3.0, 3.0, 3)
    assert (neutral.count, neutral.mean, neutral.median, neutral.max) == (2, 1.5, 1.5, 2)
    assert (sell.count, sell.mean, sell.median, sell.max) == (1, 2.0, 2.0, 2)
    assert stats.switches == 3  # 1->0, 0->-1, -1->0
    assert stats.switches_per_1000_bars == 375.0


def test_period_mask_selects_by_event_ts() -> None:
    frame = label_frame(LABELS, REASONS)
    start = dt.datetime(2026, 1, 1, 0, 3, tzinfo=dt.UTC)  # строки 3..7
    end = dt.datetime(2026, 1, 1, 0, 8, tzinfo=dt.UTC)
    stats = direction_label_stats(frame, mask=event_period_mask(start, end))
    assert (stats.rows, stats.defined) == (5, 5)  # BUY(1) NEUTRAL(2) SELL(2)
    assert stats.class_counts == {"SELL_HOLD": 2, "NEUTRAL": 2, "BUY_HOLD": 1}
    assert stats.runs["BUY_HOLD"].max == 1  # серия обрезана границей периода
    assert stats.switches == 2
    assert stats.switches_per_1000_bars == 400.0
    assert sum(stats.undefined.values()) == 0


def test_mask_accepts_epoch_ms_and_is_half_open() -> None:
    frame = label_frame(LABELS, REASONS)
    stats = direction_label_stats(
        frame, mask=event_period_mask(T0 + 1 * MINUTE_MS, T0 + 4 * MINUTE_MS)
    )
    assert stats.rows == 3  # строки 1, 2, 3; строка 4 не входит
    assert stats.class_counts["BUY_HOLD"] == 3


def test_naive_period_bounds_are_rejected() -> None:
    with pytest.raises(DataValidationError, match="timezone-aware"):
        event_period_mask(dt.datetime(2026, 1, 1), dt.datetime(2026, 1, 2, tzinfo=dt.UTC))


def test_masked_out_bars_break_a_series() -> None:
    frame = label_frame([1, 1, 1])
    stats = direction_label_stats(frame, mask=lambda f: np.array([True, False, True]))
    assert stats.runs["BUY_HOLD"].count == 2
    assert stats.runs["BUY_HOLD"].max == 1
    assert stats.switches == 0


def test_series_do_not_join_across_segments_or_symbols() -> None:
    one = label_frame([1, 1, 1, 1], segments=[0, 0, 1, 1])
    assert direction_label_stats(one).runs["BUY_HOLD"].count == 2
    assert direction_label_stats(one).switches == 0
    other = label_frame([1, -1])
    both = direction_label_stats({"B": other, "A": one})
    assert both.rows == 6
    assert both.class_counts == {"SELL_HOLD": 1, "NEUTRAL": 0, "BUY_HOLD": 5}
    assert both.runs["BUY_HOLD"].count == 3
    assert both.switches == 1  # только внутри "B"


def test_na_between_equal_labels_splits_the_series() -> None:
    stats = direction_label_stats(label_frame([1, None, 1], {1: "duration_censored"}))
    assert stats.runs["BUY_HOLD"].count == 2
    assert stats.undefined["duration_censored"] == 1


def test_empty_selection_gives_zeros() -> None:
    stats = direction_label_stats(label_frame([None, None]), mask=lambda f: np.zeros(len(f), bool))
    assert (stats.rows, stats.defined, stats.switches) == (0, 0, 0)
    assert stats.class_share == {"SELL_HOLD": 0.0, "NEUTRAL": 0.0, "BUY_HOLD": 0.0}
    assert stats.runs["NEUTRAL"].count == 0
    assert stats.switches_per_1000_bars == 0.0
    assert direction_label_stats({}).rows == 0


def test_mask_shape_is_checked() -> None:
    with pytest.raises(DataValidationError, match="one boolean per label row"):
        direction_label_stats(label_frame([1, 1]), mask=lambda f: np.ones(3, dtype=bool))
