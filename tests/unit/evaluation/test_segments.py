"""Тесты меток недель, каузальной скользящей sigma, терцилей волатильности и срезов."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ms_trend.evaluation.segments import (
    VolTerciles,
    assign_vol_regime,
    by_segment,
    fit_vol_terciles,
    rolling_sigma,
    week_labels,
)

# ------------------------------------------------------------------ метки недель


def test_iso_week_across_year_boundary() -> None:
    # 2026-01-01 — четверг -> в 2026 году 53 ISO-недели.
    # 2026-12-31 (чт) и 2027-01-01 (пт) — это 2026-W53; с пн 2027-01-04 начинается 2027-W01.
    ts = pd.Series(
        pd.to_datetime(
            ["2026-12-31 00:00", "2027-01-01 12:00", "2027-01-03 23:59", "2027-01-04 00:00"],
            utc=True,
        )
    )
    assert list(week_labels(ts)) == ["2026-W53", "2026-W53", "2026-W53", "2027-W01"]


def test_iso_week_year_is_iso_year_not_calendar_year() -> None:
    # 2024-12-30 — понедельник и относится к ISO-неделе 2025-W01
    ts = pd.Series(pd.to_datetime(["2024-12-29 23:59", "2024-12-30 00:00"], utc=True))
    assert list(week_labels(ts)) == ["2024-W52", "2025-W01"]


def test_week_labels_epoch_ms_and_numpy() -> None:
    # 2026-12-31T00:00:00Z = 1798675200000 мс (20818 дней * 86_400_000)
    ms = np.array([1_798_675_200_000, 1_798_675_200_000 + 4 * 86_400_000], dtype=np.int64)
    assert list(week_labels(ms)) == ["2026-W53", "2027-W01"]  # вторая метка = 2027-01-04
    arr = ms.astype("datetime64[ms]")
    assert list(week_labels(arr)) == ["2026-W53", "2027-W01"]


def test_week_labels_converts_to_utc() -> None:
    # 2027-01-04 02:00 Москва (+03) = 2027-01-03 23:00 UTC (воскресенье) -> ещё 2026-W53
    ts = pd.Series(pd.to_datetime(["2027-01-04 02:00"]).tz_localize("Europe/Moscow"))
    assert list(week_labels(ts)) == ["2026-W53"]


# ------------------------------------------------------------------ скользящая sigma


def test_rolling_sigma_golden() -> None:
    # log-close: 0, .1, .4, .6, .6 -> доходности .1, .3, .2, 0. window=2, ddof=1:
    # t=2: std(.1,.3) = .2/sqrt2 ; t=3: std(.3,.2) = .1/sqrt2 ; t=4: std(.2,0) = .2/sqrt2
    close = np.exp(np.array([0.0, 0.1, 0.4, 0.6, 0.6]))
    s = rolling_sigma(close, window=2)
    assert np.isnan(s[:2]).all()
    assert s[2:] == pytest.approx([0.2 / math.sqrt(2), 0.1 / math.sqrt(2), 0.2 / math.sqrt(2)])


def test_rolling_sigma_per_group_no_cross_boundary_return() -> None:
    one = np.exp(np.array([0.0, 0.1, 0.4, 0.6, 0.6]))
    close = np.concatenate([one, 5.0 * one])  # вторая группа на другом уровне цены
    groups = np.array(["A"] * 5 + ["B"] * 5)
    s = rolling_sigma(close, window=2, groups=groups)
    expected = np.array([np.nan, np.nan, 0.2, 0.1, 0.2]) / math.sqrt(2)
    np.testing.assert_allclose(s[:5], expected)
    np.testing.assert_allclose(s[5:], expected)  # инвариантно к масштабу, без утечки


def test_rolling_sigma_short_group_is_nan() -> None:
    s = rolling_sigma(np.array([1.0, 1.1, 1.2]), window=3, groups=np.array(["A", "A", "A"]))
    assert np.isnan(s).all()  # только 2 доходности < window=3


@settings(max_examples=40, deadline=None)
@given(
    st.lists(st.floats(0.5, 2.0), min_size=8, max_size=40),
    st.data(),
)
def test_rolling_sigma_is_causal(prefix_and_more: list[float], data: st.DataObject) -> None:
    close = np.array(prefix_and_more)
    t = data.draw(st.integers(0, len(close) - 1))
    altered = close.copy()
    altered[t + 1 :] = data.draw(
        st.lists(st.floats(0.5, 2.0), min_size=len(close) - t - 1, max_size=len(close) - t - 1)
    )
    a = rolling_sigma(close, window=4)
    b = rolling_sigma(altered, window=4)
    np.testing.assert_array_equal(a[: t + 1], b[: t + 1])


def test_rolling_sigma_validation() -> None:
    with pytest.raises(ValueError, match="window"):
        rolling_sigma(np.array([1.0, 2.0]), window=1)
    with pytest.raises(ValueError, match="positive"):
        rolling_sigma(np.array([1.0, 0.0, 2.0]), window=2)
    with pytest.raises(ValueError, match="positive"):
        rolling_sigma(np.array([1.0, np.nan, 2.0]), window=2)
    with pytest.raises(ValueError, match="1-D"):
        rolling_sigma(np.ones((2, 2)), window=2)
    with pytest.raises(ValueError, match="contiguous"):
        rolling_sigma(np.ones(3), window=2, groups=np.array(["A", "B", "A"]))


# ------------------------------------------------------------------ терцили


def test_terciles_golden_and_train_only() -> None:
    # train 1..9 (NaN игнорируется): линейные позиции квантилей (n-1)/3 = 8/3 и 16/3
    # q1 = 1 + 8/3 = 11/3 ; q2 = 1 + 16/3 = 19/3
    train = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, np.nan])
    t = fit_vol_terciles(train)
    assert t.q1 == pytest.approx(11 / 3)
    assert t.q2 == pytest.approx(19 / 3)
    # тестовые sigma режутся по порогам TRAIN независимо от распределения test
    test = np.array([3.0, t.q1, 5.0, t.q2, 7.0, np.nan, 100.0])
    regimes = list(assign_vol_regime(test, t))
    assert regimes == ["low", "low", "mid", "mid", "high", "unknown", "high"]
    # сдвинутая тестовая выборка (вся выше q2=19/3): пороги train относят всё к high,
    # тогда как пороги по самой выборке разбили бы её на low/mid/high
    shifted = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    t_shift = fit_vol_terciles(shifted)
    assert (t_shift.q1, t_shift.q2) != (t.q1, t.q2)
    assert set(assign_vol_regime(shifted, t)) == {"high"}
    assert set(assign_vol_regime(shifted, t_shift)) == {"low", "mid", "high"}


def test_terciles_errors_and_dict() -> None:
    with pytest.raises(ValueError, match="no finite"):
        fit_vol_terciles(np.array([np.nan, np.inf]))
    d = VolTerciles(1.0, 2.0).to_dict()
    assert d == {"q1": 1.0, "q2": 2.0}


# ------------------------------------------------------------------ срезы by_segment


def test_by_segment_spread_golden() -> None:
    labels = np.array(["b", "a", "a", "b", "c", "b"])
    x = np.array([4.0, 1.0, 3.0, 2.0, 10.0, 6.0])
    # a=[1,3] -> 2 ; b=[4,2,6] -> 4 ; c=[10] -> 10
    full = by_segment(labels, lambda a: float(np.mean(a)), x)
    assert [(s.label, s.size, s.value) for s in full.segments] == [
        ("a", 2, 2.0),
        ("b", 3, 4.0),
        ("c", 1, 10.0),
    ]
    assert full.n_segments == 3
    assert (full.min, full.max) == (2.0, 10.0)
    assert full.mean == pytest.approx(16 / 3)
    # генеральная дисперсия = ((10/3)^2 + (4/3)^2 + (14/3)^2)/3 = 312/27 -> std = sqrt(104)/3
    assert full.std == pytest.approx(math.sqrt(104) / 3)

    small = by_segment(labels, lambda a: float(np.mean(a)), x, min_size=2)
    assert [s.value for s in small.segments] == [2.0, 4.0, None]
    assert small.segments[2].size == 1
    assert (small.n_segments, small.min, small.max, small.mean, small.std) == (
        2,
        2.0,
        4.0,
        3.0,
        1.0,
    )
    json.dumps(small.to_dict(), allow_nan=False)


def test_by_segment_multiple_arrays_and_nan_metric() -> None:
    labels = np.array(["w1", "w1", "w2", "w2"])
    y = np.array([1, 0, 1, 1])
    p = np.array([1, 1, 1, 1])
    acc = by_segment(labels, lambda a, b: float(np.mean(a == b)), y, p)
    assert [s.value for s in acc.segments] == [0.5, 1.0]
    nan = by_segment(labels, lambda a, b: math.nan, y, p)
    assert all(s.value is None for s in nan.segments)
    assert nan.n_segments == 0
    assert nan.mean is None
    assert nan.std is None
    json.dumps(nan.to_dict(), allow_nan=False)


def test_by_segment_validation() -> None:
    with pytest.raises(ValueError, match="min_size"):
        by_segment(np.array(["a"]), lambda a: 0.0, np.array([1.0]), min_size=0)
    with pytest.raises(ValueError, match="length mismatch"):
        by_segment(np.array(["a", "b"]), lambda a: 0.0, np.array([1.0]))
    with pytest.raises(ValueError, match="1-D"):
        by_segment(np.array([["a"]]), lambda a: 0.0, np.array([1.0]))
