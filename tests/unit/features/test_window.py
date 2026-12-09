"""Window feature builder: formulas vs an independent reference, hand numbers, finiteness."""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import linregress

import ms_trend.features
from ms_trend.core.config import FeatureSetConfig
from ms_trend.core.types import DS_COLUMNS, FORBIDDEN_MODEL_INPUTS
from ms_trend.data.sampling import sample_symbol
from ms_trend.features.window import (
    GROUP_ORDER,
    build_window_features,
    compute_window_features,
    default_config,
    feature_names,
    feature_specs,
)

Array = np.ndarray[Any, Any]
SeriesFactory = Callable[..., pd.DataFrame]
MINUTE = 60_000
DAY = 86_400_000
MIDNIGHT = 1_790_899_200_000  # a 00:00 UTC timestamp (20728 * DAY)
HAND_END = MIDNIGHT + 600 * MINUTE
NAMES = feature_names()
COL = {name: i for i, name in enumerate(NAMES)}
L = 64


def _windows(frame: pd.DataFrame, ends: list[int]) -> tuple[Array, Array]:
    sw = sample_symbol("AAA", frame)
    which = np.array([e - (L - 1) for e in ends])
    return sw.gather(which), sw.timestamps[which]


def _ends(rows: int) -> list[int]:
    picks = set(range(63, rows, 61)) | set(range(150, 214, 7)) | set(range(1590, 1654, 7))
    return sorted(p for p in picks if p < rows)


def _corr0(a: Array, b: Array) -> float:
    if np.var(a) <= 1e-24 or np.var(b) <= 1e-24:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def reference(window: Array, end_ts: int, lf: int = 48, lag: int = 0) -> dict[str, float]:  # noqa: PLR0915
    """Independent re-statement of Arch. §6.1 (v3) with numpy/scipy/pandas on one window."""
    eps_sigma, eps_value = 1e-6, 1e-9
    x = window[L - lf :]
    o, h, low, c, v = (x[:, i] for i in (1, 2, 3, 4, 5))
    lc = np.log(c)
    r = np.diff(lc)
    sig = max(float(r.std()), eps_sigma)
    nr = lf - 1
    out: dict[str, float] = {}
    for n in (1, 2, 3, 5, 10, 20, nr):
        out[f"ret_z_{n}"] = (lc[-1] - lc[-1 - n]) / (sig * math.sqrt(n))
    for n in (10, 20, nr):
        out[f"vol_std_{n}_bps"] = 1e4 * float(r[-n:].std())
    out[f"vol_ratio_10_{nr}"] = float(r[-10:].std()) / max(float(r.std()), eps_sigma)
    out["parkinson_bps"] = 1e4 * math.sqrt(np.mean(np.log(h / low) ** 2) / (4 * math.log(2)))
    true_range = [
        max(h[i] - low[i], abs(h[i] - c[i - 1]), abs(low[i] - c[i - 1])) for i in range(1, lf)
    ]
    out["atr_14_bps"] = 1e4 * float(np.mean(true_range[-14:])) / c[-1]
    for n in (10, 20, lf):
        fit = linregress(np.arange(n), lc[-n:])
        out[f"trend_slope_z_{n}"] = fit.slope / sig
        t = fit.slope / fit.stderr if fit.stderr > 0 else 0.0
        out[f"trend_tstat_{n}"] = float(np.clip(t, -50.0, 50.0))
        out[f"trend_r2_{n}"] = fit.rvalue**2
    for n in (10, 20, nr):
        path = float(np.abs(r[-n:]).sum())
        out[f"trend_er_{n}"] = abs(lc[-1] - lc[-1 - n]) / path if path > 0 else 0.0
    ema5 = pd.Series(lc).ewm(span=5, adjust=False).mean().iloc[-1]
    ema20 = pd.Series(lc).ewm(span=20, adjust=False).mean().iloc[-1]
    out["trend_ema_diff_5_20_z"] = float(ema5 - ema20) / sig
    for n in (10, nr):
        out[f"trend_up_share_{n}"] = float((r[-n:] > 0).mean())
    for n in (14, lf):
        top, bottom = h[-n:].max(), low[-n:].min()
        out[f"stoch_k_{n}"] = (c[-1] - bottom) / (top - bottom) if top > bottom else 0.5
    out["dist_high_z"] = math.log(h.max() / c[-1]) / sig
    out["dist_low_z"] = math.log(c[-1] / low.min()) / sig
    out["drawdown_z"] = (lc.max() - lc[-1]) / sig
    for name, num in (
        ("body", lambda i: c[i] - o[i]),
        ("upper_wick", lambda i: h[i] - max(o[i], c[i])),
        ("lower_wick", lambda i: min(o[i], c[i]) - low[i]),
    ):
        ratio = [num(i) / (h[i] - low[i]) if h[i] > low[i] else 0.0 for i in range(lf - 5, lf)]
        out[f"candle_{name}_last"] = ratio[-1]
        out[f"candle_{name}_mean5"] = float(np.mean(ratio))
    lv = np.log1p(v)
    out["volume_z_last"] = (lv[-1] - lv.mean()) / max(float(lv.std()), eps_value)
    out["volume_slope_z"] = linregress(np.arange(lf), lv).slope / max(float(lv.std()), eps_value)
    for n in (10, nr):
        total = float(v[-n:].sum())
        flow = float((np.sign(r[-n:]) * v[-n:]).sum())
        out[f"signed_volume_{n}"] = flow / total if total > 0 else 0.0
    out["volume_absret_corr"] = _corr0(lv[1:], np.abs(r))
    out["zero_volume_share"] = float((v == 0).mean())
    out["flat_close_share"] = float((r == 0).mean())
    rd = window[L - lf - lag : L - lag, 0]
    rd_close = window[L - lf - lag : L - lag, 4]
    rows_ts = [end_ts - lag * MINUTE - (lf - 1 - i) * MINUTE for i in range(lf)]
    step = np.array([0.0 if rows_ts[i] % DAY == 0 else rd[i] - rd[i - 1] for i in range(1, lf)])
    level = np.concatenate([[0.0], np.cumsum(step)])
    sd = max(float(step.std()), eps_value)
    out["rd_last"] = rd[-1]
    out["rd_level_z"] = (level[-1] - level.mean()) / max(float(level.std()), eps_value)
    for n in (1, 5, 10):
        out[f"rd_diff_{n}_z"] = (level[-1] - level[-1 - n]) / (sd * math.sqrt(n))
    out["rd_slope_z"] = linregress(np.arange(lf), level).slope / sd
    span = level.max() - level.min()
    out["rd_range_pos"] = (level[-1] - level.min()) / span if span > 0 else 0.5
    out["rd_ret_corr"] = _corr0(step, np.diff(np.log(rd_close)))
    out["minutes_since_utc_midnight"] = ((end_ts % DAY) // MINUTE) / 1440
    out["rd_rows_since_reset"] = min(lf, ((end_ts - lag * MINUTE) % DAY) // MINUTE + 1) / lf
    return out


@pytest.fixture(scope="module")
def sample(make_series: SeriesFactory) -> tuple[Array, Array]:
    frame = make_series(seed=3, rows=3000)
    return _windows(frame, _ends(3000))


# ------------------------------------------------------------------ formulas


def test_crossing_midnight_windows_are_in_the_sample(sample: tuple[Array, Array]) -> None:
    _, ts = sample
    first_rows = ts - (L - 1) * MINUTE
    crossing = (ts // DAY) != (first_rows // DAY)
    assert crossing.sum() >= 8


@pytest.mark.parametrize("lag", [0, 1, 5])
def test_matches_the_independent_reference(sample: tuple[Array, Array], lag: int) -> None:
    windows, ts = sample
    cfg = default_config().model_copy(update={"rd_lag_bars": lag})
    got = compute_window_features(windows, ts, cfg)
    names = feature_names(cfg)
    assert set(names) == set(reference(windows[0], int(ts[0]), lag=lag))
    for i in range(len(ts)):
        expected = reference(windows[i], int(ts[i]), lag=lag)
        for j, name in enumerate(names):
            np.testing.assert_allclose(
                got[i, j], expected[name], rtol=1e-8, atol=1e-8, err_msg=f"{name} window {i}"
            )


@pytest.mark.parametrize("length", [3, 4, 16, 64])
def test_other_window_lengths_match_the_reference_structure(
    make_series: SeriesFactory, length: int
) -> None:
    cfg = FeatureSetConfig(
        groups=tuple(g for g in GROUP_ORDER if g != "time"), window_length=length
    )
    windows, ts = _windows(make_series(seed=5, rows=400), [100, 150, 399])
    out = build_window_features(windows, ts, cfg)
    assert out.shape == (3, len(feature_names(cfg)))
    assert np.isfinite(out).all()
    assert out.dtype == np.float32


def _hand_window() -> tuple[Array, int]:
    """47 flat closes at 100 then 101 (o=h=l=c everywhere, zero volume, constant rd)."""
    close = np.full(L, 100.0)
    close[-1] = 101.0
    window = np.column_stack([np.zeros(L), close, close, close, close, np.zeros(L)])
    return window, HAND_END


def test_hand_calculated_numbers() -> None:
    window, end_ts = _hand_window()
    out = dict(zip(NAMES, build_window_features(window, np.array(end_ts))[None][0], strict=True))
    x = math.log(1.01)  # the only non-zero return, last bar; 47 returns in the window
    sigma = x * math.sqrt(46) / 47  # population std: mean x/47, var x^2 * 46 / 47^2
    assert out["ret_z_1"] == pytest.approx(47 / math.sqrt(46), rel=1e-6)
    assert out["ret_z_2"] == pytest.approx(x / (sigma * math.sqrt(2)), rel=1e-6)
    assert out["ret_z_47"] == pytest.approx(x / (sigma * math.sqrt(47)), rel=1e-6)
    assert out["vol_std_47_bps"] == pytest.approx(1e4 * sigma, rel=1e-6)
    assert out["vol_std_10_bps"] == pytest.approx(1e4 * x * 3 / 10, rel=1e-6)  # sqrt(9)/10
    assert out["vol_ratio_10_47"] == pytest.approx((x * 3 / 10) / sigma, rel=1e-6)
    assert out["flat_close_share"] == pytest.approx(46 / 47, rel=1e-6)
    assert out["zero_volume_share"] == 1.0
    assert out["trend_up_share_10"] == pytest.approx(0.1)
    assert out["trend_up_share_47"] == pytest.approx(1 / 47, rel=1e-6)
    assert out["trend_er_10"] == pytest.approx(1.0)
    assert out["stoch_k_14"] == 1.0  # the last close is the top of the 14-bar range
    assert out["dist_high_z"] == 0.0
    assert out["candle_body_last"] == 0.0
    assert out["signed_volume_10"] == 0.0  # no volume
    assert out["rd_last"] == 0.0
    assert out["rd_ret_corr"] == 0.0  # constant rd
    assert out["drawdown_z"] == 0.0
    assert out["dist_low_z"] == pytest.approx(x / sigma, rel=1e-6)


def test_last_row_is_the_window_end_and_row_16_is_the_oldest_used() -> None:
    window, end_ts = _hand_window()
    base = build_window_features(window, np.array(end_ts))
    outside = window.copy()
    outside[: L - 48, :] = outside[L - 48, :] * 3.0  # rows 0..15: not read
    assert np.array_equal(build_window_features(outside, np.array(end_ts)), base)
    oldest = window.copy()
    oldest[L - 48, 4] *= 1.001  # row 16 is read (close)
    assert not np.array_equal(build_window_features(oldest, np.array(end_ts)), base)


# ------------------------------------------------------------------ finiteness and edge windows


def _flat_window(*, volume: float, rd: float, price: float = 123.456) -> Array:
    ones = np.ones(L)
    return np.column_stack(
        [rd * ones, price * ones, price * ones, price * ones, price * ones, volume * ones]
    )


@pytest.mark.parametrize(
    "window",
    [
        _flat_window(volume=0.0, rd=0.0),
        _flat_window(volume=5.0, rd=3.0),
        _flat_window(volume=0.0, rd=-2.5, price=1e-4),
        _flat_window(volume=1e12, rd=795.0, price=1447.0),
        _flat_window(volume=0.0, rd=0.0, price=1e-7),
    ],
    ids=["zero", "volume", "tiny-price", "huge-volume", "tinier-price"],
)
@pytest.mark.parametrize("end_ts", [HAND_END, MIDNIGHT])  # 00:00 UTC row too
def test_flat_windows_have_finite_features(window: Array, end_ts: int) -> None:
    out = compute_window_features(window, np.array(end_ts))
    assert np.isfinite(out).all()
    assert np.isfinite(build_window_features(window, np.array(end_ts))).all()
    by_name = dict(zip(NAMES, out, strict=True))
    assert by_name["flat_close_share"] == 1.0
    assert by_name["trend_er_47"] == 0.0
    assert by_name["trend_tstat_48"] == 0.0
    assert by_name["trend_r2_48"] == 0.0
    assert by_name["rd_range_pos"] == 0.5
    assert abs(by_name["volume_z_last"]) < 1e-6
    for name in NAMES:
        if name.startswith(("ret_z", "trend_slope", "rd_diff", "dist_", "drawdown")):
            assert abs(by_name[name]) < 1e-3, name


def test_partially_flat_and_zero_volume_series_are_finite(make_series: SeriesFactory) -> None:
    frame = make_series(seed=9, rows=600, flat=(200, 300), zero_volume=(400, 500))
    windows, ts = _windows(frame, list(range(63, 600, 3)))
    out = compute_window_features(windows, ts)
    assert np.isfinite(out).all()
    zero_share = out[:, COL["zero_volume_share"]]
    assert (zero_share == 1.0).any()  # windows fully inside the flat / zero-volume stretch
    assert (out[:, COL["flat_close_share"]] == 1.0).any()


def test_zero_variance_correlations_are_zero_not_nan() -> None:
    window = _flat_window(volume=3.0, rd=1.0)
    out = dict(zip(NAMES, compute_window_features(window, np.array(HAND_END)), strict=True))
    assert out["volume_absret_corr"] == 0.0
    assert out["rd_ret_corr"] == 0.0


@pytest.mark.parametrize("scale", [1e-4, 1e-2, 7.0, 1e2, 1e4])
def test_features_are_invariant_to_the_price_scale(
    make_series: SeriesFactory, scale: float
) -> None:
    frame = make_series(seed=13, rows=700, flat=(300, 420), zero_volume=(500, 560))
    windows, ts = _windows(frame, list(range(63, 700, 5)))
    scaled = windows.copy()
    scaled[:, :, 1:5] *= scale
    np.testing.assert_allclose(
        compute_window_features(scaled, ts),
        compute_window_features(windows, ts),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("scale", [1e-3, 3.0, 1e3])
def test_rd_features_are_invariant_to_the_rd_scale_except_its_last_value(
    make_series: SeriesFactory, scale: float
) -> None:
    frame = make_series(seed=14, rows=700, flat=(300, 420))
    windows, ts = _windows(frame, list(range(63, 700, 5)))
    scaled = windows.copy()
    scaled[:, :, 0] *= scale
    a = compute_window_features(windows, ts)
    b = compute_window_features(scaled, ts)
    keep = [i for i, name in enumerate(NAMES) if name != "rd_last"]
    np.testing.assert_allclose(b[:, keep], a[:, keep], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(b[:, COL["rd_last"]], a[:, COL["rd_last"]] * scale, rtol=1e-12)


def test_a_wick_over_flat_closes_is_capped() -> None:
    window = _flat_window(volume=3.0, rd=0.0, price=100.0)
    window[-1, 2] = 100.1  # high 0.1% above the flat close
    window[-1, 3] = 99.9
    out = dict(zip(NAMES, compute_window_features(window, np.array(HAND_END)), strict=True))
    assert out["dist_high_z"] == 100.0
    assert out["dist_low_z"] == 100.0
    assert out["drawdown_z"] == 0.0


# ------------------------------------------------------------------ output shape and layout


def test_shapes_dtypes_and_leading_axes(sample: tuple[Array, Array]) -> None:
    windows, ts = sample
    flat = build_window_features(windows[:6], ts[:6])
    assert flat.dtype == np.float32
    assert flat.shape == (6, len(NAMES))
    assert flat.flags["C_CONTIGUOUS"]
    grid = build_window_features(windows[:6].reshape(2, 3, L, 6), ts[:6].reshape(2, 3))
    assert grid.shape == (2, 3, len(NAMES))
    assert np.array_equal(grid.reshape(6, -1), flat)
    single = build_window_features(windows[0], ts[0])
    assert single.shape == (len(NAMES),)
    assert np.array_equal(single, flat[0])
    empty = build_window_features(windows[:0], ts[:0])
    assert empty.shape == (0, len(NAMES))
    assert empty.dtype == np.float32


def test_result_does_not_depend_on_layout_or_batch_size(sample: tuple[Array, Array]) -> None:
    windows, ts = sample
    windows, ts = windows[:40], ts[:40]
    base = build_window_features(windows, ts)
    fortran = np.asfortranarray(windows)
    assert np.array_equal(build_window_features(fortran, ts), base)
    strided = np.zeros((40, L, 12))[:, :, ::2]
    strided[...] = windows
    assert np.array_equal(build_window_features(strided, ts), base)
    one_by_one = np.vstack(
        [
            build_window_features(np.ascontiguousarray(windows[i][None]), ts[i : i + 1])
            for i in range(40)
        ]
    )
    assert np.array_equal(one_by_one, base)
    for size in (2, 3, 7):
        chunks = [
            build_window_features(windows[i : i + size], ts[i : i + size])
            for i in range(0, 40, size)
        ]
        assert np.array_equal(np.vstack(chunks), base)
    read_only = windows.copy()
    read_only.setflags(write=False)
    assert np.array_equal(build_window_features(read_only, ts), base)


def test_longer_windows_only_read_the_last_rows(sample: tuple[Array, Array]) -> None:
    windows, ts = sample
    base = build_window_features(windows[:5], ts[:5])
    padded = np.concatenate([np.full((5, 10, 6), 1.0), windows[:5]], axis=1)
    assert np.array_equal(build_window_features(padded, ts[:5]), base)
    exact = build_window_features(windows[:5, -48:], ts[:5])
    assert np.array_equal(exact, base)


def test_inputs_are_not_modified(sample: tuple[Array, Array]) -> None:
    windows, ts = sample
    before = windows[:5].copy()
    ts_before = ts[:5].copy()
    build_window_features(windows[:5], ts[:5])
    assert np.array_equal(windows[:5], before)
    assert np.array_equal(ts[:5], ts_before)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda w, t: (w[..., :5], t), "shape"),
        (lambda w, t: (w[0, 0], t), "shape"),
        (lambda w, t: (w[:, -47:], t), "needs 48"),
        (lambda w, t: (w, t.astype(np.float64)), "integer"),
        (lambda w, t: (w, t[:-1]), "does not match"),
    ],
)
def test_malformed_input_is_rejected(sample: tuple[Array, Array], mutate: Any, match: str) -> None:
    windows, ts = sample
    bad_w, bad_t = mutate(windows[:4].copy(), ts[:4].copy())
    with pytest.raises(ValueError, match=match):
        build_window_features(bad_w, bad_t)


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        (4, np.nan, "NaN"),
        (0, np.inf, "NaN"),
        (4, 0.0, "positive"),
        (1, -1.0, "positive"),
        (5, -0.5, "non-negative"),
    ],
)
def test_invalid_values_are_rejected(
    sample: tuple[Array, Array], column: int, value: float, match: str
) -> None:
    windows, ts = sample
    bad = windows[:2].copy()
    bad[1, -1, column] = value
    with pytest.raises(ValueError, match=match):
        build_window_features(bad, ts[:2])
    bad[1, 0, column] = value  # row 0 is outside the 48 rows read: tolerated
    bad[1, -1, column] = windows[1, -1, column]
    assert np.isfinite(build_window_features(bad, ts[:2])).all()


def test_rd_lag_that_does_not_fit_the_window_is_rejected(sample: tuple[Array, Array]) -> None:
    windows, ts = sample
    too_long = default_config().model_copy(update={"rd_lag_bars": 17})
    with pytest.raises(ValueError, match="needs 65"):
        build_window_features(windows[:2], ts[:2], too_long)
    fits = default_config().model_copy(update={"rd_lag_bars": 16})
    assert np.isfinite(build_window_features(windows[:2], ts[:2], fits)).all()
    tiny = FeatureSetConfig.model_construct(
        name="x",
        version="v1",
        window_length=2,
        groups=("rd_value",),
        rd_lag_bars=0,
        include_time=False,
    )
    with pytest.raises(ValueError, match="window_length"):
        build_window_features(windows[:2], ts[:2], tiny)


# ------------------------------------------------------------------ rd: reset mask and lag


def _crossing(frame: pd.DataFrame, end_row: int) -> tuple[Array, int]:
    sw = sample_symbol("AAA", frame)
    which = end_row - (L - 1)
    return sw.gather(np.array([which]))[0], int(sw.timestamps[which])


def test_the_midnight_step_of_rd_is_masked(make_series: SeriesFactory) -> None:
    frame = make_series(seed=2, rows=400)
    end_row = 160  # the 00:00 UTC row is 150: window rows 97..160
    assert frame["timestamp"].iloc[150] % DAY == 0
    window, end_ts = _crossing(frame, end_row)
    shifted = window.copy()
    midnight_index = 150 - (end_row - (L - 1))
    shifted[midnight_index:, 0] += 1234.5  # the whole new day is offset: only the jump changes
    a = compute_window_features(window, np.array(end_ts))
    b = compute_window_features(shifted, np.array(end_ts))
    rd_names = [n for n in NAMES if n.startswith("rd_") and n != "rd_last"]
    for name in rd_names:
        np.testing.assert_allclose(b[COL[name]], a[COL[name]], rtol=1e-9, atol=1e-9, err_msg=name)
    assert b[COL["rd_last"]] == pytest.approx(a[COL["rd_last"]] + 1234.5)
    # the same window ending one hour "later" has no midnight inside, so the jump counts
    moved = end_ts + 3_600_000
    c = compute_window_features(window, np.array(moved))
    d = compute_window_features(shifted, np.array(moved))
    rd_idx = [COL[n] for n in rd_names]
    assert not np.allclose(d[rd_idx], c[rd_idx], atol=1e-3)


def test_minutes_since_midnight_and_rows_since_reset() -> None:
    window, _ = _hand_window()
    midnight = MIDNIGHT + DAY
    cases = {
        midnight: (0, 1 / 48),
        midnight + 5 * MINUTE: (5, 6 / 48),
        midnight + 46 * MINUTE: (46, 47 / 48),
        midnight + 47 * MINUTE: (47, 1.0),
        midnight + 300 * MINUTE: (300, 1.0),
        midnight - MINUTE: (1439, 1.0),
    }
    for end_ts, (minutes, rows) in cases.items():
        out = dict(zip(NAMES, build_window_features(window, np.array(end_ts)), strict=True))
        assert out["minutes_since_utc_midnight"] == pytest.approx(minutes / 1440, rel=1e-6)
        assert out["rd_rows_since_reset"] == pytest.approx(rows, rel=1e-6)
    lagged = default_config().model_copy(update={"rd_lag_bars": 1})
    out = dict(
        zip(
            feature_names(lagged),
            build_window_features(window, np.array(midnight), lagged),
            strict=True,
        )
    )
    assert out["rd_rows_since_reset"] == 1.0  # the rd block ends at 23:59
    assert out["minutes_since_utc_midnight"] == 0.0  # the wall clock does not lag
    out = dict(
        zip(
            feature_names(lagged),
            build_window_features(window, np.array(midnight + MINUTE), lagged),
            strict=True,
        )
    )
    assert out["rd_rows_since_reset"] == pytest.approx(1 / 48, rel=1e-6)


@pytest.mark.parametrize("lag", [1, 2, 5])
def test_rd_lag_moves_only_the_rd_block(sample: tuple[Array, Array], lag: int) -> None:
    windows, ts = sample
    base_cfg = default_config()
    lag_cfg = base_cfg.model_copy(update={"rd_lag_bars": lag})
    base = compute_window_features(windows, ts, base_cfg)
    lagged = compute_window_features(windows, ts, lag_cfg)
    specs = feature_specs(base_cfg)
    rd_block = {
        s.name for s in specs if s.group == "rd_value" and s.name != "minutes_since_utc_midnight"
    }
    others = [i for i, s in enumerate(specs) if s.name not in rd_block]
    assert np.array_equal(lagged[:, others], base[:, others])
    # rd block of lag k == rd block of the window cut k rows earlier (end timestamp too)
    cut = compute_window_features(windows[:, : L - lag], ts - lag * MINUTE, base_cfg)
    rd_idx = [i for i, s in enumerate(specs) if s.name in rd_block]
    assert np.array_equal(lagged[:, rd_idx], cut[:, rd_idx])


def test_rd_lag_one_ignores_the_last_rd_row(sample: tuple[Array, Array]) -> None:
    windows, ts = sample
    lag1 = default_config().model_copy(update={"rd_lag_bars": 1})
    changed = windows.copy()
    changed[:, -1, 0] += 100.0
    assert np.array_equal(
        build_window_features(changed, ts, lag1), build_window_features(windows, ts, lag1)
    )
    assert not np.array_equal(
        build_window_features(changed, ts), build_window_features(windows, ts)
    )
    before_last = windows.copy()
    before_last[:, -2, 0] += 100.0
    assert not np.array_equal(
        build_window_features(before_last, ts, lag1), build_window_features(windows, ts, lag1)
    )


# ------------------------------------------------------------------ groups, names, time


def test_names_are_unique_ordered_and_match_the_output_width() -> None:
    names = feature_names()
    assert len(names) == len(set(names))
    specs = feature_specs()
    groups = [s.group for s in specs]
    assert groups == sorted(groups, key=GROUP_ORDER.index)
    assert "time" not in groups
    assert all(set(s.columns) <= set(DS_COLUMNS) for s in specs)
    assert all(1 <= s.lookback <= 48 for s in specs)


def test_every_group_subset_equals_the_matching_columns_of_the_full_set(
    sample: tuple[Array, Array],
) -> None:
    windows, ts = sample
    windows, ts = windows[:30], ts[:30]
    full_cfg = FeatureSetConfig(groups=GROUP_ORDER, include_time=True)
    full = build_window_features(windows, ts, full_cfg)
    full_names = feature_names(full_cfg)
    assert {"time_of_day_sin", "time_of_day_cos"} <= set(full_names)
    for group in GROUP_ORDER:
        groups = tuple(dict.fromkeys(("rd_value", group)))
        cfg = FeatureSetConfig(groups=groups, include_time="time" in groups)
        part = build_window_features(windows, ts, cfg)
        names = feature_names(cfg)
        assert np.array_equal(part, full[:, [full_names.index(n) for n in names]]), group


def test_time_group_encodes_the_minute_of_the_utc_day() -> None:
    window, _ = _hand_window()
    cfg = FeatureSetConfig(groups=("rd_value", "time"), include_time=True)
    names = feature_names(cfg)
    day_start = MIDNIGHT
    for minute, sin, cos in ((0, 0.0, 1.0), (360, 1.0, 0.0), (720, 0.0, -1.0), (1080, -1.0, 0.0)):
        out = build_window_features(window, np.array(day_start + minute * MINUTE), cfg)
        assert out[names.index("time_of_day_sin")] == pytest.approx(sin, abs=1e-6)
        assert out[names.index("time_of_day_cos")] == pytest.approx(cos, abs=1e-6)


# ------------------------------------------------------------------ inputs the builder must not see


def test_no_forbidden_or_flag_column_is_a_feature_input() -> None:
    for spec in feature_specs(FeatureSetConfig(groups=GROUP_ORDER, include_time=True)):
        assert set(spec.columns) <= set(DS_COLUMNS), spec.name
        assert not any(bad in spec.name for bad in (*FORBIDDEN_MODEL_INPUTS, "label", "outlier"))


def test_no_centered_windows_or_future_shifts_in_the_feature_package() -> None:
    """Source guard only; causality itself is proven by test_feature_causality.py (hypothesis)."""
    package = Path(ms_trend.features.__file__).resolve().parent
    banned = re.compile(
        r"center\s*=|shift\(\s*-|\.rolling\(|\.ewm\(|\.expanding\(|np\.roll|\.shift\(|iloc\[[^\]]*:\s*\]"
    )
    for path in sorted(package.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        assert banned.search(source) is None, path.name
    tree = ast.parse((package / "window.py").read_text(encoding="utf-8"))
    imports = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "pandas" not in imports  # the builder is pure numpy


# ------------------------------------------------------------------ declared dependencies


@pytest.mark.parametrize("lag", [0, 2])
def test_every_feature_reads_only_its_declared_rows_and_columns(
    sample: tuple[Array, Array], lag: int
) -> None:
    windows, ts = sample
    windows, ts = windows[:25].copy(), ts[:25]
    cfg = default_config().model_copy(update={"rd_lag_bars": lag})
    specs = feature_specs(cfg)
    base = compute_window_features(windows, ts, cfg)
    for j, spec in enumerate(specs):
        assert 1 <= spec.lookback <= 48 + lag
        older = windows.copy()  # the newest row the feature must not read
        older[:, L - spec.lookback - 1, :] = older[:, L - spec.lookback - 1, :] * 1.37 + 0.5
        assert np.array_equal(compute_window_features(older, ts, cfg)[:, j], base[:, j]), spec.name
        for column, name in enumerate(DS_COLUMNS):
            if name in spec.columns:
                continue
            other = windows.copy()  # every row of an undeclared column
            other[:, :, column] = other[:, :, column] * 1.37 + 0.5
            assert np.array_equal(compute_window_features(other, ts, cfg)[:, j], base[:, j]), (
                spec.name,
                name,
            )


def test_the_end_timestamp_must_be_a_whole_minute(sample: tuple[Array, Array]) -> None:
    windows, ts = sample
    with pytest.raises(ValueError, match="whole minute"):
        build_window_features(windows[:2], ts[:2] + 1)
    with pytest.raises(ValueError, match="whole minute"):
        build_window_features(windows[0], np.array(MIDNIGHT + 30_000))


def test_a_config_that_can_never_fit_a_64_row_window_is_rejected(
    sample: tuple[Array, Array],
) -> None:
    windows, ts = sample
    cfg = FeatureSetConfig.model_construct(
        name="x",
        version="v1",
        window_length=64,
        groups=("rd_value",),
        rd_lag_bars=1,
        include_time=False,
    )
    with pytest.raises(ValueError, match="window_length"):
        feature_names(cfg)
    with pytest.raises(ValueError, match="needs 65"):
        build_window_features(windows[:1], ts[:1], cfg)
