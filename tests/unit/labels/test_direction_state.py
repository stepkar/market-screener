"""Direction-state labels: golden hand-computed cases, priorities, causality, determinism."""

from __future__ import annotations

import io
import math
import random
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.config import DirectionStateLabelerConfig
from ms_trend.core.errors import DataValidationError
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.labels.direction_state import (
    LABEL_COLUMNS,
    UNDEFINED_REASONS,
    UndefinedReason,
    apply_duration_filter,
    build_direction_labels,
    build_direction_labels_by_symbol,
    horizon_paths,
    rolling_sigma,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

T0 = 1_767_225_600_000  # 2026-01-01T00:00:00Z, open time of the first minute
R = UndefinedReason


def make_cfg(**overrides: Any) -> DirectionStateLabelerConfig:
    """Golden configuration: H=3, W=3, m=2 (everything else default)."""
    params: dict[str, Any] = {"horizon": 3, "vol_window": 3, "min_duration": 2}
    params.update(overrides)
    return DirectionStateLabelerConfig(kind="direction_state", **params)


def make_frame(  # noqa: PLR0913
    closes: Sequence[float],
    *,
    segments: list[int] | None = None,
    gaps: dict[int, int] | None = None,
    stale: set[int] | None = None,
    int_timestamps: bool = False,
    symbol: str = "AAA",
) -> pd.DataFrame:
    """Clean-like frame; ``gaps[i] = k`` skips k minutes before row i (ts only)."""
    n = len(closes)
    ts = np.empty(n, dtype=np.int64)
    current = T0
    for i in range(n):
        current += (gaps or {}).get(i, 0) * MINUTE_MS
        ts[i] = current
        current += MINUTE_MS
    return pd.DataFrame(
        {
            "timestamp": ts
            if int_timestamps
            else pd.DatetimeIndex(ts.astype("datetime64[ms]")).tz_localize("UTC"),
            "symbol": pd.Series([symbol] * n, dtype="string"),
            "rd_value": np.linspace(0.0, 1.0, n),
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": 1.0,
            "segment_id": np.asarray(segments if segments is not None else [0] * n, np.int32),
            "stale_run": [i in (stale or set()) for i in range(n)],
            "outlier": False,
        }
    )


def label_list(result: pd.DataFrame) -> list[int | None]:
    return [None if pd.isna(v) else int(v) for v in result["label"]]


def reason_list(result: pd.DataFrame) -> list[str | None]:
    return [None if pd.isna(v) else str(v) for v in result["reason"]]


# a flat start (sigma = 0, delta = 5 bps), a 2 % per bar climb, then a flat top
GOLDEN_CLOSES = [100, 100, 100, 100, 102, 104, 106, 106, 106, 106, 106]


# ------------------------------------------------------------------ hand-computed intermediates


def test_rolling_sigma_uses_w_returns_from_w_plus_one_closes() -> None:
    # returns: r1 = ln 2, r2 = ln 1.1, r3 = r4 = 0. At row 4 with W=3 the window is r2..r4.
    log_close = np.log(np.array([100.0, 200.0, 220.0, 220.0, 220.0]))
    a = math.log(1.1)
    expected = a * math.sqrt(2) / 3  # std([a, 0, 0]) with ddof = 0
    assert rolling_sigma(log_close, np.array([4]), 3)[0] == pytest.approx(expected, rel=1e-12)
    # W=2 at row 4: returns r3, r4 = 0; W=4 at row 4 adds r1 = ln 2.
    assert rolling_sigma(log_close, np.array([4]), 2)[0] == 0.0
    r = [math.log(2), a, 0.0, 0.0]
    mean = sum(r) / 4
    assert rolling_sigma(log_close, np.array([4]), 4)[0] == pytest.approx(
        math.sqrt(sum((x - mean) ** 2 for x in r) / 4), rel=1e-12
    )


def test_rolling_sigma_chunking_does_not_change_values(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(4)
    log_close = np.cumsum(rng.normal(0, 0.01, 200))
    rows = np.arange(5, 200)
    whole = rolling_sigma(log_close, rows, 5)
    monkeypatch.setattr("ms_trend.labels.direction_state._CHUNK_ROWS", 7)
    chunked = rolling_sigma(log_close, rows, 5)
    np.testing.assert_array_equal(chunked, whole)
    slow = [np.std(np.diff(log_close[r - 5 : r + 1])) for r in rows]
    np.testing.assert_allclose(chunked, slow, rtol=1e-12)


def test_rolling_sigma_needs_exactly_w_plus_one_closes() -> None:
    log_close = np.log(np.array([100.0, 110.0, 110.0, 110.0]))
    # row 3 is the first row with W=3: closes 0..3, returns r1..r3 = ln 1.1, 0, 0
    assert rolling_sigma(log_close, np.array([3]), 3)[0] == pytest.approx(
        math.log(1.1) * math.sqrt(2) / 3, rel=1e-12
    )


def test_horizon_paths_are_j_from_1_to_h_and_last_is_r() -> None:
    log_close = np.log(np.array([100.0, 101.0, 102.0, 103.0, 104.0]))
    paths = horizon_paths(log_close, np.array([0, 1]), 3)
    assert paths.shape == (2, 3)
    np.testing.assert_allclose(paths[0], [math.log(1.01), math.log(1.02), math.log(1.03)])
    np.testing.assert_allclose(
        paths[1], [math.log(102 / 101), math.log(103 / 101), math.log(104 / 101)]
    )


# ------------------------------------------------------------------ golden labels (H=3, W=3, m=2)


def test_golden_climb_then_flat() -> None:
    result = build_direction_labels(make_frame(GOLDEN_CLOSES), make_cfg())
    assert label_list(result) == [None, None, None, 1, 1, 1, 0, 0, None, None, None]
    assert reason_list(result) == [
        R.VOL_WARMUP, R.VOL_WARMUP, R.VOL_WARMUP, None, None, None, None, None,
        R.TAIL_NO_FUTURE, R.TAIL_NO_FUTURE, R.TAIL_NO_FUTURE,
    ]  # fmt: skip
    assert list(result.columns) == list(LABEL_COLUMNS)


def test_mirrored_prices_give_sell_hold() -> None:
    mirrored = [10_000 / c for c in GOLDEN_CLOSES]  # ln C flips sign, so p_j and r_t flip
    result = build_direction_labels(make_frame(mirrored), make_cfg())
    assert label_list(result) == [None, None, None, -1, -1, -1, 0, 0, None, None, None]


def test_deadband_scales_with_volatility() -> None:
    # r1 = ln 1.1 inside the sigma window of t=3: sigma = ln(1.1)*sqrt(2)/3, delta = 0.0389
    closes = [100, 110, 110, 110, 112, 113, 113.3]
    delta = 0.5 * math.log(1.1) * math.sqrt(2) / 3 * math.sqrt(3)
    assert math.log(113.3 / 110) < delta  # the move is real but inside the deadband

    def label_at_3(cfg: DirectionStateLabelerConfig) -> int | None:
        return label_list(build_direction_labels(make_frame(closes), cfg))[3]

    assert label_at_3(make_cfg(min_duration=1)) == 0
    assert label_at_3(make_cfg(min_duration=1, k=0.01)) == 1  # delta = max(0.0008, 5 bps)


def test_delta_min_floor_is_in_basis_points() -> None:
    closes = [100, 100, 100, 100, 100.01, 100.02, 100.03]  # r = 3 bps, sigma = 0
    cfg = make_cfg(min_duration=1)
    assert label_list(build_direction_labels(make_frame(closes), cfg))[3] == 0  # 3 < 5 bps
    low = make_cfg(min_duration=1, delta_min_bps=2.0)
    assert label_list(build_direction_labels(make_frame(closes), low))[3] == 1  # 3 >= 2 bps


def test_flat_window_sigma_zero_is_allowed() -> None:
    closes = [100.0] * 7
    result = build_direction_labels(make_frame(closes), make_cfg(min_duration=1))
    assert label_list(result)[3] == 0  # r = 0 < delta_min, never an error / NaN


def test_shot_and_revert_fails_the_share_of_path() -> None:
    # p = (+2.96 %, 0, +0.5 %): r >= delta but only 2 of 3 steps are strictly positive
    closes = [100, 100, 100, 100, 103, 100, 100.5]
    assert label_list(build_direction_labels(make_frame(closes), make_cfg(min_duration=1)))[3] == 0
    relaxed = make_cfg(min_duration=1, rho=0.6)  # 2/3 >= 0.6; the zero step is not counted
    assert label_list(build_direction_labels(make_frame(closes), relaxed))[3] == 1


def test_drawdown_against_direction_fails_alpha() -> None:
    # p = (+2.96 %, -0.10 %, +0.99 %): r >= delta, 2/3 positive; min p = -10 bps
    closes = [100, 100, 100, 100, 103, 99.9, 101]
    base = {"min_duration": 1, "rho": 0.6}
    tight = make_cfg(**base, alpha=0.5)  # allowed drawdown 0.5 * 5 bps = 2.5 bps
    assert label_list(build_direction_labels(make_frame(closes), tight))[3] == 0
    loose = make_cfg(**base, alpha=3.0)  # 15 bps
    assert label_list(build_direction_labels(make_frame(closes), loose))[3] == 1


def test_share_threshold_is_not_float_fuzzy() -> None:
    # H=10, steps j=1..10 give p > 0 exactly 7 times (the other three are exact zeros)
    closes = [100.0] * 4 + [101, 100, 101, 100, 100, 102, 103, 104, 105, 106]
    cfg = make_cfg(horizon=10, min_duration=1)
    assert label_list(build_direction_labels(make_frame(closes), cfg))[3] == 1  # 7/10 >= 0.7
    strict = make_cfg(horizon=10, min_duration=1, rho=0.71)
    assert label_list(build_direction_labels(make_frame(closes), strict))[3] == 0


# ------------------------------------------------------------------ timing


def test_label_available_ts_is_close_of_bar_t_plus_h_plus_m_minus_1() -> None:
    result = build_direction_labels(make_frame(GOLDEN_CLOSES), make_cfg())
    stamps = result["timestamp"]
    assert str(stamps.dtype) == "datetime64[ms, UTC]"
    assert result["event_ts"].equals(stamps)
    assert str(result["label_available_ts"].dtype) == "datetime64[ms, UTC]"
    row3 = result.iloc[3]
    assert row3["timestamp"].value // 1_000_000 == T0 + 3 * MINUTE_MS
    # ts_t + (H + m) * 60 000 = T0 + 8 min = open of bar 8 = close of bar t+H+m-1 = 7
    assert row3["label_available_ts"].value // 1_000_000 == 1_767_226_080_000
    bar7_close = T0 + 7 * MINUTE_MS + MINUTE_MS
    assert row3["label_available_ts"].value // 1_000_000 == bar7_close
    delta = (result["label_available_ts"] - result["timestamp"]).unique()
    assert list(delta) == [pd.Timedelta(minutes=5)]  # defined for undefined bars too


def test_availability_matches_config_lag() -> None:
    cfg = make_cfg(horizon=7, min_duration=4)
    result = build_direction_labels(make_frame([100.0] * 20), cfg)
    lag = (result["label_available_ts"] - result["timestamp"]).iloc[0]
    assert lag == pd.Timedelta(minutes=cfg.availability_lag_bars + 1) == pd.Timedelta(minutes=11)


def test_timestamp_resolution_of_the_input_is_kept() -> None:
    frame = make_frame(GOLDEN_CLOSES)
    frame["timestamp"] = frame["timestamp"].dt.as_unit("us")
    result = build_direction_labels(frame, make_cfg())
    assert str(result["timestamp"].dtype) == "datetime64[us, UTC]"
    assert str(result["event_ts"].dtype) == "datetime64[us, UTC]"
    assert str(result["label_available_ts"].dtype) == "datetime64[us, UTC]"
    assert result["label_available_ts"].iloc[3] == pd.Timestamp("2026-01-01 00:08:00", tz="UTC")


def test_integer_millisecond_timestamps_are_kept_as_integers() -> None:
    result = build_direction_labels(make_frame(GOLDEN_CLOSES, int_timestamps=True), make_cfg())
    assert result["timestamp"].dtype == np.int64
    assert result["event_ts"].dtype == np.int64
    assert int(result["label_available_ts"].iloc[3]) == 1_767_226_080_000
    assert label_list(result) == [None, None, None, 1, 1, 1, 0, 0, None, None, None]


# ------------------------------------------------------------------ segments


def _two_segments() -> pd.DataFrame:
    # segment 0: rows 0..6 around 1000, then 5 missing minutes, segment 1: rows 7..16 around 100
    seg0 = [1000, 1000, 1000, 1000, 1010, 1020, 1030]
    seg1 = [100, 100, 100, 100, 101, 102, 103, 103, 103, 103]
    return make_frame(seg0 + seg1, segments=[0] * 7 + [1] * 10, gaps={7: 5})


def test_gap_in_the_middle_of_the_horizon_and_neither_sigma_nor_horizon_cross() -> None:
    cfg = make_cfg(min_duration=1)
    result = build_direction_labels(_two_segments(), cfg)
    reasons = reason_list(result)
    assert reasons[3] is None  # t+3 = 6 is the last row of segment 0
    assert reasons[4:7] == [R.GAP_IN_HORIZON] * 3  # horizon reaches into segment 1
    assert reasons[7:10] == [R.VOL_WARMUP] * 3  # 7 closes before, but another segment
    assert reasons[14:17] == [R.TAIL_NO_FUTURE] * 3
    alone = build_direction_labels(
        make_frame([100, 100, 100, 100, 101, 102, 103, 103, 103, 103]), cfg
    )
    # segment 1 is labelled exactly as if segment 0 did not exist
    assert label_list(result)[7:] == label_list(alone)
    assert reason_list(result)[7:] == reason_list(alone)
    assert label_list(result)[10] == 1
    assert reason_list(result)[10] is None


def test_timestamp_gap_breaks_even_when_segment_id_repeats() -> None:
    frame = make_frame([100.0] * 12, gaps={7: 3})  # all segment 0, but a 3-minute hole
    reasons = reason_list(build_direction_labels(frame, make_cfg(min_duration=1)))
    assert reasons[3] is None
    assert reasons[4:7] == [R.GAP_IN_HORIZON] * 3
    assert reasons[7:10] == [R.VOL_WARMUP] * 3


# ------------------------------------------------------------------ priority of reasons


def test_priority_warmup_before_tail() -> None:
    result = build_direction_labels(make_frame([100.0, 101.0]), make_cfg())
    assert reason_list(result) == [R.VOL_WARMUP, R.VOL_WARMUP]


def test_priority_tail_before_gap() -> None:
    # segment 0 has 5 rows, then a one-row segment 1 at the end of the file: t+H > last row
    frame = make_frame([100.0] * 6, segments=[0] * 5 + [1], gaps={5: 2})
    assert reason_list(build_direction_labels(frame, make_cfg()))[3:5] == [R.TAIL_NO_FUTURE] * 2


def test_priority_gap_before_stale_and_stale_window_is_t_to_t_plus_h() -> None:
    closes = [100.0] * 8 + [100.0] * 8
    frame = make_frame(closes, segments=[0] * 8 + [1] * 8, gaps={8: 3}, stale={7})
    reasons = reason_list(build_direction_labels(frame, make_cfg()))
    assert reasons[3] is None  # horizon 3..6 is clean
    assert reasons[4] == R.STALE_IN_HORIZON  # horizon 4..7 holds row 7
    assert reasons[5:8] == [R.GAP_IN_HORIZON] * 3  # reaches the next segment first
    own = make_frame([100.0] * 8, stale={4})
    assert reason_list(build_direction_labels(own, make_cfg()))[3:5] == [R.STALE_IN_HORIZON] * 2


def test_stale_inside_the_sigma_window_does_not_make_a_label_undefined() -> None:
    reasons = reason_list(build_direction_labels(make_frame([100.0] * 8, stale={2}), make_cfg()))
    assert reasons[3] is None
    assert reasons[4] is None


def test_censored_series_at_the_edge_is_na_with_duration_reason() -> None:
    # only t=3 is defined (n=7), BUY of length 1 < m=2 touches <NA> on both sides
    result = build_direction_labels(make_frame([100, 100, 100, 100, 102, 104, 106]), make_cfg())
    assert label_list(result)[3] is None
    assert reason_list(result)[3] == R.DURATION_CENSORED


# ------------------------------------------------------------------ duration filter on arrays


def _filter(labels: list[int], defined: list[bool], block: list[int], m: int) -> Any:
    out, censored = apply_duration_filter(
        np.array(labels, dtype=np.int8), np.array(defined), np.array(block), m
    )
    return out.tolist(), censored.tolist()


def test_short_interior_series_becomes_neutral() -> None:
    labels = [0, 1, 0, -1, -1, 0, 1, 1, 1]
    out, censored = _filter(labels, [True] * 9, [0] * 9, 3)
    assert out == [0, 0, 0, 0, 0, 0, 1, 1, 1]  # the series at the end has length 3 = m
    assert not any(censored)


def test_short_series_at_array_edge_is_censored_interior_is_neutral() -> None:
    out, censored = _filter([1, 0, 0, -1, 0], [True] * 5, [0] * 5, 2)
    assert censored == [True, False, False, False, False]
    assert out == [1, 0, 0, 0, 0]  # the interior SELL of length 1 is flipped


def test_na_breaks_a_series_and_makes_both_halves_censored() -> None:
    labels = [1, 1, 1, 1, 1]  # the <NA> row carries a value too and must not glue the halves
    out, censored = _filter(labels, [True, True, False, True, True], [0] * 5, 3)
    assert censored == [True, True, False, True, True]
    assert out == labels


def test_series_longer_than_m_survives_next_to_na() -> None:
    out, censored = _filter([0, 1, 1, 1, 0], [False, True, True, True, False], [0] * 5, 3)
    assert not any(censored)
    assert out == [0, 1, 1, 1, 0]


def test_block_edge_is_like_na() -> None:
    out, censored = _filter([1, 0, 1, 0], [True] * 4, [0, 0, 1, 1], 2)
    assert censored == [True, False, True, False]
    assert out == [1, 0, 1, 0]


def test_min_duration_one_changes_nothing_and_empty_input_is_ok() -> None:
    labels = [1, 0, -1, 1]
    out, censored = _filter(labels, [True] * 4, [0] * 4, 1)
    assert out == labels
    assert not any(censored)
    assert _filter([], [], [], 3) == ([], [])


# ------------------------------------------------------------------ reference implementation


def reference_labels(  # noqa: PLR0912
    frame: pd.DataFrame, cfg: DirectionStateLabelerConfig
) -> tuple[list[int | None], list[str | None]]:
    """Straight loops over Arch. §5.1 (no numpy tricks), used only to cross-check."""
    ts = [int(v.value // 1_000_000) for v in frame["timestamp"]]
    seg = [int(v) for v in frame["segment_id"]]
    close = [float(v) for v in frame["close"]]
    stale = [bool(v) for v in frame["stale_run"]]
    n = len(close)
    big_h, big_w = cfg.horizon, cfg.vol_window

    def contiguous(a: int, b: int) -> bool:
        return (
            all(seg[i] == seg[a] and ts[i + 1] - ts[i] == MINUTE_MS for i in range(a, b))
            and seg[b] == seg[a]
        )

    raw: list[int | None] = [None] * n
    reason: list[str | None] = [None] * n
    for t in range(n):
        if t - big_w < 0 or not contiguous(t - big_w, t):
            reason[t] = R.VOL_WARMUP
        elif t + big_h > n - 1:
            reason[t] = R.TAIL_NO_FUTURE
        elif not contiguous(t, t + big_h):
            reason[t] = R.GAP_IN_HORIZON
        elif any(stale[t : t + big_h + 1]):
            reason[t] = R.STALE_IN_HORIZON
        else:
            rets = [math.log(close[i] / close[i - 1]) for i in range(t - big_w + 1, t + 1)]
            mean = sum(rets) / big_w
            sigma = math.sqrt(sum((x - mean) ** 2 for x in rets) / big_w)
            delta = max(cfg.k * sigma * math.sqrt(big_h), cfg.delta_min_bps / 10_000)
            p = [math.log(close[t + j] / close[t]) for j in range(1, big_h + 1)]
            up = sum(1 for x in p if x > 0) / big_h
            down = sum(1 for x in p if x < 0) / big_h
            buy = p[-1] >= delta and up >= cfg.rho and min(p) >= -cfg.alpha * delta
            sell = p[-1] <= -delta and down >= cfg.rho and max(p) <= cfg.alpha * delta
            raw[t] = int(buy) - int(sell)
    label = list(raw)
    t = 0
    while t < n:
        if raw[t] is None:
            t += 1
            continue
        end = t
        while end + 1 < n and raw[end + 1] == raw[t]:
            end += 1
        run = end - t + 1
        if raw[t] != 0 and run < cfg.min_duration:
            left_na = t == 0 or raw[t - 1] is None
            right_na = end + 1 >= n or raw[end + 1] is None
            for i in range(t, end + 1):
                if left_na or right_na:
                    label[i] = None
                    reason[i] = R.DURATION_CENSORED
                else:
                    label[i] = 0
        t = end + 1
    return label, reason


def random_frame(seed: int, n: int = 400) -> pd.DataFrame:
    rng = random.Random(seed)  # noqa: S311
    closes: list[float] = []
    price = 100.0
    for _ in range(n):
        move = rng.choice([0.0, 0.0, 0.002, -0.002, 0.006, -0.006, 0.02, -0.02, 0.0003])
        price *= math.exp(move)
        closes.append(round(price, 4))  # quoted prices: equal prices are equal floats
    segments: list[int] = []
    gaps: dict[int, int] = {}
    current = 0
    for i in range(n):
        if i and rng.random() < 0.02:
            current += 1
            gaps[i] = rng.randint(1, 4)
        segments.append(current)
    stale = {i for i in range(n) if rng.random() < 0.01}
    return make_frame(closes, segments=segments, gaps=gaps, stale=stale)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"horizon": 5, "vol_window": 8, "min_duration": 3, "rho": 0.6, "alpha": 1.0},
        {"horizon": 10, "vol_window": 20, "min_duration": 4, "k": 0.3},
    ],
)
def test_matches_a_loop_reference_on_random_paths(seed: int, overrides: dict[str, Any]) -> None:
    cfg = make_cfg(**overrides)
    frame = random_frame(seed)
    result = build_direction_labels(frame, cfg)
    label, reason = reference_labels(frame, cfg)
    assert label_list(result) == label
    assert reason_list(result) == reason


def test_random_paths_exercise_every_class_and_reason() -> None:
    cfg = make_cfg()
    labels: set[int | None] = set()
    reasons: set[str | None] = set()
    flipped = 0
    for seed in range(8):
        frame = random_frame(seed)
        result = build_direction_labels(frame, cfg)
        loose = build_direction_labels(frame, make_cfg(min_duration=1))
        labels |= set(label_list(result))
        reasons |= set(reason_list(result))
        flipped += sum(
            1
            for a, b in zip(label_list(loose), label_list(result), strict=True)
            if a in (-1, 1) and b == 0
        )
    assert {-1, 0, 1} <= labels
    assert {r.value for r in UNDEFINED_REASONS} <= {r for r in reasons if r}
    assert flipped > 0  # the duration filter turns real BUY/SELL bars into NEUTRAL


# ------------------------------------------------------------------ causality / availability


@pytest.mark.parametrize(
    "overrides", [{}, {"horizon": 5, "vol_window": 8, "min_duration": 3, "rho": 0.6}]
)
def test_label_depends_only_on_bars_up_to_t_plus_h_plus_m_minus_1(
    overrides: dict[str, Any],
) -> None:
    cfg = make_cfg(**overrides)
    frame = random_frame(3, n=90)
    full = build_direction_labels(frame, cfg)
    lag = cfg.horizon + cfg.min_duration  # rows 0..t+H+m-1
    for t in range(len(frame)):
        part = build_direction_labels(frame.iloc[: t + lag].reset_index(drop=True), cfg)
        assert label_list(part)[t] == label_list(full)[t], t
        assert reason_list(part)[t] == reason_list(full)[t], t


def test_one_bar_less_of_future_can_change_the_label() -> None:
    # the lag is tight: with H+m-2 rows after t the climb at t=3 is still unknown
    cfg = make_cfg()
    frame = make_frame(GOLDEN_CLOSES)
    full = build_direction_labels(frame, cfg)
    short = build_direction_labels(frame.iloc[: 3 + cfg.horizon + cfg.min_duration - 1], cfg)
    assert label_list(full)[5] == 1
    assert label_list(short)[5] != 1  # row 5 needs rows up to 5+H+m-1 = 9


# ------------------------------------------------------------------ poisoning and determinism


def test_only_close_segment_stale_and_time_are_read() -> None:
    cfg = make_cfg()
    frame = random_frame(5)
    base = build_direction_labels(frame, cfg)
    rng = np.random.default_rng(0)
    poisoned = frame.assign(
        rd_value=rng.normal(size=len(frame)),
        open=-1.0,
        high=np.nan,
        low=0.0,
        volume=np.nan,
        outlier=rng.random(len(frame)) < 0.5,
        signal_barrier=rng.choice([-1.0, 1.0, np.nan], size=len(frame)),
        rating="x",
    )
    pd.testing.assert_frame_equal(build_direction_labels(poisoned, cfg), base)
    stripped = frame.drop(columns=["rd_value", "open", "high", "low", "volume", "outlier"])
    pd.testing.assert_frame_equal(build_direction_labels(stripped, cfg), base)


def test_rerun_is_identical_down_to_parquet_bytes() -> None:
    cfg = make_cfg()
    frame = random_frame(2)

    def dump() -> bytes:
        buffer = io.BytesIO()
        build_direction_labels(frame, cfg).to_parquet(buffer, engine="pyarrow", compression="zstd")
        return buffer.getvalue()

    assert dump() == dump()


def test_output_types() -> None:
    result = build_direction_labels(make_frame(GOLDEN_CLOSES), make_cfg())
    assert str(result["label"].dtype) == "Int8"
    assert str(result["reason"].dtype) == "string"
    assert result["segment_id"].dtype == np.int32
    assert str(result["symbol"].dtype) == "string"
    assert result["reason"][result["label"].isna()].notna().all()
    assert result["reason"][result["label"].notna()].isna().all()


def test_no_python_loop_over_bars() -> None:
    cfg = DirectionStateLabelerConfig(kind="direction_state")
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 400_000)))
    frame = make_frame(closes.tolist())
    started = time.perf_counter()
    result = build_direction_labels(frame, cfg)
    elapsed = time.perf_counter() - started
    assert elapsed < 120.0, elapsed  # generous: a per-bar Python loop needs many minutes here
    assert set(label_list(result)) >= {-1, 0, 1}


# ------------------------------------------------------------------ input checks, wrapper


def test_empty_frame_gives_empty_labels() -> None:
    result = build_direction_labels(make_frame([]), make_cfg())
    assert len(result) == 0
    assert list(result.columns) == list(LABEL_COLUMNS)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda f: f.drop(columns=["close"]), "lacks columns"),
        (
            lambda f: f.assign(close=[100.0, -1.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]),
            "positive",
        ),
        (lambda f: f.assign(close=np.nan), "finite"),
        (lambda f: f.assign(symbol=["A", "B"] * 4), "several symbols"),
        (lambda f: f.iloc[::-1].reset_index(drop=True), "strictly increasing"),
        (lambda f: f.assign(segment_id=np.array([1, 0] * 4, dtype=np.int32)), "non-decreasing"),
        (lambda f: f.assign(timestamp=["x"] * 8), "timestamp must be"),
    ],
)
def test_bad_input_raises(mutate: Any, message: str) -> None:
    frame = make_frame([100.0] * 8)
    with pytest.raises(DataValidationError, match=message):
        build_direction_labels(mutate(frame), make_cfg())


def test_by_symbol_wrapper_sorts_and_keeps_symbols() -> None:
    clean = {
        "BBB": make_frame(GOLDEN_CLOSES, symbol="BBB"),
        "AAA": make_frame(GOLDEN_CLOSES, symbol="AAA"),
    }
    result = build_direction_labels_by_symbol(clean, make_cfg())
    assert list(result) == ["AAA", "BBB"]
    assert set(result["AAA"]["symbol"]) == {"AAA"}
    assert label_list(result["AAA"]) == label_list(result["BBB"])
