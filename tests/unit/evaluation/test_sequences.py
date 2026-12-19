"""Golden tests for run durations, switches, false switches and onset delay.

All expected numbers are derived by hand in the comments, not by running the code.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from ms_trend.core.types import DirectionState
from ms_trend.evaluation._result import to_jsonable
from ms_trend.evaluation.direction_metrics import (
    false_switches,
    onset_delay,
    state_durations,
    switch_rates,
)


def seq(n: int, switches: list[tuple[int, int]], init: int = 0) -> np.ndarray:
    """Array of length ``n`` starting at ``init`` and changing to value at each index."""
    out = np.full(n, init, dtype=np.int64)
    for idx, val in switches:
        out[idx:] = val
    return out


# ------------------------------------------------------------------ durations


def test_durations_groups_and_censoring() -> None:
    # groups A=[0,0,1,1,1], B=[-1,0,0]
    # runs: 0(len2, touches A start) 1(len3, touches A end) -1(len1, B start) 0(len2, B end)
    # lengths sorted [1,2,2,3]: median 2, p90 = 2 + 0.7*(3-2) = 2.7, mean 2, all 4 censored.
    y = np.array([0, 0, 1, 1, 1, -1, 0, 0])
    groups = np.array(["A"] * 5 + ["B"] * 3)
    d = state_durations(y, groups, minutes_per_bar=5)
    assert d.overall.n_runs == 4
    assert d.overall.n_censored == 4
    assert d.overall.median == 2.0
    assert d.overall.p90 == pytest.approx(2.7)
    assert d.overall.mean == 2.0
    assert d.overall.median_minutes == 10.0
    assert d.overall.p90_minutes == pytest.approx(13.5)
    assert d.overall.mean_minutes == 10.0
    # class 0: runs of 2 and 2 -> both censored
    z = d.per_class["NEUTRAL"]
    assert (z.n_runs, z.n_censored, z.median, z.p90, z.mean) == (2, 2, 2.0, 2.0, 2.0)
    b = d.per_class["BUY_HOLD"]
    assert (b.n_runs, b.n_censored, b.median, b.mean) == (1, 1, 3.0, 3.0)
    s = d.per_class["SELL_HOLD"]
    assert (s.n_runs, s.n_censored, s.median) == (1, 1, 1.0)


def test_durations_uncensored_run_and_no_groups() -> None:
    # [0,1,1,1,0,0,-1,0]: runs 0(1,start) 1(3) 0(2) -1(1) 0(1,end) -> censored 2 (first, last)
    y = np.array([0, 1, 1, 1, 0, 0, -1, 0])
    d = state_durations(y)
    assert d.overall.n_runs == 5
    assert d.overall.n_censored == 2
    # lengths [1,3,2,1,1] sorted [1,1,1,2,3]: median 1, p90 = 2 + 0.6*1 = 2.6, mean 8/5
    assert d.overall.median == 1.0
    assert d.overall.p90 == pytest.approx(2.6)
    assert d.overall.mean == pytest.approx(1.6)
    assert d.per_class["BUY_HOLD"].n_censored == 0
    assert d.per_class["BUY_HOLD"].median == 3.0


def test_durations_group_split_does_not_merge_equal_neighbours() -> None:
    # same value across a group boundary is two runs
    y = np.array([1, 1, 1, 1])
    d = state_durations(y, np.array([1, 1, 2, 2]))
    assert d.per_class["BUY_HOLD"].n_runs == 2
    assert d.per_class["BUY_HOLD"].mean == 2.0
    assert state_durations(y).per_class["BUY_HOLD"].n_runs == 1


def test_durations_empty_class_and_empty_input() -> None:
    d = state_durations(np.array([1, 1, 0]))
    assert d.per_class["SELL_HOLD"].n_runs == 0
    assert d.per_class["SELL_HOLD"].median is None
    e = state_durations(np.array([], dtype=np.int64))
    assert e.overall.n_runs == 0
    assert e.overall.mean is None


# ------------------------------------------------------------------ switch rates


def test_switch_rates_golden() -> None:
    # true  [0,0,1,1,0,0,-1,-1,-1,0]: switches at 2,4,6,9 -> 4
    # pred  [0,1,1,1,1,0,0,-1,-1,-1]: switches at 1,5,7 -> 3
    y_true = np.array([0, 0, 1, 1, 0, 0, -1, -1, -1, 0])
    y_pred = np.array([0, 1, 1, 1, 1, 0, 0, -1, -1, -1])
    r = switch_rates(y_true, y_pred)
    assert (r.true.n_switches, r.pred.n_switches, r.n_bars) == (4, 3, 10)
    assert r.true.per_1000_bars == pytest.approx(400.0)
    assert r.pred.per_1000_bars == pytest.approx(300.0)
    # 1-min bars: 1440/day -> 4 / (10/1440) = 576 ; 3 -> 432
    assert r.true.per_day == pytest.approx(576.0)
    assert r.pred.per_day == pytest.approx(432.0)
    # 5-min bars: 288/day -> 4 / (10/288) = 115.2 ; 3 -> 86.4
    r5 = switch_rates(y_true, y_pred, minutes_per_bar=5)
    assert r5.true.per_day == pytest.approx(115.2)
    assert r5.pred.per_day == pytest.approx(86.4)
    assert r5.true.per_1000_bars == pytest.approx(400.0)


def test_switch_rates_group_boundary_is_not_a_switch() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 0, -1, -1, -1, 0])
    y_pred = np.array([0, 1, 1, 1, 1, 0, 0, -1, -1, -1])
    groups = np.array(["A"] * 5 + ["B"] * 5)
    r = switch_rates(y_true, y_pred, groups)
    # true: boundary 0->0 no switch anyway -> still 4 (2,4 | 6,9)
    assert r.true.n_switches == 4
    # pred: the 1->0 at index 5 is across groups -> only 1 and 7 remain
    assert r.pred.n_switches == 2
    assert r.pred.per_1000_bars == pytest.approx(200.0)


def test_switch_rates_empty_and_constant() -> None:
    r = switch_rates(np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    assert r.true.per_1000_bars is None
    assert r.pred.per_day is None
    c = switch_rates(np.array([1, 1, 1]), np.array([0, 0, 0]))
    assert c.true.n_switches == 0
    assert c.true.per_day == 0.0


# ------------------------------------------------------------------ false switches


def test_false_switch_exact_match_tol0() -> None:
    f = false_switches(seq(30, [(10, 1)]), seq(30, [(10, 1)]), tol=0)
    assert (f.n_pred_switches, f.n_false, f.false_share) == (1, 0, 0.0)


def test_false_switch_within_and_outside_tol() -> None:
    y_true = seq(30, [(10, 1)])
    y_pred = seq(30, [(12, 1)])
    assert false_switches(y_true, y_pred, tol=2).n_false == 0  # |12-10| = 2 <= 2
    assert false_switches(y_true, y_pred, tol=1).n_false == 1  # 2 > 1
    assert false_switches(seq(30, [(11, 1)]), y_true, tol=0).n_false == 1  # |10-11| = 1 > 0
    # symmetric: pred earlier than true by 2
    assert false_switches(y_true, seq(30, [(8, 1)]), tol=2).n_false == 0


def test_false_switch_wrong_destination() -> None:
    f = false_switches(seq(30, [(10, 1)]), seq(30, [(10, -1)]), tol=5)
    assert f.n_false == 1
    assert f.false_share == 1.0
    assert f.per_destination["SELL_HOLD"].n_false == 1
    assert f.per_destination["BUY_HOLD"].n_pred_switches == 0
    assert f.per_destination["BUY_HOLD"].false_share is None


def test_false_switch_two_preds_compete_for_one_true() -> None:
    # true: single switch 0->1 at 10.
    # pred: 9 (->1), 10 (->0), 11 (->1); tol=1.
    # 9 (dest 1): true 10 at distance 1 -> match. 10 (dest 0): no true dest 0 -> false.
    # 11 (dest 1): true 10 already used -> false. => 3 pred, 2 false.
    y_true = seq(30, [(10, 1)])
    y_pred = seq(30, [(9, 1), (10, 0), (11, 1)])
    f = false_switches(y_true, y_pred, tol=1)
    assert (f.n_pred_switches, f.n_false) == (3, 2)
    assert f.false_share == pytest.approx(2 / 3)
    d1 = f.per_destination["BUY_HOLD"]
    assert (d1.n_pred_switches, d1.n_false, d1.false_share) == (2, 1, 0.5)
    d0 = f.per_destination["NEUTRAL"]
    assert (d0.n_pred_switches, d0.n_false, d0.false_share) == (1, 1, 1.0)
    assert f.per_destination["SELL_HOLD"].n_pred_switches == 0


def test_false_switch_tie_goes_to_earlier_true() -> None:
    # true switches: 8 (->1), 9 (->0), 10 (->1); pred switches: 9 (->1), 10 (->0), 11 (->1); tol=1.
    # pred 9 (->1): candidates true 8 and 10 both at distance 1 -> earlier (8).
    # pred 10 (->0): true 9 (d=1) matches. pred 11 (->1): true 10 (d=1) is still free -> match.
    # If the tie had gone to 10, pred 11 would only reach 10 (used) -> false. Expect 0 false.
    y_true = seq(30, [(8, 1), (9, 0), (10, 1)])
    y_pred = seq(30, [(9, 1), (10, 0), (11, 1)])
    f = false_switches(y_true, y_pred, tol=1)
    assert (f.n_pred_switches, f.n_false) == (3, 0)


def test_false_switch_prefers_smallest_distance() -> None:
    # true switches: 10 (->1), 12 (->0), 14 (->1); pred switches: 13 (->1), 15 (->0), 16 (->1).
    y_true = seq(40, [(10, 1), (12, 0), (14, 1)])
    y_pred = seq(40, [(13, 1), (15, 0), (16, 1)])
    f = false_switches(y_true, y_pred, tol=4)
    # pred 13 ->1: true 10 (d3), 14 (d1) -> 14. pred 15 ->0: true 12 (d3) ok.
    # pred 16 ->1: true 10 (d6) out of tol, 14 used -> false. So 1 false.
    assert (f.n_pred_switches, f.n_false) == (3, 1)


def test_false_switch_group_boundary_blocks_match() -> None:
    # groups A=0..9, B=10..19; true switch at 12 (B); pred switch at 9 (A); tol=5 (d=3).
    y_true = np.array([0] * 12 + [1] * 8)
    y_pred = np.array([0] * 9 + [1] * 11)
    groups = np.array(["A"] * 10 + ["B"] * 10)
    assert false_switches(y_true, y_pred, tol=5).n_false == 0
    f = false_switches(y_true, y_pred, tol=5, groups=groups)
    # grouped: pred switches = {9}; (index 10 is a group start, not a switch) -> false
    assert (f.n_pred_switches, f.n_false) == (1, 1)
    # 1 false in 20 bars: 50 per 1000; 1 / (20/1440) = 72 per day; 5-min bars: 1/(20/288)=14.4
    assert f.false_per_1000_bars == pytest.approx(50.0)
    assert f.false_per_day == pytest.approx(72.0)
    f5 = false_switches(y_true, y_pred, tol=5, groups=groups, minutes_per_bar=5)
    assert f5.false_per_day == pytest.approx(14.4)


def test_false_switch_no_pred_switches() -> None:
    f = false_switches(seq(10, [(5, 1)]), np.zeros(10, dtype=np.int64), tol=3)
    assert f.n_pred_switches == 0
    assert f.false_share is None
    assert f.false_per_day == 0.0


# ------------------------------------------------------------------ onset delay (H=3, tol=2)
# window for true onset i is [i-2, i+6]


def test_delay_early_and_late_and_window_edges() -> None:
    y_true = seq(30, [(10, 1)])
    early = onset_delay(y_true, seq(30, [(9, 1)]), tol=2, horizon=3)
    assert early.per_class["BUY_HOLD"].delays == (-1,)
    late = onset_delay(y_true, seq(30, [(14, 1)]), tol=2, horizon=3)
    assert late.per_class["BUY_HOLD"].delays == (4,)
    # inclusive edges: 8 (= i-2) and 16 (= i+2H) match; 7 and 17 do not
    assert onset_delay(y_true, seq(30, [(8, 1)]), tol=2, horizon=3).overall.delays == (-2,)
    assert onset_delay(y_true, seq(30, [(16, 1)]), tol=2, horizon=3).overall.delays == (6,)
    for j in (7, 17):
        r = onset_delay(y_true, seq(30, [(j, 1)]), tol=2, horizon=3)
        assert r.overall.n_missed == 1
        assert r.overall.delays == ()


def test_delay_missed_and_stats() -> None:
    # 100 bars; true BUY onsets at 10, 30, 50, 70 (state 1 for 10 bars each).
    # pred BUY onsets at 9 (d=-1), 33 (+3), 54 (+4), 78 (+8 > 6 -> true 70 missed).
    y_true = seq(100, [(10, 1), (20, 0), (30, 1), (40, 0), (50, 1), (60, 0), (70, 1)])
    y_pred = seq(100, [(9, 1), (12, 0), (33, 1), (36, 0), (54, 1), (57, 0), (78, 1), (80, 0)])
    r = onset_delay(y_true, y_pred, tol=2, horizon=3, minutes_per_bar=5)
    b = r.per_class["BUY_HOLD"]
    assert b.n_onsets == 4
    assert b.n_missed == 1
    assert b.missed_share == 0.25
    assert b.delays == (-1, 3, 4)
    # sorted [-1,3,4]: median 3, p90 = 3 + 0.8*(4-3) = 3.8, mean 2
    assert b.median == 3.0
    assert b.p90 == pytest.approx(3.8)
    assert b.mean == pytest.approx(2.0)
    assert b.median_minutes == 15.0
    assert b.p90_minutes == pytest.approx(19.0)
    assert b.mean_minutes == pytest.approx(10.0)
    assert r.per_class["SELL_HOLD"].n_onsets == 0
    assert r.per_class["SELL_HOLD"].missed_share is None
    assert r.per_class["SELL_HOLD"].median is None
    assert r.overall.delays == (-1, 3, 4)


def test_delay_sell_and_overall() -> None:
    y_true = seq(60, [(10, -1), (20, 0), (30, 1)])
    y_pred = seq(60, [(12, -1)])  # SELL delay 2; BUY onset at 30 missed
    r = onset_delay(y_true, y_pred, tol=2, horizon=3)
    assert r.per_class["SELL_HOLD"].delays == (2,)
    assert (r.per_class["BUY_HOLD"].n_onsets, r.per_class["BUY_HOLD"].n_missed) == (1, 1)
    assert (r.overall.n_onsets, r.overall.n_missed) == (2, 1)
    assert r.overall.median == 2.0
    assert r.overall.missed_share == 0.5


def test_delay_state_must_match() -> None:
    # pred onset of SELL near a true BUY onset must not match
    r = onset_delay(seq(30, [(10, 1)]), seq(30, [(10, -1)]), tol=2, horizon=3)
    assert r.per_class["BUY_HOLD"].n_missed == 1
    assert r.per_class["SELL_HOLD"].n_onsets == 0


def test_delay_one_to_one_single_pred_onset() -> None:
    # true BUY onsets at 10 and 12 (true: 10->1, 11->0, 12->1); one pred onset at 11.
    # true 10: window [8,16] -> pred 11 (delay +1). true 12: window [10,18] -> 11 used -> missed.
    y_true = seq(30, [(10, 1), (11, 0), (12, 1)])
    y_pred = seq(30, [(11, 1)])
    r = onset_delay(y_true, y_pred, tol=2, horizon=3)
    b = r.per_class["BUY_HOLD"]
    assert (b.n_onsets, b.n_missed, b.delays) == (2, 1, (1,))


def test_delay_one_to_one_two_pred_onsets() -> None:
    # pred onsets at 11 and 13 (pred: 11->1, 12->0, 13->1): true 10 -> 11 (+1); true 12 -> 13 (+1)
    y_true = seq(30, [(10, 1), (11, 0), (12, 1)])
    y_pred = seq(30, [(11, 1), (12, 0), (13, 1)])
    b = onset_delay(y_true, y_pred, tol=2, horizon=3).per_class["BUY_HOLD"]
    assert (b.n_onsets, b.n_missed, b.delays) == (2, 0, (1, 1))


def test_delay_earliest_unmatched_is_taken() -> None:
    # true onset 10, window [8,16]; pred onsets at 15 and 9 (9 earlier) -> picks 9 (delay -1)
    y_pred = seq(40, [(9, 1), (11, 0), (15, 1), (17, 0)])
    b = onset_delay(seq(40, [(10, 1)]), y_pred, tol=2, horizon=3).per_class["BUY_HOLD"]
    assert b.delays == (-1,)
    # pred onsets at 8 (delay -2) and 10 (delay 0): earliest (8) wins, not the nearest (10)
    y_pred2 = seq(40, [(8, 1), (9, 0), (10, 1), (12, 0)])
    b2 = onset_delay(seq(40, [(10, 1)]), y_pred2, tol=2, horizon=3).per_class["BUY_HOLD"]
    assert b2.delays == (-2,)


def test_delay_group_start_is_censored() -> None:
    # groups A=0..9, B=10..19; true is 1 from index 10 (group start of B)
    y_true = np.array([0] * 10 + [1] * 10)
    y_pred = np.array([0] * 10 + [1] * 10)
    groups = np.array(["A"] * 10 + ["B"] * 10)
    assert onset_delay(y_true, y_pred, tol=2, horizon=3).overall.n_onsets == 1
    g = onset_delay(y_true, y_pred, tol=2, horizon=3, groups=groups)
    assert g.overall.n_onsets == 0
    assert g.overall.missed_share is None


def test_delay_ongoing_pred_run_does_not_count() -> None:
    # pred is already in BUY since bar 0 (never an onset); true onset at 10 -> missed
    y_true = seq(30, [(10, 1)])
    y_pred = np.ones(30, dtype=np.int64)
    b = onset_delay(y_true, y_pred, tol=2, horizon=3).per_class["BUY_HOLD"]
    assert (b.n_onsets, b.n_missed, b.delays) == (1, 1, ())


def test_delay_window_clipped_by_group_end() -> None:
    # groups A=0..14, B=15..29. true onset at 13 (window [11,19] unclipped, [11,14] clipped).
    # pred onset at 16 (pred 0 at 15, 1 from 16) lies in B.
    y_true = np.array([0] * 13 + [1] * 2 + [0] * 15)
    y_pred = np.array([0] * 16 + [1] * 14)
    groups = np.array(["A"] * 15 + ["B"] * 15)
    free = onset_delay(y_true, y_pred, tol=2, horizon=3).per_class["BUY_HOLD"]
    assert free.delays == (3,)
    clipped = onset_delay(y_true, y_pred, tol=2, horizon=3, groups=groups).per_class["BUY_HOLD"]
    assert (clipped.n_onsets, clipped.n_missed) == (1, 1)


def test_delay_window_clipped_by_group_start() -> None:
    # groups A=0..9, B=10..29. true onset in B at 12 (window [10,18]); pred onset at 9? use tol=5:
    # unclipped window [7,18] would contain pred onset at 9 (in A); clipped to [10,18] it cannot.
    y_true = np.array([0] * 12 + [1] * 18)
    y_pred = np.array([0] * 9 + [1] * 21)
    groups = np.array(["A"] * 10 + ["B"] * 20)
    assert onset_delay(y_true, y_pred, tol=5, horizon=3).overall.delays == (-3,)
    g = onset_delay(y_true, y_pred, tol=5, horizon=3, groups=groups)
    assert g.overall.n_onsets == 1
    assert g.overall.n_missed == 1


def test_delay_tol_zero() -> None:
    y_true = seq(30, [(10, 1)])
    assert onset_delay(y_true, seq(30, [(9, 1)]), tol=0, horizon=3).overall.n_missed == 1
    assert onset_delay(y_true, seq(30, [(10, 1)]), tol=0, horizon=3).overall.delays == (0,)


# ------------------------------------------------------------------ validation / serialisation


def test_validation_errors() -> None:
    a = np.array([0, 1, 0])
    with pytest.raises(ValueError, match="length mismatch"):
        switch_rates(a, np.array([0, 1]))
    with pytest.raises(ValueError, match="outside"):
        state_durations(np.array([0, 2, 0]))
    with pytest.raises(ValueError, match="integer"):
        state_durations(np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="1-D"):
        state_durations(np.zeros((2, 2), dtype=np.int64))
    with pytest.raises(ValueError, match="contiguous"):
        state_durations(a, np.array(["A", "B", "A"]))
    with pytest.raises(ValueError, match="groups"):
        state_durations(a, np.array(["A", "B"]))
    with pytest.raises(ValueError, match="tol"):
        false_switches(a, a, tol=-1)
    with pytest.raises(ValueError, match="tol"):
        onset_delay(a, a, tol=-1, horizon=3)
    with pytest.raises(ValueError, match="horizon"):
        onset_delay(a, a, tol=1, horizon=0)
    with pytest.raises(ValueError, match="minutes_per_bar"):
        switch_rates(a, a, minutes_per_bar=0)
    with pytest.raises(ValueError, match="minutes_per_bar"):
        state_durations(a, minutes_per_bar=0)


def test_to_dict_is_json_safe() -> None:
    y_true = seq(100, [(10, 1), (20, 0), (30, 1)])
    y_pred = seq(100, [(11, 1), (21, 0)])
    for obj in (
        state_durations(y_true),
        switch_rates(y_true, y_pred),
        false_switches(y_true, y_pred, tol=3),
        onset_delay(y_true, y_pred, tol=3, horizon=3),
    ):
        text = json.dumps(obj.to_dict(), allow_nan=False)
        assert "NaN" not in text
    d = onset_delay(y_true, y_pred, tol=3, horizon=3).to_dict()
    assert set(d["per_class"]) == {"SELL_HOLD", "BUY_HOLD"}  # type: ignore[call-overload]


def test_empty_and_single_bar_inputs() -> None:
    e = np.array([], dtype=np.int64)
    assert state_durations(e, np.array([])).overall.n_runs == 0
    r = onset_delay(e, e, tol=1, horizon=2, groups=np.array([]))
    assert r.overall.n_onsets == 0
    one = np.array([1])
    assert false_switches(one, one, tol=1).n_pred_switches == 0
    assert onset_delay(one, one, tol=1, horizon=2).overall.n_onsets == 0


def test_to_jsonable_handles_numpy_and_enums() -> None:
    out = to_jsonable(
        {
            DirectionState.BUY_HOLD: np.array([1.0, np.nan]),
            "x": np.float64(np.inf),
            "y": (np.int64(2), DirectionState.SELL_HOLD),
        }
    )
    assert out == {"BUY_HOLD": [1.0, None], "x": None, "y": [2, "SELL_HOLD"]}
