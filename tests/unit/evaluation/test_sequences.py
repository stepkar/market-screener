"""Эталонные тесты длительностей серий, переключений, ложных переключений и задержки входа.

Все ожидаемые числа выведены вручную в комментариях, а не получены прогоном кода.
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
    """Массив длины ``n``, начинающийся с ``init`` и меняющий значение на заданных индексах."""
    out = np.full(n, init, dtype=np.int64)
    for idx, val in switches:
        out[idx:] = val
    return out


# ------------------------------------------------------------------ длительности


def test_durations_groups_and_censoring() -> None:
    # группы A=[0,0,1,1,1], B=[-1,0,0]
    # серии: 0(дл. 2, край A слева) 1(дл. 3, край A справа) -1(дл. 1, край B) 0(дл. 2, край B)
    # отсорт. длины [1,2,2,3]: медиана 2, p90 = 2 + 0.7*(3-2) = 2.7, среднее 2, все 4 цензур.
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
    # класс 0: две серии длины 2 -> обе цензурированы
    z = d.per_class["NEUTRAL"]
    assert (z.n_runs, z.n_censored, z.median, z.p90, z.mean) == (2, 2, 2.0, 2.0, 2.0)
    b = d.per_class["BUY_HOLD"]
    assert (b.n_runs, b.n_censored, b.median, b.mean) == (1, 1, 3.0, 3.0)
    s = d.per_class["SELL_HOLD"]
    assert (s.n_runs, s.n_censored, s.median) == (1, 1, 1.0)


def test_durations_uncensored_run_and_no_groups() -> None:
    # [0,1,1,1,0,0,-1,0]: серии 0(1,край) 1(3) 0(2) -1(1) 0(1,край) -> 2 цензур. (крайние)
    y = np.array([0, 1, 1, 1, 0, 0, -1, 0])
    d = state_durations(y)
    assert d.overall.n_runs == 5
    assert d.overall.n_censored == 2
    # длины [1,3,2,1,1], отсорт. [1,1,1,2,3]: медиана 1, p90 = 2 + 0.6*1 = 2.6, среднее 8/5
    assert d.overall.median == 1.0
    assert d.overall.p90 == pytest.approx(2.6)
    assert d.overall.mean == pytest.approx(1.6)
    assert d.per_class["BUY_HOLD"].n_censored == 0
    assert d.per_class["BUY_HOLD"].median == 3.0


def test_durations_group_split_does_not_merge_equal_neighbours() -> None:
    # одинаковое значение через границу группы — это две отдельные серии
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


# ------------------------------------------------------------------ частота переключений


def test_switch_rates_golden() -> None:
    # факт    [0,0,1,1,0,0,-1,-1,-1,0]: переключения на 2, 4, 6, 9 -> 4
    # прогноз [0,1,1,1,1,0,0,-1,-1,-1]: переключения на 1, 5, 7 -> 3
    y_true = np.array([0, 0, 1, 1, 0, 0, -1, -1, -1, 0])
    y_pred = np.array([0, 1, 1, 1, 1, 0, 0, -1, -1, -1])
    r = switch_rates(y_true, y_pred)
    assert (r.true.n_switches, r.pred.n_switches, r.n_bars) == (4, 3, 10)
    assert r.true.per_1000_bars == pytest.approx(400.0)
    assert r.pred.per_1000_bars == pytest.approx(300.0)
    # 1-мин бары: 1440/день -> 4 / (10/1440) = 576 ; 3 -> 432
    assert r.true.per_day == pytest.approx(576.0)
    assert r.pred.per_day == pytest.approx(432.0)
    # 5-мин бары: 288/день -> 4 / (10/288) = 115.2 ; 3 -> 86.4
    r5 = switch_rates(y_true, y_pred, minutes_per_bar=5)
    assert r5.true.per_day == pytest.approx(115.2)
    assert r5.pred.per_day == pytest.approx(86.4)
    assert r5.true.per_1000_bars == pytest.approx(400.0)


def test_switch_rates_group_boundary_is_not_a_switch() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 0, -1, -1, -1, 0])
    y_pred = np.array([0, 1, 1, 1, 1, 0, 0, -1, -1, -1])
    groups = np.array(["A"] * 5 + ["B"] * 5)
    r = switch_rates(y_true, y_pred, groups)
    # факт: на границе 0->0 переключения и так нет -> по-прежнему 4 (2, 4 | 6, 9)
    assert r.true.n_switches == 4
    # прогноз: переход 1->0 на индексе 5 через границу групп -> остаются 1 и 7
    assert r.pred.n_switches == 2
    assert r.pred.per_1000_bars == pytest.approx(200.0)


def test_switch_rates_empty_and_constant() -> None:
    r = switch_rates(np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    assert r.true.per_1000_bars is None
    assert r.pred.per_day is None
    c = switch_rates(np.array([1, 1, 1]), np.array([0, 0, 0]))
    assert c.true.n_switches == 0
    assert c.true.per_day == 0.0


# ------------------------------------------------------------------ ложные переключения


def test_false_switch_exact_match_tol0() -> None:
    f = false_switches(seq(30, [(10, 1)]), seq(30, [(10, 1)]), tol=0)
    assert (f.n_pred_switches, f.n_false, f.false_share) == (1, 0, 0.0)


def test_false_switch_within_and_outside_tol() -> None:
    y_true = seq(30, [(10, 1)])
    y_pred = seq(30, [(12, 1)])
    assert false_switches(y_true, y_pred, tol=2).n_false == 0  # |12-10| = 2 <= 2
    assert false_switches(y_true, y_pred, tol=1).n_false == 1  # 2 > 1
    assert false_switches(seq(30, [(11, 1)]), y_true, tol=0).n_false == 1  # |10-11| = 1 > 0
    # симметрично: прогноз раньше факта на 2 бара
    assert false_switches(y_true, seq(30, [(8, 1)]), tol=2).n_false == 0


def test_false_switch_wrong_destination() -> None:
    f = false_switches(seq(30, [(10, 1)]), seq(30, [(10, -1)]), tol=5)
    assert f.n_false == 1
    assert f.false_share == 1.0
    assert f.per_destination["SELL_HOLD"].n_false == 1
    assert f.per_destination["BUY_HOLD"].n_pred_switches == 0
    assert f.per_destination["BUY_HOLD"].false_share is None


def test_false_switch_two_preds_compete_for_one_true() -> None:
    # факт: одно переключение 0->1 на 10.
    # прогноз: 9 (->1), 10 (->0), 11 (->1); tol=1.
    # 9 (->1): факт 10 на расст. 1 -> совпал. 10 (->0): нет факта ->0 -> ложный.
    # 11 (->1): факт 10 уже занят -> ложный. Итого 3 прогноза, 2 ложных.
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
    # факт: 8 (->1), 9 (->0), 10 (->1); прогноз: 9 (->1), 10 (->0), 11 (->1); tol=1.
    # прогноз 9 (->1): кандидаты 8 и 10 оба на расст. 1 -> берём более ранний (8).
    # прогноз 10 (->0): факт 9 (d=1). прогноз 11 (->1): факт 10 (d=1) свободен -> совпал.
    # Если бы при ничьей выбрали 10, прогноз 11 остался бы без пары -> ложный. Ждём 0 ложных.
    y_true = seq(30, [(8, 1), (9, 0), (10, 1)])
    y_pred = seq(30, [(9, 1), (10, 0), (11, 1)])
    f = false_switches(y_true, y_pred, tol=1)
    assert (f.n_pred_switches, f.n_false) == (3, 0)


def test_false_switch_prefers_smallest_distance() -> None:
    # факт: 10 (->1), 12 (->0), 14 (->1); прогноз: 13 (->1), 15 (->0), 16 (->1).
    y_true = seq(40, [(10, 1), (12, 0), (14, 1)])
    y_pred = seq(40, [(13, 1), (15, 0), (16, 1)])
    f = false_switches(y_true, y_pred, tol=4)
    # прогноз 13 (->1): факт 10 (d=3), 14 (d=1) -> 14. прогноз 15 (->0): факт 12 (d=3) ок.
    # прогноз 16 (->1): факт 10 (d=6) вне tol, 14 занят -> ложный. Итого 1 ложный.
    assert (f.n_pred_switches, f.n_false) == (3, 1)


def test_false_switch_group_boundary_blocks_match() -> None:
    # группы A=0..9, B=10..19; факт на 12 (B); прогноз на 9 (A); tol=5 (d=3).
    y_true = np.array([0] * 12 + [1] * 8)
    y_pred = np.array([0] * 9 + [1] * 11)
    groups = np.array(["A"] * 10 + ["B"] * 10)
    assert false_switches(y_true, y_pred, tol=5).n_false == 0
    f = false_switches(y_true, y_pred, tol=5, groups=groups)
    # по группам: прогноз = {9} (индекс 10 — старт группы, не переключение) -> ложный
    assert (f.n_pred_switches, f.n_false) == (1, 1)
    # 1 ложное на 20 баров: 50/1000; 1/(20/1440)=72/день; для 5-мин баров: 1/(20/288)=14.4
    assert f.false_per_1000_bars == pytest.approx(50.0)
    assert f.false_per_day == pytest.approx(72.0)
    f5 = false_switches(y_true, y_pred, tol=5, groups=groups, minutes_per_bar=5)
    assert f5.false_per_day == pytest.approx(14.4)


def test_false_switch_no_pred_switches() -> None:
    f = false_switches(seq(10, [(5, 1)]), np.zeros(10, dtype=np.int64), tol=3)
    assert f.n_pred_switches == 0
    assert f.false_share is None
    assert f.false_per_day == 0.0


# ------------------------------------------------------------------ задержка входа (H=3, tol=2)
# окно для истинного входа i — [i-2, i+6]


def test_delay_early_and_late_and_window_edges() -> None:
    y_true = seq(30, [(10, 1)])
    early = onset_delay(y_true, seq(30, [(9, 1)]), tol=2, horizon=3)
    assert early.per_class["BUY_HOLD"].delays == (-1,)
    late = onset_delay(y_true, seq(30, [(14, 1)]), tol=2, horizon=3)
    assert late.per_class["BUY_HOLD"].delays == (4,)
    # границы включительно: 8 (= i-2) и 16 (= i+2H) совпадают; 7 и 17 — нет
    assert onset_delay(y_true, seq(30, [(8, 1)]), tol=2, horizon=3).overall.delays == (-2,)
    assert onset_delay(y_true, seq(30, [(16, 1)]), tol=2, horizon=3).overall.delays == (6,)
    for j in (7, 17):
        r = onset_delay(y_true, seq(30, [(j, 1)]), tol=2, horizon=3)
        assert r.overall.n_missed == 1
        assert r.overall.delays == ()


def test_delay_missed_and_stats() -> None:
    # 100 баров; истинные входы BUY на 10, 30, 50, 70 (длительность по 10 баров).
    # прогноз BUY на 9 (d=-1), 33 (+3), 54 (+4), 78 (+8 > 6 -> вход 70 пропущен).
    y_true = seq(100, [(10, 1), (20, 0), (30, 1), (40, 0), (50, 1), (60, 0), (70, 1)])
    y_pred = seq(100, [(9, 1), (12, 0), (33, 1), (36, 0), (54, 1), (57, 0), (78, 1), (80, 0)])
    r = onset_delay(y_true, y_pred, tol=2, horizon=3, minutes_per_bar=5)
    b = r.per_class["BUY_HOLD"]
    assert b.n_onsets == 4
    assert b.n_missed == 1
    assert b.missed_share == 0.25
    assert b.delays == (-1, 3, 4)
    # отсорт. [-1, 3, 4]: медиана 3, p90 = 3 + 0.8*(4-3) = 3.8, среднее 2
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
    y_pred = seq(60, [(12, -1)])  # задержка SELL 2; вход BUY на 30 пропущен
    r = onset_delay(y_true, y_pred, tol=2, horizon=3)
    assert r.per_class["SELL_HOLD"].delays == (2,)
    assert (r.per_class["BUY_HOLD"].n_onsets, r.per_class["BUY_HOLD"].n_missed) == (1, 1)
    assert (r.overall.n_onsets, r.overall.n_missed) == (2, 1)
    assert r.overall.median == 2.0
    assert r.overall.missed_share == 0.5


def test_delay_state_must_match() -> None:
    # прогноз входа SELL рядом с истинным входом BUY не должен совпадать
    r = onset_delay(seq(30, [(10, 1)]), seq(30, [(10, -1)]), tol=2, horizon=3)
    assert r.per_class["BUY_HOLD"].n_missed == 1
    assert r.per_class["SELL_HOLD"].n_onsets == 0


def test_delay_one_to_one_single_pred_onset() -> None:
    # истинные входы BUY на 10 и 12 (факт: 10->1, 11->0, 12->1); один прогноз на 11.
    # факт 10: окно [8,16] -> прогноз 11 (d=+1). факт 12: [10,18] -> 11 занят -> пропуск.
    y_true = seq(30, [(10, 1), (11, 0), (12, 1)])
    y_pred = seq(30, [(11, 1)])
    r = onset_delay(y_true, y_pred, tol=2, horizon=3)
    b = r.per_class["BUY_HOLD"]
    assert (b.n_onsets, b.n_missed, b.delays) == (2, 1, (1,))


def test_delay_one_to_one_two_pred_onsets() -> None:
    # прогнозы на 11 и 13 (11->1, 12->0, 13->1): факт 10 -> 11 (+1); факт 12 -> 13 (+1)
    y_true = seq(30, [(10, 1), (11, 0), (12, 1)])
    y_pred = seq(30, [(11, 1), (12, 0), (13, 1)])
    b = onset_delay(y_true, y_pred, tol=2, horizon=3).per_class["BUY_HOLD"]
    assert (b.n_onsets, b.n_missed, b.delays) == (2, 0, (1, 1))


def test_delay_earliest_unmatched_is_taken() -> None:
    # факт на 10, окно [8, 16]; прогнозы на 15 и 9 (9 раньше) -> берём 9 (d=-1)
    y_pred = seq(40, [(9, 1), (11, 0), (15, 1), (17, 0)])
    b = onset_delay(seq(40, [(10, 1)]), y_pred, tol=2, horizon=3).per_class["BUY_HOLD"]
    assert b.delays == (-1,)
    # прогнозы на 8 (d=-2) и 10 (d=0): побеждает самый ранний (8), а не ближайший (10)
    y_pred2 = seq(40, [(8, 1), (9, 0), (10, 1), (12, 0)])
    b2 = onset_delay(seq(40, [(10, 1)]), y_pred2, tol=2, horizon=3).per_class["BUY_HOLD"]
    assert b2.delays == (-2,)


def test_delay_group_start_is_censored() -> None:
    # группы A=0..9, B=10..19; факт равен 1 с индекса 10 (начало группы B)
    y_true = np.array([0] * 10 + [1] * 10)
    y_pred = np.array([0] * 10 + [1] * 10)
    groups = np.array(["A"] * 10 + ["B"] * 10)
    assert onset_delay(y_true, y_pred, tol=2, horizon=3).overall.n_onsets == 1
    g = onset_delay(y_true, y_pred, tol=2, horizon=3, groups=groups)
    assert g.overall.n_onsets == 0
    assert g.overall.missed_share is None


def test_delay_ongoing_pred_run_does_not_count() -> None:
    # прогноз в BUY с бара 0 (входа нет); истинный вход на 10 -> пропуск
    y_true = seq(30, [(10, 1)])
    y_pred = np.ones(30, dtype=np.int64)
    b = onset_delay(y_true, y_pred, tol=2, horizon=3).per_class["BUY_HOLD"]
    assert (b.n_onsets, b.n_missed, b.delays) == (1, 1, ())


def test_delay_window_clipped_by_group_end() -> None:
    # группы A=0..14, B=15..29. факт на 13 (окно [11, 19], после обрезки [11, 14]).
    # прогноз входа на 16 (0 на 15, 1 с 16) лежит уже в группе B.
    y_true = np.array([0] * 13 + [1] * 2 + [0] * 15)
    y_pred = np.array([0] * 16 + [1] * 14)
    groups = np.array(["A"] * 15 + ["B"] * 15)
    free = onset_delay(y_true, y_pred, tol=2, horizon=3).per_class["BUY_HOLD"]
    assert free.delays == (3,)
    clipped = onset_delay(y_true, y_pred, tol=2, horizon=3, groups=groups).per_class["BUY_HOLD"]
    assert (clipped.n_onsets, clipped.n_missed) == (1, 1)


def test_delay_window_clipped_by_group_start() -> None:
    # группы A=0..9, B=10..29. факт в B на 12 (окно [10, 18]); при tol=5:
    # без обрезки [7, 18] захватило бы прогноз на 9 (в A); с обрезкой до [10, 18] — нет.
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


# ------------------------------------------------------------------ валидация / сериализация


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
