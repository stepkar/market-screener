"""Эталонные тесты калибровки, доли воздержаний и прохода по порогам (расчёт вручную)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ms_trend.evaluation.direction_metrics import (
    abstention_share,
    classification_report,
    reliability,
    threshold_sweep,
)

Y_TRUE = np.array([-1, -1, -1, 0, 0, 0, 0, 1, 1, 1])
PROBA = np.array(
    [
        [0.5, 0.3, 0.2],
        [0.8, 0.1, 0.1],
        [0.2, 0.5, 0.3],
        [0.1, 0.8, 0.1],
        [0.25, 0.5, 0.25],
        [0.0, 1.0, 0.0],
        [0.1, 0.4, 0.5],
        [0.1, 0.1, 0.8],
        [0.0, 0.5, 0.5],
        [0.5, 0.25, 0.25],
    ]
)
# argmax (ничья -> меньший код): -1 -1 0 0 0 0 1 1 0 -1
# уверенность:                   .5 .8 .5 .8 .5 1. .5 .8 .5 .5
# верно:                          +  +  -  +  +  +  -  +  -  -
ARGMAX = np.array([-1, -1, 0, 0, 0, 0, 1, 1, 0, -1])


def test_reliability_bins_and_ece() -> None:
    r = reliability(Y_TRUE, PROBA, n_bins=10)
    assert r.n_bins == 10
    counts = [b.count for b in r.bins]
    # conf .5 -> бин 5 (6 строк), conf .8 -> бин 8 (3 строки), conf 1.0 -> последний бин 9 (1)
    assert counts == [0, 0, 0, 0, 0, 6, 0, 0, 3, 1]
    b5, b8, b9 = r.bins[5], r.bins[8], r.bins[9]
    assert b5.mean_confidence == pytest.approx(0.5)
    assert b5.accuracy == pytest.approx(2 / 6)
    assert b8.mean_confidence == pytest.approx(0.8)
    assert b8.accuracy == 1.0
    assert (b9.mean_confidence, b9.accuracy) == (1.0, 1.0)
    assert r.bins[0].mean_confidence is None
    assert r.bins[0].accuracy is None
    assert r.bins[3].lower == pytest.approx(0.3)
    assert r.bins[3].upper == pytest.approx(0.4)
    # ECE = .6*|1/3-.5| + .3*|1-.8| + .1*0 = .1 + .06
    assert r.ece == pytest.approx(0.16)


def test_reliability_other_bin_count() -> None:
    # 2 бина: [0, .5) и [.5, 1]; все 10 строк (conf >= .5) в бине 1: accuracy = 6/10 = .6
    # средняя уверенность = (6*.5 + 3*.8 + 1.0) / 10 = 0.64 -> ECE = |.6 - .64| = .04
    r = reliability(Y_TRUE, PROBA, n_bins=2)
    assert [b.count for b in r.bins] == [0, 10]
    assert r.bins[1].accuracy == pytest.approx(0.6)
    assert r.bins[1].mean_confidence == pytest.approx(0.64)
    assert r.ece == pytest.approx(0.04)


def test_reliability_tie_goes_to_lower_code_and_validation() -> None:
    # [0.5, 0, 0.5]: ничья argmax -> -1; факт -1 -> верно, conf .5 попадает в бин 1 из 2
    r = reliability(np.array([-1]), np.array([[0.5, 0.0, 0.5]]), n_bins=2)
    assert r.bins[1].accuracy == 1.0
    with pytest.raises(ValueError, match="n_bins"):
        reliability(Y_TRUE, PROBA, n_bins=0)
    with pytest.raises(ValueError, match="empty"):
        reliability(np.array([], dtype=np.int64), np.zeros((0, 3)))
    json.dumps(reliability(Y_TRUE, PROBA).to_dict(), allow_nan=False)


def test_abstention_share() -> None:
    assert abstention_share(np.array([True, False, False, True, False])) == pytest.approx(0.4)
    assert abstention_share(np.zeros(4, dtype=bool)) == 0.0
    with pytest.raises(ValueError, match="boolean"):
        abstention_share(np.array([1, 0, 1]))
    with pytest.raises(ValueError, match="boolean"):
        abstention_share(np.zeros((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="empty"):
        abstention_share(np.array([], dtype=bool))


def test_threshold_sweep_tau_zero_equals_argmax_metrics() -> None:
    # прогноз = argmax. Матрица: факт -1 [2,1,0]; факт 0 [0,3,1]; факт 1 [1,1,1].
    # F1: -1: 2/3; 0: P=3/5, R=3/4 -> 2/3; 1: P=1/2, R=1/3 -> 2/5. macro = 26/45
    # balanced accuracy = (2/3 + 3/4 + 1/3) / 3 = 7/12
    p = threshold_sweep(Y_TRUE, PROBA, [0.0])[0]
    assert p.abstain_share == 0.0
    assert p.coverage == 1.0
    assert p.macro_f1 == pytest.approx(26 / 45)
    assert p.balanced_accuracy == pytest.approx(7 / 12)
    ref = classification_report(Y_TRUE, ARGMAX)
    assert p.macro_f1 == pytest.approx(ref.macro_f1)
    assert p.balanced_accuracy == pytest.approx(ref.balanced_accuracy)


def test_threshold_sweep_mid_threshold() -> None:
    # tau=.6: conf<.6 (6 строк с conf .5) -> NEUTRAL. прогноз = [0,-1,0,0,0,0,0,1,0,0]
    # матрица: -1: [1,2,0]; 0: [0,4,0]; 1: [0,2,1]. суммы столбцов: 1, 8, 1.
    # F1: -1: P=1, R=1/3 -> .5; 0: P=.5, R=1 -> 2/3; 1: P=1, R=1/3 -> .5. macro=5/9; bal=5/9
    p = threshold_sweep(Y_TRUE, PROBA, [0.6])[0]
    assert p.abstain_share == pytest.approx(0.6)
    assert p.coverage == pytest.approx(0.4)
    assert p.macro_f1 == pytest.approx(5 / 9)
    assert p.balanced_accuracy == pytest.approx(5 / 9)


def test_threshold_sweep_above_one_abstains_everything() -> None:
    # все NEUTRAL: класс 0: P=.4, R=1 -> F1=4/7; остальные 0 -> macro=4/21; balanced=1/3
    p = threshold_sweep(Y_TRUE, PROBA, [1.01])[0]
    assert p.abstain_share == 1.0
    assert p.coverage == 0.0
    assert p.macro_f1 == pytest.approx(4 / 21)
    assert p.balanced_accuracy == pytest.approx(1 / 3)


def test_threshold_equal_to_confidence_is_not_abstained() -> None:
    # правило conf < tau: при tau=.5 строки с conf ровно .5 не отсеиваются
    p = threshold_sweep(Y_TRUE, PROBA, [0.5])[0]
    assert p.abstain_share == 0.0


def test_threshold_sweep_order_and_validation() -> None:
    pts = threshold_sweep(Y_TRUE, PROBA, [0.0, 0.6, 1.01])
    assert [q.threshold for q in pts] == [0.0, 0.6, 1.01]
    json.dumps([q.to_dict() for q in pts], allow_nan=False)
    with pytest.raises(ValueError, match="empty"):
        threshold_sweep(np.array([], dtype=np.int64), np.zeros((0, 3)), [0.5])
    with pytest.raises(ValueError, match="shape"):
        threshold_sweep(Y_TRUE, PROBA[:5], [0.5])


def test_reliability_bin_edges_are_float_safe() -> None:
    # 0.58 * 100 = 57.99999999999999 (floor дал бы бин 57), но 0.58 — нижняя граница бина 58
    r = reliability(np.array([-1]), np.array([[0.58, 0.42, 0.0]]), n_bins=100)
    assert r.bins[58].count == 1
    assert r.bins[57].count == 0
    # точная граница 0.5 при 10 бинах -> бин 5; уверенность 1.0 -> последний (замкнутый) бин
    r10 = reliability(np.array([-1, 0]), np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]]))
    assert [b.count for b in r10.bins][5] == 1
    assert [b.count for b in r10.bins][9] == 1
