"""Эталонные тесты метрик классификации; ожидаемые значения выведены вручную в комментариях."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ms_trend.core.config import DirectionStateLabelerConfig
from ms_trend.evaluation.direction_metrics import (
    classification_report,
    default_horizon,
    evaluate_direction,
)

# ручной пример (n=10). Матрица ошибок (строки — факт, столбцы — прогноз; порядок -1, 0, 1):
#   факт -1: [2, 1, 0]   факт 0: [0, 3, 1]   факт 1: [1, 0, 2]
Y_TRUE = np.array([-1, -1, -1, 0, 0, 0, 0, 1, 1, 1])
Y_PRED = np.array([-1, -1, 0, 0, 0, 0, 1, 1, 1, -1])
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


def test_hand_example_all_metrics() -> None:
    m = classification_report(Y_TRUE, Y_PRED, PROBA)
    assert m.n == 10
    assert m.confusion == ((2, 1, 0), (0, 3, 1), (1, 0, 2))
    # precision = recall = F1: -1: 2/3, 0: 3/4, 1: 2/3 (суммы столбцов и строк: 3, 4, 3)
    for name, v in (("SELL_HOLD", 2 / 3), ("NEUTRAL", 0.75), ("BUY_HOLD", 2 / 3)):
        c = m.per_class[name]
        assert c.precision == pytest.approx(v)
        assert c.recall == pytest.approx(v)
        assert c.f1 == pytest.approx(v)
    assert [m.per_class[k].support for k in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD")] == [3, 4, 3]
    assert m.macro_f1 == pytest.approx(25 / 36)  # (2/3 + 3/4 + 2/3) / 3
    assert m.balanced_accuracy == pytest.approx(25 / 36)
    assert m.accuracy == pytest.approx(0.7)  # след 7 / 10
    # MCC: c=7, s=10, сумма p_k*t_k = 9+16+9 = 34 -> (70-34) / sqrt((100-34)(100-34)) = 36/66
    assert m.mcc == pytest.approx(6 / 11)
    expected_norm = ((2 / 3, 1 / 3, 0.0), (0.0, 0.75, 0.25), (1 / 3, 0.0, 2 / 3))
    for got, exp in zip(m.confusion_normalized, expected_norm, strict=True):
        assert got == pytest.approx(exp)
    # log-loss: p(истинного класса) = .5 .8 .2 .8 .5 1 .4 .8 .5 .25
    # -(3 ln .5 + 3 ln .8 + ln .2 + ln .4 + ln .25 + ln 1)/10 = 6.6608951/10
    assert m.log_loss == pytest.approx(0.66608951, abs=1e-7)
    # Brier, суммы по строкам: .38 .06 .98 .06 .375 0 .62 .06 .5 .875 = 3.91 -> 0.391
    assert m.brier == pytest.approx(0.391)


def test_zero_support_and_zero_predicted_class() -> None:
    # факт [0,0,1,1,1,0], прогноз [0,1,1,1,0,0]; класс -1 отсутствует везде.
    # матрица ошибок: -1: [0,0,0]; 0: [0,2,1]; 1: [0,1,2]
    m = classification_report(np.array([0, 0, 1, 1, 1, 0]), np.array([0, 1, 1, 1, 0, 0]))
    assert m.confusion == ((0, 0, 0), (0, 2, 1), (0, 1, 2))
    s = m.per_class["SELL_HOLD"]
    assert (s.precision, s.recall, s.f1, s.support) == (0.0, 0.0, 0.0, 0)
    assert m.per_class["NEUTRAL"].f1 == pytest.approx(2 / 3)
    assert m.per_class["BUY_HOLD"].f1 == pytest.approx(2 / 3)
    assert m.macro_f1 == pytest.approx(4 / 9)  # (0 + 2/3 + 2/3) / 3, пустой класс учитывается
    assert m.balanced_accuracy == pytest.approx(2 / 3)  # только классы с примерами
    # MCC: c=4, s=6, t=p=[0,3,3] -> (24-18)/sqrt((36-18)(36-18)) = 6/18
    assert m.mcc == pytest.approx(1 / 3)
    assert m.confusion_normalized[0] == (0.0, 0.0, 0.0)
    assert m.log_loss is None
    assert m.brier is None


def test_class_predicted_but_never_true() -> None:
    # факт — все 0; прогноз [0,0,1,0]: у класса 1 precision=0 (1 прогноз, 0 верных)
    m = classification_report(np.zeros(4, dtype=np.int64), np.array([0, 0, 1, 0]))
    assert m.per_class["BUY_HOLD"].precision == 0.0
    assert m.per_class["BUY_HOLD"].recall == 0.0
    assert m.per_class["NEUTRAL"].precision == 1.0
    assert m.per_class["NEUTRAL"].recall == 0.75
    assert m.balanced_accuracy == 0.75
    # знаменатель MCC: t=[0,4,0] -> s^2 - сумма t^2 = 0 -> 0.0
    assert m.mcc == 0.0


def test_perfect_predictions() -> None:
    y = np.array([-1, 0, 1, 1, 0, -1])
    onehot = np.eye(3)[y + 1]
    m = classification_report(y, y, onehot)
    assert m.macro_f1 == 1.0
    assert m.mcc == pytest.approx(1.0)
    assert m.brier == 0.0
    assert m.log_loss == pytest.approx(0.0, abs=1e-12)
    assert m.accuracy == 1.0
    assert m.balanced_accuracy == 1.0


def test_log_loss_clips_zero_probability() -> None:
    # p(истинного класса) = 0 обрезается до 1e-15 -> -ln(1e-15) = 15 ln 10
    m = classification_report(np.array([1]), np.array([0]), np.array([[0.0, 1.0, 0.0]]))
    assert m.log_loss == pytest.approx(15 * math.log(10))
    assert m.brier == pytest.approx(2.0)  # 1^2 (промах по классу 1) + 1^2 (лишний класс 0)


def test_validation_errors() -> None:
    y = np.array([0, 1, 0])
    good = np.full((3, 3), 1 / 3)
    with pytest.raises(ValueError, match="length mismatch"):
        classification_report(y, np.array([0, 1]))
    with pytest.raises(ValueError, match="outside"):
        classification_report(np.array([0, 3, 0]), y)
    with pytest.raises(ValueError, match="empty"):
        classification_report(np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    with pytest.raises(ValueError, match="shape"):
        classification_report(y, y, np.full((3, 2), 0.5))
    with pytest.raises(ValueError, match="shape"):
        classification_report(y, y, np.full(3, 1 / 3))
    with pytest.raises(ValueError, match="sum"):
        classification_report(y, y, good * 1.1)
    negative = good.copy()
    negative[0] = [-0.1, 0.6, 0.5]
    with pytest.raises(ValueError, match="non-negative"):
        classification_report(y, y, negative)
    nan_row = good.copy()
    nan_row[0] = [np.nan, 0.5, 0.5]
    with pytest.raises(ValueError, match="finite"):
        classification_report(y, y, nan_row)
    classification_report(y, y, good)  # проверка: корректные вероятности проходят


def test_to_dict_json_safe_and_named_keys() -> None:
    m = classification_report(Y_TRUE, Y_PRED, PROBA)
    d = m.to_dict()
    assert set(d["per_class"]) == {"SELL_HOLD", "NEUTRAL", "BUY_HOLD"}  # type: ignore[call-overload]
    json.dumps(d, allow_nan=False)
    # без вероятностей log_loss/brier равны None и сериализуются в JSON
    d2 = classification_report(Y_TRUE, Y_PRED).to_dict()
    assert d2["log_loss"] is None
    json.dumps(d2, allow_nan=False)


def test_evaluate_direction_composition_and_defaults() -> None:
    n = 60
    y_true = np.zeros(n, dtype=np.int64)
    y_true[10:20] = 1
    y_pred = np.zeros(n, dtype=np.int64)
    y_pred[11:21] = 1
    proba = np.eye(3)[y_pred + 1]
    abstained = np.zeros(n, dtype=bool)
    abstained[:6] = True
    r = evaluate_direction(
        y_true, y_pred, proba=proba, abstained=abstained, horizon=3, minutes_per_bar=5
    )
    assert r.false_switches.tol == 3  # по умолчанию tol равен horizon
    assert r.false_switches.n_false == 0
    assert r.delay.per_class["BUY_HOLD"].delays == (1,)
    assert r.delay.per_class["BUY_HOLD"].median_minutes == 5.0
    assert r.abstention_share == pytest.approx(0.1)
    assert r.reliability is not None
    assert r.reliability.ece == pytest.approx(1 - np.mean(y_true == y_pred))
    assert r.threshold_sweep is not None
    assert r.threshold_sweep[0].threshold == 0.0
    assert r.switches.true.n_switches == 2
    json.dumps(r.to_dict(), allow_nan=False)

    r2 = evaluate_direction(y_true, y_pred, tol=0, horizon=3)
    assert r2.false_switches.tol == 0
    assert r2.false_switches.n_false == 2  # оба прогнозируемых перехода опоздали на 1 бар
    assert r2.reliability is None
    assert r2.abstention_share is None
    assert r2.threshold_sweep is None


def test_evaluate_direction_validation() -> None:
    y = np.array([0, 1, 0])
    with pytest.raises(ValueError, match="abstained"):
        evaluate_direction(y, y, abstained=np.array([True, False]), horizon=3)
    with pytest.raises(ValueError, match="length mismatch"):
        evaluate_direction(y, y[:2], horizon=3)


def test_default_horizon_reads_labeler_config() -> None:
    cfg = DirectionStateLabelerConfig(kind="direction_state", horizon=7)
    assert default_horizon(cfg) == 7
