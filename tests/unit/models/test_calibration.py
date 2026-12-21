"""Калибраторы: обучение, argmax и нормировка, точный JSON roundtrip, строгий загрузчик, батчи."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from ms_trend.core.errors import ArtifactError, DataValidationError
from ms_trend.models.calibration import (
    CLASS_CODES,
    IdentityCalibrator,
    IsotonicCalibrator,
    PriorShiftCalibrator,
    TemperatureCalibrator,
    fit_calibrator,
    fit_output_map,
    load_calibrator,
    log_loss_of,
)

Array = np.ndarray[Any, Any]


def _softmax(z: Array) -> Array:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _overconfident(n: int = 4000, seed: int = 0, true_t: float = 2.0) -> tuple[Array, Array]:
    """Вероятности, заострённые в ``true_t`` раз, и метки из истинного распределения."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=2.0, size=(n, 3))
    truth = _softmax(logits)
    y = np.array([rng.choice(CLASS_CODES, p=row) for row in truth], dtype=np.int8)
    return _softmax(logits * true_t), y


def _round_trip(calibrator: Any) -> Any:
    return load_calibrator(json.loads(json.dumps(calibrator.to_json(), allow_nan=False)))


def test_temperature_recovers_the_known_temperature_and_lowers_the_log_loss() -> None:
    proba, y = _overconfident()
    calibrator, report = fit_calibrator(proba, y, "temperature")
    assert isinstance(calibrator, TemperatureCalibrator)
    assert calibrator.temperature == pytest.approx(2.0, abs=0.25)  # модель была в 2 раза резче
    assert report.improved
    assert report.log_loss_after < report.log_loss_before
    assert report.log_loss_after == pytest.approx(log_loss_of(calibrator.apply(proba), y))
    assert report.note == ""


def test_the_fit_is_deterministic() -> None:
    proba, y = _overconfident()
    first = fit_calibrator(proba, y, "temperature")[0].to_json()
    second = fit_calibrator(proba.copy(), y.copy(), "temperature")[0].to_json()
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    iso_a = fit_calibrator(proba, y, "isotonic")[0].to_json()
    iso_b = fit_calibrator(proba, y, "isotonic")[0].to_json()
    assert iso_a == iso_b


def test_temperature_keeps_the_argmax_the_order_and_the_normalisation() -> None:
    rng = np.random.default_rng(1)
    raw = rng.dirichlet([0.2, 0.2, 0.2], size=5000)  # много строк близко к углам симплекса
    raw[:50] = [1.0, 0.0, 0.0]  # точные нули ограничиваются снизу, без -inf
    raw[50:100] = [0.0, 0.5, 0.5]  # равенство сохраняется (побеждает меньший код)
    for t in (0.2, 0.7, 1.0, 1.6, 9.0):
        out = TemperatureCalibrator(t).apply(raw)
        assert np.isfinite(out).all()
        assert np.allclose(out.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
        assert np.array_equal(np.argmax(out, axis=1), np.argmax(raw, axis=1))
        assert np.array_equal(
            np.argsort(out, axis=1, kind="stable"), np.argsort(raw, axis=1, kind="stable")
        )


def test_temperature_one_is_the_identity_up_to_the_floor() -> None:
    rng = np.random.default_rng(2)
    raw = rng.dirichlet([1.0, 1.0, 1.0], size=500)
    assert np.allclose(TemperatureCalibrator(1.0).apply(raw), raw, rtol=0.0, atol=1e-12)


def test_a_calibrated_model_is_not_made_worse() -> None:
    proba, y = _overconfident(true_t=1.0)
    calibrator, report = fit_calibrator(proba, y, "temperature")
    assert report.log_loss_after <= report.log_loss_before
    assert isinstance(calibrator, TemperatureCalibrator | IdentityCalibrator)


def test_isotonic_never_leaves_its_fitting_rows_worse_and_keeps_the_rows_normalised() -> None:
    proba, y = _overconfident(true_t=3.0)
    calibrator, report = fit_calibrator(proba, y, "isotonic")
    assert isinstance(calibrator, IsotonicCalibrator)
    assert report.log_loss_after < report.log_loss_before
    out = calibrator.apply(proba)
    assert np.allclose(out.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    assert (out > 0.0).all()
    assert 0.0 <= report.argmax_changed_share <= 1.0
    for xs, ys in zip(calibrator.x, calibrator.y, strict=True):
        assert (np.diff(xs) > 0.0).all()  # строго возрастающие узлы
        assert (np.diff(ys) >= 0.0).all()  # монотонная кривая
        assert len(xs) <= 100  # равные по числу бины ограничивают размер JSON


def test_no_improvement_is_reported_with_the_reason_and_the_identity_is_returned() -> None:
    """Константные прогнозы с нулевым наклоном log-loss по 1/T и сдвинутыми априорами классов.

    Для константного p наклон в T = 1 обнуляется, когда доля верхнего класса равна его
    вероятности, а остальные две доли отличаются. Масштабирование здесь не поможет, и отчёт
    должен указать, что причина — в априорах классов.
    """
    n = 600
    proba = np.tile([0.5, 0.25, 0.25], (n, 1))
    y = np.concatenate([np.full(300, -1), np.full(240, 0), np.full(60, 1)]).astype(np.int8)
    calibrator, report = fit_calibrator(proba, y, "temperature")
    assert isinstance(calibrator, IdentityCalibrator)
    assert not report.improved
    assert report.log_loss_after == report.log_loss_before
    assert "not improved" in report.note
    assert "priors" in report.note
    assert report.label_share == pytest.approx((0.5, 0.4, 0.1))
    assert report.mean_proba == pytest.approx((0.5, 0.25, 0.25))


@pytest.mark.parametrize("method", ["identity", "temperature", "isotonic"])
def test_json_round_trip_is_exact_and_apply_is_bit_identical(method: str) -> None:
    proba, y = _overconfident(n=1500, seed=5)
    calibrator, _ = fit_calibrator(proba, y, method)
    text = json.dumps(calibrator.to_json(), sort_keys=True, allow_nan=False)
    again = load_calibrator(json.loads(text))
    assert again == calibrator
    assert json.dumps(again.to_json(), sort_keys=True, allow_nan=False) == text
    assert np.array_equal(again.apply(proba), calibrator.apply(proba))


@pytest.mark.parametrize("method", ["identity", "temperature", "isotonic"])
def test_a_row_does_not_depend_on_its_batch(method: str) -> None:
    proba, y = _overconfident(n=1500, seed=6)
    calibrator, _ = fit_calibrator(proba, y, method)
    batch = calibrator.apply(proba)
    one_by_one = np.vstack([calibrator.apply(proba[i : i + 1]) for i in range(0, 300)])
    assert np.array_equal(batch[:300], one_by_one)
    shuffled = np.random.default_rng(0).permutation(len(proba))
    assert np.array_equal(calibrator.apply(proba[shuffled]), batch[shuffled])


def test_float32_model_output_is_accepted() -> None:
    proba, y = _overconfident(n=500)
    calibrator, _ = fit_calibrator(proba.astype(np.float32), y, "temperature")
    out = calibrator.apply(proba.astype(np.float32))
    assert out.dtype == np.float64
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"method": "platt"},
        {"method": "identity", "extra": 1},
        {"method": "temperature"},
        {"method": "temperature", "temperature": True},
        {"method": "temperature", "temperature": "1.5"},
        {"method": "temperature", "temperature": 0.0},
        {"method": "temperature", "temperature": -1.0},
        {"method": "temperature", "temperature": 1e9},
        {"method": "temperature", "temperature": 1.5, "extra": 1},
        {"method": "isotonic", "classes": [-1, 0, 1], "x": [[0.0, 1.0]] * 3},
        {"method": "isotonic", "classes": [0, 1, 2], "x": [[0.0, 1.0]] * 3, "y": [[0.0, 1.0]] * 3},
        {"method": "isotonic", "classes": [-1, 0, 1], "x": [[0.0, 1.0]] * 2, "y": [[0.0, 1.0]] * 2},
        {"method": "isotonic", "classes": [-1, 0, 1], "x": [[1.0, 0.0]] * 3, "y": [[0.0, 1.0]] * 3},
        {"method": "isotonic", "classes": [-1, 0, 1], "x": [[0.0, 1.0]] * 3, "y": [[1.0, 0.0]] * 3},
        {"method": "isotonic", "classes": [-1, 0, 1], "x": [[0.0, 2.0]] * 3, "y": [[0.0, 1.0]] * 3},
        {"method": "isotonic", "classes": [-1, 0, 1], "x": [[], [], []], "y": [[], [], []]},
    ],
)
def test_the_loader_is_strict(document: dict[str, Any]) -> None:
    with pytest.raises(ArtifactError):
        load_calibrator(document)


def test_not_an_object_is_refused() -> None:
    with pytest.raises(ArtifactError):
        load_calibrator([1, 2, 3])  # type: ignore[arg-type]


def test_a_non_finite_temperature_cannot_be_built() -> None:
    for value in (float("nan"), float("inf")):
        with pytest.raises(DataValidationError):
            TemperatureCalibrator(value)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((5, 2)),
        np.full((5, 3), np.nan),
        np.full((5, 3), -0.1),
        np.zeros(3),
    ],
)
def test_apply_refuses_malformed_probabilities(bad: Array) -> None:
    for calibrator in (IdentityCalibrator(), TemperatureCalibrator(1.5)):
        with pytest.raises(DataValidationError):
            calibrator.apply(bad)


def test_fit_refuses_bad_input() -> None:
    proba, y = _overconfident(n=500)
    with pytest.raises(DataValidationError, match="at least"):
        fit_calibrator(proba[:10], y[:10])
    with pytest.raises(DataValidationError, match="unknown calibration method"):
        fit_calibrator(proba, y, "platt")
    with pytest.raises(DataValidationError, match="labels"):
        fit_calibrator(proba, np.full(500, 7, dtype=np.int8))
    with pytest.raises(DataValidationError, match="integer codes"):
        fit_calibrator(proba, y[:-1])
    with pytest.raises(DataValidationError, match="n_bins"):
        fit_calibrator(proba, y, "isotonic", n_bins=1)


def test_identity_report_and_json() -> None:
    proba, y = _overconfident(n=500)
    calibrator, report = fit_calibrator(proba, y, "identity")
    assert calibrator.to_json() == {"method": "identity"}
    assert report.log_loss_after == report.log_loss_before
    assert not report.improved
    assert report.to_json()["method"] == "identity"
    assert np.array_equal(calibrator.apply(proba), proba)


def test_isotonic_can_change_the_argmax_and_says_so() -> None:
    """Константные прогнозы и перекошенные метки: поклассовые кривые меняют верхний класс."""
    n = 400
    proba = np.tile([0.5, 0.3, 0.2], (n, 1))
    y = np.concatenate([np.full(160, -1), np.full(200, 0), np.full(40, 1)]).astype(np.int8)
    calibrator, report = fit_calibrator(proba, y, "isotonic")
    assert isinstance(calibrator, IsotonicCalibrator)
    assert report.improved
    assert report.argmax_changed_share == 1.0  # сырой argmax — SELL_HOLD, после — NEUTRAL
    assert np.argmax(calibrator.apply(proba[:1]), axis=1).tolist() == [1]
    temperature, t_report = fit_calibrator(proba, y, "temperature")
    assert t_report.argmax_changed_share == 0.0  # температура менять argmax не умеет
    assert np.argmax(temperature.apply(proba[:1]), axis=1).tolist() == [0]


def test_rows_with_no_mass_are_refused() -> None:
    zero = np.zeros((2, 3))
    for calibrator in (IdentityCalibrator(), TemperatureCalibrator(1.2)):
        with pytest.raises(DataValidationError, match="positive sum"):
            calibrator.apply(zero)


def _flattened(n: int = 6000, seed: int = 1) -> tuple[Array, Array]:
    """Скоры сдвинуты к равномерному, как с весами классов; меток NEUTRAL ~70%."""
    rng = np.random.default_rng(seed)
    y = rng.choice(CLASS_CODES, size=n, p=[0.15, 0.7, 0.15]).astype(np.int8)
    logits = rng.normal(scale=0.5, size=(n, 3))
    logits[np.arange(n), y.astype(np.int64) + 1] += 0.8
    return _softmax(logits), y


def test_prior_shift_decides_with_temperature_and_reports_the_output_map() -> None:
    cal = PriorShiftCalibrator(2.0, 1.5, (-0.7, 0.0, -0.4))
    p, _ = _overconfident(n=50)
    assert np.allclose(cal.apply(p), TemperatureCalibrator(2.0).apply(p))
    logits = np.log(p) / 1.5 + np.array([-0.7, 0.0, -0.4])
    assert np.allclose(cal.output(p), _softmax(logits))
    assert np.allclose(cal.output(p).sum(axis=1), 1.0)
    for other in (IdentityCalibrator(), TemperatureCalibrator(2.0)):
        assert np.allclose(other.output(p), p)


def test_prior_shift_round_trip_is_exact() -> None:
    cal = PriorShiftCalibrator(1.3, 4.0, (-1.25, 0.0, 0.5))
    again = _round_trip(cal)
    assert again == cal
    assert again.to_json() == {
        "method": "prior_shift",
        "temperature": 1.3,
        "output_temperature": 4.0,
        "output_bias": [-1.25, 0.0, 0.5],
    }


@pytest.mark.parametrize(
    "bias",
    [(0.0, 0.1, 0.0), (-21.0, 0.0, 0.0), (float("nan"), 0.0, 0.0), (1, 0.0, 0.0)],
)
def test_prior_shift_rejects_bad_bias(bias: Any) -> None:
    with pytest.raises(DataValidationError):
        PriorShiftCalibrator(1.0, 1.0, bias)


@pytest.mark.parametrize(
    "document",
    [
        {"method": "prior_shift", "temperature": 1.0, "output_temperature": 1.0},
        {
            "method": "prior_shift",
            "temperature": 1.0,
            "output_temperature": 1.0,
            "output_bias": [0.0, 0.0],
        },
        {
            "method": "prior_shift",
            "temperature": 1.0,
            "output_temperature": 0.0,
            "output_bias": [0.0, 0.0, 0.0],
        },
        {
            "method": "prior_shift",
            "temperature": 1.0,
            "output_temperature": 1.0,
            "output_bias": [0.0, 1.0, 0.0],
        },
        {
            "method": "prior_shift",
            "temperature": 1.0,
            "output_temperature": 1.0,
            "output_bias": [0.0, 0.0, 0.0],
            "extra": 1,
        },
    ],
)
def test_loader_rejects_bad_prior_shift(document: dict[str, Any]) -> None:
    with pytest.raises(ArtifactError):
        load_calibrator(document)


def test_output_map_moves_mean_probabilities_to_label_shares() -> None:
    p, y = _flattened()
    t_out, bias, report = fit_output_map(p, y)
    assert report.improved
    assert report.log_loss_after < report.log_loss_before
    assert bias[1] == 0.0
    assert (report.output_temperature, report.output_bias) == (t_out, bias)
    share = np.asarray(report.label_share)
    gap_before = np.abs(np.asarray(report.mean_before) - share).max()
    gap_after = np.abs(np.asarray(report.mean_after) - share).max()
    assert gap_after < 0.01 < gap_before
    out = PriorShiftCalibrator(1.0, t_out, bias).output(p)
    assert np.allclose(out.mean(axis=0), report.mean_after)
    assert report.to_json()["n"] == p.shape[0]
    again = fit_output_map(p, y)
    assert again[:2] == (t_out, bias)


def test_output_map_of_calibrated_scores_stays_identity() -> None:
    rng = np.random.default_rng(3)
    truth = _softmax(rng.normal(scale=1.5, size=(4000, 3)))
    y = np.array([rng.choice(CLASS_CODES, p=row) for row in truth], dtype=np.int8)
    t_out, bias, report = fit_output_map(truth, y)
    if not report.improved:
        assert (t_out, bias) == (1.0, (0.0, 0.0, 0.0))
    assert abs(t_out - 1.0) < 0.1
    assert max(abs(b) for b in bias) < 0.1


def test_output_map_validates_inputs() -> None:
    p, y = _flattened(n=100)
    with pytest.raises(DataValidationError):
        fit_output_map(p, y[:-1])
    with pytest.raises(DataValidationError):
        fit_output_map(p, y.astype(np.float64))
    with pytest.raises(DataValidationError):
        fit_output_map(p, np.full(100, 2, dtype=np.int8))
    with pytest.raises(DataValidationError):
        fit_output_map(p[:5], y[:5])
