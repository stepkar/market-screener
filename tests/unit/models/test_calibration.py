"""Calibrators: fit, argmax and normalisation, exact JSON round trip, strict loader, batch."""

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
    TemperatureCalibrator,
    fit_calibrator,
    load_calibrator,
    log_loss_of,
)

Array = np.ndarray[Any, Any]


def _softmax(z: Array) -> Array:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _overconfident(n: int = 4000, seed: int = 0, true_t: float = 2.0) -> tuple[Array, Array]:
    """Probabilities that are too sharp by the factor ``true_t``, and labels from the truth."""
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
    assert calibrator.temperature == pytest.approx(2.0, abs=0.25)  # the model was 2x too sharp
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
    raw = rng.dirichlet([0.2, 0.2, 0.2], size=5000)  # many rows are close to a corner
    raw[:50] = [1.0, 0.0, 0.0]  # exact zeros are floored, not -inf
    raw[50:100] = [0.0, 0.5, 0.5]  # an exact tie stays a tie (lowest code wins)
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
        assert (np.diff(xs) > 0.0).all()  # strictly increasing knots
        assert (np.diff(ys) >= 0.0).all()  # monotone curve
        assert len(xs) <= 100  # equal-count bins bound the JSON


def test_no_improvement_is_reported_with_the_reason_and_the_identity_is_returned() -> None:
    """Constant predictions whose log-loss slope in 1/T is zero, with shifted class priors.

    For constant p the slope at T = 1 vanishes when the share of the top class equals its
    probability; the other two shares may differ. Scaling then cannot help, and the report must
    say that class priors are the reason.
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
    """Constant predictions, skewed labels: the per-class curves flip the top class."""
    n = 400
    proba = np.tile([0.5, 0.3, 0.2], (n, 1))
    y = np.concatenate([np.full(160, -1), np.full(200, 0), np.full(40, 1)]).astype(np.int8)
    calibrator, report = fit_calibrator(proba, y, "isotonic")
    assert isinstance(calibrator, IsotonicCalibrator)
    assert report.improved
    assert report.argmax_changed_share == 1.0  # raw argmax is SELL_HOLD, calibrated is NEUTRAL
    assert np.argmax(calibrator.apply(proba[:1]), axis=1).tolist() == [1]
    temperature, t_report = fit_calibrator(proba, y, "temperature")
    assert t_report.argmax_changed_share == 0.0  # temperature cannot do that
    assert np.argmax(temperature.apply(proba[:1]), axis=1).tolist() == [0]


def test_rows_with_no_mass_are_refused() -> None:
    zero = np.zeros((2, 3))
    for calibrator in (IdentityCalibrator(), TemperatureCalibrator(1.2)):
        with pytest.raises(DataValidationError, match="positive sum"):
            calibrator.apply(zero)
