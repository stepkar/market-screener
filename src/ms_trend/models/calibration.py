"""Probability calibration for the direction models: temperature scaling or isotonic, JSON only.

A calibrator maps the ``(n, 3)`` probabilities of a model (columns in ``CLASSES`` order) to
calibrated probabilities of the same shape. Three methods exist:

* ``identity`` - the input, as float64. The default of an artifact without calibration.
* ``temperature`` (default) - ``softmax(log(p) / T)``. ``T`` is one number, found by a
  deterministic golden-section search on the (convex) log-loss; ``T = 1`` is a candidate, so the
  log-loss on the fitting rows is never worse than the identity. A positive ``T`` is a monotone
  map of the log-probabilities: the order of the classes, hence the argmax, is kept (in the float
  tie case the lowest class code wins, as everywhere else).
* ``isotonic`` - one monotone curve per class (equal-count bins, pool-adjacent-violators,
  linear interpolation between the knots), then the rows are renormalised. Per-class curves differ,
  so the argmax CAN change; ``CalibrationReport.argmax_changed_share`` says how often.

Nothing is stored but numbers: ``to_json`` gives plain floats, which round-trip exactly through
``json`` (shortest ``repr``), and ``load_calibrator`` is strict about keys, types and ranges.
Every operation is element-wise or a fixed-order sum over the three classes, so the result
for a row does not depend on the other rows of the batch.

Calibrate on rows the model did not stop on. For LightGBM the val part has chosen the number of
trees, so the caller (``models/tuning.py``) fits on its own slice of val; this module only
fits what it is given and never looks at a split.

Class weights: a model fitted with balanced class weights over-predicts the rare classes on the
natural distribution of val. Temperature cannot move class priors, so on such a model it may
change the log-loss little; ``CalibrationReport.note`` says so when the mean predicted share of
a class is far from its label share.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from ms_trend.core.errors import ArtifactError, DataValidationError
from ms_trend.core.types import DirectionState

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt
    from pydantic import JsonValue

Method = Literal["identity", "temperature", "isotonic"]
METHODS: Final[tuple[str, ...]] = ("identity", "temperature", "isotonic")
CLASS_CODES: Final[tuple[int, ...]] = tuple(int(c) for c in sorted(DirectionState))
N_CLASSES: Final = len(CLASS_CODES)
PROB_FLOOR: Final = 1e-12
MIN_TEMPERATURE: Final = 0.05
MAX_TEMPERATURE: Final = 20.0
MIN_FIT_ROWS: Final = 50
DEFAULT_BINS: Final = 100
_SEARCH_ITERATIONS: Final = 120
_GOLDEN: Final = (math.sqrt(5.0) - 1.0) / 2.0
_PRIOR_SHIFT_NOTE: Final = 0.05
MIN_GAIN: Final = 1e-9
"""Smallest log-loss gain that counts as an improvement (below it the identity is kept)."""
_IDENTITY_KEYS: Final = frozenset({"method"})
_TEMPERATURE_KEYS: Final = frozenset({"method", "temperature"})
_ISOTONIC_KEYS: Final = frozenset({"method", "classes", "x", "y"})


def _as_proba(proba: object) -> npt.NDArray[np.float64]:
    array = np.asarray(proba, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != N_CLASSES:  # noqa: PLR2004
        msg = f"probabilities must have shape (n, {N_CLASSES}), got {array.shape}"
        raise DataValidationError(msg)
    if not np.isfinite(array).all() or (array < 0.0).any():
        msg = "probabilities must be finite and non-negative"
        raise DataValidationError(msg)
    if array.shape[0] and not (_row_sum(array) > 0.0).all():
        msg = "every probability row must have a positive sum"
        raise DataValidationError(msg)
    return array


def _row_sum(a: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Sum over the three class columns in a fixed order (independent of the batch size)."""
    return a[:, 0] + a[:, 1] + a[:, 2]


def _normalised(a: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return a / _row_sum(a)[:, None]


def _softmax(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    shifted = z - np.max(z, axis=1, keepdims=True)
    return _normalised(np.exp(shifted))


def log_loss_of(proba: npt.NDArray[np.float64], y: npt.NDArray[np.int8]) -> float:
    """Mean negative log-likelihood of the labels ``y`` (codes) under normalised ``proba``."""
    p = _normalised(np.clip(_as_proba(proba), PROB_FLOOR, 1.0))
    index = np.asarray(y, dtype=np.int64) - CLASS_CODES[0]
    if (
        index.shape != (p.shape[0],)
        or index.min(initial=0) < 0
        or index.max(initial=0) >= N_CLASSES
    ):
        msg = f"labels must be {p.shape[0]} codes in {CLASS_CODES}"
        raise DataValidationError(msg)
    return float(-np.log(p[np.arange(p.shape[0]), index]).mean())


class Calibrator(ABC):
    """A fitted probability map; ``apply`` is a pure function of its input."""

    method: Method

    @abstractmethod
    def apply(self, proba: object) -> npt.NDArray[np.float64]:
        """Calibrated float64 probabilities of shape ``(n, 3)``.

        Rows sum to 1 for ``temperature`` and ``isotonic``; ``identity`` returns its input as is
        (a float32 model output sums to 1 only within ~1e-7).
        """

    @abstractmethod
    def to_json(self) -> dict[str, JsonValue]:
        """The calibrator as ``calibrator.json`` content."""


@dataclass(frozen=True)
class IdentityCalibrator(Calibrator):
    """No calibration: the probabilities as float64, unchanged (not renormalised)."""

    method: Method = "identity"

    def apply(self, proba: object) -> npt.NDArray[np.float64]:
        return _as_proba(proba)

    def to_json(self) -> dict[str, JsonValue]:
        return {"method": "identity"}


@dataclass(frozen=True)
class TemperatureCalibrator(Calibrator):
    """``softmax(log(max(p, floor)) / T)``; ``T > 1`` softens, ``T < 1`` sharpens."""

    temperature: float
    method: Method = "temperature"

    def __post_init__(self) -> None:
        t = self.temperature
        if isinstance(t, bool) or not isinstance(t, float) or not math.isfinite(t):
            msg = f"temperature must be a finite float, got {t!r}"
            raise DataValidationError(msg)
        if not MIN_TEMPERATURE <= t <= MAX_TEMPERATURE:
            msg = f"temperature must be in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}], got {t!r}"
            raise DataValidationError(msg)

    def apply(self, proba: object) -> npt.NDArray[np.float64]:
        logits = np.log(np.clip(_as_proba(proba), PROB_FLOOR, 1.0))
        return _softmax(logits / self.temperature)

    def to_json(self) -> dict[str, JsonValue]:
        return {"method": "temperature", "temperature": self.temperature}


@dataclass(frozen=True)
class IsotonicCalibrator(Calibrator):
    """Per-class monotone curves ``x[c] -> y[c]`` (linear between knots), rows renormalised."""

    x: tuple[tuple[float, ...], ...]
    y: tuple[tuple[float, ...], ...]
    method: Method = "isotonic"

    def __post_init__(self) -> None:
        if len(self.x) != N_CLASSES or len(self.y) != N_CLASSES:
            msg = f"isotonic calibrator needs {N_CLASSES} curves"
            raise DataValidationError(msg)
        for xs, ys in zip(self.x, self.y, strict=True):
            if not xs or len(xs) != len(ys):
                msg = "each isotonic curve needs equally many x and y knots (at least one)"
                raise DataValidationError(msg)
            a, b = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                msg = "isotonic knots must be finite"
                raise DataValidationError(msg)
            if (np.diff(a) <= 0.0).any() or a[0] < 0.0 or a[-1] > 1.0:
                msg = "isotonic x knots must be strictly increasing inside [0, 1]"
                raise DataValidationError(msg)
            if (np.diff(b) < 0.0).any() or b[0] < 0.0 or b[-1] > 1.0:
                msg = "isotonic y knots must be non-decreasing inside [0, 1]"
                raise DataValidationError(msg)

    def apply(self, proba: object) -> npt.NDArray[np.float64]:
        p = _as_proba(proba)
        out = np.empty_like(p)
        for c in range(N_CLASSES):
            out[:, c] = np.interp(p[:, c], self.x[c], self.y[c])
        return _normalised(np.clip(out, PROB_FLOOR, 1.0))

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "method": "isotonic",
            "classes": list(CLASS_CODES),
            "x": [list(xs) for xs in self.x],
            "y": [list(ys) for ys in self.y],
        }


@dataclass(frozen=True)
class CalibrationReport:
    """What a fit did on its own rows (``log_loss_*``) and whether it helped."""

    method: str
    n: int
    log_loss_before: float
    log_loss_after: float
    improved: bool
    argmax_changed_share: float
    mean_proba: tuple[float, ...]
    label_share: tuple[float, ...]
    note: str

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "method": self.method,
            "n": self.n,
            "log_loss_before": self.log_loss_before,
            "log_loss_after": self.log_loss_after,
            "improved": self.improved,
            "argmax_changed_share": self.argmax_changed_share,
            "mean_proba": list(self.mean_proba),
            "label_share": list(self.label_share),
            "note": self.note,
        }


def _nll_of_beta(
    logits: npt.NDArray[np.float64], index: npt.NDArray[np.int64], beta: float
) -> float:
    z = logits * beta
    top = z.max(axis=1, keepdims=True)
    lse = top[:, 0] + np.log(np.exp(z - top).sum(axis=1))
    return float((lse - z[np.arange(z.shape[0]), index]).mean())


def _fit_temperature(proba: npt.NDArray[np.float64], index: npt.NDArray[np.int64]) -> float:
    """Golden-section minimum of the convex log-loss in ``beta = 1 / T``; ``T = 1`` if no better."""
    logits = np.log(np.clip(proba, PROB_FLOOR, 1.0))
    lo, hi = 1.0 / MAX_TEMPERATURE, 1.0 / MIN_TEMPERATURE
    a, b = lo, hi
    c = b - _GOLDEN * (b - a)
    d = a + _GOLDEN * (b - a)
    fc, fd = _nll_of_beta(logits, index, c), _nll_of_beta(logits, index, d)
    for _ in range(_SEARCH_ITERATIONS):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN * (b - a)
            fc = _nll_of_beta(logits, index, c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN * (b - a)
            fd = _nll_of_beta(logits, index, d)
    beta = (a + b) / 2.0
    if _nll_of_beta(logits, index, beta) < _nll_of_beta(logits, index, 1.0) - MIN_GAIN:
        return float(min(max(1.0 / beta, MIN_TEMPERATURE), MAX_TEMPERATURE))
    return 1.0


def _pool_adjacent_violators(
    values: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Non-decreasing least-squares fit (pool adjacent violators), one value per input."""
    level: list[float] = []
    weight: list[float] = []
    count: list[int] = []
    for value, w in zip(values.tolist(), weights.tolist(), strict=True):
        level.append(value)
        weight.append(w)
        count.append(1)
        while len(level) > 1 and level[-2] > level[-1]:
            total = weight[-2] + weight[-1]
            level[-2] = (level[-2] * weight[-2] + level[-1] * weight[-1]) / total
            weight[-2] = total
            count[-2] += count[-1]
            del level[-1], weight[-1], count[-1]
    return np.repeat(np.asarray(level, dtype=np.float64), count)


def _isotonic_curve(
    p: npt.NDArray[np.float64], hit: npt.NDArray[np.float64], n_bins: int
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    order = np.argsort(p, kind="stable")
    xs_parts, ys_parts, w_parts = [], [], []
    for chunk in np.array_split(order, min(n_bins, order.size)):
        xs_parts.append(float(p[chunk].mean()))
        ys_parts.append(float(hit[chunk].mean()))
        w_parts.append(float(chunk.size))
    xs = np.asarray(xs_parts)
    ys = np.asarray(ys_parts)
    ws = np.asarray(w_parts)
    unique, inverse = np.unique(xs, return_inverse=True)
    if unique.size != xs.size:
        weight = np.bincount(inverse, weights=ws)
        ys = np.bincount(inverse, weights=ys * ws) / weight
        xs, ws = unique, weight
    fitted = _pool_adjacent_violators(ys, ws)
    return tuple(float(v) for v in xs), tuple(float(min(max(v, 0.0), 1.0)) for v in fitted)


def _fit_isotonic(
    proba: npt.NDArray[np.float64], index: npt.NDArray[np.int64], n_bins: int
) -> IsotonicCalibrator:
    xs, ys = [], []
    for c in range(N_CLASSES):
        x, y = _isotonic_curve(proba[:, c], (index == c).astype(np.float64), n_bins)
        xs.append(x)
        ys.append(y)
    return IsotonicCalibrator(x=tuple(xs), y=tuple(ys))


def _note(
    method: str,
    before: float,
    after: float,
    mean: npt.NDArray[np.float64],
    share: npt.NDArray[np.float64],
) -> str:
    if after < before - MIN_GAIN:
        return ""
    shift = float(np.abs(mean - share).max())
    reason = (
        "the model already is calibrated on these rows"
        if shift < _PRIOR_SHIFT_NOTE
        else (
            "the mean predicted class shares differ from the label shares by up to "
            f"{shift:.3f} (class-weighted training moves the priors); {method} scaling cannot "
            "change class priors"
        )
    )
    return f"log-loss not improved ({before:.6f} -> {after:.6f}): {reason}"


def fit_calibrator(
    proba: object,
    y: object,
    method: str = "temperature",
    *,
    n_bins: int = DEFAULT_BINS,
) -> tuple[Calibrator, CalibrationReport]:
    """Fit a calibrator of ``method`` on ``proba`` (``(n, 3)``) and the labels ``y`` (codes).

    The fit is deterministic. ``identity`` returns the identity (and its report). If the fitted
    calibrator does not lower the log-loss on these rows it is replaced by the identity (a
    calibrator must not make its own fitting rows worse), and ``CalibrationReport.note`` says why.
    """
    if method not in METHODS:
        msg = f"unknown calibration method {method!r}; supported: {list(METHODS)}"
        raise DataValidationError(msg)
    p = _as_proba(proba)
    labels = np.asarray(y)
    if labels.ndim != 1 or labels.shape[0] != p.shape[0] or labels.dtype.kind not in "iu":
        msg = f"y must be {p.shape[0]} integer codes, got shape {labels.shape} of {labels.dtype}"
        raise DataValidationError(msg)
    if not np.isin(labels, CLASS_CODES).all():
        msg = f"labels must be in {CLASS_CODES}"
        raise DataValidationError(msg)
    if p.shape[0] < MIN_FIT_ROWS:
        msg = f"calibration needs at least {MIN_FIT_ROWS} rows, got {p.shape[0]}"
        raise DataValidationError(msg)
    if n_bins < 2:  # noqa: PLR2004
        msg = "n_bins must be >= 2"
        raise DataValidationError(msg)
    index = labels.astype(np.int64) - CLASS_CODES[0]
    p = _normalised(p)
    fitted: Calibrator
    if method == "identity":
        fitted = IdentityCalibrator()
    elif method == "temperature":
        fitted = TemperatureCalibrator(_fit_temperature(p, index))
    else:
        fitted = _fit_isotonic(p, index, n_bins)
    before = log_loss_of(p, labels)
    after = log_loss_of(fitted.apply(p), labels)
    mean = p.mean(axis=0)
    share = np.bincount(index, minlength=N_CLASSES) / index.size
    note = _note(method, before, after, mean, share) if method != "identity" else ""
    improved = after < before - MIN_GAIN
    if method != "identity" and not improved:
        fitted, after = IdentityCalibrator(), before
    changed = float((np.argmax(fitted.apply(p), axis=1) != np.argmax(p, axis=1)).mean())
    report = CalibrationReport(
        method=fitted.method,
        n=int(p.shape[0]),
        log_loss_before=before,
        log_loss_after=after,
        improved=improved,
        argmax_changed_share=changed,
        mean_proba=tuple(float(v) for v in mean),
        label_share=tuple(float(v) for v in share),
        note=note,
    )
    return fitted, report


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"calibrator {name} must be a number, got {value!r}"
        raise ArtifactError(msg)
    number = float(value)
    if not math.isfinite(number):
        msg = f"calibrator {name} must be finite"
        raise ArtifactError(msg)
    return number


def _curves(value: object, name: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, list) or len(value) != N_CLASSES:
        msg = f"calibrator {name} must hold {N_CLASSES} lists of numbers"
        raise ArtifactError(msg)
    curves = []
    for curve in value:
        if not isinstance(curve, list) or not curve:
            msg = f"calibrator {name} must hold {N_CLASSES} non-empty lists of numbers"
            raise ArtifactError(msg)
        curves.append(tuple(_number(v, name) for v in curve))
    return tuple(curves)


def load_calibrator(document: Mapping[str, object]) -> Calibrator:
    """Rebuild a calibrator from ``calibrator.json``; anything off is an ``ArtifactError``."""
    if not isinstance(document, dict):
        msg = "calibrator.json must be a JSON object"
        raise ArtifactError(msg)
    method = document.get("method")
    keys = set(document)
    try:
        if method == "identity" and keys == _IDENTITY_KEYS:
            return IdentityCalibrator()
        if method == "temperature" and keys == _TEMPERATURE_KEYS:
            return TemperatureCalibrator(_number(document["temperature"], "temperature"))
        if method == "isotonic" and keys == _ISOTONIC_KEYS:
            if document["classes"] != list(CLASS_CODES):
                msg = f"calibrator classes must be {list(CLASS_CODES)}"
                raise ArtifactError(msg)
            return IsotonicCalibrator(x=_curves(document["x"], "x"), y=_curves(document["y"], "y"))
    except DataValidationError as exc:
        msg = f"calibrator.json: {exc}"
        raise ArtifactError(msg) from exc
    msg = f"calibrator.json: unknown method {method!r} or unexpected keys {sorted(keys)}"
    raise ArtifactError(msg)
