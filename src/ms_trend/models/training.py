"""Train a direction model on the train part, stop it on val: the one place that reads both.

``train_direction`` takes the joined matrix (``dataset.py``), the split (``data/splits.py``) and
the model spec. It reads ONLY ``split.parts['train']`` and ``split.parts['val']``; the test mask is
never touched. The masks must belong to this matrix: the timestamps and ``label_available_ts`` of
the rows under each mask are held against the calendar of the split, and a matrix whose rows are
in another order than the examples the split was built from is a ``LeakageError``. After that
check the first thing done is to cut the matrix down to the strided train rows and the val rows;
everything later (class weights, scaler, trees, early stopping, metrics) sees no other row, so
test rows cannot influence the model, its hash or its metrics.

* ``train_stride`` thins the train part on the absolute minute grid (``stride_mask``); val is never
  strided. The class weights are computed on the strided train labels inside ``fit``.
* The val part is used for exactly one decision, the number of LightGBM trees (early stopping).
  Calibration and thresholds are S3.3b and must be fitted on a part of val this early stopping
  has not already used up.
* Val metrics are plain ``sklearn.metrics``, point by point (no switching, no delay): log-loss
  and macro-F1 of the argmax class. For a LightGBM model these numbers are OPTIMISTIC: val chose
  the number of trees (``metrics['val']['used_for_early_stopping']`` is ``True``), so S3.3b must
  not take them as the estimate for fitting a calibrator or thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import f1_score, log_loss

from ms_trend.core.errors import ConfigError, DataValidationError, LeakageError
from ms_trend.models.dataset import CLASSES, class_counts, stride_mask
from ms_trend.models.gbm import LgbmDirection
from ms_trend.models.linear import LogRegDirection
from ms_trend.models.sk import KINDS as SK_KINDS
from ms_trend.models.sk import SkDirection

if TYPE_CHECKING:
    import numpy.typing as npt
    from pydantic import JsonValue

    from ms_trend.core.config import ModelSpec
    from ms_trend.data.splits import SplitResult
    from ms_trend.models.dataset import DirectionMatrix
    from ms_trend.research.cat import CatDirection
    from ms_trend.research.xgb import XgbDirection


type DirectionModel = LgbmDirection | LogRegDirection | XgbDirection | CatDirection | SkDirection
"""The learners ``train_direction`` can fit; ``SkDirection`` is research only (no artifact)."""


def _early_stops(model: DirectionModel) -> bool:
    """Whether ``model`` used the val part to choose its number of trees."""
    if isinstance(model, SkDirection):
        return model.early_stops
    return not isinstance(model, LogRegDirection)


@dataclass(frozen=True, eq=False)
class TrainResult:
    """A fitted model, its hash and the train/val metrics (JSON-compatible)."""

    model: DirectionModel
    model_sha256: str
    metrics: dict[str, JsonValue]
    n_train: int
    n_val: int


def _build_model(spec: ModelSpec, names: tuple[str, ...]) -> DirectionModel:
    if spec.kind == "lightgbm":
        return LgbmDirection(spec.params, names)
    if spec.kind == "logreg":
        return LogRegDirection(spec.params, names)
    if spec.kind == "xgboost":
        from ms_trend.research.xgb import XgbDirection  # noqa: PLC0415  # research extra

        return XgbDirection(spec.params, names)
    if spec.kind == "catboost":
        from ms_trend.research.cat import CatDirection  # noqa: PLC0415  # research extra

        return CatDirection(spec.params, names)
    if spec.kind in SK_KINDS:
        return SkDirection(spec.kind, spec.params, names)
    msg = (
        f"unknown model kind {spec.kind!r}; supported: lightgbm, logreg, xgboost, catboost, "
        f"{', '.join(SK_KINDS)}"
    )
    raise ConfigError(msg)


def _check_calendar(
    matrix: DirectionMatrix,
    split: SplitResult,
    train_rows: npt.NDArray[np.intp],
    val_rows: npt.NDArray[np.intp],
) -> None:
    """The matrix rows under the train and val masks must lie where the split put them.

    The masks were built for the example table in its row order. A matrix with the same rows in
    another order has the same length, but carries rows of other parts under the masks (test rows
    under the train mask, say). So the timestamps and ``label_available_ts`` of the rows under
    each mask are held against the calendar of the split, the way ``select_interval`` made the
    masks: train is before ``train_end`` with its labels known by then; val starts ``embargo``
    after ``train_end`` (embargo is counted from the calendar start of val), ends before
    ``val_end`` and has its labels known by then. The test mask is not looked at.
    """
    cut, margin = split.boundaries, split.purge_margin_ms
    ts, available = matrix.timestamps, matrix.available_ts
    # compared as ``available <= end - margin``: ``available + margin`` could wrap around int64
    train_ok = (ts[train_rows] < cut.train_end_ms) & (
        available[train_rows] <= cut.train_end_ms - margin
    )
    val_ok = (
        (ts[val_rows] >= cut.train_end_ms + split.embargo_ms)
        & (ts[val_rows] < cut.val_end_ms)
        & (available[val_rows] <= cut.val_end_ms - margin)
    )
    if not (train_ok.all() and val_ok.all()):
        msg = (
            f"{int((~train_ok).sum())} train and {int((~val_ok).sum())} val rows of the matrix "
            "lie outside the calendar of the split: the matrix is not the example table "
            "(in its order) that the split was built from"
        )
        raise LeakageError(msg)


def _rows(
    matrix: DirectionMatrix, split: SplitResult
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Row positions of the train and val parts; the ``test`` part is never looked at."""
    n_rows = len(matrix)
    train = np.asarray(split.parts["train"].mask, dtype=bool)
    val = np.asarray(split.parts["val"].mask, dtype=bool)
    if train.shape != (n_rows,) or val.shape != (n_rows,):
        msg = f"split masks must cover the {n_rows} rows of the matrix"
        raise DataValidationError(msg)
    if (train & val).any():
        msg = "train and val parts overlap"
        raise LeakageError(msg)
    if not train.any() or not val.any():
        msg = "the train and val parts must both hold examples"
        raise DataValidationError(msg)
    train_rows, val_rows = np.flatnonzero(train), np.flatnonzero(val)
    _check_calendar(matrix, split, train_rows, val_rows)
    return train_rows, val_rows


def _val_metrics(model: DirectionModel, val: DirectionMatrix) -> dict[str, JsonValue]:
    proba = model.predict_proba(val.X)
    predicted = np.asarray(CLASSES)[np.argmax(proba, axis=1)]
    exact = proba.astype(np.float64)
    exact /= exact.sum(axis=1, keepdims=True)
    labels = list(CLASSES)
    return {
        "log_loss": float(log_loss(val.labels, exact, labels=labels)),
        "macro_f1": float(
            f1_score(val.labels, predicted, labels=labels, average="macro", zero_division=0)
        ),
        "n": len(val),
        "used_for_early_stopping": _early_stops(model),
    }


def train_direction(
    matrix: DirectionMatrix,
    split: SplitResult,
    spec: ModelSpec,
    *,
    train_stride: int | None = None,
) -> TrainResult:
    """Fit the model of ``spec`` on train (strided) with early stopping on val; no test access.

    ``train_stride`` overrides ``spec.train_stride``. ``metrics`` holds ``val`` (``log_loss``,
    ``macro_f1``, ``n``), ``train`` (``n_before_stride``, ``n_after_stride``, ``class_counts``,
    ``class_weights``), ``best_iteration`` (trees kept; ``None`` for the logistic regression) and
    ``train_stride``.
    """
    stride = spec.train_stride if train_stride is None else train_stride
    train_rows, val_rows = _rows(matrix, split)
    kept = train_rows[stride_mask(matrix.timestamps[train_rows], stride)]
    train, val = matrix.take(kept), matrix.take(val_rows)
    model = _build_model(spec, train.feature_names)
    model.fit(train.X, train.labels, eval_set=(val.X, val.labels))
    counts = class_counts(train.labels)
    train_metrics: dict[str, JsonValue] = {
        "n_before_stride": len(train_rows),
        "n_after_stride": len(train),
        "class_counts": {str(c): n for c, n in counts.items()},
        "class_weights": {str(c): w for c, w in model.class_weights_.items()},
    }
    metrics: dict[str, JsonValue] = {
        "val": _val_metrics(model, val),
        "train": train_metrics,
        "best_iteration": (None if isinstance(model, LogRegDirection) else model.best_iteration_),
        "trees_sha256": model.trees_sha256() if isinstance(model, LgbmDirection) else None,
        "train_stride": stride,
    }
    return TrainResult(
        model=model,
        model_sha256=model.model_sha256(),
        metrics=metrics,
        n_train=len(train),
        n_val=len(val),
    )
