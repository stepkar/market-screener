"""Обучение модели направления на train с ранней остановкой на val: единая точка чтения обоих.

``train_direction`` принимает объединённую матрицу (``dataset.py``), разбиение (``data/splits.py``)
и спецификацию модели. Читаются ТОЛЬКО ``split.parts['train']`` и ``split.parts['val']``; маска
test вообще не трогается. Маски обязаны соответствовать переданной матрице: метки времени и
``label_available_ts`` строк под каждой маской сверяются с календарём разбиения, а матрица с другим
порядком строк относительно таблицы примеров, по которой строилось разбиение, вызывает
``LeakageError``. Сразу после этой проверки матрица обрезается до прореженного train и val; всё
дальнейшее (веса классов, скейлер, деревья, ранняя остановка, метрики) не видит никаких других
строк, так что test не может повлиять ни на модель, ни на её хеш, ни на метрики.

* ``train_stride`` прореживает train по абсолютной минутной сетке (``stride_mask``); val не
  прореживается никогда. Веса классов вычисляются внутри ``fit`` по прореженным меткам train.
* Выборка val используется ровно для одного решения — выбора числа деревьев (ранняя остановка).
  Калибровка и подбор порогов постпроцессинга должны обучаться на части val, не использованной
  этой остановкой.
* Метрики на val — обычный ``sklearn.metrics``, поточечно (без учёта переключений и задержек):
  log-loss и macro-F1 по argmax. Для моделей с ранней остановкой эти числа ОПТИМИСТИЧНЫ: val
  выбирал число деревьев (``metrics['val']['used_for_early_stopping'] == True``), поэтому на них
  нельзя опираться как на несмещённую оценку для калибровки или подбора порогов.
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
"""Модели, которые умеет обучать ``train_direction``; ``SkDirection`` — только research."""


def _early_stops(model: DirectionModel) -> bool:
    """Использовала ли ``model`` выборку val для выбора числа деревьев."""
    if isinstance(model, SkDirection):
        return model.early_stops
    return not isinstance(model, LogRegDirection)


@dataclass(frozen=True, eq=False)
class TrainResult:
    """Обученная модель, её хеш и метрики на train/val (JSON-совместимые)."""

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
        from ms_trend.research.xgb import XgbDirection  # noqa: PLC0415  # доп. пакет research

        return XgbDirection(spec.params, names)
    if spec.kind == "catboost":
        from ms_trend.research.cat import CatDirection  # noqa: PLC0415  # доп. пакет research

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
    """Проверить, что строки матрицы под масками train и val лежат в границах разбиения.

    Маски строились под конкретный порядок строк таблицы примеров. Матрица с теми же строками в
    другом порядке имеет ту же длину, но под масками окажутся чужие строки (например, строки test
    под маской train). Поэтому метки времени и ``label_available_ts`` проверяются по календарю
    разбиения точно так же, как ``select_interval`` строил маски: train строго до ``train_end`` с
    известной к этому моменту меткой; val начинается после ``train_end + embargo``, заканчивается
    до ``val_end`` и имеет известную к тому моменту метку. Маска test не проверяется.
    """
    cut, margin = split.boundaries, split.purge_margin_ms
    ts, available = matrix.timestamps, matrix.available_ts
    # Сравнение ``available <= end - margin``: ``available + margin`` может переполнить int64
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
    """Индексы строк train и val; часть ``test`` не читается никогда."""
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
    """Обучить модель из ``spec`` на прореженном train с ранней остановкой на val; без test.

    ``train_stride`` переопределяет ``spec.train_stride``. ``metrics`` содержит ``val``
    (``log_loss``, ``macro_f1``, ``n``), ``train`` (``n_before_stride``, ``n_after_stride``,
    ``class_counts``, ``class_weights``), ``best_iteration`` (число оставленных деревьев; ``None``
    для логистической регрессии) и ``train_stride``.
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
