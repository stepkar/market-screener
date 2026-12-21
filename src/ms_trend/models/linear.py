"""Мультиномиальная логистическая регрессия для направления: скейлер внутри, только JSON.

* **Скейлер.** ``fit`` стандартизует фичи по среднему и генеральному std переданных строк (train
  после прореживания; столбец с ``std == 0`` получает масштаб 1). Среднее и масштаб хранятся внутри
  модели, поэтому данные val/test на них не влияют.
* **Обучение** — мультиномиальная ``LogisticRegression`` из scikit-learn (``lbfgs``). Строки
  взвешиваются через ``balanced_class_weights`` по переданным меткам. ``eval_set`` принимается для
  совместимости с интерфейсом ``Model`` и игнорируется: ранней остановки здесь нет.
* **Инференс** — чистый numpy по сохранённым float64-весам (скейлер, коэффициенты, softmax), один и
  тот же код до и после сохранения/загрузки. Каждая выходная строка зависит только от своей входной
  (сумма по фичам идёт в фиксированном порядке), поэтому результат не зависит от размера батча.
* **Сохранение** — канонический JSON (``model.logreg.json``): сортировка ключей, точная запись
  float с round-trip, поэтому ``to_bytes`` и ``from_bytes`` точны. ``from_bytes`` строго проверяет
  формат, ключи, формы, конечность и классы; любое отклонение — ``ArtifactError``.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Self

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from ms_trend.core.errors import ArtifactError, ConfigError, DataValidationError
from ms_trend.core.types import Task
from ms_trend.models.artifact import MODEL_FILES
from ms_trend.models.dataset import (
    CLASSES,
    balanced_class_weights,
    check_feature_names,
    check_features,
    check_labels,
    check_sample_weight,
    row_weights,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import numpy.typing as npt
    from pydantic import JsonValue

LOGREG_FORMAT: Final = "logreg-json"
LOGREG_MODEL_FILE: Final = MODEL_FILES[LOGREG_FORMAT]
DEFAULT_C: Final = 1.0
DEFAULT_MAX_ITER: Final = 200
DEFAULT_TOL: Final = 1e-4
_N_CLASSES: Final = len(CLASSES)
_FORMAT_VERSION: Final = 1
_CHUNK: Final = 65_536
_ALLOWED: Final = frozenset({"C", "max_iter", "seed", "tol"})
_DOCUMENT_KEYS: Final = frozenset(
    {
        "format",
        "version",
        "classes",
        "feature_names",
        "mean",
        "scale",
        "coef",
        "intercept",
        "params",
    }
)


@dataclass(frozen=True)
class _Params:
    c: float
    max_iter: int
    tol: float
    seed: int

    def as_json(self) -> dict[str, JsonValue]:
        return {"C": self.c, "max_iter": self.max_iter, "seed": self.seed, "tol": self.tol}


@dataclass(frozen=True, eq=False)
class _Weights:
    """Обученные параметры: скейлер ``(F,)``, коэффициенты ``(3, F)``, свободные члены ``(3,)``."""

    mean: npt.NDArray[np.float64]
    scale: npt.NDArray[np.float64]
    coef: npt.NDArray[np.float64]
    intercept: npt.NDArray[np.float64]


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _int_param(params: Mapping[str, JsonValue], key: str, default: int | None, minimum: int) -> int:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        msg = f"logistic regression param {key!r} must be an integer >= {minimum}, got {value!r}"
        raise ConfigError(msg)
    return value


def _positive_param(params: Mapping[str, JsonValue], key: str, default: float) -> float:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"logistic regression param {key!r} must be a positive number, got {value!r}"
        raise ConfigError(msg)
    if not math.isfinite(value) or value <= 0.0:
        msg = f"logistic regression param {key!r} must be a positive number, got {value!r}"
        raise ConfigError(msg)
    return float(value)


def _resolve_params(params: Mapping[str, JsonValue]) -> _Params:
    unknown = sorted(set(params) - _ALLOWED)
    if unknown:
        msg = f"unsupported logistic regression params {unknown}; supported: {sorted(_ALLOWED)}"
        raise ConfigError(msg)
    return _Params(
        c=_positive_param(params, "C", DEFAULT_C),
        max_iter=_int_param(params, "max_iter", DEFAULT_MAX_ITER, 1),
        tol=_positive_param(params, "tol", DEFAULT_TOL),
        seed=_int_param(params, "seed", None, 0),
    )


def _moments(x: npt.NDArray[np.float32]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Среднее и генеральное std по столбцам в float64 чанками; при ``std == 0`` масштаб равен 1."""
    n = x.shape[0]
    total = np.zeros(x.shape[1], dtype=np.float64)
    for start in range(0, n, _CHUNK):
        total += x[start : start + _CHUNK].sum(axis=0, dtype=np.float64)
    mean = total / n
    squares = np.zeros(x.shape[1], dtype=np.float64)
    for start in range(0, n, _CHUNK):
        centred = x[start : start + _CHUNK].astype(np.float64) - mean
        squares += (centred * centred).sum(axis=0)
    scale = np.sqrt(squares / n)
    scale[scale == 0.0] = 1.0
    return mean, scale


def _standardise(
    x: npt.NDArray[np.float32], mean: npt.NDArray[np.float64], scale: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """``(x - mean) / scale`` в float64 — единая формула для обучения и инференса."""
    z = x.astype(np.float64)
    z -= mean
    z /= scale
    return z


def _probabilities(z: npt.NDArray[np.float64], w: _Weights) -> npt.NDArray[np.float64]:
    """Softmax от ``intercept + z @ coef.T``; суммирование по фичам идёт по порядку индексов."""
    logits = np.tile(w.intercept, (z.shape[0], 1))
    for j in range(z.shape[1]):
        logits += z[:, j : j + 1] * w.coef[:, j]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    total = exp[:, 0]
    for k in range(1, _N_CLASSES):
        total = total + exp[:, k]
    return np.asarray(exp / total[:, None])


def _vector(value: object, length: int, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length or not all(map(_is_number, value)):
        msg = f"{LOGREG_MODEL_FILE}: {name} must be {length} numbers"
        raise ArtifactError(msg)
    try:
        return [float(v) for v in value]
    except OverflowError as exc:
        msg = f"{LOGREG_MODEL_FILE}: {name} holds a number out of range"
        raise ArtifactError(msg) from exc


class LogRegDirection:
    """Мультиномиальная логистическая регрессия по ``(-1, 0, 1)``; реализует ``Model``."""

    def __init__(self, params: Mapping[str, JsonValue], feature_names: Sequence[str]) -> None:
        self._params = _resolve_params(params)
        self._names = check_feature_names(feature_names)
        self._weights: _Weights | None = None
        self.class_weights_: dict[int, float] = {}
        self.n_iter_: int | None = None
        self.converged_: bool | None = None

    @property
    def task(self) -> Task:
        """Задача, которую решает модель."""
        return Task.DIRECTION_STATE

    @property
    def classes_(self) -> tuple[int, ...]:
        """Коды классов в порядке столбцов ``predict_proba``."""
        return CLASSES

    @property
    def feature_names_(self) -> tuple[str, ...]:
        """Имена фич в порядке столбцов ``X``."""
        return self._names

    @property
    def scaler_(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """``(mean, scale)`` обученного скейлера (копии)."""
        weights = self._fitted()
        return weights.mean.copy(), weights.scale.copy()

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803  # соглашение sklearn
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Обучить скейлер и регрессию на ``(X, y)``; ``eval_set`` игнорируется."""
        x = check_features(X, len(self._names), name="X", error=DataValidationError)
        labels = check_labels(y, len(x))
        weights = balanced_class_weights(labels)
        row_weight = row_weights(labels, weights, check_sample_weight(sample_weight, len(x)))
        mean, scale = _moments(x)
        classifier = LogisticRegression(
            C=self._params.c,
            max_iter=self._params.max_iter,
            tol=self._params.tol,
            solver="lbfgs",
            random_state=self._params.seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            classifier.fit(_standardise(x, mean, scale), labels, sample_weight=row_weight)
        coef = np.asarray(classifier.coef_, dtype=np.float64)
        intercept = np.asarray(classifier.intercept_, dtype=np.float64)
        if tuple(int(c) for c in classifier.classes_) != CLASSES or not (
            np.isfinite(coef).all() and np.isfinite(intercept).all()
        ):
            msg = "logistic regression did not produce finite coefficients for every class"
            raise DataValidationError(msg)
        self._weights = _Weights(mean, scale, coef, intercept)
        self.class_weights_ = weights
        self.n_iter_ = int(np.max(classifier.n_iter_))
        self.converged_ = self.n_iter_ < self._params.max_iter
        return self

    def _fitted(self) -> _Weights:
        if self._weights is None:
            msg = "the model is not fitted"
            raise RuntimeError(msg)
        return self._weights

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:  # noqa: N803  # соглашение sklearn
        """Вероятности классов ``(n, 3)`` float32; ``X`` — конечный float32 ``(n, F)``."""
        weights = self._fitted()
        x = check_features(X, len(self._names), name="X", error=ValueError)
        proba = np.empty((x.shape[0], _N_CLASSES), dtype=np.float32)
        for start in range(0, x.shape[0], _CHUNK):
            chunk = _standardise(x[start : start + _CHUNK], weights.mean, weights.scale)
            proba[start : start + _CHUNK] = _probabilities(chunk, weights)
        return proba

    def to_bytes(self) -> bytes:
        """Канонический JSON модели: сортировка ключей, точные float, перевод строки в конце."""
        weights = self._fitted()
        document: dict[str, object] = {
            "format": LOGREG_FORMAT,
            "version": _FORMAT_VERSION,
            "classes": list(CLASSES),
            "feature_names": list(self._names),
            "mean": weights.mean.tolist(),
            "scale": weights.scale.tolist(),
            "coef": weights.coef.tolist(),
            "intercept": weights.intercept.tolist(),
            "params": self._params.as_json(),
        }
        text = json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        return f"{text}\n".encode()

    def model_sha256(self) -> str:
        """SHA-256 от ``to_bytes()``: хеш модели."""
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def params_summary(self) -> dict[str, JsonValue]:
        """JSON-совместимое описание модели для манифеста."""
        summary: dict[str, JsonValue] = {
            "kind": "logreg",
            "n_features": len(self._names),
            **self._params.as_json(),
        }
        if self.n_iter_ is not None:
            summary["n_iter"] = self.n_iter_
            summary["converged"] = self.converged_
        if self.class_weights_:
            class_weights: dict[str, JsonValue] = {
                str(c): w for c, w in self.class_weights_.items()
            }
            summary["class_weights"] = class_weights
        return summary

    def save(self, path: Path) -> None:
        """Записать ``model.logreg.json`` в каталог ``path`` (создаётся при отсутствии)."""
        data = self.to_bytes()
        path.mkdir(parents=True, exist_ok=True)
        (path / LOGREG_MODEL_FILE).write_bytes(data)

    @classmethod
    def from_bytes(cls, data: bytes, feature_names: Sequence[str] | None = None) -> Self:
        """Разобрать JSON из ``to_bytes``; ``feature_names`` (если заданы) должны совпасть."""
        try:
            raw: object = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError) as exc:  # глубокая вложенность даёт RecursionError
            msg = f"{LOGREG_MODEL_FILE}: invalid JSON: {exc}"
            raise ArtifactError(msg) from exc
        if (
            not isinstance(raw, dict)
            or set(raw) != _DOCUMENT_KEYS
            or raw["format"] != LOGREG_FORMAT
            or raw["version"] != _FORMAT_VERSION
            or raw["classes"] != list(CLASSES)
        ):
            msg = f"{LOGREG_MODEL_FILE}: unexpected format, version, classes or keys"
            raise ArtifactError(msg)
        params, names, rows = raw["params"], raw["feature_names"], raw["coef"]
        if (
            not isinstance(params, dict)
            or not isinstance(names, list)
            or not isinstance(rows, list)
            or len(rows) != _N_CLASSES
        ):
            msg = f"{LOGREG_MODEL_FILE}: params, feature_names or coef have the wrong type"
            raise ArtifactError(msg)
        try:
            model = cls(params, names)
        except (ConfigError, DataValidationError) as exc:
            msg = f"{LOGREG_MODEL_FILE}: invalid params or feature names: {exc}"
            raise ArtifactError(msg) from exc
        if feature_names is not None and tuple(feature_names) != model.feature_names_:
            msg = f"{LOGREG_MODEL_FILE}: feature names differ from the expected ones"
            raise ArtifactError(msg)
        width = len(model.feature_names_)
        weights = _Weights(
            mean=np.array(_vector(raw["mean"], width, "mean"), dtype=np.float64),
            scale=np.array(_vector(raw["scale"], width, "scale"), dtype=np.float64),
            coef=np.array([_vector(row, width, "coef") for row in rows], dtype=np.float64),
            intercept=np.array(_vector(raw["intercept"], _N_CLASSES, "intercept"), np.float64),
        )
        arrays = (weights.mean, weights.scale, weights.coef, weights.intercept)
        if not all(np.isfinite(a).all() for a in arrays) or not (weights.scale > 0).all():
            msg = f"{LOGREG_MODEL_FILE}: numbers must be finite and the scale positive"
            raise ArtifactError(msg)
        model._weights = weights
        return model

    @classmethod
    def load(cls, path: Path) -> Self:
        """Прочитать ``model.logreg.json`` из каталога ``path``."""
        try:
            data = (path / LOGREG_MODEL_FILE).read_bytes()
        except OSError as exc:
            msg = f"cannot read {LOGREG_MODEL_FILE} in {path}: {exc}"
            raise ArtifactError(msg) from exc
        return cls.from_bytes(data)
