"""Деревянные модели scikit-learn для зоопарка моделей: только для research, не для прода.

``SkDirection`` оборачивает ``HistGradientBoostingClassifier`` (``kind=hgb``) или
``ExtraTreesClassifier`` (``kind=extra_trees``) под тот же контракт ``Model``, что и продакшен-
модели, чтобы зоопарк обучал и оценивал всех кандидатов по единому пути. У scikit-learn нет
безопасного версионируемого формата сохранения, поэтому сериализация ОТСУТСТВУЕТ: ``save`` и
``load`` бросают ``ArtifactError``, а формат артефакта для них не заведён. ``model_sha256`` — это
отпечаток предсказаний модели на фиксированной случайной проверочной матрице (лучшая доступная
проверка детерминизма без байтов модели).

* **Веса классов** ``n / (K * n_c)`` по меткам, переданным в ``fit``, взвешивают строки при
  обучении и при подсчёте функции потерь для ранней остановки, как в LightGBM.
* **Ранняя остановка** (только hgb): модель обучается на ``n_estimators`` итерациях без встроенного
  (случайного, внутри train) разбиения scikit-learn, на каждом шаге считается взвешенный log-loss
  на ``eval_set``, после чего модель переобучается с лучшим числом итераций. У ``extra_trees``
  ранней остановки нет, ``eval_set`` игнорируется.
* Потоки: ``num_threads`` ограничивает пулы OpenMP/BLAS вокруг ``fit`` и ``predict_proba``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, Self

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ms_trend.core.errors import ArtifactError, ConfigError, DataValidationError
from ms_trend.core.types import Task
from ms_trend.models.dataset import (
    CLASSES,
    balanced_class_weights,
    check_feature_names,
    check_features,
    check_labels,
    check_sample_weight,
    class_index,
    row_weights,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

    import numpy.typing as npt
    from pydantic import JsonValue

KINDS: Final = ("hgb", "extra_trees")
_N_CLASSES: Final = len(CLASSES)
_PROBE_SEED: Final = 20_261_216
_PROBE_ROWS: Final = 256
_LOG_FLOOR: Final = 1e-15
_TUNABLE: Final[Mapping[str, frozenset[str]]] = {
    "hgb": frozenset(
        {"learning_rate", "max_leaf_nodes", "max_depth", "min_samples_leaf", "l2_regularization"}
    ),
    "extra_trees": frozenset({"max_depth", "min_samples_leaf", "max_features"}),
}
_COMMON: Final = frozenset({"n_estimators", "seed", "num_threads"})


class _Estimator(Protocol):
    """Часть интерфейса классификатора scikit-learn, используемая этим модулем."""

    def fit(self, x: object, y: object, sample_weight: object = None) -> Self: ...

    def predict_proba(self, x: object) -> npt.NDArray[np.float64]: ...

    def staged_predict_proba(self, x: object) -> Iterator[npt.NDArray[np.float64]]: ...


@dataclass(frozen=True)
class _Params:
    kind: str
    sk: dict[str, JsonValue]
    n_estimators: int
    seed: int
    num_threads: int


def _int_param(params: Mapping[str, JsonValue], key: str, *, minimum: int, default: int) -> int:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        msg = f"param {key!r} must be an integer >= {minimum}, got {value!r}"
        raise ConfigError(msg)
    return value


def _resolve_params(kind: str, params: Mapping[str, JsonValue]) -> _Params:
    if kind not in KINDS:
        msg = f"unknown scikit-learn learner {kind!r}; supported: {list(KINDS)}"
        raise ConfigError(msg)
    allowed = _TUNABLE[kind] | _COMMON
    unknown = sorted(set(params) - allowed)
    if unknown:
        msg = f"unsupported {kind} params {unknown}; supported: {sorted(allowed)}"
        raise ConfigError(msg)
    if "seed" not in params or "num_threads" not in params:
        msg = f"{kind} params need 'seed' and 'num_threads'"
        raise ConfigError(msg)
    tunable = {k: v for k, v in params.items() if k in _TUNABLE[kind]}
    return _Params(
        kind,
        dict(sorted(tunable.items())),
        _int_param(params, "n_estimators", minimum=1, default=100),
        _int_param(params, "seed", minimum=0, default=0),
        _int_param(params, "num_threads", minimum=1, default=1),
    )


def _weighted_log_loss(
    proba: npt.NDArray[np.float64], y_index: npt.NDArray[np.int32], weight: npt.NDArray[np.float64]
) -> float:
    picked = np.clip(proba[np.arange(y_index.size), y_index], _LOG_FLOOR, 1.0)
    return float(-(weight * np.log(picked)).sum() / weight.sum())


class SkDirection:
    """HistGradientBoosting / ExtraTrees по ``(-1, 0, 1)``; без сериализации."""

    def __init__(
        self, kind: str, params: Mapping[str, JsonValue], feature_names: Sequence[str]
    ) -> None:
        self._params = _resolve_params(kind, params)
        self._names = check_feature_names(feature_names)
        self._estimator: _Estimator | None = None
        self.best_iteration_: int = 0
        self.class_weights_: dict[int, float] = {}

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
    def early_stops(self) -> bool:
        """Использует ли ``fit`` выборку ``eval_set`` для подбора числа итераций."""
        return self._params.kind == "hgb"

    def _new(self, n_iterations: int) -> _Estimator:
        p = self._params
        if p.kind == "hgb":
            hgb: _Estimator = HistGradientBoostingClassifier(
                max_iter=n_iterations, early_stopping=False, random_state=p.seed, **p.sk
            )
            return hgb
        trees: _Estimator = ExtraTreesClassifier(
            n_estimators=n_iterations, random_state=p.seed, n_jobs=p.num_threads, **p.sk
        )
        return trees

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803  # соглашение sklearn
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Обучить на ``(X, y)``; для ``hgb`` выборка ``eval_set`` подбирает число итераций."""
        x = check_features(X, len(self._names), name="X", error=DataValidationError)
        labels = check_labels(y, len(x))
        weights = balanced_class_weights(labels)
        row_weight = row_weights(labels, weights, check_sample_weight(sample_weight, len(x)))
        target = class_index(labels)
        iterations = self._params.n_estimators
        with threadpool_limits(limits=self._params.num_threads):
            if self._params.kind == "hgb" and eval_set is not None:
                x_val = check_features(
                    eval_set[0], len(self._names), name="eval X", error=DataValidationError
                )
                y_val = check_labels(eval_set[1], len(x_val))
                if len(x_val) == 0:
                    msg = "eval_set is empty"
                    raise DataValidationError(msg)
                full = self._new(iterations).fit(x, target, sample_weight=row_weight)
                val_target, val_weight = class_index(y_val), row_weights(y_val, weights)
                losses = [
                    _weighted_log_loss(stage.astype(np.float64), val_target, val_weight)
                    for stage in full.staged_predict_proba(x_val)
                ]
                iterations = int(np.argmin(losses)) + 1
                del full
            self._estimator = self._new(iterations).fit(x, target, sample_weight=row_weight)
        self.best_iteration_ = iterations
        self.class_weights_ = weights
        return self

    def _fitted(self) -> _Estimator:
        if self._estimator is None:
            msg = "the model is not fitted"
            raise RuntimeError(msg)
        return self._estimator

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:  # noqa: N803  # соглашение sklearn
        """Вероятности классов ``(n, 3)`` float32; ``X`` — конечный float32 ``(n, F)``."""
        estimator = self._fitted()
        x = check_features(X, len(self._names), name="X", error=ValueError)
        if x.shape[0] == 0:
            return np.empty((0, _N_CLASSES), dtype=np.float32)
        with threadpool_limits(limits=self._params.num_threads):
            raw = np.asarray(estimator.predict_proba(x))
        return np.ascontiguousarray(raw.reshape(-1, _N_CLASSES), dtype=np.float32)

    def model_sha256(self) -> str:
        """SHA-256 предсказаний на фиксированной случайной проверочной матрице (байтов нет)."""
        rng = np.random.default_rng(_PROBE_SEED)
        probe = rng.standard_normal((_PROBE_ROWS, len(self._names))).astype(np.float32)
        return hashlib.sha256(self.predict_proba(probe).tobytes()).hexdigest()

    def params_summary(self) -> dict[str, JsonValue]:
        """JSON-совместимое описание модели."""
        summary: dict[str, JsonValue] = {
            "kind": self._params.kind,
            "n_features": len(self._names),
            "best_iteration": self.best_iteration_,
            "n_estimators": self._params.n_estimators,
            "params": dict(self._params.sk),
        }
        if self.class_weights_:
            weights: dict[str, JsonValue] = {str(c): w for c, w in self.class_weights_.items()}
            summary["class_weights"] = weights
        return summary

    def save(self, path: Path) -> None:
        """Всегда запрещено: у моделей scikit-learn здесь нет безопасного формата."""
        msg = f"{self._params.kind} is a research-only learner: it has no safe model format"
        raise ArtifactError(msg)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Всегда запрещено: у моделей scikit-learn здесь нет безопасного формата."""
        msg = f"cannot load a model from {path}: scikit-learn learners have no safe model format"
        raise ArtifactError(msg)
