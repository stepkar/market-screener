"""Модель направления на CatBoost: CPU ``MultiClass`` по классам ``-1/0/1``, детерминированная.

Тот же контракт, что у ``LgbmDirection`` (``gbm.py``), чтобы model zoo сравнивал только алгоритмы:

* **Параметры** берутся из ``ModelSpec.params`` под общими именами (``seed`` -> ``random_seed``,
  ``num_threads`` -> ``thread_count``, ``n_estimators`` -> ``iterations``,
  ``early_stopping_rounds``); неподдерживаемый ключ даёт ``ConfigError``.
  ``loss_function=MultiClass`` и ``task_type=CPU`` зафиксированы.
* **Веса классов** ``n / (K * n_c)`` по меткам из ``fit`` задаются явными весами строк и для train,
  и для eval-пула (без ``auto_class_weights``), как в LightGBM.
* **Ранняя остановка** смотрит только на один eval-пул; ``use_best_model`` оставляет лучшую
  итерацию.
* **Сериализация** — нативный бинарный формат CatBoost (``model.cat.cbm``): данные, не код. После
  обучения модель пересобирается из сохранённых байтов; ``from_bytes`` парсит их через CatBoost и
  проверяет имена признаков, id классов и пробное предсказание. Байты ``cbm`` содержат случайный
  GUID модели и время завершения, поэтому два одинаковых обучения дают разные файлы: из-за этого
  ``model_sha256`` считается только по деревьям (JSON-экспорт CatBoost без ``model_info``) и
  совпадает при повторных обучениях на той же платформе и сборке CatBoost.
* ``predict_proba`` отклоняет нечисловые (``NaN``/``inf``) входы.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self

import numpy as np
from catboost import CatBoostClassifier, CatBoostError, Pool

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
    class_index,
    row_weights,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt
    from pydantic import JsonValue

CAT_FORMAT: Final = "catboost-cbm"
CAT_MODEL_FILE: Final = MODEL_FILES[CAT_FORMAT]
DEFAULT_N_ESTIMATORS: Final = 100
DEFAULT_EARLY_STOPPING_ROUNDS: Final = 50
_N_CLASSES: Final = len(CLASSES)
_FIXED: Final[Mapping[str, JsonValue]] = {"loss_function": "MultiClass", "task_type": "CPU"}
_LOOP_PARAMS: Final = ("n_estimators", "early_stopping_rounds")
_TUNABLE: Final = frozenset(
    {"border_count", "depth", "l2_leaf_reg", "learning_rate", "random_strength", "rsm"}
)
_ALLOWED: Final = frozenset({*_FIXED, *_LOOP_PARAMS, *_TUNABLE, "seed", "num_threads"})


@dataclass(frozen=True)
class _Params:
    cat: dict[str, JsonValue]
    n_estimators: int
    early_stopping_rounds: int
    num_threads: int


def _int_param(
    params: Mapping[str, JsonValue], key: str, *, minimum: int, default: int | None = None
) -> int:
    value = params.get(key, default)
    if value is None:
        msg = f"CatBoost param {key!r} is required"
        raise ConfigError(msg)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        msg = f"CatBoost param {key!r} must be an integer >= {minimum}, got {value!r}"
        raise ConfigError(msg)
    return value


def _resolve_params(params: Mapping[str, JsonValue]) -> _Params:
    unknown = sorted(set(params) - _ALLOWED)
    if unknown:
        msg = f"unsupported CatBoost params {unknown}; supported: {sorted(_ALLOWED)}"
        raise ConfigError(msg)
    for key, required in _FIXED.items():
        if key in params and params[key] != required:
            msg = f"CatBoost param {key}={params[key]!r} is not allowed: {key} must be {required!r}"
            raise ConfigError(msg)
    seed = _int_param(params, "seed", minimum=0)
    threads = _int_param(params, "num_threads", minimum=1)
    n_estimators = _int_param(params, "n_estimators", minimum=1, default=DEFAULT_N_ESTIMATORS)
    rounds = _int_param(
        params, "early_stopping_rounds", minimum=1, default=DEFAULT_EARLY_STOPPING_ROUNDS
    )
    effective = {k: v for k, v in params.items() if k not in {*_LOOP_PARAMS, "seed", "num_threads"}}
    effective.update(_FIXED)
    effective["random_seed"] = seed
    effective["thread_count"] = threads
    return _Params(dict(sorted(effective.items())), n_estimators, rounds, threads)


def _booster_of(data: bytes, names: tuple[str, ...], threads: int) -> CatBoostClassifier:
    """Модель, разобранная CatBoost из ``data`` и проверенная на ожидаемую структуру."""
    model = CatBoostClassifier(thread_count=threads)
    try:
        model.load_model(blob=data)
        found = tuple(model.feature_names_)
        if found != names:
            msg = f"{CAT_MODEL_FILE}: feature names differ from the expected ones"
            raise ArtifactError(msg)
        probe = model.predict_proba(np.zeros((1, len(names)), dtype=np.float32))
    except (CatBoostError, ValueError, TypeError, RecursionError) as exc:
        msg = f"{CAT_MODEL_FILE}: CatBoost cannot parse the model: {exc}"
        raise ArtifactError(msg) from exc
    if (
        [int(c) for c in model.classes_] != list(range(_N_CLASSES))
        or np.asarray(probe).shape != (1, _N_CLASSES)
        or not np.isfinite(probe).all()
    ):
        msg = f"{CAT_MODEL_FILE}: the trees do not match the header"
        raise ArtifactError(msg)
    return model


def _dump(model: CatBoostClassifier) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / CAT_MODEL_FILE
        model.save_model(str(target), format="cbm")
        return target.read_bytes()


def _trees_sha256(model: CatBoostClassifier) -> str:
    """sha256 канонического JSON деревьев, границ и масштаба без ``model_info``."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "model.json"
        model.save_model(str(target), format="json")
        document = json.loads(target.read_text(encoding="utf-8"))
    document.pop("model_info", None)
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CatDirection:
    """Мультиклассовый CatBoost по классам направления ``(-1, 0, 1)``; реализует ``Model``."""

    def __init__(self, params: Mapping[str, JsonValue], feature_names: Sequence[str]) -> None:
        self._params: _Params | None = _resolve_params(params)
        self._names = check_feature_names(feature_names)
        self._threads = self._params.num_threads
        self._model: CatBoostClassifier | None = None
        self._data: bytes | None = None
        self.best_iteration_: int = 0
        self.class_weights_: dict[int, float] = {}

    MODEL_FORMAT: Final = (CAT_FORMAT, CAT_MODEL_FILE, "cat-direction", "catboost")
    """``(model_format, model_file, имя модели по умолчанию, ключ training_env)`` для экспорта."""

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
        """Имена признаков в порядке столбцов ``X``."""
        return self._names

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803  # соглашение sklearn
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Обучить на ``(X, y)``; ранняя остановка видит только ``eval_set``."""
        if self._params is None:
            msg = "a model restored from bytes has no training parameters and cannot be refitted"
            raise ConfigError(msg)
        x = check_features(X, len(self._names), name="X", error=DataValidationError)
        labels = check_labels(y, len(x))
        weights = balanced_class_weights(labels)
        train_pool = Pool(
            x,
            label=class_index(labels),
            weight=row_weights(labels, weights, check_sample_weight(sample_weight, len(x))),
            feature_names=list(self._names),
        )
        kwargs: dict[str, object] = {}
        if eval_set is not None:
            x_val = check_features(
                eval_set[0], len(self._names), name="eval X", error=DataValidationError
            )
            y_val = check_labels(eval_set[1], len(x_val))
            if len(x_val) == 0:
                msg = "eval_set is empty"
                raise DataValidationError(msg)
            kwargs = {
                "eval_set": Pool(
                    x_val,
                    label=class_index(y_val),
                    weight=row_weights(y_val, weights),
                    feature_names=list(self._names),
                ),
                "early_stopping_rounds": self._params.early_stopping_rounds,
                "use_best_model": True,
            }
        model = CatBoostClassifier(
            iterations=self._params.n_estimators,
            allow_writing_files=False,
            verbose=0,
            **self._params.cat,
        )
        model.fit(train_pool, **kwargs)
        self._adopt(_dump(model))
        self.class_weights_ = weights
        return self

    def _adopt(self, data: bytes) -> None:
        """Принять ``data`` как текущую модель, пересобрав её из этих байтов."""
        model = _booster_of(data, self._names, self._threads)
        self._model, self._data = model, data
        self.best_iteration_ = int(model.tree_count_)

    def _fitted(self) -> tuple[CatBoostClassifier, bytes]:
        if self._model is None or self._data is None:
            msg = "the model is not fitted"
            raise RuntimeError(msg)
        return self._model, self._data

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:  # noqa: N803  # соглашение sklearn
        """Вероятности классов ``(n, 3)`` float32; ``X`` — конечный float32 ``(n, F)``."""
        model, _ = self._fitted()
        x = check_features(X, len(self._names), name="X", error=ValueError)
        if x.shape[0] == 0:
            return np.empty((0, _N_CLASSES), dtype=np.float32)
        raw = np.asarray(model.predict_proba(x))
        return np.ascontiguousarray(raw.reshape(-1, _N_CLASSES), dtype=np.float32)

    def to_bytes(self) -> bytes:
        """Модель CatBoost в формате ``cbm`` на лучшей итерации."""
        return self._fitted()[1]

    def model_sha256(self) -> str:
        """sha256 деревьев (не ``to_bytes()``, где GUID и время меняются между прогонами)."""
        return _trees_sha256(self._fitted()[0])

    def params_summary(self) -> dict[str, JsonValue]:
        """JSON-совместимое описание модели для манифеста."""
        summary: dict[str, JsonValue] = {
            "kind": "catboost",
            "n_features": len(self._names),
            "best_iteration": self.best_iteration_,
        }
        if self._params is not None:
            summary["n_estimators"] = self._params.n_estimators
            summary["early_stopping_rounds"] = self._params.early_stopping_rounds
            summary["catboost"] = dict(self._params.cat)
        if self.class_weights_:
            weights: dict[str, JsonValue] = {str(c): w for c, w in self.class_weights_.items()}
            summary["class_weights"] = weights
        return summary

    def save(self, path: Path) -> None:
        """Записать ``model.cat.cbm`` в директорию ``path`` (создаётся при необходимости)."""
        data = self.to_bytes()
        path.mkdir(parents=True, exist_ok=True)
        (path / CAT_MODEL_FILE).write_bytes(data)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        feature_names: Sequence[str] | None = None,
        *,
        num_threads: int = 1,
    ) -> Self:
        """Разобрать ``cbm``-модель CatBoost; ``feature_names`` (если заданы) должны совпадать."""
        if feature_names is None:
            probe = CatBoostClassifier(thread_count=1)
            try:
                probe.load_model(blob=data)
                feature_names = tuple(probe.feature_names_)
            except (CatBoostError, ValueError, TypeError, RecursionError) as exc:
                msg = f"{CAT_MODEL_FILE}: CatBoost cannot parse the model: {exc}"
                raise ArtifactError(msg) from exc
        try:
            names = check_feature_names(feature_names)
        except DataValidationError as exc:
            msg = f"{CAT_MODEL_FILE}: invalid feature names: {exc}"
            raise ArtifactError(msg) from exc
        model = cls.__new__(cls)
        model._params = None
        model._names = names
        model._threads = num_threads
        model._model = _booster_of(data, names, num_threads)
        model._data = data
        model.best_iteration_ = int(model._model.tree_count_)
        model.class_weights_ = {}
        return model

    @classmethod
    def load(cls, path: Path) -> Self:
        """Прочитать ``model.cat.cbm`` из директории ``path``."""
        try:
            data = (path / CAT_MODEL_FILE).read_bytes()
        except OSError as exc:
            msg = f"cannot read {CAT_MODEL_FILE} in {path}: {exc}"
            raise ArtifactError(msg) from exc
        return cls.from_bytes(data)
