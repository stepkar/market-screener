"""LightGBM direction model: multiclass over ``-1/0/1``, deterministic.

* **Parameters** come from ``ModelSpec.params``. ``objective=multiclass``, ``num_class=3``,
  ``metric=multi_logloss``, ``deterministic=True`` and ``force_col_wise=True`` are fixed (a config
  asking for something else is a ``ConfigError``, never silently replaced); ``seed`` and
  ``num_threads`` are required; the other seeds LightGBM would draw defaults for are derived from
  ``seed``. A key outside the supported set is a ``ConfigError`` too: LightGBM itself would ignore
  it without a word. ``early_stopping_rounds`` and ``n_estimators`` steer the loop here and are
  not LightGBM parameters.
* **Class weights** ``n / (K * n_c)`` are computed from the labels given to ``fit`` (the train part
  after the stride) and weigh the train rows AND the eval rows, so the early-stopping metric
  ``multi_logloss`` is the one the model is trained for.
* **Early stopping** uses the one ``eval_set`` (val) and nothing else. Without it the model keeps
  ``n_estimators`` trees. Only the best iteration is kept, and the in-memory booster is rebuilt
  from the saved text, so a trained model and a loaded one are the same object by construction.
* **Persistence** is LightGBM's native text (``model.lgb.txt``): ``to_bytes`` / ``from_bytes``
  round-trip byte for byte. ``from_bytes`` runs ``check_lgbm_text`` (it accepts only the
  canonical text ``model_to_string`` writes) before LightGBM sees the text, because LightGBM
  aborts or crashes the process on a malformed one. The text ends with LightGBM's ``parameters:``
  block, so ``model_sha256`` depends on the parameters (``num_threads`` among them), not on the
  trees alone; ``trees_sha256`` covers the header and the trees only. Both hashes are comparable
  only on the same platform and LightGBM build: another CPU, OpenMP runtime or compiler may round
  a tree differently.
* ``predict_proba`` refuses non-finite input (LightGBM would read NaN as "missing") and is
  independent of the batch size and of the number of threads.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Self

import lightgbm as lgb
import numpy as np
from lightgbm.basic import LightGBMError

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
from ms_trend.models.lgbm_text import check_lgbm_text, trees_part

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import numpy.typing as npt
    from pydantic import JsonValue

_log = logging.getLogger(__name__)

LGBM_FORMAT: Final = "lightgbm-text"
LGBM_MODEL_FILE: Final = MODEL_FILES[LGBM_FORMAT]
DEFAULT_N_ESTIMATORS: Final = 100
DEFAULT_EARLY_STOPPING_ROUNDS: Final = 50
_N_CLASSES: Final = len(CLASSES)
_FIXED: Final[Mapping[str, JsonValue]] = {
    "objective": "multiclass",
    "num_class": _N_CLASSES,
    "metric": "multi_logloss",
    "deterministic": True,
    "force_col_wise": True,
}
_SEED_PARAMS: Final = (
    "bagging_seed",
    "data_random_seed",
    "drop_seed",
    "extra_seed",
    "feature_fraction_seed",
)
_LOOP_PARAMS: Final = ("n_estimators", "early_stopping_rounds")
_TUNABLE: Final = frozenset(
    {
        "bagging_fraction",
        "bagging_freq",
        "extra_trees",
        "feature_fraction",
        "feature_fraction_bynode",
        "lambda_l1",
        "lambda_l2",
        "learning_rate",
        "max_bin",
        "max_delta_step",
        "max_depth",
        "min_data_in_bin",
        "min_data_in_leaf",
        "min_gain_to_split",
        "min_sum_hessian_in_leaf",
        "num_leaves",
        "path_smooth",
    }
)
_ALLOWED: Final = frozenset(
    {*_FIXED, *_SEED_PARAMS, *_LOOP_PARAMS, *_TUNABLE, "seed", "num_threads"}
)


@dataclass(frozen=True)
class _Params:
    """Validated training parameters: what LightGBM gets, and the two loop controls."""

    lgb: dict[str, JsonValue]
    n_estimators: int
    early_stopping_rounds: int
    num_threads: int


def _int_param(
    params: Mapping[str, JsonValue], key: str, *, minimum: int, default: int | None = None
) -> int:
    value = params.get(key, default)
    if value is None:
        msg = f"LightGBM param {key!r} is required"
        raise ConfigError(msg)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        msg = f"LightGBM param {key!r} must be an integer >= {minimum}, got {value!r}"
        raise ConfigError(msg)
    return value


def _resolve_params(params: Mapping[str, JsonValue]) -> _Params:
    unknown = sorted(set(params) - _ALLOWED)
    if unknown:
        msg = f"unsupported LightGBM params {unknown}; supported: {sorted(_ALLOWED)}"
        raise ConfigError(msg)
    for key, required in _FIXED.items():
        if key in params and params[key] != required:
            msg = f"LightGBM param {key}={params[key]!r} is not allowed: {key} must be {required!r}"
            raise ConfigError(msg)
    seed = _int_param(params, "seed", minimum=0)
    threads = _int_param(params, "num_threads", minimum=1)
    n_estimators = _int_param(params, "n_estimators", minimum=1, default=DEFAULT_N_ESTIMATORS)
    rounds = _int_param(
        params, "early_stopping_rounds", minimum=1, default=DEFAULT_EARLY_STOPPING_ROUNDS
    )
    effective = {k: v for k, v in params.items() if k not in _LOOP_PARAMS}
    effective.update(_FIXED)
    effective["verbosity"] = -1
    for name in _SEED_PARAMS:
        effective.setdefault(name, seed)
    return _Params(dict(sorted(effective.items())), n_estimators, rounds, threads)


def _booster_of(data: bytes, names: tuple[str, ...]) -> lgb.Booster:
    """The booster LightGBM parses from ``data`` (already checked by ``check_lgbm_text``)."""
    try:
        booster = lgb.Booster(model_str=data.decode("utf-8"))
    except (LightGBMError, ValueError, RecursionError) as exc:
        msg = f"{LGBM_MODEL_FILE}: LightGBM cannot parse the model: {exc}"
        raise ArtifactError(msg) from exc
    if (
        booster.num_feature() != len(names)
        or booster.num_model_per_iteration() != _N_CLASSES
        or booster.current_iteration() < 1
    ):
        msg = f"{LGBM_MODEL_FILE}: the trees do not match the header"
        raise ArtifactError(msg)
    return booster


class LgbmDirection:
    """LightGBM multiclass over the direction classes ``(-1, 0, 1)``; satisfies ``Model``."""

    def __init__(self, params: Mapping[str, JsonValue], feature_names: Sequence[str]) -> None:
        self._params: _Params | None = _resolve_params(params)
        self._names = check_feature_names(feature_names)
        self._threads = self._params.num_threads
        self._booster: lgb.Booster | None = None
        self._data: bytes | None = None
        self.best_iteration_: int = 0
        self.class_weights_: dict[int, float] = {}

    @property
    def task(self) -> Task:
        """Task this model serves."""
        return Task.DIRECTION_STATE

    @property
    def classes_(self) -> tuple[int, ...]:
        """Class codes, in the column order of ``predict_proba``."""
        return CLASSES

    @property
    def feature_names_(self) -> tuple[str, ...]:
        """Feature names, in the column order of ``X``."""
        return self._names

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803  # sklearn convention
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Train on ``(X, y)``; ``eval_set`` is the only data early stopping may look at."""
        if self._params is None:
            msg = "a model restored from bytes has no training parameters and cannot be refitted"
            raise ConfigError(msg)
        x = check_features(X, len(self._names), name="X", error=DataValidationError)
        labels = check_labels(y, len(x))
        weights = balanced_class_weights(labels)
        train_set = lgb.Dataset(
            x,
            label=class_index(labels),
            weight=row_weights(labels, weights, check_sample_weight(sample_weight, len(x))),
            feature_name=list(self._names),
        )
        valid_set: lgb.Dataset | None = None
        if eval_set is not None:
            x_val = check_features(
                eval_set[0], len(self._names), name="eval X", error=DataValidationError
            )
            y_val = check_labels(eval_set[1], len(x_val))
            if len(x_val) == 0:
                msg = "eval_set is empty"
                raise DataValidationError(msg)
            valid_set = lgb.Dataset(
                x_val, label=class_index(y_val), weight=row_weights(y_val, weights)
            )
        if valid_set is None:
            _log.warning(
                "lightgbm fit without an eval_set: no early stopping, all %d trees are kept",
                self._params.n_estimators,
            )
        booster = self._train(self._params, train_set, valid_set)
        kept = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
        self._adopt(booster.model_to_string(num_iteration=kept).encode("utf-8"))
        self.class_weights_ = weights
        return self

    @staticmethod
    def _train(
        params: _Params, train_set: lgb.Dataset, valid_set: lgb.Dataset | None
    ) -> lgb.Booster:
        if valid_set is None:
            return lgb.train(dict(params.lgb), train_set, num_boost_round=params.n_estimators)
        stopping = lgb.early_stopping(
            params.early_stopping_rounds, first_metric_only=True, verbose=False
        )
        return lgb.train(
            dict(params.lgb),
            train_set,
            num_boost_round=params.n_estimators,
            valid_sets=[valid_set],
            valid_names=["val"],
            callbacks=[stopping],
        )

    def _adopt(self, data: bytes) -> None:
        """Make ``data`` the model: it is checked, and the booster is rebuilt from it."""
        names = check_lgbm_text(data)
        if names != self._names:
            msg = f"{LGBM_MODEL_FILE}: feature names differ from the expected ones"
            raise ArtifactError(msg)
        self._install(data, _booster_of(data, names))

    def _install(self, data: bytes, booster: lgb.Booster) -> None:
        self._booster = booster
        self._data = data
        self.best_iteration_ = booster.current_iteration()

    def _fitted(self) -> tuple[lgb.Booster, bytes]:
        if self._booster is None or self._data is None:
            msg = "the model is not fitted"
            raise RuntimeError(msg)
        return self._booster, self._data

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:  # noqa: N803  # sklearn convention
        """Class probabilities ``(n, 3)`` float32; ``X`` must be finite float32 ``(n, F)``."""
        booster, _ = self._fitted()
        x = check_features(X, len(self._names), name="X", error=ValueError)
        if x.shape[0] == 0:
            return np.empty((0, _N_CLASSES), dtype=np.float32)
        raw = np.asarray(booster.predict(x, num_threads=self._threads))
        return np.ascontiguousarray(raw.reshape(-1, _N_CLASSES), dtype=np.float32)

    def to_bytes(self) -> bytes:
        """The LightGBM text model of the best iteration, UTF-8."""
        return self._fitted()[1]

    def model_sha256(self) -> str:
        """sha256 of ``to_bytes()``: the model hash."""
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def trees_sha256(self) -> str:
        """sha256 of the header and the trees, the text up to ``end of trees`` included.

        Unlike ``model_sha256`` it leaves out the parameters block, so it does not change with
        ``num_threads`` or with parameters that do not change a tree. Comparable only on the same
        platform and LightGBM build.
        """
        return hashlib.sha256(trees_part(self.to_bytes())).hexdigest()

    def params_summary(self) -> dict[str, JsonValue]:
        """JSON-compatible description of the model for the manifest."""
        summary: dict[str, JsonValue] = {
            "kind": "lightgbm",
            "n_features": len(self._names),
            "best_iteration": self.best_iteration_,
        }
        if self._params is not None:
            summary["n_estimators"] = self._params.n_estimators
            summary["early_stopping_rounds"] = self._params.early_stopping_rounds
            summary["lightgbm"] = dict(self._params.lgb)
        if self.class_weights_:
            weights: dict[str, JsonValue] = {str(c): w for c, w in self.class_weights_.items()}
            summary["class_weights"] = weights
        if self._data is not None:
            summary["trees_sha256"] = self.trees_sha256()
        return summary

    def save(self, path: Path) -> None:
        """Write ``model.lgb.txt`` into the directory ``path`` (created if missing)."""
        data = self.to_bytes()
        path.mkdir(parents=True, exist_ok=True)
        (path / LGBM_MODEL_FILE).write_bytes(data)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        feature_names: Sequence[str] | None = None,
        *,
        num_threads: int = 1,
    ) -> Self:
        """Parse a LightGBM text model; ``feature_names`` (if given) must equal the model's."""
        names = check_lgbm_text(data)
        if feature_names is not None and tuple(feature_names) != names:
            msg = f"{LGBM_MODEL_FILE}: feature names differ from the expected ones"
            raise ArtifactError(msg)
        booster = _booster_of(data, names)
        model = cls.__new__(cls)
        model._params = None
        model._names = names
        model._threads = num_threads
        model._booster = None
        model._data = None
        model.best_iteration_ = 0
        model.class_weights_ = {}
        model._install(data, booster)
        return model

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read ``model.lgb.txt`` from the directory ``path``."""
        try:
            data = (path / LGBM_MODEL_FILE).read_bytes()
        except OSError as exc:
            msg = f"cannot read {LGBM_MODEL_FILE} in {path}: {exc}"
            raise ArtifactError(msg) from exc
        return cls.from_bytes(data)
