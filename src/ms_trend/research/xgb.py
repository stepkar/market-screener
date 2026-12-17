"""XGBoost direction model: ``hist`` trees, ``multi:softprob`` over ``-1/0/1``, deterministic.

The same contract as ``LgbmDirection`` (``gbm.py``), so the model zoo compares learners and
nothing else:

* **Parameters** come from ``ModelSpec.params`` with the same names for the shared knobs
  (``seed``, ``num_threads``, ``n_estimators``, ``early_stopping_rounds``); a key outside the
  supported set is a ``ConfigError``. ``tree_method=hist``, ``objective=multi:softprob``,
  ``num_class=3`` and ``eval_metric=mlogloss`` are fixed.
* **Class weights** ``n / (K * n_c)`` of the labels given to ``fit`` weigh the train rows AND the
  eval rows, as in LightGBM.
* **Early stopping** looks at the one ``eval_set``; only the best iteration is kept, and the
  in-memory booster is rebuilt from the saved bytes.
* **Persistence** is XGBoost's JSON (``model.xgb.json``): data, not code. XGBoost's own loader
  aborts the process on an empty buffer and hangs on a truncated UBJSON, so ``from_bytes`` first
  parses the text as JSON itself and checks its structure (feature names, objective, class
  count); only then XGBoost loads it, and a probe prediction must come out right.
  Hashes are comparable only on the same platform and XGBoost build and the same ``num_threads``.
* ``predict_proba`` refuses non-finite input.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Self

import numpy as np
import xgboost as xgb
from xgboost.core import XGBoostError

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
    from pathlib import Path

    import numpy.typing as npt
    from pydantic import JsonValue

XGB_FORMAT: Final = "xgboost-json"
XGB_MODEL_FILE: Final = MODEL_FILES[XGB_FORMAT]
DEFAULT_N_ESTIMATORS: Final = 100
DEFAULT_EARLY_STOPPING_ROUNDS: Final = 50
_N_CLASSES: Final = len(CLASSES)
_FIXED: Final[Mapping[str, JsonValue]] = {
    "objective": "multi:softprob",
    "num_class": _N_CLASSES,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
}
_LOOP_PARAMS: Final = ("n_estimators", "early_stopping_rounds")
_TUNABLE: Final = frozenset(
    {
        "colsample_bytree",
        "gamma",
        "learning_rate",
        "max_bin",
        "max_depth",
        "min_child_weight",
        "reg_alpha",
        "reg_lambda",
        "subsample",
    }
)
_ALLOWED: Final = frozenset({*_FIXED, *_LOOP_PARAMS, *_TUNABLE, "seed", "num_threads"})


@dataclass(frozen=True)
class _Params:
    xgb: dict[str, JsonValue]
    n_estimators: int
    early_stopping_rounds: int
    num_threads: int


def _int_param(
    params: Mapping[str, JsonValue], key: str, *, minimum: int, default: int | None = None
) -> int:
    value = params.get(key, default)
    if value is None:
        msg = f"XGBoost param {key!r} is required"
        raise ConfigError(msg)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        msg = f"XGBoost param {key!r} must be an integer >= {minimum}, got {value!r}"
        raise ConfigError(msg)
    return value


def _resolve_params(params: Mapping[str, JsonValue]) -> _Params:
    unknown = sorted(set(params) - _ALLOWED)
    if unknown:
        msg = f"unsupported XGBoost params {unknown}; supported: {sorted(_ALLOWED)}"
        raise ConfigError(msg)
    for key, required in _FIXED.items():
        if key in params and params[key] != required:
            msg = f"XGBoost param {key}={params[key]!r} is not allowed: {key} must be {required!r}"
            raise ConfigError(msg)
    seed = _int_param(params, "seed", minimum=0)
    threads = _int_param(params, "num_threads", minimum=1)
    n_estimators = _int_param(params, "n_estimators", minimum=1, default=DEFAULT_N_ESTIMATORS)
    rounds = _int_param(
        params, "early_stopping_rounds", minimum=1, default=DEFAULT_EARLY_STOPPING_ROUNDS
    )
    effective = {k: v for k, v in params.items() if k not in {*_LOOP_PARAMS, "seed", "num_threads"}}
    effective.update(_FIXED)
    effective["seed"] = seed
    effective["nthread"] = threads
    effective["verbosity"] = 0
    return _Params(dict(sorted(effective.items())), n_estimators, rounds, threads)


def _matrix(x: npt.NDArray[np.float32], names: tuple[str, ...], **kwargs: object) -> xgb.DMatrix:
    return xgb.DMatrix(x, feature_names=list(names), nthread=1, **kwargs)


def _require_brace(data: bytes) -> None:
    """The document must start with ``{`` at byte 0 (no whitespace, no BOM)."""
    if data[:1] != b"{":
        msg = f"{XGB_MODEL_FILE}: not a JSON object (must start with '{{')"
        raise ArtifactError(msg)


def _check_document(data: bytes, names: tuple[str, ...]) -> None:
    """Strict JSON parse and structure check, before XGBoost sees the bytes."""
    _require_brace(data)
    try:
        raw: object = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        msg = f"{XGB_MODEL_FILE}: invalid JSON: {exc}"
        raise ArtifactError(msg) from exc
    learner = raw.get("learner") if isinstance(raw, dict) else None
    if not isinstance(learner, dict):
        msg = f"{XGB_MODEL_FILE}: not an XGBoost model document"
        raise ArtifactError(msg)
    booster = learner.get("gradient_booster")
    objective = learner.get("objective")
    param = learner.get("learner_model_param")
    if (
        not isinstance(booster, dict)
        or booster.get("name") != "gbtree"
        or not isinstance(objective, dict)
        or objective.get("name") != _FIXED["objective"]
        or not isinstance(param, dict)
        or param.get("num_class") != str(_N_CLASSES)
    ):
        msg = f"{XGB_MODEL_FILE}: not a gbtree multi:softprob model with {_N_CLASSES} classes"
        raise ArtifactError(msg)
    if tuple(learner.get("feature_names") or ()) != names:
        msg = f"{XGB_MODEL_FILE}: feature names differ from the expected ones"
        raise ArtifactError(msg)


def _booster_of(data: bytes, names: tuple[str, ...], threads: int) -> xgb.Booster:
    """The booster XGBoost parses from ``data``, checked against the expected shape."""
    _check_document(data, names)
    booster = xgb.Booster()
    try:
        booster.load_model(bytearray(data))
        booster.set_param({"nthread": threads})
        found = tuple(booster.feature_names or ())
        if found != names:
            msg = f"{XGB_MODEL_FILE}: feature names differ from the expected ones"
            raise ArtifactError(msg)
        probe = booster.predict(_matrix(np.zeros((1, len(names)), dtype=np.float32), names))
    except (XGBoostError, ValueError, TypeError, RecursionError) as exc:
        msg = f"{XGB_MODEL_FILE}: XGBoost cannot parse the model: {exc}"
        raise ArtifactError(msg) from exc
    if (
        booster.num_features() != len(names)
        or np.asarray(probe).shape != (1, _N_CLASSES)
        or not np.isfinite(probe).all()
    ):
        msg = f"{XGB_MODEL_FILE}: the trees do not match the header"
        raise ArtifactError(msg)
    return booster


class XgbDirection:
    """XGBoost multiclass over the direction classes ``(-1, 0, 1)``; satisfies ``Model``."""

    def __init__(self, params: Mapping[str, JsonValue], feature_names: Sequence[str]) -> None:
        self._params: _Params | None = _resolve_params(params)
        self._names = check_feature_names(feature_names)
        self._threads = self._params.num_threads
        self._booster: xgb.Booster | None = None
        self._data: bytes | None = None
        self.best_iteration_: int = 0
        self.class_weights_: dict[int, float] = {}

    MODEL_FORMAT: Final = (XGB_FORMAT, XGB_MODEL_FILE, "xgb-direction", "xgboost")
    """``(model_format, model_file, default model name, training_env key)`` for the exporter."""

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
        train_set = xgb.DMatrix(
            x,
            label=class_index(labels),
            weight=row_weights(labels, weights, check_sample_weight(sample_weight, len(x))),
            feature_names=list(self._names),
            nthread=self._threads,
        )
        evals: list[tuple[xgb.DMatrix, str]] = []
        if eval_set is not None:
            x_val = check_features(
                eval_set[0], len(self._names), name="eval X", error=DataValidationError
            )
            y_val = check_labels(eval_set[1], len(x_val))
            if len(x_val) == 0:
                msg = "eval_set is empty"
                raise DataValidationError(msg)
            evals.append(
                (
                    xgb.DMatrix(
                        x_val,
                        label=class_index(y_val),
                        weight=row_weights(y_val, weights),
                        feature_names=list(self._names),
                        nthread=self._threads,
                    ),
                    "val",
                )
            )
        booster = xgb.train(
            dict(self._params.xgb),
            train_set,
            num_boost_round=self._params.n_estimators,
            evals=evals,
            early_stopping_rounds=self._params.early_stopping_rounds if evals else None,
            verbose_eval=False,
        )
        kept = booster.best_iteration + 1 if evals else booster.num_boosted_rounds()
        self._adopt(bytes(booster[:kept].save_raw(raw_format="json")))
        self.class_weights_ = weights
        return self

    def _adopt(self, data: bytes) -> None:
        """Make ``data`` the model: the booster is rebuilt from it."""
        booster = _booster_of(data, self._names, self._threads)
        self._booster, self._data = booster, data
        self.best_iteration_ = booster.num_boosted_rounds()

    def _fitted(self) -> tuple[xgb.Booster, bytes]:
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
        raw = np.asarray(booster.predict(_matrix(x, self._names)))
        return np.ascontiguousarray(raw.reshape(-1, _N_CLASSES), dtype=np.float32)

    def to_bytes(self) -> bytes:
        """The XGBoost JSON model of the best iteration."""
        return self._fitted()[1]

    def model_sha256(self) -> str:
        """sha256 of ``to_bytes()``: the model hash."""
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def params_summary(self) -> dict[str, JsonValue]:
        """JSON-compatible description of the model for the manifest."""
        summary: dict[str, JsonValue] = {
            "kind": "xgboost",
            "n_features": len(self._names),
            "best_iteration": self.best_iteration_,
        }
        if self._params is not None:
            summary["n_estimators"] = self._params.n_estimators
            summary["early_stopping_rounds"] = self._params.early_stopping_rounds
            summary["xgboost"] = dict(self._params.xgb)
        if self.class_weights_:
            weights: dict[str, JsonValue] = {str(c): w for c, w in self.class_weights_.items()}
            summary["class_weights"] = weights
        return summary

    def save(self, path: Path) -> None:
        """Write ``model.xgb.json`` into the directory ``path`` (created if missing)."""
        data = self.to_bytes()
        path.mkdir(parents=True, exist_ok=True)
        (path / XGB_MODEL_FILE).write_bytes(data)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        feature_names: Sequence[str] | None = None,
        *,
        num_threads: int = 1,
    ) -> Self:
        """Parse an XGBoost JSON model; ``feature_names`` (if given) must equal the model's."""
        _require_brace(data)
        if feature_names is None:
            try:
                document: object = json.loads(data.decode("utf-8"))
            except (ValueError, RecursionError) as exc:
                msg = f"{XGB_MODEL_FILE}: invalid JSON: {exc}"
                raise ArtifactError(msg) from exc
            learner = document.get("learner") if isinstance(document, dict) else None
            listed = learner.get("feature_names") if isinstance(learner, dict) else None
            feature_names = tuple(listed) if isinstance(listed, list) else ()
        try:
            names = check_feature_names(feature_names)
        except DataValidationError as exc:
            msg = f"{XGB_MODEL_FILE}: invalid feature names: {exc}"
            raise ArtifactError(msg) from exc
        booster = _booster_of(data, names, num_threads)
        model = cls.__new__(cls)
        model._params = None
        model._names = names
        model._threads = num_threads
        model._booster = booster
        model._data = data
        model.best_iteration_ = booster.num_boosted_rounds()
        model.class_weights_ = {}
        return model

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read ``model.xgb.json`` from the directory ``path``."""
        try:
            data = (path / XGB_MODEL_FILE).read_bytes()
        except OSError as exc:
            msg = f"cannot read {XGB_MODEL_FILE} in {path}: {exc}"
            raise ArtifactError(msg) from exc
        return cls.from_bytes(data)
