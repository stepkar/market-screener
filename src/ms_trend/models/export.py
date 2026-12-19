"""Write a trained direction model as a model artifact.

``write_direction_artifact`` is the one door from a fitted ``LgbmDirection`` / ``LogRegDirection`` /
``XgbDirection`` / ``CatDirection`` to ``<artifacts_dir>/direction_state/1m/<version>/``. The
caller passes everything that is not the model: the feature schema, the label definition, the
data lineage, the metrics and the creation time. Same inputs and the same ``created_at`` give the
same version and byte-identical files. Calibration and post-processing default to the identity /
no smoothing; ``calibration`` and ``postprocess`` (from ``models/tuning.py``) are parsed strictly
before anything is written.

Hashes: ``manifest.feature_schema.hash`` is the canonical-JSON sha256 of the whole schema file,
which is what the loader compares with ``expected_feature_schema_hash``. It is neither the
``schema_hash`` field inside the schema (sha256 of the schema without that field) nor the
placeholder ``FlattenWindowFeatures.schema_hash()``. A builder wired to the service must report
``canonical_json_sha256(build_feature_schema(cfg))`` of the very schema written here.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
from typing import TYPE_CHECKING, Final

import lightgbm as lgb

from ms_trend.core.errors import ArtifactError, DataValidationError
from ms_trend.core.types import LOOKBACK_STEPS, DirectionState, Task, Timeframe, class_names
from ms_trend.core.vcs import git_sha
from ms_trend.models.artifact import (
    CALIBRATOR_NAME,
    FEATURE_SCHEMA_NAME,
    LABEL_DEFINITION_NAME,
    METRICS_NAME,
    POSTPROCESS_NAME,
    write_artifact,
)
from ms_trend.models.calibration import load_calibrator
from ms_trend.models.gbm import LGBM_FORMAT, LGBM_MODEL_FILE, LgbmDirection
from ms_trend.models.linear import LOGREG_FORMAT, LOGREG_MODEL_FILE, LogRegDirection
from ms_trend.models.postprocess import Postprocessor
from ms_trend.models.sk import SkDirection
from ms_trend.service.contract import DS_ENVELOPE_VERSION, MS_RESULT_VERSION

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping
    from pathlib import Path

    from pydantic import JsonValue

    from ms_trend.core.protocols import Model
    from ms_trend.models.artifact import DataInfo
    from ms_trend.models.training import DirectionModel

_FORMAT_FIELDS: Final = 4
IDENTITY_CALIBRATION: Final[Mapping[str, JsonValue]] = {"method": "identity"}
DEFAULT_POSTPROCESS: Final[Mapping[str, JsonValue]] = {
    "smoothing": "none",
    "k": 1,
    "tau_conf": 0.0,
    "n_confirm": 1,
}


def _json_bytes(name: str, obj: object) -> bytes:
    try:
        text = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        msg = f"{name} is not JSON-serialisable: {exc}"
        raise ArtifactError(msg) from exc
    return f"{text}\n".encode()


def _check_model_features(model: DirectionModel, schema: Mapping[str, object]) -> None:
    """The model must be trained on the features the schema lists, in the order it lists them.

    A schema without a non-empty ``features`` list (a placeholder) is not checked, as the loader
    does not check it either. The loader refuses a mismatch, so it is refused here, before
    anything is written.
    """
    features = schema.get("features")
    if not isinstance(features, list) or not features:
        return
    names = tuple(item.get("name") if isinstance(item, dict) else None for item in features)
    if names != model.feature_names_:
        msg = (
            "the model feature names differ from the 'features' of the feature schema "
            f"(model {len(model.feature_names_)}, schema {len(names)})"
        )
        raise DataValidationError(msg)


def _check_postprocess(document: Mapping[str, object], schema: Mapping[str, object]) -> None:
    """Strict parse, and ``k`` must fit the window next to the rows the feature set reads."""
    processor = Postprocessor.from_json(dict(document))
    rows = schema.get("min_window_rows")
    if (
        isinstance(rows, int)
        and not isinstance(rows, bool)
        and processor.k > LOOKBACK_STEPS - rows + 1
    ):
        msg = (
            f"post-processing k={processor.k} needs more rows than the {LOOKBACK_STEPS}-bar "
            f"window gives for a feature set that reads {rows}"
        )
        raise DataValidationError(msg)


def _format_of(model: Model) -> tuple[str, str, str, str]:
    """``(model_format, model_file, default model name, training_env key)`` of a shippable model.

    XGBoost and CatBoost models name themselves (``MODEL_FORMAT`` ...), so this module does not
    import those optional libraries; a learner without a safe format (scikit-learn) is refused.
    """
    if isinstance(model, LgbmDirection):
        return LGBM_FORMAT, LGBM_MODEL_FILE, "lgbm-direction", "lightgbm"
    if isinstance(model, LogRegDirection):
        return LOGREG_FORMAT, LOGREG_MODEL_FILE, "logreg-direction", ""
    named = getattr(model, "MODEL_FORMAT", None)
    if isinstance(named, tuple) and len(named) == _FORMAT_FIELDS:
        return named
    msg = f"{type(model).__name__} has no artifact format and cannot be shipped"
    raise ArtifactError(msg)


def _library_versions(env_key: str) -> dict[str, str | None]:
    versions: dict[str, str | None] = {"lightgbm": None}
    if env_key == "lightgbm":
        versions["lightgbm"] = lgb.__version__
    elif env_key:
        versions[env_key] = importlib.metadata.version(env_key)
    return versions


def _version_of(name: str, document: Mapping[str, object], *keys: str) -> str:
    for key in keys:
        value = document.get(key)
        if isinstance(value, str) and value:
            return value
    msg = f"{name} needs a non-empty string under one of {list(keys)}"
    raise ArtifactError(msg)


def write_direction_artifact(  # noqa: PLR0913  # explicit lineage inputs
    artifacts_dir: Path,
    model: DirectionModel,
    *,
    feature_schema: Mapping[str, object],
    label_definition: Mapping[str, object],
    created_at: dt.datetime,
    data_info: DataInfo | Mapping[str, object],
    metrics: Mapping[str, JsonValue],
    code_version: str | None = None,
    model_name: str | None = None,
    calibration: Mapping[str, JsonValue] | None = None,
    postprocess: Mapping[str, JsonValue] | None = None,
) -> Path:
    """Write ``model`` as a ``direction_state/1m`` artifact and return its directory.

    ``feature_schema`` is ``build_feature_schema(cfg)``; ``label_definition`` a label definition
    (``version`` or ``label_version`` names its version); ``data_info`` the manifest ``data``
    section; ``metrics`` is stored as ``metrics.json`` and as ``metrics_summary``. ``None`` for
    ``calibration`` / ``postprocess`` means the identity calibrator and no smoothing.
    """
    if isinstance(model, SkDirection):
        msg = f"{model.params_summary()['kind']} is a research-only learner: it has no safe format"
        raise ArtifactError(msg)
    _check_model_features(model, feature_schema)
    model_format, model_file, default_name, env_key = _format_of(model)
    calibration_doc = dict(IDENTITY_CALIBRATION if calibration is None else calibration)
    postprocess_doc = dict(DEFAULT_POSTPROCESS if postprocess is None else postprocess)
    load_calibrator(calibration_doc)
    _check_postprocess(postprocess_doc, feature_schema)
    metrics_doc = dict(metrics)
    schema_doc = dict(feature_schema)
    definition_doc = dict(label_definition)
    payload = {
        model_file: model.to_bytes(),
        CALIBRATOR_NAME: _json_bytes(CALIBRATOR_NAME, calibration_doc),
        POSTPROCESS_NAME: _json_bytes(POSTPROCESS_NAME, postprocess_doc),
        FEATURE_SCHEMA_NAME: _json_bytes(FEATURE_SCHEMA_NAME, schema_doc),
        LABEL_DEFINITION_NAME: _json_bytes(LABEL_DEFINITION_NAME, definition_doc),
        METRICS_NAME: _json_bytes(METRICS_NAME, metrics_doc),
    }
    manifest_fields: dict[str, object] = {
        "model_name": model_name or default_name,
        "task": Task.DIRECTION_STATE,
        "timeframe": Timeframe.M1,
        "created_at": created_at,
        "code_version": git_sha() if code_version is None else code_version,
        "training_env": {
            "python": platform.python_version(),
            **_library_versions(env_key),
            "platform": platform.platform(),
        },
        "data": data_info,
        "feature_schema": {"version": _version_of(FEATURE_SCHEMA_NAME, schema_doc, "version")},
        "label_definition": {
            "version": _version_of(
                LABEL_DEFINITION_NAME, definition_doc, "label_version", "version"
            )
        },
        "classes": {str(int(c)): c.name for c in sorted(DirectionState)},
        "output_mapping": {name: name for name in class_names(DirectionState)},
        "params": model.params_summary(),
        "calibration": calibration_doc,
        "postprocess": postprocess_doc,
        "metrics_summary": metrics_doc,
        "compat": {
            "result_contract_version": MS_RESULT_VERSION,
            "ds_contract_version": DS_ENVELOPE_VERSION,
        },
        "model_format": model_format,
    }
    return write_artifact(artifacts_dir, manifest_fields=manifest_fields, payload=payload)
