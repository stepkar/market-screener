"""Запись обученной модели направления в виде артефакта модели.

``write_direction_artifact`` — единая точка записи обученной ``LgbmDirection`` /
``LogRegDirection`` / ``XgbDirection`` / ``CatDirection`` в
``<artifacts_dir>/direction_state/1m/<version>/``. Вызывающий код передаёт всё, что не входит в
саму модель: схему фич, определение разметки, происхождение данных, метрики и время создания.
Одинаковые входные данные и ``created_at`` дают ту же версию и побайтово идентичные файлы.
Калибровка и постпроцессинг по умолчанию — identity и без сглаживания; переданные ``calibration``
и ``postprocess`` (из ``models/tuning.py``) строго валидируются до записи на диск.

Хеши: ``manifest.feature_schema.hash`` — это SHA-256 канонического JSON всего файла схемы, с ним
загрузчик сравнивает ``expected_feature_schema_hash``. Это не поле ``schema_hash`` внутри самой
схемы (SHA-256 схемы без этого поля) и не заглушка ``FlattenWindowFeatures.schema_hash()``.
Построитель фич в сервисе должен возвращать ``canonical_json_sha256(build_feature_schema(cfg))``
именно той схемы, которая записана здесь.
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
    """Проверить, что модель обучена на фичах из схемы в точности в том же порядке.

    Схема без непустого списка ``features`` (заглушка) не проверяется, как и в загрузчике.
    Загрузчик отклонит несовпадение, поэтому отсекаем его здесь ещё до записи.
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
    """Строгий разбор постпроцессинга и проверка, что ``k`` умещается в окно вместе с фичами."""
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
    """Вернуть ``(model_format, model_file, имя по умолчанию, ключ training_env)`` для модели.

    Модели XGBoost и CatBoost объявляют формат сами (``MODEL_FORMAT``), чтобы этот модуль не
    импортировал опциональные библиотеки; модели без безопасного формата (scikit-learn) отклоняются.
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


def write_direction_artifact(  # noqa: PLR0913  # явные входы метаданных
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
    """Записать ``model`` как артефакт ``direction_state/1m`` и вернуть его каталог.

    ``feature_schema`` — результат ``build_feature_schema(cfg)``; ``label_definition`` — описание
    разметки (версия берётся из ``version`` или ``label_version``); ``data_info`` — блок ``data``
    манифеста; ``metrics`` пишется в ``metrics.json`` и ``metrics_summary``. ``None`` для
    ``calibration`` / ``postprocess`` задаёт identity-калибратор и отсутствие сглаживания.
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
