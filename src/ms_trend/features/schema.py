"""``manifests/feature-schema.json``: схема набора фич, генерируемая из кода.

Схема перечисляет каждый выходной столбец и всё, что влияет на значения (входные столбцы,
длины, ``rd_lag_bars``, константы математики и ``BUILDER_VERSION``). ``schema_hash`` — это
SHA-256 её канонического JSON, поэтому артефакт модели, обученной на одной схеме, не
примется сервисом с другой.

``math_fingerprint`` — SHA-256 float32-фич на фиксированном наборе синтетических окон
(случайные блуждания, переход через 00:00 UTC, плоские окна и окна с нулевым объёмом).
Он меняется при любой правке формул, даже если имена фич не менялись, так что старый хэш
не выживет. Окна строятся только на точной десятичной арифметике, чтобы дайджест не
зависел от системной libm (в него входят лишь ``log``/``log1p``/``sqrt`` самого билдера,
округлённые до float32).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import DS_COLUMNS, FORBIDDEN_MODEL_INPUTS, LOOKBACK_STEPS
from ms_trend.features.window import (
    BUILDER_VERSION,
    CONSTANTS,
    DAY_MS,
    GROUP_ORDER,
    STEP_MS,
    build_window_features,
    check_config,
    default_config,
    feature_specs,
    min_rows,
)

if TYPE_CHECKING:
    from ms_trend.core.config import FeatureSetConfig

SCHEMA_VERSION: Final = 1
HASH_KEY: Final = "schema_hash"
_FILE_MODE: Final = 0o644
_DAILY_MASK_HOURS: Final = 24


_FINGERPRINT_SEED: Final = 20_261_209
_FINGERPRINT_MIDNIGHT: Final = 20_728 * DAY_MS  # 2026-10-01T00:00:00Z
_FINGERPRINT_ZERO_BELOW: Final = 6
_FINGERPRINT_END_MINUTES: Final = (0, 5, 30, 63, 64, 300, 1000, 1439)


def _fingerprint_inputs() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Фиксированные окна ``(n, 64, 6)`` и их конечные метки; точные десятичные, без libm."""
    rng = np.random.default_rng(_FINGERPRINT_SEED)
    shape = (len(_FINGERPRINT_END_MINUTES), LOOKBACK_STEPS)
    close = 100.0 + np.cumsum(rng.integers(-30, 31, size=shape).astype(np.float64), axis=1) * 0.01
    open_ = np.concatenate([close[:, :1], close[:, :-1]], axis=1)
    high = np.maximum(open_, close) + rng.integers(0, 20, size=shape) * 0.01
    low = np.minimum(open_, close) - rng.integers(0, 20, size=shape) * 0.01
    volume = rng.integers(0, 60, size=shape).astype(np.float64)
    volume[volume < _FINGERPRINT_ZERO_BELOW] = 0.0
    rd = np.cumsum(rng.integers(-5, 6, size=shape).astype(np.float64), axis=1) * 0.01
    windows = np.stack([rd, open_, high, low, close, volume], axis=-1)
    windows[-3] = np.stack(
        [np.zeros(LOOKBACK_STEPS)]
        + [np.full(LOOKBACK_STEPS, 50.0)] * 4
        + [np.zeros(LOOKBACK_STEPS)],
        axis=-1,
    )
    windows[-2] = windows[-3]
    windows[-2, :, 0] = 1.5
    windows[-2, :, 5] = 7.0
    windows[-1, :, 5] = 0.0
    ends = _FINGERPRINT_MIDNIGHT + np.array(_FINGERPRINT_END_MINUTES, dtype=np.int64) * STEP_MS
    return windows, ends


def math_fingerprint(config: FeatureSetConfig) -> str:
    """SHA-256 float32-фич на фиксированных контрольных окнах под ``config``."""
    windows, ends = _fingerprint_inputs()
    return hashlib.sha256(build_window_features(windows, ends, config).tobytes()).hexdigest()


def build_feature_schema(config: FeatureSetConfig | None = None) -> dict[str, Any]:
    """Схема для ``config`` (по умолчанию ``window_v1``) в виде JSON-словаря со ``schema_hash``."""
    cfg = config or default_config()
    check_config(cfg)
    specs = feature_specs(cfg)
    schema: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "builder_version": BUILDER_VERSION,
        "feature_set": cfg.name,
        "version": cfg.version,
        "timeframe": "1m",
        "input_columns": list(DS_COLUMNS),
        "forbidden_inputs": sorted(FORBIDDEN_MODEL_INPUTS),
        "window_size": LOOKBACK_STEPS,
        "lookback": cfg.window_length,
        "min_window_rows": min_rows(cfg),
        "rd_lag_bars": cfg.rd_lag_bars,
        "include_time": cfg.include_time,
        "groups": [g for g in GROUP_ORDER if g in cfg.groups],
        "rd_midnight_mask": {
            "day_ms": DAY_MS,
            "step_ms": STEP_MS,
            "masked_row": "ts % day_ms == 0",
        },
        "constants": dict(sorted(CONSTANTS.items())),
        "dtype": "float32",
        "math_fingerprint": math_fingerprint(cfg),
        "n_features": len(specs),
        "features": [
            {
                "name": s.name,
                "dtype": "float32",
                "group": s.group,
                "description": s.description,
                "depends_on_columns": list(s.columns),
                "uses_end_timestamp": s.uses_end_ts,
                "lookback": s.lookback,
            }
            for s in specs
        ],
    }
    if cfg.rd_mask_hours != _DAILY_MASK_HOURS:
        schema["rd_boundary_mask"] = {
            "period_hours": cfg.rd_mask_hours,
            "masked_row": "ts % (period_hours * 3_600_000) == 0",
        }
    schema[HASH_KEY] = schema_hash(schema)
    return schema


def schema_hash(schema: dict[str, Any]) -> str:
    """SHA-256 канонического JSON ``schema`` без поля ``schema_hash``."""
    body = {k: v for k, v in schema.items() if k != HASH_KEY}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def feature_schema_json(schema: dict[str, Any]) -> str:
    """Канонический текст файла: отсортированные ключи, отступ 2 пробела, перевод строки в конце."""
    return json.dumps(schema, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def read_feature_schema(path: Path) -> dict[str, Any]:
    """Загрузить файл схемы и сверить хэш; ``DataValidationError``, если файл повреждён."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"cannot read feature schema {path}: {exc}"
        raise DataValidationError(msg) from exc
    if not isinstance(data, dict) or data.get(HASH_KEY) != schema_hash(data):
        msg = f"feature schema {path} is damaged: schema_hash does not match its content"
        raise DataValidationError(msg)
    return data


def write_feature_schema(schema: dict[str, Any], path: Path) -> bool:
    """Атомарно записать ``schema``; вернуть False, если файл уже содержит тот же текст."""
    text = feature_schema_json(schema)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        tmp = Path(tmp_name)
        tmp.chmod(_FILE_MODE)
        tmp.replace(path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return True
