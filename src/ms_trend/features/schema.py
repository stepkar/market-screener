"""``manifests/feature-schema.json`` (Arch. §6.3): the feature set generated from the code.

The schema lists every output column and everything that changes the numbers (input columns,
lengths, ``rd_lag_bars``, the constants of the maths and ``BUILDER_VERSION``). ``schema_hash`` is
the SHA-256 of its canonical JSON, so a model artifact trained on one schema is refused by a
service whose code produces another.

``math_fingerprint`` is the SHA-256 of the float32 features of a fixed set of synthetic windows
(random walks, a 00:00 UTC crossing, flat and zero-volume windows). It changes with any edit of
the maths, even one that leaves the names alone, so such an edit can never keep the old hash. The
windows use only exact decimal arithmetic, so the digest does not depend on the platform's libm
(only the builder's own ``log``/``log1p``/``sqrt`` results, rounded to float32, enter it).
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
    """Fixed windows ``(n, 64, 6)`` and their end timestamps; exact decimals, no libm."""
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
    """SHA-256 of the float32 features of the fixed fingerprint windows under ``config``."""
    windows, ends = _fingerprint_inputs()
    return hashlib.sha256(build_window_features(windows, ends, config).tobytes()).hexdigest()


def build_feature_schema(config: FeatureSetConfig | None = None) -> dict[str, Any]:
    """Schema of ``config`` (default: ``window_v1``) as a JSON-ready dict with ``schema_hash``."""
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
    """SHA-256 of the canonical JSON of ``schema`` without its ``schema_hash`` field."""
    body = {k: v for k, v in schema.items() if k != HASH_KEY}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def feature_schema_json(schema: dict[str, Any]) -> str:
    """Canonical file text: sorted keys, 2-space indent, trailing newline."""
    return json.dumps(schema, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def read_feature_schema(path: Path) -> dict[str, Any]:
    """Load a schema file and check its hash; ``DataValidationError`` if damaged."""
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
    """Atomically write ``schema``; return False when the file already holds the same text."""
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
