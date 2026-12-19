"""Online/offline parity: envelope -> validator -> builder -> artifact == the offline matrix row.

The offline side is the stored feature matrix and the trained model; the online side is what the
service does: a JSON envelope goes through ``WindowValidator``, the validated window through
``build_window_features``, and the features through the model LOADED FROM THE WRITTEN ARTIFACT.
Both must give the same float32 bits, for LightGBM and for the logistic regression.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from ms_trend.core.config import ModelSpec
from ms_trend.core.types import DS_COLUMNS
from ms_trend.features.window import build_window_features
from ms_trend.models.artifact import canonical_json_sha256, load_artifact
from ms_trend.models.export import write_direction_artifact
from ms_trend.models.gbm import LgbmDirection
from ms_trend.models.linear import LogRegDirection
from ms_trend.models.training import train_direction
from ms_trend.service.clock import FixedClock, ms_to_datetime
from ms_trend.service.validator import WindowValidator

if TYPE_CHECKING:
    import pandas as pd

    from ms_trend.core.config import FeatureSetConfig
    from ms_trend.data.splits import SplitResult
    from ms_trend.models.dataset import DirectionMatrix

L = 64
MINUTE = 60_000
DAY = 86_400_000
STAMP = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.UTC)
SPECS = {
    "lightgbm": ModelSpec(
        kind="lightgbm",
        train_stride=3,
        params={
            "num_leaves": 15,
            "learning_rate": 0.1,
            "n_estimators": 60,
            "early_stopping_rounds": 15,
            "seed": 3,
            "num_threads": 2,
        },
    ),
    "logreg": ModelSpec(
        kind="logreg", train_stride=3, params={"C": 1.0, "max_iter": 300, "seed": 3, "tol": 1e-6}
    ),
}
Array = np.ndarray[Any, Any]


def online_window(frame: pd.DataFrame, end_row: int) -> tuple[Array, Array]:
    """JSON envelope -> ``WindowValidator`` -> ``ValidatedWindow.as_batch()`` and its end ts."""
    symbol = str(frame["symbol"].iloc[0])
    first = end_row - (L - 1)
    end_ts = int(frame["timestamp"].iloc[end_row])
    generated = ms_to_datetime(end_ts + MINUTE).isoformat().replace("+00:00", "Z")
    envelope = {
        "contractVersion": "model-window-64x6-v1",
        "timeframe": "1m",
        "lookbackSteps": L,
        "featureColumns": list(DS_COLUMNS),
        "generatedAt": generated,
        "items": [
            {
                "symbol": symbol,
                "state": "READY",
                "reason": None,
                "pointsCollected": L,
                "expectedPoints": L,
                "windowStartTimestamp": int(frame["timestamp"].iloc[first]),
                "windowEndTimestamp": end_ts,
                "features": frame.iloc[first : end_row + 1][list(DS_COLUMNS)].to_numpy().tolist(),
            }
        ],
    }
    validator = WindowValidator(
        allowed_symbols=[symbol],
        max_staleness_s=900,
        clock=FixedClock(ms_to_datetime(end_ts + MINUTE)),
    )
    verdict = validator.validate_envelope(json.dumps(envelope)).verdicts[0]
    assert verdict.ok, verdict.detail
    assert verdict.window is not None
    window = verdict.window
    return window.as_batch(), np.array([window.meta.window_end_ts_ms], dtype=np.int64)


@dataclass(frozen=True, eq=False)
class Written:
    """A trained model, the artifact written for it and the model loaded back from it."""

    trained: LgbmDirection | LogRegDirection
    loaded: Any


@pytest.fixture(scope="module")
def written(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    feature_schema: dict[str, Any],
    label_definition: dict[str, Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Written]:
    out: dict[str, Written] = {}
    for kind, spec in SPECS.items():
        model = train_direction(direction_matrix, direction_split, spec).model
        assert isinstance(model, LgbmDirection | LogRegDirection)
        path = write_direction_artifact(
            tmp_path_factory.mktemp(f"parity-{kind}"),
            model,
            feature_schema=feature_schema,
            label_definition=label_definition,
            created_at=STAMP,
            code_version="test",
            data_info={"dataset_manifest_sha256": None, "derived_manifest_ids": [], "periods": {}},
            metrics={},
        )
        loaded = load_artifact(
            path, expected_feature_schema_hash=canonical_json_sha256(feature_schema)
        )
        out[kind] = Written(model, loaded.model)
    return out


def picked_rows(matrix: DirectionMatrix) -> np.ndarray[Any, Any]:
    """Rows of the matrix: windows over 00:00 UTC, windows with zero volume, and random ones."""
    rng = np.random.default_rng(4)
    crossing = np.flatnonzero(matrix.timestamps % DAY < (L - 1) * MINUTE)
    zero_share = matrix.X[:, matrix.feature_names.index("zero_volume_share")]
    some_zero = np.flatnonzero(zero_share > 0.0)
    rows = np.concatenate(
        [
            rng.choice(crossing, 14, replace=False),
            rng.choice(some_zero, 10, replace=False),
            rng.choice(len(matrix), 14, replace=False),
        ]
    )
    return np.unique(rows)


@pytest.mark.parametrize("kind", ["lightgbm", "logreg"])
def test_the_online_path_through_the_artifact_equals_the_offline_row(
    kind: str,
    written: dict[str, Written],
    direction_matrix: DirectionMatrix,
    clean_frames: dict[str, pd.DataFrame],
    feature_config: FeatureSetConfig,
) -> None:
    trained, loaded = written[kind].trained, written[kind].loaded
    matrix = direction_matrix
    rows = picked_rows(matrix)
    assert len(rows) >= 20
    everything = trained.predict_proba(matrix.X)  # the offline batch of every row
    assert np.array_equal(loaded.predict_proba(matrix.X), everything)  # loaded == trained
    symbols = matrix.keys["symbol"].astype(str).to_numpy()
    crossed = zero_volume = 0
    for row in rows:
        frame = clean_frames[symbols[row]]
        stamps = frame["timestamp"].dt.as_unit("ms").astype("int64").to_numpy()
        end_row = int(np.searchsorted(stamps, matrix.timestamps[row]))
        assert stamps[end_row] == matrix.timestamps[row]
        window = frame.assign(timestamp=stamps)
        batch, end_ts = online_window(window, end_row)
        features = build_window_features(batch, end_ts, feature_config)
        assert features.dtype == np.float32
        assert np.array_equal(features[0], matrix.X[row]), (symbols[row], int(end_ts[0]))
        online = loaded.predict_proba(features)
        assert online.dtype == np.float32
        assert np.array_equal(online, trained.predict_proba(matrix.X[row : row + 1]))
        assert np.array_equal(online[0], everything[row])
        crossed += int(stamps[end_row - L + 1] // DAY != stamps[end_row] // DAY)
        zero_volume += int((frame["volume"].to_numpy()[end_row - L + 1 : end_row + 1] == 0).any())
    assert crossed >= 5  # the rows really include windows over 00:00 UTC ...
    assert zero_volume >= 5  # ... and windows with zero volume
