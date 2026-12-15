"""The whole direction path: window -> features -> model -> calibration -> post-processing.

The online route (JSON envelope -> ``WindowValidator`` -> ``position_features`` -> artifact model
-> calibrator from the manifest -> post-processor from the manifest) must give, bit for bit, what
the offline route gives for the same minute (rows of the stored feature matrix).
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from ms_trend.core.config import ModelSpec
from ms_trend.core.errors import (
    ArtifactError,
    ConfigError,
    DataValidationError,
    ModelIncompatibleError,
)
from ms_trend.features.schema import schema_hash
from ms_trend.features.window import build_window_features
from ms_trend.models.artifact import canonical_json_sha256, load_artifact
from ms_trend.models.calibration import (
    IdentityCalibrator,
    IsotonicCalibrator,
    TemperatureCalibrator,
)
from ms_trend.models.direction_head import DirectionHead, max_positions, position_features
from ms_trend.models.export import write_direction_artifact
from ms_trend.models.postprocess import Postprocessor, position_index
from ms_trend.models.training import train_direction

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pandas as pd

    from ms_trend.core.config import FeatureSetConfig
    from ms_trend.data.splits import SplitResult
    from ms_trend.models.dataset import DirectionMatrix

Array = np.ndarray[Any, Any]
MINUTE = 60_000
DAY = 86_400_000
L = 64
STAMP = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.UTC)
K = 5
CALIBRATION = TemperatureCalibrator(0.4)  # sharpens: the fixture models are weak
PROCESSOR = Postprocessor("ema", K, 0.5, 2)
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
OUTPUTS = (
    "labels",
    "raw_labels",
    "proba",
    "last_proba",
    "model_proba",
    "confidence",
    "abstained",
    "unconfirmed",
)
DATA_INFO: dict[str, Any] = {
    "dataset_manifest_sha256": None,
    "derived_manifest_ids": [],
    "periods": {},
}


@dataclass(frozen=True, eq=False)
class Built:
    trained: DirectionHead  # head around the model object that was fitted
    loaded: DirectionHead  # head around the artifact loaded back from disk
    path: Path


@pytest.fixture(scope="module")
def built(  # noqa: PLR0913, PLR0917  # fixtures
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    feature_schema: dict[str, Any],
    label_definition: dict[str, Any],
    feature_config: FeatureSetConfig,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Built]:
    out: dict[str, Built] = {}
    for kind, spec in SPECS.items():
        model = train_direction(direction_matrix, direction_split, spec).model
        path = write_direction_artifact(
            tmp_path_factory.mktemp(f"head-{kind}"),
            model,
            feature_schema=feature_schema,
            label_definition=label_definition,
            created_at=STAMP,
            code_version="test",
            data_info=DATA_INFO,
            metrics={},
            calibration=CALIBRATION.to_json(),
            postprocess=PROCESSOR.to_json(),
        )
        loaded = load_artifact(
            path, expected_feature_schema_hash=canonical_json_sha256(feature_schema)
        )
        out[kind] = Built(
            trained=DirectionHead(model, CALIBRATION, PROCESSOR, feature_config),
            loaded=DirectionHead.from_artifact(loaded, feature_config),
            path=path,
        )
    return out


def _picked(matrix: DirectionMatrix, complete: Array) -> Array:
    """Complete rows: windows over 00:00 UTC, windows with zero volume, and random ones."""
    rng = np.random.default_rng(8)
    rows = np.flatnonzero(complete)
    crossing = rows[matrix.timestamps[rows] % DAY < (L - 1) * MINUTE]
    zero_share = matrix.X[rows, matrix.feature_names.index("zero_volume_share")]
    zeros = rows[zero_share > 0.0]
    return np.unique(
        np.concatenate(
            [
                rng.choice(crossing, 10, replace=False),
                rng.choice(zeros, 10, replace=False),
                rng.choice(rows, 20, replace=False),
            ]
        )
    )


def _online(
    matrix: DirectionMatrix,
    row: int,
    frames: dict[str, pd.DataFrame],
    route: Callable[..., tuple[Array, Array]],
) -> tuple[Array, Array]:
    symbol = str(matrix.keys["symbol"].iloc[row])
    frame = frames[symbol]
    stamps = frame["timestamp"].dt.as_unit("ms").astype("int64").to_numpy()
    end_row = int(np.searchsorted(stamps, matrix.timestamps[row]))
    assert stamps[end_row] == matrix.timestamps[row]
    return route(frame.assign(timestamp=stamps), end_row)


def test_position_features_equal_the_stored_rows_of_those_minutes(
    direction_matrix: DirectionMatrix,
    clean_frames: dict[str, pd.DataFrame],
    feature_config: FeatureSetConfig,
    validated_window: Callable[..., tuple[Array, Array]],
) -> None:
    """The k features computed from one window are the stored rows of the k last minutes."""
    matrix = direction_matrix
    symbols = matrix.keys["symbol"].astype(str).to_numpy()
    index, complete = position_index(symbols, matrix.timestamps, 9)
    rows = _picked(matrix, complete)
    for row in rows:
        batch, end_ts = _online(matrix, int(row), clean_frames, validated_window)
        features = position_features(batch, end_ts, 9, feature_config)
        assert features.dtype == np.float32
        assert features.shape == (1, 9, matrix.X.shape[1])
        for j in range(9):
            assert np.array_equal(features[0, j], matrix.X[index[row, j]]), (row, j)


@pytest.mark.parametrize("kind", ["lightgbm", "logreg"])
def test_online_artifact_path_equals_offline_matrix_rows_bit_for_bit(
    kind: str,
    built: dict[str, Built],
    direction_matrix: DirectionMatrix,
    clean_frames: dict[str, pd.DataFrame],
    validated_window: Callable[..., tuple[Array, Array]],
) -> None:
    matrix = direction_matrix
    symbols = matrix.keys["symbol"].astype(str).to_numpy()
    trained, loaded = built[kind].trained, built[kind].loaded
    offline = trained.predict_matrix(matrix.X, symbols, matrix.timestamps)
    from_artifact = loaded.predict_matrix(matrix.X, symbols, matrix.timestamps)
    assert np.array_equal(offline.rows, from_artifact.rows)  # the loaded model is the trained one
    for name in OUTPUTS:
        assert np.array_equal(getattr(offline.output, name), getattr(from_artifact.output, name))
    position = {int(r): i for i, r in enumerate(offline.rows)}
    out = offline.output
    by_outcome = [
        offline.rows[np.flatnonzero(mask)[:6]]
        for mask in (out.unconfirmed, out.abstained, out.labels != 0)
    ]
    picked = np.unique(np.concatenate([_picked(matrix, offline.complete), *by_outcome]))
    assert len(picked) >= 25
    seen = {"abstained": 0, "unconfirmed": 0, "buy_sell": 0}
    for row in picked:
        batch, end_ts = _online(matrix, int(row), clean_frames, validated_window)
        online = loaded.predict_windows(batch, end_ts)
        i = position[int(row)]
        for name in OUTPUTS:
            assert np.array_equal(getattr(online, name)[0], getattr(out, name)[i]), (name, int(row))
        assert online.model_proba is not None
        assert np.array_equal(
            online.model_proba[0], loaded.model.predict_proba(matrix.X[row : row + 1])[0]
        )
        seen["abstained"] += int(online.abstained[0])
        seen["unconfirmed"] += int(online.unconfirmed[0])
        seen["buy_sell"] += int(online.labels[0] != 0)
    # every kind of outcome is among the compared rows, so the parity is not trivial
    assert all(count > 0 for count in seen.values()), seen
    assert len(np.unique(out.labels)) == 3


def test_the_loaded_head_reads_calibrator_and_postprocessor_from_the_manifest(
    built: dict[str, Built],
) -> None:
    head = built["logreg"].loaded
    assert head.calibrator == CALIBRATION
    assert head.postprocessor == PROCESSOR
    manifest = json.loads((built["logreg"].path / "model-manifest.json").read_text())
    assert manifest["calibration"] == CALIBRATION.to_json()
    assert manifest["postprocess"] == PROCESSOR.to_json()


def test_warmup_rows_are_not_predicted_offline_but_defined_online(
    built: dict[str, Built],
    direction_matrix: DirectionMatrix,
    clean_frames: dict[str, pd.DataFrame],
    validated_window: Callable[..., tuple[Array, Array]],
) -> None:
    """The first k-1 sample rows of a segment lack stored neighbours; online still decides."""
    matrix, head = direction_matrix, built["logreg"].loaded
    symbols = matrix.keys["symbol"].astype(str).to_numpy()
    prediction = head.predict_matrix(matrix.X, symbols, matrix.timestamps)
    incomplete = np.flatnonzero(~prediction.complete)
    assert len(incomplete) > 0
    assert not np.isin(incomplete, prediction.rows).any()
    assert len(prediction.rows) == prediction.complete.sum() == len(prediction.output)
    rng = np.random.default_rng(1)
    for row in rng.choice(incomplete, 12, replace=False):
        batch, end_ts = _online(matrix, int(row), clean_frames, validated_window)
        online = head.predict_windows(batch, end_ts)
        assert online.labels[0] in (-1, 0, 1)
        assert np.isfinite(online.proba).all()
        assert online.proba[0].sum() == pytest.approx(1.0)
        # the same minute seen from the window of the row itself is the whole definition
        again = head.predict_windows(batch.copy(), end_ts.copy())
        assert np.array_equal(again.proba, online.proba)


def test_the_online_result_depends_on_the_window_only(
    built: dict[str, Built],
    direction_matrix: DirectionMatrix,
    clean_frames: dict[str, pd.DataFrame],
    validated_window: Callable[..., tuple[Array, Array]],
) -> None:
    """Stateless: other windows before, in a batch, or in another order change nothing."""
    matrix, head = direction_matrix, built["lightgbm"].loaded
    rows = np.random.default_rng(2).choice(len(matrix), 8, replace=False)
    routed = [_online(matrix, int(r), clean_frames, validated_window) for r in rows]
    windows = np.concatenate([w for w, _ in routed])
    stamps = np.concatenate([t for _, t in routed])
    batch = head.predict_windows(windows, stamps)
    for i in reversed(range(len(rows))):
        alone = head.predict_windows(windows[i : i + 1], stamps[i : i + 1])
        assert np.array_equal(alone.proba[0], batch.proba[i])
        assert alone.labels[0] == batch.labels[i]
        assert alone.abstained[0] == batch.abstained[i]


def test_features_of_a_position_ignore_everything_after_it(
    direction_matrix: DirectionMatrix,
    clean_frames: dict[str, pd.DataFrame],
    feature_config: FeatureSetConfig,
    validated_window: Callable[..., tuple[Array, Array]],
) -> None:
    """Changing rows after position t of the window leaves the features of t untouched."""
    matrix = direction_matrix
    symbols = matrix.keys["symbol"].astype(str).to_numpy()
    _, complete = position_index(symbols, matrix.timestamps, K)
    row = int(np.flatnonzero(complete)[40])
    batch, end_ts = _online(matrix, row, clean_frames, validated_window)
    base = position_features(batch, end_ts, K, feature_config)
    changed = batch.copy()
    changed[0, -1, :] = changed[0, -1, :] * 1.07  # only the last row (the window end)
    after = position_features(changed, end_ts, K, feature_config)
    assert np.array_equal(after[0, : K - 1], base[0, : K - 1])  # earlier positions: unchanged
    assert not np.array_equal(after[0, K - 1], base[0, K - 1])  # the end position moved


def test_head_and_position_checks(
    built: dict[str, Built],
    feature_config: FeatureSetConfig,
    direction_matrix: DirectionMatrix,
) -> None:
    assert max_positions(feature_config) == 17
    model = built["logreg"].trained.model
    short = feature_config.model_copy(update={"window_length": 56})
    assert max_positions(short) == 9
    with pytest.raises(ModelIncompatibleError, match="k=13"):
        DirectionHead(model, IdentityCalibrator(), Postprocessor("ema", 13, 0.0, 1), short)
    windows = np.ones((1, L, 6))
    stamps = np.array([DAY], dtype=np.int64)
    with pytest.raises(ConfigError, match="k must be"):
        position_features(windows, stamps, 0, feature_config)
    with pytest.raises(ConfigError, match="k must be"):
        position_features(windows, stamps, 18, feature_config)
    with pytest.raises(ConfigError, match="windows must be"):
        position_features(windows[:, :32], stamps, 2, feature_config)
    lagged = feature_config.model_copy(update={"rd_lag_bars": 1})  # same names, other numbers
    with pytest.raises(ModelIncompatibleError, match="feature config differs"):
        DirectionHead.from_artifact(
            load_artifact(built["logreg"].path, expected_feature_schema_hash=None), lagged
        )
    other = feature_config.model_copy(update={"groups": ("returns",)})
    loaded = load_artifact(
        built["logreg"].path,
        expected_feature_schema_hash=None,
    )
    with pytest.raises(ModelIncompatibleError, match="feature"):
        DirectionHead.from_artifact(loaded, other)
    assert direction_matrix.X.shape[0] > 0


# --------------------------------------------------------------------------- export and loader


def test_export_refuses_malformed_documents_before_writing_anything(
    built: dict[str, Built],
    feature_schema: dict[str, Any],
    label_definition: dict[str, Any],
    tmp_path: Path,
) -> None:
    model = built["logreg"].trained.model

    def write(**kwargs: Any) -> Path:
        return write_direction_artifact(
            tmp_path,
            model,  # type: ignore[arg-type]
            feature_schema=feature_schema,
            label_definition=label_definition,
            created_at=STAMP,
            code_version="test",
            data_info=DATA_INFO,
            metrics={},
            **kwargs,
        )

    with pytest.raises(ArtifactError, match="calibrator"):
        write(calibration={"method": "platt"})
    with pytest.raises(ArtifactError, match="postprocess"):
        write(postprocess={"smoothing": "ema", "k": 5})
    with pytest.raises(ArtifactError, match="postprocess"):
        write(postprocess={"smoothing": "ema", "k": 5, "tau_conf": 0.5, "n_confirm": 6})
    tight = {**feature_schema, "min_window_rows": 61}  # a feature set that reads 61 rows: k <= 4
    with pytest.raises(DataValidationError, match="needs more rows"):
        write_direction_artifact(
            tmp_path,
            model,  # type: ignore[arg-type]
            feature_schema=tight,
            label_definition=label_definition,
            created_at=STAMP,
            code_version="test",
            data_info=DATA_INFO,
            metrics={},
            postprocess=PROCESSOR.to_json(),
        )
    assert not any(tmp_path.iterdir())
    iso = IsotonicCalibrator(x=((0.0, 1.0),) * 3, y=((0.0, 1.0),) * 3)
    assert write(calibration=iso.to_json(), postprocess=PROCESSOR.to_json()).is_dir()


def test_the_loader_refuses_a_malformed_calibrator_or_postprocess(
    built: dict[str, Built],
    feature_schema: dict[str, Any],
    label_definition: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even if a bad document got past the writer, the loader checks it again."""
    from ms_trend.models import export  # noqa: PLC0415

    monkeypatch.setattr(export, "load_calibrator", lambda doc: None)
    monkeypatch.setattr(export, "_check_postprocess", lambda doc, schema: None)
    model = built["logreg"].trained.model
    expected = canonical_json_sha256(feature_schema)
    for index, extra in enumerate(
        (
            {"calibration": {"method": "platt"}},
            {"postprocess": {"smoothing": "ema", "k": 99, "tau_conf": 0.0, "n_confirm": 1}},
            {"postprocess": {"smoothing": "ema", "k": 5}},
        )
    ):
        path = write_direction_artifact(
            tmp_path / str(index),
            model,  # type: ignore[arg-type]
            feature_schema=feature_schema,
            label_definition=label_definition,
            created_at=STAMP,
            code_version="test",
            data_info=DATA_INFO,
            metrics={},
            **extra,
        )
        with pytest.raises(ArtifactError):
            load_artifact(path, expected_feature_schema_hash=expected)
    tight = {k: v for k, v in feature_schema.items() if k != "schema_hash"}
    tight["min_window_rows"] = 61  # a feature set that reads 61 rows leaves room for k <= 4
    tight["schema_hash"] = schema_hash(tight)  # a valid schema, so only the k check can fire
    path = write_direction_artifact(
        tmp_path / "tight",
        model,  # type: ignore[arg-type]
        feature_schema=tight,
        label_definition=label_definition,
        created_at=STAMP,
        code_version="test",
        data_info=DATA_INFO,
        metrics={},
        postprocess=PROCESSOR.to_json(),
    )
    with pytest.raises(ModelIncompatibleError, match="needs more rows"):
        load_artifact(path, expected_feature_schema_hash=canonical_json_sha256(tight))


# ------------------------------------------------------------------ positions vs the builder


def _series(n: int, seed: int, start_ts: int) -> tuple[Array, Array]:
    """A valid OHLCV + rd series over midnight with zero-volume minutes: ``(n, 6)`` and times."""
    rng = np.random.default_rng(seed)
    ts = start_ts + np.arange(n, dtype=np.int64) * MINUTE
    close = 100.0 * np.exp(np.cumsum(rng.normal(scale=1e-3, size=n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(scale=5e-4, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(scale=5e-4, size=n)))
    volume = rng.exponential(10.0, size=n) * (rng.random(n) > 0.3)
    steps = rng.normal(scale=0.2, size=n)
    steps[ts % DAY == 0] = 0.0
    rd = np.cumsum(steps)
    for i in np.flatnonzero(ts % DAY == 0):
        rd[i:] -= rd[i]  # the indicator restarts at 00:00 UTC
    return np.column_stack([rd, open_, high, low, close, volume]), ts


@pytest.mark.parametrize("lag", [0, 2])
def test_positions_equal_the_builder_on_the_earlier_windows_for_the_widest_k(
    lag: int, feature_config: FeatureSetConfig
) -> None:
    """For k = max_positions (the oldest position has exactly the rows the builder reads), with
    rd_lag_bars > 0, over 00:00 UTC and zero volume: position j of a window's features is the
    stored row of that minute, i.e. the builder on the 64-bar window that ends there."""
    config = feature_config.model_copy(update={"rd_lag_bars": lag})
    k = max_positions(config)
    assert k == 17 - lag
    series, ts = _series(260, seed=lag, start_ts=DAY * 100 - 120 * MINUTE)
    assert (ts % DAY == 0).sum() == 1
    ends = np.arange(L - 1, len(ts))
    windows = np.stack([series[e - (L - 1) : e + 1] for e in ends])
    stored = build_window_features(windows, ts[ends], config)  # what the feature store holds
    assert (windows[:, :, 5] == 0).any()
    for e in range(L - 1 + k - 1, len(ts)):
        window = windows[e - (L - 1)]
        got = position_features(window[None], ts[e : e + 1], k, config)[0]
        for j in range(k):
            minute = e - (k - 1 - j)
            assert np.array_equal(got[j], stored[minute - (L - 1)]), (e, j)
    crossing = [e for e in range(L - 1, len(ts)) if ts[e] - (L - 1) * MINUTE < ts[e] // DAY * DAY]
    assert len(crossing) >= k  # windows that contain the midnight were compared too
