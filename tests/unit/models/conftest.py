"""Fixtures of the direction-model tests: one cached fixture chain and small synthetic data.

The chain runs ``fixtures/raw/sample_minutes.csv`` through clean -> sampler -> labels -> examples
-> feature matrix -> split once per session (``build_chain`` runs it for other raw minutes). Tests
must not change what these fixtures return; they copy before they poison or edit.
"""

from __future__ import annotations

import datetime as dt
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from ms_trend.core.config import (
    DirectionStateLabelerConfig,
    FeatureSetConfig,
    SplitConfig,
    load_config,
)
from ms_trend.data.clean import build_clean, read_clean
from ms_trend.data.sampling import build_sample_index
from ms_trend.data.splits import build_examples, build_split
from ms_trend.features.schema import build_feature_schema
from ms_trend.features.store import build_feature_dataset
from ms_trend.features.window import default_config
from ms_trend.labels.definition import build_direction_definition
from ms_trend.labels.direction_state import build_direction_labels_by_symbol
from ms_trend.models.dataset import DirectionMatrix, load_feature_matrix

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from ms_trend.data.splits import SplitResult

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
SPLIT_CONFIG = ROOT / "configs" / "split.fixtures.yaml"
STAMP = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.UTC)


@dataclass(frozen=True, eq=False)
class _Chain:
    clean: dict[str, pd.DataFrame]
    examples: pd.DataFrame
    features_root: Path
    config: FeatureSetConfig
    matrix: DirectionMatrix
    split: SplitResult
    schema: dict[str, Any]
    definition: dict[str, Any]
    labeler: DirectionStateLabelerConfig


def _build_chain(csv: Path, root: Path) -> _Chain:
    """Raw minutes ``csv`` -> clean -> labels -> examples -> features -> matrix and split."""
    raw = root / "raw"
    raw.mkdir(parents=True)
    shutil.copyfile(csv, raw / "sample_minutes.csv")
    build_clean(
        raw,
        out_dir=root / "clean" / "v1",
        manifest_out=root / "clean-v1.json",
        allow_schema_diff=True,
        created_at=STAMP,
        code_version="test",
    )
    clean = read_clean(root / "clean" / "v1", manifest=root / "clean-v1.json")
    labeler = DirectionStateLabelerConfig(kind="direction_state")
    labels = build_direction_labels_by_symbol(clean, labeler)
    examples = build_examples(build_sample_index(clean), labels).frame
    split = build_split(
        examples, load_config(SPLIT_CONFIG, SplitConfig), labeler_purge_bars=labeler.purge_bars
    )
    build_feature_dataset(
        root / "clean" / "v1",
        out_root=root / "features",
        manifest_out=root / "features.json",
        schema_out=root / "feature-schema.json",
        clean_manifest=root / "clean-v1.json",
        created_at=STAMP,
        code_version="test",
    )
    config = default_config()
    return _Chain(
        clean=clean,
        examples=examples,
        features_root=root / "features",
        config=config,
        matrix=load_feature_matrix(root / "features", examples, config),
        split=split,
        schema=build_feature_schema(config),
        definition=build_direction_definition(labeler, code_version="test").model_dump(mode="json"),
        labeler=labeler,
    )


@pytest.fixture(scope="session")
def _chain(tmp_path_factory: pytest.TempPathFactory) -> _Chain:
    return _build_chain(SAMPLE, tmp_path_factory.mktemp("direction-chain"))


@pytest.fixture(scope="session")
def build_chain() -> Callable[[Path, Path], tuple[DirectionMatrix, SplitResult]]:
    """``build_chain(csv, root)``: the whole chain for other raw minutes, as (matrix, split)."""

    def build(csv: Path, root: Path) -> tuple[DirectionMatrix, SplitResult]:
        chain = _build_chain(csv, root)
        return chain.matrix, chain.split

    return build


@pytest.fixture(scope="session")
def clean_frames(_chain: _Chain) -> dict[str, pd.DataFrame]:
    """``read_clean`` of the fixture minutes (timestamps are datetimes)."""
    return _chain.clean


@pytest.fixture(scope="session")
def example_frame(_chain: _Chain) -> pd.DataFrame:
    """``build_examples().frame``: symbol, timestamp, label, label_available_ts."""
    return _chain.examples


@pytest.fixture(scope="session")
def features_root(_chain: _Chain) -> Path:
    """Root of the feature store (``<root>/1m/v1/<SYMBOL>.parquet``)."""
    return _chain.features_root


@pytest.fixture(scope="session")
def feature_config(_chain: _Chain) -> FeatureSetConfig:
    return _chain.config


@pytest.fixture(scope="session")
def direction_matrix(_chain: _Chain) -> DirectionMatrix:
    """The joined matrix of every example."""
    return _chain.matrix


@pytest.fixture(scope="session")
def direction_split(_chain: _Chain) -> SplitResult:
    """Fraction split of the examples (60/15/25), every class in train and val."""
    return _chain.split


@pytest.fixture(scope="session")
def feature_schema(_chain: _Chain) -> dict[str, Any]:
    """``build_feature_schema`` of the default feature set."""
    return _chain.schema


@pytest.fixture(scope="session")
def label_definition(_chain: _Chain) -> dict[str, Any]:
    return _chain.definition


@pytest.fixture(scope="session")
def make_xy() -> Callable[..., tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    """``make_xy(n=3000, seed=0)``: float32 ``X (n, 6)`` and int8 ``y`` with a learnable signal."""

    def factory(n: int = 3000, seed: int = 0) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, 6)).astype(np.float32)
        score = x[:, 0] + 0.5 * x[:, 1] + rng.normal(scale=0.7, size=n)
        y = np.where(score > 0.6, 1, np.where(score < -0.6, -1, 0)).astype(np.int8)
        return x, y

    return factory


@pytest.fixture(scope="session")
def validated_window() -> Callable[..., tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    """``validated_window(frame, end_row)``: JSON envelope -> ``WindowValidator`` -> batch, end ts.

    ``frame`` is one symbol of the clean minutes with ``timestamp`` as int64 ms; the window is the
    64 rows ending at ``end_row``. This is the online route of a window to the feature builder.
    """
    import json  # noqa: PLC0415

    from ms_trend.core.types import DS_COLUMNS  # noqa: PLC0415
    from ms_trend.service.clock import FixedClock, ms_to_datetime  # noqa: PLC0415
    from ms_trend.service.validator import WindowValidator  # noqa: PLC0415

    minute, length = 60_000, 64

    def route(
        frame: pd.DataFrame, end_row: int
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        symbol = str(frame["symbol"].iloc[0])
        first = end_row - (length - 1)
        end_ts = int(frame["timestamp"].iloc[end_row])
        envelope = {
            "contractVersion": "model-window-64x6-v1",
            "timeframe": "1m",
            "lookbackSteps": length,
            "featureColumns": list(DS_COLUMNS),
            "generatedAt": ms_to_datetime(end_ts + minute).isoformat().replace("+00:00", "Z"),
            "items": [
                {
                    "symbol": symbol,
                    "state": "READY",
                    "reason": None,
                    "pointsCollected": length,
                    "expectedPoints": length,
                    "windowStartTimestamp": int(frame["timestamp"].iloc[first]),
                    "windowEndTimestamp": end_ts,
                    "features": frame.iloc[first : end_row + 1][list(DS_COLUMNS)]
                    .to_numpy()
                    .tolist(),
                }
            ],
        }
        validator = WindowValidator(
            allowed_symbols=[symbol],
            max_staleness_s=900,
            clock=FixedClock(ms_to_datetime(end_ts + minute)),
        )
        verdict = validator.validate_envelope(json.dumps(envelope)).verdicts[0]
        assert verdict.ok, verdict.detail
        assert verdict.window is not None
        return verdict.window.as_batch(), np.array(
            [verdict.window.meta.window_end_ts_ms], dtype=np.int64
        )

    return route
