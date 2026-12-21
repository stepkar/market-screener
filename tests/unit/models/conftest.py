"""Фикстуры тестов моделей направления: кешированная цепочка фикстур и синтетика.

Цепочка один раз за сессию прогоняет ``fixtures/raw/sample_minutes.csv`` через clean ->
sampler -> labels -> examples -> матрицу фичей -> split (``build_chain`` делает то же
для других сырых минуток). Тесты не должны менять возвращаемые фикстурами объекты: перед
порчей или правкой нужно делать копию.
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
    """Сырые минутки ``csv`` -> clean -> метки -> примеры -> фичи -> матрица и сплит."""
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
    """``build_chain(csv, root)``: полная цепочка для других сырых минуток, как (matrix, split)."""

    def build(csv: Path, root: Path) -> tuple[DirectionMatrix, SplitResult]:
        chain = _build_chain(csv, root)
        return chain.matrix, chain.split

    return build


@pytest.fixture(scope="session")
def clean_frames(_chain: _Chain) -> dict[str, pd.DataFrame]:
    """Результат ``read_clean`` по фикстурным минуткам (timestamps как datetime)."""
    return _chain.clean


@pytest.fixture(scope="session")
def example_frame(_chain: _Chain) -> pd.DataFrame:
    """``build_examples().frame``: symbol, timestamp, label, label_available_ts."""
    return _chain.examples


@pytest.fixture(scope="session")
def features_root(_chain: _Chain) -> Path:
    """Корень хранилища фичей (``<root>/1m/v1/<SYMBOL>.parquet``)."""
    return _chain.features_root


@pytest.fixture(scope="session")
def feature_config(_chain: _Chain) -> FeatureSetConfig:
    return _chain.config


@pytest.fixture(scope="session")
def direction_matrix(_chain: _Chain) -> DirectionMatrix:
    """Объединённая матрица по всем примерам."""
    return _chain.matrix


@pytest.fixture(scope="session")
def direction_split(_chain: _Chain) -> SplitResult:
    """Долевой сплит примеров (60/15/25), все классы есть в train и val."""
    return _chain.split


@pytest.fixture(scope="session")
def feature_schema(_chain: _Chain) -> dict[str, Any]:
    """``build_feature_schema`` для набора фичей по умолчанию."""
    return _chain.schema


@pytest.fixture(scope="session")
def label_definition(_chain: _Chain) -> dict[str, Any]:
    return _chain.definition


@pytest.fixture(scope="session")
def make_xy() -> Callable[..., tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    """``make_xy(n=3000, seed=0)``: float32 ``X (n, 6)`` и int8 ``y`` с обучаемым сигналом."""

    def factory(n: int = 3000, seed: int = 0) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, 6)).astype(np.float32)
        score = x[:, 0] + 0.5 * x[:, 1] + rng.normal(scale=0.7, size=n)
        y = np.where(score > 0.6, 1, np.where(score < -0.6, -1, 0)).astype(np.int8)
        return x, y

    return factory


@pytest.fixture(scope="session")
def validated_window() -> Callable[..., tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    """``validated_window(frame, end_row)``: JSON-конверт -> ``WindowValidator`` -> батч и end_ts.

    ``frame`` — один символ из очищенных минуток с ``timestamp`` в int64 мс; окно берётся из
    64 строк, заканчивающихся в ``end_row``. Это онлайн-путь окна к построителю фичей.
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
