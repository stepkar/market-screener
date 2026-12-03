"""Tests for core.protocols."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
import numpy.typing as npt
import pandas as pd

from ms_trend.core.config import FeatureBlockConfig
from ms_trend.core.domain import AnalyticSignal
from ms_trend.core.protocols import FeatureBlock, Labeler, Model, Publisher, Tracker
from ms_trend.core.types import Direction, ReversalType, SignalLabel, Symbol, Timeframe

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pydantic import JsonValue


class DummyBlock:
    @property
    def name(self) -> str:
        return "dummy"

    @property
    def warmup(self) -> int:
        return 0

    def transform(self, bars: pd.DataFrame) -> pd.DataFrame:
        return bars

    def to_config(self) -> FeatureBlockConfig:
        return FeatureBlockConfig(name=self.name)


class DummyLabeler:
    @property
    def lookahead(self) -> int:
        return 1

    def label(self, bars: pd.DataFrame) -> pd.Series:
        return pd.Series(pd.NA, index=bars.index, dtype="Int8")


class DummyModel:
    @property
    def classes_(self) -> Sequence[int]:
        return (0, 1)

    @property
    def warmup(self) -> int:
        return 0

    def fit(
        self,
        X: pd.DataFrame,  # noqa: N803
        y: pd.Series,
        *,
        eval_set: tuple[pd.DataFrame, pd.Series] | None = None,
        sample_weight: pd.Series | None = None,
    ) -> Self:
        return self

    def predict_proba(self, X: pd.DataFrame) -> npt.NDArray[np.float32]:  # noqa: N803
        return np.full((len(X), 2), 0.5, dtype=np.float32)

    def save(self, path: Path) -> None:
        path.write_text("dummy")

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls()


class DummyTracker:
    def __init__(self) -> None:
        self.metrics: dict[str, float] = {}

    def set_tags(self, tags: Mapping[str, str]) -> None:
        pass

    def log_params(self, params: Mapping[str, JsonValue]) -> None:
        pass

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        self.metrics.update(metrics)

    def log_artifact(self, path: Path) -> None:
        pass


class DummyPublisher:
    def __init__(self) -> None:
        self.published: list[AnalyticSignal] = []
        self.closed = False

    async def publish(self, signal: AnalyticSignal) -> None:
        self.published.append(signal)

    async def aclose(self) -> None:
        self.closed = True


class Empty:
    pass


class MissingMethod:
    """Has everything a Model needs except ``save``."""

    classes_ = (0, 1)
    warmup = 0

    def fit(self) -> None: ...
    def predict_proba(self) -> None: ...

    @classmethod
    def load(cls) -> None: ...


def test_feature_block_conforms() -> None:
    block: FeatureBlock = DummyBlock()
    assert isinstance(block, FeatureBlock)
    frame = pd.DataFrame({"a": [1.0]})
    assert block.transform(frame) is frame
    assert block.to_config().name == "dummy"


def test_labeler_conforms() -> None:
    labeler: Labeler = DummyLabeler()
    assert isinstance(labeler, Labeler)
    out = labeler.label(pd.DataFrame({"a": [1.0, 2.0]}))
    assert str(out.dtype) == "Int8"
    assert out.isna().all()


def test_model_conforms(tmp_path: Path) -> None:
    model: Model = DummyModel()
    assert isinstance(model, Model)
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    assert model.fit(frame, pd.Series([0, 1, 0])) is model
    proba = model.predict_proba(frame)
    assert proba.shape == (3, len(model.classes_))
    model.save(tmp_path / "m.txt")
    assert isinstance(type(model).load(tmp_path / "m.txt"), DummyModel)


def test_tracker_conforms() -> None:
    tracker: Tracker = DummyTracker()
    assert isinstance(tracker, Tracker)
    tracker.set_tags({"a": "b"})
    tracker.log_params({"p": [1, 2]})
    tracker.log_metrics({"m": 1.0}, step=1)
    tracker.log_artifact(Path("x"))


def test_publisher_conforms() -> None:
    publisher: Publisher = DummyPublisher()
    assert isinstance(publisher, Publisher)
    signal = AnalyticSignal(
        symbol=Symbol("X"),
        timeframe=Timeframe.M1,
        timestamp=pd.Timestamp("2024-01-01", tz="UTC").to_pydatetime(),
        direction=Direction.FLAT,
        direction_proba={Direction.DOWN: 0.0, Direction.FLAT: 1.0, Direction.UP: 0.0},
        reversal=ReversalType.NONE,
        reversal_proba=0.0,
        label=SignalLabel.NEUTRAL,
        confidence=1.0,
        model_versions={},
    )

    async def run() -> None:
        await publisher.publish(signal)
        await publisher.aclose()

    asyncio.run(run())
    assert isinstance(publisher, DummyPublisher)
    assert publisher.published == [signal]
    assert publisher.closed


def test_non_conforming_objects_fail_isinstance() -> None:
    for proto in (FeatureBlock, Labeler, Model, Tracker, Publisher):
        assert not isinstance(Empty(), proto)
    assert not isinstance(MissingMethod(), Model)
    assert not isinstance(DummyBlock(), Labeler)
