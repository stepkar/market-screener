"""Тесты для core.protocols."""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
import numpy.typing as npt
import pandas as pd

from ms_trend.core.domain import DecisionResult, ModelResult, Prediction
from ms_trend.core.protocols import (
    Clock,
    HistoryProvider,
    Labeler,
    Model,
    Publisher,
    Tracker,
    WindowFeatureBuilder,
)
from ms_trend.core.types import (
    DirectionState,
    ModelVersion,
    ResultStatus,
    Symbol,
    Task,
    Timeframe,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import JsonValue


class DummyBuilder:
    @property
    def name(self) -> str:
        return "dummy"

    @property
    def version(self) -> str:
        return "v1"

    @property
    def window_length(self) -> int:
        return 4

    @property
    def feature_names(self) -> tuple[str, ...]:
        return ("a", "b")

    def build(self, windows: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
        return np.zeros((*windows.shape[:-2], 2), dtype=np.float32)

    def schema(self) -> Mapping[str, object]:
        return {"name": "dummy"}

    def schema_hash(self) -> str:
        return "h"


class DummyLabeler:
    @property
    def task(self) -> Task:
        return Task.DIRECTION_STATE

    @property
    def availability_lag_bars(self) -> int:
        return 1

    def label(self, bars: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "label": pd.Series(pd.NA, index=bars.index, dtype="Int8"),
                "event_ts": pd.NaT,
                "label_available_ts": pd.NaT,
                "undefined_reason": "x",
            }
        )


class DummyModel:
    @property
    def task(self) -> Task:
        return Task.DIRECTION_STATE

    @property
    def classes_(self) -> tuple[int, ...]:
        return (-1, 0, 1)

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        return self

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:  # noqa: N803
        return np.full((len(X), 3), 1 / 3, dtype=np.float32)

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
        self.published: list[ModelResult | DecisionResult] = []
        self.closed = False

    async def publish(self, result: ModelResult | DecisionResult) -> None:
        self.published.append(result)

    async def aclose(self) -> None:
        self.closed = True


class DummyHistory:
    def fetch(self, symbol: Symbol, start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
        return pd.DataFrame()


class DummyClock:
    def now(self) -> dt.datetime:
        return dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


class Empty:
    pass


class MissingMethod:
    """Реализует всё требуемое для Model, кроме ``save``."""

    task = Task.DIRECTION_STATE
    classes_ = (0, 1)

    def fit(self) -> None: ...
    def predict_proba(self) -> None: ...

    @classmethod
    def load(cls) -> None: ...


def test_window_feature_builder_conforms() -> None:
    builder: WindowFeatureBuilder = DummyBuilder()
    assert isinstance(builder, WindowFeatureBuilder)
    out = builder.build(np.zeros((5, 4, 6)))
    assert out.shape == (5, 2)
    assert out.dtype == np.float32
    assert builder.schema_hash() == "h"
    assert builder.feature_names == ("a", "b")
    assert (builder.name, builder.version, builder.window_length) == ("dummy", "v1", 4)
    assert builder.schema() == {"name": "dummy"}


def test_labeler_conforms() -> None:
    labeler: Labeler = DummyLabeler()
    assert isinstance(labeler, Labeler)
    out = labeler.label(pd.DataFrame({"a": [1.0, 2.0]}))
    assert {"label", "event_ts", "label_available_ts", "undefined_reason"} <= set(out.columns)
    assert labeler.task is Task.DIRECTION_STATE
    assert labeler.availability_lag_bars == 1


def test_model_conforms(tmp_path: Path) -> None:
    model: Model = DummyModel()
    assert isinstance(model, Model)
    assert not hasattr(model, "warmup")
    x = np.zeros((3, 2), dtype=np.float32)
    assert model.fit(x, np.zeros(3, dtype=np.int8)) is model
    assert model.predict_proba(x).shape == (3, len(model.classes_))
    assert model.task is Task.DIRECTION_STATE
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
    now = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    result = ModelResult(
        task=Task.DIRECTION_STATE,
        symbol=Symbol("X"),
        timeframe=Timeframe.M1,
        window_end_ts=now,
        generated_at=now,
        status=ResultStatus.OK,
        reason=None,
        prediction=Prediction(
            task=Task.DIRECTION_STATE,
            label=DirectionState.NEUTRAL,
            probabilities={"SELL_HOLD": 0.0, "NEUTRAL": 1.0, "BUY_HOLD": 0.0},
            confidence=1.0,
        ),
        model_version=ModelVersion("v"),
    )

    async def run() -> None:
        await publisher.publish(result)
        await publisher.aclose()

    asyncio.run(run())
    assert isinstance(publisher, DummyPublisher)
    assert publisher.published == [result]
    assert publisher.closed


def test_history_provider_and_clock_conform() -> None:
    history: HistoryProvider = DummyHistory()
    clock: Clock = DummyClock()
    assert isinstance(history, HistoryProvider)
    assert isinstance(clock, Clock)
    now = clock.now()
    assert history.fetch(Symbol("X"), now, now).empty
    assert now.tzinfo is not None


def test_non_conforming_objects_fail_isinstance() -> None:
    for proto in (
        WindowFeatureBuilder,
        Labeler,
        Model,
        Tracker,
        Publisher,
        HistoryProvider,
        Clock,
    ):
        assert not isinstance(Empty(), proto)
    assert not isinstance(MissingMethod(), Model)
    assert not isinstance(DummyBuilder(), Labeler)
    assert not isinstance(DummyClock(), HistoryProvider)
