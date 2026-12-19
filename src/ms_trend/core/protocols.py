"""Structural interfaces between project layers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Self, runtime_checkable

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping
    from pathlib import Path

    import numpy as np
    import numpy.typing as npt
    import pandas as pd
    from pydantic import JsonValue

    from ms_trend.core.domain import DecisionResult, ModelResult
    from ms_trend.core.types import Symbol, Task


@runtime_checkable
class WindowFeatureBuilder(Protocol):
    """Builds model features from raw ``(L, 6)`` windows; same code for train and inference."""

    @property
    def name(self) -> str:
        """Feature set name."""
        ...

    @property
    def version(self) -> str:
        """Feature set version."""
        ...

    @property
    def window_length(self) -> int:
        """Number of bars ``L`` per window."""
        ...

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Output feature names in column order."""
        ...

    def build(self, windows: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
        """Map windows of shape ``(..., L, 6)`` to features of shape ``(..., F)``."""
        ...

    def schema(self) -> Mapping[str, object]:
        """Description of the feature schema."""
        ...

    def schema_hash(self) -> str:
        """Stable hash of the feature schema."""
        ...


@runtime_checkable
class Labeler(Protocol):
    """Target builder; may look into the future."""

    @property
    def task(self) -> Task:
        """Task this labeler serves."""
        ...

    @property
    def availability_lag_bars(self) -> int:
        """Bars after the label bar until the label is known."""
        ...

    def label(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Columns incl. ``label``, ``event_ts``, ``label_available_ts``, ``undefined_reason``."""
        ...


@runtime_checkable
class Model(Protocol):
    """Single model of one task."""

    @property
    def task(self) -> Task:
        """Task this model serves."""
        ...

    @property
    def classes_(self) -> tuple[int, ...]:
        """Class codes, in the column order of ``predict_proba``."""
        ...

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803  # sklearn convention
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Fit and return self."""
        ...

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:  # noqa: N803  # sklearn convention
        """Probabilities of shape ``(len(X), len(classes_))``."""
        ...

    def save(self, path: Path) -> None:
        """Persist to ``path``."""
        ...

    @classmethod
    def load(cls, path: Path) -> Self:
        """Restore from ``path``."""
        ...


@runtime_checkable
class Tracker(Protocol):
    """Experiment tracking sink."""

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Attach tags to the current run."""
        ...

    def log_params(self, params: Mapping[str, JsonValue]) -> None:
        """Log run parameters."""
        ...

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Log metrics, optionally at a step."""
        ...

    def log_artifact(self, path: Path) -> None:
        """Upload a file as an artifact."""
        ...


@runtime_checkable
class Publisher(Protocol):
    """Outbound result sink."""

    async def publish(self, result: ModelResult | DecisionResult) -> None:
        """Publish one result; raise ``PublishError`` on failure."""
        ...

    async def aclose(self) -> None:
        """Release resources."""
        ...


@runtime_checkable
class HistoryProvider(Protocol):
    """Source of historical minute bars."""

    def fetch(self, symbol: Symbol, start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
        """MarketBars of ``symbol`` between ``start`` and ``end``."""
        ...


@runtime_checkable
class Clock(Protocol):
    """Injectable time source."""

    def now(self) -> dt.datetime:
        """Current time, tz-aware UTC."""
        ...
