"""Structural interfaces between project layers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Self, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import numpy as np
    import numpy.typing as npt
    import pandas as pd
    from pydantic import JsonValue

    from ms_trend.core.config import FeatureBlockConfig
    from ms_trend.core.domain import AnalyticSignal


@runtime_checkable
class FeatureBlock(Protocol):
    """Causal feature transformer."""

    @property
    def name(self) -> str:
        """Unique block name."""
        ...

    @property
    def warmup(self) -> int:
        """Bars of history needed before the output is valid."""
        ...

    def transform(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Compute features; MUST be causal (row t uses rows <= t) and keep the input index."""
        ...

    def to_config(self) -> FeatureBlockConfig:
        """Config that reconstructs this block."""
        ...


@runtime_checkable
class Labeler(Protocol):
    """Target builder; may look into the future."""

    @property
    def lookahead(self) -> int:
        """Bars of future data needed per label (purge size)."""
        ...

    def label(self, bars: pd.DataFrame) -> pd.Series:
        """Nullable ``Int8`` labels aligned to ``bars``; ``<NA>`` where undefined."""
        ...


@runtime_checkable
class Model(Protocol):
    """Single models, ensembles and cascades all implement this."""

    @property
    def classes_(self) -> Sequence[int]:
        """Class labels, in the column order of ``predict_proba``."""
        ...

    @property
    def warmup(self) -> int:
        """Bars of history needed before predictions are valid."""
        ...

    def fit(
        self,
        X: pd.DataFrame,  # noqa: N803  # sklearn convention
        y: pd.Series,
        *,
        eval_set: tuple[pd.DataFrame, pd.Series] | None = None,
        sample_weight: pd.Series | None = None,
    ) -> Self:
        """Fit and return self."""
        ...

    def predict_proba(self, X: pd.DataFrame) -> npt.NDArray[np.float32]:  # noqa: N803  # sklearn convention
        """Probabilities of shape ``(len(X), len(classes_))``; NaN rows where warmup is unmet."""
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
    """Outbound signal sink."""

    async def publish(self, signal: AnalyticSignal) -> None:
        """Publish one signal; raise ``PublishError`` on failure."""
        ...

    async def aclose(self) -> None:
        """Release resources."""
        ...
