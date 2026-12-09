"""Project exception hierarchy."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from ms_trend.core.types import Task, Timeframe


class MarketScreenerError(Exception):
    """Base class for all project errors."""


class ConfigError(MarketScreenerError):
    """Invalid or unreadable configuration."""


class DataValidationError(MarketScreenerError):
    """Input data violates a contract."""


class InsufficientHistoryError(MarketScreenerError):
    """Not enough bars to compute features or predictions."""

    def __init__(self, required: int, available: int) -> None:
        self.required = required
        self.available = available
        super().__init__(f"insufficient history: required {required} bars, available {available}")


class ContractError(MarketScreenerError):
    """Message or artifact violates a versioned contract."""


class LeakageError(MarketScreenerError):
    """Look-ahead leakage detected."""


class ArtifactError(MarketScreenerError):
    """Model artifact problem."""


class ArtifactExistsError(ArtifactError):
    """A version directory with the same content hash already exists (versions are immutable)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"artifact already exists: {path}")


class ModelIncompatibleError(ArtifactError):
    """Model artifact is incompatible with the running code or feature schema."""


class ModelNotFoundError(ArtifactError):
    """No model artifact for the requested task and timeframe."""

    def __init__(self, task: Task, timeframe: Timeframe) -> None:
        self.task = task
        self.timeframe = timeframe
        super().__init__(f"model not found: task={task.value} timeframe={timeframe.value}")


class PublishError(MarketScreenerError):
    """Failed to publish a signal."""
