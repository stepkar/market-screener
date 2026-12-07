"""Tests for core.errors and core.logging."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest

from ms_trend.core import errors
from ms_trend.core.logging import configure_logging
from ms_trend.core.types import Task, Timeframe

if TYPE_CHECKING:
    from collections.abc import Iterator


def test_hierarchy() -> None:
    for cls in (
        errors.ConfigError,
        errors.DataValidationError,
        errors.InsufficientHistoryError,
        errors.LeakageError,
        errors.ContractError,
        errors.ModelIncompatibleError,
        errors.ContractError,
        errors.ModelIncompatibleError,
        errors.ArtifactError,
        errors.ModelNotFoundError,
        errors.PublishError,
    ):
        assert issubclass(cls, errors.MarketScreenerError)
    assert issubclass(errors.ModelNotFoundError, errors.ArtifactError)
    assert issubclass(errors.ModelIncompatibleError, errors.ArtifactError)
    assert not issubclass(errors.ContractError, errors.ArtifactError)
    assert issubclass(errors.ModelIncompatibleError, errors.ArtifactError)
    assert not issubclass(errors.ContractError, errors.ArtifactError)
    assert not issubclass(errors.PublishError, errors.ArtifactError)


def test_insufficient_history() -> None:
    err = errors.InsufficientHistoryError(required=100, available=42)
    assert (err.required, err.available) == (100, 42)
    assert "100" in str(err)
    assert "42" in str(err)


def test_model_not_found() -> None:
    err = errors.ModelNotFoundError(Task.TURN_DETECTION, Timeframe.H4)
    assert err.task is Task.TURN_DETECTION
    assert err.timeframe is Timeframe.H4
    assert "turn_detection" in str(err)
    assert "4h" in str(err)
    with pytest.raises(errors.ArtifactError):
        raise err


@pytest.fixture
def clean_root_logger() -> Iterator[logging.Logger]:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield root
    root.handlers[:] = handlers
    root.setLevel(level)


def _ours(root: logging.Logger) -> list[logging.Handler]:
    return [h for h in root.handlers if h.get_name() == "ms_trend_stream"]


def test_configure_logging_idempotent(clean_root_logger: logging.Logger) -> None:
    root = clean_root_logger
    configure_logging("INFO")
    configure_logging("INFO")
    configure_logging("DEBUG")
    assert len(_ours(root)) == 1
    assert root.level == logging.DEBUG
    handler = _ours(root)[0]
    assert handler.level == logging.DEBUG
    assert handler.formatter is not None
    assert handler.formatter._fmt == "%(asctime)s %(levelname)s %(name)s: %(message)s"
