"""Tests for core.domain."""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import Any

import pytest

from ms_trend.core.domain import AnalyticSignal
from ms_trend.core.types import Direction, ReversalType, SignalLabel, Symbol, Timeframe

PROBA = {Direction.DOWN: 0.2, Direction.FLAT: 0.3, Direction.UP: 0.5}


def make(**overrides: Any) -> AnalyticSignal:  # test helper forwarding kwargs
    kwargs: dict[str, Any] = {
        "symbol": Symbol("BTCUSDT"),
        "timeframe": Timeframe.M15,
        "timestamp": dt.datetime(2024, 1, 1, 12, 0, tzinfo=dt.UTC),
        "direction": Direction.UP,
        "direction_proba": dict(PROBA),
        "reversal": ReversalType.NONE,
        "reversal_proba": 0.1,
        "label": SignalLabel.UP,
        "confidence": 0.5,
        "model_versions": {"direction/15m": "v1"},
    }
    kwargs.update(overrides)
    return AnalyticSignal(**kwargs)


def test_valid_signal() -> None:
    signal = make()
    assert signal.direction_confidence == 0.5
    assert make(direction=Direction.DOWN).direction_confidence == 0.2


def test_timestamp_must_be_aware() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        make(timestamp=dt.datetime(2024, 1, 1, 12, 0))  # naive on purpose


def test_timestamp_normalized_to_utc() -> None:
    tz = dt.timezone(dt.timedelta(hours=3))
    signal = make(timestamp=dt.datetime(2024, 1, 1, 15, 0, tzinfo=tz))
    assert signal.timestamp == dt.datetime(2024, 1, 1, 12, 0, tzinfo=dt.UTC)
    assert signal.timestamp.utcoffset() == dt.timedelta(0)


EXTRA_KEY: dict[object, float] = {**dict.fromkeys(Direction, 0.0), "extra": 0.0}


@pytest.mark.parametrize(
    "proba",
    [{Direction.DOWN: 0.5, Direction.UP: 0.5}, EXTRA_KEY],
)
def test_direction_proba_keys(proba: dict[object, float]) -> None:
    with pytest.raises(ValueError, match="one key per Direction"):
        make(direction_proba=proba)


@pytest.mark.parametrize(
    "proba",
    [
        {Direction.DOWN: -0.1, Direction.FLAT: 0.6, Direction.UP: 0.5},
        {Direction.DOWN: 1.2, Direction.FLAT: -0.2, Direction.UP: 0.0},
        {Direction.DOWN: float("nan"), Direction.FLAT: 0.5, Direction.UP: 0.5},
    ],
)
def test_direction_proba_range(proba: dict[Direction, float]) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        make(direction_proba=proba)


def test_direction_proba_sum() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        make(direction_proba={Direction.DOWN: 0.2, Direction.FLAT: 0.2, Direction.UP: 0.2})


def test_direction_proba_sum_tolerance() -> None:
    proba = {Direction.DOWN: 0.2, Direction.FLAT: 0.3, Direction.UP: 0.5 + 1e-8}
    assert make(direction_proba=proba).direction_confidence == pytest.approx(0.5)


@pytest.mark.parametrize("field", ["reversal_proba", "confidence"])
@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan")])
def test_scalar_range(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        make(**{field: value})


def test_mappings_are_copied_and_immutable() -> None:
    proba = dict(PROBA)
    versions = {"direction/15m": "v1"}
    signal = make(direction_proba=proba, model_versions=versions)
    proba[Direction.UP] = 0.0
    versions["x"] = "y"
    assert signal.direction_proba[Direction.UP] == 0.5
    assert "x" not in signal.model_versions
    with pytest.raises(TypeError):
        signal.direction_proba[Direction.UP] = 1.0  # type: ignore[index]  # proxy is read-only
    with pytest.raises(TypeError):
        signal.model_versions["x"] = "y"  # type: ignore[index]  # proxy is read-only


def test_attribute_assignment_fails() -> None:
    signal = make()
    with pytest.raises(dataclasses.FrozenInstanceError):
        signal.confidence = 0.9  # type: ignore[misc]  # frozen dataclass
