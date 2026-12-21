"""Тесты для service.adapter и окон, прошедших валидацию."""

from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ms_trend.core.types import DS_COLUMNS
from ms_trend.service.adapter import to_validated_window
from ms_trend.service.clock import FixedClock
from ms_trend.service.validator import WindowValidator

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "windows"
GEN = dt.datetime(2026, 1, 1, 1, 23, tzinfo=dt.UTC)
NOW = dt.datetime(2026, 1, 1, 1, 23, tzinfo=dt.UTC)


def _ready() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / "ready.json").read_text())
    return data


def test_array_properties() -> None:
    item = _ready()["items"][0]
    win = to_validated_window(item, generated_at=GEN, timeframe="1m")
    assert win.array.shape == (64, 6)
    assert win.array.dtype == np.float64
    assert win.array.flags.c_contiguous
    assert not win.array.flags.writeable
    assert np.array_equal(win.array, np.array(item["features"], dtype=np.float64))
    assert list(DS_COLUMNS)[1] == "open"
    assert win.array[0, 1] == item["features"][0][1]
    assert win.array[-1, 4] == item["features"][-1][4]
    assert win.meta.symbol == "BTCUSDT"
    assert win.meta.points_collected == 64
    assert win.meta.expected_points == 64
    assert win.meta.window_end_ts_ms == item["windowEndTimestamp"]
    assert win.meta.window_start_ts_ms == item["windowStartTimestamp"]
    assert win.meta.generated_at == GEN
    assert win.meta.timeframe == "1m"


def test_no_aliasing_and_batch() -> None:
    item = _ready()["items"][0]
    original = copy.deepcopy(item["features"])
    win = to_validated_window(item, generated_at=GEN, timeframe="1m")
    item["features"][0][0] = 123456.0
    assert np.array_equal(win.array, np.array(original))
    with pytest.raises(ValueError, match="read-only"):
        win.array[0, 0] = 1.0
    batch = win.as_batch()
    assert batch.shape == (1, 64, 6)
    assert np.shares_memory(batch, win.array)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda i: i.update(features=i["features"][:-1]),
        lambda i: i.update(features="x"),
        lambda i: i["features"][3].pop(),
        lambda i: i["features"][3].__setitem__(2, float("nan")),
        lambda i: i["features"][3].__setitem__(2, float("inf")),
        lambda i: i["features"][3].__setitem__(2, True),
        lambda i: i["features"][3].__setitem__(2, "1"),
        lambda i: i["features"][3].__setitem__(2, 10**400),
        lambda i: i["features"].__setitem__(3, None),
    ],
)
def test_adapter_defensive_errors(mutate: Any) -> None:
    item = _ready()["items"][0]
    mutate(item)
    with pytest.raises(ValueError, match=r"."):
        to_validated_window(item, generated_at=GEN, timeframe="1m")


def test_ok_verdict_carries_window_rejected_does_not() -> None:
    validator = WindowValidator(
        allowed_symbols={"BTCUSDT"}, max_staleness_s=900, clock=FixedClock(NOW)
    )
    good = validator.validate_envelope(_ready()).verdicts[0]
    assert good.ok
    assert good.window is not None
    assert good.window.array.shape == (64, 6)
    bad_payload = _ready()
    bad_payload["items"][0]["pointsCollected"] = 63
    bad = validator.validate_envelope(bad_payload).verdicts[0]
    assert not bad.ok
    assert bad.window is None
