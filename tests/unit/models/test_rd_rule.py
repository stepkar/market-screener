"""Reference rule on rd_value: loop reference, rd reset at UTC midnight, causality by lag."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ms_trend.core.config import DirectionStateLabelerConfig, load_config
from ms_trend.core.errors import ConfigError
from ms_trend.core.types import DS_COLUMNS
from ms_trend.models.baselines import RdMomentumRule

Array = np.ndarray[Any, Any]
L = 64
RD = DS_COLUMNS.index("rd_value")
LABELER = Path(__file__).parents[3] / "configs/labels/direction_state/1m.yaml"
MINUTE = 60_000
NOON = int(dt.datetime(2026, 10, 1, 12, tzinfo=dt.UTC).timestamp() * 1000)
MIDNIGHT = int(dt.datetime(2026, 10, 2, tzinfo=dt.UTC).timestamp() * 1000)


def _windows(rd: Array) -> Array:
    x = np.ones((rd.shape[0], L, 6))
    x[:, :, RD] = rd
    return x


def _reference(rd: Array, end: int, *, horizon: int, k: float, lag: int) -> int:
    e = L - 1 - lag
    day = [(end - (L - 1 - i) * MINUTE) // 86_400_000 for i in range(e + 1)]
    steps = [rd[i] - rd[i - 1] for i in range(1, e + 1) if day[i] == day[i - 1]]
    sigma = float(np.std(steps)) if steps else 0.0
    band = k * sigma * math.sqrt(horizon)
    if band == 0.0 or any(day[i] != day[i - 1] for i in range(e - horizon + 1, e + 1)):
        return 0
    move = rd[e] - rd[e - horizon]
    return 1 if move >= band else (-1 if move <= -band else 0)


@pytest.mark.parametrize("lag", [0, 5])
def test_matches_the_loop_reference(lag: int) -> None:
    rng = np.random.default_rng(lag)
    rd = np.cumsum(rng.normal(size=(300, L)) + rng.normal(scale=0.3, size=(300, 1)), axis=1)
    ends = NOON + MINUTE * rng.integers(0, 24 * 60, size=300)
    rule = RdMomentumRule(horizon=15, k=0.5, lag=lag)
    got = rule.predict_class(_windows(rd), ends)
    want = [_reference(rd[i], int(ends[i]), horizon=15, k=0.5, lag=lag) for i in range(300)]
    assert got.dtype == np.int8
    assert got.tolist() == want
    assert {-1, 0, 1} <= set(got.tolist())


def test_trend_signs_and_flat_rd() -> None:
    up = np.arange(L, dtype=np.float64) + 0.1 * np.sin(np.arange(L))
    rd = np.stack([up, -up, np.zeros(L)])
    rule = RdMomentumRule(horizon=15, k=0.5, lag=0)
    assert rule.predict_class(_windows(rd), np.full(3, NOON)).tolist() == [1, -1, 0]


def test_reset_at_midnight_is_neutral_and_left_out_of_sigma() -> None:
    rule = RdMomentumRule(horizon=15, k=0.5, lag=0)
    up = np.arange(L, dtype=np.float64) + 0.1 * np.sin(np.arange(L))
    reset_at = 55  # row of the first minute of the new day
    rd = up.copy()
    rd[reset_at:] -= 1000.0
    end_after_reset = MIDNIGHT + (L - 1 - reset_at) * MINUTE
    assert rule.predict_class(_windows(rd[None, :]), np.array([end_after_reset])).tolist() == [0]
    early = up.copy()
    early[10:] -= 1000.0
    end_early = MIDNIGHT + (L - 1 - 10) * MINUTE
    assert rule.predict_class(_windows(early[None, :]), np.array([end_early])).tolist() == [1]


def test_rows_after_the_lag_are_not_read() -> None:
    rng = np.random.default_rng(7)
    rd = np.cumsum(rng.normal(size=(200, L)), axis=1)
    ends = np.full(200, NOON)
    rule = RdMomentumRule(horizon=15, k=0.5, lag=5)
    base = rule.predict_class(_windows(rd), ends)
    changed = rd.copy()
    changed[:, L - 5 :] = rng.normal(scale=1e6, size=(200, 5))
    assert rule.predict_class(_windows(changed), ends).tolist() == base.tolist()
    changed[:, L - 6] += 1e6
    assert rule.predict_class(_windows(changed), ends).tolist() != base.tolist()


def test_config_and_input_errors() -> None:
    cfg = load_config(LABELER, DirectionStateLabelerConfig)
    rule = RdMomentumRule.from_labeler_config(cfg, lag=5)
    assert rule.params() == {"horizon": cfg.horizon, "k": cfg.k, "lag": 5}
    for bad in ({"lag": -1}, {"k": 0.0}, {"horizon": 0}, {"lag": 48}):
        with pytest.raises(ConfigError):
            RdMomentumRule(**{"horizon": 15, "k": 0.5, "lag": 0, **bad})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        rule.predict_class(np.ones((2, L, 5)), np.full(2, NOON))
    with pytest.raises(ValueError, match="one timestamp"):
        rule.predict_class(np.ones((2, L, 6)), np.full(3, NOON))
    nan = np.ones((1, L, 6))
    nan[0, 0, RD] = np.nan
    with pytest.raises(ValueError, match="finite"):
        rule.predict_class(nan, np.full(1, NOON))
