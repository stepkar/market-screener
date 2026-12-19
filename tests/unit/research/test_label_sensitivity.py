"""Label sensitivity: train-only cut, determinism, UTC-day stability, report."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ms_trend.core.config import DirectionStateLabelerConfig
from ms_trend.research.label_sensitivity import (
    DAY_MS,
    Guidelines,
    SensitivityGrid,
    liquidity_terciles,
    run_grid,
    run_label_sensitivity,
    select_candidates,
)

if TYPE_CHECKING:
    from pathlib import Path

DAY0 = 20_000  # a UTC day number
T0 = DAY0 * DAY_MS
END = T0 + 4 * DAY_MS  # train = days 0..3; day 2 has no data (like 16.10); days 4, 5 are the future
PRESENT_DAYS = (0, 1, 3, 4, 5)
GRID = SensitivityGrid(horizons=(3, 5), ks=(0.3,), rhos=(0.6,), min_durations=(2, 3))
BASE = DirectionStateLabelerConfig(kind="direction_state", vol_window=10, delta_min_bps=1.0)


def make_clean(seed: int, scale: float) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    out: dict[str, pd.DataFrame] = {}
    for name, volume in (("AAA", 1.0), ("BBB", 5.0), ("CCC", 50.0)):
        parts = []
        for seg, day in enumerate(PRESENT_DAYS):
            ts = T0 + day * DAY_MS + np.arange(1440, dtype=np.int64) * 60_000
            drift = np.sin(np.arange(1440) / 40.0) * 0.0004
            close = 100.0 * np.exp(np.cumsum(drift + rng.normal(0, 0.0005 * scale, 1440)))
            parts.append(
                pd.DataFrame(
                    {
                        "timestamp": pd.to_datetime(ts, unit="ms", utc=True).as_unit("ms"),
                        "symbol": name,
                        "segment_id": np.int32(seg),
                        "stale_run": False,
                        "close": close,
                        "volume": volume,
                    }
                )
            )
        out[name] = pd.concat(parts, ignore_index=True)
    return out


def test_deterministic_and_days_skip_the_gap() -> None:
    clean = make_clean(1, 1.0)
    first = run_grid(clean, BASE, GRID, train_end_ms=END)
    second = run_grid(clean, BASE, GRID, train_end_ms=END)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 4
    assert (first["days_used"] == 3).all()  # day 2 (no data) is skipped, not a zero day
    assert first["day_min_side"].gt(0).all()
    assert (first[["sell", "neutral", "buy"]].sum(axis=1).round(4) == 1.0).all()


def test_future_poison_does_not_change_the_table() -> None:
    clean = make_clean(2, 1.0)
    base = run_grid(clean, BASE, GRID, train_end_ms=END)
    poisoned = {}
    for symbol, original in clean.items():
        frame = original.copy()
        future = (frame["timestamp"].dt.as_unit("ms").astype("int64")) >= END
        frame.loc[future, "close"] = np.nan
        frame.loc[future, "volume"] = np.nan
        poisoned[symbol] = frame
    pd.testing.assert_frame_equal(base, run_grid(poisoned, BASE, GRID, train_end_ms=END))


def test_horizon_availability_cuts_the_tail() -> None:
    clean = make_clean(3, 1.0)
    table = run_grid(clean, BASE, SensitivityGrid((3,), (0.3,), (0.6,), (2,)), train_end_ms=END)
    n_rows = int(table["rows"].iloc[0])
    # only train rows enter; the last H+m-1 = 4 bars per symbol are purged (label not yet known)
    assert n_rows == 3 * (3 * 1440 - 4)
    assert table["defined"].iloc[0] < n_rows


def test_terciles_follow_liquidity() -> None:
    clean = make_clean(4, 1.0)
    assert liquidity_terciles(clean) == {"AAA": 0, "BBB": 1, "CCC": 2}


def test_candidates_and_report(tmp_path: Path) -> None:
    clean = make_clean(5, 1.0)
    table, cands = run_label_sensitivity(
        clean,
        BASE,
        grid=GRID,
        train_end_ms=END,
        interim_dir=tmp_path / "interim",
        report_path=tmp_path / "r.md",
        access_log_entries=0,
        guide=Guidelines(0.0, 0.0, 0.0, 2),
    )
    assert len(cands) == 2
    assert bool(cands["feasible"].all())
    assert (tmp_path / "interim" / "grid.csv").is_file()
    text = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "Почему такие параметры" in text
    assert "журнале доступа к test: 0" in text
    none = select_candidates(table, Guidelines(2.0, 2.0, 2.0, 2))
    assert not bool(none["feasible"].any())
