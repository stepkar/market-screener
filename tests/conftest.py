"""Общие фикстуры pytest."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from ms_trend.models.artifact import SUMS_NAME, sha256_hex
from ms_trend.models.dummy import make_dummy_artifact

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

T0 = dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC)


def _make_artifact(
    root: Path, day: int = 7, probs: tuple[float, float, float] = (0.25, 0.5, 0.25)
) -> Path:
    return make_dummy_artifact(root, probs=probs, created_at=T0.replace(day=day))


def _rewrite_sums(path: Path) -> None:
    names = sorted(p.name for p in path.iterdir() if p.name != SUMS_NAME)
    lines = "".join(f"{sha256_hex((path / n).read_bytes())}  {n}\n" for n in names)
    (path / SUMS_NAME).write_text(lines, encoding="utf-8", newline="")


@pytest.fixture
def make_artifact() -> Callable[..., Path]:
    """Фабрика ``(root, day=7, probs=...) -> каталог``; другие day/probs меняют версию."""
    return _make_artifact


@pytest.fixture
def rewrite_sums() -> Callable[[Path], None]:
    """Пересчитывает SHA256SUMS под текущее содержимое файлов."""
    return _rewrite_sums


@pytest.fixture
def artifacts_dir(tmp_path: Path) -> Path:
    return tmp_path / "artifacts"


_MINUTE_MS = 60_000
_DAY_MS = 86_400_000
_SERIES_START_TS = 1_790_890_200_000  # 2026-10-01T21:30:00Z: первые 00:00 UTC через 150 строк


def _synthetic_series(  # noqa: PLR0913
    seed: int = 0,
    rows: int = 3000,
    *,
    start_ts: int = _SERIES_START_TS,
    flat: tuple[int, int] | None = None,
    zero_volume: tuple[int, int] | None = None,
    symbol: str = "AAA",
) -> pd.DataFrame:
    """Синтетический фрейм в формате clean (один сегмент) со случайным блужданием.

    ``flat=(a, b)``: на строках a..b-1 o=h=l=c, rd константа, объём 0.
    ``zero_volume=(a, b)``: на этом участке обнуляется только объём.
    """
    rng = np.random.default_rng(seed)
    ts = start_ts + np.arange(rows, dtype=np.int64) * _MINUTE_MS
    sigma = 10 ** rng.uniform(-3.7, -2.3)
    log_ret = rng.normal(0.0, sigma, rows)
    still = rng.random(rows) < 0.15
    log_ret[still] = 0.0
    close = 10 ** rng.uniform(-3, 3) * np.exp(np.cumsum(log_ret))
    open_ = np.concatenate([[close[0]], close[:-1]])
    up = np.abs(rng.normal(0.0, sigma * 0.5, rows)) * ~still
    down = np.abs(rng.normal(0.0, sigma * 0.5, rows)) * ~still
    high = np.maximum(open_, close) * np.exp(up)
    low = np.minimum(open_, close) * np.exp(-down)
    volume = np.exp(rng.normal(3.0, 1.5, rows))
    volume[rng.random(rows) < 0.1] = 0.0
    step = 50.0 * log_ret + rng.normal(0.0, 0.02, rows)
    cum = np.cumsum(step)
    day = ts // _DAY_MS
    first = np.flatnonzero(np.concatenate([[True], day[1:] != day[:-1]]))
    offset = np.where(first > 0, cum[np.maximum(first - 1, 0)], 0.0)
    rd = cum - offset[np.searchsorted(first, np.arange(rows), side="right") - 1]
    if flat is not None:
        a, b = flat
        close[a:b] = open_[a:b] = high[a:b] = low[a:b] = close[a]
        volume[a:b] = 0.0
        rd[a:b] = rd[a]
    if zero_volume is not None:
        volume[zero_volume[0] : zero_volume[1]] = 0.0
    frame = pd.DataFrame(
        {
            "timestamp": ts,
            "symbol": symbol,
            "rd_value": rd,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    frame["segment_id"] = np.zeros(rows, dtype=np.int32)
    frame["stale_run"] = np.zeros(rows, dtype=bool)
    frame["outlier"] = False
    return frame


@pytest.fixture(scope="session")
def make_series() -> Callable[..., pd.DataFrame]:
    """Фабрика синтетических фреймов формата clean (см. ``_synthetic_series``)."""
    return _synthetic_series
