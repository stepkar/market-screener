"""Instrument universe selected from the training period only (architecture section 4.2, v3).

A symbol is in the universe when, inside ``[train_start, train_end)``, it has data on at least
``min_days`` UTC days and its share of zero-volume minutes is at most ``max_zero_volume_share``.
Rows at or after ``train_end`` never enter a criterion: choosing instruments by their future
behaviour would leak the holdout. ``test_rows`` (rows at or after ``test_start``) is reported for
information only, so the evaluation report can show how many instruments really have test data.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from pydantic import BaseModel, ConfigDict

from ms_trend.core.errors import DataValidationError
from ms_trend.data.audit import DAY_MS, atomic_write_text
from ms_trend.data.dataset_manifest import iso_utc_ms
from ms_trend.data.derived_manifest import sha256_file

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import pandas as pd

UNIVERSE_NAME: Final = "universe"
UNIVERSE_VERSION: Final = "v1"
DEFAULT_MIN_DAYS: Final = 12
DEFAULT_MAX_ZERO_VOLUME_SHARE: Final = 0.30
REASON_NO_TRAIN_ROWS: Final = "no_train_rows"
REASON_FEW_DAYS: Final = "train_days_below_min"
REASON_ILLIQUID: Final = "zero_volume_share_above_max"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class UniverseCriteria(_Frozen):
    """Selection thresholds."""

    min_days: int
    max_zero_volume_share: float


class UniversePeriod(_Frozen):
    """Period the criteria are computed on (half-open) and the informative test start."""

    train_start: str
    train_end: str
    test_start: str | None


class InstrumentMetrics(_Frozen):
    """Train metrics, decision and reasons of one instrument."""

    included: bool
    reasons: list[str]
    train_rows: int
    train_days: int
    zero_volume_share: float | None
    first_train_ts: str | None
    test_rows: int | None


class Universe(_Frozen):
    """Result of :func:`select_universe`; serialised to ``manifests/universe-v1.json``."""

    name: str
    version: str
    criteria: UniverseCriteria
    period: UniversePeriod
    clean_manifest_sha256: str | None
    symbols: list[str]
    counts: dict[str, int]
    instruments: dict[str, InstrumentMetrics]


def _utc_ms(value: dt.datetime, name: str) -> int:
    offset = value.utcoffset()
    if value.tzinfo is None or offset is None or offset != dt.timedelta(0):
        msg = f"{name} must be timezone-aware UTC"
        raise DataValidationError(msg)
    return int(value.timestamp() * 1000)


def _timestamps(frame: pd.DataFrame) -> np.ndarray[Any, Any]:
    return np.asarray(frame["timestamp"].dt.as_unit("ms").astype("int64"), dtype=np.int64)


def _metrics(
    frame: pd.DataFrame,
    *,
    train_start: int,
    train_end: int,
    test_start: int | None,
    criteria: UniverseCriteria,
) -> InstrumentMetrics:
    ts = _timestamps(frame)
    train = (ts >= train_start) & (ts < train_end)
    rows = int(train.sum())
    zero = int((frame["volume"].to_numpy(dtype=np.float64)[train] == 0).sum())
    days = int(np.unique(ts[train] // DAY_MS).size)
    share = round(zero / rows, 10) if rows else None
    reasons: list[str] = []
    if not rows:
        reasons.append(REASON_NO_TRAIN_ROWS)
    else:
        if days < criteria.min_days:
            reasons.append(REASON_FEW_DAYS)
        if share is not None and share > criteria.max_zero_volume_share:
            reasons.append(REASON_ILLIQUID)
    return InstrumentMetrics(
        included=not reasons,
        reasons=reasons,
        train_rows=rows,
        train_days=days,
        zero_volume_share=share,
        first_train_ts=iso_utc_ms(int(ts[train][0])) if rows else None,
        test_rows=None if test_start is None else int((ts >= test_start).sum()),
    )


def select_universe(  # noqa: PLR0913  # criteria and period are separate inputs
    clean: Mapping[str, pd.DataFrame],
    train_start: dt.datetime,
    train_end: dt.datetime,
    *,
    min_days: int = DEFAULT_MIN_DAYS,
    max_zero_volume_share: float = DEFAULT_MAX_ZERO_VOLUME_SHARE,
    test_start: dt.datetime | None = None,
    clean_manifest: Path | None = None,
) -> Universe:
    """Select the instruments of ``clean`` (``{symbol: frame}``) by train-period rows only."""
    start, end = _utc_ms(train_start, "train_start"), _utc_ms(train_end, "train_end")
    if start >= end:
        msg = "train_start must be earlier than train_end"
        raise DataValidationError(msg)
    test_ms = None if test_start is None else _utc_ms(test_start, "test_start")
    if test_ms is not None and test_ms < end:
        msg = "test_start must not be earlier than train_end"
        raise DataValidationError(msg)
    criteria = UniverseCriteria(min_days=min_days, max_zero_volume_share=max_zero_volume_share)
    instruments = {
        name: _metrics(
            clean[name], train_start=start, train_end=end, test_start=test_ms, criteria=criteria
        )
        for name in sorted(clean)
    }
    symbols = [name for name, m in instruments.items() if m.included]
    return Universe(
        name=UNIVERSE_NAME,
        version=UNIVERSE_VERSION,
        criteria=criteria,
        period=UniversePeriod(
            train_start=iso_utc_ms(start),
            train_end=iso_utc_ms(end),
            test_start=None if test_ms is None else iso_utc_ms(test_ms),
        ),
        clean_manifest_sha256=None if clean_manifest is None else sha256_file(clean_manifest),
        symbols=symbols,
        counts={
            "instruments": len(instruments),
            "included": len(symbols),
            "excluded": len(instruments) - len(symbols),
            "included_with_test_rows": sum(
                1 for n in symbols if (instruments[n].test_rows or 0) > 0
            ),
        },
        instruments=instruments,
    )


def universe_json(universe: Universe) -> str:
    """Deterministic JSON text (sorted keys, indent 2, trailing newline)."""
    return universe.model_dump_json(indent=2) + "\n"


def write_universe(universe: Universe, path: Path) -> None:
    """Atomically write ``manifests/universe-v1.json``."""
    atomic_write_text(path, universe_json(universe))
