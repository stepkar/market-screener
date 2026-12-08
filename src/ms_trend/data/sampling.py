"""Window sampler over ``clean-v1`` (Arch. §6.2, §7).

An example is ``(symbol, t)``: the window is the ``window`` consecutive 1-minute rows
``t-63..t`` (``t`` = last row). Valid only if the whole window lies in ONE ``segment_id``
(and the timestamps are really consecutive minutes) and no row has ``stale_run``.
``outlier`` is a whole-file flag and is neither a feature nor a filter here.

Arrays: ``SymbolWindows.view`` is a zero-copy ``(rows-w+1, w, 6)`` view
(``sliding_window_view``); ``positions`` index the valid windows in it.
Only ``gather`` copies (batch on demand).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import DS_COLUMNS, LOOKBACK_STEPS

if TYPE_CHECKING:
    from collections.abc import Mapping

MINUTE_MS: Final = 60_000
_REQUIRED: Final = ("timestamp", "segment_id", "stale_run", *DS_COLUMNS)

Array = np.ndarray[Any, Any]


class SampleExclusion(StrEnum):
    """Why a candidate window end ``t`` is not an example (one reason, priority order)."""

    WARMUP = "warmup"  # fewer than window-1 rows before t in the file
    SEGMENT_BREAK = "segment_break"  # window spans a segment boundary / non-consecutive minutes
    STALE_RUN = "stale_run"  # some window row has stale_run


@dataclass(frozen=True)
class SymbolWindows:
    """Valid windows of one symbol. ``end_rows``/``timestamps`` are aligned with ``positions``."""

    symbol: str
    window: int
    values: Array  # (rows, 6) float64, C-contiguous
    view: Array  # (rows-w+1, w, 6), zero-copy view of ``values``
    positions: Array  # int64 indices into ``view`` (window start row == position)
    end_rows: Array  # positions + w - 1
    timestamps: Array  # int64 ms of t
    segment_ids: Array  # int32
    exclusions: Mapping[str, int]  # reason -> number of candidate ends

    def __len__(self) -> int:
        return int(self.positions.size)

    def gather(self, which: Array | None = None) -> Array:
        """Copy windows into ``(n, w, 6)`` float64; ``which`` indexes into the valid list."""
        pos = self.positions if which is None else self.positions[which]
        return np.ascontiguousarray(self.view[pos])


@dataclass(frozen=True)
class SampleIndex:
    """All symbols' valid windows."""

    window: int
    symbols: Mapping[str, SymbolWindows]

    def __len__(self) -> int:
        return sum(len(s) for s in self.symbols.values())

    def exclusions(self) -> dict[str, int]:
        total = dict.fromkeys((r.value for r in SampleExclusion), 0)
        for sym in self.symbols.values():
            for reason, count in sym.exclusions.items():
                total[reason] += count
        return total

    def frame(self) -> pd.DataFrame:
        """Index table ``(symbol, timestamp, end_row, segment_id)`` sorted by symbol, time."""
        parts = [
            pd.DataFrame(
                {
                    "symbol": s.symbol,
                    "timestamp": s.timestamps,
                    "end_row": s.end_rows,
                    "segment_id": s.segment_ids,
                }
            )
            for s in self.symbols.values()
        ]
        if not parts:
            return pd.DataFrame(
                {
                    "symbol": pd.Series([], dtype=object),
                    "timestamp": pd.Series([], dtype="int64"),
                    "end_row": pd.Series([], dtype="int64"),
                    "segment_id": pd.Series([], dtype="int32"),
                }
            )
        return pd.concat(parts, ignore_index=True)


def _check_columns(symbol: str, frame: pd.DataFrame) -> None:
    missing = [c for c in _REQUIRED if c not in frame.columns]
    if missing:
        raise DataValidationError(f"{symbol}: clean frame lacks columns {missing}")


def _timestamps_ms(symbol: str, frame: pd.DataFrame) -> Array:
    column = frame["timestamp"]
    if pd.api.types.is_datetime64_any_dtype(column):
        return np.asarray(pd.DatetimeIndex(column).as_unit("ms").asi8, dtype=np.int64)
    if pd.api.types.is_integer_dtype(column):
        return np.asarray(column.to_numpy(), dtype=np.int64)  # epoch ms
    raise DataValidationError(f"{symbol}: timestamp must be datetime64 (UTC) or int64 ms")


def sample_symbol(symbol: str, frame: pd.DataFrame, window: int = LOOKBACK_STEPS) -> SymbolWindows:
    """Index valid windows of one ``clean-v1`` symbol frame (rows must be time-ordered)."""
    if window < 1:
        raise DataValidationError("window must be >= 1")
    _check_columns(symbol, frame)
    ts = _timestamps_ms(symbol, frame)
    seg = np.asarray(frame["segment_id"].to_numpy(), dtype=np.int32)
    stale = np.asarray(frame["stale_run"].to_numpy(), dtype=bool)
    if ts.size > 1 and (np.diff(ts) <= 0).any():
        raise DataValidationError(f"{symbol}: timestamps not strictly increasing")
    if seg.size > 1 and (np.diff(seg) < 0).any():
        raise DataValidationError(f"{symbol}: segment_id not non-decreasing")
    values = np.ascontiguousarray(frame[list(DS_COLUMNS)].to_numpy(dtype=np.float64))
    n = values.shape[0]
    n_win = max(0, n - window + 1)
    if n_win:
        view = sliding_window_view(values, window, axis=0).swapaxes(1, 2)
    else:
        view = values[:0].reshape(0, window, values.shape[1])
    start = np.arange(n_win)
    end = start + window - 1
    same_segment = seg[start] == seg[end]
    consecutive = (ts[end] - ts[start]) == (window - 1) * MINUTE_MS
    contiguous = same_segment & consecutive
    csum = np.concatenate(([0], np.cumsum(stale, dtype=np.int64)))
    has_stale = (csum[end + 1] - csum[start]) > 0
    valid = contiguous & ~has_stale
    positions = np.flatnonzero(valid).astype(np.int64)
    exclusions = {
        SampleExclusion.WARMUP.value: n - n_win,
        SampleExclusion.SEGMENT_BREAK.value: int((~contiguous).sum()),
        SampleExclusion.STALE_RUN.value: int((contiguous & has_stale).sum()),
    }
    end_rows = positions + (window - 1)
    return SymbolWindows(
        symbol=symbol,
        window=window,
        values=values,
        view=view,
        positions=positions,
        end_rows=end_rows,
        timestamps=ts[end_rows],
        segment_ids=seg[end_rows],
        exclusions=exclusions,
    )


def build_sample_index(
    clean: Mapping[str, pd.DataFrame], window: int = LOOKBACK_STEPS
) -> SampleIndex:
    """Sampler over ``read_clean`` output."""
    return SampleIndex(
        window=window,
        symbols={s: sample_symbol(s, clean[s], window) for s in sorted(clean)},
    )
