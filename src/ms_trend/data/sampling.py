"""Оконный сэмплер поверх ``clean-v1``.

Пример задаётся парой ``(symbol, t)``: окно состоит из ``window`` подряд идущих 1-минутных строк
``t-63..t`` (``t`` — последняя строка). Окно валидно, только если целиком лежит внутри одного
``segment_id`` (таймстемпы идут строго с шагом в минуту) и ни одна строка не помечена
``stale_run``. Флаг ``outlier`` рассчитывается по всему файлу и здесь не используется ни как
признак, ни как фильтр.

Массивы: ``SymbolWindows.view`` — zero-copy view формы ``(rows-w+1, w, 6)``
(``sliding_window_view``); ``positions`` хранит индексы валидных окон в нём.
Копирование происходит только в ``gather`` (батч по требованию).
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
    """Причина, по которой кандидат ``t`` не стал примером (одна причина, в порядке приоритета)."""

    WARMUP = "warmup"  # меньше window-1 строк до t в файле
    SEGMENT_BREAK = "segment_break"  # окно пересекает границу сегмента / пропуск минут
    STALE_RUN = "stale_run"  # хотя бы одна строка окна имеет stale_run


@dataclass(frozen=True)
class SymbolWindows:
    """Валидные окна одного инструмента. ``end_rows``/``timestamps`` выровнены с ``positions``."""

    symbol: str
    window: int
    values: Array  # (rows, 6) float64, C-contiguous
    view: Array  # (rows-w+1, w, 6), zero-copy view поверх ``values``
    positions: Array  # int64-индексы в ``view`` (начальная строка окна == position)
    end_rows: Array  # positions + w - 1
    timestamps: Array  # int64 ms для t
    segment_ids: Array  # int32
    exclusions: Mapping[str, int]  # причина -> число отброшенных кандидатов

    def __len__(self) -> int:
        return int(self.positions.size)

    def gather(self, which: Array | None = None) -> Array:
        """Скопировать окна в ``(n, w, 6)`` float64; ``which`` индексирует валидные окна."""
        pos = self.positions if which is None else self.positions[which]
        return np.ascontiguousarray(self.view[pos])


@dataclass(frozen=True)
class SampleIndex:
    """Валидные окна по всем инструментам."""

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
        """Индексная таблица ``(symbol, timestamp, end_row, segment_id)`` по symbol и времени."""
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
        return np.asarray(column.to_numpy(), dtype=np.int64)  # мс с начала эпохи
    raise DataValidationError(f"{symbol}: timestamp must be datetime64 (UTC) or int64 ms")


def sample_symbol(symbol: str, frame: pd.DataFrame, window: int = LOOKBACK_STEPS) -> SymbolWindows:
    """Проиндексировать валидные окна фрейма ``clean-v1`` (строки отсортированы по времени)."""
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
    """Собрать индекс окон поверх результата ``read_clean``."""
    return SampleIndex(
        window=window,
        symbols={s: sample_symbol(s, clean[s], window) for s in sorted(clean)},
    )
