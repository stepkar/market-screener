"""Статистика меток состояния направления: баланс классов, длительности серий, переключения.

Каждая функция принимает маску периода, чтобы анализ чувствительности смотрел только на
train-бары (маска фильтрует строки по ``event_ts``; test-период случайно не задевается).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from ms_trend.core.errors import DataValidationError
from ms_trend.labels.direction_state import CLASS_NAMES, UNDEFINED_REASONS

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping

Array = np.ndarray[Any, Any]
PeriodMask = Callable[[pd.DataFrame], Array]
"""Функция, возвращающая булеву маску строк фрейма меток одного символа для заданного периода."""

_NDIGITS: Final = 6


class RunStats(BaseModel):
    """Длины (в барах) максимальных серий одного класса."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int
    mean: float
    median: float
    max: int


class LabelStats(BaseModel):
    """Баланс классов, длительности и переключения меток внутри периода."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: int
    defined: int
    class_counts: dict[str, int]
    class_share: dict[str, float]
    undefined: dict[str, int]
    runs: dict[str, RunStats]
    switches: int
    switches_per_1000_bars: float


def _epoch_ms(moment: dt.datetime | int) -> int:
    if isinstance(moment, int):
        return moment
    if moment.tzinfo is None:
        raise DataValidationError("period bounds must be timezone-aware (UTC) datetimes")
    return round(moment.timestamp() * 1000)


def event_period_mask(start: dt.datetime | int, end: dt.datetime | int) -> PeriodMask:
    """Маска баров с ``event_ts`` в ``[start, end)`` (datetime в UTC или epoch ms)."""
    low, high = _epoch_ms(start), _epoch_ms(end)

    def mask(frame: pd.DataFrame) -> Array:
        column = frame["event_ts"]
        if pd.api.types.is_datetime64_any_dtype(column):
            ms = np.asarray(pd.DatetimeIndex(column).as_unit("ms").asi8, dtype=np.int64)
        else:
            ms = np.asarray(column.to_numpy(), dtype=np.int64)
        return np.asarray((ms >= low) & (ms < high), dtype=bool)

    return mask


def _symbol_part(
    frame: pd.DataFrame, mask: PeriodMask | None
) -> tuple[int, Array, Array, Array, dict[str, int]]:
    """Строки периода, метки и смежность определённых баров, а также счётчики пропусков."""
    keep = np.ones(len(frame), dtype=bool) if mask is None else np.asarray(mask(frame), dtype=bool)
    if keep.shape != (len(frame),):
        raise DataValidationError("period mask must give one boolean per label row")
    label = frame["label"]
    defined = (~label.isna().to_numpy(dtype=bool)) & keep
    reasons = frame["reason"][keep & ~defined].value_counts()
    tally = {r.value: int(reasons.get(r.value, 0)) for r in UNDEFINED_REASONS}
    rows = np.flatnonzero(defined)
    values = label.to_numpy(dtype="float64", na_value=np.nan)[rows].astype(np.int8)
    segment = frame["segment_id"].to_numpy(dtype=np.int64)[rows]
    return int(keep.sum()), rows, values, segment, tally


def _series_edges(rows: Array, values: Array, segment: Array) -> tuple[Array, Array]:
    """Флаги начала серий и флаги переключений между соседними определёнными барами."""
    adjacent = np.zeros(rows.size, dtype=bool)
    adjacent[1:] = (np.diff(rows) == 1) & (segment[1:] == segment[:-1])
    changed = np.zeros(rows.size, dtype=bool)
    changed[1:] = values[1:] != values[:-1]
    new_run = np.ones(rows.size, dtype=bool)
    new_run[1:] = ~adjacent[1:] | changed[1:]
    return new_run, adjacent & changed


def direction_label_stats(
    labels: Mapping[str, pd.DataFrame] | pd.DataFrame, *, mask: PeriodMask | None = None
) -> LabelStats:
    """Баланс, длины серий и переключения на 1000 определённых баров внутри ``mask``.

    ``labels`` — один фрейм меток или ``{symbol: frame}``. Серии не склеиваются через
    границы символов, сегментов или отфильтрованных баров; обрезанная маской серия
    учитывается со своей видимой длиной.
    """
    frames = [labels] if isinstance(labels, pd.DataFrame) else [labels[s] for s in sorted(labels)]
    total_rows = 0
    counts = dict.fromkeys(CLASS_NAMES, 0)
    undefined = dict.fromkeys((r.value for r in UNDEFINED_REASONS), 0)
    lengths: dict[int, list[Array]] = {code: [] for code in CLASS_NAMES}
    switches = 0
    for frame in frames:
        n_rows, rows, values, segment, tally = _symbol_part(frame, mask)
        total_rows += n_rows
        for reason, count in tally.items():
            undefined[reason] += count
        if rows.size == 0:
            continue
        new_run, switch = _series_edges(rows, values, segment)
        switches += int(switch.sum())
        starts = np.flatnonzero(new_run)
        run_len = np.diff(np.append(starts, rows.size))
        for code in CLASS_NAMES:
            counts[code] += int((values == code).sum())
            lengths[code].append(run_len[values[starts] == code])
    defined = sum(counts.values())
    return LabelStats(
        rows=total_rows,
        defined=defined,
        class_counts={CLASS_NAMES[c]: counts[c] for c in sorted(CLASS_NAMES)},
        class_share={
            CLASS_NAMES[c]: round(counts[c] / defined, _NDIGITS) if defined else 0.0
            for c in sorted(CLASS_NAMES)
        },
        undefined=undefined,
        runs={CLASS_NAMES[c]: _run_stats(lengths[c]) for c in sorted(CLASS_NAMES)},
        switches=switches,
        switches_per_1000_bars=round(1000 * switches / defined, _NDIGITS) if defined else 0.0,
    )


def _run_stats(parts: list[Array]) -> RunStats:
    lengths = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    if lengths.size == 0:
        return RunStats(count=0, mean=0.0, median=0.0, max=0)
    return RunStats(
        count=int(lengths.size),
        mean=round(float(lengths.mean()), _NDIGITS),
        median=round(float(np.median(lengths)), _NDIGITS),
        max=int(lengths.max()),
    )
