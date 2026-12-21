"""Адаптер провалидированного элемента окна DS в numpy-массив для модели.

Функцию :func:`to_validated_window` вызывает только валидатор окон после прохождения всех
проверок. Тем не менее функция повторно проверяет форму и конечность значений и при нарушении
выбрасывает ``ValueError``.

Массив хранится в ``float64``; приведение к ``float32`` для модели — зона ответственности
рантайма модели, а не этого адаптера.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ms_trend.core.types import DS_COLUMNS, LOOKBACK_STEPS

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping

    from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class WindowMeta:
    """Идентификатор и границы одного окна."""

    symbol: str
    timeframe: str
    window_start_ts_ms: int
    window_end_ts_ms: int
    generated_at: dt.datetime
    points_collected: int
    expected_points: int


@dataclass(frozen=True, slots=True, eq=False)
class ValidatedWindow:
    """Окно после валидации: ``array`` формы ``(L, 6)`` от старых к новым, только чтение."""

    meta: WindowMeta
    array: NDArray[np.float64]

    def as_batch(self) -> NDArray[np.float64]:
        """Представление формы ``(1, L, 6)`` только для чтения."""
        return self.array.reshape(1, *self.array.shape)


def _to_float(cell: object) -> float:
    if isinstance(cell, bool) or not isinstance(cell, int | float):
        msg = "feature cell is not a number"
        raise ValueError(msg)
    try:
        value = float(cell)
    except OverflowError as exc:
        msg = "feature cell is not finite"
        raise ValueError(msg) from exc
    if not math.isfinite(value):
        msg = "feature cell is not finite"
        raise ValueError(msg)
    return value


def to_validated_window(
    item_raw: Mapping[str, Any],
    *,
    generated_at: dt.datetime,
    timeframe: str,
    lookback_steps: int = LOOKBACK_STEPS,
) -> ValidatedWindow:
    """Собрать :class:`ValidatedWindow` из уже провалидированного элемента; данные копируются."""
    features = item_raw["features"]
    if not isinstance(features, list) or len(features) != lookback_steps:
        msg = "features must be a list of lookback_steps rows"
        raise ValueError(msg)
    n_cols = len(DS_COLUMNS)
    rows: list[list[float]] = []
    for row in features:
        if not isinstance(row, list) or len(row) != n_cols:
            msg = "feature row has wrong width"
            raise ValueError(msg)
        rows.append([_to_float(cell) for cell in row])
    array = np.ascontiguousarray(np.array(rows, dtype=np.float64))
    array.setflags(write=False)
    meta = WindowMeta(
        symbol=str(item_raw["symbol"]),
        timeframe=timeframe,
        window_start_ts_ms=int(item_raw["windowStartTimestamp"]),
        window_end_ts_ms=int(item_raw["windowEndTimestamp"]),
        generated_at=generated_at,
        points_collected=int(item_raw["pointsCollected"]),
        expected_points=int(item_raw["expectedPoints"]),
    )
    return ValidatedWindow(meta=meta, array=array)
