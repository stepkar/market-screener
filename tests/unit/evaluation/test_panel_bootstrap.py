"""Панельный бутстрэп: календарные блоки держат вместе все тикеры одной минуты."""

from __future__ import annotations

import numpy as np
import pytest

from ms_trend.evaluation.bootstrap import (
    _draw_panel,
    _panel_blocks,
    panel_bootstrap_ci,
    panel_paired_difference_ci,
)

MINUTE = 60_000
SYMBOLS = 3


def _panel(minutes: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Строки отсортированы по тикеру и времени, как в матрице оценки: (метки, код тикера)."""
    ts = np.tile(np.arange(minutes, dtype=np.int64) * MINUTE, SYMBOLS)
    return ts, np.repeat(np.arange(SYMBOLS), minutes)


def test_a_drawn_block_comes_with_every_symbol() -> None:
    ts, _ = _panel()
    order, spans = _panel_blocks(ts, 60)
    rng = np.random.default_rng(1)
    for _ in range(20):
        rows = _draw_panel(rng, order, spans)
        assert len(rows) == len(ts)
        hours, counts = np.unique(ts[rows] // (60 * MINUTE), return_counts=True)
        assert set(counts.tolist()) <= {SYMBOLS * 60 * m for m in range(1, 11)}
        assert hours.size >= 1


def test_every_minute_of_a_drawn_block_has_all_symbols() -> None:
    ts, _ = _panel()
    order, spans = _panel_blocks(ts, 60)
    rows = _draw_panel(np.random.default_rng(2), order, spans)
    _, per_minute = np.unique(ts[rows], return_counts=True)
    assert (per_minute % SYMBOLS == 0).all()


def test_same_seed_same_interval() -> None:
    ts, _ = _panel()
    rng = np.random.default_rng(0)
    y = rng.integers(-1, 2, len(ts)).astype(np.int8)
    p = np.where(rng.random(len(ts)) < 0.6, y, rng.integers(-1, 2, len(ts))).astype(np.int8)

    def accuracy(a: np.ndarray, b: np.ndarray) -> float:
        return float((a == b).mean())

    one = panel_bootstrap_ci(accuracy, [y, p], timestamps_ms=ts, n_boot=50, seed=4)
    two = panel_bootstrap_ci(accuracy, [y, p], timestamps_ms=ts, n_boot=50, seed=4)
    other = panel_bootstrap_ci(accuracy, [y, p], timestamps_ms=ts, n_boot=50, seed=5)
    assert one == two
    assert one.block_len == 60
    assert one.low is not None
    assert one.high is not None
    assert one.point is not None
    assert one.low <= one.point <= one.high
    assert (other.low, other.high) != (one.low, one.high)


def test_paired_difference_of_equal_predictions_is_zero() -> None:
    ts, _ = _panel()
    y = (np.arange(len(ts)) % 3 - 1).astype(np.int8)

    def accuracy(a: np.ndarray, b: np.ndarray) -> float:
        return float((a == b).mean())

    diff = panel_paired_difference_ci(accuracy, y, y, y, timestamps_ms=ts, n_boot=30, seed=1)
    assert (diff.point, diff.low, diff.high) == (0.0, 0.0, 0.0)


def test_rejects_empty_and_bad_block() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _panel_blocks(np.array([], dtype=np.int64), 60)
    with pytest.raises(ValueError, match="block_minutes"):
        _panel_blocks(np.arange(3, dtype=np.int64), 0)
