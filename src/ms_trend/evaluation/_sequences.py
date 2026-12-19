"""Shared validation, grouping, run and matching helpers for direction metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ms_trend.core.types import DirectionState, class_names

if TYPE_CHECKING:
    from collections.abc import Sequence

CLASS_CODES: tuple[int, ...] = (-1, 0, 1)
CLASS_NAMES: tuple[str, ...] = class_names(DirectionState)
ONSET_CODES: tuple[int, ...] = (int(DirectionState.SELL_HOLD), int(DirectionState.BUY_HOLD))
MINUTES_PER_DAY = 1440


def code_name(code: int) -> str:
    """Name of a direction-state code."""
    return CLASS_NAMES[CLASS_CODES.index(code)]


def check_labels(name: str, values: object) -> np.ndarray:
    """Validate a 1-D integer array with codes in {-1, 0, 1}."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got ndim={arr.ndim}")
    if arr.size and arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must hold integer codes, got dtype {arr.dtype}")
    out = arr.astype(np.int64)
    if out.size and not np.isin(out, CLASS_CODES).all():
        raise ValueError(f"{name} contains codes outside {CLASS_CODES}")
    return out


def check_same_length(**arrays: np.ndarray) -> int:
    """Return the common length or raise ``ValueError``."""
    lengths = {k: len(v) for k, v in arrays.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"length mismatch: {lengths}")
    return next(iter(lengths.values()))


def check_proba(proba: object, n: int) -> np.ndarray:
    """Validate an ``(n, 3)`` probability matrix."""
    arr = np.asarray(proba, dtype=np.float64)
    if arr.shape != (n, len(CLASS_CODES)):
        raise ValueError(f"proba must have shape ({n}, 3), got {arr.shape}")
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("proba must be finite and non-negative")
    if n and not np.allclose(arr.sum(axis=1), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("proba rows must sum to 1 within 1e-6")
    return arr


def check_minutes(minutes_per_bar: int) -> int:
    """Validate bar size in minutes."""
    if minutes_per_bar < 1:
        raise ValueError("minutes_per_bar must be >= 1")
    return minutes_per_bar


def check_tol(tol: int) -> int:
    """Validate a non-negative tolerance in bars."""
    if tol < 0:
        raise ValueError("tol must be >= 0")
    return tol


def group_ids(groups: object | None, n: int) -> np.ndarray:
    """Map ``groups`` to block numbers 0..g-1; each id must be one contiguous block."""
    if groups is None:
        return np.zeros(n, dtype=np.int64)
    arr = np.asarray(groups)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"groups must be 1-D of length {n}, got shape {arr.shape}")
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    change = arr[1:] != arr[:-1]
    ids = np.concatenate(([0], np.cumsum(change))).astype(np.int64)
    if len(np.unique(arr)) != int(ids[-1]) + 1:
        raise ValueError("each group id must occupy one contiguous block")
    return ids


def group_bounds(gid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per index: first index of its group and exclusive end index of its group."""
    n = len(gid)
    if n == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    starts = np.flatnonzero(np.concatenate(([True], gid[1:] != gid[:-1])))
    ends = np.append(starts[1:], n)
    lens = ends - starts
    return np.repeat(starts, lens), np.repeat(ends, lens)


def bars_per_day(minutes_per_bar: int) -> float:
    """Number of bars in one day."""
    return MINUTES_PER_DAY / check_minutes(minutes_per_bar)


def runs(y: np.ndarray, gid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Maximal runs within groups: ``(start, end_exclusive, value, censored)``.

    A run is censored when it touches the start or the end of its group.
    """
    n = len(y)
    if n == 0:
        e = np.zeros(0, dtype=np.int64)
        return e, e, e, np.zeros(0, dtype=bool)
    brk = np.concatenate(([True], (y[1:] != y[:-1]) | (gid[1:] != gid[:-1])))
    starts = np.flatnonzero(brk)
    ends = np.append(starts[1:], n)
    gstart, gend = group_bounds(gid)
    censored = (starts == gstart[starts]) | (ends == gend[ends - 1])
    return starts, ends, y[starts], censored


def switch_indices(y: np.ndarray, gid: np.ndarray) -> np.ndarray:
    """Indices ``i`` with ``y[i] != y[i-1]`` and ``i-1`` in the same group."""
    if len(y) < 2:  # noqa: PLR2004
        return np.zeros(0, dtype=np.int64)
    mask = (y[1:] != y[:-1]) & (gid[1:] == gid[:-1])
    return np.flatnonzero(mask) + 1


def onset_indices(y: np.ndarray, gid: np.ndarray, state: int) -> np.ndarray:
    """Indices where ``state`` starts inside a group (group-start runs are censored)."""
    if len(y) < 2:  # noqa: PLR2004
        return np.zeros(0, dtype=np.int64)
    mask = (y[1:] == state) & (y[:-1] != state) & (gid[1:] == gid[:-1])
    return np.flatnonzero(mask) + 1


def match_switches(  # noqa: PLR0913, PLR0917
    true_idx: np.ndarray,
    true_dest: np.ndarray,
    pred_idx: np.ndarray,
    pred_dest: np.ndarray,
    gid: np.ndarray,
    tol: int,
) -> np.ndarray:
    """One-to-one greedy matching of predicted to true switches.

    Predicted switches are visited in time order; each takes the unmatched true
    switch of the same group and destination with ``|i_pred - i_true| <= tol``
    and the smallest distance (tie -> earlier true). Returns, per predicted
    switch, the position in ``true_idx`` of its match or ``-1``.
    """
    check_tol(tol)
    result = np.full(len(pred_idx), -1, dtype=np.int64)
    for dest in CLASS_CODES:
        tpos = np.flatnonzero(true_dest == dest)
        tidx = true_idx[tpos]
        used = np.zeros(len(tpos), dtype=bool)
        for ppos in np.flatnonzero(pred_dest == dest):
            p = int(pred_idx[ppos])
            lo = int(np.searchsorted(tidx, p - tol, side="left"))
            hi = int(np.searchsorted(tidx, p + tol, side="right"))
            best = -1
            best_d = tol + 1
            for k in range(lo, hi):
                if used[k] or gid[tidx[k]] != gid[p]:
                    continue
                d = abs(int(tidx[k]) - p)
                if d < best_d:
                    best, best_d = k, d
            if best >= 0:
                used[best] = True
                result[ppos] = tpos[best]
    return result


def match_onsets(
    true_on: np.ndarray,
    pred_on: np.ndarray,
    gid: np.ndarray,
    tol: int,
    horizon: int,
) -> np.ndarray:
    """Match true onsets to the earliest unmatched predicted onset in their window.

    Window for true onset ``i`` is ``[i - tol, i + 2*horizon]`` clipped to the
    group of ``i``. Returns, per true onset, the matched predicted index or ``-1``.
    """
    check_tol(tol)
    gstart, gend = group_bounds(gid)
    result = np.full(len(true_on), -1, dtype=np.int64)
    used = np.zeros(len(pred_on), dtype=bool)
    for t, i_raw in enumerate(true_on):
        i = int(i_raw)
        lo = max(i - tol, int(gstart[i]))
        hi = min(i + 2 * horizon, int(gend[i]) - 1)
        k = int(np.searchsorted(pred_on, lo, side="left"))
        while k < len(pred_on) and pred_on[k] <= hi:
            if not used[k]:
                used[k] = True
                result[t] = pred_on[k]
                break
            k += 1
    return result


def dist_stats(
    values: Sequence[float] | np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    """``(median, p90, mean)`` with linear percentiles; ``None`` triple if empty."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None, None, None
    return (
        float(np.percentile(arr, 50, method="linear")),
        float(np.percentile(arr, 90, method="linear")),
        float(arr.mean()),
    )


def scale(value: float | None, factor: int) -> float | None:
    """Multiply an optional value."""
    return None if value is None else value * factor
