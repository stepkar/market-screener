"""Moving-block bootstrap confidence intervals (Arch. §9.1 "significance")."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ms_trend.evaluation._result import Result
from ms_trend.evaluation._sequences import group_bounds, group_ids

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


@dataclass(frozen=True)
class BootstrapCI(Result):
    """Percentile CI; ``low``/``high`` are ``None`` if no valid replicate exists."""

    point: float | None
    low: float | None
    high: float | None
    n_boot: int
    n_invalid: int
    block_len: int
    seed: int
    alpha: float


def _blocks(gid: np.ndarray, block_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Block starts and lengths: every full window inside a group, or the short group."""
    gstart, gend = group_bounds(gid)
    starts: list[np.ndarray] = []
    lens: list[np.ndarray] = []
    pos = 0
    n = len(gid)
    while pos < n:
        a, b = int(gstart[pos]), int(gend[pos])
        if b - a < block_len:
            starts.append(np.array([a]))
            lens.append(np.array([b - a]))
        else:
            s = np.arange(a, b - block_len + 1)
            starts.append(s)
            lens.append(np.full(len(s), block_len))
        pos = b
    return np.concatenate(starts), np.concatenate(lens)


def _draw_indices(
    rng: np.random.Generator, starts: np.ndarray, lens: np.ndarray, n: int, block_len: int
) -> np.ndarray:
    k = math.ceil(n / block_len)
    chosen: list[np.ndarray] = []
    total = 0
    while total < n:
        pick = rng.integers(0, len(starts), size=k)
        chosen.append(pick)
        total += int(lens[pick].sum())
    pick_all = np.concatenate(chosen)
    ls = lens[pick_all]
    offsets = np.cumsum(ls) - ls
    idx = np.repeat(starts[pick_all] - offsets, ls) + np.arange(int(ls.sum()))
    return idx[:n]


def _run(  # noqa: PLR0913
    stat: Callable[[np.ndarray], float],
    n: int,
    *,
    block_len: int,
    n_boot: int,
    alpha: float,
    seed: int,
    groups: np.ndarray | None,
) -> BootstrapCI:
    if block_len < 1:
        raise ValueError("block_len must be >= 1")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n == 0:
        raise ValueError("empty input")
    gid = group_ids(groups, n)
    starts, lens = _blocks(gid, block_len)
    rng = np.random.default_rng(seed)
    point = float(stat(np.arange(n)))
    reps: list[float] = []
    for _ in range(n_boot):
        val = float(stat(_draw_indices(rng, starts, lens, n, block_len)))
        if math.isfinite(val):
            reps.append(val)
    low: float | None = None
    high: float | None = None
    if reps:
        low, high = (
            float(v)
            for v in np.percentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)], method="linear")
        )
    return BootstrapCI(
        point=point if math.isfinite(point) else None,
        low=low,
        high=high,
        n_boot=n_boot,
        n_invalid=n_boot - len(reps),
        block_len=block_len,
        seed=seed,
        alpha=alpha,
    )


def _check_arrays(arrays: Sequence[np.ndarray]) -> list[np.ndarray]:
    arrs = [np.asarray(a) for a in arrays]
    if not arrs:
        raise ValueError("arrays must not be empty")
    lengths = {len(a) for a in arrs}
    if len(lengths) > 1:
        raise ValueError(f"length mismatch: {sorted(lengths)}")
    return arrs


def block_bootstrap_ci(  # noqa: PLR0913
    metric_fn: Callable[..., float],
    arrays: Sequence[np.ndarray],
    *,
    block_len: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int,
    groups: np.ndarray | None = None,
) -> BootstrapCI:
    """Moving-block bootstrap percentile CI of ``metric_fn(*arrays)``.

    Blocks are all windows ``[s, s + block_len)`` inside one group (a group shorter
    than ``block_len`` is a single block). ``ceil(n / block_len)`` blocks are drawn
    uniformly with ``default_rng(seed)``, concatenated and truncated to ``n``; the
    same index is applied to every array. If short groups make the concatenation
    shorter than ``n``, further batches of ``ceil(n / block_len)`` blocks are drawn
    until at least ``n`` indices exist. Non-finite replicates are dropped and
    counted in ``n_invalid``. Use ``block_len >= horizon``. Sequence metrics
    (switches, delay) must NOT be bootstrapped this way: resampling breaks the
    adjacency they rely on.
    """
    arrs = _check_arrays(arrays)

    def stat(idx: np.ndarray) -> float:
        return float(metric_fn(*[a[idx] for a in arrs]))

    return _run(
        stat,
        len(arrs[0]),
        block_len=block_len,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
        groups=groups,
    )


def paired_difference_ci(  # noqa: PLR0913
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    block_len: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int,
    groups: np.ndarray | None = None,
) -> BootstrapCI:
    """CI of ``metric(y_true, pred_a) - metric(y_true, pred_b)`` on shared resamples.

    Both models see the same resampled indices. Use ``block_len >= horizon``.
    """
    yt, pa, pb = _check_arrays([y_true, pred_a, pred_b])

    def stat(idx: np.ndarray) -> float:
        return float(metric_fn(yt[idx], pa[idx])) - float(metric_fn(yt[idx], pb[idx]))

    return _run(
        stat,
        len(yt),
        block_len=block_len,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
        groups=groups,
    )
