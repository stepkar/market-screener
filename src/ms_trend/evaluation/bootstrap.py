"""Доверительные интервалы методом скользящего блочного bootstrap."""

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
    """Перцентильный ДИ; ``low``/``high`` равны ``None``, если нет валидных реплик."""

    point: float | None
    low: float | None
    high: float | None
    n_boot: int
    n_invalid: int
    block_len: int
    seed: int
    alpha: float


def _blocks(gid: np.ndarray, block_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Начала и длины блоков: все полные окна внутри группы либо целиком короткая группа."""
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
    """Перцентильный ДИ для ``metric_fn(*arrays)`` через скользящий блочный bootstrap.

    Блоками служат все окна ``[s, s + block_len)`` внутри одной группы (группа короче
    ``block_len`` идёт одним блоком). Равномерно с ``default_rng(seed)`` выбирается
    ``ceil(n / block_len)`` блоков, склеивается и обрезается до ``n``; одни и те же
    индексы применяются ко всем массивам. Если из-за коротких групп длина меньше ``n``,
    добираются новые пачки по ``ceil(n / block_len)`` блоков, пока не наберётся ``n``.
    Неконечные реплики отбрасываются и учитываются в ``n_invalid``. Берите
    ``block_len >= horizon``. Метрики последовательностей (переключения, задержка) так
    бутстрэпить НЕЛЬЗЯ: ресэмплинг ломает смежность баров.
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
    """ДИ разности ``metric(y_true, pred_a) - metric(y_true, pred_b)`` на общих репликах.

    Обе модели оцениваются на одних и тех же ресэмплах. Берите ``block_len >= horizon``.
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


# ------------------------------------------------------------------ панель (календарные блоки)

PANEL_BLOCK_MINUTES = 60
_MS_PER_MINUTE = 60_000


def _panel_blocks(timestamps_ms: np.ndarray, block_minutes: int) -> tuple[np.ndarray, np.ndarray]:
    """Порядок строк по календарным блокам и ``(start, length)`` каждого блока в этом порядке."""
    ts = np.asarray(timestamps_ms, dtype=np.int64)
    if ts.ndim != 1 or len(ts) == 0:
        raise ValueError("timestamps must be a non-empty 1-D array")
    if block_minutes < 1:
        raise ValueError("block_minutes must be >= 1")
    block = ts // (block_minutes * _MS_PER_MINUTE)
    order = np.argsort(block, kind="stable")
    _, first, counts = np.unique(block[order], return_index=True, return_counts=True)
    return order, np.stack([first, counts])


def _draw_panel(rng: np.random.Generator, order: np.ndarray, spans: np.ndarray) -> np.ndarray:
    """Строки ``n_blocks`` календарных блоков с возвращением; все символы блока вместе."""
    n_blocks = spans.shape[1]
    pick = rng.integers(0, n_blocks, size=n_blocks)
    starts, lens = spans[0][pick], spans[1][pick]
    offsets = np.cumsum(lens) - lens
    return order[np.repeat(starts - offsets, lens) + np.arange(int(lens.sum()))]


def _run_panel(  # noqa: PLR0913
    stat: Callable[[np.ndarray], float],
    timestamps_ms: np.ndarray,
    *,
    block_minutes: int,
    n_boot: int,
    alpha: float,
    seed: int,
) -> BootstrapCI:
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    order, spans = _panel_blocks(timestamps_ms, block_minutes)
    rng = np.random.default_rng(seed)
    point = float(stat(np.arange(len(timestamps_ms))))
    reps = [float(stat(_draw_panel(rng, order, spans))) for _ in range(n_boot)]
    valid = [v for v in reps if math.isfinite(v)]
    low: float | None = None
    high: float | None = None
    if valid:
        low, high = (
            float(v)
            for v in np.percentile(valid, [100 * alpha / 2, 100 * (1 - alpha / 2)], method="linear")
        )
    return BootstrapCI(
        point=point if math.isfinite(point) else None,
        low=low,
        high=high,
        n_boot=n_boot,
        n_invalid=n_boot - len(valid),
        block_len=block_minutes,
        seed=seed,
        alpha=alpha,
    )


def panel_bootstrap_ci(  # noqa: PLR0913
    metric_fn: Callable[..., float],
    arrays: Sequence[np.ndarray],
    *,
    timestamps_ms: np.ndarray,
    block_minutes: int = PANEL_BLOCK_MINUTES,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int,
) -> BootstrapCI:
    """Перцентильный ДИ для ``metric_fn(*arrays)`` с ресэмплингом календарных блоков по панели.

    Инструменты движутся синхронно (общий рынок), поэтому строки одного календарного блока
    (``timestamp // block_minutes``) не разрезаются: блок попадает в реплику сразу со всеми
    символами, с возвращением тянется ``n_blocks`` блоков. Поле ``block_len`` в результате
    указано в минутах. Только для поточечных метрик (macro-F1, accuracy): переключения и
    задержки требуют смежности, которую ресэмплинг разрушает. ``block_minutes`` должно быть
    не меньше горизонта метки.
    """
    arrs = _check_arrays([*arrays, timestamps_ms])[:-1]

    def stat(idx: np.ndarray) -> float:
        return float(metric_fn(*[a[idx] for a in arrs]))

    return _run_panel(
        stat,
        np.asarray(timestamps_ms),
        block_minutes=block_minutes,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )


def panel_paired_difference_ci(  # noqa: PLR0913
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    timestamps_ms: np.ndarray,
    block_minutes: int = PANEL_BLOCK_MINUTES,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int,
) -> BootstrapCI:
    """ДИ разности ``metric(y, a) - metric(y, b)`` на общих панельных репликах (по блокам)."""
    yt, pa, pb, ts = _check_arrays([y_true, pred_a, pred_b, timestamps_ms])

    def stat(idx: np.ndarray) -> float:
        return float(metric_fn(yt[idx], pa[idx])) - float(metric_fn(yt[idx], pb[idx]))

    return _run_panel(stat, ts, block_minutes=block_minutes, n_boot=n_boot, alpha=alpha, seed=seed)
