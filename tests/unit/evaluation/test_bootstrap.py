"""Тесты блочного бутстрэпа и доверительных интервалов для парных разностей."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ms_trend.evaluation._sequences import group_ids
from ms_trend.evaluation.bootstrap import (
    BootstrapCI,
    _blocks,
    block_bootstrap_ci,
    paired_difference_ci,
)


def _mean(x: np.ndarray) -> float:
    return float(np.mean(x))


def _noise(n: int = 200) -> np.ndarray:
    return np.random.default_rng(123).normal(size=n)


def test_same_seed_identical_different_seed_differs() -> None:
    x = _noise()
    a = block_bootstrap_ci(_mean, [x], block_len=5, n_boot=200, seed=7)
    b = block_bootstrap_ci(_mean, [x], block_len=5, n_boot=200, seed=7)
    c = block_bootstrap_ci(_mean, [x], block_len=5, n_boot=200, seed=8)
    assert a == b
    assert (a.low, a.high) != (c.low, c.high)
    assert (a.n_boot, a.block_len, a.seed, a.alpha) == (200, 5, 7, 0.05)


def test_ci_contains_point_and_is_ordered() -> None:
    x = _noise(400)
    r = block_bootstrap_ci(_mean, [x], block_len=10, n_boot=500, seed=1)
    assert r.point == pytest.approx(float(x.mean()))
    assert r.point is not None
    assert r.low is not None
    assert r.high is not None
    assert r.low <= r.point <= r.high
    assert r.n_invalid == 0


def test_constant_metric_gives_degenerate_ci() -> None:
    # чередование 0 и 1 при чётном block_len: среднее каждого блока 0.5 -> все бутстрэп-оценки 0.5
    x = np.tile([0.0, 1.0], 100)
    r = block_bootstrap_ci(_mean, [x], block_len=2, n_boot=50, seed=3)
    assert (r.point, r.low, r.high) == (0.5, 0.5, 0.5)


def test_blocks_golden_with_short_group() -> None:
    # группы: A — индексы 0..1 (длина 2 < block_len=4 -> один блок длины 2), B — 2..11 (длина 10)
    # окна в B: начала 2..8 (7 окон) длины 4
    gid = group_ids(np.array(["A"] * 2 + ["B"] * 10), 12)
    starts, lens = _blocks(gid, 4)
    assert starts.tolist() == [0, 2, 3, 4, 5, 6, 7, 8]
    assert lens.tolist() == [2, 4, 4, 4, 4, 4, 4, 4]


def test_blocks_never_cross_groups() -> None:
    sizes = [7, 7, 6]
    groups = np.repeat(["A", "B", "C"], sizes)
    n = sum(sizes)
    block_len = 3
    seen: list[np.ndarray] = []

    def record(idx: np.ndarray) -> float:
        seen.append(idx.copy())
        return 0.0

    block_bootstrap_ci(
        record, [np.arange(n)], block_len=block_len, n_boot=60, seed=5, groups=groups
    )
    assert len(seen) == 61  # точечная оценка + 60 бутстрэп-выборок
    assert (seen[0] == np.arange(n)).all()
    for idx in seen[1:]:
        assert len(idx) == n
        for k in range(0, n, block_len):  # ceil(20/3)=7 блоков по 3, последний усечён до 2
            chunk = idx[k : k + block_len]
            assert (np.diff(chunk) == 1).all()  # подряд идущие индексы
            assert len(set(groups[chunk])) == 1  # внутри одной группы


def test_short_groups_are_whole_blocks_and_length_is_n() -> None:
    groups = np.repeat(["A", "B", "C"], [2, 2, 2])
    seen: list[int] = []

    def record(idx: np.ndarray) -> float:
        seen.append(len(idx))
        assert (idx >= 0).all()
        assert (idx < 6).all()
        return float(len(idx))

    r = block_bootstrap_ci(record, [np.arange(6)], block_len=4, n_boot=30, seed=2, groups=groups)
    assert set(seen) == {6}
    assert r.n_invalid == 0


def test_metric_applied_to_same_index_on_all_arrays() -> None:
    a = np.arange(50)
    b = a * 10

    def check(x: np.ndarray, y: np.ndarray) -> float:
        assert (y == x * 10).all()
        return 1.0

    r = block_bootstrap_ci(check, [a, b], block_len=4, n_boot=20, seed=0)
    assert (r.point, r.low, r.high) == (1.0, 1.0, 1.0)


def test_non_finite_replicates_are_dropped_and_counted() -> None:
    calls = {"n": 0}

    def flaky(x: np.ndarray) -> float:
        calls["n"] += 1
        return float("nan") if calls["n"] % 2 == 0 else 1.0

    # вызов 1 — точечная оценка (конечная); реплика k — вызов k+1 -> чётные вызовы NaN (1, 3, 5...)
    r = block_bootstrap_ci(flaky, [np.arange(10)], block_len=2, n_boot=10, seed=0)
    assert r.n_invalid == 5
    assert (r.low, r.high) == (1.0, 1.0)


def test_all_invalid_gives_none_and_json_safe() -> None:
    r = block_bootstrap_ci(lambda x: float("nan"), [np.arange(10)], block_len=2, n_boot=5, seed=0)
    assert (r.point, r.low, r.high) == (None, None, None)
    assert r.n_invalid == 5
    d = r.to_dict()
    assert d["low"] is None
    json.dumps(d, allow_nan=False)


def test_alpha_controls_percentiles() -> None:
    x = _noise(300)
    wide = block_bootstrap_ci(_mean, [x], block_len=5, n_boot=300, alpha=0.01, seed=4)
    narrow = block_bootstrap_ci(_mean, [x], block_len=5, n_boot=300, alpha=0.5, seed=4)
    assert wide.low is not None
    assert wide.high is not None
    assert narrow.low is not None
    assert narrow.high is not None
    assert wide.low <= narrow.low
    assert wide.high >= narrow.high


def _acc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(y == p))


def test_paired_difference_identical_predictions_is_zero() -> None:
    y = np.random.default_rng(0).integers(-1, 2, size=120)
    p = np.random.default_rng(1).integers(-1, 2, size=120)
    r = paired_difference_ci(_acc, y, p, p.copy(), block_len=5, n_boot=100, seed=9)
    assert (r.point, r.low, r.high) == (0.0, 0.0, 0.0)


def test_paired_difference_uses_shared_indices() -> None:
    n = 60
    y = np.arange(n)
    pa = y + 1000
    pb = y + 2000
    seen: list[np.ndarray] = []

    def record(yt: np.ndarray, p: np.ndarray) -> float:
        seen.append(p - yt)  # сдвиг задаёт модель; в yt лежат индексы бутстрэп-выборки
        seen.append(yt.copy())
        return float(yt.mean()) * (1.0 if p[0] - yt[0] == 1000 else 0.5)

    paired_difference_ci(record, y, pa, pb, block_len=4, n_boot=10, seed=1)
    calls = seen[0::2], seen[1::2]
    assert len(calls[1]) == 2 * 11  # (точечная оценка + 10 выборок) x 2 модели
    for k in range(0, len(calls[1]), 2):
        assert (calls[1][k] == calls[1][k + 1]).all()  # обе модели получили одни и те же индексы
        assert (calls[0][k] == 1000).all()
        assert (calls[0][k + 1] == 2000).all()


def test_paired_difference_deterministic_with_groups() -> None:
    rng = np.random.default_rng(5)
    y = rng.integers(-1, 2, size=90)
    a = np.where(rng.random(90) < 0.7, y, 0)
    b = np.where(rng.random(90) < 0.5, y, 0)
    groups = np.repeat(["x", "y", "z"], 30)
    kw = {"block_len": 5, "n_boot": 100, "seed": 11, "groups": groups}
    r1 = paired_difference_ci(_acc, y, a, b, **kw)  # type: ignore[arg-type]
    r2 = paired_difference_ci(_acc, y, a, b, **kw)  # type: ignore[arg-type]
    assert isinstance(r1, BootstrapCI)
    assert r1 == r2
    assert r1.point == pytest.approx(_acc(y, a) - _acc(y, b))


def test_validation_errors() -> None:
    x = np.arange(10.0)
    with pytest.raises(ValueError, match="block_len"):
        block_bootstrap_ci(_mean, [x], block_len=0, seed=0)
    with pytest.raises(ValueError, match="n_boot"):
        block_bootstrap_ci(_mean, [x], block_len=2, n_boot=0, seed=0)
    for alpha in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="alpha"):
            block_bootstrap_ci(_mean, [x], block_len=2, alpha=alpha, seed=0)
    with pytest.raises(ValueError, match="empty"):
        block_bootstrap_ci(_mean, [np.array([])], block_len=2, seed=0)
    with pytest.raises(ValueError, match="arrays"):
        block_bootstrap_ci(_mean, [], block_len=2, seed=0)
    with pytest.raises(ValueError, match="length mismatch"):
        block_bootstrap_ci(lambda a, b: 0.0, [x, x[:5]], block_len=2, seed=0)
    with pytest.raises(ValueError, match="contiguous"):
        block_bootstrap_ci(
            _mean, [np.arange(3.0)], block_len=1, seed=0, groups=np.array(["A", "B", "A"])
        )
    with pytest.raises(ValueError, match="block_len"):
        paired_difference_ci(_acc, x, x, x, block_len=0, seed=0)


def test_mixed_short_and_long_groups_truncate_to_n() -> None:
    # группы по 1, 2 и 20 баров при block_len=5: короткие блоки по 1/2 бара и 16 длинных окон
    groups = np.repeat(["A", "B", "C"], [1, 2, 20])
    lengths: list[int] = []
    ids: list[np.ndarray] = []

    def record(idx: np.ndarray) -> float:
        lengths.append(len(idx))
        ids.append(idx.copy())
        return 0.0

    block_bootstrap_ci(record, [np.arange(23)], block_len=5, n_boot=40, seed=3, groups=groups)
    assert set(lengths) == {23}
    assert all(((i >= 0) & (i < 23)).all() for i in ids)
