"""Сэмплер окон: окна не пересекают разрывы, счётчики совпадают с ручным расчётом."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import DS_COLUMNS
from ms_trend.data.clean import build_clean, read_clean
from ms_trend.data.sampling import (
    MINUTE_MS,
    SampleExclusion,
    build_sample_index,
    sample_symbol,
)

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
W = 64


def make_frame(
    runs: list[int],
    gaps: list[int],
    stale_rows: set[int] | None = None,
    t0: int = 1_767_225_600_000,
) -> pd.DataFrame:
    """Серии подряд идущих минут; ``gaps[i]`` пропущенных минут перед серией i+1."""
    ts: list[int] = []
    seg: list[int] = []
    cur = t0
    for k, length in enumerate(runs):
        for _ in range(length):
            ts.append(cur)
            seg.append(k)
            cur += MINUTE_MS
        cur += (gaps[k] if k < len(gaps) else 1) * MINUTE_MS
    n = len(ts)
    rng = np.random.default_rng(0)
    data = rng.normal(size=(n, 6))
    frame = pd.DataFrame(data, columns=list(DS_COLUMNS))
    frame.insert(0, "symbol", "AAA")
    frame.insert(0, "timestamp", np.array(ts, dtype=np.int64))
    frame["segment_id"] = np.array(seg, dtype=np.int32)
    flags = np.zeros(n, dtype=bool)
    for i in stale_rows or ():
        flags[i] = True
    frame["stale_run"] = flags
    frame["outlier"] = False
    return frame


def manual_count(frame: pd.DataFrame, window: int = W) -> int:
    """Наивный цикл: по сегментам концы j >= window-1 без stale-строк внутри окна."""
    total = 0
    for _, grp in frame.groupby("segment_id", sort=True):
        flags = [bool(x) for x in grp["stale_run"]]
        for j in range(window - 1, len(flags)):
            if not any(flags[j - window + 1 : j + 1]):
                total += 1
    return total


def test_simple_counts_and_reasons() -> None:
    frame = make_frame([100, 70], [3], stale_rows={80})
    sw = sample_symbol("AAA", frame)
    # seg0: концы 63..99 (37) минус окна со строкой 80: j в 80..99 (20) -> 17
    # seg1: 70 строк -> 7
    assert len(sw) == 24 == manual_count(frame)
    assert sw.exclusions == {
        "warmup": 63,
        "segment_break": 63,  # концы 100..162 пересекают границу
        "stale_run": 20,
    }
    assert sum(sw.exclusions.values()) + len(sw) == len(frame)


def test_view_is_zero_copy_and_shape() -> None:
    frame = make_frame([200], [])
    sw = sample_symbol("AAA", frame)
    assert sw.view.shape == (200 - W + 1, W, 6)
    assert np.shares_memory(sw.view, sw.values)
    batch = sw.gather(np.array([0, 5]))
    assert batch.shape == (2, W, 6)
    assert not np.shares_memory(batch, sw.values)
    expect = frame[list(DS_COLUMNS)].to_numpy()[5 : 5 + W]
    np.testing.assert_array_equal(batch[1], expect)
    assert sw.gather().shape == (len(sw), W, 6)
    assert int(sw.timestamps[1]) == int(frame["timestamp"].iloc[W])


def test_timestamp_gap_inside_same_segment_id_excluded() -> None:
    frame = make_frame([100], [])
    frame.loc[50:, "timestamp"] += MINUTE_MS  # скрытый гэп при том же segment_id
    sw = sample_symbol("AAA", frame)
    assert len(sw) == 0
    assert sw.exclusions["segment_break"] > 0


def test_short_and_empty() -> None:
    sw = sample_symbol("AAA", make_frame([10], []))
    assert len(sw) == 0
    assert sw.view.shape == (0, W, 6)
    assert sw.exclusions == {"warmup": 10, "segment_break": 0, "stale_run": 0}
    empty = sample_symbol("AAA", make_frame([10], []).iloc[:0])
    assert len(empty) == 0
    assert build_sample_index({}).frame().empty


def test_validation_errors() -> None:
    frame = make_frame([80], [])
    with pytest.raises(DataValidationError, match="lacks columns"):
        sample_symbol("AAA", frame.drop(columns="stale_run"))
    with pytest.raises(DataValidationError, match="window"):
        sample_symbol("AAA", frame, window=0)
    with pytest.raises(DataValidationError, match="increasing"):
        sample_symbol("AAA", frame.iloc[::-1])
    bad = frame.copy()
    bad.loc[10, "segment_id"] = 5
    with pytest.raises(DataValidationError, match="non-decreasing"):
        sample_symbol("AAA", bad)
    as_dt = frame.copy()
    as_dt["timestamp"] = pd.to_datetime(as_dt["timestamp"], unit="ms", utc=True)
    np.testing.assert_array_equal(
        sample_symbol("AAA", as_dt).timestamps, sample_symbol("AAA", frame).timestamps
    )
    as_str = frame.copy()
    as_str["timestamp"] = as_str["timestamp"].astype(str)
    with pytest.raises(DataValidationError, match="datetime64"):
        sample_symbol("AAA", as_str)


def test_other_window_size() -> None:
    frame = make_frame([20, 12], [2])
    sw = sample_symbol("AAA", frame, window=8)
    assert len(sw) == (20 - 7) + (12 - 7) == manual_count(frame, 8)


@settings(max_examples=60, deadline=None)
@given(
    runs=st.lists(st.integers(1, 150), min_size=1, max_size=5),
    gaps=st.lists(st.integers(1, 5), min_size=5, max_size=5),
    stale=st.sets(st.integers(0, 700), max_size=6),
)
def test_no_window_crosses_break(runs: list[int], gaps: list[int], stale: set[int]) -> None:
    frame = make_frame(runs, gaps, {s for s in stale if s < sum(runs)})
    sw = sample_symbol("AAA", frame)
    seg = frame["segment_id"].to_numpy()
    ts = frame["timestamp"].to_numpy()
    flags = frame["stale_run"].to_numpy()
    for end in sw.end_rows:
        rows = slice(int(end) - W + 1, int(end) + 1)
        assert len(set(seg[rows])) == 1
        assert (np.diff(ts[rows]) == MINUTE_MS).all()
        assert not flags[rows].any()
    assert len(sw) == manual_count(frame)
    assert sum(sw.exclusions.values()) + len(sw) == len(frame)


@pytest.fixture(scope="module")
def clean_frames(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pd.DataFrame]:
    base = tmp_path_factory.mktemp("samp")
    raw = base / "raw"
    raw.mkdir()
    (raw / "sample_minutes.csv").write_bytes(SAMPLE.read_bytes())
    build_clean(raw, out_dir=base / "v1", manifest_out=base / "clean-v1.json")
    return read_clean(base / "v1", manifest=base / "clean-v1.json")


def test_fixtures_count_matches_manual(clean_frames: dict[str, pd.DataFrame]) -> None:
    index = build_sample_index(clean_frames)
    assert set(index.symbols) == set(clean_frames)
    for name, frame in clean_frames.items():
        assert len(index.symbols[name]) == manual_count(frame)
        assert len(index.symbols[name]) > 0
    assert len(index) == sum(manual_count(f) for f in clean_frames.values())
    reasons = index.exclusions()
    assert set(reasons) == {r.value for r in SampleExclusion}
    assert reasons["segment_break"] > 0
    assert reasons["stale_run"] > 0
    rows = sum(len(f) for f in clean_frames.values())
    assert len(index) + sum(reasons.values()) == rows
    table = index.frame()
    assert len(table) == len(index)
    assert list(table.columns) == ["symbol", "timestamp", "end_row", "segment_id"]
