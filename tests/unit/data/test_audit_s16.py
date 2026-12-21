"""Лимиты списков аудита со счётчиками, разбиение по символам, карта покрытия, сводка."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import ms_trend.data.audit as module
from ms_trend.data.audit import AuditConfig, DataAudit, audit_json, run_audit
from ms_trend.data.audit_report import coverage_matrix, render_report
from ms_trend.data.dataset_manifest import _symbol_entries, iso_utc_ms

SAMPLE = Path(__file__).resolve().parents[3] / "fixtures" / "raw" / "sample_minutes.csv"
FIXED: dict[str, Any] = {"created_at": None, "code_version": "test"}
MINUTE = 60_000
DAY = 86_400_000


@pytest.fixture(scope="module")
def sample_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("raw")
    (directory / "sample_minutes.csv").write_bytes(SAMPLE.read_bytes())
    return directory


def test_default_limit() -> None:
    assert AuditConfig().max_items == 1000


def _lists(audit: DataAudit) -> dict[str, dict[str, list[Any]]]:
    return {
        name: {
            "misaligned": s.timestamps.misaligned,
            "dup_full": s.duplicates.full,
            "dup_conflicting": s.duplicates.conflicting,
            "gaps": s.gaps.items,
            "stale": s.stale_runs.items,
            "ohlc": s.ohlc.primary,
            "outliers": s.outliers.items,
            "zero": s.zero_volume.items,
        }
        for name, s in audit.symbols.items()
    }


def _counts(audit: DataAudit) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "misaligned": s.timestamps.misaligned_count,
            "dup_full": (s.duplicates.full_count, s.duplicates.extra_rows_full),
            "dup_conflicting": (s.duplicates.conflicting_count, s.duplicates.rows_in_conflicting),
            "gaps": (s.gaps.count, s.gaps.total_missing_minutes, s.gaps.duration),
            "stale": (s.stale_runs.count, s.stale_runs.rows_in_runs),
            "ohlc": (s.ohlc.primary_count, s.ohlc.counts),
            "outliers": (s.outliers.count, s.outliers.returns_used),
            "zero": s.zero_volume.count,
        }
        for name, s in audit.symbols.items()
    }


def test_full_lists_on_fixtures_match_their_counts(sample_dir: Path) -> None:
    audit = run_audit(sample_dir, **FIXED)
    counts, lists = _counts(audit), _lists(audit)
    for name, s in audit.symbols.items():
        assert len(lists[name]["misaligned"]) == counts[name]["misaligned"]
        assert len(lists[name]["dup_full"]) == counts[name]["dup_full"][0]
        assert len(lists[name]["dup_conflicting"]) == counts[name]["dup_conflicting"][0]
        assert len(lists[name]["gaps"]) == s.gaps.count
        assert len(lists[name]["stale"]) == s.stale_runs.count
        assert len(lists[name]["ohlc"]) == s.ohlc.primary_count == sum(s.ohlc.counts.values())
        assert len(lists[name]["outliers"]) == s.outliers.count
        assert len(lists[name]["zero"]) == s.zero_volume.count


@pytest.mark.parametrize("limit", [1, 2])
def test_limit_truncates_lists_but_keeps_every_count(sample_dir: Path, limit: int) -> None:
    full = run_audit(sample_dir, **FIXED)
    cut = run_audit(sample_dir, config=AuditConfig(max_items=limit), **FIXED)
    assert _counts(cut) == _counts(full)
    assert cut.signal_barrier == full.signal_barrier
    truncated = 0
    for name, lists in _lists(full).items():
        for key, items in lists.items():
            shown = _lists(cut)[name][key]
            assert shown == items[:limit], (name, key)
            truncated += len(items) > limit
    assert truncated > 0


def test_limit_shrinks_audit_json(sample_dir: Path) -> None:
    full = audit_json(run_audit(sample_dir, **FIXED))
    cut_audit = run_audit(sample_dir, config=AuditConfig(max_items=1), **FIXED)
    cut = audit_json(cut_audit)
    assert len(cut) < len(full)
    data = json.loads(cut)
    assert data["params"]["max_items"] == 1
    assert max(len(s["zero_volume"]["items"]) for s in data["symbols"].values()) == 1


def test_report_shows_true_totals_for_truncated_lists(sample_dir: Path) -> None:
    full = run_audit(sample_dir, **FIXED)
    cut = run_audit(sample_dir, config=AuditConfig(max_items=1, top_n=5), **FIXED)
    text = render_report(cut)
    gaps_total = sum(s.gaps.count for s in full.symbols.values())
    gaps_shown = sum(len(s.gaps.items) for s in cut.symbols.values())
    assert gaps_total > gaps_shown
    assert f"top {gaps_shown} of {gaps_total})" in text
    ohlc_total = sum(s.ohlc.primary_count for s in full.symbols.values())
    assert f"of {ohlc_total})" in text
    assert render_report(full) != text


# ------------------------------------------------------------------ разбиение по символам


def _reference_split(work: pd.DataFrame, symbols: pd.Series) -> dict[str, pd.DataFrame]:
    usable = symbols.str.strip() != ""
    clean = work[usable.to_numpy()].reset_index(drop=True)
    names = symbols[usable].reset_index(drop=True)
    return {
        str(name): clean[(names == name).to_numpy()].reset_index(drop=True)
        for name in sorted(set(names.tolist()))
    }


def test_split_symbols_equals_naive_reference_on_many_shuffled_symbols() -> None:
    rng = np.random.default_rng(3)
    names = [*(f"S{i:03d}" for i in range(120)), " S001", "s001", "S001 ", "ü", "007"]
    size = 4000
    chosen = rng.choice(np.array([*names, "", "  "], dtype=object), size=size)
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                1_767_225_600_000 + MINUTE * rng.integers(0, 500, size), unit="ms", utc=True
            ),
            "symbol": pd.array(chosen, dtype="string"),
            "rd_value": rng.normal(size=size),
            "open": rng.normal(size=size),
            "high": rng.normal(size=size),
            "low": rng.normal(size=size),
            "close": rng.normal(size=size),
            "volume": rng.normal(size=size),
            "signal_barrier": rng.integers(-1, 2, size),
        }
    )
    work, symbols = module._working_frame(frame, [])
    got = module._split_symbols(work, symbols)
    want = _reference_split(work, symbols)
    assert [s.name for s in got] == list(want)
    for sym in got:
        pd.testing.assert_frame_equal(sym.rows, want[sym.name], check_exact=True)
        assert sym.grid["ts"].is_monotonic_increasing
        assert sym.grid["ts"].is_unique


# ------------------------------------------------------------------ статистика символов манифеста


def test_symbol_entries_match_naive_loop() -> None:
    rng = np.random.default_rng(5)
    size = 3000
    names = rng.choice(np.array(["AAA", "BBB", "", " X", "007", "CCC"], dtype=object), size=size)
    stamps = 1_767_225_600_000 + MINUTE * rng.integers(0, 2000, size)
    stamps[::97] = 5  # вне epoch-ms: в rows учитывается, в диапазоне — нет
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(stamps, unit="ms", utc=True),
            "symbol": pd.array(names, dtype="string"),
        }
    )
    frame.loc[::211, "timestamp"] = pd.NaT
    got = {e.symbol: e for e in _symbol_entries(frame)}
    assert list(got) == sorted(got)
    assert "" not in got
    ms = frame["timestamp"].dt.tz_localize(None).astype("datetime64[ms]").astype("int64")
    for symbol, entry in got.items():
        mask = (frame["symbol"] == symbol).to_numpy()
        assert entry.rows == int(mask.sum())
        ok = mask & frame["timestamp"].notna().to_numpy() & (ms >= 10**12).to_numpy()
        ok &= (ms < 10**13).to_numpy()
        if ok.any():
            assert entry.first_ts is not None
            assert entry.first_ts == iso_utc_ms(int(ms[ok].min()))
            assert entry.last_ts == iso_utc_ms(int(ms[ok].max()))
        else:
            assert entry.first_ts is None
            assert entry.last_ts is None


# ------------------------------------------------------------------ карта покрытия


def test_coverage_matrix_symbol_by_day() -> None:
    day0 = 20_000 * DAY
    grids = {
        "B": pd.DataFrame({"ts": day0 + DAY + np.arange(720) * MINUTE}),
        "A": pd.DataFrame(
            {
                "ts": np.concatenate(
                    [day0 + np.arange(1440) * MINUTE, day0 + 2 * DAY + np.arange(144) * MINUTE]
                )
            }
        ),
        "E": pd.DataFrame({"ts": np.array([], dtype=np.int64)}),
    }
    matrix, names, first = coverage_matrix(grids)
    assert names == ["A", "B", "E"]
    assert first == 20_000
    assert matrix.shape == (3, 3)
    np.testing.assert_allclose(matrix[0], [1.0, 0.0, 0.1])
    np.testing.assert_allclose(matrix[1], [0.0, 0.5, 0.0])
    np.testing.assert_allclose(matrix[2], [0.0, 0.0, 0.0])
    empty, no_names, _ = coverage_matrix({})
    assert empty.shape == (0, 0)
    assert no_names == []


def test_audit_json_is_valid_deterministic_and_keeps_flat_items_on_one_line(
    sample_dir: Path,
) -> None:
    when = dt.datetime(2026, 12, 9, tzinfo=dt.UTC)
    audit = run_audit(sample_dir, created_at=when, code_version="test")
    text = audit_json(audit)
    assert text == audit_json(run_audit(sample_dir, created_at=when, code_version="test"))
    assert text.endswith("}\n")
    data = json.loads(text)
    assert data["symbols"]["BTCUSDT"]["gaps"]["count"] == audit.symbols["BTCUSDT"].gaps.count
    assert '{"missing_minutes": ' in text
    assert list(data) == sorted(data)


def test_report_caps_per_file_tables(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    header = SAMPLE.read_text(encoding="utf-8").splitlines()[0]
    first = SAMPLE.read_text(encoding="utf-8").splitlines()[1]
    for i in range(60):
        folder = directory / f"day{i:02d}"
        folder.mkdir(parents=True)
        (folder / "A.csv").write_text(f"{header}\n{first}\n", encoding="utf-8")
    audit = run_audit(directory, **FIXED)
    assert [f.name for f in audit.inputs.files][:2] == ["day00/A.csv", "day01/A.csv"]
    text = render_report(audit)
    assert "top 50 of 60" in text
    assert "day59/A.csv" not in text
    assert len(audit.inputs.files) == 60
