"""Аудит данных: совпадение с каталогом, эталонные кейсы, утечки, poison-тесты, детерминизм."""

from __future__ import annotations

import datetime as dt
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

import ms_trend.data.audit as module
from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import RAW_COLUMNS
from ms_trend.data.audit import (
    AuditConfig,
    audit_json,
    defects_view,
    run_audit,
    run_audit_with_frame,
    symbol_grids,
    write_audit_json,
)
from ms_trend.data.dataset_manifest import (
    RawDataChangedError,
    build_manifest,
    file_digest,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[3]
RAW_FIXTURES = ROOT / "fixtures" / "raw"
SAMPLE = RAW_FIXTURES / "sample_minutes.csv"
HEADER = ",".join(RAW_COLUMNS)
T0 = 1_767_225_600_000
MIN = 60_000
STAMP = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)
FIXED: dict[str, Any] = {"created_at": STAMP, "code_version": "test"}


def ts(i: int) -> int:
    return T0 + i * MIN


def row(  # noqa: PLR0913
    i: int,
    symbol: str = "AAA",
    *,
    rd: str | float | None = None,
    price: float | None = None,
    open_: float | None = None,
    high: float | None = None,
    low: float | None = None,
    close: float | None = None,
    volume: float | None = None,
    sb: int | str = 0,
    offset: int = 0,
) -> str:
    """CSV-строка для минуты ``i``; по умолчанию значения уникальны для каждой минуты."""
    base = 100.0 + i * 0.01 if price is None else price
    rd_value = i * 0.001 if rd is None else rd
    o = base if open_ is None else open_
    c = base + 0.005 if close is None else close
    h = base + 0.1 if high is None else high
    low_ = base - 0.1 if low is None else low
    vol = 1.0 + i if volume is None else volume
    return f"{ts(i) + offset},{symbol},{rd_value},{o},{h},{low_},{c},{vol},{sb}"


def make_raw(
    tmp_path: Path, lines: list[str], *, header: str = HEADER, name: str = "a.csv"
) -> Path:
    directory = tmp_path / "raw"
    directory.mkdir(exist_ok=True)
    (directory / name).write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    return directory


def audit_of(
    tmp_path: Path, lines: list[str], *, config: AuditConfig | None = None, header: str = HEADER
) -> module.DataAudit:
    return run_audit(make_raw(tmp_path, lines, header=header), config=config, **FIXED)


@pytest.fixture
def sample_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "sample_minutes.csv").write_bytes(SAMPLE.read_bytes())
    return directory


# ------------------------------------------------------------------ фикстуры: каталог


def _key(entry: dict[str, Any]) -> tuple[str, int, str, str]:
    return (
        entry["symbol"],
        entry["timestamp_ms"],
        entry["kind"],
        json.dumps(entry["details"], sort_keys=True),
    )


def test_audit_matches_defect_catalog_exactly(sample_dir: Path) -> None:
    audit = run_audit(sample_dir, **FIXED)
    catalog = json.loads((RAW_FIXTURES / "defects.json").read_text(encoding="utf-8"))["defects"]
    view = defects_view(audit)
    assert len(view) == len(catalog) == 30
    assert sorted(view, key=_key) == sorted(catalog, key=_key)
    # каталог хранится отсортированным по (symbol, timestamp_ms, kind): ждём тот же порядок
    stored = [(d["symbol"], d["timestamp_ms"], d["kind"]) for d in catalog]
    assert [(d["symbol"], d["timestamp_ms"], d["kind"]) for d in view] == stored


def test_fixture_outliers_only_near_catalogued_defects(sample_dir: Path) -> None:
    """Естественных выбросов при k по умолчанию быть не должно: помеченные строки (сейчас их нет)
    могут попадать только в +-1 минуту от дефекта из каталога."""
    audit = run_audit(sample_dir, **FIXED)
    catalog = json.loads((RAW_FIXTURES / "defects.json").read_text(encoding="utf-8"))["defects"]
    for symbol, sym in audit.symbols.items():
        near = [d["timestamp_ms"] for d in catalog if d["symbol"] == symbol]
        for outlier in sym.outliers.items:
            assert any(abs(outlier.timestamp_ms - t) <= MIN for t in near), outlier
    assert all(sym.outliers.items == [] for sym in audit.symbols.values())  # ни одного случайного
    assert not audit.schema_audit.critical
    assert audit.notes == []
    assert audit.symbol_check.variants == []


def test_fixture_leakage_is_high(sample_dir: Path) -> None:
    sb = run_audit(sample_dir, **FIXED).signal_barrier
    assert sb.present
    assert sb.leak_risk == "HIGH"
    future = {h.horizon_min: h for h in sb.future}
    past = {h.horizon_min: h for h in sb.past}
    assert future[30].agreement is not None
    assert past[30].agreement is not None
    assert future[30].agreement > past[30].agreement
    assert future[30].agreement > 0.99
    assert set(sb.value_counts) == {"-1", "0", "1"}
    assert sum(sb.value_counts.values()) == sb.rows == 20777
    for symbol_sb in sb.per_symbol.values():
        assert symbol_sb.leak_risk == "HIGH"
        assert symbol_sb.future[3].spearman is not None
        assert symbol_sb.future[3].spearman > 0.3
    assert sb.duplicates_differing_only_in_raw_only == 0


def test_fixture_common_period_and_coverage(sample_dir: Path) -> None:
    audit = run_audit(sample_dir, **FIXED)
    common = audit.common_period
    assert common is not None
    assert common.minutes == 7000
    assert common.start_ms == T0
    assert common.start == "2026-01-01T00:00:00.000Z"
    for sym in audit.symbols.values():
        inside = sym.coverage.in_common_period
        assert inside is not None
        assert inside.expected_minutes == 7000
        assert sym.coverage.present_minutes == sym.grid_rows == inside.present_minutes
        assert sym.coverage.coverage is not None
        assert 0.98 < sym.coverage.coverage < 1.0


# ------------------------------------------------------------------ эталон: зависшие серии


def _identical(i: int) -> str:
    return row(i, price=50.0, rd=0.25, open_=50.0, high=50.0, low=50.0, close=50.0, volume=2.0)


def test_stale_run_is_broken_by_a_gap(tmp_path: Path) -> None:
    lines = [_identical(i) for i in [*range(5), *range(6, 11)]]  # минута 5 пропущена
    two = audit_of(tmp_path, lines, config=AuditConfig(stale_min_run=5)).symbols["AAA"]
    assert [(r.timestamp_ms, r.length) for r in two.stale_runs.items] == [(ts(0), 5), (ts(6), 5)]
    assert two.gaps.items[0].timestamp_ms == ts(5)
    assert two.gaps.items[0].missing_minutes == 1
    assert two.stale_runs.rows_in_runs == 10
    # без разрыва по гэпу получилась бы одна серия длиной 10 >= 6
    none = run_audit(tmp_path / "raw", config=AuditConfig(stale_min_run=6), **FIXED)
    assert none.symbols["AAA"].stale_runs.items == []
    assert none.symbols["AAA"].stale_runs.count == 0


def test_stale_threshold_exact(tmp_path: Path) -> None:
    lines = [row(0), *(_identical(i) for i in range(1, 5)), row(5)]  # ровно 4 одинаковые строки
    at = audit_of(tmp_path, lines, config=AuditConfig(stale_min_run=4)).symbols["AAA"]
    assert [(r.timestamp_ms, r.length) for r in at.stale_runs.items] == [(ts(1), 4)]
    below = run_audit(tmp_path / "raw", config=AuditConfig(stale_min_run=5), **FIXED)
    assert below.symbols["AAA"].stale_runs.items == []


def test_nan_inside_a_run_breaks_it(tmp_path: Path) -> None:
    lines = [
        _identical(0),
        _identical(1),
        row(2, price=50.0, rd="nan", open_=50.0, high=50.0, low=50.0, close=50.0, volume=2.0),
        _identical(3),
        _identical(4),
    ]
    sym = audit_of(tmp_path, lines, config=AuditConfig(stale_min_run=3)).symbols["AAA"]
    assert sym.stale_runs.items == []
    assert sym.rd_value.nan_count == 1
    assert sym.rd_value.nan_runs == 1
    assert sym.rd_value.count == 5


def test_stale_on_grid_ignores_duplicate_rows(tmp_path: Path) -> None:
    # полный дубль не должен удлинять серию: сетка хранит по одной строке на минуту
    lines = [_identical(0), _identical(1), _identical(1), _identical(2)]
    sym = audit_of(tmp_path, lines, config=AuditConfig(stale_min_run=4)).symbols["AAA"]
    assert sym.stale_runs.items == []
    sym3 = run_audit(tmp_path / "raw", config=AuditConfig(stale_min_run=3), **FIXED).symbols["AAA"]
    assert [(r.timestamp_ms, r.length) for r in sym3.stale_runs.items] == [(ts(0), 3)]


# ------------------------------------------------------------------ эталон: дубликаты


def test_conflicting_duplicate_with_three_copies(tmp_path: Path) -> None:
    lines = [
        row(0),
        row(1),
        row(1, close=101.5),
        row(1, close=101.5),  # две из трёх копий равны, но конфликт остаётся
        row(2),
    ]
    dup = audit_of(tmp_path, lines).symbols["AAA"].duplicates
    assert [(g.timestamp_ms, g.copies) for g in dup.conflicting] == [(ts(1), 3)]
    assert dup.full == []
    assert dup.rows_in_conflicting == 3
    assert dup.extra_rows_full == 0


def test_duplicate_differing_only_in_raw_only_column_is_full(tmp_path: Path) -> None:
    lines = [row(0), row(1, sb=1), row(1, sb=-1), row(2), row(2, sb=0), row(2, sb=0)]
    audit = audit_of(tmp_path, lines)
    dup = audit.symbols["AAA"].duplicates
    assert [(g.timestamp_ms, g.copies) for g in dup.full] == [(ts(1), 2), (ts(2), 3)]
    assert dup.conflicting == []
    assert dup.extra_rows_full == 3
    assert audit.signal_barrier.duplicates_differing_only_in_raw_only == 1
    assert audit.signal_barrier.per_symbol["AAA"].duplicates_differing_only_in_raw_only == 1


def test_nan_equal_in_duplicate_comparison(tmp_path: Path) -> None:
    lines = [row(0), row(1, rd="nan"), row(1, rd="nan")]
    dup = audit_of(tmp_path, lines).symbols["AAA"].duplicates
    assert [(g.timestamp_ms, g.copies) for g in dup.full] == [(ts(1), 2)]


def test_duplicates_are_per_symbol(tmp_path: Path) -> None:
    lines = [row(0, "AAA"), row(0, "BBB"), row(1, "AAA"), row(1, "BBB")]
    audit = audit_of(tmp_path, lines)
    assert all(s.duplicates.full == [] for s in audit.symbols.values())


# ------------------------------------------------------------------ эталон: метки времени


def test_misaligned_row_is_reported_and_off_grid(tmp_path: Path) -> None:
    lines = [row(0), row(1), row(1, offset=1234), row(2), row(3, offset=59_999)]
    sym = audit_of(tmp_path, lines).symbols["AAA"]
    assert [(m.timestamp_ms, m.offset_ms) for m in sym.timestamps.misaligned] == [
        (ts(1) + 1234, 1234),
        (ts(3) + 59_999, 59_999),
    ]
    assert sym.rows == 5
    assert sym.grid_rows == 3  # минуты 0, 1, 2
    assert sym.gaps.count == 0  # невыровненные строки не закрывают гэп
    assert sym.duplicates.full == sym.duplicates.conflicting == []


def test_non_monotonic_file_order(tmp_path: Path) -> None:
    lines = [row(0), row(1), row(3), row(2), row(4)]
    sym = audit_of(tmp_path, lines).symbols["AAA"]
    assert sym.timestamps.non_monotonic_steps == 1
    assert sym.timestamps.timezone == "epoch-ms UTC"
    assert sym.gaps.count == 0  # сетка отсортирована: 0..4 подряд
    assert sym.grid_rows == 5


def test_nat_rows_counted_not_on_grid(tmp_path: Path) -> None:
    lines = [row(0), "abc,AAA,1,1,1,1,1,1,0", row(1)]
    audit = audit_of(tmp_path, lines)
    assert audit.schema_audit.critical
    sym = audit.symbols["AAA"]
    assert (sym.rows, sym.timestamps.nat_rows, sym.grid_rows) == (3, 1, 2)
    assert sym.ohlc.rows_checked == 2
    assert sym.ohlc.rows_without_timestamp == 1


# ------------------------------------------------------------------ эталон: OHLC


def test_ohlc_priority_and_side_counters(tmp_path: Path) -> None:
    lines = [
        row(0),
        # close <= 0, high < max(open, close) и low > min(open, close) -> non_positive_price
        row(1, open_=10.0, high=5.0, low=20.0, close=0.0),
        # high ниже max(open, close) и low выше min(open, close) -> high_below_max_oc
        row(2, open_=10.0, high=9.0, low=10.5, close=10.2),
        row(3, open_=10.0, high=11.0, low=10.5, close=10.8),  # low_above_min_oc
        row(4, volume=-3.0),  # только отрицательный объём
        row(5, open_=10.0, high=11.0, low=9.0, close=-1.0),  # отрицательный close
        row(6, close=float("inf")),  # бесконечная цена (+inf выше high)
    ]
    ohlc = audit_of(tmp_path, lines).symbols["AAA"].ohlc
    assert [(i.timestamp_ms, i.subtype) for i in ohlc.primary] == [
        (ts(1), "non_positive_price"),
        (ts(2), "high_below_max_oc"),
        (ts(3), "low_above_min_oc"),
        (ts(5), "non_positive_price"),
        (ts(6), "high_below_max_oc"),
    ]
    assert ohlc.counts == {
        "non_positive_price": 2,
        "high_below_max_oc": 2,
        "low_above_min_oc": 1,
    }
    assert ohlc.high_below_low == 2  # строка 1: high 5 < low 20, строка 2: high 9 < low 10.5
    assert ohlc.negative_volume == 1
    assert ohlc.non_finite_price == 1
    assert ohlc.rows_checked == 7


def test_ohlc_runs_over_duplicates_and_misaligned_rows(tmp_path: Path) -> None:
    lines = [
        row(0),
        row(1, high=1.0),
        row(1, high=1.0),
        row(2, offset=500, low=1000.0),
    ]
    ohlc = audit_of(tmp_path, lines).symbols["AAA"].ohlc
    assert [(i.timestamp_ms, i.subtype) for i in ohlc.primary] == [
        (ts(1), "high_below_max_oc"),
        (ts(1), "high_below_max_oc"),
        (ts(2) + 500, "low_above_min_oc"),
    ]


def test_zero_volume_is_listed_from_grid(tmp_path: Path) -> None:
    lines = [row(0), row(1, volume=0), row(2), row(2, offset=7, volume=0)]
    sym = audit_of(tmp_path, lines).symbols["AAA"]
    assert [z.timestamp_ms for z in sym.zero_volume.items] == [ts(1)]
    assert sym.zero_volume.count == 1


# ------------------------------------------------------------------ эталон: гэпы


def test_gap_values_and_distribution(tmp_path: Path) -> None:
    # минуты 0,1 | пропуск 2 | 3 | пропуск 4..8 (5) | 9 | пропуск 10..12 (3) | 13
    minutes = [0, 1, 3, 9, 13]
    sym = audit_of(tmp_path, [row(i) for i in minutes]).symbols["AAA"]
    assert [(g.timestamp_ms, g.missing_minutes) for g in sym.gaps.items] == [
        (ts(2), 1),
        (ts(4), 5),
        (ts(10), 3),
    ]
    assert sym.gaps.count == 3
    assert sym.gaps.total_missing_minutes == 9
    d = sym.gaps.duration
    assert (d.min, d.median, d.max) == (1.0, 3.0, 5.0)
    assert d.p90 == pytest.approx(4.6)  # линейная интерполяция [1, 3, 5] в точке 0.9


def test_no_gaps_has_empty_distribution(tmp_path: Path) -> None:
    sym = audit_of(tmp_path, [row(i) for i in range(4)]).symbols["AAA"]
    assert sym.gaps.count == 0
    assert sym.gaps.total_missing_minutes == 0
    assert sym.gaps.duration.min is None
    assert sym.gaps.duration.max is None


# ------------------------------------------------------------------ эталон: символы


def test_empty_symbols_and_variants(tmp_path: Path) -> None:
    lines = [
        row(0, "BTC"),
        row(1, "btc "),
        row(2, ""),
        row(3, "   "),
        "abc,,1,1,1,1,1,1,0",  # пустой символ и нет метки времени
        row(4, "ETH"),
    ]
    audit = audit_of(tmp_path, lines)
    check = audit.symbol_check
    assert check.names == ["BTC", "ETH", "btc "]
    assert check.empty_symbol_rows == 3
    assert check.empty_symbol_nat_rows == 1
    assert [(v.normalized, v.variants) for v in check.variants] == [("BTC", ["BTC", "btc "])]
    assert list(audit.symbols) == ["BTC", "ETH", "btc "]  # точные строки, без нормализации
    assert audit.symbols["btc "].rows == 1
    assert audit.symbols["BTC"].rows == 1


# ------------------------------------------------------------------ эталон: покрытие


def test_coverage_and_common_period_two_symbols(tmp_path: Path) -> None:
    lines = [row(i, "AAA") for i in range(10)]  # 0..9
    lines += [row(i, "BBB") for i in [5, 6, 8, 9, 10, 11, 12, 13, 14]]  # 5..14, нет минуты 7
    audit = audit_of(tmp_path, lines)
    a, b = audit.symbols["AAA"].coverage, audit.symbols["BBB"].coverage
    assert (a.expected_minutes, a.present_minutes, a.coverage) == (10, 10, 1.0)
    assert (b.expected_minutes, b.present_minutes, b.coverage) == (10, 9, 0.9)
    assert (a.first_ts, a.last_ts) == ("2026-01-01T00:00:00.000Z", "2026-01-01T00:09:00.000Z")
    common = audit.common_period
    assert common is not None
    assert (common.start_ms, common.end_ms, common.minutes) == (ts(5), ts(9), 5)
    assert a.in_common_period is not None
    assert b.in_common_period is not None
    assert (a.in_common_period.present_minutes, a.in_common_period.coverage) == (5, 1.0)
    assert (b.in_common_period.present_minutes, b.in_common_period.coverage) == (4, 0.8)


def test_disjoint_periods_have_no_common_period(tmp_path: Path) -> None:
    lines = [row(i, "AAA") for i in range(3)] + [row(i, "BBB") for i in range(10, 13)]
    audit = audit_of(tmp_path, lines)
    assert audit.common_period is None
    assert all(s.coverage.in_common_period is None for s in audit.symbols.values())


def test_symbol_without_usable_rows_has_empty_coverage(tmp_path: Path) -> None:
    lines = [row(0, "AAA"), row(1, "AAA"), row(0, "BBB", offset=5)]  # BBB: только со сдвигом
    audit = audit_of(tmp_path, lines)
    cov = audit.symbols["BBB"].coverage
    assert (cov.first_ts, cov.expected_minutes, cov.coverage) == (None, 0, None)
    assert audit.symbols["BBB"].grid_rows == 0
    assert audit.symbols["BBB"].stale_runs.items == []
    assert audit.common_period is None


def test_single_row_grid(tmp_path: Path) -> None:
    sym = audit_of(tmp_path, [row(0)]).symbols["AAA"]
    assert sym.coverage.expected_minutes == 1
    assert sym.outliers.returns_used == 0
    assert sym.outliers.sigma is None
    assert sym.rd_value.corr_same_bar is None
    assert sym.rd_value.autocorr == {"1": None, "5": None, "60": None}


# ------------------------------------------------------------------ выбросы / rd_value


def _walk_lines(n: int, *, jump_at: int | None = None) -> list[str]:
    rng = np.random.default_rng(7)
    log_ret = rng.normal(0.0, 0.001, n)
    if jump_at is not None:
        log_ret[jump_at] = 0.05
    close = 100.0 * np.exp(np.cumsum(log_ret))
    return [
        row(
            i,
            open_=round(float(close[i]), 6),
            high=round(float(close[i]) + 0.5, 6),
            low=round(float(close[i]) - 0.5, 6),
            close=round(float(close[i]), 6),
            rd=round(float(log_ret[i]) * 100, 6),
        )
        for i in range(n)
    ]


def test_outlier_flag_matches_independent_computation(tmp_path: Path) -> None:
    lines = _walk_lines(300, jump_at=150)
    sym = audit_of(tmp_path, lines).symbols["AAA"]
    assert [o.timestamp_ms for o in sym.outliers.items] == [ts(150)]
    flagged = sym.outliers.items[0]
    assert flagged.log_return == pytest.approx(0.05, abs=2e-5)
    close = np.array([float(line.split(",")[6]) for line in lines])
    r = np.diff(np.log(close))
    med = np.median(r)
    sigma = 1.4826 * np.median(np.abs(r - med))
    assert sym.outliers.sigma == pytest.approx(sigma, rel=1e-8)
    assert sym.outliers.median == pytest.approx(med, rel=1e-8)
    assert flagged.z == pytest.approx((r[149] - med) / sigma, rel=1e-8)
    assert sym.outliers.returns_used == 299
    # rd_value = 100 * лог-доходность того же бара с точностью до округления -> корр. ~ 1
    assert sym.rd_value.corr_same_bar == pytest.approx(1.0, abs=1e-3)
    lax = run_audit(tmp_path / "raw", config=AuditConfig(outlier_k=1e6), **FIXED)
    assert lax.symbols["AAA"].outliers.items == []


def test_returns_are_not_computed_across_gaps_or_bad_closes(tmp_path: Path) -> None:
    lines = _walk_lines(60)
    lines[30] = row(30, open_=1.0, high=2.0, low=0.5, close=-5.0)  # close <= 0
    del lines[40]  # гэп
    sym = audit_of(tmp_path, lines).symbols["AAA"]
    # 59 строк -> 58 шагов; минус гэп (1 шаг) и 2 шага, касающиеся битого close
    assert sym.outliers.returns_used == 58 - 1 - 2


def test_zero_mad_flags_nothing(tmp_path: Path) -> None:
    lines = [_identical(i) for i in range(30)]
    sym = audit_of(tmp_path, lines).symbols["AAA"]
    assert sym.outliers.sigma == 0.0
    assert sym.outliers.items == []


def test_rd_value_statistics(tmp_path: Path) -> None:
    lines = [row(i, rd=float(i % 4)) for i in range(120)]  # период 0,1,2,3
    rd = audit_of(tmp_path, lines).symbols["AAA"].rd_value
    values = np.arange(120) % 4
    assert rd.count == 120
    assert rd.nan_count == 0
    assert rd.mean == pytest.approx(values.mean())
    assert rd.std == pytest.approx(values.std(ddof=1))
    assert rd.quantiles["0"] == 0.0
    assert rd.quantiles["50"] == 1.5
    assert rd.quantiles["100"] == 3.0
    assert list(rd.quantiles) == ["0", "1", "5", "25", "50", "75", "95", "99", "100"]
    expected_lag1 = float(np.corrcoef(values[:-1], values[1:])[0, 1])
    assert rd.autocorr["1"] == pytest.approx(expected_lag1, abs=1e-9)
    assert rd.autocorr["5"] == pytest.approx(float(np.corrcoef(values[:-5], values[5:])[0, 1]))
    assert rd.autocorr["60"] == pytest.approx(1.0)  # 60 кратно периоду 4
    assert rd.nan_runs == 0


def test_autocorrelation_uses_consecutive_minutes_only(tmp_path: Path) -> None:
    # rd = индекс минуты, минуты 0..4 и 10..14: пары с лагом 1 есть только внутри блоков
    minutes = [*range(5), *range(10, 15)]
    lines = [row(i, rd=float(i)) for i in minutes]
    rd = audit_of(tmp_path, lines).symbols["AAA"].rd_value
    expected = float(np.corrcoef([0, 1, 2, 3, 10, 11, 12, 13], [1, 2, 3, 4, 11, 12, 13, 14])[0, 1])
    assert rd.autocorr["1"] == pytest.approx(expected)
    assert rd.autocorr["5"] is None  # нет пар строк с разницей ровно 5 минут


def test_rd_value_nan_runs_and_quantiles_with_all_nan(tmp_path: Path) -> None:
    lines = [row(i, rd="nan") for i in range(5)]
    rd = audit_of(tmp_path, lines).symbols["AAA"].rd_value
    assert (rd.count, rd.nan_count, rd.nan_runs) == (5, 5, 1)
    assert rd.mean is None
    assert rd.std is None
    assert set(rd.quantiles.values()) == {None}


# ------------------------------------------------------------------ утечки


def _sb_lines(n: int, *, source: str, horizon: int = 10, threshold: float = 0.001) -> list[str]:
    rng = np.random.default_rng(11)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
    lines: list[str] = []
    for i in range(n):
        sb = 0
        if source == "past" and i >= horizon:
            ret = np.log(close[i] / close[i - horizon])
            sb = int(np.sign(ret)) if abs(ret) > threshold else 0
        if source == "future" and i + horizon < n:
            ret = np.log(close[i + horizon] / close[i])
            sb = int(np.sign(ret)) if abs(ret) > threshold else 0
        c = round(float(close[i]), 6)
        lines.append(row(i, open_=c, high=c + 0.5, low=c - 0.5, close=c, sb=sb))
    return lines


def test_signal_barrier_from_past_return_is_low_risk(tmp_path: Path) -> None:
    sb = audit_of(tmp_path, _sb_lines(800, source="past")).signal_barrier
    assert sb.leak_risk == "LOW"
    past = {h.horizon_min: h for h in sb.past}
    assert past[10].agreement == 1.0
    assert sb.per_symbol["AAA"].leak_risk == "LOW"


def test_signal_barrier_from_future_return_is_high_risk(tmp_path: Path) -> None:
    sb = audit_of(tmp_path, _sb_lines(800, source="future")).signal_barrier
    assert sb.leak_risk == "HIGH"
    assert {h.horizon_min: h for h in sb.future}[10].agreement == 1.0
    own = sb.per_symbol["AAA"].future[2].spearman
    assert own is not None
    assert own > 0.5
    assert all(h.spearman is None for h in sb.future)  # для сводных метрик ранговой корр. нет


def test_leakage_lookup_is_by_timestamp_not_by_row(tmp_path: Path) -> None:
    # минуты 3..5 пропущены, sb = 1 в минутах 0, 2, 6. Сдвиг по строкам спарил бы минуту 2
    # с минутой 7 (91 < 102, несовпадение) и минуту 6 с минутой 2 для прошлой доходности
    # (90 < 102, несовпадение); поиск по времени не найдёт ни ту, ни другую (минуты 4 нет).
    close = {0: 100.0, 1: 101.0, 2: 102.0, 6: 90.0, 7: 91.0, 8: 92.0}
    lines = []
    for i, c in close.items():
        sb = 1 if i in (0, 2, 6) else 0
        lines.append(row(i, open_=c, high=c + 1, low=c - 1, close=c, sb=sb))
    cfg = AuditConfig(leak_horizons=(2,))
    audit = audit_of(tmp_path, lines, config=cfg)
    future = audit.signal_barrier.per_symbol["AAA"].future[0]
    assert (future.n, future.agree) == (2, 2)  # минута 0 -> 2 (вверх), 6 -> 8 (вверх)
    past = audit.signal_barrier.per_symbol["AAA"].past[0]
    assert (past.n, past.agree) == (1, 1)  # прошлая точка есть лишь у минуты 2 (0, вверх)


def test_signal_barrier_absent_column_still_audits(tmp_path: Path) -> None:
    header = ",".join(c for c in RAW_COLUMNS if c != "signal_barrier")
    lines = [row(i).rsplit(",", 1)[0] for i in range(20)]
    audit = audit_of(tmp_path, lines, header=header)
    assert audit.signal_barrier.leak_risk == "ABSENT"
    assert not audit.signal_barrier.present
    assert audit.signal_barrier.per_symbol == {}
    assert not audit.schema_audit.critical
    assert audit.symbols["AAA"].grid_rows == 20
    assert audit.symbols["AAA"].duplicates.full == []


def test_signal_barrier_constant_and_nan_values(tmp_path: Path) -> None:
    lines = [row(i, sb=0) for i in range(30)]
    sb = audit_of(tmp_path, lines).signal_barrier
    assert sb.leak_risk == "LOW"
    assert sb.share_nonzero == 0.0
    assert sb.value_counts == {"0": 30}
    assert sb.per_symbol["AAA"].future[0].agreement is None
    assert sb.per_symbol["AAA"].future[0].spearman is None


def test_signal_barrier_float_and_nan_value_counts(tmp_path: Path) -> None:
    lines = [row(i, sb="0.5") for i in range(3)] + [row(3, sb="nan"), row(4, sb="1")]
    sb = audit_of(tmp_path, lines).signal_barrier
    assert sb.value_counts == {"0.5": 3, "1": 1, "nan": 1}
    assert sb.dtype == "float64"
    assert sb.share_nonzero == pytest.approx(4 / 5)


def test_leak_risk_none_available_is_low() -> None:
    assert module._leak_risk([], [], 0.1) == "LOW"


# ------------------------------------------------------------------ poison / детерминизм


def test_poison_shuffled_signal_barrier_changes_only_its_subtree(sample_dir: Path) -> None:
    target = sample_dir / "sample_minutes.csv"
    before = run_audit(sample_dir, **FIXED)
    lines = target.read_text(encoding="utf-8").splitlines()
    header, body = lines[0], [line.split(",") for line in lines[1:]]
    values = [r[-1] for r in body]
    random.Random(0).shuffle(values)  # noqa: S311  # тестовые данные, не криптография
    for r, v in zip(body, values, strict=True):
        r[-1] = v
    target.write_text("\n".join([header, *(",".join(r) for r in body)]) + "\n", encoding="utf-8")
    after = run_audit(sample_dir, **FIXED)

    old, new = json.loads(audit_json(before)), json.loads(audit_json(after))
    assert old["signal_barrier"] != new["signal_barrier"]
    assert old["signal_barrier"]["value_counts"] == new["signal_barrier"]["value_counts"]
    assert new["signal_barrier"]["leak_risk"] == "LOW"
    for doc in (old, new):
        del doc["signal_barrier"]
        for info in doc["inputs"]["files"]:
            del info["sha256"], info["size_bytes"]
    assert old == new


def test_determinism_bytes(sample_dir: Path) -> None:
    first = audit_json(run_audit(sample_dir, **FIXED))
    second = audit_json(run_audit(sample_dir, **FIXED))
    assert first == second
    assert first.endswith("}\n")
    assert "NaN" not in first
    assert "Infinity" not in first
    data = json.loads(first)
    assert data["audit_version"] == 1
    assert data["created_at"] == "2026-12-08T12:00:00.000Z"
    assert data["code_version"] == "test"
    assert data["params"]["leak_horizons"] == [1, 5, 10, 30, 60]
    assert data["inputs"]["manifest_verified"] is False
    assert list(data["symbols"]) == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    assert "schema" in data
    assert audit_json(module.DataAudit.model_validate_json(first)) == first


def test_json_floats_rounded_and_non_finite_null() -> None:
    assert module._num(0.123456789012345) == 0.1234567890
    assert module._num(float("nan")) is None
    assert module._num(float("inf")) is None
    assert module._num(None) is None
    assert module._clean({"a": [float("nan"), 1.5, 2]}) == {"a": [None, 1.5, 2]}


def test_created_at_naive_is_utc_and_default_code_version(tmp_path: Path) -> None:
    raw = make_raw(tmp_path, [row(0), row(1)])
    audit = run_audit(raw, created_at=dt.datetime(2026, 1, 2, 3, 4, 5, 678000))
    assert audit.created_at == "2026-01-02T03:04:05.678Z"
    assert audit.code_version
    now = run_audit(raw)
    assert now.created_at.endswith("Z")


# ------------------------------------------------------------------ входы / манифест / IO


def test_manifest_verification(sample_dir: Path, tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifests" / "m.json"
    write_manifest(build_manifest(sample_dir), manifest_path, raw_dir=sample_dir)
    audit = run_audit(sample_dir, manifest_path=manifest_path, **FIXED)
    assert audit.inputs.manifest_verified
    assert audit.inputs.manifest_path == str(manifest_path)
    assert audit.inputs.files[0].name == "sample_minutes.csv"
    assert len(audit.inputs.files[0].sha256) == 64
    with (sample_dir / "sample_minutes.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(RawDataChangedError):
        run_audit(sample_dir, manifest_path=manifest_path, **FIXED)


def test_missing_manifest_is_an_error(sample_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="manifest not found"):
        run_audit(sample_dir, manifest_path=tmp_path / "nope.json", **FIXED)


def test_raw_changing_during_audit_is_detected(
    sample_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"n": 0}
    real = file_digest

    def flaky(path: Path) -> tuple[int, str]:
        calls["n"] += 1
        size, sha = real(path)
        return (size, sha) if calls["n"] == 1 else (size, "0" * 64)

    monkeypatch.setattr("ms_trend.data.audit.file_digest", flaky)
    with pytest.raises(RawDataChangedError, match="changed while auditing"):
        run_audit(sample_dir, **FIXED)


def test_write_audit_json_atomic_and_never_inside_raw(sample_dir: Path, tmp_path: Path) -> None:
    audit = run_audit(sample_dir, **FIXED)
    out = tmp_path / "deep" / "dir" / "audit.json"
    write_audit_json(audit, out, raw_dir=sample_dir)
    assert out.read_text(encoding="utf-8") == audit_json(audit)
    assert [p.name for p in out.parent.iterdir()] == ["audit.json"]  # без временных хвостов
    with pytest.raises(DataValidationError, match="raw data directory"):
        write_audit_json(audit, sample_dir / "audit.json", raw_dir=sample_dir)
    assert not (sample_dir / "audit.json").exists()


def test_atomic_write_cleans_temp_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        module.atomic_write_text(tmp_path / "x.json", "{}")
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------ деградация схемы


def test_missing_critical_columns_still_return_an_audit(tmp_path: Path) -> None:
    header = "symbol,rd_value,open,high,low,close,volume,signal_barrier"
    audit = audit_of(tmp_path, ["AAA,1,1,1,1,1,1,0"], header=header)
    assert audit.schema_audit.critical
    assert any("timestamp" in n for n in audit.notes)
    sym = audit.symbols["AAA"]  # колонки timestamp нет: все строки без времени
    assert (sym.rows, sym.timestamps.nat_rows, sym.grid_rows) == (1, 1, 0)
    assert audit.common_period is None


def test_missing_symbol_and_price_columns_are_noted(tmp_path: Path) -> None:
    only_ts = audit_of(tmp_path, [f"{ts(0)},1", f"{ts(1)},2"], header="timestamp,rd_value")
    assert only_ts.schema_audit.critical
    assert any("symbol missing" in n for n in only_ts.notes)
    assert any("column close missing" in n for n in only_ts.notes)
    assert only_ts.symbols == {}
    assert only_ts.symbol_check.empty_symbol_rows == 2


def test_all_timestamps_unparseable(tmp_path: Path) -> None:
    audit = audit_of(tmp_path, ["x,AAA,1,1,1,1,1,1,0", "y,AAA,1,1,1,1,1,1,0"])
    sym = audit.symbols["AAA"]
    assert (sym.rows, sym.timestamps.nat_rows, sym.grid_rows) == (2, 2, 0)
    assert sym.timestamps.misaligned == []


def test_multiple_files_are_one_dataset(tmp_path: Path) -> None:
    directory = make_raw(tmp_path, [row(0), row(1)], name="a.csv")
    make_raw(tmp_path, [row(1), row(2)], name="b.csv")
    audit = run_audit(directory, **FIXED)
    assert [f.name for f in audit.inputs.files] == ["a.csv", "b.csv"]
    assert [f.name for f in audit.schema_audit.files] == ["a.csv", "b.csv"]
    assert [g.timestamp_ms for g in audit.symbols["AAA"].duplicates.full] == [ts(1)]


def test_audit_never_modifies_raw(sample_dir: Path) -> None:
    target = sample_dir / "sample_minutes.csv"
    before = (target.read_bytes(), target.stat().st_mtime_ns, target.stat().st_mode)
    run_audit(sample_dir, **FIXED)
    assert (target.read_bytes(), target.stat().st_mtime_ns, target.stat().st_mode) == before
    assert [p.name for p in sample_dir.iterdir()] == ["sample_minutes.csv"]


def test_run_audit_with_frame_and_grids(sample_dir: Path) -> None:
    audit, frame = run_audit_with_frame(sample_dir, **FIXED)
    assert len(frame) == 20777
    grids = symbol_grids(frame)
    assert list(grids) == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    for name, grid in grids.items():
        assert len(grid) == audit.symbols[name].grid_rows
        assert grid["ts"].is_monotonic_increasing
        assert grid["ts"].is_unique


# ------------------------------------------------------------------ конфиг


def test_config_validation() -> None:
    assert AuditConfig().model_dump()["leak_horizons"] == (1, 5, 10, 30, 60)
    for bad in (
        {"stale_min_run": 2},
        {"outlier_k": 0},
        {"leak_margin": -0.1},
        {"top_n": 0},
        {"leak_horizons": ()},
        {"leak_horizons": (0, 5)},
        {"leak_horizons": (5, 5)},
        {"unknown": 1},
    ):
        with pytest.raises(ValidationError):
            AuditConfig(**bad)
    with pytest.raises(ValidationError):
        AuditConfig().top_n = 3  # type: ignore[misc]


def test_defects_view_kinds_on_golden(tmp_path: Path) -> None:
    lines = [
        row(0),
        row(1),
        row(1, close=100.05),
        row(3),
        row(3),
        row(4, offset=9),
        row(5, volume=0),
    ]
    view = defects_view(audit_of(tmp_path, lines))
    kinds = {(d["kind"], d["timestamp_ms"]): d["details"] for d in view}
    assert kinds == {
        ("conflicting_duplicate", ts(1)): {},
        ("full_duplicate", ts(3)): {},
        ("gap", ts(2)): {"missing_minutes": 1},
        ("gap", ts(4)): {"missing_minutes": 1},
        ("misaligned_timestamp", ts(4) + 9): {"offset_ms": 9},
        ("zero_volume", ts(5)): {},
    }


def test_misaligned_duplicate_is_full_duplicate_on_misaligned_ts(tmp_path: Path) -> None:
    lines = [row(0), row(1, offset=500), row(1, offset=500), row(2)]
    audit = audit_of(tmp_path, lines)
    sym = audit.symbols["AAA"]
    assert [(g.timestamp_ms, g.copies) for g in sym.duplicates.full] == [(ts(1) + 500, 2)]
    assert sym.grid_rows == 2
    assert [m.timestamp_ms for m in sym.timestamps.misaligned] == [ts(1) + 500] * 2
    view = [(d["kind"], d["timestamp_ms"]) for d in defects_view(audit)]
    assert view == [
        ("gap", ts(1)),
        ("full_duplicate", ts(1) + 500),
        ("misaligned_timestamp", ts(1) + 500),
        ("misaligned_timestamp", ts(1) + 500),
    ]


def test_rd_value_next_bar_correlation_skips_pairs_across_gaps(tmp_path: Path) -> None:
    minutes = [0, 1, 2, 3, 5, 6, 7, 8]  # минута 4 пропущена
    close = [100.0, 101.0, 100.5, 102.0, 101.0, 103.0, 102.0, 104.5]
    rd = [0.3, -1.0, 0.8, 0.1, 2.0, -0.5, 1.5, 0.7]
    lines = [
        row(m, open_=c, high=c + 1, low=c - 1, close=c, rd=r)
        for m, c, r in zip(minutes, close, rd, strict=True)
    ]
    stats = audit_of(tmp_path, lines).symbols["AAA"].rd_value
    # rd в строке сетки i парный к log(c[i+1]/c[i]); пара (минута 3 -> 5) через гэп отброшена
    pairs = [(i, i + 1) for i in range(7) if minutes[i + 1] - minutes[i] == 1]
    assert len(pairs) == 6
    x = [rd[i] for i, _ in pairs]
    y = [float(np.log(close[j] / close[j - 1])) for _, j in pairs]
    assert stats.corr_next_bar == pytest.approx(float(np.corrcoef(x, y)[0, 1]), abs=1e-9)
    same = [(i, i - 1) for i in range(1, 8) if minutes[i] - minutes[i - 1] == 1]
    xs = [rd[i] for i, _ in same]
    ys = [float(np.log(close[i] / close[i - 1])) for i, _ in same]
    assert stats.corr_same_bar == pytest.approx(float(np.corrcoef(xs, ys)[0, 1]), abs=1e-9)
    assert stats.corr_next_bar != stats.corr_same_bar


def _h(agreement: float | None) -> module.LeakHorizon:
    return module.LeakHorizon(horizon_min=1, n=0, agree=0, agreement=agreement, spearman=None)


@pytest.mark.parametrize(
    ("future", "past", "expected"),
    [
        ([0.75], [0.5], "LOW"),  # разница равна порогу (0.25): строгое >
        ([0.76], [0.5], "HIGH"),  # чуть выше порога
        ([0.5, 0.75], [0.5, 0.3], "LOW"),  # сравниваются максимумы: 0.75 - 0.5
        ([0.3, 0.76], [0.1, 0.5], "HIGH"),
        ([0.9], [], "LOW"),  # будущее есть, прошлого нет
        ([], [0.9], "LOW"),
        ([None], [0.5], "LOW"),
        ([0.9], [None], "LOW"),
    ],
)
def test_leak_risk_margin_boundary(
    future: list[float | None], past: list[float | None], expected: str
) -> None:
    result = module._leak_risk([_h(a) for a in future], [_h(a) for a in past], 0.25)
    assert result == expected


def test_flat_return_counts_as_disagreement(tmp_path: Path) -> None:
    lines = [row(i, open_=100.0, high=101.0, low=99.0, close=100.0, sb=1) for i in range(5)]
    audit = audit_of(tmp_path, lines, config=AuditConfig(leak_horizons=(1,)))
    sym = audit.signal_barrier.per_symbol["AAA"]
    assert (sym.future[0].n, sym.future[0].agree, sym.future[0].agreement) == (4, 0, 0.0)
    assert (sym.past[0].n, sym.past[0].agree, sym.past[0].agreement) == (4, 0, 0.0)
    assert sym.leak_risk == "LOW"
