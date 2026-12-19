"""S1.7: v3 audit sections (liquidity, flat OHLC, rd and the day, rd lead, listings) and clean."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.types import RAW_COLUMNS
from ms_trend.data.audit import DataAudit, run_audit
from ms_trend.data.audit_report import render_report
from ms_trend.data.clean import CleanedData, build_clean, clean_bars
from ms_trend.data.raw import load_raw

DAY = 86_400_000
MIN = 60_000
JAN1 = int(dt.datetime(2026, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
HEADER = ",".join(RAW_COLUMNS)
FIXED: dict[str, Any] = {
    "created_at": dt.datetime(2026, 12, 9, tzinfo=dt.UTC),
    "code_version": "test",
}
ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"


def row(ts: int, symbol: str, rd: float, price: float, volume: float = 1.0) -> str:
    return f"{ts},{symbol},{rd},{price},{price},{price},{price},{volume},1"


def write(tmp_path: Path, lines: list[str], name: str = "a.csv") -> Path:
    directory = tmp_path / "raw"
    directory.mkdir(exist_ok=True)
    (directory / name).write_text("\n".join([HEADER, *lines]) + "\n", encoding="utf-8")
    return directory


def audit_of(tmp_path: Path, lines: list[str]) -> DataAudit:
    return run_audit(write(tmp_path, lines), **FIXED)


# ------------------------------------------------------------------ liquidity and flat series


def test_liquidity_and_flat_series(tmp_path: Path) -> None:
    lines = []
    for i in range(30):  # open/high/low/close identical for minutes 0..11, then moving
        price = 100.0 if i < 12 else 100.0 + i
        vol = 0.0 if i % 3 == 0 else 1.0
        lines.append(row(JAN1 + i * MIN, "AAA", i * 0.1, price, vol))
    sym = audit_of(tmp_path, lines).symbols["AAA"]
    assert sym.liquidity.zero_volume_share == pytest.approx(10 / 30)
    # consecutive pairs with an unchanged close: (0,1) .. (10,11) = 11 of 29
    assert sym.liquidity.flat_close_share == pytest.approx(11 / 29)
    assert sym.liquidity.flat_ohlc_share == 1.0  # every bar has o = h = l = c
    flat = sym.liquidity.flat_series
    assert (flat.min_run, flat.count, flat.rows_in_runs, flat.longest) == (10, 1, 12, 12)


def test_flat_series_below_threshold_is_ignored(tmp_path: Path) -> None:
    lines = [row(JAN1 + i * MIN, "AAA", i * 0.1, 100.0 if i < 9 else 101.0 + i) for i in range(20)]
    flat = audit_of(tmp_path, lines).symbols["AAA"].liquidity.flat_series
    assert (flat.count, flat.rows_in_runs, flat.longest) == (0, 0, 0)


def test_flat_series_does_not_cross_a_gap(tmp_path: Path) -> None:
    stamps = [*range(6), *range(10, 16)]
    lines = [row(JAN1 + i * MIN, "AAA", i * 0.1, 100.0) for i in stamps]
    assert audit_of(tmp_path, lines).symbols["AAA"].liquidity.flat_series.count == 0


# ------------------------------------------------------------------ rd and the day


def test_rd_day_boundary_and_day_return(tmp_path: Path) -> None:
    lines = []
    for i in range(2 * 1440):
        minute = i % 1440
        price = 100.0 * np.exp(0.0001 * minute)
        lines.append(row(JAN1 + i * MIN, "AAA", minute * 0.01, float(price)))
    rd_day = audit_of(tmp_path, lines).symbols["AAA"].rd_day
    assert rd_day.midnight_pairs == 1
    assert rd_day.midnight_abs_median == pytest.approx(1439 * 0.01)
    assert rd_day.intraday_pairs == 2 * 1440 - 2
    assert rd_day.intraday_abs_median == pytest.approx(0.01)
    assert rd_day.corr_day_return is not None
    assert rd_day.corr_day_return > 0.999


def test_rd_lead_detects_a_shifted_copy_and_masks_midnight(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    steps = rng.normal(0.0, 1.0, 400)
    steps[0] = 0.0
    rd = np.cumsum(steps)  # d rd_t = steps[t]
    ret = np.concatenate(([0.0], steps[:-1] * 1e-4))  # r_{t+1} = steps[t] * 1e-4
    price = 100.0 * np.exp(np.cumsum(ret))
    lines = [row(JAN1 + i * MIN, "AAA", float(rd[i]), float(price[i])) for i in range(400)]
    audit = audit_of(tmp_path, lines)
    lead = audit.symbols["AAA"].rd_lead
    assert lead.corr["1"] == pytest.approx(1.0, abs=1e-6)
    for k in ("-2", "0", "2", "3"):
        value = lead.corr[k]
        assert value is not None
        assert abs(value) < 0.2
    assert audit.rd_lead_pooled.corr["1"] == pytest.approx(1.0, abs=1e-6)
    assert (
        audit.rd_lead_pooled.pairs["1"] == 398
    )  # 400 rows: d rd needs t >= 1, r_{t+1} needs t+1 <= 399
    assert set(lead.corr) == {str(k) for k in range(-2, 6)}
    assert set(lead.return_autocorr) == {"1", "2", "3", "4", "5"}


def test_rd_lead_ignores_the_midnight_reset(tmp_path: Path) -> None:
    lines = []
    for i in range(2 * 1440):
        minute = i % 1440
        lines.append(row(JAN1 + i * MIN, "AAA", minute * 0.5, 100.0 + (i % 7) * 0.01))
    audit = audit_of(tmp_path, lines)
    # d rd is a constant 0.5 inside the day, the reset step is masked: zero variance -> None
    assert audit.symbols["AAA"].rd_lead.corr["1"] is None


def test_pooled_lead_sums_cross_products_over_symbols(tmp_path: Path) -> None:
    lines = []
    for name, seed in (("AAA", 1), ("BBB", 2)):
        steps = np.random.default_rng(seed).normal(0.0, 1.0, 300)
        steps[0] = 0.0
        rd = np.cumsum(steps)
        ret = np.concatenate(([0.0], steps[:-1] * 1e-4))
        price = 100.0 * np.exp(np.cumsum(ret))
        lines += [row(JAN1 + i * MIN, name, float(rd[i]), float(price[i])) for i in range(300)]
    audit = audit_of(tmp_path, lines)
    assert audit.rd_lead_pooled.pairs["1"] == 2 * 298
    assert audit.rd_lead_pooled.corr["1"] == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------------ listings


def test_listings_missing_days_and_symbols_per_day(tmp_path: Path) -> None:
    lines = []
    for day in (0, 1, 3):
        lines += [row(JAN1 + day * DAY + i * MIN, "AAA", 0.1 * i, 100.0 + i) for i in range(3)]
    for day in (1, 3):
        lines += [row(JAN1 + day * DAY + i * MIN, "BBB", 0.1 * i, 50.0 + i) for i in range(3)]
    lst = audit_of(tmp_path, lines).listings
    assert lst.first_day == {"AAA": "2026-01-01", "BBB": "2026-01-02"}
    assert lst.last_day == {"AAA": "2026-01-04", "BBB": "2026-01-04"}
    assert lst.symbols_per_day == {"2026-01-01": 1, "2026-01-02": 2, "2026-01-04": 2}
    assert lst.days_with_data == 3
    assert lst.missing_days == ["2026-01-03"]
    assert lst.missing_days_after_last_in_month[0] == "2026-01-05"
    assert lst.missing_days_after_last_in_month[-1] == "2026-01-31"
    assert len(lst.missing_days_after_last_in_month) == 27


def test_report_has_v3_subsections_inside_existing_sections(tmp_path: Path) -> None:
    lines = [row(JAN1 + i * MIN, "AAA", i * 0.1, 100.0 + i) for i in range(20)]
    text = render_report(audit_of(tmp_path, lines))
    for heading in (
        "### Flat OHLC series",
        "### Liquidity by symbol (v3)",
        "### rd_value and the UTC day (v3)",
        "### rd_value lead over returns (v3)",
        "### Listings and missing days (v3)",
    ):
        assert text.count(heading) == 1
    assert "signal_barrier" not in text[: text.index("## 11. ")]
    assert "signal_barrier" not in text[text.index("## 12. ") :]


# ------------------------------------------------------------------ clean traps


def _bars_equal(a: CleanedData, b: CleanedData) -> None:
    assert list(a.bars) == list(b.bars)
    for name in a.bars:
        pd.testing.assert_frame_equal(a.bars[name], b.bars[name])
    key = ["symbol", "timestamp", "reason"]
    left = a.excluded[key].sort_values(key, kind="stable").reset_index(drop=True)
    right = b.excluded[key].sort_values(key, kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    assert a.stats == b.stats


def test_shuffled_row_order_gives_the_same_clean() -> None:
    frame = load_raw(SAMPLE.parent).frame
    sample = frame[frame["symbol"].notna()].reset_index(drop=True)
    base = clean_bars(sample)
    assert int(base.excluded.shape[0]) > 0
    for seed in (0, 1, 2):
        shuffled = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        _bars_equal(base, clean_bars(shuffled))


def test_midnight_is_not_a_segment_boundary_and_file_order_is_irrelevant(tmp_path: Path) -> None:
    days = 3
    directory = tmp_path / "raw"
    for day in reversed(range(days)):  # written in reverse; symbols inside a file are not sorted
        folder = directory / f"2026-01-0{day + 1}"
        folder.mkdir(parents=True)
        lines = []
        for symbol in ("BBB", "AAA"):
            lines += [
                row(JAN1 + day * DAY + m * MIN, symbol, m * 0.01, 100.0 + m * 0.001 + day)
                for m in range(1440)
            ]
        (folder / "x.csv").write_text("\n".join([HEADER, *lines]) + "\n", encoding="utf-8")
    out = tmp_path / "clean"
    built = build_clean(directory, out_dir=out / "v1", manifest_out=out / "clean-v1.json", **FIXED)
    for symbol in ("AAA", "BBB"):
        stats = built.cleaned.stats[symbol]
        assert stats.segments == 1  # 00:00 UTC (rd reset) does not split anything
        assert stats.kept_rows == days * 1440
        bars = built.cleaned.bars[symbol]
        assert bool((bars["segment_id"] == 0).all())
        assert bars["timestamp"].is_monotonic_increasing
        assert not bool(bars["stale_run"].any())
