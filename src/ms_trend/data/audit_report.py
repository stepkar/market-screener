"""Markdown-отчёт аудита данных: чистый рендер, блоки аналитика и опциональные графики."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from ms_trend.core.types import RAW_ONLY_COLUMNS
from ms_trend.data.audit import (
    LEAK_COLUMN,
    RD_LEAD_OFFSETS,
    RETURN_AUTOCORR_LAGS,
    DataAudit,
    LeakHorizon,
    SymbolAudit,
    atomic_write_text,
    log_returns,
    symbol_grids,
)
from ms_trend.data.dataset_manifest import iso_utc_ms
from ms_trend.data.raw import ensure_not_in_raw

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import pandas as pd

_DASH: Final = "—"
_ANALYST_TODO: Final = "_TODO analyst_"
_RAW_ONLY_LABEL: Final = "raw-only (see section 11)"
_MASK: Final = "raw-only column"
_DAY_MS: Final = 86_400_000
_MINUTES_PER_DAY: Final = 1440
_MAX_LABELLED_SYMBOLS: Final = 300
_MAX_FILE_ROWS: Final = 50
_SHA_SHORT: Final = 12
_ANALYST_RE: Final = re.compile(
    r"<!-- ANALYST:begin (?P<id>[a-z0-9_]+) -->\n(?P<body>.*?)\n<!-- ANALYST:end (?P=id) -->",
    re.DOTALL,
)
FIGURE_NAMES: Final = ("coverage_daily", "gap_durations", "log_returns", "rd_value")
SECTION_IDS: Final = (
    "composition",
    "schema",
    "timestamps",
    "duplicates",
    "gaps",
    "stale_runs",
    "ohlc",
    "outliers",
    "rd_value",
    "coverage",
    "leakage",
    "conclusions",
)
_LEAK_SECTION: Final = "leakage"


# --------------------------------------------------------------------------- форматирование


def _fmt(value: float | int | str | None) -> str:
    if value is None:
        return _DASH
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _cell(value: float | int | str | None) -> str:
    return _fmt(value).replace("|", "\\|").replace("\n", " ")


def _table(headers: Sequence[str], rows: Sequence[Sequence[float | int | str | None]]) -> list[str]:
    if not rows:
        return ["_none_", ""]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(" --- " for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(_cell(c) for c in row) + " |" for row in rows)
    lines.append("")
    return lines


def _iso(ts_ms: int) -> str:
    return iso_utc_ms(ts_ms)


def _mask(text: str) -> str:
    """Скрыть имена raw-only колонок вне секции утечек."""
    for name in RAW_ONLY_COLUMNS:
        text = text.replace(name, _MASK)
    return text


def _column_label(name: str) -> str:
    return _RAW_ONLY_LABEL if name in RAW_ONLY_COLUMNS else name


def _count(audit: DataAudit, getter: Callable[[SymbolAudit], int]) -> int:
    return sum(getter(s) for s in audit.symbols.values())


def _top(items: Sequence[object], n: int, total: int | None = None) -> str:
    """Строка ``top k of N``; ``total`` — полное число, если списки аудита усечены."""
    full = len(items) if total is None else total
    return f"top {min(n, len(items))} of {full}"


# --------------------------------------------------------------------------- секции


class _Section:
    def __init__(self, section_id: str, title: str, policy: str) -> None:
        self.id = section_id
        self.title = title
        self.policy = policy
        self.lines: list[str] = []

    def add(self, *lines: str) -> None:
        self.lines.extend(lines)

    def table(
        self, headers: Sequence[str], rows: Sequence[Sequence[float | int | str | None]]
    ) -> None:
        self.lines.extend(_table(headers, rows))


def _composition(audit: DataAudit) -> _Section:
    sec = _Section(
        "composition",
        "Data composition",
        "Raw data is read-only; the audit measures and never repairs.",
    )
    sec.add(
        f"**Files** ({_top(audit.inputs.files, _MAX_FILE_ROWS)}; the rest is in audit.json)", ""
    )
    sec.table(
        ["file", "size_bytes", "sha256", "rows"],
        [
            (f.name, f.size_bytes, f.sha256[:_SHA_SHORT], s.rows)
            for f, s in zip(
                audit.inputs.files[:_MAX_FILE_ROWS],
                audit.schema_audit.files[:_MAX_FILE_ROWS],
                strict=True,
            )
        ],
    )
    sec.add("**Symbols**", "")
    rows = [
        (name, s.rows, s.grid_rows, s.coverage.first_ts, s.coverage.last_ts)
        for name, s in audit.symbols.items()
    ]
    sec.table(["symbol", "rows", "grid rows", "first", "last"], rows)
    firsts = [s.coverage.first_ts for s in audit.symbols.values() if s.coverage.first_ts]
    lasts = [s.coverage.last_ts for s in audit.symbols.values() if s.coverage.last_ts]
    span = f"{min(firsts)} .. {max(lasts)}" if firsts and lasts else _DASH
    sec.add(
        f"- Overall period: {span}",
        "- Expected frequency: 1 minute (step 60000 ms)",
        f"- Symbols with usable names: {len(audit.symbols)}",
        f"- Manifest verified: {audit.inputs.manifest_verified}",
        "",
        "**Audit parameters**",
        "",
    )
    params = audit.params
    sec.table(
        ["parameter", "value"],
        [
            ("stale_min_run", params.stale_min_run),
            ("outlier_k", params.outlier_k),
            ("leak_horizons", ", ".join(str(h) for h in params.leak_horizons)),
            ("leak_margin", params.leak_margin),
            ("top_n", params.top_n),
        ],
    )
    return sec


def _schema(audit: DataAudit) -> _Section:
    sec = _Section(
        "schema",
        "Schema & types",
        "Any deviation is reported; a critical one stops the pipeline.",
    )
    schema = audit.schema_audit
    sec.add(f"- Critical: **{schema.critical}**", "")
    if schema.messages:
        sec.add("**Schema messages**", "")
        sec.add(*(f"- {_mask(m)}" for m in schema.messages), "")
    else:
        sec.add("No schema deviations.", "")
    shown = schema.files[:_MAX_FILE_ROWS]
    sec.add(f"**Columns per file** ({_top(schema.files, _MAX_FILE_ROWS)})", "")
    rows = [(f.name, _column_label(col), f.dtypes.get(col)) for f in shown for col in f.columns]
    sec.table(["file", "column", "inferred dtype"], rows)
    if schema.raw_only_columns:
        sec.add(
            f"Raw-only columns: {len(schema.raw_only_columns)} (analysed in section 11 only).", ""
        )
    if audit.notes:
        sec.add("**Notes**", "")
        sec.add(*(f"- {_mask(n)}" for n in audit.notes), "")
    return sec


def _timestamps(audit: DataAudit) -> _Section:
    sec = _Section(
        "timestamps",
        "Timestamps",
        "Rows off the minute grid are excluded with a reason; timestamps are epoch-ms UTC.",
    )
    top_n = audit.params.top_n
    check = audit.symbol_check
    sec.table(
        ["symbol", "rows", "NaT rows", "misaligned", "non-monotonic steps", "timezone"],
        [
            (
                name,
                s.timestamps.rows,
                s.timestamps.nat_rows,
                s.timestamps.misaligned_count,
                s.timestamps.non_monotonic_steps,
                s.timestamps.timezone,
            )
            for name, s in audit.symbols.items()
        ],
    )
    sec.add(
        f"- Rows with empty/whitespace symbol: {check.empty_symbol_rows} "
        f"(of them without timestamp: {check.empty_symbol_nat_rows})",
        "",
    )
    misaligned = [
        (name, m.timestamp_ms, m.offset_ms)
        for name, s in audit.symbols.items()
        for m in s.timestamps.misaligned
    ]
    total = _count(audit, lambda s: s.timestamps.misaligned_count)
    sec.add(f"**Misaligned rows** ({_top(misaligned, top_n, total)})", "")
    sec.table(
        ["symbol", "timestamp", "offset_ms"],
        [(name, _iso(ts), off) for name, ts, off in misaligned[:top_n]],
    )
    return sec


def _duplicates(audit: DataAudit) -> _Section:
    sec = _Section(
        "duplicates",
        "Duplicates",
        "Full duplicates: keep one row in derived data; conflicting duplicates: exclude all "
        "copies and count them.",
    )
    top_n = audit.params.top_n
    sec.table(
        ["symbol", "full groups", "extra rows (full)", "conflicting groups", "rows in conflicting"],
        [
            (
                name,
                s.duplicates.full_count,
                s.duplicates.extra_rows_full,
                s.duplicates.conflicting_count,
                s.duplicates.rows_in_conflicting,
            )
            for name, s in audit.symbols.items()
        ],
    )
    conflicting = [
        (name, g.timestamp_ms, g.copies)
        for name, s in audit.symbols.items()
        for g in s.duplicates.conflicting
    ]
    total = _count(audit, lambda s: s.duplicates.conflicting_count)
    sec.add(f"**Conflicting duplicates** ({_top(conflicting, top_n, total)})", "")
    sec.table(
        ["symbol", "timestamp", "copies"],
        [(name, _iso(ts), copies) for name, ts, copies in conflicting[:top_n]],
    )
    return sec


def _gaps(audit: DataAudit, figures: Mapping[str, str] | None) -> _Section:
    sec = _Section(
        "gaps",
        "Gaps",
        "Gaps are not filled; each gap is a boundary of a continuous segment.",
    )
    top_n = audit.params.top_n
    sec.table(
        ["symbol", "gaps", "missing minutes", "min", "median", "p90", "max", "segments"],
        [
            (
                name,
                s.gaps.count,
                s.gaps.total_missing_minutes,
                s.gaps.duration.min,
                s.gaps.duration.median,
                s.gaps.duration.p90,
                s.gaps.duration.max,
                s.gaps.count + 1 if s.grid_rows else 0,
            )
            for name, s in audit.symbols.items()
        ],
    )
    items = sorted(
        (
            (name, g.timestamp_ms, g.missing_minutes)
            for name, s in audit.symbols.items()
            for g in s.gaps.items
        ),
        key=lambda t: (-t[2], t[0], t[1]),
    )
    sec.add(
        f"**Largest gaps** ({_top(items, top_n, _count(audit, lambda s: s.gaps.count))})",
        "",
    )
    sec.table(
        ["symbol", "first missing minute", "missing minutes"],
        [(name, _iso(ts), n) for name, ts, n in items[:top_n]],
    )
    _figure(sec, figures, "gap_durations", "Gap durations")
    return sec


def _median(values: Sequence[float | None]) -> float | None:
    finite = [v for v in values if v is not None]
    return float(np.median(finite)) if finite else None


def _quantile_rows(
    audit: DataAudit, getter: Callable[[SymbolAudit], float | None]
) -> list[tuple[str, float | None]]:
    values = np.array([v for s in audit.symbols.values() if (v := getter(s)) is not None])
    if not values.size:
        return []
    return [(f"p{q}", float(np.percentile(values, q))) for q in (0, 10, 25, 50, 75, 90, 100)]


def _flat_ohlc_block(sec: _Section, audit: DataAudit) -> None:
    min_run = audit.params.flat_min_run
    syms = audit.symbols
    series = _count(audit, lambda s: s.liquidity.flat_series.count)
    rows = _count(audit, lambda s: s.liquidity.flat_series.rows_in_runs)
    sec.add(
        f"### Flat OHLC series (>= {min_run} minutes, informative)",
        "",
        "Consecutive minutes with identical open/high/low/close. Not a `stale_run` (that needs "
        "all six columns, `rd_value` included) and not a filter; shown to document illiquidity.",
        "",
        f"- Series: {series}; rows in series: {rows}; "
        f"symbols with a series: {sum(1 for s in syms.values() if s.liquidity.flat_series.count)}",
        "",
    )
    ranked = sorted(syms.items(), key=lambda t: (-t[1].liquidity.flat_series.rows_in_runs, t[0]))[
        :_MAX_FILE_ROWS
    ]
    sec.add(f"**Most affected symbols** ({_top(ranked, _MAX_FILE_ROWS, len(syms))})", "")
    sec.table(
        ["symbol", "series", "rows in series", "longest"],
        [
            (
                n,
                s.liquidity.flat_series.count,
                s.liquidity.flat_series.rows_in_runs,
                s.liquidity.flat_series.longest,
            )
            for n, s in ranked
        ],
    )


def _liquidity_block(sec: _Section, audit: DataAudit) -> None:
    syms = audit.symbols
    sec.add(
        "### Liquidity by symbol (v3)",
        "",
        "Shares per symbol: zero-volume minutes, minutes with unchanged close "
        "(consecutive pairs), bars with open = high = low = close. Basis of the universe.",
        "",
        "**Distribution over symbols**",
        "",
    )
    getters: list[tuple[str, Callable[[SymbolAudit], float | None]]] = [
        ("zero volume", lambda s: s.liquidity.zero_volume_share),
        ("flat close", lambda s: s.liquidity.flat_close_share),
        ("o=h=l=c", lambda s: s.liquidity.flat_ohlc_share),
    ]
    qrows = [_quantile_rows(audit, g) for _, g in getters]
    labels = [label for label, _ in qrows[0]] if qrows and qrows[0] else []
    sec.table(
        ["share", *labels],
        [
            (name, *(v for _, v in rows))
            for (name, _), rows in zip(getters, qrows, strict=True)
            if rows
        ],
    )
    over30 = sum(1 for s in syms.values() if (s.liquidity.zero_volume_share or 0.0) > 0.30)  # noqa: PLR2004
    sec.add(f"- Symbols with zero-volume share > 0.30: {over30} of {len(syms)}", "")
    ranked = sorted(syms.items(), key=lambda t: (-(t[1].liquidity.zero_volume_share or 0.0), t[0]))
    sec.add(f"**Least liquid symbols** ({_top(ranked, _MAX_FILE_ROWS, len(syms))})", "")
    sec.table(
        ["symbol", "zero volume", "flat close", "o=h=l=c"],
        [
            (
                n,
                s.liquidity.zero_volume_share,
                s.liquidity.flat_close_share,
                s.liquidity.flat_ohlc_share,
            )
            for n, s in ranked[:_MAX_FILE_ROWS]
        ],
    )


def _rd_day_block(sec: _Section, audit: DataAudit) -> None:
    syms = audit.symbols.values()
    sec.add(
        "### rd_value and the UTC day (v3)",
        "",
        "`rd_value` is checked as an intraday cumulative indicator: |step| at the 00:00 UTC "
        "transition against steps inside the day, and its correlation with the log-return since "
        "the first bar of the day. A reset is a boundary for rd-features, not for labels.",
        "",
    )
    sec.table(
        ["metric (median over symbols)", "value"],
        [
            ("|step rd| at 00:00 UTC", _median([s.rd_day.midnight_abs_median for s in syms])),
            ("|step rd| inside the day", _median([s.rd_day.intraday_abs_median for s in syms])),
            ("corr(rd, return since day start)", _median([s.rd_day.corr_day_return for s in syms])),
            ("midnight transitions (total)", sum(s.rd_day.midnight_pairs for s in syms)),
            ("intraday steps (total)", sum(s.rd_day.intraday_pairs for s in syms)),
        ],
    )


def _rd_lead_block(sec: _Section, audit: DataAudit) -> None:
    syms = audit.symbols.values()
    pooled = audit.rd_lead_pooled
    sec.add(
        "### rd_value lead over returns (v3)",
        "",
        "corr(d rd_t, r_{t+k}) with d rd_t = rd_t - rd_(t-1) (the 00:00 UTC step is masked) and "
        "r the one-minute log-return; next to it the return autocorrelation. A positive "
        "correlation at k > 0 is a candidate leak or signal: decided by the `rd_lag` ablation, "
        "not here.",
        "",
    )
    keys = [str(k) for k in RD_LEAD_OFFSETS]
    sec.table(
        ["k", *keys],
        [
            ("pairs (pooled)", *(pooled.pairs[k] for k in keys)),
            ("corr pooled", *(pooled.corr.get(k) for k in keys)),
            (
                "corr median over symbols",
                *(_median([s.rd_lead.corr.get(k) for s in syms]) for k in keys),
            ),
        ],
    )
    lags = [str(k) for k in RETURN_AUTOCORR_LAGS]
    sec.table(
        ["return autocorr, lag", *lags],
        [
            ("pooled", *(pooled.return_autocorr.get(k) for k in lags)),
            (
                "median over symbols",
                *(_median([s.rd_lead.return_autocorr.get(k) for s in syms]) for k in lags),
            ),
        ],
    )


def _listings_block(sec: _Section, audit: DataAudit) -> None:
    lst = audit.listings
    sec.add(
        "### Listings and missing days (v3)",
        "",
        "Symbols per UTC day, first day of every symbol and calendar days without any data. "
        "A missing day is a segment boundary (no artificial candles); a symbol that first "
        "appears after the start of train is not eligible for the universe.",
        "",
        f"- Days with data: {lst.days_with_data}",
        f"- Missing days inside the period: {', '.join(lst.missing_days) or _DASH}",
        "- Calendar days after the last day (same month): "
        f"{', '.join(lst.missing_days_after_last_in_month) or _DASH}",
        "",
    )
    sec.table(["day", "symbols"], list(lst.symbols_per_day.items()))
    first_days = sorted(set(lst.first_day.values()))
    sec.add("**Listings by first day**", "")
    sec.table(
        ["first day", "symbols", "examples"],
        [
            (
                day,
                sum(1 for d in lst.first_day.values() if d == day),
                ", ".join(sorted(n for n, d in lst.first_day.items() if d == day)[:5]),
            )
            for day in first_days
        ],
    )
    last = max(lst.last_day.values(), default=None)
    left = sorted(n for n, d in lst.last_day.items() if d != last)
    sec.add(
        f"- Symbols whose last day is before {last or _DASH}: {len(left)}"
        + (f" ({', '.join(left[:_MAX_FILE_ROWS])})" if left else ""),
        "",
    )


def _stale(audit: DataAudit) -> _Section:
    min_run = audit.params.stale_min_run
    sec = _Section(
        "stale_runs",
        "Stale runs",
        f"Runs of identical rd_value/OHLCV for >= {min_run} minutes are marked stale_run; "
        "windows containing them are excluded from training with a reason.",
    )
    top_n = audit.params.top_n
    sec.table(
        ["symbol", "runs", "rows in runs"],
        [(n, s.stale_runs.count, s.stale_runs.rows_in_runs) for n, s in audit.symbols.items()],
    )
    runs = sorted(
        (
            (n, r.timestamp_ms, r.length)
            for n, s in audit.symbols.items()
            for r in s.stale_runs.items
        ),
        key=lambda t: (-t[2], t[0], t[1]),
    )
    sec.add(
        f"**Longest runs** ({_top(runs, top_n, _count(audit, lambda s: s.stale_runs.count))})",
        "",
    )
    sec.table(
        ["symbol", "first row", "length (minutes)"],
        [(n, _iso(ts), length) for n, ts, length in runs[:top_n]],
    )
    _flat_ohlc_block(sec, audit)
    return sec


def _ohlc(audit: DataAudit) -> _Section:
    sec = _Section(
        "ohlc",
        "OHLC consistency",
        "Rows violating high >= max(open, close), low <= min(open, close), price > 0, "
        "volume >= 0 are excluded with a reason.",
    )
    top_n = audit.params.top_n
    sec.table(
        [
            "symbol",
            "rows",
            "non_positive_price",
            "high_below_max_oc",
            "low_above_min_oc",
            "high < low",
            "negative volume",
            "non-finite price",
        ],
        [
            (
                n,
                s.ohlc.rows_checked,
                s.ohlc.counts.get("non_positive_price", 0),
                s.ohlc.counts.get("high_below_max_oc", 0),
                s.ohlc.counts.get("low_above_min_oc", 0),
                s.ohlc.high_below_low,
                s.ohlc.negative_volume,
                s.ohlc.non_finite_price,
            )
            for n, s in audit.symbols.items()
        ],
    )
    skipped = _count(audit, lambda s: s.ohlc.rows_without_timestamp)
    sec.add(
        f"Rows without a parseable timestamp are not checked (cannot be reported): {skipped}.",
        "",
    )
    items = [
        (n, i.timestamp_ms, i.subtype) for n, s in audit.symbols.items() for i in s.ohlc.primary
    ]
    total = _count(audit, lambda s: s.ohlc.primary_count)
    sec.add(f"**Violating rows (primary subtype)** ({_top(items, top_n, total)})", "")
    sec.table(
        ["symbol", "timestamp", "subtype"], [(n, _iso(ts), sub) for n, ts, sub in items[:top_n]]
    )
    return sec


def _outliers(audit: DataAudit, figures: Mapping[str, str] | None) -> _Section:
    k = audit.params.outlier_k
    sec = _Section(
        "outliers",
        "Outliers & zero volume",
        f"|log-return - median| > {k:g} x sigma (1.4826 x MAD) and zero volume are flagged, "
        "never removed.",
    )
    top_n = audit.params.top_n
    sec.table(
        ["symbol", "returns used", "median", "sigma", "outliers", "zero volume"],
        [
            (
                n,
                s.outliers.returns_used,
                s.outliers.median,
                s.outliers.sigma,
                s.outliers.count,
                s.zero_volume.count,
            )
            for n, s in audit.symbols.items()
        ],
    )
    flagged = sorted(
        (
            (n, o.timestamp_ms, o.log_return, o.z)
            for n, s in audit.symbols.items()
            for o in s.outliers.items
        ),
        key=lambda t: (-abs(t[3] or 0.0), t[0], t[1]),
    )
    sec.add(
        f"**Largest outliers** ({_top(flagged, top_n, _count(audit, lambda s: s.outliers.count))})",
        "",
    )
    sec.table(
        ["symbol", "timestamp", "log_return", "z"],
        [(n, _iso(ts), r, z) for n, ts, r, z in flagged[:top_n]],
    )
    zero = [(n, z.timestamp_ms) for n, s in audit.symbols.items() for z in s.zero_volume.items]
    sec.add(
        f"**Zero-volume rows** ({_top(zero, top_n, _count(audit, lambda s: s.zero_volume.count))})",
        "",
    )
    sec.table(["symbol", "timestamp"], [(n, _iso(ts)) for n, ts in zero[:top_n]])
    _figure(sec, figures, "log_returns", "Grid log-returns")
    _liquidity_block(sec, audit)
    return sec


def _rd_value(audit: DataAudit, figures: Mapping[str, str] | None) -> _Section:
    sec = _Section(
        "rd_value",
        "rd_value",
        "Description only; no values are changed.",
    )
    sec.table(
        [
            "symbol",
            "count",
            "NaN",
            "mean",
            "std",
            "corr same bar",
            "corr next bar",
            "acf 1",
            "acf 5",
            "acf 60",
            "NaN runs",
        ],
        [
            (
                n,
                s.rd_value.count,
                s.rd_value.nan_count,
                s.rd_value.mean,
                s.rd_value.std,
                s.rd_value.corr_same_bar,
                s.rd_value.corr_next_bar,
                s.rd_value.autocorr.get("1"),
                s.rd_value.autocorr.get("5"),
                s.rd_value.autocorr.get("60"),
                s.rd_value.nan_runs,
            )
            for n, s in audit.symbols.items()
        ],
    )
    keys = list(next(iter(audit.symbols.values())).rd_value.quantiles) if audit.symbols else []
    sec.add("**Quantiles (%)**", "")
    sec.table(
        ["symbol", *keys],
        [(n, *(s.rd_value.quantiles.get(q) for q in keys)) for n, s in audit.symbols.items()],
    )
    _figure(sec, figures, "rd_value", "rd_value distribution")
    _rd_day_block(sec, audit)
    _rd_lead_block(sec, audit)
    return sec


def _coverage(audit: DataAudit, figures: Mapping[str, str] | None) -> _Section:
    sec = _Section(
        "coverage",
        "Coverage & common period",
        "The common period is the basis for choosing the training period.",
    )
    sec.table(
        [
            "symbol",
            "first",
            "last",
            "expected",
            "present",
            "coverage",
            "coverage in common period",
        ],
        [
            (
                n,
                s.coverage.first_ts,
                s.coverage.last_ts,
                s.coverage.expected_minutes,
                s.coverage.present_minutes,
                s.coverage.coverage,
                s.coverage.in_common_period.coverage if s.coverage.in_common_period else None,
            )
            for n, s in audit.symbols.items()
        ],
    )
    common = audit.common_period
    if common is None:
        sec.add("- Common period: **empty** (periods of the symbols do not intersect).", "")
    else:
        sec.add(f"- Common period: {common.start} .. {common.end} ({common.minutes} minutes)", "")
    _figure(sec, figures, "coverage_daily", "Daily coverage")
    _listings_block(sec, audit)
    return sec


def _horizon_rows(
    items: Sequence[LeakHorizon],
) -> list[tuple[int, int, int, float | None, float | None]]:
    return [(h.horizon_min, h.n, h.agree, h.agreement, h.spearman) for h in items]


def _leakage(audit: DataAudit) -> _Section:
    sb = audit.signal_barrier
    sec = _Section(
        _LEAK_SECTION,
        f"Leakage audit (`{LEAK_COLUMN}`)",
        f"Audit only: the column `{LEAK_COLUMN}` is dropped downstream (RAW_ONLY_COLUMNS) and "
        "never reaches models, labels or features.",
    )
    sec.add(
        f"- Column present: {sb.present}",
        f"- Leakage risk: **{sb.leak_risk}** (margin {sb.leak_margin:g})",
        f"- Dtype: {_fmt(sb.dtype)}",
        f"- Share of non-zero values: {_fmt(sb.share_nonzero)}",
        f"- Duplicate groups differing only in raw-only columns: "
        f"{sb.duplicates_differing_only_in_raw_only}",
        f"- {sb.dropped_downstream}",
        "",
    )
    if not sb.present:
        return sec
    sec.add("**Value counts**", "")
    sec.table(["value", "rows"], list(sb.value_counts.items()))
    headers = ["horizon, min", "n (non-zero)", "agree", "agreement", "spearman"]
    sec.add("**Agreement with FUTURE return (all symbols pooled)**", "")
    sec.table(headers, _horizon_rows(sb.future))
    sec.add("**Agreement with PAST return (all symbols pooled)**", "")
    sec.table(headers, _horizon_rows(sb.past))
    sec.add("**Per symbol**", "")
    sec.table(
        [
            "symbol",
            "grid rows",
            "non-zero",
            "max future agreement",
            "max past agreement",
            "risk",
            "duplicates differing only in raw-only",
        ],
        [
            (
                n,
                s.grid_rows,
                s.nonzero_rows,
                max((h.agreement for h in s.future if h.agreement is not None), default=None),
                max((h.agreement for h in s.past if h.agreement is not None), default=None),
                s.leak_risk,
                s.duplicates_differing_only_in_raw_only,
            )
            for n, s in sb.per_symbol.items()
        ],
    )
    sec.add(
        "Agreement is the share of rows with a non-zero value whose sign equals the sign of the "
        "return; the future return is the leakage signal, the past return is the control.",
        "A return of exactly zero (flat price over the horizon, e.g. stale stretches) counts as "
        "disagreement, which lowers both future and past agreement.",
        "",
    )
    return sec


def _conclusions(audit: DataAudit) -> _Section:
    sec = _Section(
        "conclusions",
        "Conclusions for labeling",
        "Derived mechanically from the tables above; the analyst adds interpretation.",
    )
    syms = audit.symbols.values()
    gaps = sum(s.gaps.count for s in syms)
    conflicting = sum(s.duplicates.conflicting_count for s in syms)
    full = sum(s.duplicates.full_count for s in syms)
    misaligned = sum(s.timestamps.misaligned_count for s in syms)
    stale = sum(s.stale_runs.count for s in syms)
    ohlc = sum(sum(s.ohlc.counts.values()) for s in syms)
    outliers = sum(s.outliers.count for s in syms)
    zero = sum(s.zero_volume.count for s in syms)
    variants = audit.symbol_check.variants
    common = audit.common_period
    lines = [
        f"- Schema critical: {audit.schema_audit.critical}",
        f"- Continuous segments are bounded by {gaps} gaps (no filling).",
        f"- Conflicting duplicate groups to exclude entirely: {conflicting}; "
        f"full duplicate groups reduced to one row: {full}.",
        f"- Misaligned rows to exclude: {misaligned}.",
        f"- Stale runs (>= {audit.params.stale_min_run} min) whose windows are excluded: {stale}.",
        f"- OHLC-violating rows to exclude: {ohlc}.",
        f"- Flagged outliers (kept): {outliers}; zero-volume rows (kept, flagged): {zero}.",
        f"- Symbol spelling variants needing a policy: {len(variants)}.",
        f"- Rows with empty symbol: {audit.symbol_check.empty_symbol_rows}.",
        "- Common period: "
        + (f"{common.start} .. {common.end}" if common else "empty, choose the period manually")
        + ".",
        f"- Leakage risk of the raw-only column: {audit.signal_barrier.leak_risk}; "
        "the column is dropped downstream (see section 11).",
    ]
    sec.add(*lines, "")
    return sec


def _figure(sec: _Section, figures: Mapping[str, str] | None, name: str, caption: str) -> None:
    if figures and name in figures:
        sec.add(f"![{caption}]({figures[name]})", "")


# --------------------------------------------------------------------------- рендер


def _analyst_blocks(previous: str | None) -> dict[str, str]:
    if not previous:
        return {}
    return {m.group("id"): m.group("body") for m in _ANALYST_RE.finditer(previous)}


def _figures_note(figures: Mapping[str, str] | None) -> str | None:
    if figures is None:
        return "_Figures: not generated._"
    if not figures:
        return "_Figures skipped: install extra `train` (matplotlib)._"
    return None


def render_report(
    audit: DataAudit,
    *,
    figures: Mapping[str, str] | None = None,
    previous: str | None = None,
) -> str:
    """Отрендерить Markdown-отчёт (чистая детерминированная функция).

    Блоки аналитика из ``previous`` сохраняются дословно по id секции.
    """
    builders: list[Callable[[], _Section]] = [
        lambda: _composition(audit),
        lambda: _schema(audit),
        lambda: _timestamps(audit),
        lambda: _duplicates(audit),
        lambda: _gaps(audit, figures),
        lambda: _stale(audit),
        lambda: _ohlc(audit),
        lambda: _outliers(audit, figures),
        lambda: _rd_value(audit, figures),
        lambda: _coverage(audit, figures),
        lambda: _leakage(audit),
        lambda: _conclusions(audit),
    ]
    blocks = _analyst_blocks(previous)
    out = [
        "# Data audit",
        "",
        f"_Generated by `ms-trend data audit` (audit v{audit.audit_version}, "
        f"code `{audit.code_version}`, created {audit.created_at}). Raw data is never modified._",
        "",
    ]
    note = _figures_note(figures)
    if note:
        out.extend([note, ""])
    for number, build in enumerate(builders, start=1):
        sec = build()
        body = _mask("\n".join(sec.lines)) if sec.id != _LEAK_SECTION else "\n".join(sec.lines)
        title = sec.title if sec.id == _LEAK_SECTION else _mask(sec.title)
        policy = sec.policy if sec.id == _LEAK_SECTION else _mask(sec.policy)
        analyst = blocks.get(sec.id, _ANALYST_TODO)
        out.extend(
            [
                f"## {number}. {title}",
                "",
                f"**Policy:** {policy}",
                "",
                body,
                f"<!-- ANALYST:begin {sec.id} -->",
                analyst,
                f"<!-- ANALYST:end {sec.id} -->",
                "",
            ]
        )
    return "\n".join(out).rstrip("\n") + "\n"


def write_report(
    audit: DataAudit,
    path: Path,
    *,
    raw_dir: Path,
    figures: Mapping[str, str] | None = None,
) -> None:
    """Атомарно записать отчёт; блоки аналитика берутся из существующего файла."""
    ensure_not_in_raw(path, raw_dir)
    previous = path.read_text(encoding="utf-8") if path.is_file() else None
    atomic_write_text(path, render_report(audit, figures=figures, previous=previous))


# --------------------------------------------------------------------------- графики


def coverage_matrix(
    grids: Mapping[str, pd.DataFrame],
) -> tuple[np.ndarray[Any, Any], list[str], int]:
    """Доля присутствующих минут по (symbol, UTC-день): ``(matrix, symbols, first_day)``.

    ``first_day`` — число дней с начала эпохи для колонки 0; для дней без строк стоит 0.
    """
    names = sorted(grids)
    days = {n: grids[n]["ts"].to_numpy(dtype=np.int64) // _DAY_MS for n in names}
    present = [d for d in days.values() if d.size]
    if not present:
        return np.zeros((len(names), 0)), names, 0
    first = int(min(int(d.min()) for d in present))
    last = int(max(int(d.max()) for d in present))
    matrix = np.zeros((len(names), last - first + 1))
    for row, name in enumerate(names):
        if days[name].size:
            counts = np.bincount(days[name] - first, minlength=matrix.shape[1])
            matrix[row] = counts / _MINUTES_PER_DAY
    return matrix, names, first


def _plot_coverage(plt: object, grids: Mapping[str, pd.DataFrame], target: Path) -> None:
    matrix, names, first = coverage_matrix(grids)
    height = min(max(3.0, 0.12 * len(names) + 1.5), 40.0)
    fig, ax = plt.subplots(figsize=(10, height))  # type: ignore[attr-defined]
    if matrix.size:
        image = ax.imshow(matrix, aspect="auto", vmin=0.0, vmax=1.0, interpolation="nearest")
        fig.colorbar(image, ax=ax, label="coverage")
        step = max(1, matrix.shape[1] // 12)
        ticks = list(range(0, matrix.shape[1], step))
        epoch = np.datetime64("1970-01-01")
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            [str(epoch + np.timedelta64(first + t, "D")) for t in ticks], rotation=45
        )
        if len(names) <= _MAX_LABELLED_SYMBOLS:
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names, fontsize=5)
    ax.set_xlabel("day (UTC)")
    ax.set_ylabel("symbol")
    ax.set_title("Daily coverage by symbol")
    fig.savefig(target, dpi=100, bbox_inches="tight")
    plt.close(fig)  # type: ignore[attr-defined]


def _plot_hist(
    plt: object, values: np.ndarray[Any, Any], title: str, target: Path, *, bins: int = 50
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))  # type: ignore[attr-defined]
    if values.size:
        ax.hist(values, bins=bins)
    ax.set_title(title)
    fig.savefig(target, dpi=100, bbox_inches="tight")
    plt.close(fig)  # type: ignore[attr-defined]


def make_figures(
    audit: DataAudit,
    frame: pd.DataFrame,
    out_dir: Path,
    *,
    report_dir: Path | None = None,
) -> dict[str, str]:
    """Сохранить PNG-графики в ``out_dir``; вернуть ``{name: путь относительно report_dir}``.

    Возвращает ``{}``, если matplotlib не установлен.
    """
    try:
        import matplotlib  # noqa: PLC0415  # опциональная зависимость, импортируется лениво

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    grids = symbol_grids(frame)
    returns: list[np.ndarray[Any, Any]] = []
    rd_values: list[np.ndarray[Any, Any]] = []
    for grid in grids.values():
        ret = log_returns(
            grid["ts"].to_numpy(dtype=np.int64), grid["close"].to_numpy(dtype=np.float64)
        )
        returns.append(ret[np.isfinite(ret)])
        rd = grid["rd_value"].to_numpy(dtype=np.float64)
        rd_values.append(rd[np.isfinite(rd)])
    gap_minutes = np.array(
        [g.missing_minutes for s in audit.symbols.values() for g in s.gaps.items], dtype=np.float64
    )
    empty = np.array([], dtype=np.float64)
    targets = {name: out_dir / f"{name}.png" for name in FIGURE_NAMES}
    _plot_coverage(plt, grids, targets["coverage_daily"])
    _plot_hist(plt, gap_minutes, "Gap duration, missing minutes", targets["gap_durations"])
    _plot_hist(
        plt, np.concatenate(returns) if returns else empty, "Log-return", targets["log_returns"]
    )
    _plot_hist(
        plt, np.concatenate(rd_values) if rd_values else empty, "rd_value", targets["rd_value"]
    )
    base = out_dir if report_dir is None else report_dir
    links: dict[str, str] = {}
    for name, target in targets.items():
        rel = os.path.relpath(target, base)
        links[name] = Path(rel).as_posix()
    return links
