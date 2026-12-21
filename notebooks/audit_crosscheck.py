"""Независимый пересчёт сырых данных для сверки с ``audit.json``.

Чистый pandas/numpy, без импорта ``ms_trend`` (смысл именно в независимой реализации).
Только читает сырые CSV-файлы, ничего не записывает.

    python notebooks/audit_crosscheck.py --raw-dir <raw dir> --audit-json data/interim/audit.json \
        --universe manifests/universe-v1.json --brief-ref

Выводит таблицу ``metric | audit.json | independent | delta`` и возвращает код 1 при расхождении.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable

MINUTE_MS = 60_000
DAY_MS = 86_400_000
VALUE_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
PRICES = ["open", "high", "low", "close"]
SHORT_SEGMENT = 64
LIQUID_MAX_ZERO_VOLUME = 0.30
TOLERANCE = 1e-9
MIN_RUN = 10
DAY_ROWS = 1440
SHORT_FILE_ROWS = 1437
REF_TOLERANCE = 0.005
GAP_BINS = {
    "gap_1": (1, 1),
    "gap_2_5": (2, 5),
    "gap_6_60": (6, 60),
    "gap_61_1440": (61, DAY_ROWS),
}
FLAT_CLOSE_SYMBOL_SHARE = 0.5

# Эталонные числа из более раннего независимого прохода от 9 декабря.
BRIEF_REF: dict[str, Any] = {
    "rows": 8_184_077,
    "files": 5698,
    "symbols": 243,
    "days with data": 26,
    "gaps (step > 1 min)": 1847,
    "gaps of 1 minute": 780,
    "gaps of 2-5 minutes": 745,
    "gaps of 6-60 minutes": 61,
    "gaps of 61-1440 minutes": 258,
    "gaps of exactly 1440 starting 2026-10-16": 227,
    "gaps longer than 1440 minutes": 3,
    "continuous segments": 2090,
    "median segment length (min)": 3940,
    "segments shorter than 64 min": 110,
    "zero-volume share of rows": 0.183,
    "symbols with zero volume > 0.30": 53,
    "median flat-close share over symbols": 0.21,
    "symbols with flat close > 0.5": 30,
    "OHLC runs >= 10 identical bars": 16_302,
    "rows in OHLC runs >= 10": 289_128,
    "stale runs >= 10 (all 6 columns)": 0,
    "signal_barrier +1 rows": 4_149_700,
    "signal_barrier -1 rows": 4_034_377,
    "universe symbols": 146,
    "universe rows": 5_398_842,
    "symbols on first day": 191,
    "symbols on last day": 238,
}


Value = int | float | str | None


@dataclass
class Metric:
    """Одна строка таблицы; ``audit`` равен None, если в audit.json нет соответствующего поля."""

    name: str
    audit: Value
    independent: Value
    reference: Value = None


# ------------------------------------------------------------------ загрузка


def load_frame(raw_dir: Path) -> tuple[pd.DataFrame, int]:
    """Объединяет все CSV из ``raw_dir`` (только чтение); возвращает DataFrame и число файлов."""
    paths = sorted(p for p in raw_dir.rglob("*.csv") if p.is_file())
    parts = [pd.read_csv(p, dtype={"symbol": str}) for p in paths]
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return frame, len(paths)


def _iso(ts_ms: int) -> str:
    moment = dt.datetime.fromtimestamp(ts_ms / 1000, tz=dt.UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts_ms % 1000:03d}Z"


def _day(day_index: int) -> str:
    return (dt.date(1970, 1, 1) + dt.timedelta(days=int(day_index))).isoformat()


# ------------------------------------------------------------------ независимый подсчёт


def independent(frame: pd.DataFrame, n_files: int) -> dict[str, Any]:  # noqa: PLR0915
    """Пересчитывает основные метрики по сырым строкам на чистом pandas."""
    out: dict[str, Any] = {"files": n_files, "rows": len(frame)}
    df = pd.DataFrame(
        {
            "sym": frame["symbol"].astype(str).str.strip().str.upper(),
            "ts": pd.to_numeric(frame["timestamp"], errors="coerce"),
        }
    )
    for col in [*VALUE_COLUMNS, "signal_barrier"]:
        df[col] = pd.to_numeric(frame[col], errors="coerce")
    df = df[df["ts"].notna()].copy()
    df["ts"] = df["ts"].astype(np.int64)
    out["symbols"] = int(df["sym"].nunique())
    out["signal_pos"] = int((df["signal_barrier"] == 1).sum())
    out["signal_neg"] = int((df["signal_barrier"] == -1).sum())
    out["rd_nan"] = int(df["rd_value"].isna().sum())

    # период и дни
    out["first_ts"] = int(df["ts"].min())
    out["last_ts"] = int(df["ts"].max())
    df["day"] = df["ts"] // DAY_MS
    days = {int(d) for d in df["day"].unique()}
    out["days"] = len(days)
    first_day = min(days)
    month_end = (dt.date(1970, 1, 1) + dt.timedelta(days=first_day)).replace(day=28)
    month_end = (month_end + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
    last_calendar = (month_end - dt.date(1970, 1, 1)).days
    missing = [d for d in range(first_day, last_calendar + 1) if d not in days]
    out["missing_days"] = ", ".join(_day(d) for d in missing)
    per_day = df.groupby("day")["sym"].nunique()
    out["symbols_first_day"] = int(per_day.loc[min(days)])
    out["symbols_last_day"] = int(per_day.loc[max(days)])
    out["symbol_days"] = int(df[["sym", "day"]].drop_duplicates().shape[0])

    # невыровненные метки времени
    out["misaligned"] = int((df["ts"] % MINUTE_MS != 0).sum())

    # дубликаты (при сравнении копий signal_barrier игнорируется)
    keys = ["sym", "ts"]
    size = df.groupby(keys).size().rename("n")
    distinct = df.drop_duplicates([*keys, *VALUE_COLUMNS]).groupby(keys).size().rename("u")
    both = pd.concat([size, distinct], axis=1)
    both = both[both["n"] > 1]
    conflicting = both[both["u"] > 1]
    full = both[both["u"] == 1]
    out["dup_rows"] = int((full["n"] - 1).sum() + conflicting["n"].sum())

    # проверки OHLC по сырым строкам с валидной меткой времени
    o, h, low, c, vol = (df[k] for k in ("open", "high", "low", "close", "volume"))
    price_nan = df[PRICES].isna().any(axis=1)
    finite = ~price_nan & np.isfinite(df[PRICES]).all(axis=1)
    non_positive = finite & (df[PRICES] <= 0).any(axis=1)
    violation = (
        (h < np.maximum(o, c)) | (low > np.minimum(o, c)) | (h < low) | non_positive | (vol < 0)
    )
    out["price_non_finite"] = int((~finite).sum())
    out["price_non_positive"] = int(non_positive.sum())
    out["ohlc_rows"] = int((violation & finite).sum())

    # сетка: выровненные, без дубликатов, отсортированы по (symbol, ts)
    grid = df[df["ts"] % MINUTE_MS == 0].drop_duplicates(keys).sort_values(keys)
    out["grid_rows"] = len(grid)
    same = (grid["sym"] == grid["sym"].shift()).to_numpy()
    step = grid["ts"].diff().to_numpy()
    step_ok = same & ~np.isnan(step)
    gap_mask = step_ok & (step > MINUTE_MS)
    lengths = (step[gap_mask] // MINUTE_MS - 1).astype(np.int64)
    starts = grid["ts"].to_numpy()[gap_mask] - (lengths + 1) * MINUTE_MS + MINUTE_MS
    out["gaps"] = int(gap_mask.sum())
    out["gap_minutes"] = int(lengths.sum())
    out.update(_gap_bins(lengths))
    day_16 = (_first_of(out["first_ts"], 16)) if out["first_ts"] else 0
    out["gap_day_16"] = int(((lengths == DAY_MS // MINUTE_MS) & (starts == day_16)).sum())

    # сегменты: новый начинается при смене символа или разрыве
    new_segment = ~same | gap_mask
    seg_id = np.cumsum(new_segment)
    seg_len = pd.Series(seg_id).value_counts().to_numpy()
    out["segments"] = int(seg_len.size)
    out["segment_median"] = float(np.median(seg_len))
    out["segments_short"] = int((seg_len < SHORT_SEGMENT).sum())

    # покрытие и ликвидность по символам
    g = grid.groupby("sym")
    first = g["ts"].min()
    last = g["ts"].max()
    out["expected_minutes"] = int(((last - first) // MINUTE_MS + 1).sum())
    zero = (grid["volume"] == 0).groupby(grid["sym"]).sum()
    count = g.size()
    out["zero_volume_rows"] = int(zero.sum())
    out["zero_volume_share"] = float(zero.sum() / count.sum())
    out["zero_volume_symbols"] = int(((zero / count) > LIQUID_MAX_ZERO_VOLUME).sum())
    contiguous = same & (step == MINUTE_MS)
    flat = contiguous & (grid["close"].to_numpy() == grid["close"].shift().to_numpy())
    flat_by_sym = pd.Series(flat).groupby(grid["sym"].to_numpy()).sum()
    contig_by_sym = pd.Series(contiguous).groupby(grid["sym"].to_numpy()).sum()
    share = (flat_by_sym / contig_by_sym).dropna()
    out["flat_close_median"] = float(share.median())
    out["flat_close_symbols"] = int((share > FLAT_CLOSE_SYMBOL_SHARE).sum())
    out["flat_ohlc_runs"], out["flat_ohlc_rows"] = _runs(grid, PRICES, contiguous)
    out["stale_runs"], out["stale_rows"] = _runs(grid, VALUE_COLUMNS, contiguous)

    # первый и последний день по каждому символу (для листингов)
    out["first_day_by_symbol"] = (first // DAY_MS).astype(int).to_dict()
    out["last_day_by_symbol"] = (last // DAY_MS).astype(int).to_dict()
    out["_df"] = df
    return out


def _runs(grid: pd.DataFrame, columns: list[str], contiguous: np.ndarray) -> tuple[int, int]:
    """Серии (>= MIN_RUN строк) подряд идущих минут с одинаковыми значениями в ``columns``."""
    values = grid[columns].to_numpy(dtype=np.float64)
    same = np.zeros(len(values), dtype=bool)
    same[1:] = (values[1:] == values[:-1]).all(axis=1)
    same &= contiguous
    lengths = np.bincount(np.cumsum(~same) - 1)
    long_runs = lengths[lengths >= MIN_RUN]
    return int(long_runs.size), int(long_runs.sum())


def _gap_bins(lengths: np.ndarray) -> dict[str, int]:
    """Количество разрывов по корзинам длительности в пропущенных минутах."""
    bins = {
        key: int(((lengths >= lo) & (lengths <= hi)).sum()) for key, (lo, hi) in GAP_BINS.items()
    }
    bins["gap_gt_1440"] = int((lengths > DAY_ROWS).sum())
    return bins


def _first_of(first_ts: int, day_of_month: int) -> int:
    """Метка времени (мс) для 00:00 UTC числа ``day_of_month`` в месяце ``first_ts``."""
    start = dt.datetime.fromtimestamp(first_ts / 1000, tz=dt.UTC)
    target = start.replace(day=day_of_month, hour=0, minute=0, second=0, microsecond=0)
    return int(target.timestamp() * 1000)


def independent_universe(df: pd.DataFrame, manifest: dict[str, Any]) -> tuple[set[str], int]:
    """Отбирает universe только по train; возвращает символы и число их строк за весь период."""
    period = manifest["period"]
    train_start = _parse_iso(period["train_start"])
    train_end = _parse_iso(period["train_end"])
    crit = manifest["criteria"]
    train = df[(df["ts"] >= train_start) & (df["ts"] < train_end)]
    train = train.drop_duplicates(["sym", "ts"])
    days = train.groupby("sym")["day"].nunique()
    zero = (train["volume"] == 0).groupby(train["sym"]).mean()
    keep = days[
        (days >= crit["min_days"]) & (zero.reindex(days.index) <= crit["max_zero_volume_share"])
    ]
    chosen = set(keep.index)
    rows = int(df["sym"].isin(chosen).sum())
    return chosen, rows


def extra_facts(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Дополнительные факты, которых нет в audit.json (только независимый пересчёт)."""
    facts: list[tuple[str, str]] = []
    all_days = sorted(int(d) for d in df["day"].unique())
    day_set = set(all_days)
    span = range(all_days[0], all_days[-1] + 1)
    global_missing = [d for d in span if d not in day_set]
    per_sym_days = df.groupby("sym")["day"].nunique()
    first_day = df.groupby("sym")["day"].min()
    last_day = df.groupby("sym")["day"].max()
    expected = pd.Series(
        {
            s: sum(1 for d in span if first_day[s] <= d <= last_day[s] and d in day_set)
            for s in first_day.index
        }
    )
    facts.append(
        ("symbols present on all days with data", str(int((per_sym_days == len(all_days)).sum())))
    )
    gone = sorted(s for s in last_day.index if last_day[s] < all_days[-1])
    facts.append(
        ("symbols whose last day is before the last day", f"{len(gone)}: {', '.join(gone)}")
    )
    holes = sorted(per_sym_days[per_sym_days < expected.reindex(per_sym_days.index)].index)
    facts.append(
        (
            "symbols with a day missing between first and last day",
            f"{len(holes)}: {', '.join(holes)}",
        )
    )
    facts.append(
        ("symbols first seen after the first day", str(int((first_day > all_days[0]).sum())))
    )
    facts.append(("calendar days without any data", ", ".join(_day(d) for d in global_missing)))
    sizes = df.groupby(["sym", "day"]).size()
    counts = sizes.value_counts()
    full = int(counts.get(DAY_ROWS, 0))
    facts.append(("(symbol, day) files with exactly 1440 rows", str(full)))
    facts.append(
        ("(symbol, day) files with fewer than 1440 rows", str(int((sizes < DAY_ROWS).sum())))
    )
    facts.append(
        ("(symbol, day) files with fewer than 1437 rows", str(int((sizes < SHORT_FILE_ROWS).sum())))
    )
    facts.append(("shortest (symbol, day) file, rows", str(int(sizes.min()))))
    span_by_file = df.groupby(["sym", "day"])["ts"].agg(["min", "max", "size"])
    internal = (span_by_file["max"] - span_by_file["min"]) // MINUTE_MS + 1 - span_by_file["size"]
    facts.append(
        (
            "files with minutes missing between their first and last row",
            str(int((internal > 0).sum())),
        )
    )
    facts.append(("minutes missing inside those files", str(int(internal.sum()))))
    seen = np.unique(df["ts"].to_numpy())
    rng = np.arange(seen[0], seen[-1] + MINUTE_MS, MINUTE_MS)
    absent = np.setdiff1d(rng, seen)
    absent = absent[np.isin(absent // DAY_MS, all_days)]
    facts.append(
        (
            "minutes missing for every symbol (days with data)",
            ", ".join(_iso(int(t)) for t in absent),
        )
    )
    facts.extend(_return_facts(df))
    return facts


def _return_facts(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Волатильность минутных доходностей и опережение rd_value (только по смежным минутам)."""
    grid = df.drop_duplicates(["sym", "ts"]).sort_values(["sym", "ts"]).reset_index(drop=True)
    same = grid["sym"].eq(grid["sym"].shift())
    cont = same & grid["ts"].diff().eq(MINUTE_MS)
    ret = np.log(grid["close"] / grid["close"].shift()).where(cont)
    step = (grid["rd_value"] - grid["rd_value"].shift()).where(cont)
    midnight = grid["day"] != grid["day"].shift()
    sigma = ret.groupby(grid["sym"]).std() * 1e4
    facts = [
        (
            "sigma of 1-min log-return, bps: median / p10 / p90",
            f"{sigma.median():.1f} / {sigma.quantile(0.1):.1f} / {sigma.quantile(0.9):.1f}",
        ),
        ("rd_value range", f"{grid['rd_value'].min():.1f} .. {grid['rd_value'].max():.1f}"),
    ]
    for label, x in (("masked at 00:00 UTC", step.where(~midnight)), ("unmasked", step)):
        nxt = ret.groupby(grid["sym"]).shift(-1)
        ok = x.notna() & nxt.notna()
        facts.append(
            (f"corr(d rd_t, r_t+1) pooled, {label}", f"{np.corrcoef(x[ok], nxt[ok])[0, 1]:.4f}")
        )
    return facts


def _parse_iso(text: str) -> int:
    return int(dt.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp() * 1000)


# ------------------------------------------------------------------ сторона audit.json


def _sum(symbols: dict[str, Any], getter: Callable[[dict[str, Any]], int]) -> int:
    return int(sum(getter(s) for s in symbols.values()))


def _gap_lengths(audit: dict[str, Any]) -> list[tuple[str, int, int]]:
    return [
        (name, int(item["timestamp_ms"]), int(item["missing_minutes"]))
        for name, s in audit["symbols"].items()
        for item in s["gaps"]["items"]
    ]


def _audit_segments(audit: dict[str, Any]) -> list[int]:
    """Длины сегментов (в строках) по разрывам и крайним меткам времени из audit.json."""
    lengths: list[int] = []
    for s in audit["symbols"].values():
        cov = s["coverage"]
        if cov["first_ts"] is None:
            continue
        start = _parse_iso(cov["first_ts"])
        end = _parse_iso(cov["last_ts"])
        for item in sorted(s["gaps"]["items"], key=lambda g: g["timestamp_ms"]):
            lengths.append((item["timestamp_ms"] - start) // MINUTE_MS)
            start = item["timestamp_ms"] + item["missing_minutes"] * MINUTE_MS
        lengths.append((end - start) // MINUTE_MS + 1)
    return lengths


def from_audit(audit: dict[str, Any]) -> dict[str, Any]:
    """Тот же набор ключей, что и в :func:`independent`, но собранный из ``audit.json``."""
    sym = audit["symbols"]
    lst = audit["listings"]
    out: dict[str, Any] = {
        "files": len(audit["inputs"]["files"]),
        "rows": int(audit["signal_barrier"]["rows"]),
        "symbols": len(sym),
        "grid_rows": _sum(sym, lambda s: s["grid_rows"]),
        "signal_pos": int(audit["signal_barrier"]["value_counts"].get("1", 0)),
        "signal_neg": int(audit["signal_barrier"]["value_counts"].get("-1", 0)),
        "rd_nan": _sum(sym, lambda s: s["rd_value"]["nan_count"]),
    }
    firsts = [s["coverage"]["first_ts"] for s in sym.values() if s["coverage"]["first_ts"]]
    lasts = [s["coverage"]["last_ts"] for s in sym.values() if s["coverage"]["last_ts"]]
    out["first_ts"] = min(_parse_iso(x) for x in firsts)
    out["last_ts"] = max(_parse_iso(x) for x in lasts)
    out["days"] = int(lst["days_with_data"])
    out["missing_days"] = ", ".join(
        [*lst["missing_days"], *lst["missing_days_after_last_in_month"]]
    )
    per_day = lst["symbols_per_day"]
    days_sorted = sorted(per_day)
    out["symbols_first_day"] = int(per_day[days_sorted[0]])
    out["symbols_last_day"] = int(per_day[days_sorted[-1]])
    out["symbol_days"] = int(sum(per_day.values()))
    out["misaligned"] = _sum(sym, lambda s: s["timestamps"]["misaligned_count"])
    out["dup_rows"] = _sum(
        sym, lambda s: s["duplicates"]["extra_rows_full"] + s["duplicates"]["rows_in_conflicting"]
    )
    out["price_non_finite"] = _sum(sym, lambda s: s["ohlc"]["non_finite_price"])
    out["price_non_positive"] = _sum(sym, lambda s: s["ohlc"]["counts"]["non_positive_price"])
    out["ohlc_rows"] = _sum(sym, lambda s: s["ohlc"]["primary_count"])

    gaps = _gap_lengths(audit)
    lengths = np.array([m for _, _, m in gaps], dtype=np.int64)
    out["gaps"] = _sum(sym, lambda s: s["gaps"]["count"])
    out["gap_minutes"] = _sum(sym, lambda s: s["gaps"]["total_missing_minutes"])
    out.update(_gap_bins(lengths))
    day_16 = _first_of(out["first_ts"], 16)
    out["gap_day_16"] = int(sum(1 for _, t, m in gaps if m == DAY_MS // MINUTE_MS and t == day_16))
    segs = np.array(_audit_segments(audit), dtype=np.int64)
    out["segments"] = _sum(sym, lambda s: s["gaps"]["count"] + 1)
    out["segment_median"] = float(np.median(segs)) if segs.size else float("nan")
    out["segments_short"] = int((segs < SHORT_SEGMENT).sum())

    out["expected_minutes"] = _sum(sym, lambda s: s["coverage"]["expected_minutes"])
    zero_rows = _sum(sym, lambda s: s["zero_volume"]["count"])
    out["zero_volume_rows"] = zero_rows
    out["zero_volume_share"] = zero_rows / out["grid_rows"]
    shares = [s["liquidity"]["zero_volume_share"] for s in sym.values()]
    out["zero_volume_symbols"] = sum(
        1 for x in shares if x is not None and x > LIQUID_MAX_ZERO_VOLUME
    )
    flat = [s["liquidity"]["flat_close_share"] for s in sym.values()]
    out["flat_close_median"] = float(np.median([x for x in flat if x is not None]))
    out["flat_close_symbols"] = sum(
        1 for x in flat if x is not None and x > FLAT_CLOSE_SYMBOL_SHARE
    )
    out["flat_ohlc_runs"] = _sum(sym, lambda s: s["liquidity"]["flat_series"]["count"])
    out["flat_ohlc_rows"] = _sum(sym, lambda s: s["liquidity"]["flat_series"]["rows_in_runs"])
    out["stale_runs"] = _sum(sym, lambda s: s["stale_runs"]["count"])
    out["stale_rows"] = _sum(sym, lambda s: s["stale_runs"]["rows_in_runs"])
    return out


# ------------------------------------------------------------------ таблица


def build_metrics(
    audit: dict[str, Any],
    indep: dict[str, Any],
    universe: dict[str, Any] | None = None,
    *,
    brief: bool = False,
) -> list[Metric]:
    """Сопоставляет метрики из audit.json и независимого подсчёта в строки таблицы."""
    a = from_audit(audit)
    i = indep
    pairs: list[tuple[str, str]] = [
        ("rows", "rows"),
        ("files", "files"),
        ("symbols", "symbols"),
        ("(symbol, day) pairs", "symbol_days"),
        ("days with data", "days"),
        ("symbols on first day", "symbols_first_day"),
        ("symbols on last day", "symbols_last_day"),
        ("rd_value NaN", "rd_nan"),
        ("price rows non-finite", "price_non_finite"),
        ("price rows <= 0", "price_non_positive"),
        ("OHLC-violating rows", "ohlc_rows"),
        ("misaligned rows", "misaligned"),
        ("duplicate rows (extra + conflicting)", "dup_rows"),
        ("grid rows (aligned, de-duplicated)", "grid_rows"),
        ("gaps (step > 1 min)", "gaps"),
        ("missing minutes in gaps", "gap_minutes"),
        ("gaps of 1 minute", "gap_1"),
        ("gaps of 2-5 minutes", "gap_2_5"),
        ("gaps of 6-60 minutes", "gap_6_60"),
        ("gaps of 61-1440 minutes", "gap_61_1440"),
        ("gaps of exactly 1440 starting 2026-10-16", "gap_day_16"),
        ("gaps longer than 1440 minutes", "gap_gt_1440"),
        ("continuous segments", "segments"),
        ("median segment length (min)", "segment_median"),
        ("segments shorter than 64 min", "segments_short"),
        ("expected minutes (first..last per symbol)", "expected_minutes"),
        ("zero-volume rows", "zero_volume_rows"),
        ("zero-volume share of rows", "zero_volume_share"),
        ("symbols with zero volume > 0.30", "zero_volume_symbols"),
        ("median flat-close share over symbols", "flat_close_median"),
        ("symbols with flat close > 0.5", "flat_close_symbols"),
        ("OHLC runs >= 10 identical bars", "flat_ohlc_runs"),
        ("rows in OHLC runs >= 10", "flat_ohlc_rows"),
        ("stale runs >= 10 (all 6 columns)", "stale_runs"),
        ("rows in stale runs", "stale_rows"),
        ("signal_barrier +1 rows", "signal_pos"),
        ("signal_barrier -1 rows", "signal_neg"),
        ("missing calendar days", "missing_days"),
    ]
    metrics = [
        Metric(name, a[key], i[key], BRIEF_REF.get(name) if brief else None) for name, key in pairs
    ]
    metrics.append(Metric("first timestamp", _iso(a["first_ts"]), _iso(i["first_ts"])))
    metrics.append(Metric("last timestamp", _iso(a["last_ts"]), _iso(i["last_ts"])))
    if universe is not None:
        chosen, rows = independent_universe(i["_df"], universe)
        listed = set(universe["symbols"])
        metrics.append(
            Metric(
                "universe symbols (manifest vs train re-selection)",
                len(listed),
                len(chosen),
                BRIEF_REF["universe symbols"] if brief else None,
            )
        )
        metrics.append(Metric("universe: symbols that differ", 0, len(listed ^ chosen)))
        metrics.append(
            Metric(
                "universe rows over the whole period",
                int(i["_df"]["sym"].isin(listed).sum()),
                rows,
                BRIEF_REF["universe rows"] if brief else None,
            )
        )
    return metrics


def _differs(a: Value, b: Value) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return not (abs(float(a) - float(b)) <= TOLERANCE)
    return bool(a != b)


def delta(a: Value, b: Value) -> str:
    """Отформатированная разница: число для числовых пар, ``=``/``!=`` для строк."""
    if isinstance(a, str) or isinstance(b, str):
        return "=" if a == b else "!="
    diff = float(b) - float(a)
    if abs(diff) <= TOLERANCE:
        return "0"
    return f"{diff:+.6g}"


def _fmt(value: Value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, int):
        return f"{value:,}".replace(",", " ")
    return str(value) or "(none)"


def render(metrics: list[Metric]) -> tuple[str, int]:
    """Markdown-таблица и количество расходящихся строк (audit против независимого расчёта)."""
    show_ref = any(m.reference is not None for m in metrics)
    head = "| metric | audit.json | independent | delta |" + (
        " BRIEF §2 | delta to BRIEF |" if show_ref else ""
    )
    sep = "| --- | --- | --- | --- |" + (" --- | --- |" if show_ref else "")
    lines = [head, sep]
    bad = 0
    for m in metrics:
        shown = f"{_fmt(m.audit)} | {_fmt(m.independent)} | {delta(m.audit, m.independent)}"
        row = f"| {m.name} | {shown} |"
        if _differs(m.audit, m.independent):
            bad += 1
        if show_ref:
            ref = m.reference
            tolerance_ref = ref is not None and isinstance(ref, float) and ref < 1
            if ref is None:
                row += " - | - |"
            elif tolerance_ref:
                ok = abs(float(m.independent) - ref) <= REF_TOLERANCE
                row += f" {ref:g} | {'~' if ok else delta(ref, m.independent)} |"
            else:
                row += f" {_fmt(ref)} | {delta(ref, m.independent)} |"
        lines.append(row)
    return "\n".join(lines), bad


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--audit-json", type=Path, required=True)
    parser.add_argument("--universe", type=Path, default=None)
    parser.add_argument("--brief-ref", action="store_true", help="add BRIEF §2 reference column")
    args = parser.parse_args(argv)
    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    frame, n_files = load_frame(args.raw_dir)
    indep = independent(frame, n_files)
    manifest = (
        json.loads(args.universe.read_text(encoding="utf-8")) if args.universe is not None else None
    )
    table, bad = render(build_metrics(audit, indep, manifest, brief=args.brief_ref))
    sys.stdout.write(table + "\n\n| independent-only fact | value |\n| --- | --- |\n")
    for label, value in extra_facts(indep["_df"]):
        sys.stdout.write(f"| {label} | {value} |\n")
    sys.stdout.write(f"\nmismatching rows (audit.json vs independent): {bad}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
