"""Read-only аудит сырых минутных CSV-файлов.

Аудит никогда не изменяет, не сортирует, не чинит и не дедуплицирует сырые данные: он измеряет
дефекты по каждому инструменту и записывает ``audit.json``. Колонка утечки (``signal_barrier``)
анализируется ТОЛЬКО в отдельном поддереве :class:`SignalBarrierAudit`; все остальные проверки её
игнорируют.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import RAW_COLUMNS, RAW_ONLY_COLUMNS
from ms_trend.core.vcs import git_sha
from ms_trend.data.dataset_manifest import (
    RawDataChangedError,
    file_digest,
    iso_utc_ms,
    verify_raw_unchanged,
)
from ms_trend.data.raw import (
    SchemaDiff,
    ensure_not_in_raw,
    list_raw_files,
    load_raw,
    relative_name,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

MINUTE_MS: Final = 60_000
VALUE_COLUMNS: Final = ("rd_value", "open", "high", "low", "close", "volume")
PRICE_COLUMNS: Final = ("open", "high", "low", "close")
LEAK_COLUMN: Final = "signal_barrier"
_MAD_TO_SIGMA: Final = 1.4826
_SIG_DIGITS: Final = 10
_QUANTILES: Final = (0, 1, 5, 25, 50, 75, 95, 99, 100)
_AUTOCORR_LAGS: Final = (1, 5, 60)
_MIN_CORR_PAIRS: Final = 3
_P90: Final = 0.9
DAY_MS: Final = 86_400_000
RD_LEAD_OFFSETS: Final = tuple(range(-2, 6))
RETURN_AUTOCORR_LAGS: Final = (1, 2, 3, 4, 5)
_LEAD_FIELDS: Final = 6  # n, sum x, sum y, sum xx, sum yy, sum xy
_OUTPUT_MODE: Final = 0o644
OHLC_SUBTYPES: Final = ("non_positive_price", "high_below_max_oc", "low_above_min_oc")

LeakRisk = Literal["HIGH", "LOW", "ABSENT"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AuditConfig(_Frozen):
    """Пороги аудита; сохраняются в ``audit.json`` в поле ``params``."""

    stale_min_run: int = Field(default=10, ge=3)
    outlier_k: float = Field(default=10.0, gt=0)
    leak_horizons: tuple[int, ...] = (1, 5, 10, 30, 60)
    leak_margin: float = Field(default=0.10, ge=0)
    top_n: int = Field(default=20, ge=1)
    max_items: int = Field(default=1000, ge=1)
    flat_min_run: int = Field(default=10, ge=2)

    @field_validator("leak_horizons")
    @classmethod
    def _horizons_positive(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value or any(h < 1 for h in value) or len(set(value)) != len(value):
            msg = "leak_horizons must be non-empty, unique and >= 1 minute"
            raise ValueError(msg)
        return value


# --------------------------------------------------------------------------- модели


class FileInfo(_Frozen):
    """Отпечаток одного сырого файла."""

    name: str
    size_bytes: int
    sha256: str


class Inputs(_Frozen):
    """Состав проверенных входных данных."""

    raw_dir: str
    files: list[FileInfo]
    manifest_path: str | None
    manifest_verified: bool


class FileSchema(_Frozen):
    """Колонки и выведенные типы одного файла."""

    name: str
    rows: int
    columns: list[str]
    dtypes: dict[str, str]


class SchemaAudit(_Frozen):
    """Срез diff схемы от загрузчика плюс колонки по файлам."""

    critical: bool
    messages: list[str]
    diff: SchemaDiff
    files: list[FileSchema]
    raw_only_columns: list[str]


class Misaligned(_Frozen):
    """Строка, чей таймстемп не кратен целой минуте."""

    timestamp_ms: int
    offset_ms: int


class TimestampsAudit(_Frozen):
    """Проверки таймстемпов одного символа (в порядке файла, по всем строкам)."""

    rows: int
    nat_rows: int
    misaligned_count: int
    misaligned: list[Misaligned]  # первые ``max_items``
    non_monotonic_steps: int
    timezone: str


class DuplicateGroup(_Frozen):
    """Ключ (symbol, timestamp), встретившийся в нескольких строках."""

    timestamp_ms: int
    copies: int


class DuplicatesAudit(_Frozen):
    """Группы дубликатов, разбитые на полные и конфликтующие копии."""

    full_count: int
    conflicting_count: int
    full: list[DuplicateGroup]  # первые ``max_items`` каждого списка
    conflicting: list[DuplicateGroup]
    extra_rows_full: int
    rows_in_conflicting: int


class Gap(_Frozen):
    """Пропущенные минуты между двумя соседними строками сетки."""

    timestamp_ms: int
    missing_minutes: int


class DurationStats(_Frozen):
    """Распределение длительностей gap в пропущенных минутах."""

    min: float | None
    median: float | None
    p90: float | None
    max: float | None


class GapsAudit(_Frozen):
    """Пропуски (gap) на каноничной сетке."""

    count: int
    total_missing_minutes: int
    duration: DurationStats
    items: list[Gap]


class StaleRun(_Frozen):
    """Серия подряд идущих идентичных строк."""

    timestamp_ms: int
    length: int


class StaleAudit(_Frozen):
    """Серии stale_run длиной не меньше ``min_run`` минут."""

    min_run: int
    count: int
    rows_in_runs: int
    items: list[StaleRun]


class OhlcItem(_Frozen):
    """Строка и её основное нарушение OHLC."""

    timestamp_ms: int
    subtype: str


class OhlcAudit(_Frozen):
    """Консистентность OHLC по всем строкам с таймстемпом (в порядке файла)."""

    rows_checked: int
    rows_without_timestamp: int  # пропущены: нет таймстемпа для отчёта
    counts: dict[str, int]
    high_below_low: int
    negative_volume: int
    non_finite_price: int
    primary_count: int
    primary: list[OhlcItem]  # первые ``max_items``


class Outlier(_Frozen):
    """Помеченная лог-доходность."""

    timestamp_ms: int
    log_return: float | None
    z: float | None


class OutliersAudit(_Frozen):
    """Робастные флаги выбросов по лог-доходностям сетки (только флаги, ничего не удаляется)."""

    k: float
    returns_used: int
    median: float | None
    sigma: float | None
    count: int
    items: list[Outlier]  # первые ``max_items``


class TimestampItem(_Frozen):
    """Строка, идентифицированная по таймстемпу."""

    timestamp_ms: int


class ZeroVolumeAudit(_Frozen):
    """Строки сетки с нулевым объёмом."""

    count: int
    items: list[TimestampItem]


class RdValueAudit(_Frozen):
    """Описательные статистики ``rd_value`` на сетке."""

    count: int
    nan_count: int
    quantiles: dict[str, float | None]
    mean: float | None
    std: float | None
    corr_same_bar: float | None
    corr_next_bar: float | None
    autocorr: dict[str, float | None]
    nan_runs: int


class PeriodCoverage(_Frozen):
    """Покрытие внутри общего периода."""

    expected_minutes: int
    present_minutes: int
    coverage: float | None


class CoverageAudit(_Frozen):
    """Временной диапазон и покрытие одного инструмента."""

    first_ts: str | None
    last_ts: str | None
    expected_minutes: int
    present_minutes: int
    coverage: float | None
    in_common_period: PeriodCoverage | None


class FlatOhlcAudit(_Frozen):
    """Серии одинаковых (open, high, low, close) на подряд идущих минутах; справочно."""

    min_run: int
    count: int
    rows_in_runs: int
    longest: int


class LiquidityAudit(_Frozen):
    """Доля неликвидных минут одного инструмента (основа отбора юниверса)."""

    zero_volume_share: float | None
    flat_close_share: float | None
    flat_ohlc_share: float | None
    flat_series: FlatOhlcAudit


class RdDayAudit(_Frozen):
    """Поведение ``rd_value`` на сбросе 00:00 UTC и связь с доходностью с начала дня."""

    midnight_pairs: int
    midnight_abs_median: float | None
    intraday_pairs: int
    intraday_abs_median: float | None
    corr_day_return: float | None


class RdLeadAudit(_Frozen):
    """corr(d rd_t, r_{t+k}) (ключ — ``k``, полночные шаги замаскированы) и ACF доходностей."""

    corr: dict[str, float | None]
    return_autocorr: dict[str, float | None]


class ListingsAudit(_Frozen):
    """Календарь на уровне датасета: листинги, число символов по дням, пропущенные дни."""

    first_day: dict[str, str]
    last_day: dict[str, str]
    symbols_per_day: dict[str, int]
    days_with_data: int
    missing_days: list[str]
    missing_days_after_last_in_month: list[str]


class PooledRdLead(_Frozen):
    """:class:`RdLeadAudit`, объединённый по всем символам (суммы произведений, не среднее)."""

    pairs: dict[str, int]
    corr: dict[str, float | None]
    return_autocorr: dict[str, float | None]


class SymbolAudit(_Frozen):
    """Все проверки одного символа (исходная строка, без нормализации)."""

    rows: int
    grid_rows: int
    timestamps: TimestampsAudit
    duplicates: DuplicatesAudit
    gaps: GapsAudit
    stale_runs: StaleAudit
    ohlc: OhlcAudit
    outliers: OutliersAudit
    zero_volume: ZeroVolumeAudit
    rd_value: RdValueAudit
    coverage: CoverageAudit
    liquidity: LiquidityAudit
    rd_day: RdDayAudit
    rd_lead: RdLeadAudit


class CommonPeriod(_Frozen):
    """Пересечение временных диапазонов всех символов."""

    start: str
    end: str
    start_ms: int
    end_ms: int
    minutes: int


class SymbolVariantGroup(_Frozen):
    """Разные сырые символы, совпадающие после ``strip().upper()``."""

    normalized: str
    variants: list[str]


class SymbolsCheck(_Frozen):
    """Список символов, невалидные символы и варианты написания."""

    names: list[str]
    empty_symbol_rows: int
    empty_symbol_nat_rows: int
    variants: list[SymbolVariantGroup]


class LeakHorizon(_Frozen):
    """Согласованность колонки утечки с доходностью на одном горизонте."""

    horizon_min: int
    n: int
    agree: int
    agreement: float | None
    spearman: float | None


class SymbolSignalBarrier(_Frozen):
    """Статистики утечки по одному символу (на сетке)."""

    grid_rows: int
    nonzero_rows: int
    future: list[LeakHorizon]
    past: list[LeakHorizon]
    leak_risk: LeakRisk
    duplicates_differing_only_in_raw_only: int


class SignalBarrierAudit(_Frozen):
    """Единственное место, где анализируется колонка утечки."""

    present: bool
    dtype: str | None
    rows: int
    value_counts: dict[str, int]
    share_nonzero: float | None
    leak_margin: float
    leak_risk: LeakRisk
    future: list[LeakHorizon]
    past: list[LeakHorizon]
    duplicates_differing_only_in_raw_only: int
    per_symbol: dict[str, SymbolSignalBarrier]
    dropped_downstream: str


class DataAudit(_Frozen):
    """Результат аудита данных; сериализуется в ``audit.json``."""

    audit_version: Literal[1]
    created_at: str
    code_version: str
    params: AuditConfig
    inputs: Inputs
    schema_audit: SchemaAudit = Field(alias="schema")
    symbols: dict[str, SymbolAudit]
    symbol_check: SymbolsCheck
    common_period: CommonPeriod | None
    signal_barrier: SignalBarrierAudit
    listings: ListingsAudit
    rd_lead_pooled: PooledRdLead
    notes: list[str]

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


# --------------------------------------------------------------------------- вспомогательные


def _num(value: float | np.floating[Any] | None) -> float | None:
    """Конечный float с округлением до 10 значащих цифр, иначе ``None``."""
    if value is None:
        return None
    number = float(value)
    return float(f"{number:.{_SIG_DIGITS}g}") if math.isfinite(number) else None


def _ints(values: np.ndarray[Any, Any]) -> list[int]:
    return [int(v) for v in values.tolist()]


def _pearson(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float | None:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < _MIN_CORR_PAIRS:
        return None
    x, y = a[mask], b[mask]
    x = x - x.mean()
    y = y - y.mean()
    denom = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    if denom == 0.0:
        return None
    return _num(float((x * y).sum()) / denom)


def _utc_iso(created: dt.datetime) -> str:
    stamp = created.replace(tzinfo=dt.UTC) if created.tzinfo is None else created
    stamp = stamp.astimezone(dt.UTC)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}Z"


def _normalize(symbol: str) -> str:
    return symbol.strip().upper()


# --------------------------------------------------------------------------- рабочие данные


@dataclass(frozen=True, eq=False)
class _Symbol:
    """Строки одного символа (в порядке файла) и каноничная сетка."""

    name: str
    rows: pd.DataFrame  # колонки: ts (int64), ts_nat, числовые колонки, [leak]
    grid: pd.DataFrame  # уникальные, кратные минуте, отсортированы по ts


def _timestamp_ms(frame: pd.DataFrame) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    series = frame["timestamp"]
    nat = series.isna().to_numpy(dtype=bool)
    if nat.all():
        return np.zeros(len(series), dtype=np.int64), nat
    ms = series.dt.as_unit("ms").astype("int64").to_numpy(dtype=np.int64)
    return np.where(nat, 0, ms), nat


def _working_frame(frame: pd.DataFrame, notes: list[str]) -> tuple[pd.DataFrame, pd.Series[str]]:
    """Типизированная копия: ts/ts_nat/symbol + числовые (+ leak); недостающие колонки -> NaN."""
    size = len(frame)
    if "timestamp" in frame.columns:
        ts, nat = _timestamp_ms(frame)
    else:
        ts, nat = np.zeros(size, dtype=np.int64), np.ones(size, dtype=bool)
        notes.append("column timestamp missing: all rows treated as having no timestamp")
    if "symbol" in frame.columns:
        symbols = frame["symbol"].astype("object").where(frame["symbol"].notna(), "")
    else:
        symbols = pd.Series([""] * size, dtype="object")
        notes.append("column symbol missing: all rows treated as having an empty symbol")
    data: dict[str, Any] = {"ts": ts, "ts_nat": nat}
    for col in VALUE_COLUMNS:
        if col in frame.columns:
            data[col] = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)
        else:
            data[col] = np.full(size, np.nan)
            notes.append(f"column {col} missing: checks depending on it see all-NaN values")
    if LEAK_COLUMN in frame.columns:
        data["leak"] = pd.to_numeric(frame[LEAK_COLUMN], errors="coerce").to_numpy(dtype=np.float64)
    return pd.DataFrame(data), symbols


def _split_symbols(work: pd.DataFrame, symbols: pd.Series[str]) -> list[_Symbol]:
    usable = (symbols.str.strip() != "").to_numpy()
    clean = work[usable].reset_index(drop=True)
    codes, uniques = pd.factorize(symbols[usable].to_numpy(dtype=object))
    order = np.argsort(codes, kind="stable")  # stable: порядок файла внутри каждого символа
    bounds = np.concatenate(([0], np.cumsum(np.bincount(codes, minlength=len(uniques)))))
    result: list[_Symbol] = []
    for code in sorted(range(len(uniques)), key=lambda c: uniques[c]):
        rows = clean.iloc[order[bounds[code] : bounds[code + 1]]].reset_index(drop=True)
        valid = rows[~rows["ts_nat"]]
        aligned = valid[valid["ts"] % MINUTE_MS == 0]
        grid = (
            aligned.drop_duplicates("ts", keep="first")
            .sort_values("ts", kind="stable")
            .reset_index(drop=True)
        )
        result.append(_Symbol(name=str(uniques[code]), rows=rows, grid=grid))
    return result


# --------------------------------------------------------------------------- проверки


def _timestamps(rows: pd.DataFrame, limit: int) -> TimestampsAudit:
    valid = rows[~rows["ts_nat"]]
    ts = valid["ts"].to_numpy(dtype=np.int64)
    offset = ts % MINUTE_MS
    bad = offset != 0
    misaligned = [
        Misaligned(timestamp_ms=t, offset_ms=o)
        for t, o in zip(_ints(ts[bad][:limit]), _ints(offset[bad][:limit]), strict=True)
    ]
    return TimestampsAudit(
        rows=len(rows),
        nat_rows=int(rows["ts_nat"].sum()),
        misaligned_count=int(bad.sum()),
        misaligned=misaligned,
        non_monotonic_steps=int((np.diff(ts) < 0).sum()),
        timezone="epoch-ms UTC",
    )


def _duplicates(rows: pd.DataFrame, limit: int) -> tuple[DuplicatesAudit, int]:
    """Группы дубликатов и число групп полных дубликатов, расходящихся лишь в raw-only."""
    valid = rows[~rows["ts_nat"]]
    dup = valid[valid.duplicated("ts", keep=False)]
    if dup.empty:
        empty = DuplicatesAudit(
            full_count=0,
            conflicting_count=0,
            full=[],
            conflicting=[],
            extra_rows_full=0,
            rows_in_conflicting=0,
        )
        return empty, 0
    copies = dup.groupby("ts").size()
    distinct = dup.drop_duplicates(subset=["ts", *VALUE_COLUMNS]).groupby("ts").size()
    distinct = distinct.reindex(copies.index)
    is_full = (distinct == 1).to_numpy()
    only_raw_only = 0
    if "leak" in dup.columns:
        with_leak = dup.drop_duplicates(subset=["ts", *VALUE_COLUMNS, "leak"]).groupby("ts").size()
        only_raw_only = int((is_full & (with_leak.reindex(copies.index) > 1).to_numpy()).sum())
    stamps = _ints(copies.index.to_numpy(dtype=np.int64))
    counts = _ints(copies.to_numpy())
    groups = [DuplicateGroup(timestamp_ms=t, copies=c) for t, c in zip(stamps, counts, strict=True)]
    full = [g for g, flag in zip(groups, is_full, strict=True) if flag]
    conflicting = [g for g, flag in zip(groups, is_full, strict=True) if not flag]
    return (
        DuplicatesAudit(
            full_count=len(full),
            conflicting_count=len(conflicting),
            full=full[:limit],
            conflicting=conflicting[:limit],
            extra_rows_full=sum(g.copies - 1 for g in full),
            rows_in_conflicting=sum(g.copies for g in conflicting),
        ),
        only_raw_only,
    )


def _gaps(ts: np.ndarray[Any, Any], limit: int) -> GapsAudit:
    steps = np.diff(ts)
    idx = np.flatnonzero(steps > MINUTE_MS)
    missing = steps[idx] // MINUTE_MS - 1
    items = [
        Gap(timestamp_ms=t, missing_minutes=m)
        for t, m in zip(_ints(ts[idx] + MINUTE_MS), _ints(missing), strict=True)
    ]
    total = len(items)
    if missing.size:
        duration = DurationStats(
            min=_num(float(missing.min())),
            median=_num(float(np.median(missing))),
            p90=_num(float(np.quantile(missing, _P90))),
            max=_num(float(missing.max())),
        )
    else:
        duration = DurationStats(min=None, median=None, p90=None, max=None)
    return GapsAudit(
        count=total,
        total_missing_minutes=int(missing.sum()),
        duration=duration,
        items=items[:limit],
    )


def _stale(grid: pd.DataFrame, min_run: int, limit: int) -> StaleAudit:
    ts = grid["ts"].to_numpy(dtype=np.int64)
    if ts.size == 0:
        return StaleAudit(min_run=min_run, count=0, rows_in_runs=0, items=[])
    values = grid[list(VALUE_COLUMNS)].to_numpy(dtype=np.float64)
    # NaN != NaN, поэтому любой NaN разрывает серию
    same = (values[1:] == values[:-1]).all(axis=1) & (np.diff(ts) == MINUTE_MS)
    starts = np.concatenate(([True], ~same))
    run_id = np.cumsum(starts) - 1
    lengths = np.bincount(run_id)
    first = np.flatnonzero(starts)
    keep = lengths >= min_run
    items = [
        StaleRun(timestamp_ms=t, length=n)
        for t, n in zip(_ints(ts[first[keep]]), _ints(lengths[keep]), strict=True)
    ]
    return StaleAudit(
        min_run=min_run,
        count=len(items),
        rows_in_runs=sum(i.length for i in items),
        items=items[:limit],
    )


def _ohlc(rows: pd.DataFrame, limit: int) -> OhlcAudit:
    valid = rows[~rows["ts_nat"]]
    ts = valid["ts"].to_numpy(dtype=np.int64)
    o, h, low, c = (valid[col].to_numpy(dtype=np.float64) for col in PRICE_COLUMNS)
    volume = valid["volume"].to_numpy(dtype=np.float64)
    # Сравнения с NaN дают False, а fmax/fmin игнорируют NaN-операнд
    non_positive = (o <= 0) | (h <= 0) | (low <= 0) | (c <= 0)
    high_below = h < np.fmax(o, c)
    low_above = low > np.fmin(o, c)
    code = np.select([non_positive, high_below, low_above], [1, 2, 3], default=0)
    flagged = np.flatnonzero(code)
    shown = flagged[:limit]
    primary = [
        OhlcItem(timestamp_ms=t, subtype=OHLC_SUBTYPES[k - 1])
        for t, k in zip(_ints(ts[shown]), _ints(code[shown]), strict=True)
    ]
    finite = np.isfinite(o) & np.isfinite(h) & np.isfinite(low) & np.isfinite(c)
    return OhlcAudit(
        rows_checked=len(valid),
        rows_without_timestamp=len(rows) - len(valid),
        counts={name: int((code == i + 1).sum()) for i, name in enumerate(OHLC_SUBTYPES)},
        high_below_low=int((h < low).sum()),
        negative_volume=int((volume < 0).sum()),
        non_finite_price=int((~finite).sum()),
        primary_count=int(flagged.size),
        primary=primary,
    )


def log_returns(ts: np.ndarray[Any, Any], close: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Лог-доходности между соседними минутами, выровненные на более позднюю строку.

    Длина результата равна длине сетки; там, где доходность не определена (первая строка, gap,
    некорректный close), стоит NaN.
    """
    ret = np.full(ts.size, np.nan)
    if ts.size < 2:  # noqa: PLR2004
        return ret
    good = np.isfinite(close) & (close > 0)
    ok = (np.diff(ts) == MINUTE_MS) & good[1:] & good[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[1:][ok] = np.log(close[1:][ok] / close[:-1][ok])
    return ret


def _outliers(
    ts: np.ndarray[Any, Any], ret: np.ndarray[Any, Any], k: float, limit: int
) -> OutliersAudit:
    mask = np.isfinite(ret)
    used = ret[mask]
    if used.size == 0:
        return OutliersAudit(k=k, returns_used=0, median=None, sigma=None, count=0, items=[])
    med = float(np.median(used))
    sigma = _MAD_TO_SIGMA * float(np.median(np.abs(used - med)))
    items: list[Outlier] = []
    count = 0
    if sigma > 0 and math.isfinite(sigma):
        z = (used - med) / sigma
        hit = np.abs(used - med) > k * sigma
        count = int(hit.sum())
        stamps, returns, scores = ts[mask][hit][:limit], used[hit][:limit], z[hit][:limit]
        items = [
            Outlier(timestamp_ms=t, log_return=_num(r), z=_num(zz))
            for t, r, zz in zip(_ints(stamps), returns.tolist(), scores.tolist(), strict=True)
        ]
    return OutliersAudit(
        k=k,
        returns_used=int(used.size),
        median=_num(med),
        sigma=_num(sigma),
        count=count,
        items=items,
    )


def _nan_runs(values: np.ndarray[Any, Any]) -> int:
    bad = ~np.isfinite(values)
    if not bad.size:
        return 0
    return int((bad & ~np.concatenate(([False], bad[:-1]))).sum())


def _lag_pairs(ts: np.ndarray[Any, Any], lag: int) -> tuple[slice, slice, np.ndarray[Any, Any]]:
    head, tail = slice(0, ts.size - lag), slice(lag, ts.size)
    return head, tail, (ts[tail] - ts[head]) == lag * MINUTE_MS


def _rd_value(
    grid: pd.DataFrame, ts: np.ndarray[Any, Any], ret: np.ndarray[Any, Any]
) -> RdValueAudit:
    rd = grid["rd_value"].to_numpy(dtype=np.float64)
    finite = rd[np.isfinite(rd)]
    quantiles: dict[str, float | None] = {}
    for q in _QUANTILES:
        quantiles[str(q)] = _num(float(np.quantile(finite, q / 100))) if finite.size else None
    autocorr: dict[str, float | None] = {}
    for lag in _AUTOCORR_LAGS:
        if ts.size <= lag:
            autocorr[str(lag)] = None
            continue
        head, tail, contiguous = _lag_pairs(ts, lag)
        autocorr[str(lag)] = _pearson(rd[head][contiguous], rd[tail][contiguous])
    next_ret = np.concatenate((ret[1:], [np.nan]))
    return RdValueAudit(
        count=int(rd.size),
        nan_count=int(rd.size - finite.size),
        quantiles=quantiles,
        mean=_num(float(finite.mean())) if finite.size else None,
        std=_num(float(finite.std(ddof=1))) if finite.size > 1 else None,
        corr_same_bar=_pearson(rd, ret),
        corr_next_bar=_pearson(rd, next_ret),
        autocorr=autocorr,
        nan_runs=_nan_runs(rd),
    )


def _coverage(ts: np.ndarray[Any, Any]) -> CoverageAudit:
    if ts.size == 0:
        return CoverageAudit(
            first_ts=None,
            last_ts=None,
            expected_minutes=0,
            present_minutes=0,
            coverage=None,
            in_common_period=None,
        )
    first, last = int(ts[0]), int(ts[-1])
    expected = (last - first) // MINUTE_MS + 1
    return CoverageAudit(
        first_ts=iso_utc_ms(first),
        last_ts=iso_utc_ms(last),
        expected_minutes=expected,
        present_minutes=int(ts.size),
        coverage=_num(ts.size / expected),
        in_common_period=None,
    )


def _common_period(grids: dict[str, np.ndarray[Any, Any]]) -> tuple[int, int] | None:
    if not grids or any(ts.size == 0 for ts in grids.values()):
        return None
    start = max(int(ts[0]) for ts in grids.values())
    end = min(int(ts[-1]) for ts in grids.values())
    return (start, end) if start <= end else None


def _in_period(ts: np.ndarray[Any, Any], start: int, end: int) -> PeriodCoverage:
    expected = (end - start) // MINUTE_MS + 1
    present = int(((ts >= start) & (ts <= end)).sum())
    return PeriodCoverage(
        expected_minutes=expected, present_minutes=present, coverage=_num(present / expected)
    )


# --------------------------------------------------------------------------- утечки


def _lookup(ts: np.ndarray[Any, Any], target: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Позиции таймстемпов ``target`` в отсортированном уникальном ``ts``; -1, если не найдено."""
    pos = np.searchsorted(ts, target)
    inside = pos < ts.size
    safe = np.where(inside, pos, 0)
    found = inside & (ts[safe] == target) if ts.size else np.zeros(target.shape, dtype=bool)
    return np.where(found, safe, -1)


def _horizon_returns(
    ts: np.ndarray[Any, Any], close: np.ndarray[Any, Any], horizon: int, *, future: bool
) -> np.ndarray[Any, Any]:
    """Доходность на горизонте ``horizon`` минут ПО ТАЙМСТЕМПУ; NaN, если край отсутствует."""
    shift = horizon * MINUTE_MS
    pos = _lookup(ts, ts + shift if future else ts - shift)
    ok = pos >= 0
    other = close[np.where(ok, pos, 0)]
    good = ok & np.isfinite(close) & (close > 0) & np.isfinite(other) & (other > 0)
    out = np.full(ts.size, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        if future:
            out[good] = np.log(other[good] / close[good])
        else:
            out[good] = np.log(close[good] / other[good])
    return out


def _leak_horizon(
    horizon: int, leak: np.ndarray[Any, Any], ret: np.ndarray[Any, Any]
) -> tuple[LeakHorizon, int, int]:
    have = np.isfinite(ret) & np.isfinite(leak)
    nonzero = have & (leak != 0)
    n = int(nonzero.sum())
    agree = int((np.sign(leak[nonzero]) == np.sign(ret[nonzero])).sum())
    spearman: float | None = None
    if int(have.sum()) >= _MIN_CORR_PAIRS and np.ptp(leak[have]) > 0 and np.ptp(ret[have]) > 0:
        corr = pd.Series(leak[have]).corr(pd.Series(ret[have]), method="spearman")
        spearman = _num(float(corr))
    return (
        LeakHorizon(
            horizon_min=horizon,
            n=n,
            agree=agree,
            agreement=_num(agree / n) if n else None,
            spearman=spearman,
        ),
        n,
        agree,
    )


def _leak_risk(
    future: Sequence[LeakHorizon], past: Sequence[LeakHorizon], margin: float
) -> LeakRisk:
    fut = [h.agreement for h in future if h.agreement is not None]
    pst = [h.agreement for h in past if h.agreement is not None]
    if not fut or not pst:
        return "LOW"
    return "HIGH" if max(fut) - max(pst) > margin else "LOW"


def _pooled(horizons: Sequence[int], parts: Sequence[list[tuple[int, int]]]) -> list[LeakHorizon]:
    pooled: list[LeakHorizon] = []
    for i, h in enumerate(horizons):
        n = sum(p[i][0] for p in parts)
        agree = sum(p[i][1] for p in parts)
        pooled.append(
            LeakHorizon(
                horizon_min=h,
                n=n,
                agree=agree,
                agreement=_num(agree / n) if n else None,
                spearman=None,
            )
        )
    return pooled


def _value_label(key: object) -> str:
    number = float(key)  # type: ignore[arg-type]
    if math.isnan(number):
        return "nan"
    return str(int(number)) if number.is_integer() else repr(number)


def _value_counts(column: pd.Series[Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    for key, count in column.value_counts(dropna=False).items():
        label = _value_label(key)
        result[label] = result.get(label, 0) + int(count)
    return dict(sorted(result.items()))


def _signal_barrier(
    frame: pd.DataFrame,
    symbols: Sequence[_Symbol],
    dup_counts: dict[str, int],
    config: AuditConfig,
) -> SignalBarrierAudit:
    note = f"column {LEAK_COLUMN} is dropped downstream (RAW_ONLY_COLUMNS)"
    if LEAK_COLUMN not in frame.columns:
        return SignalBarrierAudit(
            present=False,
            dtype=None,
            rows=0,
            value_counts={},
            share_nonzero=None,
            leak_margin=config.leak_margin,
            leak_risk="ABSENT",
            future=[],
            past=[],
            duplicates_differing_only_in_raw_only=0,
            per_symbol={},
            dropped_downstream=note,
        )
    column = pd.to_numeric(frame[LEAK_COLUMN], errors="coerce")
    values = column.to_numpy(dtype=np.float64)
    nonzero_total = int((np.isfinite(values) & (values != 0)).sum())
    horizons = config.leak_horizons
    per_symbol: dict[str, SymbolSignalBarrier] = {}
    fut_parts: list[list[tuple[int, int]]] = []
    past_parts: list[list[tuple[int, int]]] = []
    for sym in symbols:
        ts = sym.grid["ts"].to_numpy(dtype=np.int64)
        close = sym.grid["close"].to_numpy(dtype=np.float64)
        leak = sym.grid["leak"].to_numpy(dtype=np.float64)
        sides: dict[bool, list[LeakHorizon]] = {True: [], False: []}
        parts: dict[bool, list[tuple[int, int]]] = {True: [], False: []}
        for future in (True, False):
            for h in horizons:
                ret = _horizon_returns(ts, close, h, future=future)
                item, n, agree = _leak_horizon(h, leak, ret)
                sides[future].append(item)
                parts[future].append((n, agree))
        fut_parts.append(parts[True])
        past_parts.append(parts[False])
        per_symbol[sym.name] = SymbolSignalBarrier(
            grid_rows=int(ts.size),
            nonzero_rows=int((np.isfinite(leak) & (leak != 0)).sum()),
            future=sides[True],
            past=sides[False],
            leak_risk=_leak_risk(sides[True], sides[False], config.leak_margin),
            duplicates_differing_only_in_raw_only=dup_counts.get(sym.name, 0),
        )
    future_all = _pooled(horizons, fut_parts)
    past_all = _pooled(horizons, past_parts)
    return SignalBarrierAudit(
        present=True,
        dtype=str(frame[LEAK_COLUMN].dtype),
        rows=int(values.size),
        value_counts=_value_counts(column),
        share_nonzero=_num(nonzero_total / values.size) if values.size else None,
        leak_margin=config.leak_margin,
        leak_risk=_leak_risk(future_all, past_all, config.leak_margin),
        future=future_all,
        past=past_all,
        duplicates_differing_only_in_raw_only=sum(dup_counts.values()),
        per_symbol=per_symbol,
        dropped_downstream=note,
    )


# --------------------------------------------------------------------------- оркестрация


def symbol_grids(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Каноничные сетки по символам из сырого фрейма (колонки ``ts`` + числовые)."""
    work, symbols = _working_frame(frame, [])
    return {s.name: s.grid for s in _split_symbols(work, symbols)}


def _symbols_check(work: pd.DataFrame, symbols: pd.Series[str]) -> SymbolsCheck:
    empty = (symbols.str.strip() == "").to_numpy()
    names = sorted(set(symbols[~empty].tolist()))
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(_normalize(name), []).append(name)
    variants = [
        SymbolVariantGroup(normalized=norm, variants=members)
        for norm, members in sorted(groups.items())
        if len(members) > 1
    ]
    return SymbolsCheck(
        names=names,
        empty_symbol_rows=int(empty.sum()),
        empty_symbol_nat_rows=int((empty & work["ts_nat"].to_numpy()).sum()),
        variants=variants,
    )


def _flat_ohlc(grid: pd.DataFrame, ts: np.ndarray[Any, Any], min_run: int) -> FlatOhlcAudit:
    if ts.size == 0:
        return FlatOhlcAudit(min_run=min_run, count=0, rows_in_runs=0, longest=0)
    values = grid[list(PRICE_COLUMNS)].to_numpy(dtype=np.float64)
    same = (values[1:] == values[:-1]).all(axis=1) & (np.diff(ts) == MINUTE_MS)
    starts = np.concatenate(([True], ~same))
    lengths = np.bincount(np.cumsum(starts) - 1)
    long_runs = lengths[lengths >= min_run]
    return FlatOhlcAudit(
        min_run=min_run,
        count=int(long_runs.size),
        rows_in_runs=int(long_runs.sum()),
        longest=int(long_runs.max()) if long_runs.size else 0,
    )


def _share(part: int, total: int) -> float | None:
    return _num(part / total) if total else None


def _liquidity(grid: pd.DataFrame, ts: np.ndarray[Any, Any], min_run: int) -> LiquidityAudit:
    prices = grid[list(PRICE_COLUMNS)].to_numpy(dtype=np.float64)
    close = prices[:, 3]
    contiguous = np.diff(ts) == MINUTE_MS
    flat_close = int(((close[1:] == close[:-1]) & contiguous).sum()) if ts.size else 0
    flat_bar = (prices == prices[:, [0]]).all(axis=1) if ts.size else np.zeros(0, dtype=bool)
    return LiquidityAudit(
        zero_volume_share=_share(int((grid["volume"].to_numpy() == 0).sum()), int(ts.size)),
        flat_close_share=_share(flat_close, int(contiguous.sum())),
        flat_ohlc_share=_share(int(flat_bar.sum()), int(ts.size)),
        flat_series=_flat_ohlc(grid, ts, min_run),
    )


def _rd_day(grid: pd.DataFrame, ts: np.ndarray[Any, Any]) -> RdDayAudit:
    rd = grid["rd_value"].to_numpy(dtype=np.float64)
    close = grid["close"].to_numpy(dtype=np.float64)
    if ts.size < 2:  # noqa: PLR2004
        return RdDayAudit(
            midnight_pairs=0,
            midnight_abs_median=None,
            intraday_pairs=0,
            intraday_abs_median=None,
            corr_day_return=None,
        )
    step = np.abs(rd[1:] - rd[:-1])
    ok = (np.diff(ts) == MINUTE_MS) & np.isfinite(step)
    midnight = ok & (ts[1:] % DAY_MS == 0)
    intraday = ok & (ts[1:] % DAY_MS != 0)
    days = ts // DAY_MS
    _, first, inverse = np.unique(days, return_index=True, return_inverse=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        day_return = np.log(close / close[first][inverse.reshape(-1)])
    return RdDayAudit(
        midnight_pairs=int(midnight.sum()),
        midnight_abs_median=_num(float(np.median(step[midnight]))) if midnight.any() else None,
        intraday_pairs=int(intraday.sum()),
        intraday_abs_median=_num(float(np.median(step[intraday]))) if intraday.any() else None,
        corr_day_return=_pearson(rd, day_return),
    )


def _shifted(
    ts: np.ndarray[Any, Any], x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], offset: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Пары ``(x_i, y_{i+offset})``, чьи таймстемпы различаются ровно на ``offset`` минут."""
    size = ts.size
    lo, hi = max(0, -offset), size - max(0, offset)
    if hi <= lo:
        empty = np.zeros(0)
        return empty, empty
    i = np.arange(lo, hi)
    ok = (ts[i + offset] - ts[i]) == offset * MINUTE_MS
    a, b = x[i][ok], y[i + offset][ok]
    both = np.isfinite(a) & np.isfinite(b)
    return a[both], b[both]


def _lead_stats(
    ts: np.ndarray[Any, Any], rd: np.ndarray[Any, Any], ret: np.ndarray[Any, Any]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Достаточные статистики (n, sx, sy, sxx, syy, sxy) по смещениям lead и лагам доходностей.

    ``d rd_t`` — минутный шаг ``rd_value``, замаскированный на сбросе 00:00 UTC.
    """
    d_rd = np.full(ts.size, np.nan)
    if ts.size > 1:
        step = rd[1:] - rd[:-1]
        good = (np.diff(ts) == MINUTE_MS) & (ts[1:] % DAY_MS != 0)
        d_rd[1:][good] = step[good]

    def stats(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.array(
            [a.size, a.sum(), b.sum(), (a * a).sum(), (b * b).sum(), (a * b).sum()],
            dtype=np.float64,
        )

    lead = np.stack([stats(*_shifted(ts, d_rd, ret, k)) for k in RD_LEAD_OFFSETS])
    auto = np.stack([stats(*_shifted(ts, ret, ret, k)) for k in RETURN_AUTOCORR_LAGS])
    return lead, auto


def _corr_from_stats(row: np.ndarray[Any, Any]) -> float | None:
    n, sx, sy, sxx, syy, sxy = (float(v) for v in row)
    if n < _MIN_CORR_PAIRS:
        return None
    cov = sxy - sx * sy / n
    var = (sxx - sx * sx / n) * (syy - sy * sy / n)
    if var <= 0.0:
        return None
    return _num(cov / math.sqrt(var))


def _rd_lead(lead: np.ndarray[Any, Any], auto: np.ndarray[Any, Any]) -> RdLeadAudit:
    return RdLeadAudit(
        corr={str(k): _corr_from_stats(r) for k, r in zip(RD_LEAD_OFFSETS, lead, strict=True)},
        return_autocorr={
            str(k): _corr_from_stats(r) for k, r in zip(RETURN_AUTOCORR_LAGS, auto, strict=True)
        },
    )


def _day_label(day: int) -> str:
    return str(np.datetime64(day, "D"))


def _listings(grids: dict[str, np.ndarray[Any, Any]]) -> ListingsAudit:
    per_symbol: dict[str, np.ndarray[Any, Any]] = {
        n: np.unique(ts // DAY_MS) for n, ts in grids.items() if ts.size
    }
    counts: dict[int, int] = {}
    for days in per_symbol.values():
        for day in days.tolist():
            counts[int(day)] = counts.get(int(day), 0) + 1
    missing: list[str] = []
    after: list[str] = []
    if counts:
        first, last = min(counts), max(counts)
        missing = [_day_label(d) for d in range(first, last + 1) if d not in counts]
        month = np.datetime64(last, "D").astype("datetime64[M]")
        month_end = int((month + np.timedelta64(1, "M")).astype("datetime64[D]").astype(np.int64))
        after = [_day_label(d) for d in range(last + 1, month_end)]
    return ListingsAudit(
        first_day={n: _day_label(int(d[0])) for n, d in per_symbol.items()},
        last_day={n: _day_label(int(d[-1])) for n, d in per_symbol.items()},
        symbols_per_day={_day_label(d): counts[d] for d in sorted(counts)},
        days_with_data=len(counts),
        missing_days=missing,
        missing_days_after_last_in_month=after,
    )


def _audit_symbol(
    sym: _Symbol, config: AuditConfig
) -> tuple[
    SymbolAudit, np.ndarray[Any, Any], int, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
]:
    ts = sym.grid["ts"].to_numpy(dtype=np.int64)
    ret = log_returns(ts, sym.grid["close"].to_numpy(dtype=np.float64))
    lead, auto = _lead_stats(ts, sym.grid["rd_value"].to_numpy(dtype=np.float64), ret)
    limit = config.max_items
    duplicates, only_raw_only = _duplicates(sym.rows, limit)
    zero = sym.grid["volume"].to_numpy(dtype=np.float64) == 0
    audit = SymbolAudit(
        rows=len(sym.rows),
        grid_rows=int(ts.size),
        timestamps=_timestamps(sym.rows, limit),
        duplicates=duplicates,
        gaps=_gaps(ts, limit),
        stale_runs=_stale(sym.grid, config.stale_min_run, limit),
        ohlc=_ohlc(sym.rows, limit),
        outliers=_outliers(ts, ret, config.outlier_k, limit),
        zero_volume=ZeroVolumeAudit(
            count=int(zero.sum()),
            items=[TimestampItem(timestamp_ms=t) for t in _ints(ts[zero][:limit])],
        ),
        rd_value=_rd_value(sym.grid, ts, ret),
        coverage=_coverage(ts),
        liquidity=_liquidity(sym.grid, ts, config.flat_min_run),
        rd_day=_rd_day(sym.grid, ts),
        rd_lead=_rd_lead(lead, auto),
    )
    return audit, ts, only_raw_only, (lead, auto)


def _input_files(paths: Sequence[Path]) -> list[tuple[int, str]]:
    return [file_digest(p) for p in paths]


def run_audit_with_frame(
    raw_dir: Path,
    *,
    config: AuditConfig | None = None,
    manifest_path: Path | None = None,
    created_at: dt.datetime | None = None,
    code_version: str | None = None,
) -> tuple[DataAudit, pd.DataFrame]:
    """Провести аудит ``raw_dir`` и дополнительно вернуть загруженный сырой фрейм (для графиков)."""
    cfg = config if config is not None else AuditConfig()
    verified = False
    if manifest_path is not None:
        if not manifest_path.is_file():
            msg = f"dataset manifest not found: {manifest_path}"
            raise DataValidationError(msg)
        verify_raw_unchanged(manifest_path, raw_dir)
        verified = True
    paths = list_raw_files(raw_dir)
    before = _input_files(paths)
    dataset = load_raw(raw_dir)
    if _input_files(paths) != before:
        msg = "raw files changed while auditing"
        raise RawDataChangedError(msg)

    notes: list[str] = []
    frame = dataset.frame
    work, symbols = _working_frame(frame, notes)
    syms = _split_symbols(work, symbols)

    audits: dict[str, SymbolAudit] = {}
    grids: dict[str, np.ndarray[Any, Any]] = {}
    dup_counts: dict[str, int] = {}
    lead_sum = np.zeros((len(RD_LEAD_OFFSETS), _LEAD_FIELDS))
    auto_sum = np.zeros((len(RETURN_AUTOCORR_LAGS), _LEAD_FIELDS))
    for sym in syms:
        audits[sym.name], grids[sym.name], dup_counts[sym.name], (lead, auto) = _audit_symbol(
            sym, cfg
        )
        lead_sum += lead
        auto_sum += auto
    pooled = _rd_lead(lead_sum, auto_sum)

    period = _common_period(grids)
    common: CommonPeriod | None = None
    if period is not None:
        start, end = period
        common = CommonPeriod(
            start=iso_utc_ms(start),
            end=iso_utc_ms(end),
            start_ms=start,
            end_ms=end,
            minutes=(end - start) // MINUTE_MS + 1,
        )
        for name, audit in audits.items():
            cov = audit.coverage.model_copy(
                update={"in_common_period": _in_period(grids[name], start, end)}
            )
            audits[name] = audit.model_copy(update={"coverage": cov})

    diff = dataset.schema_diff
    stamp = created_at if created_at is not None else dt.datetime.now(dt.UTC)
    result = DataAudit(
        audit_version=1,
        created_at=_utc_iso(stamp),
        code_version=git_sha() if code_version is None else code_version,
        params=cfg,
        inputs=Inputs(
            raw_dir=str(raw_dir),
            files=[
                FileInfo(name=relative_name(p, raw_dir), size_bytes=size, sha256=sha)
                for p, (size, sha) in zip(paths, before, strict=True)
            ],
            manifest_path=None if manifest_path is None else str(manifest_path),
            manifest_verified=verified,
        ),
        schema_audit=SchemaAudit(
            critical=diff.critical,
            messages=list(diff.messages),
            diff=diff,
            files=[
                FileSchema(name=f.name, rows=f.rows, columns=list(f.columns), dtypes=dict(f.dtypes))
                for f in dataset.files
            ],
            raw_only_columns=sorted(c for c in RAW_COLUMNS if c in RAW_ONLY_COLUMNS),
        ),
        symbols=dict(sorted(audits.items())),
        symbol_check=_symbols_check(work, symbols),
        common_period=common,
        signal_barrier=_signal_barrier(frame, syms, dup_counts, cfg),
        listings=_listings(grids),
        rd_lead_pooled=PooledRdLead(
            pairs={str(k): int(r[0]) for k, r in zip(RD_LEAD_OFFSETS, lead_sum, strict=True)},
            corr=pooled.corr,
            return_autocorr=pooled.return_autocorr,
        ),
        notes=notes,
    )
    return result, frame


def run_audit(
    raw_dir: Path,
    *,
    config: AuditConfig | None = None,
    manifest_path: Path | None = None,
    created_at: dt.datetime | None = None,
    code_version: str | None = None,
) -> DataAudit:
    """Провести аудит сырых CSV-файлов в ``raw_dir``; ничего не записывается и не изменяется.

    При критическом diff схемы аудит всё равно строится (проверки отсутствующих колонок видят NaN,
    в ``notes`` добавляется пометка); дальнейшее решение принимает вызывающий код.
    """
    audit, _ = run_audit_with_frame(
        raw_dir,
        config=config,
        manifest_path=manifest_path,
        created_at=created_at,
        code_version=code_version,
    )
    return audit


# --------------------------------------------------------------------------- вывод


def _clean(node: Any) -> Any:  # noqa: ANN401  # рекурсивное дерево JSON
    if isinstance(node, dict):
        return {k: _clean(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_clean(v) for v in node]
    if isinstance(node, float):
        return _num(node)
    return node


_INDENT: Final = "  "


def _scalar(node: object) -> bool:
    return not isinstance(node, dict | list)


def _dump(node: Any, level: int) -> str:  # noqa: ANN401  # рекурсивное дерево JSON
    """JSON с сортировкой ключей и отступом 2 пробела; плоские словари и списки — в одну строку."""
    dump = json.dumps
    if isinstance(node, dict):
        if all(_scalar(v) for v in node.values()):
            return dump(node, sort_keys=True, ensure_ascii=False, allow_nan=False)
        pad = _INDENT * (level + 1)
        body = ",\n".join(
            f"{pad}{dump(k, ensure_ascii=False)}: {_dump(node[k], level + 1)}" for k in sorted(node)
        )
        return f"{{\n{body}\n{_INDENT * level}}}"
    if isinstance(node, list):
        if all(_scalar(v) for v in node):
            return dump(node, ensure_ascii=False, allow_nan=False)
        pad = _INDENT * (level + 1)
        body = ",\n".join(f"{pad}{_dump(v, level + 1)}" for v in node)
        return f"[\n{body}\n{_INDENT * level}]"
    return dump(node, ensure_ascii=False, allow_nan=False)


def audit_json(audit: DataAudit) -> str:
    """Каноничный JSON: сортировка ключей, NaN/inf как null, float до 10 значащих цифр.

    Плоские объекты (элементы списков вроде ``{"timestamp_ms": ...}``) пишутся в одну строку,
    чтобы ``audit.json`` на реальных данных оставался компактным.
    """
    data = _clean(audit.model_dump(mode="json", by_alias=True))
    return _dump(data, 0) + "\n"


def atomic_write_text(path: Path, text: str) -> None:
    """Записать ``text`` в ``path`` через временный файл в том же каталоге и ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        Path(tmp_name).chmod(_OUTPUT_MODE)
        Path(tmp_name).replace(path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def write_audit_json(audit: DataAudit, out: Path, *, raw_dir: Path) -> None:
    """Атомарно записать ``audit.json``; запрещает пути внутри ``raw_dir``."""
    ensure_not_in_raw(out, raw_dir)
    atomic_write_text(out, audit_json(audit))


def defects_view(audit: DataAudit) -> list[dict[str, Any]]:
    """Развернуть аудит в формат каталога дефектов с такой же сортировкой."""
    found: list[dict[str, Any]] = []

    def add(kind: str, symbol: str, ts: int, details: dict[str, Any]) -> None:
        found.append({"kind": kind, "symbol": symbol, "timestamp_ms": ts, "details": details})

    for symbol, sym in audit.symbols.items():
        for gap in sym.gaps.items:
            add("gap", symbol, gap.timestamp_ms, {"missing_minutes": gap.missing_minutes})
        for run in sym.stale_runs.items:
            add("stale_run", symbol, run.timestamp_ms, {"length": run.length})
        for mis in sym.timestamps.misaligned:
            add("misaligned_timestamp", symbol, mis.timestamp_ms, {"offset_ms": mis.offset_ms})
        for group in sym.duplicates.full:
            add("full_duplicate", symbol, group.timestamp_ms, {})
        for group in sym.duplicates.conflicting:
            add("conflicting_duplicate", symbol, group.timestamp_ms, {})
        for item in sym.ohlc.primary:
            add("ohlc_violation", symbol, item.timestamp_ms, {"subtype": item.subtype})
        for zero in sym.zero_volume.items:
            add("zero_volume", symbol, zero.timestamp_ms, {})
    found.sort(
        key=lambda d: (
            d["symbol"],
            d["timestamp_ms"],
            d["kind"],
            json.dumps(d["details"], sort_keys=True),
        )
    )
    return found
