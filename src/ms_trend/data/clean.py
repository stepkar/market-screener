"""Очищенный производный датасет ``clean-v1``.

Содержит ``MarketBars`` (``timestamp, symbol, rd_value, open, high, low, close, volume``), а также
``segment_id`` и флаги ``stale_run`` / ``outlier``. Политика повторяет аудит:

* ничего не чинится, не заполняется и не достраивается: каждая выходная строка — это исходная
  сырая строка (чистые таймстемпы по символу — подмножество сырых), а gap задаёт границу сегмента;
* каждая отброшенная строка получает ровно одну причину (``ExclusionReason``, первое совпадение);
* ``signal_barrier`` вообще не читается: из сырого фрейма выбираются только
  ``MARKET_BARS_COLUMNS``, поэтому выход от него не зависит (poison-тест проверяет побайтовое
  равенство);
* выход детерминирован: те же сырые байты и параметры дают идентичные байты Parquet.

Порядок применения правил к строке:

1. пустой символ (после ``strip``), отсутствующий (NaT) или невыровненный по минуте таймстемп;
2. дубликаты по ``(symbol, timestamp)``: для полных копий остаётся первая, лишние удаляются;
   при расхождении хотя бы в одной числовой колонке удаляются все копии;
3. не-finite значения, нарушения OHLC (в порядке ``audit.OHLC_SUBTYPES``), отрицательный объём;
4. оставшиеся строки сортируются по ``(symbol, timestamp)``; новый ``segment_id`` начинается после
   каждого шага, отличного от одной минуты; ``stale_run`` помечает все строки серии из
   ``stale_min_run`` и более подряд идущих идентичных минут (все шесть числовых колонок);
   ``outlier`` помечает строку в конце минутного лог-дохода, отстоящего от медианы дальше чем на
   ``outlier_k * 1.4826 * MAD`` (статистика по символу на весь файл: описательный флаг, не фича).

Символы нормализуются через ``strip().upper()``, маппинг фиксируется в манифесте.
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import shutil
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import quote

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ms_trend.core.bars import validate_market_bars
from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import DS_COLUMNS, MARKET_BARS_COLUMNS
from ms_trend.core.vcs import git_sha
from ms_trend.data.audit import MINUTE_MS, AuditConfig, log_returns
from ms_trend.data.dataset_manifest import file_digest, iso_utc_ms, verify_raw_unchanged
from ms_trend.data.derived_manifest import (
    DerivedInput,
    DerivedManifest,
    DerivedOutput,
    read_derived_manifest,
    sha256_file,
    verify_outputs,
    write_derived_manifest,
)
from ms_trend.data.raw import ensure_not_in_raw, list_raw_files, load_raw

if TYPE_CHECKING:
    from collections.abc import Sequence

CLEAN_NAME: Final = "clean"
CLEAN_VERSION: Final = "v1"
EXTRA_COLUMNS: Final = ("segment_id", "stale_run", "outlier")
BARS_ROLE: Final = "bars"
EXCLUDED_ROLE: Final = "excluded"
EXCLUDED_PATH: Final = "_meta/excluded.parquet"
MAD_TO_SIGMA: Final = 1.4826
_PARQUET_COMPRESSION: Final = "zstd"
_DIR_MODE: Final = 0o755
_N_DS: Final = len(DS_COLUMNS)
_VOLUME_IDX: Final = DS_COLUMNS.index("volume")


class ExclusionReason(StrEnum):
    """Причина исключения сырой строки из чистого датасета (срабатывает первое правило)."""

    EMPTY_SYMBOL = "empty_symbol"
    MISSING_TIMESTAMP = "missing_timestamp"
    MISALIGNED_TIMESTAMP = "misaligned_timestamp"
    CONFLICTING_DUPLICATE = "conflicting_duplicate"
    FULL_DUPLICATE_EXTRA = "full_duplicate_extra"
    NON_FINITE_OHLCV = "non_finite_ohlcv"
    NON_FINITE_RD_VALUE = "non_finite_rd_value"
    OHLC_NON_POSITIVE_PRICE = "ohlc_non_positive_price"
    OHLC_HIGH_BELOW_MAX_OC = "ohlc_high_below_max_oc"
    OHLC_LOW_ABOVE_MIN_OC = "ohlc_low_above_min_oc"
    NEGATIVE_VOLUME = "negative_volume"


class CriticalSchemaError(DataValidationError):
    """Критическое расхождение схемы сырых файлов; список причин в ``messages``."""

    def __init__(self, messages: Sequence[str]) -> None:
        super().__init__("critical schema diff in raw data:\n" + "\n".join(messages))
        self.messages = list(messages)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CleanConfig(_Frozen):
    """Параметры очистки; дефолты совпадают с аудитом для одинакового выделения серий."""

    stale_min_run: int = Field(default=AuditConfig().stale_min_run, ge=3)
    outlier_k: float = Field(default=AuditConfig().outlier_k, gt=0)


class SymbolStats(_Frozen):
    """Баланс строк по инструменту: ``raw_rows == kept_rows + sum(excluded.values())``."""

    raw_rows: int
    kept_rows: int
    excluded: dict[str, int]
    segments: int
    stale_rows: int
    stale_runs: int
    outlier_rows: int
    zero_volume_rows: int
    first_ts: str | None
    last_ts: str | None


@dataclass(frozen=True, eq=False)
class CleanedData:
    """Результат :func:`clean_bars`.

    ``bars`` отображает нормализованный символ в его фрейм (отсортирован по времени, уникален).
    ``excluded`` содержит по строке на каждую отброшенную сырую строку: ``row`` (индекс во
    входном фрейме), сырой ``symbol``, ``timestamp`` (допускает NaT) и ``reason``.
    """

    bars: dict[str, pd.DataFrame]
    excluded: pd.DataFrame
    stats: dict[str, SymbolStats]
    raw_rows: int
    empty_symbol_rows: int
    symbol_map: dict[str, str]


def normalize_symbol(symbol: str) -> str:
    """Каноничный символ: ``strip().upper()``."""
    return symbol.strip().upper()


# --------------------------------------------------------------------------- чистая очистка


def _timestamp_ms(frame: pd.DataFrame) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    series = frame["timestamp"]
    if not isinstance(series.dtype, pd.DatetimeTZDtype):
        msg = f"column 'timestamp' must be tz-aware datetime, got {series.dtype}"
        raise DataValidationError(msg)
    nat = series.isna().to_numpy(dtype=bool)
    if nat.all():
        return np.zeros(len(series), dtype=np.int64), nat
    ms = series.dt.as_unit("ms").astype("int64").to_numpy(dtype=np.int64)
    return np.where(nat, 0, ms), nat


def _duplicate_masks(
    norm: np.ndarray[Any, Any],
    ts: np.ndarray[Any, Any],
    values: np.ndarray[Any, Any],
    candidate: np.ndarray[Any, Any],
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Маски (по всем строкам) конфликтующих дубликатов и лишних полных копий."""
    size = len(norm)
    conflicting = np.zeros(size, dtype=bool)
    extra = np.zeros(size, dtype=bool)
    idx = np.flatnonzero(candidate)
    if idx.size == 0:
        return conflicting, extra
    data: dict[str, Any] = {"symbol": norm[idx], "ts": ts[idx]}
    data.update({f"v{i}": values[idx, i] for i in range(_N_DS)})
    sub = pd.DataFrame(data)
    keys = [sub["symbol"], sub["ts"]]
    copies = sub["ts"].groupby(keys, sort=False).transform("size")
    new_value = ~sub.duplicated(keep="first")  # здесь NaN == NaN
    distinct = new_value.groupby(keys, sort=False).transform("sum")
    conflicting[idx] = ((copies > 1) & (distinct > 1)).to_numpy(dtype=bool)
    later = sub.duplicated(["symbol", "ts"], keep="first")
    extra[idx] = (later & (distinct == 1)).to_numpy(dtype=bool)
    return conflicting, extra


def _row_reasons(
    norm: np.ndarray[Any, Any],
    ts: np.ndarray[Any, Any],
    nat: np.ndarray[Any, Any],
    values: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Причина исключения по строке ('' = оставлена) в зафиксированном порядке правил."""
    size = len(norm)
    reason = np.full(size, "", dtype=object)
    undecided = np.ones(size, dtype=bool)

    def mark(mask: np.ndarray[Any, Any], why: ExclusionReason) -> None:
        hit = mask & undecided
        reason[hit] = why.value
        undecided[hit] = False

    mark(norm == "", ExclusionReason.EMPTY_SYMBOL)
    mark(nat, ExclusionReason.MISSING_TIMESTAMP)
    mark(ts % MINUTE_MS != 0, ExclusionReason.MISALIGNED_TIMESTAMP)
    conflicting, extra = _duplicate_masks(norm, ts, values, undecided)
    mark(conflicting, ExclusionReason.CONFLICTING_DUPLICATE)
    mark(extra, ExclusionReason.FULL_DUPLICATE_EXTRA)

    o, h, low, c, vol = (values[:, 1 + i] for i in range(5))
    mark(~np.isfinite(values[:, 1:]).all(axis=1), ExclusionReason.NON_FINITE_OHLCV)
    mark(~np.isfinite(values[:, 0]), ExclusionReason.NON_FINITE_RD_VALUE)
    mark((o <= 0) | (h <= 0) | (low <= 0) | (c <= 0), ExclusionReason.OHLC_NON_POSITIVE_PRICE)
    mark(h < np.fmax(o, c), ExclusionReason.OHLC_HIGH_BELOW_MAX_OC)
    mark(low > np.fmin(o, c), ExclusionReason.OHLC_LOW_ABOVE_MIN_OC)
    mark(vol < 0, ExclusionReason.NEGATIVE_VOLUME)
    return reason


def _segment_ids(new_symbol: np.ndarray[Any, Any], contiguous: np.ndarray[Any, Any]) -> Any:  # noqa: ANN401
    """Номера сегментов с 0 для каждого символа; новый сегмент начинается при разрыве минут."""
    cumulative = np.cumsum(~contiguous)
    base = np.maximum.accumulate(np.where(new_symbol, cumulative, 0))
    return (cumulative - base).astype(np.int32)


def _stale_flags(
    values: np.ndarray[Any, Any], contiguous: np.ndarray[Any, Any], min_run: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Маска строк в сериях из ``min_run``+ одинаковых минут подряд и маска начал серий."""
    same = np.zeros(len(values), dtype=bool)
    same[1:] = (values[1:] == values[:-1]).all(axis=1) & contiguous[1:]
    starts = ~same
    run_id = np.cumsum(starts) - 1
    lengths = np.bincount(run_id)[run_id]
    return lengths >= min_run, starts


def _outlier_flags(
    ts: np.ndarray[Any, Any], close: np.ndarray[Any, Any], bounds: Sequence[int], k: float
) -> np.ndarray[Any, Any]:
    flags = np.zeros(len(ts), dtype=bool)
    for begin, end in itertools.pairwise(bounds):
        ret = log_returns(ts[begin:end], close[begin:end])
        used = ret[np.isfinite(ret)]
        if used.size == 0:
            continue
        median = float(np.median(used))
        sigma = MAD_TO_SIGMA * float(np.median(np.abs(used - median)))
        if sigma > 0 and math.isfinite(sigma):
            flags[begin:end] = np.abs(ret - median) > k * sigma
    return flags


def _kept_frame(frame: pd.DataFrame, keep: np.ndarray[Any, Any], norm: np.ndarray[Any, Any]) -> Any:  # noqa: ANN401
    data: dict[str, Any] = {
        "timestamp": frame["timestamp"].iloc[keep].dt.as_unit("ms").reset_index(drop=True),
        "symbol": pd.Series(norm[keep], dtype="string"),
    }
    for col in DS_COLUMNS:
        data[col] = pd.to_numeric(frame[col], errors="coerce").iloc[keep].reset_index(drop=True)
    kept = pd.DataFrame(data, columns=list(MARKET_BARS_COLUMNS))
    return kept.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)


def clean_bars(frame: pd.DataFrame, config: CleanConfig | None = None) -> CleanedData:
    """Очистить сырой фрейм (политика описана в докстринге модуля); вход не изменяется.

    Читаются только ``MARKET_BARS_COLUMNS``; любые другие колонки (``signal_barrier``, ``rating``)
    игнорируются и не могут повлиять на результат.
    """
    cfg = config if config is not None else CleanConfig()
    missing = [c for c in MARKET_BARS_COLUMNS if c not in frame.columns]
    if missing:
        msg = f"raw frame lacks required column(s): {', '.join(missing)}"
        raise DataValidationError(msg)
    work = frame.loc[:, list(MARKET_BARS_COLUMNS)]
    size = len(work)

    raw_symbol = work["symbol"].astype("object").where(work["symbol"].notna(), "")
    raw_names = raw_symbol.to_numpy(dtype=object)
    norm = raw_symbol.str.strip().str.upper().to_numpy(dtype=object)
    ts, nat = _timestamp_ms(work)
    values = np.column_stack(
        [pd.to_numeric(work[c], errors="coerce").to_numpy(dtype=np.float64) for c in DS_COLUMNS]
    )

    reason = _row_reasons(norm, ts, nat, values)
    keep = np.flatnonzero(reason == "")
    dropped = np.flatnonzero(reason != "")

    excluded = pd.DataFrame(
        {
            "row": dropped.astype(np.int64),
            "symbol": pd.Series(raw_names[dropped], dtype="string"),
            "timestamp": work["timestamp"].iloc[dropped].dt.as_unit("ms").reset_index(drop=True),
            "reason": pd.Series(reason[dropped], dtype="string"),
        }
    )

    kept = _kept_frame(work, keep, norm)
    bars, stats = _per_symbol(kept, cfg, norm, reason)
    symbol_map = {
        str(raw): normalize_symbol(str(raw))
        for raw in sorted({str(s) for s in raw_names if str(s).strip() != ""})
        if raw != normalize_symbol(str(raw))
    }
    return CleanedData(
        bars=bars,
        excluded=excluded,
        stats=stats,
        raw_rows=size,
        empty_symbol_rows=int((norm == "").sum()),
        symbol_map=symbol_map,
    )


def _per_symbol(
    kept: pd.DataFrame,
    cfg: CleanConfig,
    norm: np.ndarray[Any, Any],
    reason: np.ndarray[Any, Any],
) -> tuple[dict[str, pd.DataFrame], dict[str, SymbolStats]]:
    symbols = kept["symbol"].to_numpy(dtype=object)
    ts = kept["timestamp"].astype("int64").to_numpy(dtype=np.int64)
    values = (
        kept.loc[:, list(DS_COLUMNS)].to_numpy(dtype=np.float64)
        if len(kept)
        else np.zeros((0, _N_DS))
    )
    new_symbol = np.ones(len(kept), dtype=bool)
    new_symbol[1:] = symbols[1:] != symbols[:-1]
    contiguous = np.zeros(len(kept), dtype=bool)
    contiguous[1:] = ~new_symbol[1:] & (np.diff(ts) == MINUTE_MS)

    starts = [int(i) for i in np.flatnonzero(new_symbol)]
    bounds = [*starts, len(kept)]
    segment_id = _segment_ids(new_symbol, contiguous)
    stale, run_starts = _stale_flags(values, contiguous, cfg.stale_min_run)
    outlier = _outlier_flags(ts, values[:, DS_COLUMNS.index("close")], bounds, cfg.outlier_k)

    kept = kept.assign(segment_id=segment_id, stale_run=stale, outlier=outlier)
    bars: dict[str, pd.DataFrame] = {}
    stats: dict[str, SymbolStats] = {}
    for begin, end in itertools.pairwise(bounds):
        name = str(symbols[begin])
        part = kept.iloc[begin:end].reset_index(drop=True)
        bars[name] = part
        stale_part = stale[begin:end]
        stale_runs = int((stale_part & run_starts[begin:end]).sum())
        in_symbol = reason[norm == name]
        stats[name] = SymbolStats(
            raw_rows=int(in_symbol.size),
            kept_rows=end - begin,
            excluded=_tally(in_symbol[in_symbol != ""]),
            segments=int(segment_id[end - 1]) + 1,
            stale_rows=int(stale_part.sum()),
            stale_runs=stale_runs,
            outlier_rows=int(outlier[begin:end].sum()),
            zero_volume_rows=int((values[begin:end, _VOLUME_IDX] == 0).sum()),
            first_ts=iso_utc_ms(int(ts[begin])),
            last_ts=iso_utc_ms(int(ts[end - 1])),
        )
    return bars, stats


def _tally(reasons: np.ndarray[Any, Any]) -> dict[str, int]:
    tally: dict[str, int] = {}
    for item in reasons.tolist():
        tally[item] = tally.get(item, 0) + 1
    return dict(sorted(tally.items()))


# --------------------------------------------------------------------------- сборка и ввод-вывод


@dataclass(frozen=True, eq=False)
class CleanBuild:
    """Результат :func:`build_clean`."""

    manifest: DerivedManifest
    cleaned: CleanedData
    out_dir: Path
    manifest_path: Path
    manifest_written: bool


def symbol_filename(symbol: str) -> str:
    """Имя Parquet-файла для символа: percent-encoding, никогда не ``.`` / ``..`` и не путь."""
    encoded = quote(symbol, safe="")
    if encoded in {".", ".."}:
        encoded = encoded.replace(".", "%2E")
    return f"{encoded}.parquet"


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", compression=_PARQUET_COMPRESSION, index=False)


def _publish_dir(staged: Path, final: Path) -> None:
    """Заменить ``final`` на ``staged``; допускается замена только предыдущего clean-каталога."""
    backup = final.with_name(f"{final.name}.old")
    if final.exists():
        for entry in final.iterdir():
            is_meta = entry.is_dir() and entry.name == EXCLUDED_PATH.split("/", 1)[0]
            if not (is_meta or (entry.is_file() and entry.name.endswith(".parquet"))):
                msg = f"refusing to replace {final}: it holds {entry.name}, not a clean dataset"
                raise DataValidationError(msg)
        shutil.rmtree(backup, ignore_errors=True)
        final.replace(backup)
    staged.replace(final)
    shutil.rmtree(backup, ignore_errors=True)


def _file_origin(
    excluded: pd.DataFrame, files: Sequence[tuple[str, int]]
) -> tuple[pd.Series[str], np.ndarray[Any, Any]]:
    """Имя файла и 0-based номер строки данных внутри него для каждой отброшенной строки."""
    sizes = np.array([rows for _, rows in files], dtype=np.int64)
    ends = np.cumsum(sizes)
    rows = excluded["row"].to_numpy(dtype=np.int64)
    which = np.searchsorted(ends, rows, side="right")
    starts = ends - sizes
    names = pd.Series([files[i][0] for i in which], dtype="string")
    return names, rows - starts[which]


def _totals(cleaned: CleanedData) -> dict[str, int]:
    total: dict[str, int] = {}
    for reason in cleaned.excluded["reason"].tolist():
        total[reason] = total.get(reason, 0) + 1
    return dict(sorted(total.items()))


def build_clean(  # noqa: PLR0913
    raw_dir: Path,
    *,
    out_dir: Path,
    manifest_out: Path,
    config: CleanConfig | None = None,
    dataset_manifest: Path | None = None,
    allow_schema_diff: bool = False,
    created_at: dt.datetime | None = None,
    code_version: str | None = None,
) -> CleanBuild:
    """Собрать ``clean-v1`` из сырых CSV-файлов; сырые данные только читаются.

    Если задан ``dataset_manifest``, сначала сверяет сырые файлы с ним; отказывается работать при
    критическом diff схемы (если не задан ``allow_schema_diff``), пишет Parquet во временный
    каталог, атомарно подменяет целевой каталог и записывает производный манифест.
    """
    cfg = config if config is not None else CleanConfig()
    ensure_not_in_raw(out_dir, raw_dir)
    ensure_not_in_raw(manifest_out, raw_dir)
    verified = False
    if dataset_manifest is not None:
        if not dataset_manifest.is_file():
            msg = f"dataset manifest not found: {dataset_manifest}"
            raise DataValidationError(msg)
        verify_raw_unchanged(dataset_manifest, raw_dir)
        verified = True
    paths = list_raw_files(raw_dir)
    before = [file_digest(p) for p in paths]
    dataset = load_raw(raw_dir)
    if [file_digest(p) for p in paths] != before:
        msg = "raw files changed while cleaning"
        raise DataValidationError(msg)
    if dataset.schema_diff.critical and not allow_schema_diff:
        raise CriticalSchemaError(dataset.schema_diff.messages)

    cleaned = clean_bars(dataset.frame, cfg)
    if not cleaned.bars:
        msg = "no usable rows left after cleaning"
        raise DataValidationError(msg)
    excluded = cleaned.excluded.copy()
    names, file_rows = _file_origin(excluded, [(f.name, f.rows) for f in dataset.files])
    excluded.insert(1, "file", names)
    excluded.insert(2, "file_row", file_rows)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=f".{out_dir.name}."))
    try:
        staged.chmod(_DIR_MODE)
        outputs: list[DerivedOutput] = []
        for symbol, bars in cleaned.bars.items():
            path = staged / symbol_filename(symbol)
            _write_parquet(bars, path)
            outputs.append(
                DerivedOutput(
                    path=path.name, role=BARS_ROLE, sha256=sha256_file(path), rows=len(bars)
                )
            )
        meta = staged / EXCLUDED_PATH
        _write_parquet(excluded, meta)
        outputs.append(
            DerivedOutput(
                path=EXCLUDED_PATH,
                role=EXCLUDED_ROLE,
                sha256=sha256_file(meta),
                rows=len(excluded),
            )
        )
        (staged / EXCLUDED_PATH.split("/", 1)[0]).chmod(_DIR_MODE)
        _publish_dir(staged, out_dir)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise

    stamp = created_at if created_at is not None else dt.datetime.now(dt.UTC)
    manifest = DerivedManifest(
        manifest_version=1,
        name=CLEAN_NAME,
        version=CLEAN_VERSION,
        inputs=[
            DerivedInput(name=p.name, sha256=sha, size_bytes=size)
            for p, (size, sha) in zip(paths, before, strict=True)
        ],
        params={
            **cfg.model_dump(),
            "columns": [*MARKET_BARS_COLUMNS, *EXTRA_COLUMNS],
            "minute_ms": MINUTE_MS,
            "symbol_policy": "strip+upper",
            "outlier_sigma": f"{MAD_TO_SIGMA}*MAD of 1-minute log-returns, per symbol, full sample",
            "parquet_compression": _PARQUET_COMPRESSION,
        },
        code_version=git_sha() if code_version is None else code_version,
        outputs=outputs,
        excluded=_totals(cleaned),
        created_at=_utc_iso(stamp),
        details={
            "raw_rows": cleaned.raw_rows,
            "kept_rows": sum(s.kept_rows for s in cleaned.stats.values()),
            "empty_symbol_rows": cleaned.empty_symbol_rows,
            "symbol_map": cleaned.symbol_map,
            "dataset_manifest_verified": verified,
            "symbols": {name: stats.model_dump() for name, stats in cleaned.stats.items()},
        },
    )
    written = write_derived_manifest(manifest, manifest_out)
    return CleanBuild(
        manifest=manifest,
        cleaned=cleaned,
        out_dir=out_dir,
        manifest_path=manifest_out,
        manifest_written=written,
    )


def _utc_iso(moment: dt.datetime) -> str:
    stamp = moment.replace(tzinfo=dt.UTC) if moment.tzinfo is None else moment.astimezone(dt.UTC)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}Z"


def read_clean(
    directory: Path, *, manifest: Path | None = None, symbols: Sequence[str] | None = None
) -> dict[str, pd.DataFrame]:
    """Загрузить ``clean-v1`` по символам и провалидировать контракт ``MarketBars``.

    Если передан ``manifest``, каждый выходной файл предварительно проверяется по SHA-256.
    ``symbols`` ограничивает выборку (нормализованные имена).
    """
    if manifest is not None:
        recorded = read_derived_manifest(manifest)
        verify_outputs(recorded, directory)
        files = [directory / o.path for o in recorded.outputs if o.role == BARS_ROLE]
    else:
        files = sorted(directory.glob("*.parquet"))
    wanted = None if symbols is None else {normalize_symbol(s) for s in symbols}
    result: dict[str, pd.DataFrame] = {}
    for path in files:
        frame = pd.read_parquet(path, engine="pyarrow")
        validate_market_bars(frame, allow_extra=EXTRA_COLUMNS)
        name = str(frame["symbol"].iloc[0])
        if wanted is None or name in wanted:
            result[name] = frame
    return dict(sorted(result.items()))
