"""Схема MarketBars: единственная табличная форма, которую могут принимать фичи и модели."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pandas as pd

from ms_trend.core.errors import DataValidationError, LeakageError
from ms_trend.core.types import DS_COLUMNS, FORBIDDEN_MODEL_INPUTS, MARKET_BARS_COLUMNS

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

MARKET_BARS_DTYPES: Final[Mapping[str, str]] = {
    "timestamp": "datetime64[*, UTC]",  # любое разрешение (pandas выводит его сам)
    "symbol": "string",
    **dict.fromkeys(DS_COLUMNS, "float64"),
}


def _check_columns(df: pd.DataFrame, allow_extra: Collection[str]) -> None:
    columns = [str(c) for c in df.columns]
    leaked = sorted(set(columns) & FORBIDDEN_MODEL_INPUTS)
    if leaked:
        msg = f"forbidden model input column(s): {', '.join(leaked)}"
        raise LeakageError(msg)
    if df.columns.duplicated().any():
        dupes = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
        msg = f"duplicate column(s): {', '.join(dupes)}"
        raise DataValidationError(msg)
    missing = [c for c in MARKET_BARS_COLUMNS if c not in columns]
    if missing:
        msg = f"missing required column(s): {', '.join(missing)}"
        raise DataValidationError(msg)
    allowed = set(MARKET_BARS_COLUMNS) | set(allow_extra)
    extra = [c for c in columns if c not in allowed]
    if extra:
        msg = f"unexpected column(s): {', '.join(extra)}"
        raise DataValidationError(msg)


def _check_dtypes(df: pd.DataFrame) -> None:
    ts_dtype = df["timestamp"].dtype
    if not (isinstance(ts_dtype, pd.DatetimeTZDtype) and str(ts_dtype.tz) == "UTC"):
        msg = f"column 'timestamp' must be tz-aware UTC datetime, got {ts_dtype}"
        raise DataValidationError(msg)
    symbol = df["symbol"]
    if not (
        isinstance(symbol.dtype, pd.StringDtype)
        or (symbol.dtype == object and all(isinstance(v, str) for v in symbol))
    ):
        msg = f"column 'symbol' must be string, got {symbol.dtype}"
        raise DataValidationError(msg)
    for col in DS_COLUMNS:
        if df[col].dtype != "float64":
            msg = f"column '{col}' must be float64, got {df[col].dtype}"
            raise DataValidationError(msg)


def validate_market_bars(df: pd.DataFrame, *, allow_extra: Collection[str] = ()) -> pd.DataFrame:
    """Проверить контракт MarketBars и вернуть ``df`` без изменений (без копирования).

    Допускается любое разрешение datetime (pandas 3 выводит его сам). Порядок проверок:
    запрещённые колонки (``LeakageError``), дубликаты колонок, недостающие колонки, лишние колонки,
    типы данных, NaT / пустые тикеры, уникальность и сортировка по ``(symbol, timestamp)``.
    Согласованность значений (OHLC) здесь не проверяется.
    """
    _check_columns(df, allow_extra)
    _check_dtypes(df)
    if df["timestamp"].isna().any():
        msg = "column 'timestamp' contains NaT"
        raise DataValidationError(msg)
    symbol = df["symbol"]
    if symbol.isna().any() or (symbol.astype(str).str.len() == 0).any():
        msg = "column 'symbol' contains missing or empty values"
        raise DataValidationError(msg)
    keys = df[["symbol", "timestamp"]].reset_index(drop=True)
    if keys.duplicated().any():
        msg = "duplicate (symbol, timestamp) keys"
        raise DataValidationError(msg)
    if not keys.sort_values(["symbol", "timestamp"], kind="stable").index.equals(keys.index):
        msg = "rows must be sorted by (symbol, timestamp)"
        raise DataValidationError(msg)
    return df
