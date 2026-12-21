"""Тесты для core.bars."""

from __future__ import annotations

import pandas as pd
import pytest

from ms_trend.core.bars import MARKET_BARS_DTYPES, validate_market_bars
from ms_trend.core.errors import DataValidationError, LeakageError
from ms_trend.core.types import DS_COLUMNS, MARKET_BARS_COLUMNS


def make_bars(n: int = 3, symbols: tuple[str, ...] = ("AAA", "BBB")) -> pd.DataFrame:
    frames = []
    for sym in symbols:
        ts = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
        data: dict[str, object] = {"timestamp": ts, "symbol": sym}
        for i, col in enumerate(DS_COLUMNS):
            data[col] = [float(i + j) for j in range(n)]
        frames.append(pd.DataFrame(data))
    out = pd.concat(frames, ignore_index=True)
    out["symbol"] = out["symbol"].astype("string")
    return out


def test_dtypes_constant() -> None:
    assert set(MARKET_BARS_DTYPES) == set(MARKET_BARS_COLUMNS)
    assert MARKET_BARS_DTYPES["timestamp"] == "datetime64[*, UTC]"
    assert MARKET_BARS_DTYPES["symbol"] == "string"
    assert all(MARKET_BARS_DTYPES[c] == "float64" for c in DS_COLUMNS)


def test_valid_returns_same_object_unchanged() -> None:
    df = make_bars()
    before = df.copy()
    assert validate_market_bars(df) is df
    pd.testing.assert_frame_equal(df, before)


def test_object_symbol_column_of_str_ok() -> None:
    df = make_bars()
    df["symbol"] = df["symbol"].astype(object)
    assert validate_market_bars(df) is df


def test_column_order_not_enforced() -> None:
    df = make_bars()[list(reversed(MARKET_BARS_COLUMNS))]
    assert validate_market_bars(df) is df


def test_empty_frame_with_right_dtypes_ok() -> None:
    assert validate_market_bars(make_bars().iloc[0:0]).empty


@pytest.mark.parametrize("col", ["signal_barrier", "rating"])
def test_forbidden_columns_raise_leakage_even_if_allowed(col: str) -> None:
    df = make_bars()
    df[col] = 1.0
    with pytest.raises(LeakageError, match=col):
        validate_market_bars(df)
    with pytest.raises(LeakageError, match=col):
        validate_market_bars(df, allow_extra=[col])


def test_leakage_checked_before_missing() -> None:
    df = make_bars().drop(columns=["close"])
    df["signal_barrier"] = 0.0
    with pytest.raises(LeakageError):
        validate_market_bars(df)


def test_duplicate_columns_raise_validation_error() -> None:
    df = make_bars()
    df = pd.concat([df, df[["timestamp"]]], axis=1)
    with pytest.raises(DataValidationError, match=r"duplicate column.*timestamp"):
        validate_market_bars(df)


def test_missing_columns() -> None:
    with pytest.raises(DataValidationError, match=r"missing.*volume"):
        validate_market_bars(make_bars().drop(columns=["volume"]))


def test_unexpected_columns_and_allow_extra() -> None:
    df = make_bars()
    df["foo"] = 1
    with pytest.raises(DataValidationError, match=r"unexpected.*foo"):
        validate_market_bars(df)
    assert validate_market_bars(df, allow_extra=("foo",)) is df


def test_timestamp_dtype() -> None:
    df = make_bars()
    naive = df.assign(timestamp=df["timestamp"].dt.tz_localize(None))
    with pytest.raises(DataValidationError, match="timestamp"):
        validate_market_bars(naive)
    other_tz = df.assign(timestamp=df["timestamp"].dt.tz_convert("Europe/Moscow"))
    with pytest.raises(DataValidationError, match="timestamp"):
        validate_market_bars(other_tz)
    as_str = df.assign(timestamp=df["timestamp"].astype(str))
    with pytest.raises(DataValidationError, match="timestamp"):
        validate_market_bars(as_str)
    for dtype in ("datetime64[ns, UTC]", "datetime64[us, UTC]", "datetime64[s, UTC]"):
        resolved = df.assign(timestamp=df["timestamp"].astype(dtype))
        assert validate_market_bars(resolved) is resolved


def test_symbol_dtype() -> None:
    df = make_bars()
    with pytest.raises(DataValidationError, match="symbol"):
        validate_market_bars(df.assign(symbol=1))
    mixed = df.assign(symbol=pd.Series(["AAA", 2, "AAA", "BBB", "BBB", "BBB"], dtype=object))
    with pytest.raises(DataValidationError, match="symbol"):
        validate_market_bars(mixed)


@pytest.mark.parametrize("col", DS_COLUMNS)
def test_numeric_dtype(col: str) -> None:
    df = make_bars()
    with pytest.raises(DataValidationError, match=col):
        validate_market_bars(df.assign(**{col: df[col].astype("float32")}))
    with pytest.raises(DataValidationError, match=col):
        validate_market_bars(df.assign(**{col: df[col].astype("int64")}))


def test_nat_timestamp() -> None:
    df = make_bars()
    df.loc[1, "timestamp"] = pd.NaT
    with pytest.raises(DataValidationError, match="NaT"):
        validate_market_bars(df)


@pytest.mark.parametrize("bad", [None, ""])
def test_missing_or_empty_symbol(bad: str | None) -> None:
    df = make_bars()
    df["symbol"] = df["symbol"].astype(object)
    df.loc[0, "symbol"] = bad
    df["symbol"] = df["symbol"].astype("string")
    with pytest.raises(DataValidationError, match="symbol"):
        validate_market_bars(df)


def test_duplicate_keys() -> None:
    df = make_bars()
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True).sort_values(
        ["symbol", "timestamp"], kind="stable", ignore_index=True
    )
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_market_bars(dup)


def test_same_timestamp_different_symbols_ok() -> None:
    df = make_bars(n=1)
    assert not df["timestamp"].is_unique
    assert validate_market_bars(df) is df


def test_unsorted_rows() -> None:
    df = make_bars()
    with pytest.raises(DataValidationError, match="sorted"):
        validate_market_bars(df.iloc[::-1])
    with pytest.raises(DataValidationError, match="sorted"):
        validate_market_bars(df.iloc[::-1].reset_index(drop=True))
    swapped = df.iloc[[1, 0, 2, 3, 4, 5]].reset_index(drop=True)
    with pytest.raises(DataValidationError, match="sorted"):
        validate_market_bars(swapped)


def test_non_default_index_sorted_ok() -> None:
    df = make_bars()
    df.index = pd.Index([5] * len(df))
    assert validate_market_bars(df) is df
