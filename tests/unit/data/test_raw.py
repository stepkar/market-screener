"""Загрузчик сырых CSV и дифф схемы."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import RAW_COLUMNS
from ms_trend.data.raw import (
    EXPECTED_RAW_SCHEMA,
    infer_dtype,
    list_raw_files,
    load_raw,
    read_raw_csv,
)

FIXTURE = Path(__file__).resolve().parents[3] / "fixtures" / "raw" / "sample_minutes.csv"
HEADER = ",".join(RAW_COLUMNS)
ROW = "1767225600000,BTCUSDT,0.5,1,2,0.5,1.5,3,1"


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8", newline="")
    return path


def test_expected_schema_order() -> None:
    assert tuple(EXPECTED_RAW_SCHEMA) == tuple(RAW_COLUMNS)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], "string"),
        (["", ""], "string"),
        (["1", "-2", "+3", ""], "int64"),
        (["1", "2.5"], "float64"),
        (["nan", "inf", "-Infinity", "1e3"], "float64"),
        (["1", "abc"], "string"),
        (["9223372036854775808"], "float64"),
        ([" 1"], "string"),
        (["1_0"], "string"),
    ],
)
def test_infer_dtype(values: list[str], expected: str) -> None:
    assert infer_dtype(values) == expected


def test_list_raw_files_sorted_and_errors(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="not found"):
        list_raw_files(tmp_path / "nope")
    with pytest.raises(DataValidationError, match=r"no \*\.csv"):
        list_raw_files(tmp_path)
    assert list_raw_files(tmp_path, allow_empty=True) == []
    _write(tmp_path / "b.csv", HEADER + "\n")
    _write(tmp_path / "a.csv", HEADER + "\n")
    _write(tmp_path / "notes.txt", "x")
    (tmp_path / "dir.csv").mkdir()
    assert [p.name for p in list_raw_files(tmp_path)] == ["a.csv", "b.csv"]


def test_list_raw_files_rejects_symlink(tmp_path: Path) -> None:
    target = _write(tmp_path / "t.txt", "x")
    (tmp_path / "link.csv").symlink_to(target)
    with pytest.raises(DataValidationError, match="symlink"):
        list_raw_files(tmp_path)
    with pytest.raises(DataValidationError, match="symlink"):
        read_raw_csv(tmp_path / "link.csv")


def test_fixture_loaded_untouched(tmp_path: Path) -> None:
    data = tmp_path / "sample_minutes.csv"
    data.write_bytes(FIXTURE.read_bytes())
    dataset = load_raw(tmp_path)
    with data.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    frame = dataset.frame
    assert len(frame) == len(rows) == dataset.files[0].rows
    assert str(frame["timestamp"].dtype) == "datetime64[ms, UTC]"
    assert str(frame["symbol"].dtype) == "string"
    assert str(frame["signal_barrier"].dtype) == "int64"
    assert list(frame.columns) == list(RAW_COLUMNS)
    # порядок из файла, без сортировки и дедупликации: строки и сырые мс совпадают
    ms = frame["timestamp"].dt.tz_localize(None).astype("int64")
    assert ms.tolist() == [int(r[0]) for r in rows]
    assert frame["symbol"].tolist() == [r[1] for r in rows]
    assert frame["signal_barrier"].tolist() == [int(r[8]) for r in rows]
    assert frame.duplicated(subset=["timestamp", "symbol"]).any()  # дубли из каталога дефектов
    assert dataset.schema_diff.is_clean
    assert not dataset.schema_diff.critical


def test_misaligned_ts_and_symbol_preserved(tmp_path: Path) -> None:
    _write(
        tmp_path / "a.csv",
        f"{HEADER}\n1767225600123,btc ,0.5,1,2,0.5,1.5,3,1\n"
        "1767225600000,BTC,0.5,1,2,0.5,1.5,3,1\n",
    )
    frame = load_raw(tmp_path).frame
    assert frame["symbol"].tolist() == ["btc ", "BTC"]
    assert frame["timestamp"].iloc[0].value // 10**6 == 1767225600123
    assert frame["timestamp"].iloc[0].microsecond == 123000


def test_missing_critical_column(tmp_path: Path) -> None:
    cols = [c for c in RAW_COLUMNS if c != "close"]
    f = _write(tmp_path / "a.csv", ",".join(cols) + "\n")
    diff = read_raw_csv(f).schema_diff
    assert diff.critical
    assert diff.missing_columns == ["close"]
    assert "missing critical column: close" in diff.messages


def test_missing_signal_barrier_non_critical(tmp_path: Path) -> None:
    cols = [c for c in RAW_COLUMNS if c != "signal_barrier"]
    row = ",".join(ROW.split(",")[:-1])
    diff = read_raw_csv(_write(tmp_path / "a.csv", ",".join(cols) + f"\n{row}\n")).schema_diff
    assert not diff.critical
    assert diff.missing_columns == ["signal_barrier"]
    assert diff.messages == ["missing column: signal_barrier"]


def test_extra_column_and_reorder(tmp_path: Path) -> None:
    cols = ["symbol", "timestamp", *RAW_COLUMNS[2:], "extra"]
    row = "BTC,1767225600000,0.5,1,2,0.5,1.5,3,1,hello"
    f = _write(tmp_path / "a.csv", ",".join(cols) + f"\n{row}\n")
    raw = read_raw_csv(f)
    assert raw.schema_diff.unexpected_columns == ["extra"]
    assert raw.schema_diff.order_mismatch
    assert not raw.schema_diff.critical
    assert raw.frame["extra"].tolist() == ["hello"]
    assert raw.columns == tuple(cols)


def test_text_in_numeric_column(tmp_path: Path) -> None:
    body = (
        f"{HEADER}\n{ROW}\n1767225660000,BTC,oops,1,2,0.5,1.5,3,1\n"
        "1767225720000,BTC,,1,2,0.5,1.5,3,1\n"
    )
    raw = read_raw_csv(_write(tmp_path / "a.csv", body))
    diff = raw.schema_diff
    assert diff.non_numeric_values == {"rd_value": 1}
    assert diff.empty_values == {"rd_value": 1}
    assert diff.dtype_mismatch == {"rd_value": {"expected": "float64", "actual": "string"}}
    assert not diff.critical
    assert raw.dtypes["rd_value"] == "string"
    values = raw.frame["rd_value"]
    assert values.isna().tolist() == [False, True, True]
    assert diff.messages == [
        "dtype mismatch in rd_value: expected float64, actual string",
        "non-numeric values in rd_value: 1",
        "empty values in rd_value: 1",
    ]


def test_signal_barrier_float_values(tmp_path: Path) -> None:
    body = f"{HEADER}\n1767225600000,BTC,0.5,1,2,0.5,1.5,3,0.5\n"
    raw = read_raw_csv(_write(tmp_path / "a.csv", body))
    assert raw.schema_diff.dtype_mismatch["signal_barrier"]["actual"] == "float64"
    assert str(raw.frame["signal_barrier"].dtype) == "float64"


def test_timestamps_in_seconds_critical(tmp_path: Path) -> None:
    raw = read_raw_csv(
        _write(tmp_path / "a.csv", f"{HEADER}\n1767225600,BTC,0.5,1,2,0.5,1.5,3,1\n")
    )
    assert raw.schema_diff.critical
    assert raw.schema_diff.timestamp_not_epoch_ms == 1
    assert "timestamp not epoch milliseconds: 1 rows" in raw.schema_diff.messages


def test_non_numeric_and_empty_timestamp_critical(tmp_path: Path) -> None:
    body = f"{HEADER}\nabc,BTC,0.5,1,2,0.5,1.5,3,1\n,BTC,0.5,1,2,0.5,1.5,3,1\n"
    raw = read_raw_csv(_write(tmp_path / "a.csv", body))
    assert raw.schema_diff.critical
    assert raw.schema_diff.non_numeric_values == {"timestamp": 1}
    assert raw.frame["timestamp"].isna().tolist() == [True, True]


def test_empty_file(tmp_path: Path) -> None:
    raw = read_raw_csv(_write(tmp_path / "a.csv", ""))
    assert raw.schema_diff.critical
    assert raw.schema_diff.messages[0] == "empty file: no header"
    assert raw.rows == 0
    assert raw.frame.empty


def test_header_only_file(tmp_path: Path) -> None:
    raw = read_raw_csv(_write(tmp_path / "a.csv", HEADER + "\n"))
    assert not raw.schema_diff.critical
    assert raw.schema_diff.messages == ["no data rows"]
    assert raw.rows == 0
    assert len(raw.frame) == 0
    assert str(raw.frame["timestamp"].dtype) == "datetime64[ms, UTC]"


def test_ragged_rows_critical(tmp_path: Path) -> None:
    body = f"{HEADER}\n1767225600000,BTC,0.5\n{ROW},extra\n\n"
    raw = read_raw_csv(_write(tmp_path / "a.csv", body))
    assert raw.schema_diff.critical
    assert raw.schema_diff.ragged_rows == 3
    assert raw.rows == 3


def test_duplicate_header_and_bad_encoding(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="duplicate column"):
        read_raw_csv(_write(tmp_path / "a.csv", "timestamp,timestamp\n"))
    (tmp_path / "b.csv").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(DataValidationError, match="cannot read"):
        read_raw_csv(tmp_path / "b.csv")
    with pytest.raises(DataValidationError, match="cannot read"):
        read_raw_csv(tmp_path / "missing.csv")


def test_multi_file_order_independent_and_aggregated(tmp_path: Path) -> None:
    a = _write(tmp_path / "a.csv", f"{HEADER}\n{ROW}\n")
    cols = [c for c in RAW_COLUMNS if c != "signal_barrier"]
    row_b = "1767225660000,ETH,0.5,1,2,0.5,1.5,3"
    b = _write(tmp_path / "b.csv", ",".join(cols) + f"\n{row_b}\n")
    forward = load_raw([a, b])
    backward = load_raw([b, a])
    assert [f.name for f in forward.files] == ["a.csv", "b.csv"]
    assert forward.frame.equals(backward.frame)
    assert forward.frame["symbol"].tolist() == ["BTCUSDT", "ETH"]
    assert forward.schema_diff.messages == ["b.csv: missing column: signal_barrier"]
    assert forward.schema_diff.missing_columns == ["signal_barrier"]
    assert load_raw(tmp_path).frame.equals(forward.frame)


def test_multi_file_merge_counts_and_mismatch(tmp_path: Path) -> None:
    a = _write(tmp_path / "a.csv", f"{HEADER}\n{ROW}\n1767225660000,BTC,x,1,2,0.5,1.5,3,1\n")
    b = _write(tmp_path / "b.csv", f"{HEADER}\n1767225720000,BTC,y,1,2,0.5,1.5,3,1\n")
    c = _write(
        tmp_path / "c.csv",
        f"{HEADER}\n1767225780000,BTC,1,1,2,0.5,1.5,3,1\n,BTC,1,1,2,0.5,1.5,3,1\n",
    )
    diff = load_raw([a, b, c]).schema_diff
    assert diff.non_numeric_values == {"rd_value": 2}
    assert diff.critical
    assert diff.dtype_mismatch["rd_value"]["actual"] == "string"
    d = _write(tmp_path / "d.csv", f"{HEADER}\n1767225780000,BTC,1.5,1,2,0.5,1.5,3,0.5\n")
    e = _write(tmp_path / "e.csv", f"{HEADER}\n1767225780000,BTC,1.5,1,2,0.5,1.5,3,x\n")
    mixed = load_raw([d, e]).schema_diff
    assert mixed.dtype_mismatch["signal_barrier"]["actual"] == "mixed"


def test_load_raw_errors(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="no raw files"):
        load_raw([])
    sub = tmp_path / "sub"
    sub.mkdir()
    one = _write(tmp_path / "a.csv", HEADER + "\n")
    two = _write(sub / "a.csv", HEADER + "\n")
    with pytest.raises(DataValidationError, match="duplicate raw file names"):
        load_raw([one, two])


@pytest.mark.parametrize("token", ["99999999999999999999", "-9223372036854775808"])
def test_int64_unparsable_timestamp_critical(tmp_path: Path, token: str) -> None:
    body = f"{HEADER}\n{ROW}\n{token},BTC,0.5,1,2,0.5,1.5,3,1\n{ROW}\n"
    raw = read_raw_csv(_write(tmp_path / "a.csv", body))
    assert raw.schema_diff.critical
    assert raw.schema_diff.non_numeric_values == {"timestamp": 1}
    assert raw.frame["timestamp"].isna().tolist() == [False, True, False]


def test_unicode_digits_are_not_numeric(tmp_path: Path) -> None:
    arabic = "\u0661\u0662\u0663"
    fullwidth = "\uff11.\uff15"
    assert infer_dtype([arabic]) == "string"
    assert infer_dtype([fullwidth]) == "string"
    body = f"{HEADER}\n{arabic}0,BTC,{fullwidth},1,2,0.5,1.5,3,1\n"
    raw = read_raw_csv(_write(tmp_path / "a.csv", body))
    assert raw.schema_diff.critical
    assert raw.schema_diff.non_numeric_values == {"timestamp": 1, "rd_value": 1}


def test_list_raw_files_case_insensitive_extension(tmp_path: Path) -> None:
    _write(tmp_path / "a.csv", HEADER + "\n")
    _write(tmp_path / "B.CSV", HEADER + "\n")
    _write(tmp_path / "c.txt", "x")
    assert [p.name for p in list_raw_files(tmp_path)] == ["B.CSV", "a.csv"]
