"""Рекурсивная раскладка raw, эквивалентность парсеров, рекурсивный lock и проверка SHA."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import ms_trend.data.raw as raw_module
from ms_trend.cli import app
from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import RAW_COLUMNS
from ms_trend.data.dataset_manifest import (
    build_manifest,
    parse_sha256sums,
    verify_raw_unchanged,
    verify_shipped,
    write_manifest,
)
from ms_trend.data.raw import (
    RawFile,
    list_raw_files,
    load_raw,
    lock_raw_dir,
    read_raw_csv,
)

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "raw"
SAMPLE = FIXTURES / "sample_minutes.csv"
HEADER = ",".join(RAW_COLUMNS)
T0 = 1767225600000
runner = CliRunner()


def _line(i: int, symbol: str = "AAA", **override: str) -> str:
    cells = {
        "timestamp": str(T0 + 60_000 * i),
        "symbol": symbol,
        "rd_value": "0.5",
        "open": "1",
        "high": "2",
        "low": "0.5",
        "close": "1.5",
        "volume": "3",
        "signal_barrier": "1",
    }
    cells.update(override)
    return ",".join(cells[c] for c in RAW_COLUMNS)


def _csv(*lines: str, header: str = HEADER, eol: str = "\n", final_eol: bool = True) -> bytes:
    text = eol.join([header, *lines]) + (eol if final_eol else "")
    return text.encode("utf-8")


def _put(root: Path, rel: str, data: bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


# ------------------------------------------------------------------ рекурсивная раскладка


def test_nested_directories_load_with_relative_names(tmp_path: Path) -> None:
    _put(tmp_path, "d2/A.csv", _csv(_line(5)))
    _put(tmp_path, "d1/A.csv", _csv(_line(0), _line(1)))
    dataset = load_raw(tmp_path)
    assert [f.name for f in dataset.files] == ["d1/A.csv", "d2/A.csv"]
    assert [p.relative_to(tmp_path).as_posix() for p in list_raw_files(tmp_path)] == [
        "d1/A.csv",
        "d2/A.csv",
    ]
    assert len(dataset.frame) == 3


def test_row_order_follows_relative_path_and_frame_is_not_sorted(tmp_path: Path) -> None:
    _put(tmp_path, "b/A.csv", _csv(_line(0, "AAA")))  # самая ранняя метка, но путь позже
    _put(tmp_path, "a/Z.csv", _csv(_line(9, "ZZZ")))
    _put(tmp_path, "top.csv", _csv(_line(4, "TOP")))
    dataset = load_raw(tmp_path)
    assert [f.name for f in dataset.files] == ["a/Z.csv", "b/A.csv", "top.csv"]
    assert dataset.frame["symbol"].tolist() == ["ZZZ", "AAA", "TOP"]
    stamps = dataset.frame["timestamp"]
    assert not stamps.is_monotonic_increasing


def test_extension_case_insensitive_and_other_files_ignored(tmp_path: Path) -> None:
    _put(tmp_path, "d/B.CSV", _csv(_line(0)))
    _put(tmp_path, "d/notes.txt", b"x")
    (tmp_path / "empty_dir").mkdir()
    assert [p.name for p in list_raw_files(tmp_path)] == ["B.CSV"]


def test_symlinked_raw_dir_is_allowed(tmp_path: Path) -> None:
    real = tmp_path / "delivery" / "raw" / "marketscreener"
    _put(real, "2026-10-01/A.csv", _csv(_line(0)))
    link = tmp_path / "data_raw"
    link.symlink_to(real, target_is_directory=True)
    dataset = load_raw(link)
    assert [f.name for f in dataset.files] == ["2026-10-01/A.csv"]
    manifest = build_manifest(link, created_at=None, code_version="x")
    assert [f.name for f in manifest.files] == ["2026-10-01/A.csv"]


def test_nested_symlinks_are_rejected(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _put(raw, "d/A.csv", _csv(_line(0)))
    target = _put(tmp_path, "elsewhere.csv", _csv(_line(0)))
    (raw / "d" / "link.csv").symlink_to(target)
    with pytest.raises(DataValidationError, match="symlink"):
        list_raw_files(raw)
    (raw / "d" / "link.csv").unlink()
    other = tmp_path / "other"
    _put(other, "B.csv", _csv(_line(0)))
    (raw / "dirlink").symlink_to(other, target_is_directory=True)
    with pytest.raises(DataValidationError, match="symlink"):
        list_raw_files(raw)


def test_nested_manifest_names_verify_and_detect_change(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _put(raw, "2026-10-01/A.csv", _csv(_line(0)))
    changed = _put(raw, "2026-10-02/A.csv", _csv(_line(1)))
    manifest = build_manifest(raw, code_version="x")
    assert [f.name for f in manifest.files] == ["2026-10-01/A.csv", "2026-10-02/A.csv"]
    out = tmp_path / "m.json"
    assert write_manifest(manifest, out, raw_dir=raw)
    assert verify_raw_unchanged(out, raw).files[0].name == "2026-10-01/A.csv"
    changed.write_bytes(_csv(_line(1, close="9")))
    with pytest.raises(DataValidationError, match=r"changed: 2026-10-02/A\.csv"):
        verify_raw_unchanged(out, raw)


def test_flat_manifest_names_are_bare_file_names(tmp_path: Path) -> None:
    _put(tmp_path, "sample_minutes.csv", SAMPLE.read_bytes())
    manifest = build_manifest(tmp_path, code_version="x")
    assert [f.name for f in manifest.files] == ["sample_minutes.csv"]


# ------------------------------------------------------------------ быстрый и медленный парсеры


def _assert_same(path: Path) -> RawFile:
    fast = read_raw_csv(path, fast=True)
    slow = read_raw_csv(path, fast=False)
    assert fast.columns == slow.columns
    assert fast.dtypes == slow.dtypes
    assert fast.rows == slow.rows
    assert fast.schema_diff == slow.schema_diff
    assert fast.name == slow.name
    pd.testing.assert_frame_equal(fast.frame, slow.frame, check_exact=True)
    return fast


def _spy_slow(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []
    real = raw_module._read_raw_csv_slow

    def spy(path: Path) -> RawFile:
        calls.append(path)
        return real(path)

    monkeypatch.setattr(raw_module, "_read_raw_csv_slow", spy)
    return calls


def _variants() -> dict[str, bytes]:
    good = [_line(i) for i in range(5)]
    sample_lines = SAMPLE.read_text(encoding="utf-8").splitlines()
    body = sample_lines[1:301]
    return {
        "clean": _csv(*good),
        "clean_no_final_newline": _csv(*good, final_eol=False),
        "all_int_floats": _csv(*(_line(i, rd_value="7", open="3") for i in range(4))),
        "float_barrier": _csv(_line(0, signal_barrier="1.0"), _line(1)),
        "empty_cell": _csv(_line(0), _line(1, close="")),
        "empty_timestamp": _csv(_line(0), _line(1, timestamp="")),
        "empty_symbol": _csv(_line(0), _line(1, symbol="")),
        "nan_token": _csv(_line(0), _line(1, volume="nan")),
        "nan_upper": _csv(_line(0), _line(1, volume="NaN")),
        "inf_token": _csv(_line(0), _line(1, volume="inf"), _line(2, volume="-Infinity")),
        "all_inf": _csv(_line(0, volume="inf"), _line(1, volume="inf")),
        "garbage_number": _csv(_line(0), _line(1, open="abc")),
        "underscore_number": _csv(_line(0), _line(1, open="1_0")),
        "hex_number": _csv(_line(0), _line(1, open="0x10")),
        "space_in_number": _csv(_line(0), _line(1, open=" 1")),
        "trailing_space_number": _csv(_line(0), _line(1, open="1 ")),
        "plus_and_zeros": _csv(_line(0, open="+5", volume="007"), _line(1, open="-0")),
        "exp_float": _csv(_line(0, open="1e5"), _line(1, open="2.5E-3"), _line(2, open=".5")),
        "ts_float": _csv(_line(0), _line(1, timestamp="1.7672256e12")),
        "ts_not_ms": _csv(_line(0), _line(1, timestamp="1767225600")),
        "ts_negative": _csv(_line(0), _line(1, timestamp="-5")),
        "ts_int64_min": _csv(_line(0), _line(1, timestamp="-9223372036854775808")),
        "ts_overflow": _csv(_line(0), _line(1, timestamp="9223372036854775808")),
        "barrier_int64_min": _csv(_line(0), _line(1, signal_barrier="-9223372036854775808")),
        "float_col_int64_min": _csv(_line(0), _line(1, volume="-9223372036854775808")),
        "float_col_huge_int": _csv(_line(0), _line(1, volume="9223372036854775808")),
        "float_col_huge_int2": _csv(_line(0), _line(1, volume="99999999999999999999999")),
        "bool_tokens": _csv(_line(0, volume="True"), _line(1, volume="False")),
        "symbol_leading_zeros": _csv(*(_line(i, "007") for i in range(3))),
        "symbol_numeric": _csv(*(_line(i, "1000") for i in range(3))),
        "symbol_mixed": _csv(_line(0, "007"), _line(1, "ABC"), _line(2, "ABC")),
        "symbol_spaces": _csv(_line(0, " BTC"), _line(1, "BTC "), _line(2, "BTC")),
        "symbol_unicode": _csv(_line(0, "БТК"), _line(1, "BTC")),
        "symbol_quoted": _csv(_line(0, '"A,B"'), _line(1, "AB")),
        "symbol_na_like": _csv(_line(0, "NA"), _line(1, "null"), _line(2, "None")),
        "crlf": _csv(*good, eol="\r\n"),
        "bom": b"\xef\xbb\xbf" + _csv(*good),
        "blank_line_middle": _csv(_line(0), "", _line(1)),
        "blank_line_end": _csv(_line(0), _line(1)) + b"\n",
        "ragged_short": _csv(_line(0), _line(1).rsplit(",", 1)[0]),
        "ragged_long": _csv(_line(0), _line(1) + ",9"),
        "ragged_pair": _csv(_line(0), _line(1).rsplit(",", 1)[0], _line(2) + ",9"),
        "header_only": _csv(),
        "empty_file": b"",
        "header_no_newline": HEADER.encode(),
        "reordered_header": _csv(
            ",".join(["symbol", *[c for c in RAW_COLUMNS if c != "symbol"]]), header=HEADER
        ),
        "missing_column": _csv(
            *(",".join(_line(i).split(",")[:-1]) for i in range(2)),
            header=",".join(RAW_COLUMNS[:-1]),
        ),
        "extra_column": _csv(*(_line(i) + ",x" for i in range(2)), header=HEADER + ",extra"),
        "swapped_columns": _csv(
            *(_line(i) for i in range(2)),
            header=",".join([RAW_COLUMNS[1], RAW_COLUMNS[0], *RAW_COLUMNS[2:]]),
        ),
        "duplicate_header": _csv(_line(0), header="timestamp,timestamp"),
        "invalid_utf8": _csv(_line(0)) + b"\xff\xfe\n",
        "nul_byte": _csv(_line(0), _line(1, symbol="A\x00B")),
        "sample_head": ("\n".join([sample_lines[0], *body]) + "\n").encode("utf-8"),
        "sample_defects": (
            "\n".join([sample_lines[0], *body, body[3], body[7].replace(",0,", ",1,", 1)]) + "\n"
        ).encode("utf-8"),
        "sample_full": SAMPLE.read_bytes(),
        "regimes_as_raw": (FIXTURES / "regimes.csv").read_bytes(),
    }


@pytest.mark.parametrize("name", sorted(_variants()))
def test_fast_and_slow_parsers_agree(name: str, tmp_path: Path) -> None:
    path = _put(tmp_path, f"{name}.csv", _variants()[name])
    try:
        slow = read_raw_csv(path, fast=False)
    except DataValidationError:
        with pytest.raises(DataValidationError):
            read_raw_csv(path, fast=True)
        return
    assert slow is not None
    _assert_same(path)


@pytest.mark.parametrize(
    "name", ["clean", "clean_no_final_newline", "all_int_floats", "sample_full"]
)
def test_clean_files_use_the_fast_path(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _put(tmp_path, f"{name}.csv", _variants()[name])
    calls = _spy_slow(monkeypatch)
    raw = read_raw_csv(path)
    assert calls == []
    assert raw.schema_diff.is_clean


@pytest.mark.parametrize(
    "name",
    [
        "float_barrier",
        "empty_cell",
        "empty_timestamp",
        "empty_symbol",
        "nan_upper",
        "garbage_number",
        "space_in_number",
        "ts_float",
        "ts_not_ms",
        "ts_int64_min",
        "barrier_int64_min",
        "float_col_int64_min",
        "bool_tokens",
        "crlf",
        "bom",
        "blank_line_middle",
        "blank_line_end",
        "ragged_short",
        "ragged_long",
        "ragged_pair",
        "header_only",
        "empty_file",
        "reordered_header",
        "extra_column",
        "symbol_quoted",
        "symbol_unicode",
        "symbol_spaces",
    ],
)
def test_anomalies_fall_back_to_the_slow_parser(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _put(tmp_path, f"{name}.csv", _variants()[name])
    calls = _spy_slow(monkeypatch)
    read_raw_csv(path)
    assert calls == [path]


def test_symbol_stays_text_with_leading_zeros_and_spaces(tmp_path: Path) -> None:
    zeros = _put(tmp_path, "z.csv", _variants()["symbol_leading_zeros"])
    fast = _assert_same(zeros)
    assert fast.frame["symbol"].tolist() == ["007"] * 3
    assert str(fast.frame["symbol"].dtype) == "string"
    spaced = _assert_same(_put(tmp_path, "s.csv", _variants()["symbol_spaces"]))
    assert spaced.frame["symbol"].tolist() == [" BTC", "BTC ", "BTC"]


def test_timestamp_is_strict_int64_ms_utc(tmp_path: Path) -> None:
    raw = _assert_same(_put(tmp_path, "a.csv", _variants()["clean"]))
    assert str(raw.frame["timestamp"].dtype) == "datetime64[ms, UTC]"
    assert raw.frame["timestamp"].iloc[0] == pd.Timestamp(T0, unit="ms", tz="UTC")
    for name in ("ts_float", "ts_not_ms", "empty_timestamp", "ts_int64_min"):
        diff = _assert_same(_put(tmp_path, f"{name}.csv", _variants()[name])).schema_diff
        assert diff.critical, name


def test_float_parsing_is_bit_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    scaled = rng.uniform(-1, 1, 3000) * 10.0 ** rng.integers(-20, 20, 3000)
    tokens = [repr(float(v)) for v in scaled]
    tokens += [f"{v:.17g}" for v in rng.random(3000)]
    lines = [
        _line(i, open=tokens[i], high=tokens[-i - 1], close=tokens[(i * 7) % len(tokens)])
        for i in range(len(tokens))
    ]
    path = _put(tmp_path, "floats.csv", _csv(*lines))
    _assert_same(path)


def test_load_raw_fast_and_slow_datasets_equal(tmp_path: Path) -> None:
    for name in ("clean", "nan_token", "symbol_spaces", "empty_cell", "sample_full"):
        _put(tmp_path, f"2026-10-01/{name}.csv", _variants()[name])
    fast = load_raw(tmp_path, fast=True)
    slow = load_raw(tmp_path, fast=False)
    pd.testing.assert_frame_equal(fast.frame, slow.frame, check_exact=True)
    assert fast.schema_diff == slow.schema_diff
    assert [(f.name, f.rows, f.dtypes) for f in fast.files] == [
        (f.name, f.rows, f.dtypes) for f in slow.files
    ]


# ------------------------------------------------------------------ блокировка


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permission bits")
def test_lock_is_recursive(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    files = [
        _put(raw, "top.csv", _csv(_line(0))),
        _put(raw, "d1/A.csv", _csv(_line(0))),
        _put(raw, "d1/deeper/B.csv", _csv(_line(0))),
        _put(raw, "d2/note.txt", b"x"),
    ]
    dirs = [raw, raw / "d1", raw / "d1" / "deeper", raw / "d2"]
    try:
        lock_raw_dir(raw)
        assert {p.stat().st_mode & 0o777 for p in files} == {0o444}
        assert {d.stat().st_mode & 0o777 for d in dirs} == {0o555}
        with pytest.raises(PermissionError):
            (raw / "d1" / "deeper" / "new.csv").write_text("x", encoding="utf-8")
        assert len(load_raw(raw).frame) == 3
    finally:
        for d in sorted(dirs, key=lambda x: len(x.parts)):
            d.chmod(0o755)
        for p in files:
            p.chmod(0o644)


def test_lock_rejects_nested_symlink_without_touching_anything(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _put(raw, "d/A.csv", _csv(_line(0)))
    target = _put(tmp_path, "t.csv", _csv(_line(0)))
    (raw / "d" / "l.csv").symlink_to(target)
    with pytest.raises(DataValidationError, match="symlink"):
        lock_raw_dir(raw)
    assert (raw / "d" / "A.csv").stat().st_mode & 0o777 != 0o444
    assert target.stat().st_mode & 0o777 != 0o444


def test_ensure_not_in_raw_covers_nested_paths(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _put(raw, "d/A.csv", _csv(_line(0)))
    with pytest.raises(DataValidationError):
        raw_module.ensure_not_in_raw(raw / "d" / "deep" / "out.json", raw)
    raw_module.ensure_not_in_raw(tmp_path / "out" / "m.json", raw)


# ------------------------------------------------------------------ проверка поставки


def _delivery(tmp_path: Path) -> tuple[Path, Path, dict[str, Path]]:
    """Дерево поставки: <root>/raw/marketscreener/<day>/<SYM>.csv + sha256sums."""
    root = tmp_path / "delivery"
    raw = root / "raw" / "marketscreener"
    files = {
        "2026-10-01/A.csv": _put(raw, "2026-10-01/A.csv", _csv(_line(0, "A"))),
        "2026-10-01/B.csv": _put(raw, "2026-10-01/B.csv", _csv(_line(0, "B"))),
        "2026-10-02/A.csv": _put(raw, "2026-10-02/A.csv", _csv(_line(1, "A"))),
    }
    sums = root / "manifests" / "sha256sums.txt"
    sums.parent.mkdir(parents=True)
    sums.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  raw/marketscreener/{rel}\n"
            for rel, p in sorted(files.items())
        ),
        encoding="utf-8",
    )
    return raw, sums, files


def test_verify_shipped_ok_with_normalised_paths(tmp_path: Path) -> None:
    raw, sums, _ = _delivery(tmp_path)
    report = verify_shipped(raw, sums)
    assert report.passed
    assert (report.checked, report.ok) == (3, 3)
    link = tmp_path / "data_raw"
    link.symlink_to(raw, target_is_directory=True)
    assert verify_shipped(link, sums).passed


def test_verify_shipped_catches_changed_byte_missing_and_extra(tmp_path: Path) -> None:
    raw, sums, files = _delivery(tmp_path)
    data = bytearray(files["2026-10-01/B.csv"].read_bytes())
    data[-3] ^= 0x01
    files["2026-10-01/B.csv"].write_bytes(bytes(data))
    changed = verify_shipped(raw, sums)
    assert not changed.passed
    assert changed.mismatched == ["raw/marketscreener/2026-10-01/B.csv"]
    files["2026-10-01/B.csv"].unlink()
    missing = verify_shipped(raw, sums)
    assert missing.missing == ["raw/marketscreener/2026-10-01/B.csv"]
    _put(raw, "2026-10-03/C.csv", _csv(_line(2, "C")))
    extra = verify_shipped(raw, sums)
    assert extra.extra == ["2026-10-03/C.csv"]
    assert not extra.passed


def test_parse_sha256sums_errors() -> None:
    sha = "a" * 64
    assert parse_sha256sums(f"{sha}  x/y.csv\n\n{sha} *z.csv\n") == {"x/y.csv": sha, "z.csv": sha}
    for bad in ("nonsense\n", f"{sha[:-1]}  x.csv\n", f"{sha}  x.csv\n{sha}  x.csv\n"):
        with pytest.raises(DataValidationError):
            parse_sha256sums(bad)


def _cli(raw: Path, sums: Path) -> tuple[int, str]:
    result = runner.invoke(
        app, ["data", "verify-shipped", "--raw-dir", str(raw), "--sums", str(sums)]
    )
    return result.exit_code, result.output


def test_cli_verify_shipped(tmp_path: Path) -> None:
    raw, sums, files = _delivery(tmp_path)
    code, output = _cli(raw, sums)
    assert code == 0
    assert output.strip() == "3 OK"
    files["2026-10-02/A.csv"].write_bytes(b"changed")
    code, output = _cli(raw, sums)
    assert code == 1
    assert "mismatch: raw/marketscreener/2026-10-02/A.csv" in output
    files["2026-10-02/A.csv"].unlink()
    code, output = _cli(raw, sums)
    assert code == 1
    assert "missing: raw/marketscreener/2026-10-02/A.csv" in output
    assert _cli(raw, tmp_path / "nope.txt")[0] == 1


def test_cli_manifest_on_nested_layout(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _put(raw, "d1/A.csv", _csv(_line(0)))
    _put(raw, "d2/A.csv", _csv(_line(1)))
    out = tmp_path / "m.json"
    result = runner.invoke(app, ["data", "manifest", "--raw-dir", str(raw), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "OK 2 files 2 rows" in result.stdout
    assert '"name": "d1/A.csv"' in out.read_text(encoding="utf-8")
