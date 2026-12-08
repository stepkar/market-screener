"""Read-only loader for raw minute CSV files and schema diagnostics.

The loader never sorts, deduplicates, strips, repairs or writes anything: raw data stays
exactly as delivered, and every deviation from the expected schema is reported in a
:class:`SchemaDiff`.
"""

from __future__ import annotations

import csv
import math
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import RAW_COLUMNS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_EXPECTED_DTYPES: Final[tuple[str, ...]] = (
    "int64",
    "string",
    "float64",
    "float64",
    "float64",
    "float64",
    "float64",
    "float64",
    "int64",
)
EXPECTED_RAW_SCHEMA: Final[Mapping[str, str]] = dict(
    zip(RAW_COLUMNS, _EXPECTED_DTYPES, strict=True)
)
if tuple(EXPECTED_RAW_SCHEMA) != tuple(RAW_COLUMNS):  # pragma: no cover - import-time guard
    _msg = "EXPECTED_RAW_SCHEMA key order must equal RAW_COLUMNS"
    raise AssertionError(_msg)

CRITICAL_COLUMNS: Final = frozenset(RAW_COLUMNS) - {"signal_barrier"}
TIMESTAMP_COLUMN: Final = "timestamp"
EPOCH_MS_MIN: Final = 10**12
EPOCH_MS_MAX: Final = 10**13  # exclusive

_INT_RE: Final = re.compile(r"^[+-]?\d+$", re.ASCII)
_FLOAT_RE: Final = re.compile(
    r"^(?:[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:nan|inf|infinity))$",
    re.IGNORECASE | re.ASCII,
)
# int64 min is reserved: it is the NaT sentinel of numpy datetimes.
_INT64_MIN: Final = -(2**63) + 1
_INT64_MAX: Final = 2**63 - 1
_READ_ONLY_FILE: Final = 0o444
_READ_ONLY_DIR: Final = 0o555


class SchemaDiff(BaseModel):
    """Deviations of a raw file (or dataset) from the expected schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    missing_columns: list[str] = []
    unexpected_columns: list[str] = []
    order_mismatch: bool = False
    dtype_mismatch: dict[str, dict[str, str]] = {}
    non_numeric_values: dict[str, int] = {}
    empty_values: dict[str, int] = {}
    timestamp_not_epoch_ms: int = 0
    ragged_rows: int = 0
    critical: bool = False
    messages: list[str] = []

    @property
    def is_clean(self) -> bool:
        """True when there is nothing to report."""
        return not self.messages


@dataclass(frozen=True, eq=False)
class RawFile:
    """One loaded raw CSV: metadata, schema diff and the typed frame (file row order)."""

    name: str
    columns: tuple[str, ...]
    dtypes: dict[str, str]
    rows: int
    schema_diff: SchemaDiff
    frame: pd.DataFrame


@dataclass(frozen=True, eq=False)
class RawDataset:
    """All raw files concatenated in name order plus the aggregated schema diff."""

    frame: pd.DataFrame
    files: tuple[RawFile, ...]
    schema_diff: SchemaDiff


def _parse_int(token: str) -> int | None:
    if not _INT_RE.fullmatch(token):
        return None
    value = int(token)
    return value if _INT64_MIN <= value <= _INT64_MAX else None


def infer_dtype(values: Sequence[str]) -> str:
    """Infer ``int64`` / ``float64`` / ``string`` from raw cell texts, ignoring empty cells.

    Independent of the pandas version. ``nan`` / ``inf`` tokens count as ``float64``.
    No non-empty values -> ``string``. For the ``symbol`` column the expected dtype
    ``string`` accepts any inferred dtype (symbols may look numeric).
    """
    present = [v for v in values if v != ""]
    if not present:
        return "string"
    if all(_parse_int(v) is not None for v in present):
        return "int64"
    if all(_FLOAT_RE.fullmatch(v) for v in present):
        return "float64"
    return "string"


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        msg = f"symlinks are not allowed in raw data: {path}"
        raise DataValidationError(msg)


def list_raw_files(raw_dir: Path, *, allow_empty: bool = False) -> list[Path]:
    """Non-recursive ``*.csv`` files of ``raw_dir`` sorted by name.

    Symlinks are errors; no files is an error unless ``allow_empty``.
    """
    if not raw_dir.is_dir():
        msg = f"raw directory not found: {raw_dir}"
        raise DataValidationError(msg)
    found: list[Path] = []
    for entry in raw_dir.iterdir():
        if not entry.name.lower().endswith(".csv"):
            continue
        _reject_symlink(entry)
        if entry.is_file():
            found.append(entry)
    if not found and not allow_empty:
        msg = f"no *.csv files in {raw_dir}"
        raise DataValidationError(msg)
    return sorted(found, key=lambda p: p.name.encode("utf-8"))


def _count_bad(values: Sequence[str], *, int_only: bool) -> int:
    if int_only:  # tokens that do not parse to a usable int64 (incl. overflow / NaT sentinel)
        return sum(1 for v in values if v != "" and _parse_int(v) is None)
    return sum(1 for v in values if v != "" and not _FLOAT_RE.fullmatch(v))


def _dtype_compatible(expected: str, actual: str) -> bool:
    return expected in {"string", actual} or (expected == "float64" and actual == "int64")


def _column_checks(
    cells: Mapping[str, Sequence[str]],
) -> tuple[dict[str, dict[str, str]], dict[str, int], dict[str, int]]:
    """Per expected column: dtype mismatches, non-numeric counts and empty-cell counts."""
    dtype_mismatch: dict[str, dict[str, str]] = {}
    non_numeric: dict[str, int] = {}
    empty: dict[str, int] = {}
    for col in RAW_COLUMNS:
        if col not in cells:
            continue
        values = cells[col]
        expected = EXPECTED_RAW_SCHEMA[col]
        n_empty = sum(1 for v in values if v == "")
        if n_empty:
            empty[col] = n_empty
        if expected == "string":
            continue
        actual = infer_dtype(values)
        if n_empty < len(values) and not _dtype_compatible(expected, actual):
            dtype_mismatch[col] = {"expected": expected, "actual": actual}
        bad = _count_bad(values, int_only=col == TIMESTAMP_COLUMN)
        if bad:
            non_numeric[col] = bad
    return dtype_mismatch, non_numeric, empty


def _count_not_epoch_ms(cells: Mapping[str, Sequence[str]]) -> int:
    count = 0
    for token in cells.get(TIMESTAMP_COLUMN, ()):
        parsed = _parse_int(token)
        if parsed is not None and not EPOCH_MS_MIN <= parsed < EPOCH_MS_MAX:
            count += 1
    return count


def _build_diff(
    columns: Sequence[str],
    cells: Mapping[str, Sequence[str]],
    *,
    ragged: int,
    has_header: bool,
    n_rows: int,
) -> SchemaDiff:
    messages: list[str] = []
    critical = not has_header
    if not has_header:
        messages.append("empty file: no header")
    missing = [c for c in RAW_COLUMNS if c not in columns]
    for col in missing:
        if col in CRITICAL_COLUMNS:
            messages.append(f"missing critical column: {col}")
            critical = True
        else:
            messages.append(f"missing column: {col}")
    unexpected = [c for c in columns if c not in EXPECTED_RAW_SCHEMA]
    messages.extend(f"unexpected column: {c}" for c in unexpected)
    common = [c for c in columns if c in EXPECTED_RAW_SCHEMA]
    order_mismatch = common != [c for c in RAW_COLUMNS if c in common]
    if order_mismatch:
        messages.append(f"column order differs from expected: {','.join(common)}")

    dtype_mismatch, non_numeric, empty = _column_checks(cells)
    not_ms = _count_not_epoch_ms(cells)
    messages.extend(
        f"dtype mismatch in {c}: expected {m['expected']}, actual {m['actual']}"
        for c, m in dtype_mismatch.items()
    )
    messages.extend(f"non-numeric values in {c}: {n}" for c, n in non_numeric.items())
    messages.extend(f"empty values in {c}: {n}" for c, n in empty.items())
    if not_ms:
        messages.append(f"timestamp not epoch milliseconds: {not_ms} rows")
    if ragged:
        messages.append(f"rows with wrong number of cells: {ragged}")
    if has_header and n_rows == 0:
        messages.append("no data rows")

    critical = (
        critical
        or non_numeric.get(TIMESTAMP_COLUMN, 0) > 0
        or empty.get(TIMESTAMP_COLUMN, 0) > 0
        or not_ms > 0
        or ragged > 0
    )
    return SchemaDiff(
        missing_columns=missing,
        unexpected_columns=unexpected,
        order_mismatch=order_mismatch,
        dtype_mismatch=dtype_mismatch,
        non_numeric_values=non_numeric,
        empty_values=empty,
        timestamp_not_epoch_ms=not_ms,
        ragged_rows=ragged,
        critical=critical,
        messages=messages,
    )


def _timestamp_series(values: Sequence[str]) -> pd.Series:
    nat = np.iinfo(np.int64).min
    ints = np.array([nat if (p := _parse_int(v)) is None else p for v in values], dtype=np.int64)
    naive = pd.Series(ints.view("datetime64[ms]"))
    return naive.dt.tz_localize("UTC")


def _typed_column(name: str, values: Sequence[str]) -> pd.Series:
    expected = EXPECTED_RAW_SCHEMA.get(name, "string")
    if name == TIMESTAMP_COLUMN:
        return _timestamp_series(values)
    if expected == "int64":
        ints = [_parse_int(v) for v in values]
        if all(i is not None for i in ints):
            return pd.Series(np.array(ints, dtype=np.int64))
    if expected in {"int64", "float64"}:
        floats = [float(v) if _FLOAT_RE.fullmatch(v) else math.nan for v in values]
        return pd.Series(np.array(floats, dtype=np.float64))
    return pd.Series(list(values), dtype="string")


def read_raw_csv(path: Path) -> RawFile:
    """Read one raw CSV without sorting, deduplication, stripping or repair."""
    _reject_symlink(path)
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        msg = f"cannot read raw file {path}: {exc}"
        raise DataValidationError(msg) from exc

    has_header = bool(header)
    columns = tuple(header) if header else ()
    if len(set(columns)) != len(columns):
        msg = f"duplicate column names in {path.name}"
        raise DataValidationError(msg)

    width = len(columns)
    ragged = 0
    cells: dict[str, list[str]] = {c: [] for c in columns}
    for row in rows:
        if len(row) != width:
            ragged += 1
            row = [*row, *([""] * width)][:width]  # noqa: PLW2901  # pad / truncate, counted
        for col, value in zip(columns, row, strict=True):
            cells[col].append(value)

    diff = _build_diff(columns, cells, ragged=ragged, has_header=has_header, n_rows=len(rows))
    frame = pd.DataFrame({c: _typed_column(c, cells[c]) for c in columns})
    dtypes = {c: infer_dtype(cells[c]) for c in columns}
    return RawFile(
        name=path.name,
        columns=columns,
        dtypes=dtypes,
        rows=len(rows),
        schema_diff=diff,
        frame=frame,
    )


def _merge_dtype_mismatch(diffs: Sequence[SchemaDiff]) -> dict[str, dict[str, str]]:
    merged: dict[str, dict[str, str]] = {}
    for diff in diffs:
        for col, entry in diff.dtype_mismatch.items():
            if col not in merged:
                merged[col] = dict(entry)
            elif merged[col]["actual"] != entry["actual"]:
                merged[col]["actual"] = "mixed"
    return {c: merged[c] for c in RAW_COLUMNS if c in merged}


def _sum_counts(counts: Sequence[Mapping[str, int]]) -> dict[str, int]:
    total: dict[str, int] = {}
    for item in counts:
        for col, n in item.items():
            total[col] = total.get(col, 0) + n
    return {c: total[c] for c in RAW_COLUMNS if c in total}


def merge_diffs(items: Sequence[tuple[str, SchemaDiff]]) -> SchemaDiff:
    """Aggregate per-file diffs (given in file-name order); messages are prefixed by file name."""
    diffs = [d for _, d in items]
    missing_all = {c for d in diffs for c in d.missing_columns}
    unexpected: list[str] = []
    for diff in diffs:
        unexpected.extend(c for c in diff.unexpected_columns if c not in unexpected)
    return SchemaDiff(
        missing_columns=[c for c in RAW_COLUMNS if c in missing_all],
        unexpected_columns=unexpected,
        order_mismatch=any(d.order_mismatch for d in diffs),
        dtype_mismatch=_merge_dtype_mismatch(diffs),
        non_numeric_values=_sum_counts([d.non_numeric_values for d in diffs]),
        empty_values=_sum_counts([d.empty_values for d in diffs]),
        timestamp_not_epoch_ms=sum(d.timestamp_not_epoch_ms for d in diffs),
        ragged_rows=sum(d.ragged_rows for d in diffs),
        critical=any(d.critical for d in diffs),
        messages=[f"{name}: {m}" for name, d in items for m in d.messages],
    )


def load_raw(source: Path | Sequence[Path]) -> RawDataset:
    """Load a raw directory (or explicit files); files are concatenated in name order."""
    paths = list_raw_files(source) if isinstance(source, Path) else list(source)
    if not paths:
        msg = "no raw files given"
        raise DataValidationError(msg)
    paths = sorted(paths, key=lambda p: p.name.encode("utf-8"))
    names = [p.name for p in paths]
    if len(set(names)) != len(names):
        msg = "duplicate raw file names"
        raise DataValidationError(msg)
    files = tuple(read_raw_csv(p) for p in paths)
    frame = pd.concat([f.frame for f in files], ignore_index=True)
    diff = merge_diffs([(f.name, f.schema_diff) for f in files])
    return RawDataset(frame=frame, files=files, schema_diff=diff)


def lock_raw_dir(raw_dir: Path) -> None:
    """Make the raw directory and its files read-only (files 0o444, directory 0o555)."""
    if not raw_dir.is_dir():
        msg = f"raw directory not found: {raw_dir}"
        raise DataValidationError(msg)
    entries = sorted(raw_dir.iterdir())
    for entry in entries:
        _reject_symlink(entry)
    for entry in entries:
        if stat.S_ISREG(entry.stat().st_mode):
            entry.chmod(_READ_ONLY_FILE)
    raw_dir.chmod(_READ_ONLY_DIR)


def ensure_not_in_raw(path: Path, raw_dir: Path) -> None:
    """Raise when ``path`` (after resolving ``..``, symlinks, filesystem case) is in ``raw_dir``."""
    resolved = path.resolve()
    inside = resolved.is_relative_to(raw_dir.resolve())
    if not inside and raw_dir.exists():
        # case-insensitive filesystems: compare the nearest existing ancestors by identity
        inside = any(
            candidate.exists() and candidate.samefile(raw_dir)
            for candidate in (resolved, *resolved.parents)
        )
    if inside:
        msg = f"refusing to write inside the raw data directory: {path}"
        raise DataValidationError(msg)
