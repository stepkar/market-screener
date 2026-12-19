"""Dataset manifest: fingerprint of the raw CSV files, written once and verified later."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError

from ms_trend.core.errors import DataValidationError
from ms_trend.core.vcs import git_sha
from ms_trend.data.raw import (
    EPOCH_MS_MAX,
    EPOCH_MS_MIN,
    EXPECTED_RAW_SCHEMA,
    SchemaDiff,
    ensure_not_in_raw,
    list_raw_files,
    load_raw,
    relative_name,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ms_trend.data.raw import RawFile

_CHUNK_BYTES: Final = 1 << 20
_SHA_PREFIX: Final = 12
_MANIFEST_MODE: Final = 0o644
_EPOCH: Final = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)


class RawDataChangedError(DataValidationError):
    """Raw files differ from the recorded dataset manifest."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FileEntry(_Frozen):
    """One raw file."""

    name: str
    size_bytes: int
    sha256: str
    rows: int
    columns: list[str]
    dtypes: dict[str, str]


class SymbolEntry(_Frozen):
    """Row count and time span of one symbol across all files."""

    symbol: str
    rows: int
    first_ts: str | None
    last_ts: str | None


class Period(_Frozen):
    """Global time span (ISO-8601 UTC, ms, ``Z``)."""

    start: str
    end: str


class SchemaActual(_Frozen):
    """Columns and dtypes observed over all files (``mixed`` where files disagree)."""

    columns: list[str]
    dtypes: dict[str, str]


class DatasetManifest(_Frozen):
    """Dataset manifest, version 1."""

    manifest_version: Literal[1]
    files: list[FileEntry]
    symbols: list[SymbolEntry]
    period: Period | None
    source: Literal["static_csv", "api"]
    created_at: str
    code_version: str
    schema_expected: dict[str, str]
    schema_actual: SchemaActual
    schema_diff: SchemaDiff


def iso_utc_ms(epoch_ms: int) -> str:
    """Format epoch milliseconds as ``YYYY-MM-DDTHH:MM:SS.mmmZ`` without float rounding."""
    moment = _EPOCH + dt.timedelta(milliseconds=epoch_ms)
    return f"{moment:%Y-%m-%dT%H:%M:%S}.{moment.microsecond // 1000:03d}Z"


def file_digest(path: Path) -> tuple[int, str]:
    """Return ``(size_bytes, sha256_hex)`` reading the file in 1 MiB chunks."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def compute_file_entry(path: Path, raw: RawFile) -> FileEntry:
    """Combine the byte fingerprint of ``path`` with the parsed metadata ``raw``."""
    size, sha = file_digest(path)
    return FileEntry(
        name=raw.name,
        size_bytes=size,
        sha256=sha,
        rows=raw.rows,
        columns=list(raw.columns),
        dtypes=dict(raw.dtypes),
    )


def _symbol_entries(frame: pd.DataFrame) -> list[SymbolEntry]:
    """Per-symbol stats; empty symbols are skipped, timestamps outside epoch-ms are ignored."""
    if "symbol" not in frame.columns or "timestamp" not in frame.columns:
        return []
    if not pd.api.types.is_datetime64_any_dtype(frame["timestamp"]):
        return []
    names = frame["symbol"].astype(str).to_numpy()
    naive = frame["timestamp"].dt.tz_localize(None).to_numpy().astype("datetime64[ms]")
    millis = naive.astype(np.int64)
    valid = (millis >= EPOCH_MS_MIN) & (millis < EPOCH_MS_MAX) & ~np.isnat(naive)
    codes, uniques = pd.factorize(names)
    rows = np.bincount(codes, minlength=len(uniques))
    stats = (
        pd.DataFrame({"code": codes[valid], "ts": millis[valid]})
        .groupby("code")["ts"]
        .agg(["min", "max"])
    )
    span = dict(
        zip(
            stats.index.to_numpy().tolist(),
            zip(stats["min"].to_numpy().tolist(), stats["max"].to_numpy().tolist(), strict=True),
            strict=True,
        )
    )
    entries: list[SymbolEntry] = []
    for code in sorted((c for c, u in enumerate(uniques) if u != ""), key=lambda c: uniques[c]):
        first_last = span.get(code)
        entries.append(
            SymbolEntry(
                symbol=str(uniques[code]),
                rows=int(rows[code]),
                first_ts=None if first_last is None else iso_utc_ms(first_last[0]),
                last_ts=None if first_last is None else iso_utc_ms(first_last[1]),
            )
        )
    return entries


def _period(symbols: Sequence[SymbolEntry]) -> Period | None:
    firsts = [s.first_ts for s in symbols if s.first_ts is not None]
    lasts = [s.last_ts for s in symbols if s.last_ts is not None]
    if not firsts or not lasts:
        return None
    return Period(start=min(firsts), end=max(lasts))  # fixed-width ISO sorts chronologically


def _schema_actual(files: Sequence[FileEntry]) -> SchemaActual:
    columns: list[str] = []
    dtypes: dict[str, str] = {}
    for entry in files:
        for col in entry.columns:
            if col not in dtypes:
                columns.append(col)
                dtypes[col] = entry.dtypes[col]
            elif dtypes[col] != entry.dtypes[col]:
                dtypes[col] = "mixed"
    return SchemaActual(columns=columns, dtypes=dtypes)


def build_manifest(
    raw_dir: Path,
    *,
    source: Literal["static_csv", "api"] = "static_csv",
    created_at: dt.datetime | None = None,
    code_version: str | None = None,
) -> DatasetManifest:
    """Fingerprint every ``*.csv`` of ``raw_dir``.

    Same bytes and the same ``created_at`` / ``code_version`` give an identical manifest.
    """
    paths = list_raw_files(raw_dir)
    before = [file_digest(p) for p in paths]
    dataset = load_raw(raw_dir)
    stamp = created_at if created_at is not None else dt.datetime.now(dt.UTC)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=dt.UTC)
    stamp = stamp.astimezone(dt.UTC)
    entries = [compute_file_entry(p, f) for p, f in zip(paths, dataset.files, strict=True)]
    if [(e.size_bytes, e.sha256) for e in entries] != before:
        msg = "raw files changed while building the manifest"
        raise RawDataChangedError(msg)
    symbols = _symbol_entries(dataset.frame)
    diff = dataset.schema_diff
    empty_symbols = (
        int((dataset.frame["symbol"].astype(str) == "").sum()) if "symbol" in dataset.frame else 0
    )
    if empty_symbols:
        diff = diff.model_copy(
            update={
                "messages": [*diff.messages, f"rows with empty symbol excluded: {empty_symbols}"]
            }
        )
    return DatasetManifest(
        manifest_version=1,
        files=entries,
        symbols=symbols,
        period=_period(symbols),
        source=source,
        created_at=stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}Z",
        code_version=git_sha() if code_version is None else code_version,
        schema_expected=dict(EXPECTED_RAW_SCHEMA),
        schema_actual=_schema_actual(entries),
        schema_diff=diff,
    )


def manifest_json(manifest: DatasetManifest) -> str:
    """Canonical JSON text of the manifest (sorted keys, 2-space indent, trailing newline)."""
    data = manifest.model_dump(mode="json")
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _short(sha: str) -> str:
    return sha[:_SHA_PREFIX]


def _diff_files(recorded: Sequence[FileEntry], current: Mapping[str, tuple[int, str]]) -> list[str]:
    """Human-readable differences between recorded entries and current ``(size, sha)``."""
    lines: list[str] = []
    known = {e.name for e in recorded}
    for entry in sorted(recorded, key=lambda e: e.name):
        actual = current.get(entry.name)
        if actual is None:
            lines.append(f"missing: {entry.name} (expected sha256 {_short(entry.sha256)})")
        elif actual != (entry.size_bytes, entry.sha256):
            lines.append(
                f"changed: {entry.name} expected sha256 {_short(entry.sha256)} "
                f"size {entry.size_bytes}, actual sha256 {_short(actual[1])} size {actual[0]}"
            )
    lines.extend(
        f"added: {name} (sha256 {_short(current[name][1])})"
        for name in sorted(current)
        if name not in known
    )
    return lines


def _read_manifest(path: Path) -> DatasetManifest:
    try:
        return DatasetManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError) as exc:
        msg = f"cannot read dataset manifest {path}: {exc}"
        raise DataValidationError(msg) from exc


def _raise_if_changed(manifest: DatasetManifest, current: Mapping[str, tuple[int, str]]) -> None:
    lines = _diff_files(manifest.files, current)
    if lines:
        msg = "raw data changed since the dataset manifest was written:\n" + "\n".join(lines)
        raise RawDataChangedError(msg)


def _current_digests(raw_dir: Path) -> dict[str, tuple[int, str]]:
    return {
        relative_name(p, raw_dir): file_digest(p) for p in list_raw_files(raw_dir, allow_empty=True)
    }


def verify_raw_unchanged(manifest_path: Path, raw_dir: Path) -> DatasetManifest:
    """Return the manifest if every raw file matches it; raise ``RawDataChangedError`` otherwise."""
    manifest = _read_manifest(manifest_path)
    _raise_if_changed(manifest, _current_digests(raw_dir))
    return manifest


def _volatile_free(manifest: DatasetManifest) -> str:
    return manifest_json(manifest.model_copy(update={"created_at": "", "code_version": ""}))


def write_manifest(manifest: DatasetManifest, out: Path, *, raw_dir: Path) -> bool:
    """Atomically write ``manifest`` to ``out``; return False when nothing had to change.

    Refuses paths inside ``raw_dir`` and refuses to touch an existing manifest whose raw
    files no longer match the new one.
    """
    ensure_not_in_raw(out, raw_dir)
    text = manifest_json(manifest)
    if out.exists():
        existing = _read_manifest(out)
        current = {e.name: (e.size_bytes, e.sha256) for e in manifest.files}
        _raise_if_changed(existing, current)
        if _volatile_free(existing) == _volatile_free(manifest):
            return False
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        tmp = Path(tmp_name)
        tmp.chmod(_MANIFEST_MODE)
        tmp.replace(out)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return True


_SUMS_LINE: Final = re.compile(r"^(?P<sha>[0-9a-fA-F]{64}) [ *](?P<path>.+)$")


@dataclass(frozen=True)
class ShippedReport:
    """Result of comparing raw files with the customer's ``shasum -a 256`` list."""

    checked: int
    ok: int
    mismatched: list[str]
    missing: list[str]
    extra: list[str]

    @property
    def passed(self) -> bool:
        """True when every listed file matches and no unlisted file exists."""
        return not (self.mismatched or self.missing or self.extra) and self.checked == self.ok


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse ``<sha256>  <path>`` lines (``shasum -a 256`` / ``sha256sum``) into ``{path: sha}``."""
    sums: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        match = _SUMS_LINE.fullmatch(line)
        if match is None:
            msg = f"sha256sums line {number} is not '<sha256>  <path>': {line[:80]!r}"
            raise DataValidationError(msg)
        path = match["path"].removeprefix("./")
        if path in sums:
            msg = f"sha256sums lists {path} twice (line {number})"
            raise DataValidationError(msg)
        sums[path] = match["sha"].lower()
    return sums


def _match_names(listed: Sequence[str], actual: set[str]) -> dict[str, str | None]:
    """Map each listed path to a name relative to the raw dir (longest matching suffix)."""
    mapping: dict[str, str | None] = {}
    for path in listed:
        parts = path.split("/")
        mapping[path] = next(
            (rest for k in range(len(parts)) if (rest := "/".join(parts[k:])) in actual), None
        )
    return mapping


def verify_shipped(raw_dir: Path, sums_path: Path) -> ShippedReport:
    """Compare every raw file with the customer's SHA-256 list (read-only).

    Paths in the list are relative to the directory that contains ``raw/`` (for example
    ``raw/marketscreener/2026-10-01/A.csv``); they are matched to files of ``raw_dir`` by their
    longest path suffix. Files not listed, listed files not found and changed bytes all fail.
    """
    try:
        text = sums_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"cannot read sha256sums {sums_path}: {exc}"
        raise DataValidationError(msg) from exc
    sums = parse_sha256sums(text)
    files = {relative_name(p, raw_dir): p for p in list_raw_files(raw_dir, allow_empty=True)}
    mapping = _match_names(sorted(sums), set(files))
    mismatched: list[str] = []
    missing: list[str] = []
    seen: set[str] = set()
    ok = 0
    for listed in sorted(sums):
        name = mapping[listed]
        if name is None:
            missing.append(listed)
            continue
        seen.add(name)
        if file_digest(files[name])[1] == sums[listed]:
            ok += 1
        else:
            mismatched.append(listed)
    extra = sorted(set(files) - seen)
    return ShippedReport(
        checked=len(sums), ok=ok, mismatched=mismatched, missing=missing, extra=extra
    )
