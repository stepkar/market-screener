"""Манифест датасета: детерминизм, независимый пересчёт, обнаружение подмены."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import pytest

import ms_trend.data.dataset_manifest as module
import ms_trend.data.raw as raw_module
from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import RAW_COLUMNS
from ms_trend.data.dataset_manifest import (
    DatasetManifest,
    RawDataChangedError,
    build_manifest,
    iso_utc_ms,
    manifest_json,
    verify_raw_unchanged,
    write_manifest,
)

FIXTURE = Path(__file__).resolve().parents[3] / "fixtures" / "raw" / "sample_minutes.csv"
HEADER = ",".join(RAW_COLUMNS)
T0 = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)
T1 = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.UTC)
SHA = "c" * 40


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "sample_minutes.csv").write_bytes(FIXTURE.read_bytes())
    return directory


def _build(raw_dir: Path, created_at: dt.datetime = T0) -> DatasetManifest:
    return build_manifest(raw_dir, created_at=created_at, code_version=SHA)


def test_deterministic_bytes(raw_dir: Path) -> None:
    first = manifest_json(_build(raw_dir))
    second = manifest_json(_build(raw_dir))
    assert first == second
    assert first.endswith("}\n")
    assert json.loads(first)["created_at"] == "2026-12-08T12:00:00.000Z"
    assert json.loads(first)["code_version"] == SHA


def test_default_created_at_and_code_version(raw_dir: Path) -> None:
    manifest = build_manifest(raw_dir)
    assert manifest.created_at.endswith("Z")
    assert manifest.code_version == "unknown" or len(manifest.code_version) == 40
    naive = build_manifest(raw_dir, created_at=dt.datetime(2026, 1, 1, 3, 0), code_version="x")
    assert naive.created_at == "2026-01-01T03:00:00.000Z"
    shifted = build_manifest(
        raw_dir,
        created_at=dt.datetime(2026, 1, 1, 3, 0, tzinfo=dt.timezone(dt.timedelta(hours=3))),
        code_version="x",
    )
    assert shifted.created_at == "2026-01-01T00:00:00.000Z"


def test_values_match_independent_computation(raw_dir: Path) -> None:
    manifest = _build(raw_dir)
    path = raw_dir / "sample_minutes.csv"
    payload = path.read_bytes()
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    (entry,) = manifest.files
    assert entry.name == "sample_minutes.csv"
    assert entry.sha256 == hashlib.sha256(payload).hexdigest()
    assert entry.size_bytes == len(payload)
    assert entry.rows == len(rows) == payload.count(b"\n") - 1
    assert entry.columns == list(RAW_COLUMNS)
    assert list(entry.dtypes) == list(RAW_COLUMNS)
    by_symbol: dict[str, list[int]] = {}
    for row in rows:
        by_symbol.setdefault(row[1], []).append(int(row[0]))
    assert [s.symbol for s in manifest.symbols] == sorted(by_symbol)
    for sym in manifest.symbols:
        stamps = by_symbol[sym.symbol]
        assert sym.rows == len(stamps)
        assert sym.first_ts == iso_utc_ms(min(stamps))
        assert sym.last_ts == iso_utc_ms(max(stamps))
    all_ts = [t for stamps in by_symbol.values() for t in stamps]
    assert manifest.period is not None
    assert manifest.period.start == iso_utc_ms(min(all_ts))
    assert manifest.period.end == iso_utc_ms(max(all_ts))
    assert sum(s.rows for s in manifest.symbols) == len(rows)
    assert manifest.schema_diff.is_clean
    assert manifest.schema_actual.columns == list(RAW_COLUMNS)
    assert manifest.source == "static_csv"
    assert manifest.manifest_version == 1


def test_iso_utc_ms() -> None:
    assert iso_utc_ms(1767225600000) == "2026-01-01T00:00:00.000Z"
    assert iso_utc_ms(1767225600123) == "2026-01-01T00:00:00.123Z"


def test_write_idempotent_and_modulo_volatile(raw_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "m" / "dataset-manifest.json"
    assert write_manifest(_build(raw_dir), out, raw_dir=raw_dir) is True
    before = out.read_bytes()
    assert write_manifest(_build(raw_dir, T1), out, raw_dir=raw_dir) is False
    assert out.read_bytes() == before
    assert out.stat().st_mode & 0o777 == 0o644
    assert [p.name for p in out.parent.iterdir()] == ["dataset-manifest.json"]
    assert verify_raw_unchanged(out, raw_dir).files[0].name == "sample_minutes.csv"


def test_flipped_byte_detected(raw_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "dataset-manifest.json"
    write_manifest(_build(raw_dir), out, raw_dir=raw_dir)
    before = out.read_bytes()
    path = raw_dir / "sample_minutes.csv"
    data = bytearray(path.read_bytes())
    data[200] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(RawDataChangedError, match=r"changed: sample_minutes\.csv"):
        verify_raw_unchanged(out, raw_dir)
    with pytest.raises(RawDataChangedError, match="expected sha256"):
        write_manifest(_build(raw_dir, T1), out, raw_dir=raw_dir)
    assert out.read_bytes() == before


def test_added_and_missing_files_detected(raw_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "dataset-manifest.json"
    write_manifest(_build(raw_dir), out, raw_dir=raw_dir)
    extra = raw_dir / "extra.csv"
    extra.write_text(HEADER + "\n", encoding="utf-8")
    with pytest.raises(RawDataChangedError, match=r"added: extra\.csv"):
        verify_raw_unchanged(out, raw_dir)
    with pytest.raises(RawDataChangedError, match=r"added: extra\.csv"):
        write_manifest(_build(raw_dir, T1), out, raw_dir=raw_dir)
    extra.unlink()
    (raw_dir / "sample_minutes.csv").unlink()
    with pytest.raises(RawDataChangedError, match=r"missing: sample_minutes\.csv"):
        verify_raw_unchanged(out, raw_dir)


def test_bad_manifest_file(raw_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "bad.json"
    out.write_text("{not json", encoding="utf-8")
    with pytest.raises(DataValidationError, match="cannot read dataset manifest"):
        verify_raw_unchanged(out, raw_dir)
    with pytest.raises(DataValidationError, match="cannot read dataset manifest"):
        write_manifest(_build(raw_dir), out, raw_dir=raw_dir)
    with pytest.raises(DataValidationError, match="cannot read dataset manifest"):
        verify_raw_unchanged(tmp_path / "absent.json", raw_dir)


def test_write_inside_raw_rejected(raw_dir: Path, tmp_path: Path) -> None:
    manifest = _build(raw_dir)
    with pytest.raises(DataValidationError, match="inside the raw"):
        write_manifest(manifest, raw_dir / "m.json", raw_dir=raw_dir)
    sneaky = raw_dir / "sub" / ".." / "m.json"
    with pytest.raises(DataValidationError, match="inside the raw"):
        write_manifest(manifest, sneaky, raw_dir=raw_dir)
    link = tmp_path / "link"
    link.symlink_to(raw_dir, target_is_directory=True)
    with pytest.raises(DataValidationError, match="inside the raw"):
        write_manifest(manifest, link / "m.json", raw_dir=raw_dir)
    assert sorted(p.name for p in raw_dir.iterdir()) == ["sample_minutes.csv"]


def test_multi_file_manifest_sorted_and_mixed(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    cols = [c for c in RAW_COLUMNS if c != "signal_barrier"]
    (directory / "b.csv").write_text(
        ",".join(cols) + "\n1767225660000,ETH,0.5,1,2,0.5,1.5,3\n", encoding="utf-8"
    )
    (directory / "a.csv").write_text(
        HEADER + "\n1767225600000,BTC,0.5,1,2,0.5,1.5,3,1\n1767225720000,ETH,0.5,1,2,0.5,1.5,3,1\n",
        encoding="utf-8",
    )
    manifest = _build(directory)
    assert [f.name for f in manifest.files] == ["a.csv", "b.csv"]
    assert [(s.symbol, s.rows) for s in manifest.symbols] == [("BTC", 1), ("ETH", 2)]
    eth = manifest.symbols[1]
    assert eth.first_ts == iso_utc_ms(1767225660000)
    assert eth.last_ts == iso_utc_ms(1767225720000)
    assert manifest.schema_actual.columns == list(RAW_COLUMNS)
    assert manifest.schema_diff.messages == ["b.csv: missing column: signal_barrier"]
    assert manifest_json(manifest) == manifest_json(_build(directory))


def test_dtype_mixed_across_files(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "a.csv").write_text(
        HEADER + "\n1767225600000,BTC,0.5,1,2,0.5,1.5,3,1\n", encoding="utf-8"
    )
    (directory / "b.csv").write_text(
        HEADER + "\n1767225660000,BTC,x,1,2,0.5,1.5,3,1\n", encoding="utf-8"
    )
    manifest = _build(directory)
    assert manifest.schema_actual.dtypes["rd_value"] == "mixed"
    assert manifest.schema_diff.non_numeric_values == {"rd_value": 1}


def test_empty_symbol_and_header_only(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "a.csv").write_text(
        HEADER + "\n1767225600000,,0.5,1,2,0.5,1.5,3,1\n1767225660000,BTC,0.5,1,2,0.5,1.5,3,1\n",
        encoding="utf-8",
    )
    manifest = _build(directory)
    assert [s.symbol for s in manifest.symbols] == ["BTC"]
    assert any("empty symbol" in m for m in manifest.schema_diff.messages)
    (directory / "a.csv").write_text(HEADER + "\n", encoding="utf-8")
    empty = _build(directory)
    assert empty.symbols == []
    assert empty.period is None


def test_critical_timestamps_do_not_break_manifest(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "a.csv").write_text(
        HEADER + "\n1767225600,BTC,0.5,1,2,0.5,1.5,3,1\nabc,BTC,0.5,1,2,0.5,1.5,3,1\n",
        encoding="utf-8",
    )
    manifest = _build(directory)
    assert manifest.schema_diff.critical
    assert manifest.symbols[0].rows == 2
    assert manifest.symbols[0].first_ts is None
    assert manifest.period is None


def test_missing_timestamp_column(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "a.csv").write_text("symbol,close\nBTC,1\n", encoding="utf-8")
    manifest = _build(directory)
    assert manifest.symbols == []
    assert manifest.schema_diff.critical


def test_build_manifest_fails_when_file_changes_during_parse(
    raw_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_load = raw_module.load_raw

    def mutating_load(paths: object) -> object:
        result = real_load(paths)  # type: ignore[arg-type]
        with (raw_dir / "sample_minutes.csv").open("ab") as handle:
            handle.write(b"\n")
        return result

    monkeypatch.setattr(module, "load_raw", mutating_load, raising=True)
    with pytest.raises(RawDataChangedError, match="changed while building"):
        _build(raw_dir)
