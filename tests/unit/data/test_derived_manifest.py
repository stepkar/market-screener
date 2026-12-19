"""Derived dataset manifest: canonical JSON, atomic idempotent write, output verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ms_trend.core.errors import DataValidationError
from ms_trend.data.derived_manifest import (
    DerivedInput,
    DerivedManifest,
    DerivedOutput,
    derived_manifest_json,
    read_derived_manifest,
    sha256_file,
    verify_outputs,
    write_derived_manifest,
)


def make(*, created_at: str = "2026-12-08T12:00:00.000Z", sha: str = "a" * 64) -> DerivedManifest:
    return DerivedManifest(
        manifest_version=1,
        name="demo",
        version="v1",
        inputs=[DerivedInput(name="raw.csv", sha256="b" * 64, size_bytes=3)],
        params={"k": 1, "nested": {"z": [1, 2]}},
        code_version="abc",
        outputs=[DerivedOutput(path="x.parquet", role="bars", sha256=sha, rows=2)],
        excluded={"reason": 1},
        created_at=created_at,
    )


def test_json_is_canonical_and_round_trips(tmp_path: Path) -> None:
    manifest = make()
    text = derived_manifest_json(manifest)
    assert text.endswith("}\n")
    assert text.index('"code_version"') < text.index('"created_at"') < text.index('"version"')
    path = tmp_path / "m.json"
    assert write_derived_manifest(manifest, path) is True
    assert path.read_text(encoding="utf-8") == text
    assert read_derived_manifest(path) == manifest
    assert path.stat().st_mode & 0o777 == 0o644


def test_write_is_idempotent_ignoring_volatile_fields(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "m.json"
    assert write_derived_manifest(make(), path) is True
    before = path.read_bytes()
    later = make(created_at="2027-01-01T00:00:00.000Z").model_copy(update={"code_version": "zzz"})
    assert write_derived_manifest(later, path) is False
    assert path.read_bytes() == before
    assert write_derived_manifest(make(sha="c" * 64), path) is True
    assert read_derived_manifest(path).outputs[0].sha256 == "c" * 64
    assert [p.name for p in path.parent.iterdir()] == ["m.json"]


def test_failed_write_leaves_no_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self: Path, mode: int) -> None:
        msg = "chmod failed"
        raise OSError(msg)

    monkeypatch.setattr(Path, "chmod", boom)
    with pytest.raises(OSError, match="chmod failed"):
        write_derived_manifest(make(), tmp_path / "m.json")
    assert list(tmp_path.iterdir()) == []


def test_read_rejects_garbage(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    for text in ("not json", '{"name": "x"}'):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(DataValidationError, match="cannot read derived manifest"):
            read_derived_manifest(path)
    with pytest.raises(DataValidationError, match="cannot read derived manifest"):
        read_derived_manifest(tmp_path / "missing.json")


def test_verify_outputs(tmp_path: Path) -> None:
    data = b"hello"
    (tmp_path / "x.parquet").write_bytes(data)
    assert sha256_file(tmp_path / "x.parquet") == hashlib.sha256(data).hexdigest()
    good = make(sha=hashlib.sha256(data).hexdigest())
    verify_outputs(good, tmp_path)
    with pytest.raises(DataValidationError, match=r"changed: x\.parquet"):
        verify_outputs(make(), tmp_path)
    (tmp_path / "x.parquet").unlink()
    with pytest.raises(DataValidationError, match=r"missing: x\.parquet"):
        verify_outputs(good, tmp_path)
