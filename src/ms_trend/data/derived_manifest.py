"""Manifest of a derived dataset (architecture section 4.4): inputs and outputs by SHA-256.

Shared by every derived dataset (clean bars, sampler index, labels, features). The manifest
records what a dataset was built from (``inputs``), how (``params``, ``code_version``), what it
contains (``outputs``) and what was dropped (``excluded`` by reason).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from ms_trend.core.errors import DataValidationError

_MANIFEST_MODE: Final = 0o644
_CHUNK_BYTES: Final = 1 << 20


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DerivedInput(_Frozen):
    """One input file (raw CSV or upstream derived file)."""

    name: str
    sha256: str
    size_bytes: int


class DerivedOutput(_Frozen):
    """One output file; ``path`` is relative to the dataset directory (POSIX separators)."""

    path: str
    role: str
    sha256: str
    rows: int


class DerivedManifest(_Frozen):
    """Derived dataset manifest, version 1."""

    manifest_version: Literal[1]
    name: str
    version: str
    inputs: list[DerivedInput]
    params: dict[str, Any]
    code_version: str
    outputs: list[DerivedOutput]
    excluded: dict[str, int]
    created_at: str
    details: dict[str, Any] = {}


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def derived_manifest_json(manifest: DerivedManifest) -> str:
    """Canonical JSON text: sorted keys, 2-space indent, trailing newline."""
    data = manifest.model_dump(mode="json")
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def read_derived_manifest(path: Path) -> DerivedManifest:
    """Load and validate a derived manifest."""
    try:
        return DerivedManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError) as exc:
        msg = f"cannot read derived manifest {path}: {exc}"
        raise DataValidationError(msg) from exc


def _volatile_free(manifest: DerivedManifest) -> str:
    return derived_manifest_json(manifest.model_copy(update={"created_at": "", "code_version": ""}))


def write_derived_manifest(manifest: DerivedManifest, out: Path) -> bool:
    """Atomically write ``manifest``; return False when an equal manifest is already there.

    ``created_at`` and ``code_version`` do not count when comparing, so a repeated run on the
    same inputs leaves the file (and the git tree) untouched.
    """
    if out.exists():
        existing = read_derived_manifest(out)
        if _volatile_free(existing) == _volatile_free(manifest):
            return False
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(derived_manifest_json(manifest))
        tmp = Path(tmp_name)
        tmp.chmod(_MANIFEST_MODE)
        tmp.replace(out)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return True


def verify_outputs(manifest: DerivedManifest, directory: Path) -> None:
    """Raise ``DataValidationError`` when an output file is missing or its SHA-256 differs."""
    problems: list[str] = []
    for output in manifest.outputs:
        path = directory / output.path
        if not path.is_file():
            problems.append(f"missing: {output.path}")
        elif sha256_file(path) != output.sha256:
            problems.append(f"changed: {output.path}")
    if problems:
        msg = f"derived dataset {manifest.name}-{manifest.version} differs from its manifest:\n"
        raise DataValidationError(msg + "\n".join(problems))
