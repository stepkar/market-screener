"""Run log: ``runs/<run_id>/`` holds what one ``train`` / ``evaluate`` run did (architecture §13).

A run directory has ``run.json`` (kind, time, git sha, environment, config hashes, inputs, outputs,
a metrics summary) and the files the run produced for it (``evaluation.json``, ``evaluation.md``).
Reports refer to the ``run_id``. The directory is written under a temporary name and renamed, so
a failed run leaves no half-written ``runs/<run_id>/``; callers write it only at the very end of a
successful run.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from ms_trend.core.errors import DataValidationError
from ms_trend.core.vcs import git_sha

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

RUN_FILE: Final = "run.json"
DEFAULT_RUNS_DIR: Final = Path("runs")
RUN_LOG_VERSION: Final = 1
_ID_HASH: Final = 8
_TMP_PREFIX: Final = ".tmp-"


def canonical_text(document: object) -> str:
    """Canonical JSON text (sorted keys, 2-space indent, trailing newline)."""
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def make_run_id(kind: str, document: Mapping[str, Any], moment: dt.datetime) -> str:
    """``<kind>-<yyyymmddThhmmssZ>-<hash8>``; the hash is that of the run document."""
    digest = hashlib.sha256(canonical_text(dict(document)).encode("utf-8")).hexdigest()
    return f"{kind}-{moment.astimezone(dt.UTC):%Y%m%dT%H%M%SZ}-{digest[:_ID_HASH]}"


def write_run(
    runs_dir: Path,
    *,
    kind: str,
    document: Mapping[str, Any],
    files: Mapping[str, str] | Callable[[str], Mapping[str, str]] | None = None,
    now: dt.datetime | None = None,
) -> tuple[str, Path]:
    """Write ``runs_dir/<run_id>/`` with ``run.json`` and ``files``; return ``(run_id, path)``.

    ``files`` may be a function of the final run id (reports quote it). ``document`` holds the
    run's own facts (config hashes, inputs, outputs, metrics); the run id, kind, time, code
    version and environment are added here. A directory that exists already (same second, same
    document) gets a numeric suffix: run directories are never overwritten.
    """
    moment = now if now is not None else dt.datetime.now(dt.UTC)
    if moment.tzinfo is None:
        msg = "run time must be timezone-aware"
        raise DataValidationError(msg)
    run_id = make_run_id(kind, document, moment)
    record = {
        "run_log_version": RUN_LOG_VERSION,
        "run_id": run_id,
        "kind": kind,
        "created_at": moment.astimezone(dt.UTC).isoformat(timespec="seconds"),
        "code_version": git_sha(),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        **document,
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    final = runs_dir / run_id
    suffix = 1
    while final.exists():
        suffix += 1
        final = runs_dir / f"{run_id}-{suffix}"
    record["run_id"] = final.name
    contents = files(final.name) if callable(files) else dict(files or {})
    tmp = Path(tempfile.mkdtemp(prefix=_TMP_PREFIX, dir=runs_dir))
    try:
        (tmp / RUN_FILE).write_text(canonical_text(record), encoding="utf-8", newline="\n")
        for name, text in contents.items():
            if "/" in name or name in {"", ".", ".."} or name == RUN_FILE:
                msg = f"invalid run file name {name!r}"
                raise DataValidationError(msg)
            (tmp / name).write_text(text, encoding="utf-8", newline="\n")
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final.name, final


def read_run(path: Path) -> dict[str, Any]:
    """``run.json`` of a run directory."""
    try:
        data = json.loads((path / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"cannot read run log {path}: {exc}"
        raise DataValidationError(msg) from exc
    if not isinstance(data, dict):
        msg = f"run log {path} is not a JSON object"
        raise DataValidationError(msg)
    return data
