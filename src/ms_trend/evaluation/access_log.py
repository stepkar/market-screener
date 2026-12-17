"""Guard and journal of test-set access (architecture section 7.2).

The test period is read only by ``ms-trend evaluate --final``. It needs a frozen split manifest and
appends one entry to ``reports/test-access-log.json`` — only after the evaluation succeeded.
A failed or refused run leaves the journal untouched (and a missing manifest stops it before any
evaluation starts), so the journal lists exactly the evaluations that produced test results.
"""

from __future__ import annotations

import datetime as dt
import getpass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from ms_trend.core.config import SplitConfig, load_config
from ms_trend.core.errors import DataValidationError
from ms_trend.core.vcs import git_sha
from ms_trend.data.audit import atomic_write_text
from ms_trend.data.dataset_manifest import iso_utc_ms
from ms_trend.data.derived_manifest import sha256_file
from ms_trend.data.split_manifest import SplitManifest, read_split_manifest, verify_split_config
from ms_trend.data.splits import to_ms

if TYPE_CHECKING:
    from collections.abc import Callable

LOG_VERSION: Final = 1
DEFAULT_LOG_PATH: Final = Path("reports/test-access-log.json")


def read_access_log(path: Path) -> list[dict[str, Any]]:
    """Entries of the journal (empty when it does not exist yet)."""
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data["entries"]
        if data["log_version"] != LOG_VERSION or not isinstance(entries, list):
            raise ValueError("unexpected layout")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataValidationError(f"cannot read test access log {path}: {exc}") from exc
    return [dict(e) for e in entries]


def _user() -> str:
    try:
        return getpass.getuser()
    except (OSError, KeyError, ImportError):
        return "unknown"


def _append(path: Path, entry: dict[str, Any]) -> None:
    entries = [*read_access_log(path), entry]
    text = json.dumps({"log_version": LOG_VERSION, "entries": entries}, indent=2, sort_keys=True)
    atomic_write_text(path, text + "\n")


def final_evaluation[T](  # noqa: PLR0913
    evaluate: Callable[[SplitManifest], T],
    *,
    manifest_path: Path,
    log_path: Path,
    model: str,
    split_config: Path | None = None,
    now: dt.datetime | None = None,
    compared: tuple[str, ...] = (),
) -> T:
    """Run ``evaluate(manifest)`` on the frozen split, then journal the access.

    ``compared``: other models scored in the same access (``name=version``); recorded in the one
    entry as ``compared`` (absent when empty, so older entries keep their layout).

    Raises ``SplitNotFrozenError`` before anything runs when the manifest is missing or invalid,
    ``SplitError`` when ``split_config`` no longer matches it, and ``DataValidationError`` when
    the journal is unreadable. If ``evaluate`` raises, nothing
    is written. The entry records who, when, which model, and the manifest it ran against.
    Single-user tool: the journal is rewritten atomically but not locked.
    """
    manifest: SplitManifest = read_split_manifest(manifest_path)
    if split_config is not None:
        verify_split_config(manifest, load_config(split_config, SplitConfig))
    read_access_log(log_path)  # an unreadable journal stops the run before test is touched
    result = evaluate(manifest)
    moment = now if now is not None else dt.datetime.now(dt.UTC)
    entry: dict[str, Any] = {
        "accessed_at": iso_utc_ms(to_ms(moment)),
        "user": _user(),
        "model": model,
        "test_start": manifest.boundaries.test_start.iso,
        "split_manifest_sha256": sha256_file(manifest_path),
        "split_frozen_at": manifest.frozen_at,
        "code_version": git_sha(),
    }
    if compared:
        entry["compared"] = list(compared)
    _append(log_path, entry)
    return result
