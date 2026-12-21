"""Контроль и журнал обращений к test-выборке.

Период test читается только командой ``ms-trend evaluate --final``. Для запуска требуется
замороженный split-манифест; одна запись добавляется в ``reports/test-access-log.json`` только
после успешной оценки. Неуспешный или отклонённый запуск не трогает журнал (а отсутствие
манифеста прерывает работу ещё до старта оценки), поэтому в журнале перечислены ровно те
оценки, которые реально выдали результаты на test.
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
    """Записи журнала (пустой список, если файл ещё не создан)."""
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
    """Выполнить ``evaluate(manifest)`` на замороженном сплите и записать обращение в журнал.

    ``compared``: остальные модели, оценённые в том же обращении (``name=version``); пишутся
    в ту же запись под ключом ``compared`` (если пусто — ключ не добавляется ради совместимости
    со старым форматом).

    Выбрасывает ``SplitNotFrozenError`` до старта, если манифест отсутствует или битый,
    ``SplitError``, если ``split_config`` с ним расходится, и ``DataValidationError``, если
    журнал нечитаем. При ошибке внутри ``evaluate`` ничего не записывается. В запись попадают
    пользователь, время, модель и манифест. Инструмент однопользовательский: журнал
    перезаписывается атомарно, без блокировки.
    """
    manifest: SplitManifest = read_split_manifest(manifest_path)
    if split_config is not None:
        verify_split_config(manifest, load_config(split_config, SplitConfig))
    read_access_log(log_path)  # нечитаемый журнал останавливает запуск до чтения test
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
