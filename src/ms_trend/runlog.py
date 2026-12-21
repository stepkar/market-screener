"""Журнал запусков: ``runs/<run_id>/`` хранит всё, что сделал прогон ``train`` / ``evaluate``.

Каталог запуска содержит ``run.json`` (тип, время, git sha, окружение, хеши конфигов, входы,
выходы, сводку метрик) и файлы, созданные прогоном (``evaluation.json``, ``evaluation.md``).
Отчёты ссылаются на ``run_id``. Запись идёт через временный каталог с атомарным переименованием,
поэтому упавший запуск не оставляет недописанный ``runs/<run_id>/``; вызывающий код пишет журнал
только в самом конце успешного прогона.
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
    """Канонический JSON (сортировка ключей, отступ 2 пробела, перевод строки в конце)."""
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def make_run_id(kind: str, document: Mapping[str, Any], moment: dt.datetime) -> str:
    """``<kind>-<yyyymmddThhmmssZ>-<hash8>``, где хеш считается от документа запуска."""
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
    """Записать ``runs_dir/<run_id>/`` с ``run.json`` и ``files``; вернуть ``(run_id, path)``.

    ``files`` может быть функцией от итогового ``run_id`` (он указывается внутри отчётов).
    ``document`` содержит факты самого запуска (хеши конфигов, входы, выходы, метрики); ``run_id``,
    тип, время, версия кода и окружение добавляются здесь. Если каталог уже существует (та же
    секунда и тот же документ), добавляется числовой суффикс — существующие запуски не затираются.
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
    """Прочитать ``run.json`` из каталога запуска."""
    try:
        data = json.loads((path / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"cannot read run log {path}: {exc}"
        raise DataValidationError(msg) from exc
    if not isinstance(data, dict):
        msg = f"run log {path} is not a JSON object"
        raise DataValidationError(msg)
    return data
