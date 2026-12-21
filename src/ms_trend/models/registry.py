"""Реестр моделей: ``registry.json`` с активной версией для каждой пары ``(task, timeframe)``."""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import tempfile
from typing import TYPE_CHECKING, Final, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from ms_trend.core.errors import ArtifactError, ModelNotFoundError
from ms_trend.core.types import Task, Timeframe
from ms_trend.models.artifact import VERSION_RE, LoadedArtifact, check_version, load_artifact

if TYPE_CHECKING:
    from pathlib import Path

REGISTRY_FILE: Final = "registry.json"
_TMP_PREFIX: Final = ".tmp-"


class HistoryEntry(BaseModel):
    """Запись об одной активации или откате."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    key: str
    action: Literal["activate", "rollback"]
    from_: str | None = Field(alias="from")
    to: str
    at: dt.datetime


class RegistryState(BaseModel):
    """Содержимое ``registry.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    registry_version: Literal[1] = 1
    active: dict[str, str] = Field(default_factory=dict)
    history: list[HistoryEntry] = Field(default_factory=list)


class VersionRecord(NamedTuple):
    """Каталог версии, найденный на диске."""

    key: str
    version: str
    active: bool


def parse_key(value: str) -> tuple[Task, Timeframe]:
    """Разобрать ``task/tf`` или ``task:tf``; при ошибке бросить ``ArtifactError``."""
    task_part, sep, tf_part = value.replace(":", "/", 1).partition("/")
    try:
        if not sep:
            raise ValueError
        return Task(task_part), Timeframe(tf_part)
    except ValueError as exc:
        msg = f"invalid registry key {value!r}: expected <task>/<timeframe>"
        raise ArtifactError(msg) from exc


def format_key(task: Task, timeframe: Timeframe) -> str:
    """Канонический ключ ``task/tf``."""
    return f"{task.value}/{timeframe.value}"


def _check_canonical_key(key: str) -> None:
    if format_key(*parse_key(key)) != key:
        msg = f"non-canonical registry key {key!r}"
        raise ArtifactError(msg)


def _normalize(key: str) -> tuple[Task, Timeframe, str]:
    task, timeframe = parse_key(key)
    return task, timeframe, format_key(task, timeframe)


class Registry:
    """Читает и атомарно обновляет ``<artifacts_dir>/registry.json``.

    Предполагается один писатель: параллельные ``activate``/``rollback`` не сериализуются.
    """

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir

    @property
    def path(self) -> Path:
        """Путь к файлу ``registry.json``."""
        return self.artifacts_dir / REGISTRY_FILE

    def state(self) -> RegistryState:
        """Текущее состояние реестра; отсутствующий файл трактуется как пустой реестр."""
        if not self.path.exists():
            return RegistryState()
        try:
            state = RegistryState.model_validate(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            msg = f"cannot read {self.path}: {exc}"
            raise ArtifactError(msg) from exc
        for key, version in state.active.items():
            _check_canonical_key(key)
            check_version(version)
        for entry in state.history:
            _check_canonical_key(entry.key)
            check_version(entry.to)
            if entry.from_ is not None:
                check_version(entry.from_)
        return state

    def active(self, key: str) -> str | None:
        """Активная версия для ``key`` или ``None``."""
        return self.state().active.get(_normalize(key)[2])

    def version_dir(self, task: Task, timeframe: Timeframe, version: str) -> Path:
        return self.artifacts_dir / task.value / timeframe.value / check_version(version)

    def _load_checked(self, task: Task, timeframe: Timeframe, version: str) -> None:
        directory = self.version_dir(task, timeframe, version)
        if not directory.is_dir():
            raise ModelNotFoundError(task, timeframe)
        load_artifact(directory, task=task, timeframe=timeframe)

    def _write(self, state: RegistryState) -> None:
        text = json.dumps(
            state.model_dump(mode="json", by_alias=True),
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
        )
        try:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=_TMP_PREFIX, suffix=".json", dir=self.artifacts_dir
            )
        except OSError as exc:
            msg = f"cannot write {self.path}: {exc}"
            raise ArtifactError(msg) from exc
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(f"{text}\n".encode())
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_name, 0o644)  # noqa: PTH101  # чтение для пользователя сервиса
            os.replace(tmp_name, self.path)  # noqa: PTH105
        except OSError as exc:
            _unlink_quiet(tmp_name)
            msg = f"cannot write {self.path}: {exc}"
            raise ArtifactError(msg) from exc
        except BaseException:
            _unlink_quiet(tmp_name)
            raise
        _fsync_dir(self.artifacts_dir)

    def _switch(self, key: str, action: Literal["activate", "rollback"], target: str) -> None:
        state = self.state()
        previous = state.active.get(key)
        entry = HistoryEntry(
            key=key,
            action=action,
            from_=previous,
            to=target,
            at=dt.datetime.now(dt.UTC).replace(microsecond=0),
        )
        self._write(
            RegistryState(
                active={**state.active, key: target},
                history=[*state.history, entry],
            )
        )

    def activate(self, key: str, version: str) -> str:
        """Сделать ``version`` активной для ``key`` после проверки; вернуть активную версию."""
        task, timeframe, norm = _normalize(key)
        check_version(version)
        self._load_checked(task, timeframe, version)
        if self.state().active.get(norm) == version:
            return version
        self._switch(norm, "activate", version)
        return version

    def rollback(self, key: str) -> str:
        """Вернуть предыдущую активную версию для ``key``; вернуть новую активную версию.

        Целевая версия находится проигрыванием истории: ``activate`` кладёт в стек заменённую
        версию, ``rollback`` снимает её со стека.
        """
        task, timeframe, norm = _normalize(key)
        stack: list[str] = []
        for entry in self.state().history:
            if entry.key != norm:
                continue
            if entry.action == "activate":
                if entry.from_ is not None:
                    stack.append(entry.from_)
            elif stack:
                stack.pop()
        if not stack:
            msg = f"nothing to roll back for {norm}"
            raise ArtifactError(msg)
        target = stack[-1]
        self._load_checked(task, timeframe, target)
        self._switch(norm, "rollback", target)
        return target

    def list_versions(self, key: str | None = None) -> list[VersionRecord]:
        """Каталоги версий на диске, отсортированные по имени; без проверки целостности."""
        active = self.state().active
        pairs = (
            [_normalize(key)[:2]]
            if key is not None
            else [(task, tf) for task in Task for tf in Timeframe]
        )
        records: list[VersionRecord] = []
        for task, timeframe in pairs:
            directory = self.artifacts_dir / task.value / timeframe.value
            if not directory.is_dir():
                continue
            norm = format_key(task, timeframe)
            try:
                records.extend(
                    VersionRecord(norm, child.name, active.get(norm) == child.name)
                    for child in directory.iterdir()
                    if child.is_dir()
                    and not child.name.startswith(_TMP_PREFIX)
                    and VERSION_RE.fullmatch(child.name)
                )
            except OSError as exc:
                msg = f"cannot list {directory}: {exc}"
                raise ArtifactError(msg) from exc
        return sorted(records)


def load_active(
    artifacts_dir: Path, key: str, *, expected_feature_schema_hash: str | None = None
) -> LoadedArtifact:
    """Загрузить активный артефакт для ``key`` с проверками совместимости."""
    task, timeframe, norm = _normalize(key)
    registry = Registry(artifacts_dir)
    version = registry.state().active.get(norm)
    if version is None:
        raise ModelNotFoundError(task, timeframe)
    directory = registry.version_dir(task, timeframe, version)
    return load_artifact(
        directory,
        expected_feature_schema_hash=expected_feature_schema_hash,
        task=task,
        timeframe=timeframe,
    )


def _unlink_quiet(name: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(name)  # noqa: PTH108


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
