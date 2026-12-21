"""Упаковка артефакта модели в ``<version>.tar.gz`` + ``<version>.tar.gz.sha256`` и установка.

Архив содержит каталог артефакта (``<task>/<tf>/<version>/*``) и ``PACKAGE.json`` с записью
реестра. Сборка детерминирована побайтово (сортировка файлов, нулевой mtime и владелец,
фиксированный заголовок gzip). ``install_package`` сверяет хеш архива, распаковывает только
обычные файлы во временный каталог, запускает ``verify_artifact`` и ``check_contract``, после чего
переносит версию на место и (опционально) активирует её. Без бинарной сериализации и без
выполнения кода.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Final

from ms_trend.core.errors import ArtifactError
from ms_trend.models.artifact import (
    check_contract,
    check_file_name,
    check_version,
    sha256_hex,
    verify_artifact,
)
from ms_trend.models.registry import Registry, format_key, parse_key

PACKAGE_FILE: Final = "PACKAGE.json"
PACKAGE_FORMAT: Final = "ms-trend-artifact-package-v1"
ARCHIVE_SUFFIX: Final = ".tar.gz"
SHA_SUFFIX: Final = ".sha256"
_MAX_MEMBERS: Final = 64
_MAX_MEMBER_BYTES: Final = 512 * 1024 * 1024
_MAX_TOTAL_BYTES: Final = 1024 * 1024 * 1024
_MAX_ARCHIVE_BYTES: Final = 1024 * 1024 * 1024
_STAGING_PREFIX: Final = ".tmp-install-"
_SHA_LINE: Final = re.compile(r"^([0-9a-f]{64})  (\S+)$")


def _tar_info(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = 0o644
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def _archive_bytes(key: str, version: str, directory: Path) -> bytes:
    prefix = f"{key}/{version}"
    package = json.dumps(
        {"format": PACKAGE_FORMAT, "key": key, "version": version},
        sort_keys=True,
        indent=2,
    )
    members: list[tuple[str, bytes]] = [(PACKAGE_FILE, f"{package}\n".encode())]
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if entry.is_symlink() or not entry.is_file():
            msg = f"unexpected non-regular entry in artifact: {entry.name}"
            raise ArtifactError(msg)
        members.append((f"{prefix}/{check_file_name(entry.name)}", entry.read_bytes()))
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, data in members:
            tar.addfile(_tar_info(name, len(data)), io.BytesIO(data))
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as handle:
        handle.write(raw.getvalue())
    return buffer.getvalue()


def package_artifact(artifacts_dir: Path, key: str, version: str, out_dir: Path) -> Path:
    """Записать ``<out_dir>/<version>.tar.gz`` и его ``.sha256``; вернуть путь к архиву.

    Перед упаковкой артефакт проверяется: битый или несовместимый артефакт не упаковывается.
    """
    task, timeframe = parse_key(key)
    norm = format_key(task, timeframe)
    check_version(version)
    directory = Registry(artifacts_dir).version_dir(task, timeframe, version)
    check_contract(verify_artifact(directory))
    data = _archive_bytes(norm, version, directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{version}{ARCHIVE_SUFFIX}"
    archive.write_bytes(data)
    sha_file = archive.with_name(archive.name + SHA_SUFFIX)
    sha_file.write_text(f"{sha256_hex(data)}  {archive.name}\n", encoding="utf-8")
    return archive


def _expected_archive_hash(archive: Path) -> str:
    sha_file = archive.with_name(archive.name + SHA_SUFFIX)
    try:
        text = sha_file.read_text(encoding="utf-8").strip()
    except OSError as exc:
        msg = f"cannot read {sha_file}: {exc}"
        raise ArtifactError(msg) from exc
    match = _SHA_LINE.fullmatch(text)
    if match is None or match.group(2) != archive.name:
        msg = f"{sha_file.name}: expected '<sha256>  {archive.name}'"
        raise ArtifactError(msg)
    return match.group(1)


def _read_members(data: bytes) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    total = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for info in tar:
                if len(members) >= _MAX_MEMBERS:
                    msg = f"package has more than {_MAX_MEMBERS} members"
                    raise ArtifactError(msg)
                path = PurePosixPath(info.name)
                if (
                    not info.isreg()
                    or path.is_absolute()
                    or ".." in path.parts
                    or info.size > _MAX_MEMBER_BYTES
                    or info.name in members
                ):
                    msg = f"unsafe package member {info.name!r}"
                    raise ArtifactError(msg)
                total += info.size
                if total > _MAX_TOTAL_BYTES:
                    msg = f"package is larger than {_MAX_TOTAL_BYTES} bytes unpacked"
                    raise ArtifactError(msg)
                handle = tar.extractfile(info)
                if handle is None:
                    msg = f"unreadable package member {info.name!r}"
                    raise ArtifactError(msg)
                members[info.name] = handle.read()
    except (tarfile.TarError, OSError, EOFError) as exc:
        msg = f"cannot read package: {exc}"
        raise ArtifactError(msg) from exc
    return members


def _package_entry(members: dict[str, bytes]) -> tuple[str, str]:
    try:
        document = json.loads(members[PACKAGE_FILE].decode("utf-8"))
        if document["format"] != PACKAGE_FORMAT:
            raise ValueError(document["format"])
        key = format_key(*parse_key(str(document["key"])))
        version = check_version(str(document["version"]))
    except (KeyError, ValueError, TypeError) as exc:
        msg = f"{PACKAGE_FILE}: invalid or missing registry entry: {exc}"
        raise ArtifactError(msg) from exc
    if key != str(document["key"]):
        msg = f"{PACKAGE_FILE}: non-canonical key {document['key']!r}"
        raise ArtifactError(msg)
    return key, version


def _same_files(directory: Path, files: dict[str, bytes]) -> bool:
    present = {p.name for p in directory.iterdir()}
    return present == set(files) and all(
        (directory / name).read_bytes() == data for name, data in files.items()
    )


def install_package(
    archive: Path, artifacts_dir: Path, *, activate: bool = True
) -> tuple[str, str]:
    """Проверить ``archive`` по ``.sha256`` и установить его в ``artifacts_dir``.

    Возвращает ``(key, version)``. Уже установленная идентичная версия не перезаписывается;
    другое содержимое под тем же именем версии приводит к ошибке.
    """
    try:
        if archive.stat().st_size > _MAX_ARCHIVE_BYTES:
            msg = f"{archive.name}: larger than {_MAX_ARCHIVE_BYTES} bytes"
            raise ArtifactError(msg)
        data = archive.read_bytes()
    except OSError as exc:
        msg = f"cannot read {archive}: {exc}"
        raise ArtifactError(msg) from exc
    actual = sha256_hex(data)
    expected = _expected_archive_hash(archive)
    if actual != expected:
        msg = f"{archive.name}: sha256 mismatch expected={expected[:12]} actual={actual[:12]}"
        raise ArtifactError(msg)

    members = _read_members(data)
    key, version = _package_entry(members)
    prefix = f"{key}/{version}/"
    files = {
        name.removeprefix(prefix): content
        for name, content in members.items()
        if name != PACKAGE_FILE
    }
    stray = [n for n in members if n != PACKAGE_FILE and not n.startswith(prefix)]
    if stray or any("/" in name for name in files):
        msg = f"package members outside {prefix}: {sorted(stray)}"
        raise ArtifactError(msg)

    task, timeframe = parse_key(key)
    registry = Registry(artifacts_dir)
    final = registry.version_dir(task, timeframe, version)
    parent = final.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=artifacts_dir))
    try:
        staged = staging_root / version
        staged.mkdir()
        for name, content in files.items():
            (staged / check_file_name(name)).write_bytes(content)
        check_contract(verify_artifact(staged))
        if final.exists():
            if not _same_files(final, files):
                msg = f"{version} is already installed with different content"
                raise ArtifactError(msg)
        else:
            os.replace(staged, final)  # noqa: PTH105
            final.chmod(0o755)
            for child in final.iterdir():
                child.chmod(0o644)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
    if activate:
        registry.activate(key, version)
    return key, version
