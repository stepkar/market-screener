"""Рекордер сырых опросов API: одна строка JSONL на опрос, gzip-файлы по дням UTC.

Каждый опрос сохраняется в исходном виде (``body`` — сырой текст) вместе с нашим временем приёма
(``receive_ts_ms`` — wall clock в момент полного чтения тела ответа; НЕ ``generatedAt``). Файлы
называются ``<dir>/api-YYYY-MM-DD.jsonl.gz``; каждая строка пишется отдельным gzip-блоком,
поэтому дозапись безопасна, а ``gzip.open`` читает файл построчно. Заголовки не записываются;
``params`` не должны содержать секретов (учётные данные передаются в заголовках).

Данные хранятся локально (NDA): каталог ``state/`` добавлен в ``.gitignore`` и ``.dockerignore``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from ms_trend.service.clock import ms_to_datetime

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_log = logging.getLogger(__name__)

FILE_PREFIX: Final = "api-"
FILE_SUFFIX: Final = ".jsonl.gz"
FILE_GLOB: Final = f"{FILE_PREFIX}*{FILE_SUFFIX}"

__all__ = ["FILE_GLOB", "PollRecord", "PollRecorder", "iter_records", "record_files"]


@dataclass(frozen=True, slots=True)
class PollRecord:
    """Один опрос. ``body`` равно ``None``, если пригодного тела не пришло (см. ``error``)."""

    receive_ts_ms: int
    request_started_ms: int
    status: int | None
    url_path: str
    params: tuple[tuple[str, str], ...]
    body: str | None
    error: str | None = None
    size: int = 0
    sha256: str | None = None
    attempts: int = 1

    @property
    def latency_ms(self) -> int:
        """Миллисекунды от начала опроса (первой попытки) до полного чтения тела ответа."""
        return max(0, self.receive_ts_ms - self.request_started_ms)

    def as_json(self) -> str:
        """Компактная JSON-строка (без завершающего перевода строки)."""
        payload = {
            "receive_ts_ms": self.receive_ts_ms,
            "request_started_ms": self.request_started_ms,
            "latency_ms": self.latency_ms,
            "status": self.status,
            "url_path": self.url_path,
            "params": [list(pair) for pair in self.params],
            "attempts": self.attempts,
            "bytes": self.size,
            "sha256": self.sha256,
            "body": self.body,
            "error": self.error,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def body_digest(raw: bytes) -> str:
    """Hex-строка sha256 от сырых байтов ответа."""
    return hashlib.sha256(raw).hexdigest()


class PollRecorder:
    """Append-only писатель строк :class:`PollRecord`. Потокобезопасен; ошибки записи логируются."""

    def __init__(self, directory: Path) -> None:
        self._dir = directory
        self._lock = threading.Lock()

    @property
    def directory(self) -> Path:
        """Целевой каталог."""
        return self._dir

    def path_for(self, receive_ts_ms: int) -> Path:
        """Путь к файлу за день UTC, соответствующий ``receive_ts_ms``."""
        day = ms_to_datetime(receive_ts_ms).strftime("%Y-%m-%d")
        return self._dir / f"{FILE_PREFIX}{day}{FILE_SUFFIX}"

    def write(self, record: PollRecord) -> bool:
        """Дописать ``record``; возвращает ``False`` (с записью в лог) при ошибке диска."""
        data = (record.as_json() + "\n").encode("utf-8")
        with self._lock:
            try:
                self._dir.mkdir(parents=True, exist_ok=True)
                with gzip.open(self.path_for(record.receive_ts_ms), "ab") as handle:
                    handle.write(data)
            except OSError as exc:
                _log.error(
                    "api.record_failed",
                    extra={"event": "api.record_failed", "reason": type(exc).__name__},
                )
                return False
        return True


def record_files(path: Path) -> list[Path]:
    """Сам файл или файлы ``api-*.jsonl.gz`` в каталоге в порядке имён (= по дате)."""
    if path.is_dir():
        return sorted(path.glob(FILE_GLOB))
    return [path]


def iter_records(path: Path) -> Iterator[dict[str, object]]:
    """Записанные строки из файла или каталога от старых к новым; пустые строки пропускаются.

    При обрыве файла (падение или переполнение диска при записи последнего блока) выдаются все
    целые строки до обрыва, а незавершённый хвост отбрасывается с предупреждением.
    """
    for file in record_files(path):
        with gzip.open(file, "rt", encoding="utf-8") as handle:
            try:
                for raw in handle:
                    if not raw.endswith("\n"):
                        _warn_truncated(file)
                        break
                    line = raw.strip()
                    if not line:
                        continue
                    payload: object = json.loads(line)
                    if isinstance(payload, dict):
                        yield payload
            except EOFError:
                _warn_truncated(file)


def _warn_truncated(file: Path) -> None:
    _log.warning(
        "api.recording_truncated",
        extra={"event": "api.recording_truncated", "reason": file.name},
    )
