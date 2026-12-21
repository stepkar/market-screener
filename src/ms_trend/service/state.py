"""Состояние идемпотентности: обработанные ключи и их сохранённые результаты.

SQLite (stdlib), одно соединение под блокировкой, чтобы синхронные эндпоинты FastAPI могли
обращаться к хранилищу из рабочих потоков. Файловые БД работают в режиме WAL с
``synchronous=FULL``: подтверждённый результат сохраняется на диск, что гарантирует
идемпотентность при перезапусках.

Формат ключа: ``sha256`` в hex от ``symbol|timeframe|window_end_ts_ms|task|model_version``, где
``window_end_ts_ms`` — целая Unix-метка времени в миллисекундах ровно как в payload. В режиме
fail-closed текстовая часть с разделителем ``|`` отклоняется (``ValueError``) вместо
экранирования, чтобы два разных кортежа никогда не дали один ключ.

``processing_id`` вычисляется как ``uuid5(PROCESSING_NAMESPACE, key)`` — чистая функция ключа.

Любой сбой хранилища (недоступный или повреждённый файл, таймаут блокировки, более новая схема,
закрытая БД) превращается в :class:`StateError`; стратегию деградации выбирает вызывающий код,
хранилище никогда не возвращает догадок.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Self

from ms_trend.core.errors import MarketScreenerError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import TracebackType

    from ms_trend.core.types import Task

SCHEMA_VERSION: Final = 1
PROCESSING_NAMESPACE: Final = uuid.UUID("6f1c2d3e-5a47-4b8e-9c1d-2e7a4f0b9d11")
MEMORY: Final = ":memory:"
_SEPARATOR: Final = "|"
_BUSY_TIMEOUT_S: Final = 5.0
_COLUMNS: Final = (
    "idempotency_key",
    "processing_id",
    "task",
    "symbol",
    "timeframe",
    "window_end_ts_ms",
    "model_version",
    "result_json",
    "created_at",
)
_CREATE: Final = """
CREATE TABLE IF NOT EXISTS processed (
    idempotency_key TEXT PRIMARY KEY,
    processing_id TEXT NOT NULL,
    task TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    window_end_ts_ms INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""
_SELECT: Final = f"SELECT {', '.join(_COLUMNS)} FROM processed WHERE idempotency_key = ?"  # noqa: S608 # константный список колонок
_INSERT: Final = (
    f"INSERT OR IGNORE INTO processed ({', '.join(_COLUMNS)}) "  # noqa: S608 # константный список колонок
    f"VALUES ({', '.join('?' for _ in _COLUMNS)})"
)


class StateError(MarketScreenerError):
    """Хранилище идемпотентности недоступно (I/O, повреждение, таймаут блокировки, схема)."""


def idempotency_key(
    symbol: str, timeframe: str, window_end_ts_ms: int, task: Task | str, model_version: str
) -> str:
    """Стабильный ключ: ``sha256(symbol|timeframe|window_end_ts_ms|task|model_version)`` (hex)."""
    if isinstance(window_end_ts_ms, bool) or not isinstance(window_end_ts_ms, int):
        msg = "window_end_ts_ms must be an integer"
        raise ValueError(msg)  # контракт на уровне значений
    parts = (symbol, timeframe, str(window_end_ts_ms), str(task), model_version)
    if not all(isinstance(p, str) for p in parts):
        msg = "key parts must be strings"
        raise ValueError(msg)  # контракт на уровне значений
    if any(_SEPARATOR in p for p in parts):
        msg = f"key parts must not contain {_SEPARATOR!r}"
        raise ValueError(msg)
    return hashlib.sha256(_SEPARATOR.join(parts).encode("utf-8")).hexdigest()


def processing_id(key: str) -> str:
    """Детерминированный ``processing_id`` по ключу идемпотентности."""
    return str(uuid.uuid5(PROCESSING_NAMESPACE, key))


@dataclass(frozen=True, slots=True)
class StoredResult:
    """Один сохранённый результат; ``result_json`` — точная сериализация ``ms-result.v1``."""

    idempotency_key: str
    processing_id: str
    task: str
    symbol: str
    timeframe: str
    window_end_ts_ms: int
    model_version: str
    result_json: str
    created_at: str


def _iso(value: dt.datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        msg = "created_at must be timezone-aware"
        raise ValueError(msg)
    return value.astimezone(dt.UTC).isoformat().replace("+00:00", "Z")


class StateStore:
    """Потокобезопасное SQLite-хранилище обработанных ключей идемпотентности."""

    def __init__(self, path: Path | Literal[":memory:"]) -> None:
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        target = MEMORY if path == MEMORY else str(path)
        try:
            if path != MEMORY:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                target, timeout=_BUSY_TIMEOUT_S, isolation_level=None, check_same_thread=False
            )
        except (OSError, sqlite3.Error) as exc:
            msg = f"cannot open state db: {exc}"
            raise StateError(msg) from exc
        self._conn = conn
        try:
            self._initialize(conn)
        except StateError:
            self.close()
            raise
        except sqlite3.Error as exc:
            self.close()
            msg = f"cannot initialize state db: {exc}"
            raise StateError(msg) from exc

    @staticmethod
    def _initialize(conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("PRAGMA user_version").fetchone()
            version = int(row[0])
            if version == 0:
                conn.execute(_CREATE)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif version != SCHEMA_VERSION:
                msg = f"unsupported state schema version {version}"
                raise StateError(msg)
            columns = tuple(r[1] for r in conn.execute("PRAGMA table_info(processed)"))
            if columns != _COLUMNS:
                msg = "state table has an unexpected layout"
                raise StateError(msg)
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            msg = "state store is closed"
            raise StateError(msg)
        return self._conn

    def get(self, key: str) -> StoredResult | None:
        """Сохранённый результат по ключу ``key`` или ``None``."""
        with self._lock:
            conn = self._connection()
            try:
                row = conn.execute(_SELECT, (key,)).fetchone()
            except sqlite3.Error as exc:
                msg = f"state read failed: {exc}"
                raise StateError(msg) from exc
        if row is None:
            return None
        return StoredResult(*row)

    def has(self, key: str) -> bool:
        """Есть ли ``key`` в хранилище."""
        with self._lock:
            conn = self._connection()
            try:
                row = conn.execute(
                    "SELECT 1 FROM processed WHERE idempotency_key = ?", (key,)
                ).fetchone()
            except sqlite3.Error as exc:
                msg = f"state read failed: {exc}"
                raise StateError(msg) from exc
        return row is not None

    def put_if_absent(  # noqa: PLR0913 # по одному keyword-аргументу на колонку
        self,
        key: str,
        *,
        processing_id: str,
        task: Task | str,
        symbol: str,
        timeframe: str,
        window_end_ts_ms: int,
        model_version: str,
        result_json: str,
        created_at: dt.datetime,
    ) -> bool:
        """Атомарно сохранить результат; ``True``, если запись вставил именно этот вызов."""
        values = (
            key,
            processing_id,
            str(task),
            symbol,
            timeframe,
            window_end_ts_ms,
            model_version,
            result_json,
            _iso(created_at),
        )
        with self._lock:
            conn = self._connection()
            try:
                cursor = conn.execute(_INSERT, values)
            except sqlite3.Error as exc:
                msg = f"state write failed: {exc}"
                raise StateError(msg) from exc
            return cursor.rowcount == 1

    def iter_results(self, batch_size: int = 500) -> Iterator[StoredResult]:
        """Все сохранённые результаты от старых к новым (в порядке вставки), батчами.

        Блокировка удерживается только на чтение одного батча, чтобы не блокировать писателей
        на всё сканирование. Строки, вставленные в процессе обхода, могут попасть или не попасть
        в выдачу.
        """
        if batch_size < 1:
            msg = "batch_size must be >= 1"
            raise ValueError(msg)
        last_rowid = 0
        select = (
            f"SELECT rowid, {', '.join(_COLUMNS)} FROM processed "  # noqa: S608 # константный список колонок
            "WHERE rowid > ? ORDER BY rowid LIMIT ?"
        )
        while True:
            with self._lock:
                conn = self._connection()
                try:
                    rows = conn.execute(select, (last_rowid, batch_size)).fetchall()
                except sqlite3.Error as exc:
                    msg = f"state read failed: {exc}"
                    raise StateError(msg) from exc
            if not rows:
                return
            last_rowid = int(rows[-1][0])
            for row in rows:
                yield StoredResult(*row[1:])

    def close(self) -> None:
        """Закрыть БД; последующие вызовы бросают :class:`StateError`. Идемпотентно."""
        with self._lock:
            conn, self._conn = self._conn, None
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error as exc:
                    msg = f"state close failed: {exc}"
                    raise StateError(msg) from exc

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
