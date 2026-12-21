"""Надёжный outbox для результатов, ожидающих доставки.

SQLite (stdlib), одно соединение под блокировкой, как в ``service.state.StateStore``:
WAL + ``synchronous=FULL`` для файловых БД, чтобы поставленный в очередь результат пережил
падение процесса. У outbox собственный файл БД, поэтому он не конкурирует с хранилищем
состояния.

Ключом строки служит ``delivery_key``: для ``OK``-результата это ``processing_id``, иначе
``<processing_id>:<status>:<reason>``. Отказы валидации и ошибки модели одного окна разделяют
``processing_id`` с последующим ``OK``-результатом (пайплайн выводит его из ключа окна), поэтому
ключ должен различать исходы — иначе ``OK`` потерялся бы за более ранней ``MODEL_ERROR``.
Один ``delivery_key`` попадает в очередь не более одного раза за время жизни БД, даже после
отправки: ``enqueue`` делает ``INSERT OR IGNORE``, а отправленные строки сохраняются
(``sent_at``), поэтому повторная постановка уже доставленного результата не отправит его вновь.
Этот же ключ передаётся в заголовке ``Idempotency-Key``.

Доставка выполняется с гарантией at-least-once: падение между успешной отправкой и ``mark_sent``
приведёт к повторной отправке этой строки после рестарта; получатель дедуплицирует по ключу.
Шаг до outbox — at-most-once: пайплайн записывает ``OK``-результат в БД состояния раньше, чем
хук ставит его в очередь, поэтому падение между этими шагами теряет результат (при повторе он
будет дубликатом и не уйдёт в публикацию).

Строку, которую получатель окончательно отклонил (неповторяемый 4xx), диспетчер после нескольких
попыток помечает как ``dead``: она уходит из ``pending`` и учитывается в ``dead_count``.

Любой сбой хранилища оборачивается в :class:`OutboxError`.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Self

from ms_trend.core.errors import MarketScreenerError
from ms_trend.core.types import ResultStatus

if TYPE_CHECKING:
    from types import TracebackType

    from ms_trend.service.contract import MsResult

SCHEMA_VERSION: Final = 2
MEMORY: Final = ":memory:"
OUTBOX_SUFFIX: Final = ".outbox.sqlite"
MAX_ERROR_CHARS: Final = 500
_BUSY_TIMEOUT_S: Final = 5.0
_COLUMNS: Final = (
    "delivery_key",
    "processing_id",
    "payload_json",
    "created_at",
    "attempts",
    "last_error",
    "sent_at",
    "fatal_attempts",
    "dead_at",
)
_CREATE: Final = """
CREATE TABLE IF NOT EXISTS outbox (
    delivery_key TEXT PRIMARY KEY,
    processing_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NULL,
    sent_at TEXT NULL,
    fatal_attempts INTEGER NOT NULL DEFAULT 0,
    dead_at TEXT NULL
)
"""


class OutboxError(MarketScreenerError):
    """Outbox недоступен (I/O, повреждение, таймаут блокировки, несовпадение схемы, закрыт)."""


def delivery_key(result: MsResult) -> str:
    """Ключ outbox и ``Idempotency-Key`` результата; для ``OK`` совпадает с ``processing_id``."""
    if result.status is ResultStatus.OK:
        return result.processing_id
    reason = "" if result.reason is None else result.reason.value
    return f"{result.processing_id}:{result.status.value}:{reason}"


def outbox_path(state_db: Path) -> Path:
    """Файл outbox по умолчанию: путь БД состояния с суффиксом ``.outbox.sqlite``."""
    return state_db.with_suffix(OUTBOX_SUFFIX)


@dataclass(frozen=True, slots=True)
class OutboxItem:
    """Один недоставленный результат."""

    delivery_key: str
    processing_id: str
    payload_json: str
    created_at: str
    attempts: int
    last_error: str | None


def _now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _clean_error(text: str) -> str:
    return " ".join(text.split())[:MAX_ERROR_CHARS]


class Outbox:
    """Потокобезопасный outbox на SQLite."""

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
            msg = f"cannot open outbox db: {exc}"
            raise OutboxError(msg) from exc
        self._conn = conn
        try:
            self._initialize(conn)
        except OutboxError:
            self.close()
            raise
        except sqlite3.Error as exc:
            self.close()
            msg = f"cannot initialize outbox db: {exc}"
            raise OutboxError(msg) from exc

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
                msg = f"unsupported outbox schema version {version}"
                raise OutboxError(msg)
            columns = tuple(r[1] for r in conn.execute("PRAGMA table_info(outbox)"))
            if columns != _COLUMNS:
                msg = "outbox table has an unexpected layout"
                raise OutboxError(msg)
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            msg = "outbox is closed"
            raise OutboxError(msg)
        return self._conn

    def enqueue(self, result: MsResult) -> bool:
        """Сохранить ``result`` по его ``delivery_key``; ``True``, если строка новая."""
        payload = result.model_dump_json()
        with self._lock:
            conn = self._connection()
            try:
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO outbox (delivery_key, processing_id, payload_json, "
                    "created_at) VALUES (?, ?, ?, ?)",
                    (delivery_key(result), result.processing_id, payload, _now_iso()),
                )
            except sqlite3.Error as exc:
                msg = f"outbox write failed: {exc}"
                raise OutboxError(msg) from exc
            return cursor.rowcount == 1

    def pending(self, limit: int = 100) -> list[OutboxItem]:
        """Неотправленные живые строки, старые первыми (``created_at``, затем порядок вставки)."""
        with self._lock:
            conn = self._connection()
            try:
                rows = conn.execute(
                    "SELECT delivery_key, processing_id, payload_json, created_at, attempts, "
                    "last_error FROM outbox WHERE sent_at IS NULL AND dead_at IS NULL "
                    "ORDER BY created_at, rowid LIMIT ?",
                    (max(limit, 0),),
                ).fetchall()
            except sqlite3.Error as exc:
                msg = f"outbox read failed: {exc}"
                raise OutboxError(msg) from exc
        return [OutboxItem(*row) for row in rows]

    def pending_count(self) -> int:
        """Число неотправленных живых строк."""
        return self._count("sent_at IS NULL AND dead_at IS NULL")

    def dead_count(self) -> int:
        """Число строк, по которым прекращены попытки (неотправленные и dead)."""
        return self._count("sent_at IS NULL AND dead_at IS NOT NULL")

    def _count(self, where: str) -> int:
        with self._lock:
            conn = self._connection()
            try:
                row = conn.execute(f"SELECT COUNT(*) FROM outbox WHERE {where}").fetchone()  # noqa: S608 # константное условие
            except sqlite3.Error as exc:
                msg = f"outbox read failed: {exc}"
                raise OutboxError(msg) from exc
        return int(row[0])

    def is_pending(self, key: str) -> bool:
        """Существует ли ``key`` в статусе ожидания (свежее чтение, не снимок)."""
        with self._lock:
            conn = self._connection()
            try:
                row = conn.execute(
                    "SELECT 1 FROM outbox WHERE delivery_key = ? "
                    "AND sent_at IS NULL AND dead_at IS NULL",
                    (key,),
                ).fetchone()
            except sqlite3.Error as exc:
                msg = f"outbox read failed: {exc}"
                raise OutboxError(msg) from exc
        return row is not None

    def mark_sent(self, key: str) -> None:
        """Зафиксировать успешную доставку; неизвестные ключи игнорируются."""
        self._update(
            "UPDATE outbox SET sent_at = ?, last_error = NULL WHERE delivery_key = ?",
            (_now_iso(), key),
        )

    def mark_failed(self, key: str, error: str, *, fatal: bool = False) -> int:
        """Учесть неуспешную попытку доставки и сохранить усечённый однострочный текст ошибки.

        При ``fatal=True`` (получатель отклонил результат навсегда) также увеличивается
        ``fatal_attempts``; обновлённое значение возвращается (0 для неизвестного ключа).
        """
        step = 1 if fatal else 0
        with self._lock:
            conn = self._connection()
            try:
                conn.execute(
                    "UPDATE outbox SET attempts = attempts + 1, last_error = ?, "
                    "fatal_attempts = fatal_attempts + ? WHERE delivery_key = ?",
                    (_clean_error(error), step, key),
                )
                row = conn.execute(
                    "SELECT fatal_attempts FROM outbox WHERE delivery_key = ?", (key,)
                ).fetchone()
            except sqlite3.Error as exc:
                msg = f"outbox write failed: {exc}"
                raise OutboxError(msg) from exc
        return 0 if row is None else int(row[0])

    def mark_dead(self, key: str) -> None:
        """Прекратить повторы для ``key``; строка остаётся в таблице для разбора."""
        self._update(
            "UPDATE outbox SET dead_at = ? WHERE delivery_key = ? AND sent_at IS NULL",
            (_now_iso(), key),
        )

    def _update(self, sql: str, params: tuple[str, ...]) -> None:
        with self._lock:
            conn = self._connection()
            try:
                conn.execute(sql, params)
            except sqlite3.Error as exc:
                msg = f"outbox write failed: {exc}"
                raise OutboxError(msg) from exc

    def close(self) -> None:
        """Закрыть БД; последующие вызовы бросают :class:`OutboxError`. Идемпотентно."""
        with self._lock:
            conn, self._conn = self._conn, None
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error as exc:
                    msg = f"outbox close failed: {exc}"
                    raise OutboxError(msg) from exc

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
