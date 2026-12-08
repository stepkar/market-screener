"""Durable outbox of results waiting for delivery (architecture 11.7).

SQLite (stdlib), one connection guarded by a lock, same style as ``service.state.StateStore``:
WAL + ``synchronous=FULL`` for file databases, so an enqueued result survives a crash. The outbox
has its OWN database file and never contends with the state store.

Rows are keyed by ``delivery_key``: the ``processing_id`` for an ``OK`` result, else
``<processing_id>:<status>:<reason>``. Rejections and model errors of one window share a
``processing_id`` with the later ``OK`` result (the pipeline derives it from the window key), so
the key must also tell the outcomes apart, or an ``OK`` would be dropped behind an earlier
``MODEL_ERROR``. A ``delivery_key`` is enqueued at most once for the life of the database, even
after it was sent: ``enqueue`` is ``INSERT OR IGNORE`` and sent rows are kept (``sent_at``), so a
re-enqueue of an already delivered result never sends it again. The same key is the
``Idempotency-Key`` header.

Delivery is at-least-once: a crash between a successful send and ``mark_sent`` re-sends that one
row after restart; the receiver dedups by the key. The step before the outbox is at-most-once:
the pipeline stores an ``OK`` result in the state database before the hook enqueues it, so a
crash in between loses that result (it is a duplicate on replay and is never published).

A row that the receiver rejects for good (non-retryable 4xx) is marked ``dead`` by the dispatcher
after a few attempts: it leaves ``pending`` and is counted by ``dead_count``.

Every storage failure is an :class:`OutboxError`.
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
    """The outbox is unusable (I/O, corruption, lock timeout, schema mismatch, closed)."""


def delivery_key(result: MsResult) -> str:
    """Outbox key and ``Idempotency-Key`` of a result; equals ``processing_id`` for ``OK``."""
    if result.status is ResultStatus.OK:
        return result.processing_id
    reason = "" if result.reason is None else result.reason.value
    return f"{result.processing_id}:{result.status.value}:{reason}"


def outbox_path(state_db: Path) -> Path:
    """Default outbox file: the state database path with the ``.outbox.sqlite`` suffix."""
    return state_db.with_suffix(OUTBOX_SUFFIX)


@dataclass(frozen=True, slots=True)
class OutboxItem:
    """One undelivered result."""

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
    """Thread-safe SQLite outbox."""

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
        """Store ``result`` by its ``delivery_key``; ``True`` iff the row is new."""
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
        """Unsent, not dead rows, oldest first (``created_at``, then insertion order)."""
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
        """Number of unsent, not dead rows."""
        return self._count("sent_at IS NULL AND dead_at IS NULL")

    def dead_count(self) -> int:
        """Number of rows given up on (unsent and dead)."""
        return self._count("sent_at IS NULL AND dead_at IS NOT NULL")

    def _count(self, where: str) -> int:
        with self._lock:
            conn = self._connection()
            try:
                row = conn.execute(f"SELECT COUNT(*) FROM outbox WHERE {where}").fetchone()  # noqa: S608 # constant clause
            except sqlite3.Error as exc:
                msg = f"outbox read failed: {exc}"
                raise OutboxError(msg) from exc
        return int(row[0])

    def is_pending(self, key: str) -> bool:
        """Whether ``key`` exists and is neither sent nor dead (fresh read, not a snapshot)."""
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
        """Record a successful delivery; unknown keys are ignored."""
        self._update(
            "UPDATE outbox SET sent_at = ?, last_error = NULL WHERE delivery_key = ?",
            (_now_iso(), key),
        )

    def mark_failed(self, key: str, error: str, *, fatal: bool = False) -> int:
        """Count one failed delivery, keep a truncated single-line error text.

        ``fatal`` (the receiver rejected the result for good) also counts toward
        ``fatal_attempts``, which is returned (0 for an unknown key).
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
        """Stop retrying ``key``; the row stays for inspection."""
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
        """Close the database; later calls raise :class:`OutboxError`. Idempotent."""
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
