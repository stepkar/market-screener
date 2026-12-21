"""Outbox: идемпотентная постановка, персистентность, попытки, ошибки хранилища."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from ms_trend.transport.outbox import (
    MAX_ERROR_CHARS,
    Outbox,
    OutboxError,
    delivery_key,
    outbox_path,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ms_trend.service.contract import MsResult


def test_enqueue_is_idempotent_also_after_sent(results: list[MsResult]) -> None:
    with Outbox(":memory:") as outbox:
        assert outbox.enqueue(results[0]) is True
        assert outbox.enqueue(results[0]) is False
        outbox.mark_sent(results[0].processing_id)
        assert outbox.enqueue(results[0]) is False
        assert outbox.pending_count() == 0
        assert outbox.pending() == []


def test_pending_order_and_limit(results: list[MsResult]) -> None:
    with Outbox(":memory:") as outbox:
        for result in results:
            outbox.enqueue(result)
        ids = [i.processing_id for i in outbox.pending(100)]
        assert ids == [r.processing_id for r in results]
        assert len(outbox.pending(3)) == 3
        assert outbox.pending(0) == []
        outbox.mark_sent(results[0].processing_id)
        assert outbox.pending(1)[0].processing_id == results[1].processing_id
        assert outbox.pending_count() == len(results) - 1


def test_persists_across_reopen(tmp_path: Path, results: list[MsResult]) -> None:
    path = tmp_path / "db" / "o.sqlite"
    outbox = Outbox(path)
    outbox.enqueue(results[0])
    outbox.enqueue(results[1])
    outbox.mark_sent(results[0].processing_id)
    outbox.close()
    with Outbox(path) as again:
        pending = again.pending()
        assert [i.processing_id for i in pending] == [results[1].processing_id]
        assert pending[0].payload_json == results[1].model_dump_json()
        assert again.enqueue(results[0]) is False  # отправленные строки запоминаются


def test_mark_failed_increments_attempts_and_cleans_error(results: list[MsResult]) -> None:
    with Outbox(":memory:") as outbox:
        outbox.enqueue(results[0])
        outbox.mark_failed(results[0].processing_id, "boom\nline two\t" + "x" * 2000)
        outbox.mark_failed(results[0].processing_id, "second")
        (item,) = outbox.pending()
        assert item.attempts == 2
        assert item.last_error == "second"
        outbox.mark_failed(results[0].processing_id, "a\nb " + "y" * 2000)
        error = outbox.pending()[0].last_error
        assert error is not None
        assert "\n" not in error
        assert len(error) == MAX_ERROR_CHARS


def test_mark_sent_clears_error_and_unknown_id_is_ignored(results: list[MsResult]) -> None:
    with Outbox(":memory:") as outbox:
        outbox.enqueue(results[0])
        outbox.mark_failed(results[0].processing_id, "err")
        outbox.mark_sent(results[0].processing_id)
        outbox.mark_sent("unknown")
        outbox.mark_failed("unknown", "err")
        assert outbox.pending_count() == 0


def test_closed_outbox_raises(results: list[MsResult]) -> None:
    outbox = Outbox(":memory:")
    outbox.close()
    outbox.close()  # идемпотентный вызов
    for call in (
        lambda: outbox.enqueue(results[0]),
        outbox.pending,
        outbox.pending_count,
        lambda: outbox.mark_sent("x"),
        lambda: outbox.mark_failed("x", "e"),
    ):
        with pytest.raises(OutboxError, match="closed"):
            call()


def test_corrupt_file_is_outbox_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.sqlite"
    path.write_bytes(b"this is not a sqlite database" * 100)
    with pytest.raises(OutboxError):
        Outbox(path)


def test_unwritable_location_is_outbox_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(OutboxError):
        Outbox(blocker / "sub" / "o.sqlite")


def test_newer_schema_and_foreign_layout_rejected(tmp_path: Path) -> None:
    newer = tmp_path / "newer.sqlite"
    conn = sqlite3.connect(newer)
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    with pytest.raises(OutboxError, match="schema version"):
        Outbox(newer)
    foreign = tmp_path / "foreign.sqlite"
    conn = sqlite3.connect(foreign)
    conn.execute("CREATE TABLE outbox (x INTEGER)")
    conn.execute("PRAGMA user_version = 2")
    conn.close()
    with pytest.raises(OutboxError, match="layout"):
        Outbox(foreign)


def test_storage_errors_during_use_are_wrapped(results: list[MsResult]) -> None:
    outbox = Outbox(":memory:")
    assert outbox._conn is not None
    outbox._conn.execute("DROP TABLE outbox")
    for call in (
        lambda: outbox.enqueue(results[0]),
        outbox.pending,
        outbox.pending_count,
        lambda: outbox.mark_sent("x"),
        lambda: outbox.mark_failed("x", "e"),
    ):
        with pytest.raises(OutboxError):
            call()
    outbox.close()


def test_outbox_path_suffix() -> None:
    assert outbox_path(Path("state/ms.sqlite")) == Path("state/ms.outbox.sqlite")


def test_old_schema_version_is_rejected(tmp_path: Path) -> None:
    old = tmp_path / "old.sqlite"
    conn = sqlite3.connect(old)
    conn.execute("PRAGMA user_version = 1")
    conn.close()
    with pytest.raises(OutboxError, match="schema version 1"):
        Outbox(old)


def test_delivery_key_ok_is_processing_id_else_status_and_reason(
    results: list[MsResult], as_no_signal: Callable[[MsResult, str], MsResult]
) -> None:
    ok = results[0]
    assert delivery_key(ok) == ok.processing_id
    failed = as_no_signal(ok, "MODEL_ERROR")
    assert failed.processing_id == ok.processing_id
    assert delivery_key(failed) == f"{ok.processing_id}:NO_SIGNAL:MODEL_ERROR"
    assert delivery_key(as_no_signal(ok, "WARMUP")) != delivery_key(failed)


def test_model_error_and_ok_with_same_processing_id_are_both_enqueued(
    results: list[MsResult], as_no_signal: Callable[[MsResult, str], MsResult]
) -> None:
    ok = results[0]
    failed = as_no_signal(ok, "MODEL_ERROR")
    with Outbox(":memory:") as outbox:
        assert outbox.enqueue(failed) is True
        outbox.mark_sent(delivery_key(failed))
        assert outbox.enqueue(ok) is True
        assert outbox.enqueue(failed) is False
        assert [i.delivery_key for i in outbox.pending()] == [ok.processing_id]
        assert outbox.pending()[0].processing_id == ok.processing_id


def test_is_pending_follows_sent_and_dead(results: list[MsResult]) -> None:
    key = delivery_key(results[0])
    with Outbox(":memory:") as outbox:
        assert outbox.is_pending(key) is False
        outbox.enqueue(results[0])
        assert outbox.is_pending(key) is True
        outbox.mark_sent(key)
        assert outbox.is_pending(key) is False
        outbox.enqueue(results[1])
        outbox.mark_dead(delivery_key(results[1]))
        assert outbox.is_pending(delivery_key(results[1])) is False


def test_fatal_attempts_and_dead_rows(results: list[MsResult]) -> None:
    key = delivery_key(results[0])
    with Outbox(":memory:") as outbox:
        outbox.enqueue(results[0])
        assert outbox.mark_failed(key, "outage") == 0
        assert outbox.mark_failed(key, "422", fatal=True) == 1
        assert outbox.mark_failed(key, "422", fatal=True) == 2
        assert outbox.mark_failed("unknown", "x", fatal=True) == 0
        assert outbox.dead_count() == 0
        outbox.mark_dead(key)
        assert (outbox.pending_count(), outbox.dead_count(), outbox.pending()) == (0, 1, [])
        outbox.mark_sent(key)  # в итоге доставлено: больше не в dead
        assert outbox.dead_count() == 0


def test_dead_count_errors_on_closed(results: list[MsResult]) -> None:
    outbox = Outbox(":memory:")
    outbox.close()
    for call in (outbox.dead_count, lambda: outbox.is_pending("x"), lambda: outbox.mark_dead("x")):
        with pytest.raises(OutboxError):
            call()
