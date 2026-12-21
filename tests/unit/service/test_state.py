"""Тесты для SQLite-хранилища идемпотентности."""

from __future__ import annotations

import datetime as dt
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import pytest

from ms_trend.core.errors import MarketScreenerError
from ms_trend.core.types import Task
from ms_trend.service.state import (
    PROCESSING_NAMESPACE,
    SCHEMA_VERSION,
    StateError,
    StateStore,
    idempotency_key,
    processing_id,
)

if TYPE_CHECKING:
    from pathlib import Path

T0 = dt.datetime(2026, 1, 1, 3, 29, tzinfo=dt.UTC)
KEY = idempotency_key("BTCUSDT", "1m", 1767238080000, Task.DIRECTION_STATE, "v1")


def _put(store: StateStore, key: str = KEY, text: str = "{}") -> bool:
    return store.put_if_absent(
        key,
        processing_id=processing_id(key),
        task=Task.DIRECTION_STATE,
        symbol="BTCUSDT",
        timeframe="1m",
        window_end_ts_ms=1767238080000,
        model_version="v1",
        result_json=text,
        created_at=T0,
    )


def test_key_is_stable_sha256_and_sensitive_to_every_part() -> None:
    base = ("BTCUSDT", "1m", 1, "direction_state", "v1")
    key = idempotency_key(*base)
    assert key == idempotency_key("BTCUSDT", "1m", 1, Task.DIRECTION_STATE, "v1")
    assert len(key) == 64
    assert int(key, 16) >= 0
    variants = [
        ("ETHUSDT", "1m", 1, "direction_state", "v1"),
        ("BTCUSDT", "5m", 1, "direction_state", "v1"),
        ("BTCUSDT", "1m", 2, "direction_state", "v1"),
        ("BTCUSDT", "1m", 1, "turn_detection", "v1"),
        ("BTCUSDT", "1m", 1, "direction_state", "v2"),
    ]
    assert len({key, *(idempotency_key(*v) for v in variants)}) == 6


@pytest.mark.parametrize(
    "args",
    [
        ("A|B", "1m", 1, "t", "v"),
        ("A", "1|m", 1, "t", "v"),
        ("A", "1m", 1, "t|", "v"),
        ("A", "1m", 1, "t", "|v"),
    ],
)
def test_key_rejects_separator(args: tuple[str, str, int, str, str]) -> None:
    with pytest.raises(ValueError, match="must not contain"):
        idempotency_key(*args)


def test_key_rejects_bad_types() -> None:
    with pytest.raises(ValueError, match="integer"):
        idempotency_key("A", "1m", True, "t", "v")
    with pytest.raises(ValueError, match="integer"):
        idempotency_key("A", "1m", "1", "t", "v")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strings"):
        idempotency_key(1, "1m", 1, "t", "v")  # type: ignore[arg-type]


def test_processing_id_is_uuid5_of_key() -> None:
    assert processing_id(KEY) == str(uuid.uuid5(PROCESSING_NAMESPACE, KEY))
    assert processing_id(KEY) == processing_id(KEY)
    assert processing_id(KEY) != processing_id(KEY + "x")


def test_put_get_has_roundtrip_exact_bytes() -> None:
    text = '{"b": 1, "a": "é"}'
    with StateStore(":memory:") as store:
        assert store.get(KEY) is None
        assert not store.has(KEY)
        assert _put(store, text=text) is True
        assert store.has(KEY)
        stored = store.get(KEY)
    assert stored is not None
    assert stored.result_json == text
    assert stored.processing_id == processing_id(KEY)
    assert stored.task == "direction_state"
    assert stored.symbol == "BTCUSDT"
    assert stored.timeframe == "1m"
    assert stored.window_end_ts_ms == 1767238080000
    assert stored.model_version == "v1"
    assert stored.created_at == "2026-01-01T03:29:00Z"


def test_put_if_absent_keeps_first_writer() -> None:
    with StateStore(":memory:") as store:
        assert _put(store, text="first") is True
        assert _put(store, text="second") is False
        stored = store.get(KEY)
    assert stored is not None
    assert stored.result_json == "first"


def test_created_at_must_be_aware() -> None:
    with StateStore(":memory:") as store, pytest.raises(ValueError, match="aware"):
        store.put_if_absent(
            KEY,
            processing_id="p",
            task="t",
            symbol="s",
            timeframe="1m",
            window_end_ts_ms=1,
            model_version="v",
            result_json="{}",
            created_at=T0.replace(tzinfo=None),
        )


def test_persists_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "state.db"
    store = StateStore(path)
    assert _put(store, text="kept") is True
    store.close()
    with StateStore(path) as again:
        stored = again.get(KEY)
        assert stored is not None
        assert stored.result_json == "kept"
        assert _put(again, text="other") is False
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        conn.close()


def test_closed_store_raises_state_error() -> None:
    store = StateStore(":memory:")
    store.close()
    store.close()  # идемпотентно
    for call in (lambda: store.get(KEY), lambda: store.has(KEY), lambda: _put(store)):
        with pytest.raises(StateError, match="closed"):
            call()


def test_state_error_is_project_error() -> None:
    assert issubclass(StateError, MarketScreenerError)


def test_corrupt_file_raises_state_error(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    path.write_bytes(b"this is not a sqlite database" * 100)
    with pytest.raises(StateError):
        StateStore(path)


def test_unopenable_path_raises_state_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(StateError):
        StateStore(blocker / "state.db")  # родительский путь — файл
    with pytest.raises(StateError):
        StateStore(tmp_path)  # путь указывает на каталог


def test_newer_schema_version_rejected(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    StateStore(path).close()
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(StateError, match="schema version"):
        StateStore(path)


def test_foreign_table_layout_rejected(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE processed (idempotency_key TEXT)")
    conn.commit()
    conn.close()
    with pytest.raises(StateError, match="layout"):
        StateStore(path)


def test_runtime_failure_becomes_state_error(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    with StateStore(path) as store:
        side = sqlite3.connect(path)
        side.execute("DROP TABLE processed")
        side.commit()
        side.close()
        for call in (lambda: store.get(KEY), lambda: store.has(KEY), lambda: _put(store)):
            with pytest.raises(StateError):
                call()


def test_concurrent_put_has_single_winner() -> None:
    with StateStore(":memory:") as store:
        barrier = threading.Barrier(16)

        def attempt(i: int) -> bool:
            barrier.wait()
            return _put(store, text=str(i))

        with ThreadPoolExecutor(16) as pool:
            wins = list(pool.map(attempt, range(16)))
        assert wins.count(True) == 1
        stored = store.get(KEY)
        assert stored is not None
        assert stored.result_json == str(wins.index(True))


def test_iter_results_in_insertion_order_and_batches() -> None:
    with StateStore(":memory:") as store:
        assert list(store.iter_results()) == []
        for index in range(5):
            _put(store, key=f"k{index}", text=f"r{index}")
        assert [r.result_json for r in store.iter_results(batch_size=2)] == [
            f"r{i}" for i in range(5)
        ]
        with pytest.raises(ValueError, match="batch_size"):
            list(store.iter_results(batch_size=0))


def test_iter_results_after_close_raises_state_error() -> None:
    store = StateStore(":memory:")
    store.close()
    with pytest.raises(StateError):
        list(store.iter_results())
