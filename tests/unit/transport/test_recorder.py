"""Рекордер опросов: строки JSONL в дневных gzip-файлах по UTC, читаемых ``gzip.open``."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
from typing import TYPE_CHECKING

from ms_trend.transport.recorder import PollRecord, PollRecorder, iter_records, record_files

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

DAY_MS = 86_400_000
T0 = 1_767_225_600_000  # 2026-01-01T00:00:00Z


def record(ts: int, body: str | None = "{}", **kwargs: object) -> PollRecord:
    values: dict[str, object] = {
        "receive_ts_ms": ts,
        "request_started_ms": ts - 120,
        "status": 200,
        "url_path": "/v1/windows",
        "params": (("readyOnly", "true"),),
        "body": body,
        "size": 2,
        "sha256": hashlib.sha256(b"{}").hexdigest(),
    }
    values.update(kwargs)
    return PollRecord(**values)  # type: ignore[arg-type]


def test_one_json_line_per_poll_with_the_documented_fields(tmp_path: Path) -> None:
    recorder = PollRecorder(tmp_path / "raw")
    assert recorder.write(record(T0 + 5))
    assert recorder.write(record(T0 + 65, body='{"a": "line\\nbreak"}'))
    (file,) = recorder.directory.iterdir()
    assert file.name == "api-2026-01-01.jsonl.gz"
    with gzip.open(file, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert set(first) == {
        "receive_ts_ms",
        "request_started_ms",
        "latency_ms",
        "status",
        "url_path",
        "params",
        "attempts",
        "bytes",
        "sha256",
        "body",
        "error",
    }
    assert (first["latency_ms"], first["params"], first["error"]) == (
        120,
        [["readyOnly", "true"]],
        None,
    )
    assert json.loads(lines[1])["body"] == '{"a": "line\\nbreak"}'


def test_files_rotate_per_utc_day_and_are_listed_in_order(tmp_path: Path) -> None:
    recorder = PollRecorder(tmp_path)
    for ts in (T0 + DAY_MS + 1, T0 + DAY_MS - 1, T0 + 2 * DAY_MS):
        recorder.write(record(ts))
    names = [file.name for file in record_files(tmp_path)]
    assert names == [
        "api-2026-01-01.jsonl.gz",
        "api-2026-01-02.jsonl.gz",
        "api-2026-01-03.jsonl.gz",
    ]
    assert [r["receive_ts_ms"] for r in iter_records(tmp_path)] == [
        T0 + DAY_MS - 1,
        T0 + DAY_MS + 1,
        T0 + 2 * DAY_MS,
    ]


def test_failure_record_has_null_body_and_an_error(tmp_path: Path) -> None:
    PollRecorder(tmp_path).write(
        record(T0, body=None, status=None, error="retries_exhausted", size=0, sha256=None)
    )
    (loaded,) = list(iter_records(tmp_path))
    assert (loaded["body"], loaded["error"], loaded["status"]) == (None, "retries_exhausted", None)


def test_iter_records_single_file_and_blank_lines(tmp_path: Path) -> None:
    file = tmp_path / "api-2026-01-01.jsonl.gz"
    with gzip.open(file, "wt", encoding="utf-8") as handle:
        handle.write(record(T0).as_json() + "\n\n[1]\n")
    assert len(list(iter_records(file))) == 1  # пустая строка и не-объект пропускаются


def test_write_error_is_logged_not_raised(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    recorder = PollRecorder(blocker / "sub")
    with caplog.at_level(logging.ERROR):
        assert recorder.write(record(T0)) is False
    assert "api.record_failed" in caplog.text


def test_truncated_trailing_member_is_dropped_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recorder = PollRecorder(tmp_path)
    recorder.write(record(T0))
    recorder.write(record(T0 + 1))
    file = recorder.path_for(T0)
    third = gzip.compress((record(T0 + 2).as_json() + "\n").encode())
    with file.open("ab") as handle:
        handle.write(third[: len(third) // 2])  # обрыв посередине последнего gzip-блока
    with caplog.at_level(logging.WARNING):
        loaded = list(iter_records(tmp_path))
    assert [r["receive_ts_ms"] for r in loaded] == [T0, T0 + 1]
    assert "api.recording_truncated" in caplog.text


def test_partial_last_line_without_newline_is_dropped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    file = tmp_path / "api-2026-01-01.jsonl.gz"
    with gzip.open(file, "wt", encoding="utf-8") as handle:
        handle.write(record(T0).as_json() + "\n" + record(T0 + 1).as_json()[:30])
    with caplog.at_level(logging.WARNING):
        assert [r["receive_ts_ms"] for r in iter_records(file)] == [T0]
    assert "api.recording_truncated" in caplog.text
