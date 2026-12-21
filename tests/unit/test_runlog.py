"""Журнал запусков: уникальные каталоги, атомарная запись, отсутствие битых запусков."""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING

import pytest

from ms_trend.core.errors import DataValidationError
from ms_trend.runlog import make_run_id, read_run, write_run

if TYPE_CHECKING:
    from pathlib import Path

NOW = dt.datetime(2026, 12, 10, 12, 30, 5, tzinfo=dt.UTC)


def test_run_directory_has_record_and_files(tmp_path: Path) -> None:
    run_id, path = write_run(
        tmp_path, kind="train", document={"metrics": {"f1": 0.5}}, files={"a.md": "x\n"}, now=NOW
    )
    assert run_id.startswith("train-20261210T123005Z-")
    assert path == tmp_path / run_id
    record = read_run(path)
    assert record["run_id"] == run_id
    assert record["kind"] == "train"
    assert record["metrics"] == {"f1": 0.5}
    assert record["created_at"] == "2026-12-10T12:30:05+00:00"
    assert (path / "a.md").read_text(encoding="utf-8") == "x\n"


def test_same_run_twice_gets_a_suffix_and_never_overwrites(tmp_path: Path) -> None:
    first, a = write_run(tmp_path, kind="k", document={"x": 1}, now=NOW)
    second, b = write_run(tmp_path, kind="k", document={"x": 1}, now=NOW)
    assert second == f"{first}-2"
    assert a != b
    assert read_run(a)["run_id"] == first
    assert read_run(b)["run_id"] == second


def test_files_may_quote_the_final_run_id(tmp_path: Path) -> None:
    run_id, path = write_run(
        tmp_path, kind="k", document={}, files=lambda rid: {"r.md": f"run {rid}\n"}, now=NOW
    )
    assert (path / "r.md").read_text(encoding="utf-8") == f"run {run_id}\n"


def test_failed_run_leaves_nothing(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError):
        write_run(tmp_path, kind="k", document={}, files={"../evil": "x"}, now=NOW)
    assert list(tmp_path.iterdir()) == []


def test_run_id_hash_follows_the_document() -> None:
    assert make_run_id("k", {"a": 1}, NOW) == make_run_id("k", {"a": 1}, NOW)
    assert make_run_id("k", {"a": 1}, NOW) != make_run_id("k", {"a": 2}, NOW)


def test_naive_time_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="timezone"):
        write_run(tmp_path, kind="k", document={}, now=dt.datetime(2026, 1, 1))


def test_unreadable_run_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError):
        read_run(tmp_path)
    (tmp_path / "run.json").write_text(json.dumps([1]), encoding="utf-8")
    with pytest.raises(DataValidationError, match="not a JSON object"):
        read_run(tmp_path)
