"""Test access guard and journal (S2.3): needs a frozen split, journals only on success."""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.config import DirectionStateLabelerConfig, SplitConfig
from ms_trend.core.errors import DataValidationError
from ms_trend.data.derived_manifest import sha256_file
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.data.split_manifest import (
    SplitManifest,
    SplitNotFrozenError,
    build_split_manifest,
    freeze_manifest,
)
from ms_trend.data.splits import ExampleSet, SplitError, build_split, to_ms
from ms_trend.evaluation.access_log import final_evaluation, read_access_log

if TYPE_CHECKING:
    from pathlib import Path

DAY = 86_400_000
START = to_ms(dt.datetime(2026, 10, 1, tzinfo=dt.UTC))
LABELER = DirectionStateLabelerConfig(kind="direction_state")
SPLIT = SplitConfig(
    train_end=dt.datetime(2026, 10, 16, tzinfo=dt.UTC),
    val_end=dt.datetime(2026, 10, 22, tzinfo=dt.UTC),
)
NOW = dt.datetime(2026, 12, 9, 15, 30, tzinfo=dt.UTC)


class BoomError(RuntimeError):
    pass


@pytest.fixture
def frozen(tmp_path: Path) -> Path:
    days = [*range(1, 16), *range(17, 29)]
    ts = np.concatenate(
        [START + (d - 1) * DAY + np.arange(0, DAY, 30 * MINUTE_MS, dtype=np.int64) for d in days]
    )
    frame = pd.DataFrame(
        {
            "symbol": pd.Categorical(["A"] * ts.size),
            "timestamp": ts,
            "label": np.int8(0),
            "label_available_ts": ts + 13 * MINUTE_MS,
        }
    )
    split = build_split(frame, SPLIT, labeler_purge_bars=LABELER.purge_bars)
    manifest = build_split_manifest(
        ExampleSet(frame, len(frame), 0),
        split,
        SPLIT,
        LABELER,
        frozen_at=NOW,
        code_version="abc",
        inputs={},
    )
    path = tmp_path / "split-manifest.json"
    freeze_manifest(manifest, path)
    return path


def test_without_a_manifest_nothing_runs_and_nothing_is_journaled(tmp_path: Path) -> None:
    log = tmp_path / "reports" / "test-access-log.json"
    calls: list[SplitManifest] = []
    with pytest.raises(SplitNotFrozenError, match="not frozen"):
        final_evaluation(
            calls.append, manifest_path=tmp_path / "none.json", log_path=log, model="m1"
        )
    assert calls == []
    assert not log.exists()
    assert not log.parent.exists()


def test_failed_evaluation_leaves_the_journal_untouched(frozen: Path, tmp_path: Path) -> None:
    log = tmp_path / "log.json"

    def boom(_: SplitManifest) -> None:
        raise BoomError

    with pytest.raises(BoomError):
        final_evaluation(boom, manifest_path=frozen, log_path=log, model="m1")
    assert not log.exists()
    # also when an earlier success is already journaled
    final_evaluation(lambda _: 1, manifest_path=frozen, log_path=log, model="m1", now=NOW)
    before = log.read_bytes()
    with pytest.raises(BoomError):
        final_evaluation(boom, manifest_path=frozen, log_path=log, model="m2")
    assert log.read_bytes() == before


def test_success_appends_who_when_which_model(frozen: Path, tmp_path: Path) -> None:
    log = tmp_path / "reports" / "test-access-log.json"
    seen: list[str] = []

    def evaluate(manifest: SplitManifest) -> str:
        seen.append(manifest.boundaries.test_start.iso)
        return "result"

    got = final_evaluation(evaluate, manifest_path=frozen, log_path=log, model="m1", now=NOW)
    assert got == "result"
    assert seen == ["2026-10-22T00:00:00.000Z"]
    final_evaluation(
        evaluate, manifest_path=frozen, log_path=log, model="m2", now=NOW + dt.timedelta(hours=1)
    )
    data = json.loads(log.read_text(encoding="utf-8"))
    assert data["log_version"] == 1
    first, second = data["entries"]
    assert (first["model"], second["model"]) == ("m1", "m2")
    assert first["accessed_at"] == "2026-12-09T15:30:00.000Z"
    assert second["accessed_at"] == "2026-12-09T16:30:00.000Z"
    assert first["split_manifest_sha256"] == sha256_file(frozen)
    assert first["split_frozen_at"] == "2026-12-09T15:30:00.000Z"
    assert first["test_start"] == "2026-10-22T00:00:00.000Z"
    assert first["user"]
    assert first["code_version"]
    assert "compared" not in first
    assert read_access_log(log) == data["entries"]


def test_compared_models_go_into_the_one_entry(frozen: Path, tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    final_evaluation(
        lambda _: None,
        manifest_path=frozen,
        log_path=log,
        model="m1",
        now=NOW,
        compared=("no_rd=m0",),
    )
    (entry,) = read_access_log(log)
    assert entry["model"] == "m1"
    assert entry["compared"] == ["no_rd=m0"]


def test_split_config_must_still_match_the_freeze(frozen: Path, tmp_path: Path) -> None:
    config = tmp_path / "split.yaml"
    config.write_text(
        "train_end: 2026-10-16T00:00:00Z\nval_end: 2026-10-22T00:00:00Z\nembargo_bars: 64\n",
        encoding="utf-8",
    )
    log = tmp_path / "log.json"
    final_evaluation(
        lambda _: None, manifest_path=frozen, log_path=log, model="m", split_config=config
    )
    assert len(read_access_log(log)) == 1
    config.write_text(
        "train_end: 2026-10-17T00:00:00Z\nval_end: 2026-10-22T00:00:00Z\n", encoding="utf-8"
    )
    with pytest.raises(SplitError, match="changed after the freeze"):
        final_evaluation(
            lambda _: None, manifest_path=frozen, log_path=log, model="m", split_config=config
        )
    assert len(read_access_log(log)) == 1


def test_corrupt_journal_is_an_error_not_overwritten(frozen: Path, tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    log.write_text('{"log_version": 9, "entries": []}', encoding="utf-8")
    calls: list[SplitManifest] = []
    with pytest.raises(DataValidationError, match="cannot read test access log"):
        final_evaluation(calls.append, manifest_path=frozen, log_path=log, model="m")
    assert calls == []  # the test period was not evaluated unjournaled
    assert json.loads(log.read_text(encoding="utf-8"))["log_version"] == 9
    assert read_access_log(tmp_path / "none.json") == []
