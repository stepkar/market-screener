"""The frozen split manifest: content, canonical JSON, freeze/force semantics (S2.3)."""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.config import DirectionStateLabelerConfig, SplitConfig, config_hash
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.data.split_manifest import (
    SplitAlreadyFrozenError,
    SplitManifest,
    SplitNotFrozenError,
    build_split_manifest,
    freeze_manifest,
    input_digests,
    read_split_manifest,
    split_manifest_json,
    verify_split_config,
)
from ms_trend.data.splits import ExampleSet, SplitError, build_split, to_ms

if TYPE_CHECKING:
    from pathlib import Path

MIN = MINUTE_MS
DAY = 86_400_000
START = to_ms(dt.datetime(2026, 10, 1, tzinfo=dt.UTC))
LABELER = DirectionStateLabelerConfig(kind="direction_state")
FROZEN_AT = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.UTC)


def examples(days: list[int], symbols: tuple[str, ...] = ("AAA", "BBB")) -> ExampleSet:
    frames = []
    for code, name in enumerate(symbols):
        ts = np.concatenate(
            [START + (d - 1) * DAY + np.arange(0, DAY, 10 * MIN, dtype=np.int64) for d in days]
        )
        frames.append(
            pd.DataFrame(
                {
                    "symbol": pd.Categorical([name] * ts.size, categories=list(symbols)),
                    "timestamp": ts,
                    "label": ((ts // MIN + code) % 3 - 1).astype(np.int8),
                    "label_available_ts": ts + 13 * MIN,
                }
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    return ExampleSet(frame=frame, sampled=len(frame) + 7, label_undefined=7)


def cfg(**kw: Any) -> SplitConfig:
    return SplitConfig(
        train_end=dt.datetime(2026, 10, 16, tzinfo=dt.UTC),
        val_end=dt.datetime(2026, 10, 22, tzinfo=dt.UTC),
        **kw,
    )


def manifest_for(
    days: list[int] | None = None, split_cfg: SplitConfig | None = None, **inputs: str | None
) -> SplitManifest:
    ex = examples(days if days is not None else [*range(1, 16), *range(17, 29)])
    split_cfg = split_cfg or cfg()
    split = build_split(ex.frame, split_cfg, labeler_purge_bars=LABELER.purge_bars)
    return build_split_manifest(
        ex,
        split,
        split_cfg,
        LABELER,
        frozen_at=FROZEN_AT,
        code_version="abc123",
        inputs=inputs,
        universe_symbols=2,
    )


def test_manifest_content() -> None:
    m = manifest_for(labels_manifest="f" * 64)
    b = m.boundaries
    assert (b.train_end.ms, b.train_end.iso) == (
        to_ms(dt.datetime(2026, 10, 16, tzinfo=dt.UTC)),
        "2026-10-16T00:00:00.000Z",
    )
    assert b.val_end.iso == "2026-10-22T00:00:00.000Z" == b.test_start.iso
    assert b.mode == "dates"
    assert m.frozen_at == "2026-12-09T12:00:00.000Z"
    assert m.code_version == "abc123"
    assert (m.purge.bars, m.purge.labeler_bars, m.purge.margin_ms) == (12, 12, 0)
    assert "strict" in m.purge.rule
    assert (m.embargo.bars, m.embargo.ms) == (64, 64 * MIN)
    assert m.parts["train"].interval.start is None
    assert m.parts["test"].interval.end is None
    assert m.parts["val"].embargo_until is not None
    assert m.parts["val"].embargo_until.iso == "2026-10-16T01:04:00.000Z"
    assert m.parts["train"].embargo_until is None
    assert m.configs == {"split": config_hash(cfg()), "labeler": config_hash(LABELER)}
    assert m.inputs == {"labels_manifest": "f" * 64}
    assert m.universe_symbols == 2
    assert len(m.folds) == m.n_folds == 5
    assert m.fold_unit == "day"
    assert m.folds[-1].val.interval.end is not None
    assert m.folds[-1].val.interval.end.iso == b.val_end.iso


def test_counts_account_for_every_defined_example() -> None:
    ex = examples([*range(1, 16), *range(17, 29)])
    m = manifest_for()
    kept = sum(p.counts.examples for p in m.parts.values())
    dropped = sum(p.counts.purged + p.counts.embargoed for p in m.parts.values())
    assert kept + dropped == len(ex.frame) == m.examples["defined"]
    assert m.examples == {
        "sampled": len(ex.frame) + 7,
        "label_undefined": 7,
        "defined": len(ex.frame),
        "in_split": kept,
    }
    for part in m.parts.values():
        assert sum(part.counts.classes.values()) == part.counts.examples
        assert sum(part.counts.symbols.values()) == part.counts.examples
        assert set(part.counts.classes) == {"SELL_HOLD", "NEUTRAL", "BUY_HOLD"}
        assert set(part.counts.symbols) == {"AAA", "BBB"}
    assert m.parts["train"].counts.purged == 2  # the 23:50 bar of 10-15 (available 00:03), x2
    assert m.parts["val"].counts.purged == 2  # the 23:50 bar of 10-21
    assert m.parts["test"].counts.embargoed == 2 * 7  # 00:00 .. 01:00 on 10-22, x2 symbols
    for fold in m.folds:
        assert fold.train.counts.examples > 0
        assert fold.val.counts.examples > 0


def test_json_is_canonical_and_round_trips(tmp_path: Path) -> None:
    m = manifest_for()
    text = split_manifest_json(m)
    assert text.endswith("}\n")
    assert text == split_manifest_json(manifest_for())
    path = tmp_path / "split-manifest.json"
    assert freeze_manifest(m, path) == "written"
    assert read_split_manifest(path) == m
    assert json.loads(text)["parts"]["val"]["interval"]["start"]["ms"] == m.boundaries.train_end.ms


def test_empty_part_or_fold_is_an_error() -> None:
    with pytest.raises(SplitError, match="test would be empty"):
        manifest_for(days=list(range(1, 22)))


def test_freeze_is_idempotent_for_an_equal_split(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    first = manifest_for()
    assert freeze_manifest(first, path) == "written"
    raw = path.read_bytes()
    later = first.model_copy(
        update={"frozen_at": "2027-01-01T00:00:00.000Z", "code_version": "zzz"}
    )
    assert freeze_manifest(later, path) == "unchanged"
    assert freeze_manifest(later, path, force=True) == "unchanged"
    assert path.read_bytes() == raw  # the original frozen_at stays


def test_refreezing_with_other_parameters_needs_force(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    first = manifest_for()
    freeze_manifest(first, path)
    raw = path.read_bytes()
    other = manifest_for(split_cfg=cfg(embargo_bars=32))
    with pytest.raises(SplitAlreadyFrozenError, match="--force"):
        freeze_manifest(other, path)
    assert path.read_bytes() == raw  # refused: nothing changed
    assert freeze_manifest(other, path, force=True) == "replaced"
    now = read_split_manifest(path)
    assert now.embargo.bars == 32
    assert now.supersedes is not None
    assert now.supersedes["frozen_at"] == first.frozen_at
    assert now.supersedes["code_version"] == "abc123"
    assert len(now.supersedes["sha256"]) == 64
    assert freeze_manifest(other, path) == "unchanged"  # the new split is now the frozen one


def test_changed_inputs_count_as_a_different_split(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    freeze_manifest(manifest_for(labels_manifest="a" * 64), path)
    with pytest.raises(SplitAlreadyFrozenError):
        freeze_manifest(manifest_for(labels_manifest="b" * 64), path)


def test_read_requires_a_valid_manifest(tmp_path: Path) -> None:
    with pytest.raises(SplitNotFrozenError, match="not frozen"):
        read_split_manifest(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(SplitNotFrozenError, match="cannot read"):
        read_split_manifest(bad)
    bad.write_text('{"manifest_version": 1}', encoding="utf-8")
    with pytest.raises(SplitNotFrozenError):
        read_split_manifest(bad)


def test_force_replaces_an_unreadable_manifest_and_plain_freeze_does_not(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(SplitNotFrozenError):
        freeze_manifest(manifest_for(), path)
    assert path.read_text(encoding="utf-8") == "{broken"
    assert freeze_manifest(manifest_for(), path, force=True) == "replaced"
    now = read_split_manifest(path)
    assert now.supersedes is not None
    assert now.supersedes["frozen_at"] == "unreadable"


def test_labels_outside_the_classes_are_rejected() -> None:
    ex = examples([*range(1, 16), *range(17, 29)])
    bad = ex.frame.assign(label=np.int8(2))
    split = build_split(bad, cfg(), labeler_purge_bars=LABELER.purge_bars)
    with pytest.raises(SplitError, match="outside the classes"):
        build_split_manifest(
            ExampleSet(bad, 0, 0),
            split,
            cfg(),
            LABELER,
            frozen_at=FROZEN_AT,
            code_version="x",
            inputs={},
        )


def test_verify_split_config_detects_changes() -> None:
    m = manifest_for()
    verify_split_config(m, cfg())
    with pytest.raises(SplitError, match="changed after the freeze"):
        verify_split_config(m, cfg(embargo_bars=63))


def test_input_digests(tmp_path: Path) -> None:
    f = tmp_path / "a.json"
    f.write_text("x", encoding="utf-8")
    digests = input_digests(b=None, a=f)
    assert list(digests) == ["a", "b"]
    assert digests["b"] is None
    assert digests["a"] == "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
