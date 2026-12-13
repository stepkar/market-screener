"""``train``: deterministic, test part never read, baselines fitted on train labels only."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import shutil
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from ms_trend.data.splits import SplitError
from ms_trend.models.artifact import load_artifact
from ms_trend.models.baselines import RuleBasedDirection
from ms_trend.train import run_train

from .conftest import LABEL_VERSION, baseline_model, in_repo, other_split_config

if TYPE_CHECKING:
    from pathlib import Path

    from ms_trend.workflow import DataPaths

    from .conftest import Part1

STAMP = dt.datetime(2026, 12, 10, tzinfo=dt.UTC)


def _boundaries(part1: Part1) -> dict[str, int]:
    doc = json.loads((part1.work / "manifests/split-manifest.json").read_text(encoding="utf-8"))
    return {key: int(value["ms"]) for key, value in doc["boundaries"].items() if key != "mode"}


def _copy_with(
    part1: Part1, tmp: Path, *, poison_from: int, poison_to: int | None, nan_features: bool = True
) -> DataPaths:
    """Copy labels and features; rows in ``[poison_from, poison_to)`` get flipped labels/NaN."""
    labels = tmp / "data/labels/direction_state/1m" / LABEL_VERSION
    features = tmp / "data/features"
    shutil.copytree(part1.work / "data/labels/direction_state/1m" / LABEL_VERSION, labels)
    shutil.copytree(part1.work / "data/features", features)
    for path in labels.glob("*.parquet"):
        frame = pd.read_parquet(path)
        ms = frame["timestamp"].dt.as_unit("ms").astype("int64")
        hit = ms >= poison_from if poison_to is None else (ms >= poison_from) & (ms < poison_to)
        frame.loc[hit, "label"] = -frame.loc[hit, "label"]
        frame.to_parquet(path)
    for path in features.rglob("*.parquet") if nan_features else ():
        frame = pd.read_parquet(path)
        ms = frame["timestamp"].dt.as_unit("ms").astype("int64")
        hit = ms >= poison_from if poison_to is None else (ms >= poison_from) & (ms < poison_to)
        numeric = frame.columns.difference(["symbol", "timestamp"])
        frame.loc[hit, numeric] = np.nan
        frame.to_parquet(path)
    return dataclasses.replace(
        part1.paths(),
        labels_dir=labels,
        labels_manifest=None,
        features_root=features,
        features_manifest=None,
    )


def test_train_twice_is_the_same_model_and_report(part1: Part1, tmp_path: Path) -> None:
    with in_repo():
        first = run_train(part1.train_request(tmp_path / "a", created_at=STAMP))
        second = run_train(part1.train_request(tmp_path / "b", created_at=STAMP))
        again = run_train(part1.train_request(tmp_path / "a", created_at=STAMP))
    assert first.version == second.version
    assert first.model_sha256 == second.model_sha256
    assert first.metrics == second.metrics
    assert first.baselines == second.baselines
    assert not first.reused
    assert again.reused
    assert again.version == first.version


def test_creation_date_changes_the_version_only(part1: Part1, tmp_path: Path) -> None:
    with in_repo():
        base = run_train(part1.train_request(tmp_path / "a", created_at=STAMP))
        later = run_train(part1.train_request(tmp_path / "b", created_at=STAMP.replace(day=11)))
    assert base.version != later.version
    assert base.model_sha256 == later.model_sha256
    assert {k: v for k, v in base.metrics.items() if k != "baselines"} == {
        k: v for k, v in later.metrics.items() if k != "baselines"
    }


def test_test_part_never_enters_training(part1: Part1, tmp_path: Path) -> None:
    """NaN features and flipped labels of the test part: same model, same calibration, same cut."""
    bounds = _boundaries(part1)
    poisoned = _copy_with(
        part1, tmp_path / "copy", poison_from=bounds["test_start"], poison_to=None
    )
    with in_repo():
        clean = run_train(
            part1.train_request(
                tmp_path / "clean",
                paths=dataclasses.replace(
                    part1.paths(), labels_manifest=None, features_manifest=None
                ),
                created_at=STAMP,
            )
        )
        dirty = run_train(part1.train_request(tmp_path / "dirty", paths=poisoned, created_at=STAMP))
    assert dirty.model_sha256 == clean.model_sha256
    assert dirty.metrics == clean.metrics
    head = load_artifact(dirty.path).manifest
    assert head.calibration == load_artifact(clean.path).manifest.calibration
    assert head.postprocess == load_artifact(clean.path).manifest.postprocess


def test_poisoning_val_does_change_the_model(part1: Part1, tmp_path: Path) -> None:
    """Control for the test above: flipped val labels do show in the model."""
    bounds = _boundaries(part1)
    poisoned = _copy_with(
        part1,
        tmp_path / "copy",
        poison_from=bounds["train_end"] + 3_600_000,
        poison_to=bounds["test_start"],
        nan_features=False,
    )
    with in_repo():
        clean = run_train(
            part1.train_request(
                tmp_path / "clean",
                paths=dataclasses.replace(
                    part1.paths(), labels_manifest=None, features_manifest=None
                ),
                created_at=STAMP,
            )
        )
        dirty = run_train(part1.train_request(tmp_path / "dirty", paths=poisoned, created_at=STAMP))
    assert dirty.metrics != clean.metrics


def test_baselines_use_train_labels_only(part1: Part1) -> None:
    doc = json.loads((part1.work / "manifests/split-manifest.json").read_text(encoding="utf-8"))
    counts = doc["parts"]["train"]["counts"]["classes"]
    total = sum(counts.values())
    expected = (counts["SELL_HOLD"] / total, counts["NEUTRAL"] / total, counts["BUY_HOLD"] / total)
    for name in ("majority", "stratified"):
        shares = baseline_model(part1, name).shares
        assert shares == pytest.approx(expected, abs=1e-6)
    assert isinstance(baseline_model(part1, "rule_based"), RuleBasedDirection)


def test_require_frozen_without_manifest(part1: Part1, tmp_path: Path) -> None:
    paths = dataclasses.replace(part1.paths(), split_manifest=tmp_path / "missing.json")
    with in_repo(), pytest.raises(SplitError):
        run_train(part1.train_request(tmp_path / "a", paths=paths))


def test_changed_split_config_is_refused(part1: Part1, tmp_path: Path) -> None:
    other = other_split_config(tmp_path)
    with in_repo(), pytest.raises(SplitError):
        run_train(part1.train_request(tmp_path / "a", split_config=other))
