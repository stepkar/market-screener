"""``infer`` and the pipeline with a ``DirectionHead``: ms-result.v1, parity, fail-closed."""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.features.schema import schema_hash
from ms_trend.models.artifact import load_artifact
from ms_trend.models.dataset import load_feature_matrix
from ms_trend.models.direction_head import DirectionHead
from ms_trend.models.export import write_direction_artifact
from ms_trend.models.registry import Registry
from ms_trend.service.contract import MsResult
from ms_trend.workflow import load_task

from .conftest import (
    CONFIG,
    FEATURES_VERSION,
    LABELER,
    NOW_OF_READY,
    READY,
    SPLIT_CONFIG,
    in_repo,
)

if TYPE_CHECKING:
    from pathlib import Path

    from .conftest import Part1

STAMP = dt.datetime(2026, 12, 10, 1, 0, tzinfo=dt.UTC)
KEY = "direction_state/1m"
MINUTE = 60_000


def _infer(artifacts: Path, window: Path = READY) -> tuple[int, str]:
    args = ["infer", "--window", str(window), "--artifacts-dir", str(artifacts)]
    args += ["--now", NOW_OF_READY]
    with in_repo():
        result = CliRunner().invoke(app, args)
    return result.exit_code, result.output


def _results(output: str) -> list[MsResult]:
    return [
        MsResult.model_validate_json(line) for line in output.splitlines() if line.startswith("{")
    ]


def _variant(
    part1: Part1,
    tmp: Path,
    *,
    postprocess: dict[str, Any] | None = None,
    schema_patch: dict[str, Any] | None = None,
) -> Path:
    """The trained model re-exported with another post-processing or a tampered schema."""
    source = part1.work / "artifacts/direction_state/1m" / part1.version
    loaded = load_artifact(source)
    schema = json.loads((source / "feature-schema.json").read_text(encoding="utf-8"))
    if schema_patch:
        schema.update(schema_patch)
        schema["schema_hash"] = schema_hash(schema)  # a consistent file this code cannot rebuild
    label = json.loads((source / "label-definition.json").read_text(encoding="utf-8"))
    path = write_direction_artifact(
        tmp / "artifacts",
        loaded.model,  # type: ignore[arg-type]
        feature_schema=schema,
        label_definition=label,
        created_at=STAMP,
        data_info=loaded.manifest.data.model_dump(mode="json"),
        metrics={},
        calibration=loaded.manifest.calibration,
        postprocess=postprocess if postprocess is not None else loaded.manifest.postprocess,
    )
    Registry(tmp / "artifacts").activate(KEY, path.name)
    return tmp / "artifacts"


def test_infer_prints_a_valid_ms_result(part1: Part1) -> None:
    code, out = _infer(part1.work / "artifacts")
    assert code == 0, out
    [result] = _results(out)
    assert result.schema_version == "ms-result.v1"
    assert result.status == "OK"
    assert result.symbol == "BTCUSDT"
    assert result.model is not None
    assert result.model.version == part1.version
    assert result.prediction is not None
    assert sum(result.prediction.probabilities.values()) == pytest.approx(1.0)


def test_infer_matches_the_offline_row(part1: Part1, tmp_path: Path) -> None:
    """Window through the pipeline equals the stored-feature row through ``predict_matrix``."""
    window = json.loads(READY.read_text(encoding="utf-8"))["items"][0]
    end = int(window["windowEndTimestamp"])
    features = pd.read_parquet(
        part1.work / f"data/features/1m/{FEATURES_VERSION}/BTCUSDT.parquet", columns=["timestamp"]
    )
    stored = pd.DatetimeIndex(features["timestamp"]).as_unit("ms").asi8
    stored = stored[stored <= end]
    contiguous = stored[::-1] == end - MINUTE * np.arange(stored.size)
    available = int(np.argmin(contiguous)) if not contiguous.all() else stored.size
    artifacts = part1.work / "artifacts"
    source = load_artifact(artifacts / "direction_state/1m" / part1.version)
    tuned_k = source.manifest.postprocess["k"]
    assert isinstance(tuned_k, int)
    if tuned_k > available:  # the ready window sits early in the fixture's feature rows
        clipped = {**source.manifest.postprocess, "k": available}
        artifacts = _variant(part1, tmp_path, postprocess=clipped)
    [result] = _results(_infer(artifacts)[1])
    assert result.prediction is not None
    assert result.model is not None
    task, _, _ = load_task(CONFIG, split_config=SPLIT_CONFIG, labeler_config=LABELER)
    loaded = load_artifact(artifacts / "direction_state/1m" / str(result.model.version))
    head = DirectionHead.from_artifact(loaded, task.features)
    k = head.postprocessor.k
    stamps = np.asarray([end - i * MINUTE for i in range(k - 1, -1, -1)], dtype=np.int64)
    frame = pd.DataFrame(
        {"symbol": "BTCUSDT", "timestamp": stamps, "label": 0, "label_available_ts": stamps}
    )
    matrix = load_feature_matrix(part1.work / "data/features", frame, task.features)
    offline = head.predict_matrix(matrix.X, np.asarray(["BTCUSDT"] * k), stamps)
    assert offline.rows.tolist() == [k - 1]
    names = ("SELL_HOLD", "NEUTRAL", "BUY_HOLD")
    online = [result.prediction.probabilities[name] for name in names]
    served, confidence = offline.output.reported()
    assert online == pytest.approx(served[0].tolist(), abs=1e-5)
    assert result.prediction.code == int(offline.output.labels[0])
    assert result.prediction.abstained is bool(offline.output.abstained[0])
    assert result.prediction.confidence == pytest.approx(float(confidence[0]), abs=1e-5)


def test_off_grid_window_end_is_no_signal(part1: Part1, tmp_path: Path) -> None:
    document = json.loads(READY.read_text(encoding="utf-8"))
    item = document["items"][0]
    item["windowStartTimestamp"] -= 1  # earlier: the bar is closed, only the grid is off
    item["windowEndTimestamp"] -= 1
    window = tmp_path / "off_grid.json"
    window.write_text(json.dumps(document), encoding="utf-8")
    code, out = _infer(part1.work / "artifacts", window)
    assert code == 0, out
    [result] = _results(out)
    assert result.status == "NO_SIGNAL"
    assert result.reason is not None
    assert result.reason.value == "GAP"
    assert result.prediction is None


def test_abstention_is_an_ok_neutral_result(part1: Part1, tmp_path: Path) -> None:
    source = load_artifact(part1.work / "artifacts/direction_state/1m" / part1.version)
    strict = {**source.manifest.postprocess, "tau_conf": 0.99}
    artifacts = _variant(part1, tmp_path, postprocess=strict)
    code, out = _infer(artifacts)
    assert code == 0, out
    [result] = _results(out)
    assert result.status == "OK"
    assert result.prediction is not None
    assert result.prediction.abstained is True
    assert result.prediction.code == 0
    assert result.prediction.label == "NEUTRAL"


def test_schema_that_the_code_cannot_rebuild_is_incompatible(part1: Part1, tmp_path: Path) -> None:
    artifacts = _variant(part1, tmp_path, schema_patch={"math_fingerprint": "0" * 64})
    code, out = _infer(artifacts)
    assert code == 0, out
    [result] = _results(out)
    assert result.status == "NO_SIGNAL"
    assert result.reason is not None
    assert result.reason.value == "MODEL_INCOMPATIBLE"


def test_missing_window_file_fails(part1: Part1, tmp_path: Path) -> None:
    code, out = _infer(part1.work / "artifacts", tmp_path / "nope.json")
    assert code == 1
    assert "cannot read" in out
