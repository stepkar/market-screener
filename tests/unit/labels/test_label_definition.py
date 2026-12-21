"""label-definition.json: содержимое, объединение по задачам, идемпотентность."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from ms_trend.core.config import DirectionStateLabelerConfig, config_hash
from ms_trend.core.errors import DataValidationError
from ms_trend.labels.definition import (
    LabelDefinition,
    build_direction_definition,
    read_label_definition,
    write_label_definition,
)

if TYPE_CHECKING:
    from pathlib import Path

CFG = DirectionStateLabelerConfig(kind="direction_state")


def make(version: str = "abc", **kwargs: object) -> LabelDefinition:
    return build_direction_definition(CFG, code_version=version, **kwargs)  # type: ignore[arg-type]


def test_definition_has_the_arch_5_5_fields() -> None:
    definition = make(
        excluded_counts={"vol_warmup": 60},
        class_distribution={"all": {"SELL_HOLD": 1, "NEUTRAL": 2, "BUY_HOLD": 1}},
    )
    data = definition.model_dump(mode="json")
    assert data["task"] == "direction_state"
    assert data["timeframe"] == "1m"
    assert data["label_version"] == "v1"
    assert data["classes"] == {"-1": "SELL_HOLD", "0": "NEUTRAL", "1": "BUY_HOLD"}
    assert data["params"]["horizon"] == 10
    assert data["params_hash"] == config_hash(CFG)
    assert data["horizon_bars"] == 10
    assert data["availability_lag_bars"] == 12  # H + m - 1
    assert data["label_available_offset_ms"] == 13 * 60_000  # (H + m) минут
    assert data["purge_bars"] == CFG.purge_bars
    assert data["undefined_reasons"] == [
        "vol_warmup",
        "tail_no_future",
        "gap_in_horizon",
        "stale_in_horizon",
        "duration_censored",
    ]
    assert data["excluded_counts"] == {"vol_warmup": 60}
    assert data["class_distribution"]["all"]["NEUTRAL"] == 2
    assert data["signal_barrier_used"] is False
    assert "formula" in data
    assert "label_available_ts" in data["label_available_ts_rule"]


def test_signal_barrier_flag_cannot_be_true() -> None:
    data = make().model_dump(mode="json") | {"signal_barrier_used": True}
    with pytest.raises(ValueError, match="signal_barrier_used"):
        LabelDefinition.model_validate(data)


def test_write_is_idempotent_ignoring_code_version(tmp_path: Path) -> None:
    path = tmp_path / "m" / "label-definition.json"
    assert write_label_definition(make("one"), path) is True
    first = path.read_bytes()
    assert write_label_definition(make("two"), path) is False
    assert path.read_bytes() == first
    changed = make(excluded_counts={"tail_no_future": 3})
    assert write_label_definition(changed, path) is True
    assert read_label_definition(path, "direction_state", "1m").excluded_counts == {
        "tail_no_future": 3
    }
    assert path.read_text(encoding="utf-8").endswith("}\n")


def test_other_tasks_survive_a_write(tmp_path: Path) -> None:
    path = tmp_path / "label-definition.json"
    path.write_text(
        json.dumps({"definition_version": 1, "tasks": {"turn_detection/1m": {"x": 1}}}),
        encoding="utf-8",
    )
    write_label_definition(make(), path)
    tasks = json.loads(path.read_text(encoding="utf-8"))["tasks"]
    assert tasks["turn_detection/1m"] == {"x": 1}
    assert set(tasks) == {"turn_detection/1m", "direction_state/1m"}


def test_unreadable_or_foreign_files_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "label-definition.json"
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(DataValidationError, match="cannot read label definition"):
        write_label_definition(make(), path)
    path.write_text(json.dumps({"definition_version": 7, "tasks": {}}), encoding="utf-8")
    with pytest.raises(DataValidationError, match="cannot read label definition"):
        write_label_definition(make(), path)
    path.write_text(json.dumps({"definition_version": 1, "tasks": {}}), encoding="utf-8")
    with pytest.raises(DataValidationError, match="no definition for direction_state/1m"):
        read_label_definition(path, "direction_state", "1m")
    path.write_text(
        json.dumps({"definition_version": 1, "tasks": {"direction_state/1m": {"task": 1}}}),
        encoding="utf-8",
    )
    with pytest.raises(DataValidationError, match="invalid label definition"):
        read_label_definition(path, "direction_state", "1m")
