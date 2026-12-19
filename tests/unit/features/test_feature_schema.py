"""feature-schema.json: generated from the code, stable hash, committed copy has not drifted."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ms_trend.core.config import FeatureSetConfig, TaskConfig, load_config
from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import DS_COLUMNS, FORBIDDEN_MODEL_INPUTS, LOOKBACK_STEPS
from ms_trend.features import window
from ms_trend.features.schema import (
    build_feature_schema,
    feature_schema_json,
    math_fingerprint,
    read_feature_schema,
    schema_hash,
    write_feature_schema,
)
from ms_trend.features.window import GROUP_ORDER, feature_names

ROOT = Path(__file__).resolve().parents[3]
COMMITTED = ROOT / "manifests" / "feature-schema.json"
CONFIG = ROOT / "configs" / "features" / "window_v1.yaml"
MODEL_CONFIG = ROOT / "configs" / "models" / "direction_1m.yaml"
MODEL_FEATURES = ROOT / "configs" / "features" / "window_v1_rdlag5.yaml"


def test_schema_describes_the_feature_set() -> None:
    schema = build_feature_schema()
    assert schema["feature_set"] == "window_v1"
    assert schema["input_columns"] == list(DS_COLUMNS)
    assert schema["window_size"] == LOOKBACK_STEPS
    assert schema["lookback"] == 48
    assert schema["rd_lag_bars"] == 0
    assert schema["min_window_rows"] == 48
    assert schema["forbidden_inputs"] == sorted(FORBIDDEN_MODEL_INPUTS)
    assert [f["name"] for f in schema["features"]] == list(feature_names())
    assert schema["n_features"] == len(schema["features"])
    for feature in schema["features"]:
        assert set(feature) == {
            "name",
            "dtype",
            "group",
            "description",
            "depends_on_columns",
            "uses_end_timestamp",
            "lookback",
        }
        assert feature["dtype"] == "float32"
        assert set(feature["depends_on_columns"]) <= set(DS_COLUMNS)
    assert "signal_barrier" not in {c for f in schema["features"] for c in f["depends_on_columns"]}


def test_hash_is_the_sha256_of_the_canonical_body_and_stable() -> None:
    first = build_feature_schema()
    second = build_feature_schema(load_config(CONFIG, FeatureSetConfig))
    assert first == second
    body = {k: v for k, v in first.items() if k != "schema_hash"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert first["schema_hash"] == hashlib.sha256(canonical.encode()).hexdigest()
    assert schema_hash(first) == first["schema_hash"]
    shuffled = dict(reversed(list(first.items())))
    assert schema_hash(shuffled) == first["schema_hash"]  # key order does not matter


def test_hash_is_the_same_in_a_fresh_interpreter() -> None:
    code = (
        "from ms_trend.features.schema import build_feature_schema as b; print(b()['schema_hash'])"
    )
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT
    )
    assert out.stdout.strip() == build_feature_schema()["schema_hash"]


@pytest.mark.parametrize(
    "update",
    [
        {"rd_lag_bars": 1},
        {"window_length": 32},
        {"groups": (*GROUP_ORDER[:-1], "time"), "include_time": True},
        {"groups": ("rd_value", "returns")},
        {"version": "v2"},
    ],
)
def test_hash_changes_with_everything_that_changes_the_numbers(update: dict[str, object]) -> None:
    base = FeatureSetConfig(groups=GROUP_ORDER[:-1])
    changed = base.model_copy(update=update)
    assert build_feature_schema(changed)["schema_hash"] != build_feature_schema(base)["schema_hash"]


def test_group_order_in_the_config_does_not_change_the_schema() -> None:
    a = FeatureSetConfig(groups=("rd_value", "returns", "trend"))
    b = FeatureSetConfig(groups=("trend", "returns", "rd_value"))
    assert build_feature_schema(a) == build_feature_schema(b)


def test_committed_schema_is_the_one_of_the_direction_model() -> None:
    features = load_config(MODEL_CONFIG, TaskConfig).features
    assert COMMITTED.read_text(encoding="utf-8") == feature_schema_json(
        build_feature_schema(features)
    )
    assert (
        read_feature_schema(COMMITTED)["schema_hash"]
        == build_feature_schema(features)["schema_hash"]
    )
    assert features == load_config(MODEL_FEATURES, FeatureSetConfig)


def test_write_is_idempotent_and_atomic(tmp_path: Path) -> None:
    path = tmp_path / "m" / "feature-schema.json"
    schema = build_feature_schema()
    assert write_feature_schema(schema, path) is True
    assert write_feature_schema(schema, path) is False
    assert read_feature_schema(path) == schema
    assert [p.name for p in path.parent.iterdir()] == ["feature-schema.json"]


def test_a_damaged_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "feature-schema.json"
    write_feature_schema(build_feature_schema(), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["features"][0]["name"] = "renamed"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DataValidationError, match="damaged"):
        read_feature_schema(path)
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(DataValidationError, match="cannot read"):
        read_feature_schema(path)
    with pytest.raises(DataValidationError, match="cannot read"):
        read_feature_schema(tmp_path / "missing.json")


def test_math_fingerprint_follows_the_maths_not_only_the_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = build_feature_schema()
    assert len(base["math_fingerprint"]) == 64
    assert math_fingerprint(FeatureSetConfig(groups=GROUP_ORDER[:-1])) == base["math_fingerprint"]
    lagged = FeatureSetConfig(groups=GROUP_ORDER[:-1], rd_lag_bars=3)
    assert math_fingerprint(lagged) != base["math_fingerprint"]
    monkeypatch.setattr(window, "EPS_SIGMA", 1e-2)  # same names, same CONSTANTS, other numbers
    changed = build_feature_schema()
    assert [f["name"] for f in changed["features"]] == [f["name"] for f in base["features"]]
    assert changed["math_fingerprint"] != base["math_fingerprint"]
    assert changed["schema_hash"] != base["schema_hash"]


def test_schema_of_a_config_that_cannot_be_built_is_refused() -> None:
    cfg = FeatureSetConfig.model_construct(
        name="x",
        version="v1",
        window_length=64,
        groups=("rd_value",),
        rd_lag_bars=1,
        include_time=False,
    )
    with pytest.raises(ValueError, match="window_length"):
        build_feature_schema(cfg)
