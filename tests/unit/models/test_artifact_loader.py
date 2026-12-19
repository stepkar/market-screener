"""Loading lightgbm-text and logreg-json artifacts: integrity, schema hash, names, classes."""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from ms_trend.core.errors import ArtifactError, ModelIncompatibleError
from ms_trend.core.types import ReasonCode, Task, Timeframe
from ms_trend.features.schema import schema_hash
from ms_trend.models.artifact import (
    FEATURE_SCHEMA_NAME,
    MANIFEST_NAME,
    MODEL_FILES,
    SUMS_NAME,
    canonical_json_sha256,
    load_artifact,
    reason_for_model_error,
    verify_artifact,
    write_artifact,
)
from ms_trend.models.dummy import DummyDirectionModel, make_dummy_artifact
from ms_trend.models.export import write_direction_artifact
from ms_trend.models.gbm import LgbmDirection
from ms_trend.models.lgbm_text import check_lgbm_text
from ms_trend.models.linear import LogRegDirection
from ms_trend.models.registry import Registry, load_active

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from ms_trend.models.dataset import DirectionMatrix

STAMP = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.UTC)
NAMES = tuple(f"f{i}" for i in range(6))
KINDS = ["lightgbm", "logreg"]
FILES = {"lightgbm": "model.lgb.txt", "logreg": "model.logreg.json"}
KEY = "direction_state/1m"
DATA_INFO: dict[str, Any] = {
    "dataset_manifest_sha256": None,
    "derived_manifest_ids": [],
    "periods": {"train": None, "val": None, "test": None},
}
Model = LgbmDirection | LogRegDirection
Array = np.ndarray[Any, Any]


def full_schema(names: tuple[str, ...] = NAMES) -> dict[str, Any]:
    """A feature schema in the shape of ``build_feature_schema`` with a valid ``schema_hash``."""
    schema: dict[str, Any] = {
        "schema_version": 1,
        "version": "t-1",
        "features": [{"name": name, "dtype": "float32"} for name in names],
    }
    schema["schema_hash"] = schema_hash(schema)
    return schema


@pytest.fixture(scope="module")
def xy(make_xy: Callable[..., tuple[Array, Array]]) -> tuple[Array, Array]:
    return make_xy(1500, 1)


@pytest.fixture(scope="module")
def models(xy: tuple[Array, Array]) -> dict[str, Model]:
    x, y = xy
    lgbm = LgbmDirection({"num_leaves": 7, "n_estimators": 20, "seed": 1, "num_threads": 1}, NAMES)
    logreg = LogRegDirection({"seed": 1}, NAMES)
    return {"lightgbm": lgbm.fit(x, y), "logreg": logreg.fit(x, y)}


def _write(model: Model, root: Path, schema: Mapping[str, Any] | None = None) -> Path:
    return write_direction_artifact(
        root,
        model,
        feature_schema=full_schema() if schema is None else schema,
        label_definition={"label_version": "t-1"},
        created_at=STAMP,
        code_version="test",
        data_info=DATA_INFO,
        metrics={"val": {"n": 1}},
    )


def _rebuild(
    source: Path, root: Path, *, payload: Mapping[str, bytes] | None = None, **fields: Any
) -> Path:
    """The artifact at ``source`` rewritten with other files or manifest fields, hashes redone."""
    manifest = json.loads((source / MANIFEST_NAME).read_text(encoding="utf-8"))
    for key in ("version", "files", "manifest_version"):
        del manifest[key]
    files = {
        p.name: p.read_bytes() for p in source.iterdir() if p.name not in (MANIFEST_NAME, SUMS_NAME)
    }
    return write_artifact(
        root, manifest_fields={**manifest, **fields}, payload={**files, **(payload or {})}
    )


def _as_bytes(obj: object) -> bytes:
    return f"{json.dumps(obj, sort_keys=True, indent=2)}\n".encode()


# ------------------------------------------------------------------ the good path


@pytest.mark.parametrize("kind", KINDS)
def test_a_trained_model_loads_back_identical(
    kind: str, models: dict[str, Model], xy: tuple[Array, Array], tmp_path: Path
) -> None:
    model = models[kind]
    schema = full_schema()
    path = _write(model, tmp_path, schema)
    assert (path / FILES[kind]).is_file()
    assert MODEL_FILES["lightgbm-text" if kind == "lightgbm" else "logreg-json"] == FILES[kind]
    loaded = load_artifact(
        path,
        expected_feature_schema_hash=canonical_json_sha256(schema),
        task=Task.DIRECTION_STATE,
        timeframe=Timeframe.M1,
    )
    assert type(loaded.model) is type(model)
    assert loaded.model.to_bytes() == model.to_bytes()
    assert np.array_equal(loaded.model.predict_proba(xy[0]), model.predict_proba(xy[0]))
    assert loaded.model.classes_ == (-1, 0, 1)
    assert loaded.manifest.metrics_summary == {"val": {"n": 1}}


@pytest.mark.parametrize("kind", KINDS)
def test_the_registry_activates_and_loads_the_artifact(
    kind: str, models: dict[str, Model], tmp_path: Path
) -> None:
    schema = full_schema()
    path = _write(models[kind], tmp_path / "artifacts", schema)
    registry = Registry(tmp_path / "artifacts")
    assert registry.activate(KEY, path.name) == path.name
    active = load_active(
        tmp_path / "artifacts", KEY, expected_feature_schema_hash=canonical_json_sha256(schema)
    )
    assert active.manifest.version == path.name
    assert type(active.model) is type(models[kind])


def test_the_three_schema_hashes_are_three_different_things(
    direction_matrix: DirectionMatrix, feature_schema: dict[str, Any], tmp_path: Path
) -> None:
    model = LogRegDirection({"seed": 1}, direction_matrix.feature_names)
    model.fit(direction_matrix.X, direction_matrix.labels)  # trained on the real feature set
    manifest = verify_artifact(_write(model, tmp_path, feature_schema))
    inner = feature_schema["schema_hash"]
    assert inner == schema_hash(feature_schema)  # sha256 of the schema without that field
    assert manifest.feature_schema.hash == canonical_json_sha256(feature_schema)  # of the file
    assert len({inner, manifest.feature_schema.hash}) == 2


# ------------------------------------------------------------------ integrity


@pytest.mark.parametrize("kind", KINDS)
def test_a_changed_byte_of_the_model_file_fails_the_sha_check(
    kind: str, models: dict[str, Model], tmp_path: Path
) -> None:
    path = _write(models[kind], tmp_path)
    target = path / FILES[kind]
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0x01
    target.write_bytes(bytes(data))
    with pytest.raises(ArtifactError, match=rf"{FILES[kind].replace('.', r'\.')}: sha256 mismatch"):
        load_artifact(path)
    with pytest.raises(ArtifactError, match="sha256 mismatch"):
        verify_artifact(path)


@pytest.mark.parametrize("kind", KINDS)
def test_a_foreign_expected_schema_hash_is_incompatible(
    kind: str, models: dict[str, Model], tmp_path: Path
) -> None:
    path = _write(models[kind], tmp_path)
    with pytest.raises(ModelIncompatibleError, match="feature schema hash mismatch") as info:
        load_artifact(path, expected_feature_schema_hash="ab" * 32)
    assert reason_for_model_error(info.value) is ReasonCode.MODEL_INCOMPATIBLE


@pytest.mark.parametrize("kind", KINDS)
def test_a_broken_schema_hash_inside_the_schema_file_is_refused(
    kind: str, models: dict[str, Model], tmp_path: Path
) -> None:
    schema = full_schema()
    schema["schema_hash"] = "0" * 64  # file, manifest and sums are all written to match it
    path = _write(models[kind], tmp_path, schema)
    assert verify_artifact(path).feature_schema.hash == canonical_json_sha256(schema)
    with pytest.raises(ArtifactError, match="schema_hash does not match") as info:
        load_artifact(path, expected_feature_schema_hash=canonical_json_sha256(schema))
    assert type(info.value) is ArtifactError  # damaged, not merely incompatible
    assert reason_for_model_error(info.value) is ReasonCode.MODEL_UNAVAILABLE


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "names",
    [
        tuple(reversed(NAMES)),
        (*NAMES[:-1], "other"),
        NAMES[:-1],
        (*NAMES, "extra"),
    ],
    ids=["reordered", "renamed", "fewer", "more"],
)
def test_the_feature_names_must_equal_the_schema_in_order(
    kind: str, names: tuple[str, ...], models: dict[str, Model], tmp_path: Path
) -> None:
    schema = full_schema(names)  # a valid schema, but not the one the model was trained on
    source = _write(models[kind], tmp_path / "source")  # the export itself would refuse this
    path = _rebuild(
        source,
        tmp_path / "other",
        payload={FEATURE_SCHEMA_NAME: _as_bytes(schema)},
        feature_schema={"version": schema["version"]},
    )
    assert verify_artifact(path).feature_schema.hash == canonical_json_sha256(schema)
    with pytest.raises(ModelIncompatibleError, match="feature names differ") as info:
        load_artifact(path, expected_feature_schema_hash=canonical_json_sha256(schema))
    assert reason_for_model_error(info.value) is ReasonCode.MODEL_INCOMPATIBLE


@pytest.mark.parametrize("kind", KINDS)
def test_the_manifest_classes_must_be_the_model_classes(
    kind: str, models: dict[str, Model], tmp_path: Path
) -> None:
    source = _write(models[kind], tmp_path / "source")
    wrong = _rebuild(source, tmp_path / "wrong", classes={"0": "NEUTRAL", "1": "BUY_HOLD"})
    with pytest.raises(ModelIncompatibleError, match=r"classes \[0, 1\] differ"):
        load_artifact(wrong)
    odd = _rebuild(source, tmp_path / "odd", classes={"a": "x", "b": "y", "c": "z"})
    with pytest.raises(ArtifactError, match="class codes must be integers"):
        load_artifact(odd)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "schema",
    [
        {"version": "p-0", "features": []},
        {"version": "p-0"},
        {"version": "p-0", "features": [{"name": "x"}]},  # no schema_hash: not a full schema
        ["not", "a", "mapping"],
    ],
    ids=["no_features", "no_features_key", "no_hash", "not_a_mapping"],
)
def test_placeholder_schemas_are_not_checked(
    kind: str, schema: Any, models: dict[str, Model], tmp_path: Path
) -> None:
    source = _write(models[kind], tmp_path / "source")
    path = _rebuild(
        source,
        tmp_path / "placeholder",
        payload={FEATURE_SCHEMA_NAME: _as_bytes(schema)},
        feature_schema={"version": "p-0"},
    )
    loaded = load_artifact(path, expected_feature_schema_hash=canonical_json_sha256(schema))
    assert type(loaded.model) is type(models[kind])


# ------------------------------------------------------------------ foreign model files


@pytest.mark.parametrize("kind", KINDS)
def test_a_model_file_of_another_kind_is_an_artifact_error_naming_the_file(
    kind: str, models: dict[str, Model], tmp_path: Path
) -> None:
    source = _write(models[kind], tmp_path / "source")
    dummy = DummyDirectionModel().to_bytes()
    path = _rebuild(source, tmp_path / "foreign", payload={FILES[kind]: dummy})
    assert verify_artifact(path).model_format == (
        "lightgbm-text" if kind == "lightgbm" else "logreg-json"
    )
    with pytest.raises(ArtifactError, match=rf"{FILES[kind].replace('.', r'\.')}:"):
        load_artifact(path)


def test_a_crafted_lightgbm_text_with_valid_hashes_is_an_artifact_error(
    models: dict[str, Model], tmp_path: Path
) -> None:
    """The review's PoC: ``=objective`` before ``tree_sizes`` makes LightGBM die with SIGSEGV."""
    source = _write(models["lightgbm"], tmp_path / "source")
    evil = models["lightgbm"].to_bytes().replace(b"\ntree_sizes=", b"\n=objective\ntree_sizes=", 1)
    with pytest.raises(ArtifactError, match="the header must be exactly the lines"):
        check_lgbm_text(evil)  # first: the in-process load below must never see this text raw
    path = _rebuild(source, tmp_path / "evil", payload={"model.lgb.txt": evil})
    assert verify_artifact(path).model_format == "lightgbm-text"  # SHA256SUMS and manifest agree
    with pytest.raises(ArtifactError, match="the header must be exactly the lines"):
        load_artifact(path)


@pytest.mark.parametrize("kind", KINDS)
def test_a_model_trained_on_other_features_than_the_schema_lists_is_incompatible(
    kind: str, models: dict[str, Model], xy: tuple[Array, Array], tmp_path: Path
) -> None:
    other_names = tuple(f"g{i}" for i in range(6))
    other: Model = (
        LgbmDirection(
            {"num_leaves": 7, "n_estimators": 20, "seed": 1, "num_threads": 1}, other_names
        )
        if kind == "lightgbm"
        else LogRegDirection({"seed": 1}, other_names)
    ).fit(*xy)
    source = _write(models[kind], tmp_path / "source")  # the schema names f0..f5
    path = _rebuild(source, tmp_path / "swapped", payload={FILES[kind]: other.to_bytes()})
    with pytest.raises(ModelIncompatibleError, match="feature names differ"):
        load_artifact(path)


# ------------------------------------------------------------------ what did not change


def test_dummy_artifacts_load_as_before(tmp_path: Path) -> None:
    path = make_dummy_artifact(tmp_path / "plain", created_at=STAMP, probs=(0.1, 0.2, 0.7))
    manifest = verify_artifact(path)
    loaded = load_artifact(path, expected_feature_schema_hash=manifest.feature_schema.hash)
    assert isinstance(loaded.model, DummyDirectionModel)
    assert loaded.model.probs == (0.1, 0.2, 0.7)
    odd = make_dummy_artifact(
        tmp_path / "odd", created_at=STAMP, feature_schema={"version": "fs-9", "features": ["a"]}
    )
    assert isinstance(load_artifact(odd).model, DummyDirectionModel)
