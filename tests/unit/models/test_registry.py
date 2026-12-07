"""Tests for the model registry."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest

from ms_trend.core.errors import ArtifactError, ModelIncompatibleError, ModelNotFoundError
from ms_trend.core.types import Task, Timeframe
from ms_trend.models.artifact import verify_artifact
from ms_trend.models.dummy import DummyDirectionModel
from ms_trend.models.registry import (
    Registry,
    VersionRecord,
    format_key,
    load_active,
    parse_key,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

KEY = "direction_state/1m"


def test_parse_key() -> None:
    assert parse_key("direction_state/1m") == (Task.DIRECTION_STATE, Timeframe.M1)
    assert parse_key("turn_detection:5m") == (Task.TURN_DETECTION, Timeframe.M5)
    assert format_key(Task.DIRECTION_STATE, Timeframe.M1) == KEY


@pytest.mark.parametrize(
    "key",
    [
        "",
        "direction_state",
        "../1m",
        "direction_state/../x",
        "nope/1m",
        "direction_state/7m",
        "direction_state/1m/extra",
        "/etc/passwd",
        "direction_state/1m/..",
    ],
)
def test_invalid_keys_rejected(key: str, artifacts_dir: Path) -> None:
    with pytest.raises(ArtifactError, match="invalid registry key"):
        parse_key(key)
    with pytest.raises(ArtifactError):
        Registry(artifacts_dir).activate(key, "ds-1m-20261207-00000000")


@pytest.mark.parametrize(
    "version",
    [
        "../x",
        "ds-1m-20261207-0000000",
        "DS-1m-20261207-00000000",
        "ds-1m-20261207-0000000g",
        "ds-1m-20261207-00000000/..",
        "",
        "ds-1m-20261207-00000000\n",
    ],
)
def test_invalid_versions_rejected(version: str, artifacts_dir: Path) -> None:
    registry = Registry(artifacts_dir)
    with pytest.raises(ArtifactError, match="invalid version"):
        registry.activate(KEY, version)
    assert not registry.path.exists()


def test_empty_registry(artifacts_dir: Path) -> None:
    registry = Registry(artifacts_dir)
    assert registry.active(KEY) is None
    assert registry.list_versions() == []
    state = registry.state()
    assert state.active == {}
    assert state.history == []


def test_activate_writes_registry_json(
    artifacts_dir: Path, make_artifact: Callable[..., Path]
) -> None:
    a = make_artifact(artifacts_dir, day=1)
    registry = Registry(artifacts_dir)
    assert registry.activate("direction_state:1m", a.name) == a.name
    data = json.loads((artifacts_dir / "registry.json").read_text())
    assert data["registry_version"] == 1
    assert data["active"] == {KEY: a.name}
    (entry,) = data["history"]
    assert entry["key"] == KEY
    assert entry["action"] == "activate"
    assert entry["from"] is None
    assert entry["to"] == a.name
    assert entry["at"].startswith("20")
    assert sorted(p.name for p in artifacts_dir.iterdir()) == ["direction_state", "registry.json"]


def test_activate_same_version_is_noop(
    artifacts_dir: Path, make_artifact: Callable[..., Path]
) -> None:
    a = make_artifact(artifacts_dir, day=1)
    registry = Registry(artifacts_dir)
    registry.activate(KEY, a.name)
    before = registry.path.read_bytes()
    registry.activate(KEY, a.name)
    assert registry.path.read_bytes() == before


def test_activate_then_rollback(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    a, b = (make_artifact(artifacts_dir, day=d) for d in (1, 2))
    registry = Registry(artifacts_dir)
    registry.activate(KEY, a.name)
    registry.activate(KEY, b.name)
    assert registry.active(KEY) == b.name
    assert registry.rollback(KEY) == a.name
    assert registry.active(KEY) == a.name
    history = registry.state().history
    assert [(h.action, h.from_, h.to) for h in history] == [
        ("activate", None, a.name),
        ("activate", a.name, b.name),
        ("rollback", b.name, a.name),
    ]
    with pytest.raises(ArtifactError, match="nothing to roll back"):
        registry.rollback(KEY)


def test_double_rollback(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    a, b, c = (make_artifact(artifacts_dir, day=d) for d in (1, 2, 3))
    registry = Registry(artifacts_dir)
    for item in (a, b, c):
        registry.activate(KEY, item.name)
    assert registry.rollback(KEY) == b.name
    assert registry.rollback(KEY) == a.name
    assert registry.active(KEY) == a.name
    with pytest.raises(ArtifactError, match="nothing to roll back"):
        registry.rollback(KEY)


def test_activate_after_rollback_then_rollback(
    artifacts_dir: Path, make_artifact: Callable[..., Path]
) -> None:
    a, b, c = (make_artifact(artifacts_dir, day=d) for d in (1, 2, 3))
    registry = Registry(artifacts_dir)
    registry.activate(KEY, a.name)
    registry.activate(KEY, b.name)
    registry.rollback(KEY)
    registry.activate(KEY, c.name)
    assert registry.rollback(KEY) == a.name


def test_rollback_empty_history(artifacts_dir: Path) -> None:
    with pytest.raises(ArtifactError, match="nothing to roll back for direction_state/1m"):
        Registry(artifacts_dir).rollback(KEY)


def test_rollback_target_must_verify(
    artifacts_dir: Path, make_artifact: Callable[..., Path]
) -> None:
    a, b = (make_artifact(artifacts_dir, day=d) for d in (1, 2))
    registry = Registry(artifacts_dir)
    registry.activate(KEY, a.name)
    registry.activate(KEY, b.name)
    (a / "metrics.json").write_text("{}\n\n", encoding="utf-8")
    before = registry.path.read_bytes()
    with pytest.raises(ArtifactError, match="sha256 mismatch"):
        registry.rollback(KEY)
    assert registry.path.read_bytes() == before
    assert registry.active(KEY) == b.name


def test_activate_tampered_refused_registry_unchanged(
    artifacts_dir: Path, make_artifact: Callable[..., Path]
) -> None:
    a, b = (make_artifact(artifacts_dir, day=d) for d in (1, 2))
    registry = Registry(artifacts_dir)
    registry.activate(KEY, a.name)
    before = registry.path.read_bytes()
    (b / "model.dummy.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ArtifactError):
        registry.activate(KEY, b.name)
    assert registry.path.read_bytes() == before


def test_activate_missing_version(artifacts_dir: Path) -> None:
    with pytest.raises(ModelNotFoundError):
        Registry(artifacts_dir).activate(KEY, "ds-1m-20261207-00000000")


def test_activate_wrong_task_dir(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    a = make_artifact(artifacts_dir)
    other = artifacts_dir / "turn_detection" / "1m"
    other.mkdir(parents=True)
    a.rename(other / a.name)
    with pytest.raises(ModelIncompatibleError, match="task mismatch"):
        Registry(artifacts_dir).activate("turn_detection/1m", a.name)


def test_registry_write_is_atomic(
    artifacts_dir: Path, make_artifact: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = (make_artifact(artifacts_dir, day=d) for d in (1, 2))
    registry = Registry(artifacts_dir)
    registry.activate(KEY, a.name)
    before = registry.path.read_bytes()

    def boom(src: object, dst: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(ArtifactError, match="cannot write"):
        registry.activate(KEY, b.name)
    monkeypatch.undo()
    assert registry.path.read_bytes() == before
    assert sorted(p.name for p in artifacts_dir.iterdir()) == ["direction_state", "registry.json"]


def test_registry_write_cleans_temp_on_unexpected_error(
    artifacts_dir: Path, make_artifact: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    a = make_artifact(artifacts_dir)

    def boom(src: object, dst: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(KeyboardInterrupt):
        Registry(artifacts_dir).activate(KEY, a.name)
    monkeypatch.undo()
    assert sorted(p.name for p in artifacts_dir.iterdir()) == ["direction_state"]


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        '{"registry_version": 2}',
        '{"registry_version": 1, "active": {"../x": "ds-1m-20261207-00000000"}}',
        '{"registry_version": 1, "active": {"direction_state/1m": "../../etc"}}',
        '{"registry_version": 1, "unknown": 1}',
        '{"registry_version": 1, "history": [{"key": "bad", "action": "activate", '
        '"from": null, "to": "ds-1m-20261207-00000000", "at": "2026-12-07T00:00:00Z"}]}',
        '{"registry_version": 1, "history": [{"key": "direction_state/1m", "action": "activate", '
        '"from": "x", "to": "ds-1m-20261207-00000000", "at": "2026-12-07T00:00:00Z"}]}',
        '{"registry_version": 1, "history": [{"key": "direction_state/1m", "action": "activate", '
        '"from": null, "to": "x", "at": "2026-12-07T00:00:00Z"}]}',
    ],
)
def test_corrupt_registry_rejected(artifacts_dir: Path, content: str) -> None:
    artifacts_dir.mkdir()
    (artifacts_dir / "registry.json").write_text(content, encoding="utf-8")
    with pytest.raises(ArtifactError):
        Registry(artifacts_dir).state()


def test_list_versions(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    a, b = (make_artifact(artifacts_dir, day=d) for d in (1, 2))
    (artifacts_dir / "direction_state" / "1m" / ".tmp-abc").mkdir()
    (artifacts_dir / "direction_state" / "1m" / "garbage").mkdir()
    (artifacts_dir / "direction_state" / "1m" / "file.txt").write_text("x", encoding="utf-8")
    registry = Registry(artifacts_dir)
    registry.activate(KEY, b.name)
    expected = [VersionRecord(KEY, a.name, False), VersionRecord(KEY, b.name, True)]
    assert registry.list_versions() == expected
    assert registry.list_versions("direction_state:1m") == expected
    assert registry.list_versions("turn_detection/1m") == []


def test_load_active(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    a = make_artifact(artifacts_dir, probs=(0.2, 0.3, 0.5))
    registry = Registry(artifacts_dir)
    with pytest.raises(ModelNotFoundError):
        load_active(artifacts_dir, KEY)
    registry.activate(KEY, a.name)
    loaded = load_active(artifacts_dir, KEY)
    assert isinstance(loaded.model, DummyDirectionModel)
    assert loaded.model.probs == (0.2, 0.3, 0.5)
    good = verify_artifact(a).feature_schema.hash
    assert load_active(artifacts_dir, KEY, expected_feature_schema_hash=good).path == a
    with pytest.raises(ModelIncompatibleError, match="feature schema hash mismatch"):
        load_active(artifacts_dir, KEY, expected_feature_schema_hash="1" * 64)


@pytest.mark.parametrize(
    "content",
    [
        '{"registry_version": 1, "active": {"direction_state:1m": "ds-1m-20261207-00000000"}}',
        '{"registry_version": 1, "history": [{"key": "direction_state:1m", "action": "activate", '
        '"from": null, "to": "ds-1m-20261207-00000000", "at": "2026-12-07T00:00:00Z"}]}',
    ],
)
def test_non_canonical_keys_rejected(artifacts_dir: Path, content: str) -> None:
    artifacts_dir.mkdir()
    (artifacts_dir / "registry.json").write_text(content, encoding="utf-8")
    with pytest.raises(ArtifactError, match="non-canonical registry key"):
        Registry(artifacts_dir).state()


def test_oserror_wrapped_in_registry(
    artifacts_dir: Path, make_artifact: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    a = make_artifact(artifacts_dir)
    registry = Registry(artifacts_dir)

    def denied(*_a: object, **_k: object) -> None:
        raise PermissionError("denied")

    with monkeypatch.context() as ctx:
        ctx.setattr("pathlib.Path.mkdir", denied)
        with pytest.raises(ArtifactError, match=r"cannot write.*denied"):
            registry.activate(KEY, a.name)
    with monkeypatch.context() as ctx:
        ctx.setattr("tempfile.mkstemp", denied)
        with pytest.raises(ArtifactError, match=r"cannot write.*denied"):
            registry.activate(KEY, a.name)
    with monkeypatch.context() as ctx:
        ctx.setattr("pathlib.Path.iterdir", denied)
        with pytest.raises(ArtifactError, match=r"cannot list.*denied"):
            registry.list_versions()
    assert not registry.path.exists()
