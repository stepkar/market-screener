"""Tests for the dummy direction model and artifact builder."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest

from ms_trend.core.errors import ArtifactError
from ms_trend.core.protocols import Model
from ms_trend.core.types import Task
from ms_trend.models import dummy
from ms_trend.models.artifact import verify_artifact
from ms_trend.models.dummy import DummyDirectionModel, make_dummy_artifact

if TYPE_CHECKING:
    from pathlib import Path

T0 = dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC)


def test_protocol_and_basics() -> None:
    model = DummyDirectionModel()
    assert isinstance(model, Model)
    assert model.task is Task.DIRECTION_STATE
    assert model.classes_ == (-1, 0, 1)
    x = np.zeros((4, 3), dtype=np.float32)
    assert model.fit(x, np.zeros(4, dtype=np.int8)) is model
    proba = model.predict_proba(x)
    assert proba.dtype == np.float32
    assert proba.shape == (4, 3)
    assert np.allclose(proba, [0.25, 0.5, 0.25])
    assert model.predict_proba(x[:0]).shape == (0, 3)


@pytest.mark.parametrize(
    "probs",
    [
        (0.5, 0.5, 0.5),
        (-0.1, 0.6, 0.5),
        (float("nan"), 0.5, 0.5),
        (1.0, 0.0, float("inf")),
        (1.0, 0.0),
    ],
)
def test_invalid_probs(probs: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="probs"):
        DummyDirectionModel(probs)  # type: ignore[arg-type]


def test_save_load_roundtrip(tmp_path: Path) -> None:
    model = DummyDirectionModel((0.1, 0.3, 0.6))
    model.save(tmp_path / "m")
    assert (tmp_path / "m" / "model.dummy.json").is_file()
    assert DummyDirectionModel.load(tmp_path / "m").probs == (0.1, 0.3, 0.6)


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        '{"format": "other", "probs": [0.2, 0.3, 0.5]}',
        '{"format": "dummy-json", "probs": [1]}',
        '{"format": "dummy-json", "probs": ["a", "b", "c"]}',
        '{"format": "dummy-json", "probs": [0.9, 0.9, 0.9]}',
    ],
)
def test_load_rejects_bad_files(tmp_path: Path, content: str) -> None:
    (tmp_path / "model.dummy.json").write_text(content, encoding="utf-8")
    with pytest.raises(ArtifactError):
        DummyDirectionModel.load(tmp_path)


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="cannot read"):
        DummyDirectionModel.load(tmp_path)


def test_deterministic_artifact_bytes(tmp_path: Path) -> None:
    a = make_dummy_artifact(tmp_path / "a", created_at=T0)
    b = make_dummy_artifact(tmp_path / "b", created_at=T0)
    assert a.name == b.name
    assert sorted(p.name for p in a.iterdir()) == sorted(p.name for p in b.iterdir())
    for file in a.iterdir():
        assert file.read_bytes() == (b / file.name).read_bytes()


def test_inputs_change_version(tmp_path: Path) -> None:
    base = make_dummy_artifact(tmp_path, created_at=T0)
    other_probs = make_dummy_artifact(tmp_path, probs=(0.2, 0.6, 0.2), created_at=T0)
    other_day = make_dummy_artifact(tmp_path, created_at=T0 + dt.timedelta(days=1))
    assert len({base.name, other_probs.name, other_day.name}) == 3


def test_default_created_at_and_custom_feature_schema(tmp_path: Path) -> None:
    path = make_dummy_artifact(tmp_path, feature_schema={"version": "fs-9", "features": ["a"]})
    manifest = verify_artifact(path)
    assert manifest.feature_schema.version == "fs-9"
    assert manifest.created_at.utcoffset() == dt.timedelta(0)
    assert json.loads((path / "feature-schema.json").read_text())["features"] == ["a"]


def test_code_version_from_git_or_unknown(tmp_path: Path) -> None:
    manifest = verify_artifact(make_dummy_artifact(tmp_path, created_at=T0))
    assert manifest.code_version == "unknown" or len(manifest.code_version) == 40


def test_git_sha_failure_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_os(*_a: object, **_k: object) -> None:
        raise OSError("no git")

    monkeypatch.setattr(subprocess, "run", raise_os)
    assert dummy._git_sha() == "unknown"

    class Proc:
        returncode = 0
        stdout = "not-a-sha\n"

    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: Proc())
    assert dummy._git_sha() == "unknown"
    Proc.stdout = "a" * 40 + "\n"
    assert dummy._git_sha() == "a" * 40
