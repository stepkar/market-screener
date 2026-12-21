"""``reproduce part1 --fixtures``: запуск с нуля за секунды, идемпотентность, все файлы."""

from __future__ import annotations

import hashlib
import json
import shutil
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.reproduce import (
    CHECK_FILE,
    REFERENCE_FILE,
    StepFailedError,
    _write_check,
    compare_with_committed,
    run_reproduce_part1,
    seed_frozen_split,
)

from .conftest import FEATURES_VERSION, ROOT, in_repo

if TYPE_CHECKING:
    from pathlib import Path

    from .conftest import Part1

EXPECTED_STEPS = 13


def _digests(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_chain_runs_every_step(part1: Part1) -> None:
    assert part1.steps == EXPECTED_STEPS
    work = part1.work
    for rel in (
        "manifests/dataset-manifest.json",
        "manifests/split-manifest.json",
        "manifests/derived/clean-v1.json",
        "reports/dev/evaluation.md",
        "reports/evaluation.md",
        "reports/model-card.md",
        "reports/test-access-log.json",
        "state/ms.sqlite",
    ):
        assert (work / rel).is_file(), rel
    kinds = sorted(
        json.loads(p.read_text(encoding="utf-8"))["kind"]
        for p in (work / "runs").glob("*/run.json")
    )
    assert kinds == ["evaluate", "evaluate-final", "train"]


def test_chain_is_idempotent(part1: Part1) -> None:
    ids = {p.name for p in (part1.work / "runs").iterdir()}
    stable = ("manifests", "artifacts", "data/labels", "data/features", "data/interim/clean")
    before = {rel: _digests(part1.work / rel) for rel in stable}
    with in_repo():
        again = run_reproduce_part1(raw_dir=part1.work / "raw", workdir=part1.work, fixtures=True)
    assert again == EXPECTED_STEPS
    assert {rel: _digests(part1.work / rel) for rel in stable} == before
    journal = json.loads((part1.work / "reports/test-access-log.json").read_text(encoding="utf-8"))
    assert len(journal["entries"]) == 1
    assert len({p.name for p in (part1.work / "runs").iterdir()} - ids) == 3


def test_make_target_and_command_exist() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "reproduce-part1" in makefile
    assert "ms-trend reproduce part1" in makefile
    out = CliRunner().invoke(app, ["reproduce", "part1", "--help"])
    assert out.exit_code == 0
    assert "--fixtures" in out.output


def test_fixtures_need_a_scratch_workdir() -> None:
    out = CliRunner().invoke(app, ["reproduce", "part1", "--fixtures", "--workdir", "."])
    assert out.exit_code == 1
    assert "scratch" in out.output


def test_seed_copies_the_frozen_split_but_never_over_a_file(tmp_path: Path) -> None:
    committed = tmp_path / "committed.json"
    committed.write_text("frozen\n", encoding="utf-8")
    target = tmp_path / "out/manifests/split-manifest.json"
    seed_frozen_split(target, committed)
    assert target.read_text(encoding="utf-8") == "frozen\n"
    target.write_text("other\n", encoding="utf-8")
    seed_frozen_split(target, committed)
    assert target.read_text(encoding="utf-8") == "other\n"
    with pytest.raises(StepFailedError, match="not frozen"):
        seed_frozen_split(tmp_path / "x.json", tmp_path / "missing.json")


NAMES = [
    ("dataset-manifest.json", True),
    ("label-definition.json", True),
    (f"derived/features-1m-{FEATURES_VERSION}.json", False),
    ("feature-schema.json", False),
]


def _committed_copy(part1: Part1, tmp: Path, *, tolerance: float = 0.002) -> Path:
    committed = tmp / "committed"
    shutil.copytree(part1.work / "manifests", committed)
    metrics = json.loads(
        (part1.work / "artifacts/direction_state/1m" / part1.version / "metrics.json").read_text(
            encoding="utf-8"
        )
    )
    reference = {"val_macro_f1": metrics["val"]["macro_f1"] + 0.001, "model_sha256": "0" * 64}
    reference["val_macro_f1_tolerance"] = tolerance
    (committed / REFERENCE_FILE).write_text(json.dumps(reference), encoding="utf-8")
    return committed


def test_check_ignores_rebuild_times_and_holds_the_model_to_the_reference(
    part1: Part1, tmp_path: Path
) -> None:
    committed = _committed_copy(part1, tmp_path)
    dataset = committed / "dataset-manifest.json"
    document = json.loads(dataset.read_text(encoding="utf-8"))
    document |= {"created_at": "2000-01-01T00:00:00Z", "code_version": "abc"}
    dataset.write_text(json.dumps(document), encoding="utf-8")
    report = compare_with_committed(part1.work, part1.version, NAMES, committed)
    assert report["pass"] is True
    assert {i["status"] for i in report["items"]} == {"same"}
    model = report["model"]
    assert model["val_macro_f1_within_tolerance"] is True
    assert model["same_model_file"] is False  # только в отчёте, не блокирует проверку


def test_check_fails_on_a_changed_gating_manifest_or_a_model_out_of_tolerance(
    part1: Part1, tmp_path: Path
) -> None:
    committed = _committed_copy(part1, tmp_path)
    dataset = committed / "dataset-manifest.json"
    document = json.loads(dataset.read_text(encoding="utf-8"))
    document["files"] = document["files"][1:]
    dataset.write_text(json.dumps(document), encoding="utf-8")
    (committed / "feature-schema.json").write_text("{}", encoding="utf-8")  # инфо-поле
    report = compare_with_committed(part1.work, part1.version, NAMES, committed)
    status = {i["name"]: i["status"] for i in report["items"]}
    assert status["dataset-manifest.json"] == "differs"
    assert status["feature-schema.json"] == "differs"
    assert status["feature-schema.json schema_hash"] == "differs"
    assert report["pass"] is False

    tight = _committed_copy(part1, tmp_path / "tight", tolerance=0.0005)
    report = compare_with_committed(part1.work, part1.version, NAMES[:2], tight)
    assert report["model"]["val_macro_f1_within_tolerance"] is False
    assert report["pass"] is False

    missing = compare_with_committed(tmp_path / "nothing", part1.version, NAMES[:1], committed)
    assert missing["items"][0]["status"] == "missing"
    assert missing["pass"] is False


def test_written_check_fails_the_run_after_the_file_exists(part1: Part1, tmp_path: Path) -> None:
    committed = _committed_copy(part1, tmp_path, tolerance=0.0)
    report = compare_with_committed(part1.work, part1.version, NAMES[:1], committed)
    with pytest.raises(StepFailedError, match="differ"):
        _write_check(tmp_path, report)
    assert json.loads((tmp_path / CHECK_FILE).read_text(encoding="utf-8"))["pass"] is False
