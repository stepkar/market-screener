"""``reproduce part1 --fixtures``: from scratch in seconds, idempotent, every output present."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.reproduce import run_reproduce_part1

from .conftest import ROOT, in_repo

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
