"""Команды `ms-trend split freeze` и `ms-trend evaluate --final`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner, Result

from ms_trend.cli import app
from ms_trend.core.config import DirectionStateLabelerConfig, load_config
from ms_trend.data.clean import build_clean
from ms_trend.data.split_manifest import read_split_manifest
from ms_trend.labels.store import build_direction_dataset

if TYPE_CHECKING:
    from ms_trend.data.split_manifest import SplitManifest
    from ms_trend.evaluate import EvaluateRequest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
LABELER = ROOT / "configs" / "labels" / "direction_state" / "1m.yaml"
MODEL_CONFIG = ROOT / "configs" / "models" / "direction_1m.yaml"
SPLIT_FIXTURES = ROOT / "configs" / "split.fixtures.yaml"

runner = CliRunner()


@dataclass(frozen=True)
class Workspace:
    root: Path
    clean_dir: Path
    clean_manifest: Path
    labels_dir: Path
    labels_manifest: Path
    out: Path


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "sample_minutes.csv").write_bytes(FIXTURE.read_bytes())
    clean_dir = tmp_path / "clean" / "v1"
    clean_manifest = tmp_path / "clean" / "clean.json"
    build_clean(raw, out_dir=clean_dir, manifest_out=clean_manifest)
    labels_manifest = tmp_path / "manifests" / "labels.json"
    built = build_direction_dataset(
        clean_dir,
        out_root=tmp_path / "labels",
        manifest_out=labels_manifest,
        definition_out=tmp_path / "manifests" / "definition.json",
        config=load_config(LABELER, DirectionStateLabelerConfig),
        clean_manifest=clean_manifest,
    )
    return Workspace(
        root=tmp_path,
        clean_dir=clean_dir,
        clean_manifest=clean_manifest,
        labels_dir=built.out_dir,
        labels_manifest=labels_manifest,
        out=tmp_path / "manifests" / "split-manifest.json",
    )


def freeze(ws: Workspace, *extra: str, config: Path = SPLIT_FIXTURES) -> Result:
    return runner.invoke(
        app,
        [
            "split",
            "freeze",
            "--config",
            str(config),
            "--labeler-config",
            str(LABELER),
            "--clean-dir",
            str(ws.clean_dir),
            "--clean-manifest",
            str(ws.clean_manifest),
            "--labels-dir",
            str(ws.labels_dir),
            "--labels-manifest",
            str(ws.labels_manifest),
            "--out",
            str(ws.out),
            *extra,
        ],
    )


def test_freeze_writes_the_manifest(ws: Workspace) -> None:
    result = freeze(ws, "--no-universe")
    assert result.exit_code == 0, result.output
    assert "OK written" in result.output
    m = read_split_manifest(ws.out)
    assert m.boundaries.mode == "fractions"
    assert m.fold_unit == "time"  # фикстуры короче 6 суток UTC
    assert m.n_folds == len(m.folds) == 5
    assert m.universe_symbols is None
    kept = sum(p.counts.examples for p in m.parts.values())
    dropped = sum(p.counts.purged + p.counts.embargoed for p in m.parts.values())
    assert kept + dropped == m.examples["defined"]
    assert m.examples["sampled"] - m.examples["label_undefined"] == m.examples["defined"]
    symbols = set()
    for part in m.parts.values():
        symbols |= set(part.counts.symbols)
    assert symbols == {"BTCUSDT", "ETHUSDT", "SOLUSDT"}
    assert m.inputs["clean_manifest"]
    assert m.inputs["labels_manifest"]
    assert m.inputs["universe"] is None
    assert m.code_version
    assert m.configs["split"] != m.configs["labeler"]
    train_end, val_start = m.parts["train"].interval.end, m.parts["val"].interval.start
    assert train_end is not None
    assert val_start is not None
    assert train_end.ms == val_start.ms == m.boundaries.train_end.ms


def test_repeated_freeze_is_unchanged_and_other_parameters_need_force(
    ws: Workspace, tmp_path: Path
) -> None:
    assert freeze(ws, "--no-universe").exit_code == 0
    raw = ws.out.read_bytes()
    again = freeze(ws, "--no-universe")
    assert again.exit_code == 0
    assert "OK unchanged" in again.output
    assert ws.out.read_bytes() == raw

    other = tmp_path / "split-other.yaml"
    other.write_text(
        "train_frac: 0.6\nval_frac: 0.15\ntest_frac: 0.25\nembargo_bars: 32\nn_folds: 5\n",
        encoding="utf-8",
    )
    refused = freeze(ws, "--no-universe", config=other)
    assert refused.exit_code == 1
    assert "--force" in refused.output
    assert ws.out.read_bytes() == raw

    forced = freeze(ws, "--no-universe", "--force", config=other)
    assert forced.exit_code == 0, forced.output
    assert "OK replaced" in forced.output
    m = read_split_manifest(ws.out)
    assert m.embargo.bars == 32
    assert m.supersedes is not None


def test_freeze_applies_the_universe(ws: Workspace, tmp_path: Path) -> None:
    universe = tmp_path / "universe.json"
    universe.write_text(json.dumps({"symbols": ["ETHUSDT", "SOLUSDT"]}), encoding="utf-8")
    result = freeze(ws, "--universe", str(universe))
    assert result.exit_code == 0, result.output
    m = read_split_manifest(ws.out)
    assert m.universe_symbols == 2
    assert m.inputs["universe"]
    for part in m.parts.values():
        assert set(part.counts.symbols) <= {"ETHUSDT", "SOLUSDT"}
    universe.write_text(json.dumps({"symbols": ["ETHUSDT", "GONE"]}), encoding="utf-8")
    missing = freeze(ws, "--universe", str(universe), "--force")
    assert missing.exit_code == 1
    assert "GONE" in missing.output


def test_labels_built_with_other_parameters_are_refused(ws: Workspace, tmp_path: Path) -> None:
    other = tmp_path / "labeler.yaml"
    other.write_text(
        LABELER.read_text(encoding="utf-8").replace("min_duration: 3", "min_duration: 4")
    )
    result = runner.invoke(
        app,
        [
            "split",
            "freeze",
            "--config",
            str(SPLIT_FIXTURES),
            "--labeler-config",
            str(other),
            "--clean-dir",
            str(ws.clean_dir),
            "--clean-manifest",
            str(ws.clean_manifest),
            "--labels-dir",
            str(ws.labels_dir),
            "--labels-manifest",
            str(ws.labels_manifest),
            "--no-universe",
            "--out",
            str(ws.out),
        ],
    )
    assert result.exit_code == 1
    assert "other labeler parameters" in result.output
    assert not ws.out.exists()


def test_tampered_labels_are_refused(ws: Workspace) -> None:
    victim = next(ws.labels_dir.glob("*.parquet"))
    victim.write_bytes(victim.read_bytes() + b"x")
    result = freeze(ws, "--no-universe")
    assert result.exit_code == 1
    assert "differs from its manifest" in result.output
    assert not ws.out.exists()


# ------------------------------------------------------------------ freeze --check


def test_check_accepts_the_frozen_manifest_and_writes_nothing(ws: Workspace) -> None:
    assert freeze(ws, "--no-universe").exit_code == 0
    frozen = ws.out.read_bytes()
    result = freeze(ws, "--no-universe", "--check")
    assert result.exit_code == 0, result.output
    assert "OK" in result.output
    assert ws.out.read_bytes() == frozen


def test_check_without_a_manifest_fails(ws: Workspace) -> None:
    result = freeze(ws, "--no-universe", "--check")
    assert result.exit_code == 1
    assert not ws.out.exists()


def test_check_names_what_differs(ws: Workspace, tmp_path: Path) -> None:
    assert freeze(ws, "--no-universe").exit_code == 0
    other = tmp_path / "other.yaml"
    text = SPLIT_FIXTURES.read_text(encoding="utf-8")
    other.write_text(
        text.replace("train_frac: 0.60", "train_frac: 0.50").replace(
            "val_frac: 0.15", "val_frac: 0.25"
        ),
        encoding="utf-8",
    )
    result = freeze(ws, "--no-universe", "--check", config=other)
    assert result.exit_code == 1
    assert "boundaries" in result.output or "configs" in result.output


# ------------------------------------------------------------------ evaluate --final


def test_evaluate_final_without_a_manifest_fails_and_writes_no_journal(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    result = runner.invoke(
        app,
        [
            "evaluate",
            "--final",
            "--model",
            "m1",
            *["--config", str(MODEL_CONFIG), "--labeler-config", str(LABELER)],
            *["--split-config", str(SPLIT_FIXTURES)],
            "--split-manifest",
            str(tmp_path / "none.json"),
            "--log",
            str(log),
        ],
    )
    assert result.exit_code == 1
    assert "not frozen" in result.output
    assert not log.exists()


def test_evaluate_final_journals_only_a_successful_run(
    ws: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert freeze(ws, "--no-universe").exit_code == 0
    log = tmp_path / "reports" / "test-access-log.json"
    args = [
        "evaluate",
        "--final",
        "--model",
        "m1",
        *["--config", str(MODEL_CONFIG), "--labeler-config", str(LABELER)],
        *["--split-config", str(SPLIT_FIXTURES)],
        "--split-manifest",
        str(ws.out),
        "--log",
        str(log),
    ]
    seen: list[tuple[str, str]] = []

    def fake(manifest: SplitManifest, request: EvaluateRequest) -> SimpleNamespace:
        seen.append((manifest.boundaries.test_start.iso, request.model))
        return SimpleNamespace(
            run_id="r1", written=(), report={"comparison": [{"name": "model", "macro_f1": 0.5}]}
        )

    monkeypatch.setattr("ms_trend.part1_cli.evaluate_final", fake)
    ok = runner.invoke(app, args)
    assert ok.exit_code == 0, ok.output
    assert seen == [(read_split_manifest(ws.out).boundaries.test_start.iso, "m1")]
    entries = json.loads(log.read_text(encoding="utf-8"))["entries"]
    assert [e["model"] for e in entries] == ["m1"]

    def failing(manifest: SplitManifest, request: EvaluateRequest) -> None:
        raise ValueError("model rejected")

    monkeypatch.setattr("ms_trend.part1_cli.evaluate_final", failing)
    bad = runner.invoke(app, args)
    assert bad.exit_code == 1
    assert len(json.loads(log.read_text(encoding="utf-8"))["entries"]) == 1


def test_evaluate_requires_a_model(tmp_path: Path) -> None:
    for extra in ([], ["--final", "--log", str(tmp_path / "l.json")]):
        result = runner.invoke(app, ["evaluate", *extra])
        assert result.exit_code == 1
        assert "--model is required" in result.output
