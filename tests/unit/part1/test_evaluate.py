"""``evaluate``: same rows for every predictor, test part only through the guarded ``--final``."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.core.errors import ConfigError
from ms_trend.core.types import DS_COLUMNS, LOOKBACK_STEPS
from ms_trend.data.clean import read_clean
from ms_trend.data.split_manifest import read_split_manifest
from ms_trend.data.splits import SplitError
from ms_trend.evaluate import (
    _check_final,
    _rule_predictions,
    macro_f1,
    run_evaluation,
)
from ms_trend.evaluation.direction_metrics import evaluate_direction
from ms_trend.models.artifact import load_artifact
from ms_trend.models.baselines import RuleBasedDirection

from .conftest import baseline_model, in_repo, other_split_config

if TYPE_CHECKING:
    from pathlib import Path

    from .conftest import Part1

MODELS = ("majority", "stratified", "rule_based", "rule_rd", "model_raw", "model")


def _final(part1: Part1, tmp: Path, *extra: str) -> tuple[int, str]:
    args = [
        *["evaluate", "--final", *part1.cli_args()],
        *["--runs-dir", str(tmp / "runs"), "--reports-dir", str(tmp / "reports")],
        *["--log", str(tmp / "log.json"), "--n-boot", "20", *extra],
    ]
    with in_repo():
        result = CliRunner().invoke(app, args)
    return result.exit_code, result.output


def _nothing_written(tmp: Path) -> bool:
    return not (tmp / "log.json").exists() and not (tmp / "runs").exists()


def test_every_predictor_scores_the_same_rows(part1: Part1, tmp_path: Path) -> None:
    with in_repo():
        outcome = run_evaluation(part1.eval_request(tmp_path))
    report = outcome.report
    assert report["final"] is False
    assert report["part"] == "val"
    scored = report["data"]["rows_scored"]
    assert scored > 0
    assert set(report["models"]) == set(MODELS)
    for name in MODELS:
        assert report["models"][name]["classification"]["n"] == scored, name
        assert report["models"][name]["classification"]["macro_f1"] > 0, name
    assert report["baselines"].keys() == {"majority", "stratified", "rule_based"}
    assert report["reference_rules"] == {"rule_rd": {"horizon": 15, "k": 0.5, "lag": 5}}
    assert "model_minus_rule_rd" in report["significance"]
    notes = " ".join(report["limitations"])
    assert "rd_lag_bars=5" in notes
    assert "Labels and probabilities are separate outputs" in notes
    assert "model - rule_rd" in notes
    model = report["models"]["model"]["classification"]
    assert model["log_loss"] < report["models"]["model_raw"]["classification"]["log_loss"]


def test_dev_reports_never_replace_final_ones(part1: Part1, tmp_path: Path) -> None:
    with in_repo():
        outcome = run_evaluation(part1.eval_request(tmp_path))
    names = {path.relative_to(tmp_path / "reports").as_posix() for path in outcome.written}
    assert names == {
        "dev/evaluation.md",
        "dev/evaluation-direction_state-1m.md",
        "dev/model-card.md",
    }
    text = (tmp_path / "reports/dev/evaluation.md").read_text(encoding="utf-8")
    assert "DEVELOPMENT" in text
    assert "rd rule (rd move over H bars, model's rd lag)" in text
    assert "model - rule_rd" in text
    assert not (tmp_path / "reports/evaluation.md").exists()


def test_rule_based_gets_raw_windows(part1: Part1) -> None:
    rule = baseline_model(part1, "rule_based")
    assert isinstance(rule, RuleBasedDirection)
    with pytest.raises(ValueError, match="shape"):
        rule.predict_class(np.zeros((3, 40), dtype=np.float32))
    frames = read_clean(part1.work / "data/interim/clean/v1", manifest=None, symbols=["BTCUSDT"])
    frame = frames["BTCUSDT"]
    stamps = frame["timestamp"].dt.as_unit("ms").astype("int64").to_numpy()
    ends = [
        i
        for i in range(LOOKBACK_STEPS - 1, len(frame), 211)
        if stamps[i] - stamps[i - LOOKBACK_STEPS + 1] == (LOOKBACK_STEPS - 1) * 60_000
    ][:8]
    assert len(ends) >= 3
    values = frame[list(DS_COLUMNS)].to_numpy(dtype=np.float64)
    windows = np.stack([values[i - LOOKBACK_STEPS + 1 : i + 1] for i in ends])
    expected = rule.predict_class(windows)
    symbols = np.asarray(["BTCUSDT"] * len(ends))
    got = _rule_predictions(rule, frames, symbols, np.asarray(stamps[ends], dtype=np.int64))
    assert np.array_equal(got, expected)


def test_macro_f1_is_the_metric_of_the_report() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(-1, 2, 500).astype(np.int8)
    pred = rng.integers(-1, 2, 500).astype(np.int8)
    ours = macro_f1(y, pred)
    theirs = evaluate_direction(y, pred, groups=np.zeros(500, dtype=np.int64), horizon=5)
    summary: Any = theirs.to_dict()
    assert ours == pytest.approx(summary["classification"]["macro_f1"])


def test_test_part_only_with_final(part1: Part1, tmp_path: Path) -> None:
    with in_repo():
        with pytest.raises(ConfigError, match="--final"):
            run_evaluation(part1.eval_request(tmp_path, part="test"))
        with pytest.raises(ConfigError, match="--final"):
            run_evaluation(part1.eval_request(tmp_path, final=True))


def test_final_refused_without_frozen_manifest(part1: Part1, tmp_path: Path) -> None:
    code, out = _final(part1, tmp_path, "--manifests-dir", str(tmp_path / "empty"))
    assert code == 1
    assert "manifest" in out.lower()
    assert _nothing_written(tmp_path)


def test_final_refused_on_config_hash_mismatch(part1: Part1, tmp_path: Path) -> None:
    code, out = _final(part1, tmp_path, "--split-config", str(other_split_config(tmp_path)))
    assert code == 1
    assert "split" in out.lower()
    assert _nothing_written(tmp_path)


def test_failed_evaluation_writes_no_journal_and_no_run(part1: Part1, tmp_path: Path) -> None:
    args = [
        *["evaluate", "--final", *part1.cli_args(model="ds-1m-20200101-deadbeef")],
        *["--runs-dir", str(tmp_path / "runs"), "--reports-dir", str(tmp_path / "reports")],
        *["--log", str(tmp_path / "log.json")],
    ]
    with in_repo():
        result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert _nothing_written(tmp_path)
    assert not (tmp_path / "reports").exists()


def test_final_from_another_split_is_refused(part1: Part1) -> None:
    artifact = load_artifact(part1.work / "artifacts/direction_state/1m" / part1.version)
    manifest = read_split_manifest(part1.work / "manifests/split-manifest.json")
    period = artifact.manifest.data.periods
    assert period.val is not None
    shifted_val = period.val.model_copy(update={"end": period.val.end.replace(year=2025)})
    shifted = artifact.manifest.model_copy(
        update={
            "data": artifact.manifest.data.model_copy(
                update={"periods": period.model_copy(update={"val": shifted_val})}
            )
        }
    )
    with pytest.raises(SplitError, match="another split"):
        _check_final(dataclasses.replace(artifact, manifest=shifted), manifest)
    _check_final(artifact, manifest)


def test_final_journals_once_and_writes_the_reports(part1: Part1, tmp_path: Path) -> None:
    code, out = _final(part1, tmp_path)
    assert code == 0, out
    journal = json.loads((tmp_path / "log.json").read_text(encoding="utf-8"))
    assert len(journal["entries"]) == 1
    assert journal["entries"][0]["model"] == part1.version
    runs = list((tmp_path / "runs").glob("*/run.json"))
    assert len(runs) == 1
    assert json.loads(runs[0].read_text(encoding="utf-8"))["kind"] == "evaluate-final"
    for name in ("evaluation.md", "evaluation-direction_state-1m.md", "model-card.md"):
        assert (tmp_path / "reports" / name).is_file(), name
    text = (tmp_path / "reports/evaluation.md").read_text(encoding="utf-8")
    assert "FINAL" in text
    assert "DEVELOPMENT" not in text


def test_instruments_outside_the_universe_get_their_own_section(
    part1: Part1, tmp_path: Path
) -> None:
    clean_dir = part1.paths().clean_dir
    symbols = sorted(p.stem for p in clean_dir.glob("*.parquet"))
    assert len(symbols) >= 2
    universe = tmp_path / "universe.json"
    universe.write_text(json.dumps({"symbols": symbols[:-1]}), encoding="utf-8")
    paths = dataclasses.replace(part1.paths(), universe=universe, split_manifest=None)
    ablation = tmp_path / "ablation.json"
    row = {"minus_rule_based_high": 0.2, "macro_f1": 0.5, "false_per_1000": 50.0}
    ablation.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        **row,
                        "name": "reference",
                        "minus_rule_based": 0.15,
                        "minus_rule_based_low": 0.1,
                    },
                    {
                        **row,
                        "name": "no_rd",
                        "minus_rule_based": 0.01,
                        "minus_rule_based_low": 0.005,
                    },
                ],
                "note": "n",
            }
        ),
        encoding="utf-8",
    )
    request = part1.eval_request(tmp_path, paths=paths, require_frozen=False, ablation=ablation)
    with in_repo():
        report = run_evaluation(request).report
    outside = report["outside_universe"]
    assert outside["symbols"] == 1
    assert outside["rows"] > 0
    assert set(outside["scores"]) == {"majority", "rule_based", "model_raw", "model"}
    assert report["data"]["symbols"] == len(symbols) - 1
    text = (tmp_path / "reports/dev/evaluation.md").read_text(encoding="utf-8")
    assert "### Instruments outside the universe" in text
    limits = " ".join(report["limitations"])
    assert "Instruments outside the universe (1," in limits
    assert "rd_value (ablation on val" in limits
    assert "shrinks below 50% of the reference for no_rd" in limits
    assert "BUY/SELL onsets" in limits


def test_no_universe_means_no_outside_section(part1: Part1, tmp_path: Path) -> None:
    with in_repo():
        report = run_evaluation(part1.eval_request(tmp_path)).report
    assert report["outside_universe"] is None
    assert "Not evaluated: the run is not restricted" in (
        tmp_path / "reports/dev/evaluation.md"
    ).read_text(encoding="utf-8")
