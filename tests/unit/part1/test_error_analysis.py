"""``research error-analysis`` на фикстурах: без чтения test, метрики, графики, строки."""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import shutil
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.core.errors import DataValidationError
from ms_trend.data.split_manifest import read_split_manifest
from ms_trend.evaluate import run_evaluation
from ms_trend.research.error_analysis import (
    NO_CHANGE_KEY,
    ErrorAnalysisRequest,
    analyse_val,
    boundary_distance,
    boundary_keys,
    boundary_order,
    build_analysis,
    default_evaluation_json,
    error_types,
    read_ablation,
    read_test_report,
    score_val,
    segment_errors,
)
from ms_trend.research.error_figures import FIGURE_FILES, write_figures
from ms_trend.research.error_text import render_error_analysis

from .conftest import CONFIG, LABEL_VERSION, LABELER, SPLIT_CONFIG, in_repo

if TYPE_CHECKING:
    from pathlib import Path

    from ms_trend.research.error_analysis import ValScores

    from .conftest import Part1

NONE = np.iinfo(np.int64).max


# ------------------------------------------------------------------ чистые функции


def test_boundary_distance_by_hand() -> None:
    # участок 0: состояния 0 0 1 1 1 0 0 -> смены перед строками 2 и 5; участок 1 без смен
    y = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int8)
    groups = np.array([0] * 7 + [1] * 3, dtype=np.int64)
    distance, after = boundary_distance(y, groups)
    assert distance.tolist() == [1, 0, 0, 1, 0, 0, 1, NONE, NONE, NONE]
    assert after[:7].tolist() == [False, False, True, True, False, True, True]
    keys, order = boundary_keys(y, groups, horizon=3)
    assert order == boundary_order(3)
    assert keys[:7].tolist() == [
        "before 0-2",
        "before 0-2",
        "after 0-2",
        "after 0-2",
        "before 0-2",
        "after 0-2",
        "after 0-2",
    ]
    assert set(keys[7:]) == {NO_CHANGE_KEY}
    assert set(keys) <= set(order)


def test_boundary_distance_never_crosses_a_run() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    groups = np.array([0, 0, 1, 1], dtype=np.int64)  # смена состояния на границе участков
    distance, _ = boundary_distance(y, groups)
    assert distance.tolist() == [NONE] * 4


def test_boundary_buckets_split_at_the_horizon() -> None:
    y = np.repeat(np.array([0, 1], dtype=np.int8), 40)
    keys, _ = boundary_keys(y, np.zeros(80, dtype=np.int64), horizon=15)
    assert keys[39] == "before 0-2"
    assert keys[40] == "after 0-2"
    assert keys[40 + 7] == "after 3-7"
    assert keys[40 + 15] == "after 8-15"
    assert keys[40 + 16] == "far"
    assert keys[39 - 15] == "before 8-15"
    assert keys[39 - 16] == "far"


def test_error_types_by_hand() -> None:
    cm = [[2, 1, 1], [3, 10, 2], [0, 4, 5]]  # строки — истинные SELL / NEUTRAL / BUY
    t = error_types(cm)
    assert t["event_rows"] == 4 + 9
    assert t["neutral_rows"] == 15
    assert t["n"] == 28
    assert t["hit"] == pytest.approx(7 / 13)
    assert t["miss"] == pytest.approx(5 / 13)
    assert t["wrong_sign"] == pytest.approx(1 / 13)
    assert t["hit"] + t["miss"] + t["wrong_sign"] == pytest.approx(1.0)
    assert t["false_alarm"] == pytest.approx(5 / 15)
    assert t["errors"] == 11
    assert t["neutral_share"] == pytest.approx(10 / 11)
    assert t["wrong_sign_share"] == pytest.approx(1 / 11)
    assert t["event_precision"] == pytest.approx(7 / 13)
    assert t["predicted_event_share"] == pytest.approx(13 / 28)


def test_error_types_of_an_empty_class_are_none() -> None:
    t = error_types([[0, 0, 0], [0, 5, 0], [0, 0, 0]])
    assert t["miss"] is None
    assert t["false_alarm"] == 0.0
    assert t["neutral_share"] is None


def test_segments_add_up_to_every_row() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(-1, 2, 500).astype(np.int8)
    pred = rng.integers(-1, 2, 500).astype(np.int8)
    rule = rng.integers(-1, 2, 500).astype(np.int8)
    keys = rng.choice(np.array(["a", "b", "c"]), 500)
    rows = segment_errors(y, pred, rule, keys, ["c", "a"])
    assert [r["key"] for r in rows] == ["c", "a", "b"]
    assert sum(r["n"] for r in rows) == 500
    assert sum(r["share"] for r in rows) == pytest.approx(1.0)
    assert sum(r["error_share"] for r in rows) == pytest.approx(1.0)


# ------------------------------------------------------------------ цепочка на фикстурах


def _request(part1: Part1, tmp: Path, **over: object) -> ErrorAnalysisRequest:
    fields: dict[str, Any] = {
        "config": CONFIG,
        "paths": part1.paths(),
        "artifacts_dir": part1.work / "artifacts",
        "model": part1.version,
        "evaluation_json": default_evaluation_json(part1.work / "runs"),
        "out_json": tmp / "error-analysis.json",
        "out_md": tmp / "error-analysis.md",
        "figures_dir": tmp / "figures",
        "split_config": SPLIT_CONFIG,
        "labeler_config": LABELER,
        "access_log": part1.work / "reports" / "test-access-log.json",
    }
    fields.update(over)
    return ErrorAnalysisRequest(**fields)


@pytest.fixture(scope="module")
def val_scores(part1: Part1, tmp_path_factory: pytest.TempPathFactory) -> ValScores:
    with in_repo():
        return score_val(_request(part1, tmp_path_factory.mktemp("val")))


def _write_ablation(path: Path) -> Path:
    def row(name: str, f1: float, gain: float) -> dict[str, Any]:
        return {
            "name": name,
            "note": name,
            "macro_f1": f1,
            "ci_low": f1 - 0.01,
            "ci_high": f1 + 0.01,
            "delta_vs_reference": f1 - 0.5,
            "minus_rule_based": gain,
            "minus_rule_based_low": gain - 0.01,
            "minus_rule_based_high": gain + 0.01,
            "n_features": 56,
        }

    rows = [
        row("reference", 0.5, 0.17),
        row("rd_lag_1", 0.46, 0.14),
        row("rd_lag_2", 0.43, 0.11),
        row("rd_lag_5", 0.4, 0.07),
        row("no_rd", 0.34, 0.02),
        row("no_rd_time", 0.33, 0.01),
        row("minus_trend", 0.484, 0.158),
        row("logreg", 0.46, 0.136),
        row("lgbm_2000", 0.5, 0.175),
        row("isotonic", 0.35, 0.021),
    ]
    path.write_text(json.dumps({"reference": "reference", "rows": rows}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def analysis_with_ablation(
    part1: Part1, val_scores: ValScores, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    tmp = tmp_path_factory.mktemp("analysis")
    test = read_test_report(default_evaluation_json(part1.work / "runs"), val_scores.version)
    return build_analysis(
        val_scores,
        test,
        read_ablation(_write_ablation(tmp / "ablation.json")),
        journal_entries=1,
        journal_models=(val_scores.version,),
    ) | {"figure_links": {name: f"figures/{file}" for name, file in FIGURE_FILES.items()}}


def test_val_rows_and_numbers_are_those_of_evaluate(
    part1: Part1, val_scores: ValScores, tmp_path: Path
) -> None:
    with in_repo():
        report = run_evaluation(part1.eval_request(tmp_path)).report
    analysis = analyse_val(val_scores)
    assert analysis["rows_scored"] == report["data"]["rows_scored"]
    assert analysis["rows_in_part"] == report["data"]["rows_in_part"]
    assert analysis["class_counts"] == report["data"]["class_counts"]
    for name, value in analysis["macro_f1"].items():
        assert value == pytest.approx(report["models"][name]["classification"]["macro_f1"])
    for name in ("rule_based", "model_raw", "model"):
        assert analysis["confusion"][name] == report["models"][name]["classification"]["confusion"]
    assert analysis["reliability"]["ece"] == pytest.approx(
        report["models"]["model"]["reliability"]["ece"]
    )


def test_every_cut_adds_up_to_the_scored_rows(val_scores: ValScores) -> None:
    analysis = analyse_val(val_scores)
    n = analysis["rows_scored"]
    assert n == len(val_scores.y)
    assert set(analysis["cut_row_sums"]) == {"day", "sigma", "liquidity", "hour", "boundary"}
    for name, rows in analysis["tables"].items():
        assert sum(r["n"] for r in rows) == n, name
        assert analysis["cut_row_sums"][name] == n


def test_test_labels_do_not_change_the_val_analysis(
    part1: Part1, val_scores: ValScores, tmp_path: Path
) -> None:
    """Метки test обнулены в NaN: строки, прогнозы и таблицы по val не меняются."""
    manifest = read_split_manifest(part1.work / "manifests" / "split-manifest.json")
    train_end, test_start = manifest.boundaries.train_end, manifest.boundaries.test_start
    split = tmp_path / "split.dates.yaml"
    split.write_text(
        f"train_end: {pd.Timestamp(train_end.ms, unit='ms', tz='UTC'):%Y-%m-%dT%H:%M:%SZ}\n"
        f"val_end: {pd.Timestamp(test_start.ms, unit='ms', tz='UTC'):%Y-%m-%dT%H:%M:%SZ}\n"
        "embargo_bars: 64\nn_folds: 5\nfold_scheme: expanding\n",
        encoding="utf-8",
    )
    labels = tmp_path / "labels"
    source = part1.work / "data/labels"
    shutil.copytree(source, labels)
    poisoned = 0
    for path in sorted((labels / "direction_state/1m" / LABEL_VERSION).glob("*.parquet")):
        frame = pd.read_parquet(path)
        stamps = pd.DatetimeIndex(frame["timestamp"]).as_unit("ms").asi8
        late = np.flatnonzero((stamps >= test_start.ms) & frame["label"].notna().to_numpy())
        if late.size > 1:  # оставляем последнюю метку, чтобы часть test не опустела
            frame.loc[frame.index[late[:-1]], "label"] = pd.NA
            poisoned += late.size - 1
        frame.to_parquet(path)
    assert poisoned > 0
    clean_paths = dataclasses.replace(part1.paths(verified=False), split_manifest=None)
    paths = dataclasses.replace(
        clean_paths, labels_dir=labels / "direction_state/1m" / LABEL_VERSION
    )
    with in_repo():
        base = score_val(
            _request(part1, tmp_path, paths=clean_paths, split_config=split, require_frozen=False)
        )
        poison = score_val(
            _request(part1, tmp_path, paths=paths, split_config=split, require_frozen=False)
        )
    assert poison.ts.max() < test_start.ms
    assert len(base.y) == len(val_scores.y)
    for name in base.predictions:
        assert np.array_equal(base.predictions[name], poison.predictions[name]), name
        assert np.array_equal(base.predictions[name], val_scores.predictions[name]), name
    assert np.array_equal(base.y, poison.y)
    assert np.array_equal(base.head_proba, poison.head_proba)
    assert analyse_val(base) == analyse_val(poison)


def test_the_evaluation_must_be_the_final_test_run_of_that_model(
    part1: Part1, val_scores: ValScores, tmp_path: Path
) -> None:
    final = default_evaluation_json(part1.work / "runs")
    assert (
        read_test_report(final, val_scores.version)["source"]["model_version"] == val_scores.version
    )
    with pytest.raises(DataValidationError, match="asked for"):
        read_test_report(final, "ds-1m-other")
    with in_repo():
        dev = run_evaluation(part1.eval_request(tmp_path))
    with pytest.raises(DataValidationError, match="not the report of the final test"):
        read_test_report(dev.run_dir / "evaluation.json", val_scores.version)


# ------------------------------------------------------------------ текст и графики


def test_text_numbers_come_from_the_analysis(analysis_with_ablation: dict[str, Any]) -> None:
    text = render_error_analysis(analysis_with_ablation)
    a = analysis_with_ablation
    test_f1 = a["test"]["comparison"]["model"]["macro_f1"]
    assert f"{test_f1:.4f}" in text
    assert f"{a['val']['macro_f1']['model']:.4f}" in text
    assert str(a["val"]["rows_scored"]) in text
    assert a["test"]["source"]["sha256"][:12] in text
    assert "записей: 1" in text
    mutated = copy.deepcopy(a)
    mutated["test"]["comparison"]["model"]["macro_f1"] = 0.1234
    mutated["val"]["rows_scored"] = 987654
    other = render_error_analysis(mutated)
    assert "0.1234" in other
    assert f"{test_f1:.4f}" not in other.split("**T8.**")[1].split("### 2")[0]
    assert "987654" in other
    assert other != text


def test_every_conclusion_cites_a_table_or_a_figure(analysis_with_ablation: dict[str, Any]) -> None:
    text = render_error_analysis(analysis_with_ablation)
    assert "## 1. Анализ ошибок" in text
    assert "## 2. Объяснение результатов и ограничения" in text
    bullets = [line for line in text.splitlines() if line.startswith("- ")]
    assert len(bullets) > 20
    for line in bullets:
        assert re.search(r"\([TF]\d(, [TF]\d)*\)\.$", line), line
    cited = set(re.findall(r"\b([TF]\d)\b", text))
    for ref in [f"T{i}" for i in range(1, 10)] + [f"F{i}" for i in range(1, 9)]:
        assert ref in cited, ref
        assert re.search(rf"\*\*{ref}\.\*\*", text), f"{ref} is cited but not defined"


def test_text_without_ablation_has_no_rd_section(
    analysis_with_ablation: dict[str, Any],
) -> None:
    a = copy.deepcopy(analysis_with_ablation)
    a["ablation"] = None
    a["figure_links"].pop("ablation_rd")
    text = render_error_analysis(a)
    assert "2.2 rd_value" not in text
    assert "Ablation не найден" in text


def test_figures_exist_are_not_empty_and_are_deterministic(
    analysis_with_ablation: dict[str, Any], tmp_path: Path
) -> None:
    pytest.importorskip("matplotlib")
    first = write_figures(analysis_with_ablation, tmp_path / "a")
    second = write_figures(analysis_with_ablation, tmp_path / "b")
    assert set(first) == set(FIGURE_FILES)
    for name, path in first.items():
        data = path.read_bytes()
        assert len(data) > 2000, name
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert data == second[name].read_bytes(), name
    without = dict(analysis_with_ablation, ablation=None)
    assert "ablation_rd" not in write_figures(without, tmp_path / "c")


def test_cli_writes_report_json_and_figures(part1: Part1, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "reports"
    ablation = _write_ablation(tmp_path / "ablation.json")
    args = [
        *["research", "error-analysis", "--config", str(CONFIG)],
        *["--split-config", str(SPLIT_CONFIG), "--labeler-config", str(LABELER)],
        *["--clean-dir", str(part1.work / "data/interim/clean/v1")],
        *["--labels-root", str(part1.work / "data/labels")],
        *["--features-root", str(part1.work / "data/features")],
        *["--manifests-dir", str(part1.work / "manifests")],
        *["--artifacts-dir", str(part1.work / "artifacts"), "--model", part1.version],
        *["--runs-dir", str(part1.work / "runs"), "--ablation", str(ablation)],
        *["--access-log", str(part1.work / "reports" / "test-access-log.json")],
        *["--figures-dir", str(out / "figures" / "error-analysis")],
        *["--out", str(out / "error-analysis.md"), "--out-json", str(out / "error-analysis.json")],
    ]
    with in_repo():
        result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    document = json.loads((out / "error-analysis.json").read_text(encoding="utf-8"))
    text = (out / "error-analysis.md").read_text(encoding="utf-8")
    assert text == render_error_analysis(document)
    assert document["val"]["rows_scored"] > 0
    assert document["test"]["source"]["model_version"] == part1.version
    pngs = sorted((out / "figures" / "error-analysis").glob("*.png"))
    assert len(pngs) == len(FIGURE_FILES)
    assert all(p.stat().st_size > 2000 for p in pngs)
    for link in document["figure_links"].values():
        assert (out / link).is_file()
        assert f"]({link})" in text


def test_cli_without_a_final_run_fails_cleanly(tmp_path: Path) -> None:
    with in_repo():
        result = CliRunner().invoke(
            app, ["research", "error-analysis", "--runs-dir", str(tmp_path / "none")]
        )
    assert result.exit_code == 1
    assert "no final evaluation" in result.output
