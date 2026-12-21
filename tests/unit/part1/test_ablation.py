"""Команда ``research ablation`` на фикстурах: варианты, переобучение, дозапуск, сводка."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.core.config import FeatureSetConfig, TaskConfig, load_config
from ms_trend.core.errors import ConfigError
from ms_trend.features.window import feature_names
from ms_trend.reports import rd_reading
from ms_trend.research.ablation import (
    REFERENCE,
    AblationRequest,
    default_variants,
    run_ablation,
    select,
    variant_task,
)

from .conftest import CONFIG, LABELER, SPLIT_CONFIG, in_repo

if TYPE_CHECKING:
    from pathlib import Path

    from .conftest import Part1


def _base() -> TaskConfig:
    return load_config(CONFIG, TaskConfig)


def test_feature_set_without_rd_is_valid() -> None:
    cfg = FeatureSetConfig(groups=("returns", "volume"))
    assert not any(name.startswith("rd_") for name in feature_names(cfg))


def test_default_variants_cover_rd_groups_model_and_calibration() -> None:
    base = _base()
    names = [v.name for v in default_variants(base)]
    assert names[0] == REFERENCE
    assert len(set(names)) == len(names)
    lag = base.features.rd_lag_bars
    expected = {f"rd_lag_{k}" for k in (0, 1, 2, 5) if k != lag}
    expected |= {"no_rd", "logreg", "isotonic"}
    expected |= {f"minus_{g}" for g in base.features.groups if g not in {"rd_value", "time"}}
    assert expected <= set(names)


def test_variant_task_versions_and_params() -> None:
    base = _base()
    by_name = {v.name: v for v in default_variants(base)}
    ref = variant_task(base, by_name[REFERENCE])
    assert ref == base
    no_rd = variant_task(base, by_name["no_rd"])
    assert "rd_value" not in no_rd.features.groups
    assert no_rd.features.version != base.features.version
    other = 0 if base.features.rd_lag_bars else 5
    lagged = variant_task(base, by_name[f"rd_lag_{other}"])
    assert lagged.features.rd_lag_bars == other
    assert lagged.features.version not in {base.features.version, no_rd.features.version}
    logreg = variant_task(base, by_name["logreg"])
    assert logreg.model.kind == "logreg"
    assert set(logreg.model.params) == {"seed"}
    assert logreg.features == base.features
    if "lgbm_2000" in by_name:
        more = variant_task(base, by_name["lgbm_2000"])
        assert more.model.params["n_estimators"] == 2000
        assert {k: v for k, v in more.model.params.items() if k != "n_estimators"} == {
            k: v for k, v in base.model.params.items() if k != "n_estimators"
        }


def test_cli_lists_variants_and_rejects_unknown() -> None:
    runner = CliRunner()
    listed = runner.invoke(app, ["research", "ablation", "--config", str(CONFIG), "--list"])
    assert listed.exit_code == 0, listed.output
    assert [line.split(":")[0] for line in listed.output.splitlines()] == [
        v.name for v in default_variants(_base())
    ]
    bad = runner.invoke(app, ["research", "ablation", "--config", str(CONFIG), "--only", "nope"])
    assert bad.exit_code == 1
    assert "unknown ablation variants" in bad.output


def test_select_rejects_unknown_names() -> None:
    variants = default_variants(_base())
    assert [v.name for v in select(variants, ["no_rd", REFERENCE])] == [REFERENCE, "no_rd"]
    with pytest.raises(ConfigError, match="unknown ablation variants"):
        select(variants, ["nope"])


def _row(name: str, low: float) -> dict[str, object]:
    return {
        "name": name,
        "minus_rule_based": low + 0.01,
        "minus_rule_based_low": low,
        "minus_rule_based_high": low + 0.02,
    }


def test_rd_reading_names_the_variants_that_lose_the_gain() -> None:
    held = rd_reading([_row("rd_lag_1", 0.05), _row("no_rd", 0.01)])
    assert "holds with rd lagged or removed" in held
    lost = rd_reading([_row("rd_lag_1", 0.05), _row("no_rd", -0.01)])
    assert "does not hold for no_rd" in lost
    assert "no lagged" in rd_reading([_row(REFERENCE, 0.1)])
    shrunk = rd_reading([_row(REFERENCE, 0.15), _row("rd_lag_1", 0.12), _row("no_rd", 0.01)])
    assert "shrinks below 50% of the reference for no_rd" in shrunk
    assert "no_rd 12%" in shrunk


def test_run_ablation_on_fixtures_resumes_and_writes_summary(part1: Part1, tmp_path: Path) -> None:
    request = AblationRequest(
        config=CONFIG,
        split_config=SPLIT_CONFIG,
        labeler_config=LABELER,
        paths=part1.paths(),
        work_dir=tmp_path / "work",
        out_json=tmp_path / "ablation.json",
        out_md=tmp_path / "ablation.md",
        n_boot=10,
        only=(REFERENCE, "no_rd"),
    )
    lines: list[str] = []
    with in_repo():
        summary = run_ablation(request, lines.append)
    assert [r["name"] for r in summary["rows"]] == [REFERENCE, "no_rd"]
    ref, no_rd = summary["rows"]
    assert ref["delta_vs_reference"] == 0.0
    assert no_rd["n_features"] < ref["n_features"]
    assert "rd_value" not in no_rd["features"]["groups"]
    assert 0.0 <= no_rd["macro_f1"] <= 1.0
    assert "no_rd" in summary["note"]
    assert not (tmp_path / "work" / "no_rd" / "features").exists()
    assert not (tmp_path / "work" / REFERENCE / "features").exists()
    on_disk = json.loads((tmp_path / "ablation.json").read_text(encoding="utf-8"))
    assert on_disk["rows"] == summary["rows"]
    assert "model - rule_based" in (tmp_path / "ablation.md").read_text(encoding="utf-8")
    assert not (tmp_path / "reports").exists()

    again: list[str] = []
    with in_repo():
        second = run_ablation(dataclasses.replace(request, only=("no_rd",)), again.append)
    assert len(again) == 1
    assert again[0].endswith(
        f"[1/1] no_rd: done before, macro-F1 {no_rd['macro_f1']:.4f} (skipped)"
    )
    assert any("1/2 done, 1 left, ETA ~" in line for line in lines)
    assert any("no_rd: train done in" in line for line in lines)
    assert [r["name"] for r in second["rows"]] == [REFERENCE, "no_rd"]
