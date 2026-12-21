"""``evaluate --compare``: модель на тех же строках, срезы границ rd, таблица предсказаний."""

from __future__ import annotations

import dataclasses
import datetime as dt
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.core.config import FeatureSetConfig, load_config
from ms_trend.core.errors import ConfigError, ModelIncompatibleError
from ms_trend.evaluate import (
    RD_BOUNDARY_SEGMENTS,
    CompareModel,
    macro_f1,
    rd_boundary_segment,
    run_evaluation,
)
from ms_trend.evaluation.access_log import read_access_log
from ms_trend.features.store import build_feature_dataset
from ms_trend.part1_cli import _compare_models
from ms_trend.train import run_train

from .conftest import CONFIG, ROOT, in_repo

if TYPE_CHECKING:
    from ms_trend.workflow import DataPaths

    from .conftest import Part1

NO_RD = ROOT / "configs" / "models" / "direction_1m_no_rd.yaml"
NO_RD_FEATURES = ROOT / "configs" / "features" / "window_v1_no_rd.yaml"
MINUTE = 60_000
DAY = dt.datetime(2026, 10, 2, tzinfo=dt.UTC)
D = int(DAY.timestamp() * 1000)


@dataclasses.dataclass(frozen=True)
class NoRd:
    root: Path
    paths: DataPaths
    version: str


@pytest.fixture(scope="module")
def no_rd(part1: Part1, tmp_path_factory: pytest.TempPathFactory) -> NoRd:
    """Артефакты и признаки прогона на фикстурах плюс модель, обученная без группы rd."""
    root = tmp_path_factory.mktemp("no_rd")
    shutil.copytree(part1.work / "artifacts", root / "artifacts")
    shutil.copytree(part1.work / "data/features", root / "features")
    shutil.copytree(part1.work / "manifests", root / "manifests")
    main = part1.paths().features_manifest
    assert main is not None
    derived = root / "manifests" / "derived"
    nord = derived / "features-1m-v2-nord.json"
    build_feature_dataset(
        part1.work / "data/interim/clean/v1",
        out_root=root / "features",
        manifest_out=nord,
        schema_out=root / "feature-schema-v2-nord.json",
        config=load_config(NO_RD_FEATURES, FeatureSetConfig),
        clean_manifest=part1.work / "manifests/derived/clean-v1.json",
    )
    paths = dataclasses.replace(
        part1.paths(), features_root=root / "features", features_manifest=derived / main.name
    )
    train_paths = dataclasses.replace(paths, features_manifest=nord)
    with in_repo():
        out = run_train(
            part1.train_request(
                root, config=NO_RD, paths=train_paths, artifacts_dir=root / "artifacts"
            )
        )
    return NoRd(root, paths, out.version)


def _request(part1: Part1, no_rd: NoRd, tmp: Path, *compare: CompareModel) -> object:
    return part1.eval_request(
        tmp, paths=no_rd.paths, artifacts_dir=no_rd.root / "artifacts", compare=compare
    )


@pytest.mark.parametrize(
    ("end", "segment"),
    [
        (D + 5 * MINUTE, "midnight"),  # последний прочитанный бар rd — ровно 00:00
        (D + 51 * MINUTE, "midnight"),  # первый бар 23:59, последний 00:46
        (D + 52 * MINUTE, "inside"),  # первый бар 00:00: переход за пределами окна
        (D + 4 * MINUTE, "inside"),  # последний прочитанный бар — 23:59
        (D + 4 * 60 * MINUTE + 5 * MINUTE, "other_4h"),
        (D + 20 * 60 * MINUTE + 30 * MINUTE, "other_4h"),
        (D + 2 * 60 * MINUTE, "inside"),
    ],
)
def test_rd_boundary_segment_by_hand(end: int, segment: str) -> None:
    got = rd_boundary_segment(np.array([end], dtype=np.int64), window_length=48, rd_lag_bars=5)
    assert got.tolist() == [segment]
    assert segment in RD_BOUNDARY_SEGMENTS


def test_compare_option_parsing() -> None:
    (got,) = _compare_models(["no_rd=ds-1:configs/x.yaml"])
    assert got == CompareModel("no_rd", "ds-1", Path("configs/x.yaml"))
    assert _compare_models(None) == ()
    for bad in (
        ["no_rd"],
        ["no_rd=ds-1"],
        ["=ds-1:c.yaml"],
        ["model=ds-1:c.yaml"],
        ["label=ds-1:c.yaml"],
        ["a=ds-1:c.yaml", "a=ds-2:c.yaml"],
    ):
        with pytest.raises(ConfigError, match="NAME=MODEL:CONFIG"):
            _compare_models(bad)


def test_compared_model_scores_the_same_rows(part1: Part1, no_rd: NoRd, tmp_path: Path) -> None:
    compare = CompareModel("no_rd", no_rd.version, NO_RD)
    with in_repo():
        outcome = run_evaluation(_request(part1, no_rd, tmp_path, compare))  # type: ignore[arg-type]
    report = outcome.report
    (c,) = report["compared"]
    assert (c["name"], c["version"]) == ("no_rd", no_rd.version)
    assert "rd_value" not in c["feature_groups"]
    scored = report["data"]["rows_scored"]
    assert 0 < c["rows"] <= scored
    assert c["model_macro_f1_same_rows"] == pytest.approx(
        report["models"]["model"]["classification"]["macro_f1"], abs=0.05
    )
    assert c["model_minus_compared"]["point"] == pytest.approx(
        c["model_macro_f1_same_rows"] - c["macro_f1"]
    )
    assert set(c["rd_boundary"]) == {"model", "no_rd"}
    segments = report["periods"]["rd_boundary"]["model"]["segments"]
    assert {s["label"] for s in segments} <= set(RD_BOUNDARY_SEGMENTS)
    assert sum(s["size"] for s in segments) == scored

    table = pd.read_parquet(outcome.run_dir / "val_predictions.parquet")
    assert len(table) == scored
    assert {"symbol", "timestamp_ms", "label", "model", "model_raw", "no_rd", "rd_boundary"} <= set(
        table.columns
    )
    assert np.allclose(table[["p_sell", "p_neutral", "p_buy"]].sum(axis=1), 1.0, atol=1e-4)
    assert macro_f1(table["label"].to_numpy(), table["model"].to_numpy()) == pytest.approx(
        report["models"]["model"]["classification"]["macro_f1"]
    )
    both = table[table["no_rd"] != -128]
    assert len(both) == c["rows"]
    assert macro_f1(both["label"].to_numpy(), both["no_rd"].to_numpy()) == pytest.approx(
        c["macro_f1"]
    )

    text = (tmp_path / "reports/dev/evaluation.md").read_text(encoding="utf-8")
    assert "### Compared models on the same rows" in text
    assert "### rd boundary in the rd lookback of the window" in text
    assert "compared: no_rd" in text
    card = (tmp_path / "reports/dev/model-card.md").read_text(encoding="utf-8")
    assert f"`no_rd` (`{no_rd.version}`" in card


def test_final_journals_the_compared_model_in_the_one_entry(
    part1: Part1, no_rd: NoRd, tmp_path: Path
) -> None:
    moved = {
        "--features-root": no_rd.root / "features",
        "--manifests-dir": no_rd.root / "manifests",
        "--artifacts-dir": no_rd.root / "artifacts",
    }
    shared = part1.cli_args()
    for i, arg in enumerate(shared[:-1]):
        if arg in moved:
            shared[i + 1] = str(moved[arg])
    log = tmp_path / "log.json"
    args = [
        *["evaluate", "--final", *shared],
        *["--runs-dir", str(tmp_path / "runs"), "--reports-dir", str(tmp_path / "reports")],
        *["--log", str(log), "--n-boot", "20"],
        *["--compare", f"no_rd={no_rd.version}:{NO_RD}"],
    ]
    with in_repo():
        result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert f"compared no_rd {no_rd.version}" in result.output
    (entry,) = read_access_log(log)
    assert entry["model"] == part1.version
    assert entry["compared"] == [f"no_rd={no_rd.version}"]
    (run,) = (tmp_path / "runs").glob("evaluate-final-*")
    table = pd.read_parquet(run / "test_predictions.parquet")
    assert {"model", "no_rd", "rd_boundary"} <= set(table.columns)
    assert "### Compared models on the same rows" in (tmp_path / "reports/evaluation.md").read_text(
        encoding="utf-8"
    )


def test_compared_config_must_match_its_model(part1: Part1, no_rd: NoRd, tmp_path: Path) -> None:
    wrong = CompareModel("no_rd", no_rd.version, CONFIG)
    with in_repo(), pytest.raises(ModelIncompatibleError, match="feature set differs"):
        run_evaluation(_request(part1, no_rd, tmp_path, wrong))  # type: ignore[arg-type]
    assert not (tmp_path / "runs").exists()


def test_compared_model_without_its_features_is_refused(
    part1: Part1, no_rd: NoRd, tmp_path: Path
) -> None:
    paths = dataclasses.replace(no_rd.paths, features_manifest=part1.paths().features_manifest)
    request = part1.eval_request(
        tmp_path,
        paths=paths,
        artifacts_dir=no_rd.root / "artifacts",
        compare=(CompareModel("no_rd", no_rd.version, NO_RD),),
    )
    with in_repo(), pytest.raises(ConfigError, match="no feature manifest"):
        run_evaluation(request)
