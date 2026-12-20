"""``research model-zoo`` on the fixture chain: grids, selection, resume, pairing, no test."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from typer.testing import CliRunner

pytest.importorskip("catboost", reason="requires optional 'research' extra")
pytest.importorskip("xgboost", reason="requires optional 'research' extra")

from ms_trend import workflow
from ms_trend.cli import app
from ms_trend.core.config import ModelSpec, TaskConfig, load_config
from ms_trend.core.errors import ConfigError, LeakageError
from ms_trend.data.clean import read_clean
from ms_trend.data.sampling import build_sample_index
from ms_trend.models.direction_head import DirectionHead
from ms_trend.models.sk import SkDirection
from ms_trend.models.training import _build_model
from ms_trend.research import model_zoo
from ms_trend.research.ablation import variant_task
from ms_trend.research.cat import CatDirection
from ms_trend.research.model_zoo import (
    COMMITTED_ROW,
    GRID_SIZE,
    LEARNER_NAMES,
    LEARNERS,
    REFERENCE_ROW,
    ROW_NAMES,
    VARIANT_NAMES,
    ModelZooRequest,
    choose,
    learner_grid,
    render_model_comparison,
    rows_to_run,
    run_model_zoo,
    select,
    zoo_variants,
)

from .conftest import CONFIG, LABELER, ROOT, SPLIT_CONFIG, in_repo

if TYPE_CHECKING:
    from pathlib import Path

    from .conftest import Part1

NAMES = ("a", "b", "c")
ACCESS_LOG = ROOT / "reports" / "test-access-log.json"


def _base() -> TaskConfig:
    return load_config(CONFIG, TaskConfig)


# ------------------------------------------------------------------ grids and selection


@pytest.mark.parametrize("learner", LEARNER_NAMES)
def test_every_grid_has_the_budget_and_builds_valid_models(learner: str) -> None:
    base = _base()
    grid = learner_grid(learner, base)
    assert len(grid) == GRID_SIZE
    assert len({json.dumps(c, sort_keys=True) for c in grid}) == GRID_SIZE
    kind = next(item.kind for item in LEARNERS if item.name == learner)
    for params in grid:
        # the learner accepts every config (unknown or fixed keys would raise)
        model = _build_model(ModelSpec(kind=kind, train_stride=3, params=params), NAMES)
        assert model.feature_names_ == NAMES
        if "seed" in params:
            assert params["seed"] == base.model.params["seed"]
        if "num_threads" in params:
            assert params["num_threads"] == base.model.params["num_threads"]


def test_the_first_lightgbm_config_is_the_committed_one() -> None:
    base = _base()
    assert learner_grid("lightgbm", base)[0] == base.model.params
    assert len(learner_grid("lightgbm", base, size=3)) == 3


def test_grid_arguments_are_checked() -> None:
    base = _base()
    with pytest.raises(ConfigError, match="unknown learner"):
        learner_grid("svm", base)
    with pytest.raises(ConfigError, match="grid size"):
        learner_grid("xgboost", base, size=GRID_SIZE + 1)
    other = base.model_copy(update={"model": ModelSpec(kind="logreg", params={"seed": 1})})
    with pytest.raises(ConfigError, match="LightGBM base config"):
        learner_grid("xgboost", other)


def test_shippable_flags_follow_the_model_formats() -> None:
    flags = {item.name: item.shippable for item in LEARNERS}
    assert flags == {
        "lightgbm": True,
        "xgboost": True,
        "catboost": True,
        "hgb": False,
        "extra_trees": False,
        "logreg": True,
    }
    assert CatDirection.MODEL_FORMAT[0] == "catboost-cbm"
    assert not hasattr(SkDirection, "MODEL_FORMAT")


def _cfg(macro: float, false: float, *, met: bool | None) -> dict[str, Any]:
    return {"macro_f1": macro, "false_per_1000": false, "constraint_met": met}


def test_choose_takes_the_best_config_that_met_the_cap() -> None:
    rows = [
        _cfg(0.40, 5.0, met=True),
        _cfg(0.50, 9.0, met=False),  # best macro-F1 but over the cap
        _cfg(0.41, 4.0, met=True),
        _cfg(0.41, 3.0, met=True),  # tie with the previous: the earlier config wins
    ]
    assert choose(rows) == 2


def test_choose_without_a_config_under_the_cap_takes_the_fewest_false_switches() -> None:
    rows = [_cfg(0.5, 9.0, met=False), _cfg(0.3, 6.0, met=False), _cfg(0.4, 6.0, met=None)]
    assert choose(rows) == 1
    with pytest.raises(ConfigError, match="no configs"):
        choose([])


def test_rows_are_selected_in_table_order_and_pull_in_their_references() -> None:
    assert select([]) == list(ROW_NAMES)
    assert select(["logreg", REFERENCE_ROW]) == [REFERENCE_ROW, "logreg"]
    with pytest.raises(ConfigError, match="unknown model-zoo rows"):
        select(["nope"])
    assert rows_to_run(["xgboost"]) == [REFERENCE_ROW, "xgboost"]
    assert rows_to_run([VARIANT_NAMES[0]]) == [COMMITTED_ROW, VARIANT_NAMES[0]]
    assert rows_to_run([REFERENCE_ROW]) == [REFERENCE_ROW]


def test_variants_change_only_the_features() -> None:
    base = _base()
    no_rd, masked = (variant_task(base, v) for v in zoo_variants(base))
    assert "rd_value" not in no_rd.features.groups
    assert no_rd.features.rd_lag_bars == 0
    assert masked.features.rd_mask_hours == 4
    assert masked.features.groups == base.features.groups
    assert masked.features.rd_lag_bars == base.features.rd_lag_bars
    assert len({base.features.version, no_rd.features.version, masked.features.version}) == 3
    assert no_rd.model == masked.model == base.model


# ------------------------------------------------------------------ the run


def _request(part1: Part1, tmp_path: Path, **over: Any) -> ModelZooRequest:
    fields: dict[str, Any] = {
        "config": CONFIG,
        "split_config": SPLIT_CONFIG,
        "labeler_config": LABELER,
        "paths": part1.paths(),
        "work_dir": tmp_path / "work",
        "out_json": tmp_path / "model-comparison.json",
        "out_md": tmp_path / "model-comparison.md",
        "access_log": ACCESS_LOG,
        "n_boot": 10,
        "grid_size": 2,
    }
    fields.update(over)
    return ModelZooRequest(**fields)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_run_model_zoo_on_fixtures(  # noqa: PLR0915
    part1: Part1, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parts_read: list[tuple[str, ...]] = []
    real_restrict = workflow.restrict

    def spy(prepared: Any, parts: tuple[str, ...]) -> Any:
        parts_read.append(parts)
        return real_restrict(prepared, parts)

    monkeypatch.setattr("ms_trend.research.model_zoo.restrict", spy)
    cleans: list[int] = []
    indexed: list[int] = []
    gathered: list[np.ndarray[Any, Any]] = []
    real_read, real_index = read_clean, build_sample_index

    def read_spy(*args: Any, **kwargs: Any) -> Any:
        cleans.append(1)
        return real_read(*args, **kwargs)

    def index_spy(clean: Any, *args: Any, **kwargs: Any) -> Any:
        indexed.append(max(int(f["timestamp"].max().timestamp() * 1000) for f in clean.values()))
        index = real_index(clean, *args, **kwargs)
        for sample in index.symbols.values():
            gathered.append(sample.timestamps)
        return index

    monkeypatch.setattr(model_zoo, "read_clean", read_spy)
    monkeypatch.setattr(model_zoo, "build_sample_index", index_spy)
    picked: list[np.ndarray[Any, Any]] = []
    real_batch = DirectionHead.predict_windows

    def window_spy(self: DirectionHead, windows: Any, ends: Any) -> Any:
        picked.append(np.asarray(ends).copy())
        return real_batch(self, windows, ends)

    monkeypatch.setattr(DirectionHead, "predict_windows", window_spy)
    only = ("xgboost", "logreg", "hgb", VARIANT_NAMES[1])
    request = _request(part1, tmp_path, only=only)
    log_before = _digest(ACCESS_LOG)
    lines: list[str] = []
    with in_repo():
        summary = run_model_zoo(request, lines.append)

    assert _digest(ACCESS_LOG) == log_before  # no test access was journaled
    assert summary["test_access_log_sha256"] == log_before
    split_manifest = part1.paths().split_manifest
    assert split_manifest is not None
    val_end = json.loads(split_manifest.read_text(encoding="utf-8"))["boundaries"]["val_end"]["ms"]
    assert cleans
    assert indexed
    assert max(indexed) < val_end  # the sampler never saw a test-period bar
    assert gathered
    assert all(int(ts.max()) < val_end for ts in gathered)
    assert picked
    assert all(int(ends.max()) < val_end for ends in picked)
    assert parts_read
    assert all("test" not in parts for parts in parts_read)
    names = [r["name"] for r in summary["rows"]]
    assert names == [REFERENCE_ROW, "xgboost", "hgb", "logreg", COMMITTED_ROW, VARIANT_NAMES[1]]
    by_name = {r["name"]: r for r in summary["rows"]}
    assert summary["test_access_log_entries"] == len(json.loads(ACCESS_LOG.read_text())["entries"])

    reference = by_name[REFERENCE_ROW]
    assert reference["minus_reference"] is None
    for name in ("xgboost", "hgb", "logreg", COMMITTED_ROW):
        diff = by_name[name]["minus_reference"]
        assert diff["rows"] > 0
        assert diff["low"] <= diff["point"] <= diff["high"]
    masked = by_name[VARIANT_NAMES[1]]
    assert masked["paired_against"] == COMMITTED_ROW
    assert masked["features"] != by_name[COMMITTED_ROW]["features"]
    assert masked["n_features"] == by_name[COMMITTED_ROW]["n_features"]

    for row in summary["rows"]:
        assert 0.0 <= row["macro_f1"] <= 1.0
        assert row["ci_low"] <= row["macro_f1"] <= row["ci_high"]
        assert set(row["per_class_f1"]) == {"SELL_HOLD", "NEUTRAL", "BUY_HOLD"}
        assert row["deterministic"] is True, row["name"]
        assert row["latency_p95_ms"] > 0
        assert row["train_seconds"] >= 0
    assert by_name["hgb"]["safe_serialization"] == "no"
    assert by_name["hgb"]["model_bytes"] is None
    assert by_name["hgb"]["loader_ok"] is None
    for name in ("xgboost", "logreg", REFERENCE_ROW):
        assert by_name[name]["safe_serialization"] == "yes"
        assert by_name[name]["loader_ok"] is True
        assert by_name[name]["model_bytes"] > 0
    assert by_name["xgboost"]["runtime_dependency_mb"] > 0
    assert by_name["logreg"]["runtime_dependency_mb"] is None

    # the search of a learner: its chosen config is the one `choose` picks
    for name in ("xgboost", "hgb", "logreg", REFERENCE_ROW):
        search = by_name[name]["search"]
        assert len(search["configs"]) == 2
        assert search["chosen"] == choose(search["configs"])
    assert by_name[COMMITTED_ROW]["search"] is None

    # the artifacts of the run
    on_disk = json.loads(request.out_json.read_text(encoding="utf-8"))
    assert on_disk["rows"] == summary["rows"]
    text = request.out_md.read_text(encoding="utf-8")
    assert text == (
        "# Model comparison: direction_state / 1m (val)\n\n"
        f"_Generated by `ms-trend research model-zoo` at {summary['generated_at']}._\n\n"
        + render_model_comparison(summary)
    )
    assert "| xgboost |" in text
    assert "## Search grid: xgboost" in text
    assert "DEVELOPMENT numbers on val" in text
    assert not list((tmp_path / "work").glob("features-*"))

    # resume: nothing is trained again, the table is the same
    again: list[str] = []
    with in_repo():
        second = run_model_zoo(request, again.append)
    assert not any(": train" in line for line in again)
    assert any("done before" in line for line in again)
    assert [r["macro_f1"] for r in second["rows"]] == [r["macro_f1"] for r in summary["rows"]]
    assert [r["minus_reference"] for r in second["rows"]] == [
        r["minus_reference"] for r in summary["rows"]
    ]
    assert any("config 0 chosen" in line or "config 1 chosen" in line for line in lines)


def test_a_changed_input_reruns_the_stage(part1: Part1, tmp_path: Path) -> None:
    request = _request(part1, tmp_path, only=("logreg",), grid_size=1)
    with in_repo():
        first = run_model_zoo(request, lambda _: None)
        lines: list[str] = []
        run_model_zoo(dataclasses.replace(request, n_boot=11), lines.append)
    assert not any("cfg" in line and ": train" in line for line in lines)  # the search is cached
    assert any("final logreg" in line and ": train" in line for line in lines)  # the CI is not
    assert first["rows"][0]["name"] == REFERENCE_ROW


def test_a_changed_access_journal_is_an_error(part1: Part1, tmp_path: Path) -> None:
    journal = tmp_path / "journal.json"
    journal.write_text(ACCESS_LOG.read_text(encoding="utf-8"), encoding="utf-8")
    request = _request(part1, tmp_path, only=("logreg",), grid_size=1, access_log=journal)

    def touch(line: str) -> None:
        if "final logreg" in line and ": train" in line:
            document = json.loads(journal.read_text(encoding="utf-8"))
            document["entries"] = [*document["entries"], document["entries"][-1]]
            journal.write_text(json.dumps(document), encoding="utf-8")

    with in_repo(), pytest.raises(LeakageError, match="journal changed"):
        run_model_zoo(request, touch)


def test_cli_lists_the_rows_and_rejects_unknown_ones() -> None:
    runner = CliRunner()
    listed = runner.invoke(app, ["research", "model-zoo", "--list"])
    assert listed.exit_code == 0, listed.output
    assert listed.output.split() == list(ROW_NAMES)
    bad = runner.invoke(app, ["research", "model-zoo", "--config", str(CONFIG), "--only", "nope"])
    assert bad.exit_code == 1
    assert "unknown model-zoo rows" in bad.output


def test_safe_serialization_is_tri_state() -> None:
    assert {learner.name: learner.safe_format for learner in LEARNERS} == {
        "lightgbm": "yes",
        "xgboost": "yes",
        "catboost": "binary (not pre-checkable)",
        "hgb": "no",
        "extra_trees": "no",
        "logreg": "yes",
    }


def test_latency_windows_beyond_val_are_a_leak(part1: Part1, tmp_path: Path) -> None:
    request = _request(part1, tmp_path, only=("logreg",), grid_size=1)
    base = _base()
    with in_repo(), model_zoo._workspace(request, base, base, None, lambda _: None) as ws:
        head = type("H", (), {"predict_windows": lambda *_: None})()
        assert model_zoo._latency_p95_ms(ws, head) >= 0
        narrowed = dataclasses.replace(ws, val_end_ms=ws.train_end_ms)
        with pytest.raises(ConfigError, match="no val windows"):
            model_zoo._latency_p95_ms(narrowed, head)


class _DriftingSample:
    """A sampler entry whose timestamps leave the val period after the window pick."""

    def __init__(self, inside: np.ndarray[Any, Any], shift: int) -> None:
        self._inside, self._shift, self._reads = inside, shift, 0

    @property
    def timestamps(self) -> np.ndarray[Any, Any]:
        self._reads += 1
        return self._inside if self._reads <= 2 else self._inside + self._shift

    def gather(self, pick: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.zeros((pick.size, 1))


def test_latency_window_ends_outside_val_raise_a_leakage_error(
    part1: Part1, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(part1, tmp_path, only=("logreg",), grid_size=1)
    base = _base()
    with in_repo(), model_zoo._workspace(request, base, base, None, lambda _: None) as ws:
        inside = np.arange(ws.train_end_ms, ws.val_end_ms, 60_000, dtype=np.int64)
        for shift in (ws.val_end_ms, -(ws.val_end_ms - ws.train_end_ms) - 1):
            samples = {
                str(s): _DriftingSample(inside, shift) for s in ws.val.keys["symbol"].unique()
            }
            fake = type("I", (), {"symbols": samples})()
            monkeypatch.setattr(model_zoo, "build_sample_index", lambda _clean, fake=fake: fake)
            head = type("H", (), {"predict_windows": lambda *_: None})()
            with pytest.raises(LeakageError, match="leave the val period"):
                model_zoo._latency_p95_ms(ws, head)


def test_the_access_journal_check_follows_the_file_digest(tmp_path: Path) -> None:
    request = ModelZooRequest(
        config=CONFIG,
        split_config=SPLIT_CONFIG,
        labeler_config=LABELER,
        paths=None,  # type: ignore[arg-type]
        work_dir=tmp_path / "work",
        out_json=tmp_path / "a.json",
        out_md=tmp_path / "a.md",
        access_log=tmp_path / "journal.json",
    )
    journal = request.access_log
    # no journal before and after: None == None
    model_zoo._check_no_test_access(request, model_zoo._access_digest(journal))
    # the journal appears
    before = model_zoo._access_digest(journal)
    assert before is None
    journal.write_text('{"entries": []}', encoding="utf-8")
    with pytest.raises(LeakageError, match="journal changed"):
        model_zoo._check_no_test_access(request, before)
    # unchanged file
    before = model_zoo._access_digest(journal)
    model_zoo._check_no_test_access(request, before)
    # modified file
    journal.write_text('{"entries": [1]}', encoding="utf-8")
    with pytest.raises(LeakageError, match="journal changed"):
        model_zoo._check_no_test_access(request, before)


def test_the_cache_key_carries_the_library_versions(
    part1: Part1, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, task = _request(part1, tmp_path), _base()
    assert set(model_zoo._library_versions()) == {"lightgbm", "xgboost", "catboost", "scikit-learn"}
    before = model_zoo._key(request, task)
    monkeypatch.setattr(model_zoo, "_library_versions", lambda: {"lightgbm": "0.0.0"})
    assert model_zoo._key(request, task) != before


def test_capped_configs_are_marked() -> None:
    capped = model_zoo._capped
    assert capped({"best_iteration": 500, "params": {"n_estimators": 500}}) == "**yes**"
    assert capped({"best_iteration": 40, "params": {"n_estimators": 500}}) == "no"
    assert capped({"best_iteration": None, "params": {"n_estimators": 500}}) == "-"
    assert capped({"best_iteration": 5, "params": {}}) == "-"
