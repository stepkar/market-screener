"""Подбор калибратора и постобработки на val: непересекающиеся части, без test, кросс-оценка."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.config import FeatureSetConfig, ModelSpec
from ms_trend.core.errors import DataValidationError, LeakageError
from ms_trend.data.splits import Boundaries, Selection, SplitResult
from ms_trend.models.artifact import canonical_json_sha256, load_artifact
from ms_trend.models.calibration import PriorShiftCalibrator, TemperatureCalibrator
from ms_trend.models.dataset import DirectionMatrix
from ms_trend.models.direction_head import DirectionHead
from ms_trend.models.export import write_direction_artifact
from ms_trend.models.linear import LogRegDirection
from ms_trend.models.postprocess import position_index
from ms_trend.models.training import train_direction
from ms_trend.models.tuning import (
    HeadFit,
    _Candidate,
    _Score,
    _select,
    fit_head,
    split_val,
)

if TYPE_CHECKING:
    from pathlib import Path

Array = np.ndarray[Any, Any]
HORIZON = 10
MINUTE = 60_000
STAMP = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.UTC)
SPEC = ModelSpec(
    kind="logreg", train_stride=3, params={"C": 1.0, "max_iter": 300, "seed": 3, "tol": 1e-6}
)
GRID: dict[str, Any] = {"ks": (1, 3, 5), "taus": (0.0, 0.4, 0.5), "n_confirms": (1, 2)}


@pytest.fixture(scope="module")
def model(direction_matrix: DirectionMatrix, direction_split: SplitResult) -> LogRegDirection:
    trained = train_direction(direction_matrix, direction_split, SPEC).model
    assert isinstance(trained, LogRegDirection)
    return trained


@pytest.fixture(scope="module")
def fit(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
) -> HeadFit:
    return fit_head(
        direction_matrix, direction_split, model, feature_config, horizon=HORIZON, **GRID
    )


def _section(fit: HeadFit, name: str) -> dict[str, Any]:
    section = fit.report[name]
    assert isinstance(section, dict)
    return section


def _report(fit: HeadFit) -> str:
    return json.dumps(fit.report, sort_keys=True)


# --------------------------------------------------------------------------- части val


def test_val_pieces_are_disjoint_ordered_in_time_and_inside_val(
    direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    matrix, split = direction_matrix, direction_split
    parts = split_val(matrix, split)
    ts, available = matrix.timestamps, matrix.available_ts
    pieces = {"calib": parts.calib, "a": parts.tune_a, "b": parts.tune_b}
    everyone = np.concatenate(list(pieces.values()))
    assert len(np.unique(everyone)) == len(everyone)  # строки не пересекаются
    assert split.parts["val"].mask[everyone].all()  # все строки из val...
    assert not split.parts["test"].mask[everyone].any()  # ...и ни одной из test или train
    assert not split.parts["train"].mask[everyone].any()
    assert ts[parts.calib].max() < parts.calib_cut_ms <= ts[parts.tune_a].min()
    assert ts[parts.tune_a].max() < parts.fold_cut_ms <= ts[parts.tune_b].min()
    embargo = split.embargo_ms
    assert ts[parts.tune_a].min() >= parts.calib_cut_ms + embargo  # эмбарго после отсечки
    assert ts[parts.tune_b].min() >= parts.fold_cut_ms + embargo
    # purge: ни одна метка ранней части не становится известной после её границы
    assert available[parts.calib].max() <= parts.calib_cut_ms
    assert available[parts.tune_a].max() <= parts.fold_cut_ms
    for part in pieces.values():
        assert len(part) >= 50


def test_the_calibration_cut_is_a_utc_midnight_when_val_spans_days() -> None:
    day = 86_400_000
    n = 3 * 1440
    base = 100 * day
    stamps = base + np.arange(n, dtype=np.int64) * MINUTE
    keys = _keys(stamps)
    matrix = DirectionMatrix(
        keys=keys, X=np.zeros((n, 2), dtype=np.float32), feature_names=("a", "b")
    )
    split = _fake_split(stamps, base, base + 3 * day)
    parts = split_val(matrix, split)
    assert parts.calib_cut_ms % day == 0
    assert (
        parts.calib_cut_ms == base + day
    )  # 0.4 от трёх дней — 1.2 дня, ближайшая полночь в 1.0 день
    assert stamps[parts.tune_a].min() >= parts.calib_cut_ms + split.embargo_ms


def test_the_calibration_cut_stays_exact_when_no_midnight_is_near(
    direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    parts = split_val(direction_matrix, direction_split)
    assert parts.calib_cut_ms % 86_400_000 != 0
    assert parts.calib_cut_ms % MINUTE == 0
    assert len(parts.calib) > 500  # примерно запрошенные 40% от val


def _keys(stamps: Array) -> Any:
    return pd.DataFrame(
        {
            "symbol": ["AAA"] * len(stamps),
            "timestamp": stamps,
            "label": np.zeros(len(stamps), dtype=np.int8),
            "label_available_ts": stamps + 11 * MINUTE,
        }
    )


def _fake_split(stamps: Array, train_end: int, val_end: int) -> SplitResult:
    n = len(stamps)
    val = (
        (stamps >= train_end + 64 * MINUTE) & (stamps < val_end) & (stamps + 11 * MINUTE <= val_end)
    )
    empty = np.zeros(n, dtype=bool)

    def sel(mask: Array) -> Selection:
        return Selection(mask=mask, purged=0, embargoed=0)

    return SplitResult(
        boundaries=Boundaries(
            mode="dates",
            data_start_ms=int(stamps.min()),
            data_end_ms=int(stamps.max()),
            train_end_ms=train_end,
            val_end_ms=val_end,
        ),
        parts={"train": sel(empty), "val": sel(val), "test": sel(empty)},
        folds=(),
        fold_unit="day",
        embargo_ms=64 * MINUTE,
        purge_margin_ms=0,
        purge_bars=12,
    )


def test_short_val_is_refused(
    direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    val = direction_split.parts["val"]
    rows = np.flatnonzero(val.mask)[:120]
    mask = np.zeros_like(val.mask)
    mask[rows] = True
    short = dataclasses.replace(
        direction_split,
        parts={**direction_split.parts, "val": dataclasses.replace(val, mask=mask)},
    )
    with pytest.raises(DataValidationError, match=r"too short|no val rows|rows"):
        split_val(direction_matrix, short)
    with pytest.raises(DataValidationError, match="calib_frac"):
        split_val(direction_matrix, direction_split, calib_frac=1.0)


def test_rows_outside_the_val_calendar_are_a_leak_error(
    direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    val = direction_split.parts["val"]
    mask = val.mask.copy()
    test_rows = np.flatnonzero(direction_split.parts["test"].mask)
    mask[test_rows[:3]] = True  # строки test пролезли под маску val
    bad = dataclasses.replace(
        direction_split, parts={**direction_split.parts, "val": dataclasses.replace(val, mask=mask)}
    )
    with pytest.raises(LeakageError, match="outside the calendar"):
        split_val(direction_matrix, bad)
    with pytest.raises(DataValidationError, match="must cover"):
        split_val(
            direction_matrix,
            dataclasses.replace(
                direction_split,
                parts={**direction_split.parts, "val": dataclasses.replace(val, mask=mask[:-1])},
            ),
        )


# --------------------------------------------------------------------------- без test и train


def _replace(matrix: DirectionMatrix, rows: Array, *, shift: int = 0) -> DirectionMatrix:
    """Копия матрицы с мусором в строках ``rows``: NaN-фичи, инверсия меток, сдвиг времени."""
    keys = matrix.keys.copy()
    keys.loc[rows, "label"] = (-keys.loc[rows, "label"].to_numpy()).astype(np.int8)
    keys.loc[rows, "timestamp"] = keys.loc[rows, "timestamp"].to_numpy() + shift
    keys.loc[rows, "label_available_ts"] = keys.loc[rows, "label_available_ts"].to_numpy() + shift
    x = matrix.X.copy()
    x[rows] = np.nan
    return DirectionMatrix(keys=keys, X=x, feature_names=matrix.feature_names)


def test_substituting_test_rows_changes_nothing(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
    fit: HeadFit,
) -> None:
    """Метки, фичи и время test подменены; параметры и отчёт полностью совпадают.

    Подменённые фичи — NaN: любая попытка предсказать на строке test упадёт.
    """
    test_rows = np.flatnonzero(direction_split.parts["test"].mask)
    assert len(test_rows) > 1000
    poisoned = _replace(direction_matrix, test_rows, shift=7 * 86_400_000)
    other = fit_head(poisoned, direction_split, model, feature_config, horizon=HORIZON, **GRID)
    assert other.calibrator == fit.calibrator
    assert other.postprocessor == fit.postprocessor
    assert _report(other) == _report(fit)


def test_substituting_train_rows_changes_nothing(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
    fit: HeadFit,
) -> None:
    """Ни метки, ни фичи train не доходят до калибратора или порогов."""
    train_rows = np.flatnonzero(direction_split.parts["train"].mask)
    other = fit_head(
        _replace(direction_matrix, train_rows),
        direction_split,
        model,
        feature_config,
        horizon=HORIZON,
        **GRID,
    )
    assert _report(other) == _report(fit)
    assert other.postprocessor == fit.postprocessor


def test_only_each_pieces_own_labels_decide(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
) -> None:
    """Метки tune не влияют на калибратор; метки calib не влияют на постобработку
    (при фиксированном калибраторе)."""
    matrix = direction_matrix
    base = fit_head(matrix, direction_split, model, feature_config, horizon=HORIZON, **GRID)
    parts = split_val(matrix, direction_split)
    flipped_tune = fit_head(
        _replace_labels(matrix, np.concatenate([parts.tune_a, parts.tune_b])),
        direction_split,
        model,
        feature_config,
        horizon=HORIZON,
        **GRID,
    )
    assert flipped_tune.calibrator == base.calibrator
    assert (
        _section(base, "calibration")["log_loss_before"]
        == (_section(flipped_tune, "calibration")["log_loss_before"])
    )
    # калибратор — вход тюнинга, поэтому сравниваем с одним и тем же (identity) калибратором
    plain = fit_head(
        matrix, direction_split, model, feature_config, horizon=HORIZON, method="identity", **GRID
    )
    flipped_calib = fit_head(
        _replace_labels(matrix, parts.calib),
        direction_split,
        model,
        feature_config,
        horizon=HORIZON,
        method="identity",
        **GRID,
    )
    assert flipped_calib.postprocessor == plain.postprocessor
    assert flipped_calib.report["postprocess"] == plain.report["postprocess"]
    assert flipped_calib.report["calibration"] != plain.report["calibration"]


def _replace_labels(matrix: DirectionMatrix, rows: Array) -> DirectionMatrix:
    keys = matrix.keys.copy()
    keys.loc[rows, "label"] = ((keys.loc[rows, "label"].to_numpy() + 2) % 3 - 1).astype(np.int8)
    return DirectionMatrix(keys=keys, X=matrix.X, feature_names=matrix.feature_names)


# --------------------------------------------------------------------------- сам подбор


def test_the_fit_is_deterministic(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
    fit: HeadFit,
) -> None:
    again = fit_head(
        direction_matrix, direction_split, model, feature_config, horizon=HORIZON, **GRID
    )
    assert _report(again) == _report(fit)
    assert again.calibrator.to_json() == fit.calibrator.to_json()


def test_calibration_is_not_worse_on_its_rows_or_the_report_says_why(fit: HeadFit) -> None:
    calibration: Any = fit.report["calibration"]
    assert calibration["log_loss_after"] <= calibration["log_loss_before"]
    assert calibration["improved"] == (
        calibration["log_loss_after"] < calibration["log_loss_before"] - 1e-9
    )
    if not calibration["improved"]:
        assert "not improved" in calibration["note"]
        assert fit.calibrator.to_json() == {"method": "identity"}
    assert np.isfinite(calibration["log_loss_tune_before"])
    assert np.isfinite(calibration["log_loss_tune_after"])


def test_the_postprocess_estimate_is_cross_fitted(fit: HeadFit) -> None:
    post: Any = fit.report["postprocess"]
    parts: Any = fit.report["parts"]
    folds = post["cross_fit"]
    assert [(f["fit_on"], f["eval_on"]) for f in folds] == [
        ("tune_a", "tune_b"),
        ("tune_b", "tune_a"),
    ]
    scored = sum(f["heldout"]["n"] for f in folds)
    assert scored == post["in_sample"]["n"] == parts["rows_scored"]  # каждая строка в holdout раз
    held = post["heldout_mean"]
    assert held["macro_f1"] == pytest.approx(np.mean([f["heldout"]["macro_f1"] for f in folds]))
    assert held["raw_macro_f1"] == pytest.approx(
        np.mean([f["heldout_raw"]["macro_f1"] for f in folds])
    )
    assert "optimistic" in post["note"]
    assert post["params"] == fit.postprocessor.to_json()
    for fold in folds:
        assert fold["heldout_cap"] >= 0.0


def test_the_chosen_parameters_respect_the_cap_or_say_they_cannot(fit: HeadFit) -> None:
    post: Any = fit.report["postprocess"]
    if post["constraint_met"]:
        assert post["in_sample"]["false_per_1000"] <= post["false_cap_per_1000"] + 1e-9
    else:
        assert post["in_sample"]["false_per_1000"] < post["in_sample_raw"]["false_per_1000"] + 1e-9
    assert post["grid_size"] > 0
    assert 1 <= fit.postprocessor.k <= 5
    assert fit.postprocessor.n_confirm <= fit.postprocessor.k


def test_a_ratio_cap_smooths_and_an_absolute_cap_of_zero_is_reported(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
) -> None:
    strict = fit_head(
        direction_matrix,
        direction_split,
        model,
        feature_config,
        horizon=HORIZON,
        max_false_ratio=0.2,
        **GRID,
    )
    post: Any = strict.report["postprocess"]
    assert post["false_cap_per_1000"] == pytest.approx(
        0.2 * post["in_sample_raw"]["false_per_1000"]
    )
    loose = fit_head(
        direction_matrix,
        direction_split,
        model,
        feature_config,
        horizon=HORIZON,
        max_false_per_1000=1e9,
        **GRID,
    )
    # без жёсткого ограничения лучший macro-F1 по сетке не ниже сырого
    lpost: Any = loose.report["postprocess"]
    assert lpost["constraint_met"]
    assert lpost["in_sample"]["macro_f1"] >= lpost["in_sample_raw"]["macro_f1"] - 1e-12


def test_selection_rule_by_hand() -> None:
    raw = _Candidate("none", 1, 0.0, 1)
    smooth = _Candidate("ema", 5, 0.0, 1)
    sharp = _Candidate("ema", 5, 0.6, 2)
    table = {
        raw: _Score(0.50, 10.0, 1000),
        smooth: _Score(0.48, 4.0, 1000),
        sharp: _Score(0.40, 1.0, 1000),
    }
    assert _select(table, 5.0) == (smooth, True)  # лучший F1 среди уложившихся в лимит
    assert _select(table, 1.0) == (sharp, True)
    assert _select(table, 20.0) == (raw, True)
    assert _select(table, 0.5) == (sharp, False)  # никто не уложился: минимум ложных переключений
    tie = {smooth: _Score(0.48, 4.0, 1), _Candidate("ema", 3, 0.0, 1): _Score(0.48, 4.0, 1)}
    assert _select(tie, 5.0)[0].k == 3  # при равенстве берём меньшее окно


def test_a_wrong_horizon_or_cap_is_refused(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
) -> None:
    with pytest.raises(DataValidationError, match="horizon"):
        fit_head(direction_matrix, direction_split, model, feature_config, horizon=0)


def test_isotonic_method_is_selectable(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
) -> None:
    result = fit_head(
        direction_matrix,
        direction_split,
        model,
        feature_config,
        horizon=HORIZON,
        method="isotonic",
        **GRID,
    )
    calibration = _section(result, "calibration")
    assert result.calibrator.to_json()["method"] == calibration["method"]
    assert calibration["method"] in ("isotonic", "identity")
    assert calibration["improved"] == (calibration["method"] == "isotonic")
    assert 0.0 <= calibration["argmax_changed_share"] <= 1.0


# --------------------------------------------------------------------------- сквозной тест


def test_the_fit_goes_into_an_artifact_and_the_loaded_head_decides_like_the_fitted_one(  # noqa: PLR0913, PLR0917
    fit: HeadFit,
    model: LogRegDirection,
    direction_matrix: DirectionMatrix,
    feature_config: FeatureSetConfig,
    feature_schema: dict[str, Any],
    label_definition: dict[str, Any],
    tmp_path: Path,
) -> None:
    path = write_direction_artifact(
        tmp_path,
        model,
        feature_schema=feature_schema,
        label_definition=label_definition,
        created_at=STAMP,
        code_version="test",
        data_info={"dataset_manifest_sha256": None, "derived_manifest_ids": [], "periods": {}},
        metrics={"head_fit": fit.report},
        calibration=fit.calibrator.to_json(),
        postprocess=fit.postprocessor.to_json(),
    )
    loaded = load_artifact(path, expected_feature_schema_hash=canonical_json_sha256(feature_schema))
    assert loaded.manifest.calibration == fit.calibrator.to_json()
    assert loaded.manifest.postprocess == fit.postprocessor.to_json()
    assert loaded.manifest.metrics_summary["head_fit"] == json.loads(json.dumps(fit.report))
    fitted = DirectionHead(model, fit.calibrator, fit.postprocessor, feature_config)
    from_disk = DirectionHead.from_artifact(loaded, feature_config)
    symbols = direction_matrix.keys["symbol"].astype(str).to_numpy()
    a = fitted.predict_matrix(direction_matrix.X, symbols, direction_matrix.timestamps)
    b = from_disk.predict_matrix(direction_matrix.X, symbols, direction_matrix.timestamps)
    assert np.array_equal(a.output.proba, b.output.proba)
    assert np.array_equal(a.output.labels, b.output.labels)
    assert isinstance(fit.report["parts"], dict)


# ------------------------------------------------------------------------- порядок, строки, лимиты


def test_the_result_does_not_depend_on_the_row_order_of_the_matrix(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
    fit: HeadFit,
) -> None:
    """Метрики переключений считают соседние строки соседними минутами: порядок чинится внутри."""
    perm = np.random.default_rng(9).permutation(len(direction_matrix))
    shuffled = direction_matrix.take(perm)
    split = dataclasses.replace(
        direction_split,
        parts={
            name: dataclasses.replace(sel, mask=sel.mask[perm])
            for name, sel in direction_split.parts.items()
        },
    )
    other = fit_head(shuffled, split, model, feature_config, horizon=HORIZON, **GRID)
    assert _report(other) == _report(fit)
    assert other.calibrator == fit.calibrator
    assert other.postprocessor == fit.postprocessor


def test_the_scored_rows_are_those_with_all_positions_for_every_candidate(
    direction_matrix: DirectionMatrix, direction_split: SplitResult, fit: HeadFit
) -> None:
    """Строки разогрева (первые k_max-1 строк сегмента) исключаются одинаково для всех k."""
    parts = split_val(direction_matrix, direction_split)
    tune = np.concatenate([parts.tune_a, parts.tune_b])
    k_max = max(GRID["ks"])
    symbols = direction_matrix.keys["symbol"].astype(str).to_numpy()
    index, complete = position_index(symbols, direction_matrix.timestamps, k_max)
    assert int(complete[tune].sum()) == _section(fit, "parts")["rows_scored"]
    assert not complete[tune].all()  # часть строк tune — разогрев, они отброшены
    post = _section(fit, "postprocess")
    assert post["in_sample"]["n"] == post["in_sample_raw"]["n"]  # сырой и тюнинг на тех же строках
    assert _section(fit, "parts")["k_max"] == k_max
    assert index.shape == (len(direction_matrix), k_max)


def test_an_infeasible_cap_is_reported_not_hidden(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
) -> None:
    result = fit_head(
        direction_matrix,
        direction_split,
        model,
        feature_config,
        horizon=HORIZON,
        ks=(1,),
        taus=(0.0,),
        n_confirms=(1,),
        max_false_per_1000=0.0,
    )
    post = _section(result, "postprocess")
    assert post["constraint_met"] is False
    assert post["false_cap_per_1000"] == 0.0
    assert post["in_sample"]["false_per_1000"] > 0.0  # сырые прогнозы дают ложные переключения
    assert result.postprocessor.to_json() == {
        "smoothing": "none",
        "k": 1,
        "tau_conf": 0.0,
        "n_confirm": 1,
    }
    assert all(not f["heldout_constraint_met"] for f in post["cross_fit"])


def test_negative_caps_and_too_little_val_are_refused(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
) -> None:
    bad_caps: list[dict[str, Any]] = [{"max_false_per_1000": -1.0}, {"max_false_ratio": -0.1}]
    for bad in bad_caps:
        with pytest.raises(DataValidationError, match="caps"):
            fit_head(
                direction_matrix, direction_split, model, feature_config, horizon=HORIZON, **bad
            )


def test_the_tune_log_loss_flag_follows_the_numbers(fit: HeadFit) -> None:
    calibration = _section(fit, "calibration")
    worse = calibration["log_loss_tune_after"] > calibration["log_loss_tune_before"]
    assert calibration["improved_on_tune"] == (
        calibration["log_loss_tune_after"] < calibration["log_loss_tune_before"]
    )
    assert bool(calibration["note_tune"]) == worse
    if worse:
        assert "worse" in calibration["note_tune"]


def test_prior_shift_keeps_the_decision_and_fits_the_output_map(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    model: LogRegDirection,
    feature_config: FeatureSetConfig,
    fit: HeadFit,
) -> None:
    shifted = fit_head(
        direction_matrix,
        direction_split,
        model,
        feature_config,
        horizon=HORIZON,
        method="prior_shift",
        **GRID,
    )
    assert isinstance(fit.calibrator, TemperatureCalibrator)
    assert isinstance(shifted.calibrator, PriorShiftCalibrator)
    assert shifted.calibrator.temperature == fit.calibrator.temperature
    assert shifted.postprocessor == fit.postprocessor
    assert shifted.report["postprocess"] == fit.report["postprocess"]
    calibration = _section(shifted, "calibration")
    assert calibration["method"] == "prior_shift"
    output_map: Any = calibration["output_map"]
    assert output_map["output_temperature"] == shifted.calibrator.output_temperature
    assert output_map["output_bias"] == list(shifted.calibrator.output_bias)
    assert output_map["log_loss_after"] <= output_map["log_loss_before"]
    assert {"log_loss_tune_before", "log_loss_tune_after"} <= set(output_map)
    assert shifted.report["parts"] == fit.report["parts"]
