"""train_direction: determinism, no test access, stride and weights, and the artifact export."""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import json
import random
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.metrics import f1_score, log_loss

from ms_trend.core.config import ModelSpec, TaskConfig, load_config
from ms_trend.core.errors import ArtifactError, ConfigError, DataValidationError, LeakageError
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.data.splits import Boundaries, Selection, SplitResult
from ms_trend.models.artifact import (
    DataInfo,
    Period,
    Periods,
    canonical_json_sha256,
    verify_artifact,
)
from ms_trend.models.dataset import DirectionMatrix, balanced_class_weights
from ms_trend.models.export import write_direction_artifact
from ms_trend.models.gbm import LgbmDirection
from ms_trend.models.linear import LogRegDirection
from ms_trend.models.training import TrainResult, train_direction

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
STAMP = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.UTC)
N_TREES = 100
SPECS = {
    "lightgbm": ModelSpec(
        kind="lightgbm",
        train_stride=3,
        params={
            "num_leaves": 15,
            "learning_rate": 0.1,
            "n_estimators": N_TREES,
            "early_stopping_rounds": 15,
            "seed": 42,
            "num_threads": 2,
        },
    ),
    "logreg": ModelSpec(
        kind="logreg",
        train_stride=3,
        params={"C": 1.0, "max_iter": 300, "seed": 42, "tol": 1e-6},
    ),
}
KINDS = list(SPECS)
DATA_INFO = {
    "dataset_manifest_sha256": None,
    "derived_manifest_ids": ["features-1m"],
    "periods": {"train": None, "val": None, "test": None},
}
Array = np.ndarray[Any, Any]


def _spec(kind: str, **params: Any) -> ModelSpec:
    spec = SPECS[kind]
    return spec.model_copy(update={"params": {**spec.params, **params}})


def _section(result: TrainResult, name: str) -> dict[str, Any]:
    section = result.metrics[name]
    assert isinstance(section, dict)
    return section


@pytest.fixture(scope="module")
def trained(
    direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> dict[str, TrainResult]:
    return {kind: train_direction(direction_matrix, direction_split, SPECS[kind]) for kind in KINDS}


@pytest.fixture(scope="module")
def retrained(
    direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> dict[str, TrainResult]:
    """A second, independent training of every model (fresh model objects)."""
    return {kind: train_direction(direction_matrix, direction_split, SPECS[kind]) for kind in KINDS}


Reference = tuple[DirectionMatrix, SplitResult, dict[str, TrainResult]]


@pytest.fixture(scope="module")
def reference(
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    trained: dict[str, TrainResult],
) -> Reference:
    """The chain of the fixture minutes and what was trained on it."""
    return direction_matrix, direction_split, trained


def _poisoned_csv(target: Path, mode: str) -> Path:
    """The sample minutes with the raw ``signal_barrier`` column poisoned (or dropped)."""
    with SAMPLE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    column = header.index("signal_barrier")
    rng = random.Random(11)  # noqa: S311  # a reproducible poison, not cryptography
    values = [r[column] for r in body]
    if mode == "shuffle":
        rng.shuffle(values)
    elif mode == "flip":
        values = ["0" if v == "1" else "1" for v in values]
    elif mode == "noise":
        values = [str(rng.random()) for _ in values]
    if mode == "absent":
        header = [h for h in header if h != "signal_barrier"]
        body = [r[:column] + r[column + 1 :] for r in body]
    else:
        for row, value in zip(body, values, strict=True):
            row[column] = value
    with target.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows([header, *body])
    return target


def _poison(matrix: DirectionMatrix, mask: Array, *, keys: bool) -> DirectionMatrix:
    """``matrix`` with every label of the ``mask`` rows changed and every feature garbage.

    ``keys=True`` also puts garbage into their ``timestamp``, ``label_available_ts`` and
    ``symbol``. That is for rows outside train and val: the masks stay as they are, so the values
    matter only to code that would read those rows (a statistic over every timestamp, say).
    """
    rng = np.random.default_rng(99)
    rows = np.flatnonzero(mask)
    labels = matrix.labels.copy()
    shift = rng.integers(1, 3, rows.size)
    labels[rows] = ((labels[rows].astype(np.int64) + 1 + shift) % 3 - 1).astype(np.int8)
    x = matrix.X.copy()
    x[rows] = rng.normal(0.0, 1000.0, size=(rows.size, x.shape[1])).astype(np.float32)
    table = matrix.keys.copy()
    table["label"] = labels
    if keys:
        for column in ("timestamp", "label_available_ts"):
            garbage = table[column].to_numpy().copy()
            garbage[rows] = rng.integers(0, 2**62, rows.size)
            table[column] = garbage
        symbols = table["symbol"].astype(object).to_numpy().copy()
        symbols[rows] = "POISON"
        table["symbol"] = symbols
    poisoned = DirectionMatrix(table, x, matrix.feature_names)
    assert (poisoned.labels[rows] != matrix.labels[rows]).all()
    assert not np.array_equal(poisoned.X[rows], matrix.X[rows])
    if keys:
        assert not np.array_equal(poisoned.timestamps[rows], matrix.timestamps[rows])
        assert not np.array_equal(poisoned.available_ts[rows], matrix.available_ts[rows])
        assert set(poisoned.keys["symbol"].iloc[rows]) == {"POISON"}
    return poisoned


def _assert_same(first: TrainResult, second: TrainResult) -> None:
    assert first.model_sha256 == second.model_sha256
    assert isinstance(first.model, LgbmDirection | LogRegDirection)
    assert isinstance(second.model, LgbmDirection | LogRegDirection)
    assert first.model.to_bytes() == second.model.to_bytes()
    assert first.metrics == second.metrics
    assert first.model.class_weights_ == second.model.class_weights_
    assert first.model.params_summary() == second.model.params_summary()
    assert (first.n_train, first.n_val) == (second.n_train, second.n_val)
    if isinstance(first.model, LogRegDirection) and isinstance(second.model, LogRegDirection):
        for a, b in zip(first.model.scaler_, second.model.scaler_, strict=True):
            assert np.array_equal(a, b)


def _grid(matrix: DirectionMatrix, split: SplitResult, stride: int) -> Array:
    """The train rows on the minute grid ``minute % stride == 0``, worked out by hand."""
    on_grid = (matrix.timestamps // MINUTE_MS) % stride == 0
    return np.asarray(split.parts["train"].mask & on_grid)


# ------------------------------------------------------------------ determinism


@pytest.mark.parametrize("kind", KINDS)
def test_two_independent_trainings_have_the_same_hash(
    kind: str, trained: dict[str, TrainResult], retrained: dict[str, TrainResult]
) -> None:
    assert retrained[kind].model is not trained[kind].model
    assert len(trained[kind].model_sha256) == 64
    _assert_same(retrained[kind], trained[kind])


@pytest.mark.parametrize(
    ("kind", "change"),
    [
        ("lightgbm", {"seed": 43}),
        ("lightgbm", {"learning_rate": 0.2}),
        ("lightgbm", {"num_leaves": 7}),
        ("lightgbm", "train_data"),
        ("logreg", {"C": 0.1}),
        ("logreg", {"seed": 43}),
        ("logreg", "train_data"),
    ],
)
def test_the_hash_changes_with_the_seed_the_parameters_or_the_train_data(
    kind: str,
    change: object,
    trained: dict[str, TrainResult],
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
) -> None:
    if isinstance(change, dict):
        matrix, spec = direction_matrix, _spec(kind, **change)
    else:
        matrix = _poison(direction_matrix, direction_split.parts["train"].mask, keys=False)
        spec = SPECS[kind]
    other = train_direction(matrix, direction_split, spec)
    assert other.model_sha256 != trained[kind].model_sha256


def test_with_row_and_column_sampling_the_seed_decides_the_trees(
    direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    sampling = {"bagging_fraction": 0.7, "bagging_freq": 1, "feature_fraction": 0.7}

    def train(seed: int) -> TrainResult:
        spec = _spec("lightgbm", seed=seed, **sampling)
        return train_direction(direction_matrix, direction_split, spec)

    first, again, other = train(42), train(42), train(43)
    assert first.model_sha256 == again.model_sha256  # the same seed: the same hash
    assert first.metrics["trees_sha256"] == again.metrics["trees_sha256"]
    assert (
        first.metrics["trees_sha256"] != other.metrics["trees_sha256"]
    )  # another seed: other trees
    assert first.model_sha256 != other.model_sha256


Lineage = tuple[dict[str, Any], dict[str, Any]]


@pytest.fixture(scope="module")
def lineage(feature_schema: dict[str, Any], label_definition: dict[str, Any]) -> Lineage:
    """The feature schema and the label definition an artifact is written with."""
    return feature_schema, label_definition


def _write(result: TrainResult, root: Path, lineage: Lineage, **overrides: Any) -> Path:
    fields: dict[str, Any] = {
        "feature_schema": lineage[0],
        "label_definition": lineage[1],
        "created_at": STAMP,
        "code_version": "test",
        "data_info": DATA_INFO,
        "metrics": result.metrics,
        **overrides,
    }
    return write_direction_artifact(root, result.model, **fields)


@pytest.mark.parametrize("kind", KINDS)
def test_artifacts_of_independent_trainings_with_one_created_at_are_byte_identical(
    kind: str,
    trained: dict[str, TrainResult],
    retrained: dict[str, TrainResult],
    lineage: Lineage,
    tmp_path: Path,
) -> None:
    first = _write(trained[kind], tmp_path / "a", lineage)
    second = _write(retrained[kind], tmp_path / "b", lineage)
    assert first.name == second.name
    assert sorted(p.name for p in first.iterdir()) == sorted(p.name for p in second.iterdir())
    for file in first.iterdir():
        assert file.read_bytes() == (second / file.name).read_bytes(), file.name
    day_later = STAMP + dt.timedelta(days=1)
    other = _write(trained[kind], tmp_path / "c", lineage, created_at=day_later)
    assert other.name != first.name  # the creation date is part of the version


# ------------------------------------------------------------------ no test access


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("which", ["test", "outside"])
def test_rows_outside_train_and_val_change_nothing(
    kind: str,
    which: str,
    trained: dict[str, TrainResult],
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
) -> None:
    parts = direction_split.parts
    mask = parts["test"].mask if which == "test" else ~(parts["train"].mask | parts["val"].mask)
    assert mask.sum() > 1000
    poisoned = _poison(direction_matrix, mask, keys=True)  # labels, features AND keys
    _assert_same(train_direction(poisoned, direction_split, SPECS[kind]), trained[kind])


@pytest.mark.parametrize("kind", KINDS)
def test_poisoned_val_rows_do_change_the_metrics_and_the_lgbm_model(
    kind: str,
    trained: dict[str, TrainResult],
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
) -> None:
    poisoned = _poison(direction_matrix, direction_split.parts["val"].mask, keys=False)
    other = train_direction(poisoned, direction_split, SPECS[kind])
    assert other.metrics["val"] != trained[kind].metrics["val"]  # the poison shows
    if kind == "lightgbm":  # val decides how many trees are kept
        assert other.model_sha256 != trained[kind].model_sha256
    else:  # val only scores a logistic regression
        assert other.model_sha256 == trained[kind].model_sha256


class _NoTest(Mapping[str, Any]):
    """Split parts that fail the moment anything touches the ``test`` entry."""

    def __init__(self, parts: Mapping[str, Any]) -> None:
        self._parts = dict(parts)

    def __getitem__(self, key: str) -> Any:
        if key == "test":
            msg = "the test part was read"
            raise AssertionError(msg)
        return self._parts[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._parts)

    def __len__(self) -> int:
        return len(self._parts)


@pytest.mark.parametrize("kind", KINDS)
def test_train_direction_never_reads_the_test_part(
    kind: str,
    trained: dict[str, TrainResult],
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
) -> None:
    parts = direction_split.parts
    train_and_val = {name: parts[name] for name in ("train", "val")}
    for guarded in (train_and_val, _NoTest(parts)):
        split = dataclasses.replace(direction_split, parts=guarded, folds=())
        _assert_same(train_direction(direction_matrix, split, SPECS[kind]), trained[kind])


@pytest.mark.parametrize("kind", KINDS)
def test_a_matrix_whose_rows_are_in_another_order_is_a_leak_not_a_silent_mix(
    kind: str, direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    order = np.random.default_rng(5).permutation(len(direction_matrix))
    shuffled = direction_matrix.take(order)  # the same rows, the same length, another order
    assert len(shuffled) == len(direction_matrix)
    with pytest.raises(LeakageError, match="outside the calendar of the split"):
        train_direction(shuffled, direction_split, SPECS[kind])
    poisoned = _poison(direction_matrix, direction_split.parts["val"].mask, keys=True)
    with pytest.raises(LeakageError, match="outside the calendar of the split"):
        train_direction(poisoned, direction_split, SPECS[kind])  # val keys are read, test keys not


MIN = 60_000
TRAIN_END, VAL_END, EMBARGO, MARGIN = 1_000 * MIN, 2_000 * MIN, 64 * MIN, 2 * MIN
TRAIN_OK = (900 * MIN, 990 * MIN)  # (timestamp, label_available_ts) of a row that fits train
VAL_OK = (1500 * MIN, 1600 * MIN)
INT64_MAX = 2**63 - 1
CALENDAR = {
    # name: (train row, val row, rows that break the calendar as (train, val); None: all fit)
    "train_label_known_at_the_limit": ((999 * MIN, 998 * MIN), VAL_OK, None),
    "train_starts_at_its_end": ((1000 * MIN, 900 * MIN), VAL_OK, (1, 0)),
    "train_label_known_a_minute_late": ((900 * MIN, 999 * MIN), VAL_OK, (1, 0)),
    "train_label_at_int64_max": ((900 * MIN, INT64_MAX), VAL_OK, (1, 0)),
    "val_at_the_end_of_the_embargo": (TRAIN_OK, (1064 * MIN, 1070 * MIN), None),
    "val_inside_the_embargo": (TRAIN_OK, (1063 * MIN, 1070 * MIN), (0, 1)),
    "val_in_the_train_period": (TRAIN_OK, (500 * MIN, 520 * MIN), (0, 1)),
    "val_starts_at_its_end": (TRAIN_OK, (2000 * MIN, 1990 * MIN), (0, 1)),
    "val_label_known_at_the_limit": (TRAIN_OK, (1500 * MIN, 1998 * MIN), None),
    "val_label_known_a_minute_late": (TRAIN_OK, (1500 * MIN, 1999 * MIN), (0, 1)),
    "val_label_at_int64_max": (TRAIN_OK, (1500 * MIN, INT64_MAX), (0, 1)),
}


@pytest.mark.parametrize("name", list(CALENDAR))
def test_each_calendar_rule_of_the_split_is_held_by_the_rows_under_the_masks(name: str) -> None:
    """Two rows, one under each mask; the split has an embargo and a purge margin of its own."""
    train, val, broken = CALENDAR[name]
    keys = pd.DataFrame(
        {
            "symbol": ["A", "A"],
            "timestamp": [train[0], val[0]],
            "label": np.array([-1, 1], dtype=np.int8),
            "label_available_ts": [train[1], val[1]],
        }
    )
    matrix = DirectionMatrix(keys, np.zeros((2, 2), dtype=np.float32), ("a", "b"))
    masks = {
        "train": Selection(np.array([True, False]), 0, 0),
        "val": Selection(np.array([False, True]), 0, 0),
    }
    cut = Boundaries("dates", 0, VAL_END + MIN, TRAIN_END, VAL_END)
    split = SplitResult(cut, masks, (), "day", EMBARGO, MARGIN, 14)
    spec = ModelSpec(kind="logreg", params={"seed": 1})
    if broken is not None:
        counts = f"{broken[0]} train and {broken[1]} val rows"
        with pytest.raises(LeakageError, match=f"{counts} of the matrix lie outside the calendar"):
            train_direction(matrix, split, spec)
    else:  # the calendar passes; the two-row "data" then lacks classes, which is another error
        with pytest.raises(DataValidationError, match="classes without any example"):
            train_direction(matrix, split, spec)


@pytest.mark.parametrize("mode", ["shuffle", "flip", "noise", "absent"])
def test_signal_barrier_poison_changes_nothing_in_the_model_layer(
    mode: str, reference: Reference, build_chain: Callable[..., Any], tmp_path: Path
) -> None:
    """The whole chain once from the raw minutes and once from minutes with a poisoned barrier."""
    matrix, split, results = reference
    poisoned_csv = _poisoned_csv(tmp_path / "poisoned.csv", mode)
    assert poisoned_csv.read_bytes() != SAMPLE.read_bytes()
    poisoned, poisoned_split = build_chain(poisoned_csv, tmp_path / "chain")
    assert poisoned.X.tobytes() == matrix.X.tobytes()
    pd.testing.assert_frame_equal(poisoned.keys, matrix.keys)
    for part in ("train", "val", "test"):
        assert np.array_equal(poisoned_split.parts[part].mask, split.parts[part].mask)
    for kind in KINDS:
        _assert_same(train_direction(poisoned, poisoned_split, SPECS[kind]), results[kind])


# ------------------------------------------------------------------ stride and class weights


@pytest.mark.parametrize("kind", KINDS)
def test_class_weights_come_from_the_train_labels_after_the_stride(
    kind: str,
    trained: dict[str, TrainResult],
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
) -> None:
    result = trained[kind]
    kept = _grid(direction_matrix, direction_split, 3)
    counts = {c: int((direction_matrix.labels[kept] == c).sum()) for c in (-1, 0, 1)}
    n = sum(counts.values())
    expected = {c: n / (3 * k) for c, k in counts.items()}
    assert result.model.class_weights_ == expected
    train = _section(result, "train")
    assert train["class_counts"] == {str(c): k for c, k in counts.items()}
    assert train["class_weights"] == {str(c): w for c, w in expected.items()}
    assert train["n_after_stride"] == n == result.n_train
    all_train = direction_split.parts["train"].mask
    assert train["n_before_stride"] == int(all_train.sum()) > n
    # the weights of the unstrided train part differ, so it is the stride that decides them
    assert balanced_class_weights(direction_matrix.labels[all_train]) != expected


@pytest.mark.parametrize("kind", KINDS)
def test_val_is_never_strided(
    kind: str, direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    n_val = int(direction_split.parts["val"].mask.sum())
    full = train_direction(direction_matrix, direction_split, SPECS[kind], train_stride=1)
    thin = train_direction(direction_matrix, direction_split, SPECS[kind], train_stride=5)
    assert full.n_val == thin.n_val == n_val
    assert _section(full, "val")["n"] == _section(thin, "val")["n"] == n_val
    assert full.n_train == int(direction_split.parts["train"].mask.sum())
    assert thin.n_train == int(_grid(direction_matrix, direction_split, 5).sum()) < full.n_train
    assert (full.metrics["train_stride"], thin.metrics["train_stride"]) == (1, 5)


def test_the_spec_stride_is_the_default_and_the_argument_overrides_it(
    direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    spec = SPECS["logreg"]
    default = train_direction(direction_matrix, direction_split, spec)
    assert default.metrics["train_stride"] == 3
    assert default.n_train == int(_grid(direction_matrix, direction_split, 3).sum())
    same = train_direction(direction_matrix, direction_split, spec, train_stride=3)
    assert same.model_sha256 == default.model_sha256
    plain = train_direction(
        direction_matrix, direction_split, spec.model_copy(update={"train_stride": 1})
    )
    assert plain.metrics["train_stride"] == 1
    assert plain.n_train > default.n_train


@pytest.mark.parametrize("stride", [0, -2])
def test_a_stride_below_one_is_an_error(
    stride: int, direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    with pytest.raises(ValueError, match="stride"):
        train_direction(direction_matrix, direction_split, SPECS["logreg"], train_stride=stride)
    with pytest.raises(ValidationError):
        ModelSpec(kind="logreg", train_stride=stride)


def test_a_stride_that_removes_every_example_is_refused(
    direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    with pytest.raises(DataValidationError, match="classes without any example"):
        train_direction(direction_matrix, direction_split, SPECS["logreg"], train_stride=10**9)


# ------------------------------------------------------------------ the result


@pytest.mark.parametrize("kind", KINDS)
def test_the_result_describes_the_fit(
    kind: str,
    trained: dict[str, TrainResult],
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
) -> None:
    result = trained[kind]
    assert isinstance(result.model, LgbmDirection if kind == "lightgbm" else LogRegDirection)
    assert result.model_sha256 == result.model.model_sha256()
    assert json.loads(json.dumps(result.metrics)) == result.metrics
    assert set(result.metrics) == {
        "val",
        "train",
        "best_iteration",
        "trees_sha256",
        "train_stride",
    }
    rows = direction_split.parts["val"].mask
    proba = result.model.predict_proba(direction_matrix.X[rows])
    y = direction_matrix.labels[rows]
    exact = proba.astype(np.float64)
    exact /= exact.sum(axis=1, keepdims=True)
    predicted = np.array([-1, 0, 1])[proba.argmax(axis=1)]
    val = _section(result, "val")
    assert val["n"] == int(rows.sum()) == result.n_val
    assert val["used_for_early_stopping"] is (kind == "lightgbm")  # val chose the trees: optimistic
    assert val["log_loss"] == pytest.approx(log_loss(y, exact, labels=[-1, 0, 1]), rel=1e-12)
    macro_f1 = f1_score(y, predicted, labels=[-1, 0, 1], average="macro", zero_division=0)
    assert val["macro_f1"] == pytest.approx(macro_f1, rel=1e-12)
    if isinstance(result.model, LgbmDirection):
        assert result.metrics["best_iteration"] == result.model.best_iteration_
        assert 1 <= result.model.best_iteration_ < N_TREES
        assert result.metrics["trees_sha256"] == result.model.trees_sha256()
        assert result.model.params_summary()["trees_sha256"] == result.metrics["trees_sha256"]
    else:
        assert result.metrics["best_iteration"] is None
        assert result.metrics["trees_sha256"] is None


def test_the_parts_and_the_kind_are_checked(
    direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    n = len(direction_matrix)
    parts = direction_split.parts

    def with_val(selection: Selection) -> SplitResult:
        return dataclasses.replace(direction_split, parts={**parts, "val": selection})

    spec = SPECS["logreg"]
    unknown = spec.model_copy(update={"kind": "svm"})
    with pytest.raises(ConfigError, match="unknown model kind 'svm'"):
        train_direction(direction_matrix, direction_split, unknown)
    with pytest.raises(DataValidationError, match="must cover"):
        train_direction(direction_matrix, with_val(Selection(np.ones(n - 1, bool), 0, 0)), spec)
    with pytest.raises(LeakageError, match="overlap"):
        train_direction(direction_matrix, with_val(parts["train"]), spec)
    with pytest.raises(DataValidationError, match="must both hold examples"):
        train_direction(direction_matrix, with_val(Selection(np.zeros(n, bool), 0, 0)), spec)


def test_the_real_config_describes_a_model_this_code_can_build() -> None:
    config = load_config(ROOT / "configs" / "models" / "direction_1m.yaml", TaskConfig)
    assert config.model.train_stride == 3
    assert config.model.params["early_stopping_rounds"] == 50
    summary = LgbmDirection(config.model.params, ("a", "b")).params_summary()
    assert (summary["n_estimators"], summary["early_stopping_rounds"]) == (2000, 50)
    assert ModelSpec(kind="lightgbm").train_stride == 1


# ------------------------------------------------------------------ the artifact


@pytest.mark.parametrize("kind", KINDS)
def test_the_artifact_describes_the_model_and_its_lineage(
    kind: str,
    trained: dict[str, TrainResult],
    lineage: Lineage,
    tmp_path: Path,
) -> None:
    result, (feature_schema, label_definition) = trained[kind], lineage
    path = _write(result, tmp_path, lineage)
    manifest = verify_artifact(path)
    assert path.parent == tmp_path / "direction_state" / "1m"
    assert manifest.version.startswith("ds-1m-20261209-")
    assert manifest.model_format == ("lightgbm-text" if kind == "lightgbm" else "logreg-json")
    assert manifest.model_name == ("lgbm-direction" if kind == "lightgbm" else "logreg-direction")
    assert manifest.params == result.model.params_summary()
    model_file = "model.lgb.txt" if kind == "lightgbm" else "model.logreg.json"
    assert manifest.files[model_file] == result.model_sha256  # the hash TrainResult reports
    assert manifest.params.get("trees_sha256") == result.metrics["trees_sha256"]  # None: logreg
    assert manifest.classes == {"-1": "SELL_HOLD", "0": "NEUTRAL", "1": "BUY_HOLD"}
    assert manifest.output_mapping == {n: n for n in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD")}
    assert manifest.training_env.lightgbm == (lgb.__version__ if kind == "lightgbm" else None)
    assert manifest.calibration == {"method": "identity"}
    assert manifest.postprocess == {"smoothing": "none", "k": 1, "tau_conf": 0.0, "n_confirm": 1}
    assert manifest.metrics_summary == result.metrics
    assert (manifest.created_at, manifest.code_version) == (STAMP, "test")
    assert manifest.data.derived_manifest_ids == ["features-1m"]
    assert manifest.feature_schema.version == feature_schema["version"]
    assert manifest.feature_schema.hash == canonical_json_sha256(feature_schema)
    assert manifest.label_definition.version == label_definition["label_version"]
    assert manifest.label_definition.hash == canonical_json_sha256(label_definition)
    assert json.loads((path / "metrics.json").read_text()) == result.metrics


def test_the_artifact_takes_the_given_calibration_postprocess_name_and_data_info(
    trained: dict[str, TrainResult],
    lineage: Lineage,
    tmp_path: Path,
) -> None:
    calibration = {"method": "temperature", "temperature": 1.5}
    postprocess = {"smoothing": "ema", "k": 5, "tau_conf": 0.4, "n_confirm": 2}
    info = DataInfo(
        dataset_manifest_sha256="ab" * 32,
        derived_manifest_ids=["clean-v1"],
        periods=Periods(train=Period(start=STAMP, end=STAMP + dt.timedelta(days=1))),
    )
    path = _write(
        trained["logreg"],
        tmp_path,
        lineage,
        calibration=calibration,
        postprocess=postprocess,
        model_name="my-logreg",
        data_info=info,
        code_version=None,
    )
    manifest = verify_artifact(path)
    assert (manifest.calibration, manifest.postprocess) == (calibration, postprocess)
    assert json.loads((path / "calibrator.json").read_text()) == calibration
    assert json.loads((path / "postprocess.json").read_text()) == postprocess
    assert manifest.model_name == "my-logreg"
    assert manifest.data == info
    assert manifest.code_version == "unknown" or len(manifest.code_version) == 40  # a git sha


def test_the_export_refuses_what_it_cannot_write_faithfully(
    trained: dict[str, TrainResult],
    lineage: Lineage,
    tmp_path: Path,
) -> None:
    result, (feature_schema, label_definition) = trained["logreg"], lineage
    nan = {"loss": float("nan")}
    with pytest.raises(ArtifactError, match=r"metrics\.json is not JSON-serialisable"):
        _write(result, tmp_path / "a", lineage, metrics=nan)
    with pytest.raises(ArtifactError, match=r"calibrator\.json: unknown method"):
        _write(result, tmp_path / "b", lineage, calibration={"x": object()})  # S3.3b: strict
    unversioned = {k: v for k, v in feature_schema.items() if k != "version"}
    with pytest.raises(ArtifactError, match=r"feature-schema\.json needs a non-empty string"):
        _write(result, tmp_path / "c", (unversioned, label_definition))
    with pytest.raises(ArtifactError, match=r"label-definition\.json needs a non-empty string"):
        _write(result, tmp_path / "d", (feature_schema, {"params": {}}))
    names = tuple(f["name"] for f in feature_schema["features"])
    unfitted = LogRegDirection(SPECS["logreg"].params, names)
    with pytest.raises(RuntimeError, match="not fitted"):
        write_direction_artifact(
            tmp_path / "e",
            unfitted,
            feature_schema=feature_schema,
            label_definition=label_definition,
            created_at=STAMP,
            data_info=DATA_INFO,
            metrics={},
        )
    assert not list(tmp_path.glob("*/direction_state"))  # nothing was written


def test_the_export_refuses_a_model_trained_on_other_features_than_the_schema_lists(
    trained: dict[str, TrainResult], lineage: Lineage, tmp_path: Path
) -> None:
    schema, definition = lineage
    names = list(trained["logreg"].model.feature_names_)
    swapped = {
        **schema,
        "features": [schema["features"][1], schema["features"][0], *schema["features"][2:]],
    }
    renamed = {
        **schema,
        "features": [{**schema["features"][0], "name": "other"}, *schema["features"][1:]],
    }
    shorter = {**schema, "features": schema["features"][:-1]}
    for broken in (swapped, renamed, shorter):
        with pytest.raises(DataValidationError, match="feature names differ"):
            _write(trained["logreg"], tmp_path / "bad", (broken, definition))
    assert not (tmp_path / "bad").exists()  # nothing was written
    placeholder = {"version": "p-0", "features": []}  # not a full schema: not checked
    written = _write(trained["logreg"], tmp_path / "placeholder", (placeholder, definition))
    assert verify_artifact(written).feature_schema.version == "p-0"
    assert names == [f["name"] for f in schema["features"]]  # the real schema does match
