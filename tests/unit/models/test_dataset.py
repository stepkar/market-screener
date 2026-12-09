"""Direction matrix: join of examples and features, stride grid, class weights (S3.3a)."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import FORBIDDEN_MODEL_INPUTS
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.data.splits import EXAMPLE_COLUMNS
from ms_trend.features.store import features_dir, read_features
from ms_trend.features.window import feature_names
from ms_trend.models import dataset
from ms_trend.models.dataset import (
    CLASSES,
    DirectionMatrix,
    balanced_class_weights,
    check_feature_names,
    check_features,
    check_labels,
    check_sample_weight,
    class_counts,
    class_index,
    load_feature_matrix,
    row_weights,
    stride_mask,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from ms_trend.core.config import FeatureSetConfig

SYMBOL = "BTCUSDT"


def _same_keys(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    return list(left.columns) == list(right.columns) and all(
        np.array_equal(left[c].astype(str).to_numpy(), right[c].astype(str).to_numpy())
        for c in left.columns
    )


# ------------------------------------------------------------------ the join


def test_rows_follow_the_examples_and_carry_the_stored_features(
    direction_matrix: DirectionMatrix,
    example_frame: pd.DataFrame,
    features_root: Path,
    feature_config: FeatureSetConfig,
) -> None:
    names = feature_names(feature_config)
    assert direction_matrix.feature_names == names
    assert direction_matrix.X.dtype == np.float32
    assert direction_matrix.X.flags.c_contiguous
    assert len(direction_matrix) == len(example_frame) == direction_matrix.X.shape[0]
    assert list(direction_matrix.keys.columns) == list(EXAMPLE_COLUMNS)
    assert _same_keys(direction_matrix.keys, example_frame.reset_index(drop=True))
    directory = features_dir(features_root, feature_config)
    symbols = example_frame["symbol"].astype(str).to_numpy()
    assert len(set(symbols)) == 3
    for symbol in sorted(set(symbols)):
        rows = np.flatnonzero(symbols == symbol)
        stored = read_features(directory / f"{symbol}.parquet")
        stamps = stored["timestamp"].dt.as_unit("ms").astype("int64").to_numpy()
        at = np.searchsorted(stamps, direction_matrix.timestamps[rows])
        assert np.array_equal(stamps[at], direction_matrix.timestamps[rows])
        assert np.array_equal(direction_matrix.X[rows], stored[list(names)].to_numpy()[at])


def test_the_result_has_the_order_of_the_examples(
    direction_matrix: DirectionMatrix,
    example_frame: pd.DataFrame,
    features_root: Path,
    feature_config: FeatureSetConfig,
) -> None:
    order = np.random.default_rng(3).permutation(len(example_frame))
    shuffled = example_frame.iloc[order].reset_index(drop=True)
    matrix = load_feature_matrix(features_root, shuffled, feature_config)
    assert _same_keys(matrix.keys, shuffled)
    assert np.array_equal(matrix.X, direction_matrix.X[order])


def test_x_does_not_depend_on_the_labels(
    direction_matrix: DirectionMatrix,
    example_frame: pd.DataFrame,
    features_root: Path,
    feature_config: FeatureSetConfig,
) -> None:
    other = example_frame.copy()
    shift = np.random.default_rng(5).integers(1, 3, size=len(other))
    other["label"] = ((other["label"].to_numpy().astype(np.int64) + 1 + shift) % 3 - 1).astype(
        np.int8
    )
    other["label_available_ts"] = other["label_available_ts"] + 12_345
    matrix = load_feature_matrix(features_root, other, feature_config)
    assert (matrix.labels != direction_matrix.labels).all()  # every label really changed
    assert np.array_equal(matrix.labels, other["label"].to_numpy())
    assert np.array_equal(matrix.X, direction_matrix.X)


def test_signal_barrier_and_rating_are_not_in_the_matrix(
    direction_matrix: DirectionMatrix,
) -> None:
    assert not FORBIDDEN_MODEL_INPUTS & set(direction_matrix.feature_names)
    assert not FORBIDDEN_MODEL_INPUTS & set(direction_matrix.keys.columns)
    assert not any(
        word in name
        for name in direction_matrix.feature_names
        for word in (*FORBIDDEN_MODEL_INPUTS, "label", "outlier")
    )


def test_a_feature_named_like_a_forbidden_input_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    example_frame: pd.DataFrame,
    features_root: Path,
    feature_config: FeatureSetConfig,
) -> None:
    monkeypatch.setattr(dataset, "feature_names", lambda _config: ("ret_z_1", "signal_barrier"))
    with pytest.raises(DataValidationError, match="forbidden"):
        load_feature_matrix(features_root, example_frame, feature_config)


def test_only_the_key_and_feature_columns_are_read(
    monkeypatch: pytest.MonkeyPatch,
    example_frame: pd.DataFrame,
    features_root: Path,
    feature_config: FeatureSetConfig,
) -> None:
    requested: list[object] = []
    real = pd.read_parquet

    def spy(path: Any, *args: Any, **kwargs: Any) -> pd.DataFrame:
        requested.append(kwargs.get("columns"))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    matrix = load_feature_matrix(features_root, example_frame, feature_config)
    assert matrix.X.dtype == np.float32
    assert requested == [["symbol", "timestamp", *matrix.feature_names]] * 3


# ------------------------------------------------------------------ loud failures


def _bad_value(frame: pd.DataFrame, row: int, name: str, value: float) -> pd.DataFrame:
    frame.loc[frame.index[row], name] = value
    return frame


def _swap_rows(frame: pd.DataFrame, row: int) -> pd.DataFrame:
    order = np.arange(len(frame))
    order[[row, row + 1]] = order[[row + 1, row]]
    return frame.iloc[order].reset_index(drop=True)


def _duplicate_row(frame: pd.DataFrame, row: int) -> pd.DataFrame:
    return pd.concat([frame.iloc[: row + 1], frame.iloc[[row]], frame.iloc[row + 1 :]])


def _drop_row(frame: pd.DataFrame, row: int) -> pd.DataFrame:
    return pd.concat([frame.iloc[:row], frame.iloc[row + 1 :]], ignore_index=True)


# mode -> (how the feature file of one symbol is broken, the error it must give); ``row`` is the
# file row of an example, ``names`` the feature names
BROKEN: dict[str, tuple[Callable[[pd.DataFrame, int, tuple[str, ...]], pd.DataFrame], str]] = {
    "missing_row": (lambda f, r, _n: _drop_row(f, r), "1 examples have no feature row"),
    "duplicate_row": (lambda f, r, _n: _duplicate_row(f, r), "not strictly increasing"),
    "unordered": (lambda f, r, _n: _swap_rows(f, r), "not strictly increasing"),
    "nan": (lambda f, r, n: _bad_value(f, r, n[4], np.nan), "non-finite feature values"),
    "inf": (lambda f, r, n: _bad_value(f, r, n[4], np.inf), "non-finite feature values"),
    "renamed_column": (
        lambda f, _r, n: f.rename(columns={n[3]: "renamed"}),
        "cannot read the keys and feature columns",
    ),
    "float64_column": (lambda f, _r, n: f.astype({n[2]: "float64"}), "must be float32"),
    "other_symbol": (lambda f, _r, _n: f.assign(symbol="ETHUSDT"), "do not all belong"),
    "int_timestamps": (
        lambda f, _r, _n: f.assign(timestamp=f["timestamp"].dt.as_unit("ms").astype("int64")),
        "must be datetime64",
    ),
    "empty_file": (lambda f, _r, _n: f.iloc[:0], "empty feature file"),
}


@pytest.mark.parametrize("mode", list(BROKEN))
def test_a_broken_feature_file_is_a_loud_error(
    mode: str,
    example_frame: pd.DataFrame,
    features_root: Path,
    feature_config: FeatureSetConfig,
    tmp_path: Path,
) -> None:
    root = tmp_path / "features"
    shutil.copytree(features_root, root)
    path = features_dir(root, feature_config) / f"{SYMBOL}.parquet"
    frame = pd.read_parquet(path)
    first = int(example_frame.loc[example_frame["symbol"] == SYMBOL, "timestamp"].iloc[0])
    row = int(np.flatnonzero(frame["timestamp"].dt.as_unit("ms").astype("int64") == first)[0])
    tamper, match = BROKEN[mode]
    tamper(frame, row, feature_names(feature_config)).to_parquet(
        path, engine="pyarrow", index=False
    )
    with pytest.raises(DataValidationError, match=match):
        load_feature_matrix(root, example_frame, feature_config)


def test_a_missing_feature_file_or_directory_is_a_loud_error(
    example_frame: pd.DataFrame,
    features_root: Path,
    feature_config: FeatureSetConfig,
    tmp_path: Path,
) -> None:
    with pytest.raises(DataValidationError, match="feature directory not found"):
        load_feature_matrix(tmp_path / "nowhere", example_frame, feature_config)
    root = tmp_path / "features"
    shutil.copytree(features_root, root)
    (features_dir(root, feature_config) / f"{SYMBOL}.parquet").unlink()
    with pytest.raises(DataValidationError, match=f"no feature file for {SYMBOL}"):
        load_feature_matrix(root, example_frame, feature_config)


@pytest.mark.parametrize(
    ("mode", "match"),
    [
        ("duplicate", "duplicate example timestamps"),
        ("missing_column", "lack columns"),
        ("float_labels", "must be integer"),
        ("foreign_label", "labels must be in"),
        ("missing_symbol", "missing symbol"),
        ("missing_timestamp", "without missing values"),
        ("empty", "no examples"),
    ],
)
def test_a_bad_example_table_is_a_loud_error(
    mode: str,
    match: str,
    example_frame: pd.DataFrame,
    features_root: Path,
    feature_config: FeatureSetConfig,
) -> None:
    table = example_frame.copy()
    if mode == "duplicate":
        table = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    elif mode == "missing_column":
        table = table.drop(columns=["label_available_ts"])
    elif mode == "float_labels":
        table["label"] = table["label"].astype("float64")
    elif mode == "foreign_label":
        table.loc[table.index[0], "label"] = 2
    elif mode == "missing_symbol":
        table["symbol"] = table["symbol"].astype(object)
        table.loc[table.index[0], "symbol"] = None
    elif mode == "missing_timestamp":
        table["timestamp"] = table["timestamp"].astype("Int64")
        table.loc[table.index[0], "timestamp"] = pd.NA
    else:
        table = table.iloc[:0]
    with pytest.raises(DataValidationError, match=match):
        load_feature_matrix(features_root, table, feature_config)


def test_the_matrix_validates_itself(direction_matrix: DirectionMatrix) -> None:
    keys, x, names = direction_matrix.keys, direction_matrix.X, direction_matrix.feature_names
    assert len(DirectionMatrix(keys, x, names)) == len(keys)
    with pytest.raises(DataValidationError, match="C-contiguous float32"):
        DirectionMatrix(keys, x.astype(np.float64), names)
    with pytest.raises(DataValidationError, match="C-contiguous float32"):
        DirectionMatrix(keys, np.asfortranarray(x), names)
    with pytest.raises(DataValidationError, match="shape"):
        DirectionMatrix(keys, x[:-1], names)
    with pytest.raises(DataValidationError, match="shape"):
        DirectionMatrix(keys, x, names[:-1])
    with pytest.raises(DataValidationError, match="lack columns"):
        DirectionMatrix(keys.drop(columns=["label"]), x, names)


def test_take_copies_the_chosen_rows(direction_matrix: DirectionMatrix) -> None:
    rows = np.array([9, 2, 5], dtype=np.intp)
    part = direction_matrix.take(rows)
    assert np.array_equal(part.X, direction_matrix.X[rows])
    assert part.keys.index.tolist() == [0, 1, 2]
    assert np.array_equal(part.timestamps, direction_matrix.timestamps[rows])
    assert part.feature_names == direction_matrix.feature_names
    assert not np.shares_memory(part.X, direction_matrix.X)


# ------------------------------------------------------------------ the stride grid


def test_the_stride_grid_is_absolute_minutes() -> None:
    minutes = np.arange(-6, 20, dtype=np.int64)
    kept = minutes[stride_mask(minutes * MINUTE_MS, 3)]
    assert kept.tolist() == [-6, -3, 0, 3, 6, 9, 12, 15, 18]
    assert (
        stride_mask(minutes * MINUTE_MS + 59_999, 3).tolist()
        == stride_mask(minutes * MINUTE_MS, 3).tolist()
    )  # the seconds of a minute do not move it


def test_symbols_with_different_starts_share_one_grid() -> None:
    early = np.arange(7, 40, dtype=np.int64) * MINUTE_MS  # starts at minute 7
    late = np.arange(11, 40, dtype=np.int64) * MINUTE_MS  # starts at minute 11
    kept_early = early[stride_mask(early, 3)] // MINUTE_MS
    kept_late = late[stride_mask(late, 3)] // MINUTE_MS
    assert kept_early.tolist() == list(range(9, 40, 3))  # not 7, 10, 13 ...
    assert kept_late.tolist() == list(range(12, 40, 3))  # not 11, 14, 17 ...
    common = set(range(11, 40))
    assert {m for m in kept_early if m in common} == {m for m in kept_late if m in common}


def test_stride_one_keeps_everything_and_bad_strides_are_errors() -> None:
    stamps = np.arange(0, 10, dtype=np.int64) * MINUTE_MS
    assert stride_mask(stamps, 1).all()
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="stride"):
            stride_mask(stamps, bad)
    with pytest.raises(ValueError, match="integer epoch milliseconds"):
        stride_mask(stamps.astype(np.float64), 3)


# ------------------------------------------------------------------ class weights


def test_balanced_class_weights_by_hand() -> None:
    y = np.array([-1] * 2 + [0] * 6 + [1] * 4, dtype=np.int8)
    weights = balanced_class_weights(y)
    assert weights == {-1: 12 / (3 * 2), 0: 12 / (3 * 6), 1: 12 / (3 * 4)}
    assert weights[-1] == 2.0
    assert weights[1] == 1.0
    assert sum(weights[c] * n for c, n in class_counts(y).items()) == pytest.approx(12.0)
    assert balanced_class_weights(np.array([0, 1, 1, 1], dtype=np.int8), (0, 1)) == {
        0: 4 / (2 * 1),
        1: 4 / (2 * 3),
    }


def test_balanced_class_weights_refuse_a_missing_class_and_foreign_labels() -> None:
    with pytest.raises(DataValidationError, match=r"classes without any example: \[-1\]"):
        balanced_class_weights(np.array([0, 1, 1], dtype=np.int8))
    with pytest.raises(DataValidationError, match="classes without any example"):
        balanced_class_weights(np.array([], dtype=np.int8))
    with pytest.raises(DataValidationError, match="labels must be in"):
        balanced_class_weights(np.array([-1, 0, 1, 2], dtype=np.int8))
    with pytest.raises(DataValidationError, match="labels must be in"):
        class_counts(np.array([5], dtype=np.int8))


def test_row_weights_and_class_index() -> None:
    y = np.array([-1, 0, 1, 1], dtype=np.int8)
    weights = {-1: 2.0, 0: 0.5, 1: 1.0}
    assert class_index(y).tolist() == [0, 1, 2, 2]
    assert row_weights(y, weights).tolist() == [2.0, 0.5, 1.0, 1.0]
    assert row_weights(y, weights, np.array([1.0, 2.0, 3.0, 4.0])).tolist() == [2.0, 1.0, 3.0, 4.0]


# ------------------------------------------------------------------ input checks


@pytest.mark.parametrize("error", [ValueError, DataValidationError])
def test_check_features(error: type[Exception]) -> None:
    good = np.zeros((3, 2), dtype=np.float32)
    assert check_features(good, 2, name="X", error=error) is good
    bad = {
        "float32": good.astype(np.float64),
        "shape": good[:, :1],
        "shape ": good.ravel(),
        "NaN or infinity": np.array([[np.nan, 0.0], [0.0, 0.0]], dtype=np.float32),
        "NaN or infinity ": np.array([[np.inf, 0.0]], dtype=np.float32),
    }
    for match, array in bad.items():
        with pytest.raises(error, match=match.strip()):
            check_features(array, 2, name="X", error=error)


def test_check_labels_and_sample_weight_and_names() -> None:
    assert check_labels([-1, 0, 1], 3).dtype == np.int8
    for bad in (np.zeros((3, 1), dtype=np.int8), np.zeros(2, dtype=np.int8), np.zeros(3)):
        with pytest.raises(DataValidationError, match="integer labels"):
            check_labels(bad, 3)
    with pytest.raises(DataValidationError, match="labels must be in"):
        check_labels(np.array([0, 0, 3]), 3)
    assert check_sample_weight(None, 3) is None
    assert check_sample_weight([1, 2, 3], 3) is not None
    for weight in ([1.0, 2.0], [1.0, -1.0, 1.0], [1.0, np.nan, 1.0]):
        with pytest.raises(DataValidationError, match="sample_weight"):
            check_sample_weight(weight, 3)
    assert check_feature_names(["a", "b_1", "c.2-x"]) == ("a", "b_1", "c.2-x")
    for names in ([], ["a", "a"], ["a b"], [""], ["a\n"], [3], ["a=1"]):
        with pytest.raises(DataValidationError, match="feature names"):
            check_feature_names(names)  # type: ignore[arg-type]
    assert CLASSES == (-1, 0, 1)
