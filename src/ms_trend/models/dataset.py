"""Direction training matrix: S2.3 examples joined with the S2.2 feature matrix.

``DirectionMatrix`` holds the example rows (``symbol``, ``timestamp`` ms, ``label``,
``label_available_ts``) and their float32 features in the same order. Features come from
``<features_root>/1m/<version>/<SYMBOL>.parquet`` and are joined by ``(symbol, timestamp)``. The
label is never an input of that join: ``X`` is a function of the feature files and of the keys
only. Nothing is repaired silently: an example without a feature row, a duplicated key, a
non-finite or non-float32 value, a missing column or a feature named like a forbidden input is a
``DataValidationError``.

``stride_mask`` thins the TRAIN part on one absolute minute grid shared by all symbols (it is
applied to train only, never to val or test); ``balanced_class_weights`` weighs the classes of the
labels it is given (the train labels after the stride).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd

from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import FORBIDDEN_MODEL_INPUTS, DirectionState
from ms_trend.data.clean import symbol_filename
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.data.splits import EXAMPLE_COLUMNS
from ms_trend.features.store import features_dir
from ms_trend.features.window import feature_names

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import numpy.typing as npt

    from ms_trend.core.config import FeatureSetConfig

CLASSES: Final[tuple[int, ...]] = tuple(int(c) for c in sorted(DirectionState))
"""Label codes of the direction task, ascending: the column order of every ``predict_proba``."""

_FILE_KEYS: Final = ("symbol", "timestamp")
_MATRIX_NDIM: Final = 2
_NAME_RE: Final = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


@dataclass(frozen=True, eq=False)
class DirectionMatrix:
    """Example rows and their features, one order. ``X`` is ``(n, F)`` float32, C-contiguous."""

    keys: pd.DataFrame
    X: npt.NDArray[np.float32]
    feature_names: tuple[str, ...]

    def __post_init__(self) -> None:
        missing = [c for c in EXAMPLE_COLUMNS if c not in self.keys.columns]
        if missing:
            msg = f"keys lack columns {missing}"
            raise DataValidationError(msg)
        if self.X.dtype != np.float32 or not self.X.flags.c_contiguous:
            msg = "X must be a C-contiguous float32 array"
            raise DataValidationError(msg)
        if self.X.shape != (len(self.keys), len(self.feature_names)):
            msg = (
                f"X has shape {self.X.shape}, expected "
                f"({len(self.keys)}, {len(self.feature_names)})"
            )
            raise DataValidationError(msg)

    def __len__(self) -> int:
        return len(self.keys)

    @property
    def timestamps(self) -> npt.NDArray[np.int64]:
        """Window end timestamps, epoch ms."""
        return np.asarray(self.keys["timestamp"].to_numpy(), dtype=np.int64)

    @property
    def available_ts(self) -> npt.NDArray[np.int64]:
        """When each row's label becomes known (``label_available_ts``), epoch ms."""
        return np.asarray(self.keys["label_available_ts"].to_numpy(), dtype=np.int64)

    @property
    def labels(self) -> npt.NDArray[np.int8]:
        """Direction labels ``-1/0/1``."""
        return np.asarray(self.keys["label"].to_numpy(), dtype=np.int8)

    def take(self, rows: npt.NDArray[np.intp]) -> DirectionMatrix:
        """Copy of the rows at the positions ``rows`` (in that order); the source is untouched."""
        return DirectionMatrix(
            keys=self.keys.iloc[rows].reset_index(drop=True),
            X=np.ascontiguousarray(self.X[rows]),
            feature_names=self.feature_names,
        )


def _int64_column(examples: pd.DataFrame, name: str) -> npt.NDArray[np.int64]:
    column = examples[name]
    if not pd.api.types.is_integer_dtype(column) or column.isna().any():
        msg = f"examples column {name!r} must be integer without missing values"
        raise DataValidationError(msg)
    return np.asarray(column.to_numpy(dtype=np.int64))


def _example_keys(examples: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in EXAMPLE_COLUMNS if c not in examples.columns]
    if missing:
        msg = f"examples lack columns {missing}"
        raise DataValidationError(msg)
    if examples.empty:
        msg = "no examples to join with the feature matrix"
        raise DataValidationError(msg)
    if examples["symbol"].isna().any():
        msg = "examples hold a missing symbol"
        raise DataValidationError(msg)
    labels = _int64_column(examples, "label")
    if not np.isin(labels, CLASSES).all():
        msg = f"example labels must be in {CLASSES}"
        raise DataValidationError(msg)
    return pd.DataFrame(
        {
            "symbol": examples["symbol"].reset_index(drop=True),
            "timestamp": _int64_column(examples, "timestamp"),
            "label": labels.astype(np.int8),
            "label_available_ts": _int64_column(examples, "label_available_ts"),
        },
        columns=list(EXAMPLE_COLUMNS),
    )


def _symbol_rows(
    directory: Path, symbol: str, wanted: npt.NDArray[np.int64], names: tuple[str, ...]
) -> npt.NDArray[np.float32]:
    """Feature rows of ``symbol`` at the timestamps ``wanted``, in that order."""
    if np.unique(wanted).size != wanted.size:
        msg = f"{symbol}: duplicate example timestamps"
        raise DataValidationError(msg)
    path = directory / symbol_filename(symbol)
    if not path.is_file():
        msg = f"no feature file for {symbol}: {path}"
        raise DataValidationError(msg)
    try:
        frame = pd.read_parquet(path, columns=[*_FILE_KEYS, *names], engine="pyarrow")
    except (OSError, ValueError, KeyError) as exc:
        msg = f"{path.name}: cannot read the keys and feature columns: {exc}"
        raise DataValidationError(msg) from exc
    if frame.empty:
        msg = f"{path.name}: empty feature file"
        raise DataValidationError(msg)
    if {str(value) for value in pd.unique(frame["symbol"])} != {symbol}:
        msg = f"{path.name}: the rows do not all belong to {symbol}"
        raise DataValidationError(msg)
    if not pd.api.types.is_datetime64_any_dtype(frame["timestamp"]):
        msg = f"{path.name}: timestamp must be datetime64, got {frame['timestamp'].dtype}"
        raise DataValidationError(msg)
    wrong = [name for name in names if frame[name].dtype != np.float32]
    if wrong:
        msg = f"{path.name}: feature columns must be float32: {wrong[:5]}"
        raise DataValidationError(msg)
    stamps = np.asarray(pd.DatetimeIndex(frame["timestamp"]).as_unit("ms").asi8, dtype=np.int64)
    if (np.diff(stamps) <= 0).any():
        msg = f"{path.name}: timestamps are not strictly increasing (duplicate or unordered keys)"
        raise DataValidationError(msg)
    pos = np.searchsorted(stamps, wanted)
    absent = (pos >= stamps.size) | (stamps[np.minimum(pos, stamps.size - 1)] != wanted)
    if absent.any():
        msg = (
            f"{symbol}: {int(absent.sum())} examples have no feature row "
            f"(first timestamp {int(wanted[absent][0])})"
        )
        raise DataValidationError(msg)
    picked = np.asarray(frame[list(names)].to_numpy(dtype=np.float32))[pos]
    finite = np.isfinite(picked).all(axis=0)
    if not finite.all():
        bad = [name for name, ok in zip(names, finite, strict=True) if not ok]
        msg = f"{symbol}: non-finite feature values in {bad[:5]}"
        raise DataValidationError(msg)
    return np.ascontiguousarray(picked)


def load_feature_matrix(
    features_root: Path, examples: pd.DataFrame, config: FeatureSetConfig
) -> DirectionMatrix:
    """Join ``examples`` (``build_examples().frame``) with the stored features of ``config``.

    The result has the rows of ``examples`` in their order; ``keys`` repeats the key and label
    columns. Only the key and feature columns of each symbol file are read, and the matrix stays
    float32.
    """
    names = feature_names(config)
    forbidden = sorted(set(names) & FORBIDDEN_MODEL_INPUTS)
    if forbidden:
        msg = f"features named like forbidden model inputs: {forbidden}"
        raise DataValidationError(msg)
    directory = features_dir(features_root, config)
    if not directory.is_dir():
        msg = f"feature directory not found: {directory}"
        raise DataValidationError(msg)
    keys = _example_keys(examples)
    stamps = np.asarray(keys["timestamp"].to_numpy(), dtype=np.int64)
    codes, symbols = pd.factorize(keys["symbol"])
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(symbols) + 1))
    matrix = np.empty((len(keys), len(names)), dtype=np.float32)
    for code, symbol in enumerate(symbols):
        rows = order[bounds[code] : bounds[code + 1]]
        matrix[rows] = _symbol_rows(directory, str(symbol), stamps[rows], names)
    return DirectionMatrix(keys=keys, X=matrix, feature_names=names)


def stride_mask(timestamps: npt.NDArray[np.int64], stride: int) -> npt.NDArray[np.bool_]:
    """``True`` where the minute of ``timestamps`` lies on the grid ``minute % stride == 0``.

    The grid is absolute (minutes since the epoch), the same for every symbol and independent of
    where a symbol's data starts. ``stride == 1`` keeps everything; ``stride < 1`` is an error.
    Apply it to the train part only.
    """
    if isinstance(stride, bool) or stride < 1:
        msg = f"stride must be an integer >= 1, got {stride!r}"
        raise ValueError(msg)
    stamps = np.asarray(timestamps)
    if stamps.dtype.kind not in "iu":
        msg = "timestamps must be integer epoch milliseconds"
        raise ValueError(msg)
    return np.asarray((stamps // MINUTE_MS) % stride == 0, dtype=np.bool_)


def class_counts(y: npt.NDArray[np.int8], classes: Sequence[int] = CLASSES) -> dict[int, int]:
    """Rows per class code; a label outside ``classes`` is a ``DataValidationError``."""
    labels = np.asarray(y)
    counts = {int(c): int((labels == c).sum()) for c in classes}
    if sum(counts.values()) != labels.size:
        msg = f"labels must be in {tuple(classes)}"
        raise DataValidationError(msg)
    return counts


def balanced_class_weights(
    y: npt.NDArray[np.int8], classes: Sequence[int] = CLASSES
) -> dict[int, float]:
    """``w_c = n / (K * n_c)`` over the labels ``y`` given; a class with ``n_c == 0`` is an error.

    Pass the labels the model is fitted on (the train part after the stride).
    """
    counts = class_counts(y, classes)
    absent = [c for c, count in counts.items() if count == 0]
    if absent:
        msg = f"classes without any example: {absent}"
        raise DataValidationError(msg)
    n = sum(counts.values())
    return {c: n / (len(counts) * count) for c, count in counts.items()}


def check_feature_names(names: Sequence[str]) -> tuple[str, ...]:
    """``names`` as a tuple of unique, non-empty names without spaces or JSON/LightGBM specials."""
    result = tuple(names)
    bad = [n for n in result if not isinstance(n, str) or not _NAME_RE.fullmatch(n)]
    if not result or bad or len(set(result)) != len(result):
        msg = f"feature names must be unique identifiers, got {list(result)[:5]}"
        raise DataValidationError(msg)
    return result


def check_features(
    x: object, n_features: int, *, name: str, error: type[Exception]
) -> npt.NDArray[np.float32]:
    """``x`` as a finite float32 ``(n, n_features)`` array; anything else raises ``error``."""
    array = np.asarray(x)
    if array.dtype != np.float32:
        msg = f"{name} must be float32, got {array.dtype}"
        raise error(msg)
    if array.ndim != _MATRIX_NDIM or array.shape[1] != n_features:
        msg = f"{name} must have shape (n, {n_features}), got {array.shape}"
        raise error(msg)
    if not np.isfinite(array).all():
        msg = f"{name} holds NaN or infinity"
        raise error(msg)
    return array


def check_labels(y: object, n_rows: int) -> npt.NDArray[np.int8]:
    """``y`` as ``n_rows`` direction codes ``-1/0/1``; anything else: ``DataValidationError``."""
    labels = np.asarray(y)
    if labels.ndim != 1 or labels.shape[0] != n_rows or labels.dtype.kind not in "iu":
        msg = f"y must be {n_rows} integer labels, got shape {labels.shape} of {labels.dtype}"
        raise DataValidationError(msg)
    if not np.isin(labels, CLASSES).all():
        msg = f"labels must be in {CLASSES}"
        raise DataValidationError(msg)
    return labels.astype(np.int8, copy=False)


def check_sample_weight(weight: object, n_rows: int) -> npt.NDArray[np.float64] | None:
    """``weight`` as ``n_rows`` finite non-negative float64 values (``None`` stays ``None``)."""
    if weight is None:
        return None
    array = np.asarray(weight, dtype=np.float64)
    if array.shape != (n_rows,) or not np.isfinite(array).all() or (array < 0).any():
        msg = f"sample_weight must be {n_rows} finite non-negative numbers"
        raise DataValidationError(msg)
    return array


def row_weights(
    y: npt.NDArray[np.int8],
    class_weights: Mapping[int, float],
    sample_weight: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Per-row weight ``class_weight[y] * sample_weight`` (float64)."""
    table = np.array([class_weights[c] for c in CLASSES], dtype=np.float64)
    weights = table[class_index(y)]
    return weights if sample_weight is None else weights * sample_weight


def class_index(y: npt.NDArray[np.int8]) -> npt.NDArray[np.int32]:
    """Position of each label in ``CLASSES`` (``-1/0/1`` -> ``0/1/2``): the model's class id."""
    return np.asarray(y, dtype=np.int32) - CLASSES[0]
