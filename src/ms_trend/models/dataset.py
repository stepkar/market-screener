"""Обучающая матрица направления: примеры, соединённые с матрицей фич.

``DirectionMatrix`` хранит строки примеров (``symbol``, ``timestamp`` в мс, ``label``,
``label_available_ts``) и их float32-фичи в том же порядке. Фичи читаются из
``<features_root>/1m/<version>/<SYMBOL>.parquet`` и джойнятся по ``(symbol, timestamp)``. Метка
никогда не участвует в этом джойне: ``X`` зависит только от файлов фич и ключей. Молча ничего не
чинится: пример без строки фич, дубль ключа, нечисловое или не-float32 значение, отсутствующий
столбец или фича с запрещённым именем приводят к ``DataValidationError``.

``stride_mask`` прореживает TRAIN по единой для всех символов абсолютной минутной сетке
(применяется только к train, никогда к val или test); ``balanced_class_weights`` вычисляет веса
классов по переданным меткам (метки train после прореживания).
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
"""Коды классов задачи направления по возрастанию: порядок столбцов каждого ``predict_proba``."""

_FILE_KEYS: Final = ("symbol", "timestamp")
_MATRIX_NDIM: Final = 2
_NAME_RE: Final = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


@dataclass(frozen=True, eq=False)
class DirectionMatrix:
    """Строки примеров и их фичи в одном порядке. ``X`` — ``(n, F)`` float32, C-contiguous."""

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
        """Метки времени конца окна, epoch мс."""
        return np.asarray(self.keys["timestamp"].to_numpy(), dtype=np.int64)

    @property
    def available_ts(self) -> npt.NDArray[np.int64]:
        """Момент, когда становится известна метка каждой строки (``label_available_ts``), мс."""
        return np.asarray(self.keys["label_available_ts"].to_numpy(), dtype=np.int64)

    @property
    def labels(self) -> npt.NDArray[np.int8]:
        """Метки направления ``-1/0/1``."""
        return np.asarray(self.keys["label"].to_numpy(), dtype=np.int8)

    def take(self, rows: npt.NDArray[np.intp]) -> DirectionMatrix:
        """Копия строк на позициях ``rows`` (в том же порядке); исходная матрица не меняется."""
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
    """Строки фич для ``symbol`` на метках времени ``wanted`` в том же порядке."""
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
    """Соединить ``examples`` (``build_examples().frame``) с сохранёнными фичами ``config``.

    Результат сохраняет порядок строк ``examples``; ``keys`` повторяет ключевые столбцы и метку.
    Из Parquet-файла каждого символа читаются только ключи и нужные столбцы фич, матрица остаётся
    в float32.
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
    """``True`` там, где минута ``timestamps`` попадает на сетку ``minute % stride == 0``.

    Сетка абсолютная (минуты от epoch), общая для всех символов и не зависит от начала истории
    символа. ``stride == 1`` оставляет все строки; ``stride < 1`` — ошибка. Применять только к
    train.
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
    """Число строк на код класса; метка вне ``classes`` — ``DataValidationError``."""
    labels = np.asarray(y)
    counts = {int(c): int((labels == c).sum()) for c in classes}
    if sum(counts.values()) != labels.size:
        msg = f"labels must be in {tuple(classes)}"
        raise DataValidationError(msg)
    return counts


def balanced_class_weights(
    y: npt.NDArray[np.int8], classes: Sequence[int] = CLASSES
) -> dict[int, float]:
    """``w_c = n / (K * n_c)`` по переданным меткам ``y``; класс с ``n_c == 0`` — ошибка.

    Передавайте метки, на которых обучается модель (train после прореживания).
    """
    counts = class_counts(y, classes)
    absent = [c for c, count in counts.items() if count == 0]
    if absent:
        msg = f"classes without any example: {absent}"
        raise DataValidationError(msg)
    n = sum(counts.values())
    return {c: n / (len(counts) * count) for c, count in counts.items()}


def check_feature_names(names: Sequence[str]) -> tuple[str, ...]:
    """Кортеж уникальных непустых имён без пробелов и спецсимволов JSON/LightGBM."""
    result = tuple(names)
    bad = [n for n in result if not isinstance(n, str) or not _NAME_RE.fullmatch(n)]
    if not result or bad or len(set(result)) != len(result):
        msg = f"feature names must be unique identifiers, got {list(result)[:5]}"
        raise DataValidationError(msg)
    return result


def check_features(
    x: object, n_features: int, *, name: str, error: type[Exception]
) -> npt.NDArray[np.float32]:
    """Проверить ``x`` как конечный float32-массив ``(n, n_features)``; иначе бросить ``error``."""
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
    """Проверить ``y`` как ``n_rows`` кодов ``-1/0/1``; иначе бросить ``DataValidationError``."""
    labels = np.asarray(y)
    if labels.ndim != 1 or labels.shape[0] != n_rows or labels.dtype.kind not in "iu":
        msg = f"y must be {n_rows} integer labels, got shape {labels.shape} of {labels.dtype}"
        raise DataValidationError(msg)
    if not np.isin(labels, CLASSES).all():
        msg = f"labels must be in {CLASSES}"
        raise DataValidationError(msg)
    return labels.astype(np.int8, copy=False)


def check_sample_weight(weight: object, n_rows: int) -> npt.NDArray[np.float64] | None:
    """Проверить ``weight`` как ``n_rows`` конечных float64 >= 0 (``None`` остаётся ``None``)."""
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
    """Построчный вес ``class_weight[y] * sample_weight`` (float64)."""
    table = np.array([class_weights[c] for c in CLASSES], dtype=np.float64)
    weights = table[class_index(y)]
    return weights if sample_weight is None else weights * sample_weight


def class_index(y: npt.NDArray[np.int8]) -> npt.NDArray[np.int32]:
    """Позиция каждой метки в ``CLASSES`` (``-1/0/1`` -> ``0/1/2``): индекс класса модели."""
    return np.asarray(y, dtype=np.int32) - CLASSES[0]
