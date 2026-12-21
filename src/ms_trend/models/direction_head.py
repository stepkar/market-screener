"""Модель + калибратор + постпроцессор: полное решение по направлению онлайн и офлайн.

``DirectionHead`` задаёт цепочку ``фичи -> модель -> калибровка -> постпроцессинг``. У неё два
входа, которые обязаны совпадать бит в бит:

* ``predict_windows(windows, end_ts)`` — онлайн и офлайн по сырым окнам. Принимает окна
  ``(N, 64, 6)`` (в порядке ``DS_COLUMNS``, float64) и их конечные метки времени. Фичи последних
  ``k`` позиций вычисляются из самого окна: позиция на ``j`` шагов назад — это построитель фич на
  ``window[:64-j]`` с концом ``end_ts - j`` минут. Построитель читает только последние
  ``window_length + rd_lag_bars`` строк, поэтому результат совпадает с тем, что лежит в хранилище
  фич для строки той минуты (пример, чьё собственное 64-барное окно заканчивается там же).
* ``predict_matrix(x, symbols, timestamps)`` — офлайн по сохранённой матрице фич. Каждая строка
  берёт откалиброванные вероятности строк того же символа за ``k-1`` предыдущих минут
  (``position_index``). Строки, у которых нет хотя бы одной из них, получают ``complete=False`` и
  не предсказываются (в сохранённой матрице нет строк для первых позиций сегмента; см.
  ``postprocess.py``).

Окно — не сегмент: онлайн-путь не знает, где начался сегмент данных, поэтому всегда использует все
``k`` позиций. Офлайн-строки с ``complete=True`` дают в точности онлайн-результат.

Голова читает только фичи и документы артефакта; она не знает ни меток, ни разбиения.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ms_trend.core.errors import ConfigError, ModelIncompatibleError
from ms_trend.core.types import LOOKBACK_STEPS
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.features.schema import build_feature_schema
from ms_trend.features.window import build_window_features, feature_names, min_rows
from ms_trend.models.artifact import canonical_json_sha256
from ms_trend.models.calibration import CLASS_CODES, load_calibrator
from ms_trend.models.postprocess import Postprocessor, position_index

if TYPE_CHECKING:
    import numpy.typing as npt
    import pandas as pd

    from ms_trend.core.config import FeatureSetConfig
    from ms_trend.core.protocols import Model
    from ms_trend.models.artifact import LoadedArtifact
    from ms_trend.models.calibration import Calibrator
    from ms_trend.models.postprocess import PostprocessOutput

Array = np.ndarray[Any, Any]


def max_positions(config: FeatureSetConfig) -> int:
    """Максимум позиций окна ``k``, чьи фичи помещаются в 64-барное окно."""
    return LOOKBACK_STEPS - min_rows(config) + 1


def position_features(
    windows: Array, end_ts_ms: Array, k: int, config: FeatureSetConfig
) -> npt.NDArray[np.float32]:
    """Фичи ``(N, k, F)`` последних ``k`` позиций каждого окна (0 — самая ранняя)."""
    if not 1 <= k <= max_positions(config):
        msg = f"k must be in [1, {max_positions(config)}] for this feature set, got {k}"
        raise ConfigError(msg)
    w = np.asarray(windows, dtype=np.float64)
    ts = np.asarray(end_ts_ms, dtype=np.int64)
    if w.ndim != 3 or w.shape[1] != LOOKBACK_STEPS or ts.shape != (w.shape[0],):  # noqa: PLR2004
        msg = f"windows must be (N, {LOOKBACK_STEPS}, 6) with N end timestamps, got {w.shape}"
        raise ConfigError(msg)
    n_features = len(feature_names(config))
    out = np.empty((w.shape[0], k, n_features), dtype=np.float32)
    for back in range(k):
        shifted = np.ascontiguousarray(w[:, : LOOKBACK_STEPS - back, :])
        out[:, k - 1 - back, :] = build_window_features(shifted, ts - back * MINUTE_MS, config)
    return out


@dataclass(frozen=True, eq=False)
class MatrixPrediction:
    """Результат ``predict_matrix``: ``output`` соответствует строкам ``rows`` (полным)."""

    rows: npt.NDArray[np.intp]
    complete: npt.NDArray[np.bool_]
    output: PostprocessOutput


@dataclass(frozen=True, eq=False)
class DirectionHead:
    """Модель направления вместе с калибратором и постпроцессором."""

    model: Model
    calibrator: Calibrator
    postprocessor: Postprocessor
    config: FeatureSetConfig

    def __post_init__(self) -> None:
        if tuple(self.model.classes_) != CLASS_CODES:
            msg = f"the model classes {tuple(self.model.classes_)} are not {CLASS_CODES}"
            raise ModelIncompatibleError(msg)
        if self.postprocessor.k > max_positions(self.config):
            msg = (
                f"post-processing k={self.postprocessor.k} needs more rows than the "
                f"{LOOKBACK_STEPS}-bar window gives (max {max_positions(self.config)})"
            )
            raise ModelIncompatibleError(msg)

    @classmethod
    def from_artifact(cls, loaded: LoadedArtifact, config: FeatureSetConfig) -> DirectionHead:
        """Собрать голову из загруженного артефакта (калибратор и постпроцессор из манифеста)."""
        names = getattr(loaded.model, "feature_names_", None)
        if names is not None and tuple(names) != feature_names(config):
            msg = "the feature set differs from the feature names of the model"
            raise ModelIncompatibleError(msg)
        if (
            canonical_json_sha256(build_feature_schema(config))
            != loaded.manifest.feature_schema.hash
        ):
            msg = (
                "the feature config differs from the feature schema of the artifact "
                "(same feature names, other parameters such as rd_lag_bars or window_length)"
            )
            raise ModelIncompatibleError(msg)
        return cls(
            model=loaded.model,
            calibrator=load_calibrator(loaded.manifest.calibration),
            postprocessor=Postprocessor.from_json(loaded.manifest.postprocess),
            config=config,
        )

    def scores(
        self, x: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Вернуть пару ``(модельные, откалиброванные)`` вероятностей ``(n, 3)`` для строк ``x``."""
        raw = np.asarray(self.model.predict_proba(x), dtype=np.float64)
        return raw, self.calibrator.apply(raw)

    def calibrated(self, x: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        """Откалиброванные вероятности ``(n, 3)`` для строк фич ``x`` (по одной позиции)."""
        return self.scores(x)[1]

    def predict_windows(
        self, windows: Array, end_ts_ms: Array, *, timings: dict[str, float] | None = None
    ) -> PostprocessOutput:
        """Решение для окон ``(N, 64, 6)`` с концом ``end_ts_ms``; онлайн-путь.

        Если передан ``timings``, в него записывается wall-time в миллисекундах для стадий
        ``features``, ``predict`` (модель и калибровка) и ``postprocess``.
        """
        k = self.postprocessor.k
        t0 = time.perf_counter()
        features = position_features(windows, end_ts_ms, k, self.config)
        n, _, width = features.shape
        flat = np.ascontiguousarray(features.reshape(n * k, width))
        t1 = time.perf_counter()
        raw, calibrated = self.scores(flat)
        shape = (n, k, len(CLASS_CODES))
        t2 = time.perf_counter()
        output = self._finish(
            self.postprocessor.apply(calibrated.reshape(shape)), raw.reshape(shape)[:, -1]
        )
        if timings is not None:
            timings["features"] = (t1 - t0) * 1000.0
            timings["predict"] = (t2 - t1) * 1000.0
            timings["postprocess"] = (time.perf_counter() - t2) * 1000.0
        return output

    def predict_matrix(
        self,
        x: npt.NDArray[np.float32],
        symbols: pd.Series | npt.NDArray[np.object_],
        timestamps_ms: npt.NDArray[np.int64],
    ) -> MatrixPrediction:
        """Решение для полных (``complete``) строк матрицы фич; офлайн-путь."""
        index, complete = position_index(symbols, timestamps_ms, self.postprocessor.k)
        rows = np.flatnonzero(complete)
        raw, calibrated = self.scores(np.ascontiguousarray(x))
        output = self._finish(self.postprocessor.apply(calibrated[index[rows]]), raw[rows])
        return MatrixPrediction(rows=rows, complete=complete, output=output)

    def _finish(self, output: PostprocessOutput, raw_end: Array) -> PostprocessOutput:
        """Прикрепить выход модели на конце окна и отдаваемые наружу вероятности."""
        served = self.calibrator.output(output.proba)
        chosen = np.searchsorted(np.asarray(CLASS_CODES), output.labels)
        return dataclasses.replace(
            output,
            model_proba=np.ascontiguousarray(raw_end),
            served_proba=served,
            served_confidence=served[np.arange(served.shape[0]), chosen],
        )
