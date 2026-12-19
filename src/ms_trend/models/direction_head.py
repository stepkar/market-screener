"""Model + calibrator + post-processor: the whole direction decision, online and offline.

``DirectionHead`` is the path ``features -> model -> calibration -> post-processing``. It has two
entrances that must agree bit for bit:

* ``predict_windows(windows, end_ts)`` - online and "raw window" offline. Takes ``(N, 64, 6)``
  windows (``DS_COLUMNS`` order, float64) and their end timestamps. The features of the ``k`` last
  positions come from the window itself: position ``j`` back is the builder applied to
  ``window[:64-j]`` ending at ``end_ts - j`` minutes. The builder reads only its last
  ``window_length + rd_lag_bars`` rows, so this is the same number the feature store holds for the
  row of that minute (a sample whose own 64-bar window ends there).
* ``predict_matrix(x, symbols, timestamps)`` - offline, from the stored feature matrix. Each row
  takes the calibrated probabilities of the matrix rows of the same symbol at the ``k-1``
  previous minutes (``position_index``). Rows missing one of them are ``complete=False`` and are
  not predicted (the stored matrix has no row for the first positions of a segment; see
  ``postprocess.py``).

A window is not a segment: the online path cannot know where a data segment started, so it always
uses all ``k`` positions. Offline rows that are ``complete`` give exactly the online result.

The head reads nothing but features and the artifact documents; it knows no labels and no split.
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
    """Most window positions ``k`` whose features fit in the 64-bar window."""
    return LOOKBACK_STEPS - min_rows(config) + 1


def position_features(
    windows: Array, end_ts_ms: Array, k: int, config: FeatureSetConfig
) -> npt.NDArray[np.float32]:
    """Features ``(N, k, F)`` of the ``k`` last positions of each window (0 = oldest)."""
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
    """Result of ``predict_matrix``: ``output`` covers the rows ``rows`` (the complete ones)."""

    rows: npt.NDArray[np.intp]
    complete: npt.NDArray[np.bool_]
    output: PostprocessOutput


@dataclass(frozen=True, eq=False)
class DirectionHead:
    """A direction model with its calibrator and post-processor."""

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
        """The head of a loaded artifact (calibrator and post-processor from its manifest)."""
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
        """``(model, calibrated)`` probabilities ``(n, 3)`` for the feature rows ``x``."""
        raw = np.asarray(self.model.predict_proba(x), dtype=np.float64)
        return raw, self.calibrator.apply(raw)

    def calibrated(self, x: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        """Calibrated probabilities ``(n, 3)`` of feature rows ``x`` (one position each)."""
        return self.scores(x)[1]

    def predict_windows(
        self, windows: Array, end_ts_ms: Array, *, timings: dict[str, float] | None = None
    ) -> PostprocessOutput:
        """Decision for ``(N, 64, 6)`` windows ending at ``end_ts_ms``; the online path.

        When ``timings`` is given it receives the wall time in milliseconds of the stages
        ``features``, ``predict`` (model and calibration) and ``postprocess``.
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
        """Decision for the ``complete`` rows of a feature matrix; the offline path."""
        index, complete = position_index(symbols, timestamps_ms, self.postprocessor.k)
        rows = np.flatnonzero(complete)
        raw, calibrated = self.scores(np.ascontiguousarray(x))
        output = self._finish(self.postprocessor.apply(calibrated[index[rows]]), raw[rows])
        return MatrixPrediction(rows=rows, complete=complete, output=output)

    def _finish(self, output: PostprocessOutput, raw_end: Array) -> PostprocessOutput:
        """Attach the model output at the window end and the reported probabilities."""
        served = self.calibrator.output(output.proba)
        chosen = np.searchsorted(np.asarray(CLASS_CODES), output.labels)
        return dataclasses.replace(
            output,
            model_proba=np.ascontiguousarray(raw_end),
            served_proba=served,
            served_confidence=served[np.arange(served.shape[0]), chosen],
        )
