"""Stateless post-processing of calibrated direction probabilities.

The input of ``Postprocessor.apply`` is ONE array ``(n, k, 3)``: for each of ``n`` windows the
calibrated probabilities of the ``k`` last positions of the window (index 0 the oldest, ``k-1``
the window end). The output is a pure function of that array and of four numbers
(``smoothing``, ``k``, ``tau_conf``, ``n_confirm``); there is no history, no object state, and no
dependence on the batch: row ``i`` of the output equals the output for the row ``i`` alone.

Steps (Arch. §8.1), all causal inside the ``k`` positions:

1. **Smoothing** of the series ``s_t`` from the positions ``0..t``: ``none`` (``s_t = p_t``),
   ``mean`` (the running mean of ``p_0..p_t``) or ``ema`` (``s_0 = p_0``, then
   ``s_t = a*p_t + (1-a)*s_(t-1)`` with ``a = 2/(k+1)``). The decision uses ``s_(k-1)``, the
   smoothed probabilities of the window end; its rows are renormalised to sum to 1.
2. **Confidence threshold**: ``max s_(k-1) < tau_conf`` gives ``NEUTRAL`` with ``abstained=True``
   (reason ``low_confidence``); ``tau_conf = 0`` never abstains.
3. **Hysteresis**: ``BUY_HOLD`` / ``SELL_HOLD`` is output only if the smoothed argmax is that class
   at each of the last ``n_confirm`` positions; otherwise ``NEUTRAL`` (not abstained, reason
   ``unconfirmed``). A stateless function cannot "hold the previous state", so an unconfirmed
   switch falls back to ``NEUTRAL``.

``confidence`` is the smoothed probability of the OUTPUT class. ``raw_labels`` is the argmax before
steps 2 and 3. Ties between classes resolve to the lowest class code (``np.argmax``).

The offline matrix has one row per window end, so the ``k`` positions of a row are the matrix rows
of the same symbol at the ``k-1`` previous minutes (``position_index``). Where such a row is missing
(the first ``k-1`` sample rows after a data gap or a segment start, or a row without a label) the
row is ``complete=False`` and has no post-processed output offline; the online path, which
computes the features of every position from the 64-bar window itself (``direction_head.py``),
always has all ``k``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
from pydantic import ValidationError

from ms_trend.core.config import PostprocessConfig
from ms_trend.core.errors import ArtifactError, DataValidationError
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.models.calibration import CLASS_CODES

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt
    from pydantic import JsonValue

_NEUTRAL: Final = CLASS_CODES.index(0)
_N_CLASSES: Final = len(CLASS_CODES)
_PROBA_NDIM: Final = 3
REASON_LOW_CONFIDENCE: Final = "low_confidence"
REASON_UNCONFIRMED: Final = "unconfirmed"


@dataclass(frozen=True, eq=False)
class PostprocessOutput:
    """Per-window result of the post-processing (arrays of length ``n``).

    ``proba`` is the smoothed end-of-window distribution the decision is made on; ``last_proba``
    the calibrated, unsmoothed one of the window end; ``model_proba`` the uncalibrated model output
    at the window end. ``served_proba`` / ``served_confidence`` are what the service reports: the
    calibrator's ``output`` of ``proba`` and its value at the chosen label (equal to ``proba`` /
    ``confidence`` unless the calibrator is ``prior_shift``). The three are filled by
    ``DirectionHead`` (``None`` from ``Postprocessor.apply``).
    """

    labels: npt.NDArray[np.int8]
    raw_labels: npt.NDArray[np.int8]
    proba: npt.NDArray[np.float64]
    last_proba: npt.NDArray[np.float64]
    confidence: npt.NDArray[np.float64]
    abstained: npt.NDArray[np.bool_]
    unconfirmed: npt.NDArray[np.bool_]
    model_proba: npt.NDArray[np.float64] | None = None
    served_proba: npt.NDArray[np.float64] | None = None
    served_confidence: npt.NDArray[np.float64] | None = None

    def reported(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """``(probabilities, confidence)`` to report: the served ones when present."""
        if self.served_proba is None or self.served_confidence is None:
            return self.proba, self.confidence
        return self.served_proba, self.served_confidence

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def reasons(self) -> list[str | None]:
        """``low_confidence`` / ``unconfirmed`` / ``None`` per window."""
        return [
            REASON_LOW_CONFIDENCE if a else REASON_UNCONFIRMED if u else None
            for a, u in zip(self.abstained.tolist(), self.unconfirmed.tolist(), strict=True)
        ]


@dataclass(frozen=True)
class Postprocessor:
    """The four post-processing numbers and the pure function they define."""

    smoothing: str
    k: int
    tau_conf: float
    n_confirm: int

    def __post_init__(self) -> None:
        try:
            PostprocessConfig.model_validate(
                {
                    "smoothing": self.smoothing,
                    "k": self.k,
                    "tau_conf": self.tau_conf,
                    "n_confirm": self.n_confirm,
                },
                strict=True,
            )
        except ValidationError as exc:
            msg = f"invalid post-processing parameters: {exc.errors()[0]['msg']}"
            raise DataValidationError(msg) from exc

    @classmethod
    def from_config(cls, config: PostprocessConfig) -> Postprocessor:
        return cls(config.smoothing, config.k, config.tau_conf, config.n_confirm)

    @classmethod
    def from_json(cls, document: Mapping[str, Any]) -> Postprocessor:
        """Strict read of ``postprocess.json``: exactly the four keys, right types and ranges."""
        keys = {"smoothing", "k", "tau_conf", "n_confirm"}
        if not isinstance(document, dict) or set(document) != keys:
            msg = f"postprocess.json must be an object with exactly the keys {sorted(keys)}"
            raise ArtifactError(msg)
        tau = document["tau_conf"]
        if isinstance(tau, int) and not isinstance(tau, bool):
            tau = float(tau)
        try:
            return cls(
                smoothing=document["smoothing"],
                k=document["k"],
                tau_conf=tau,
                n_confirm=document["n_confirm"],
            )
        except DataValidationError as exc:
            msg = f"postprocess.json: {exc}"
            raise ArtifactError(msg) from exc

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "smoothing": self.smoothing,
            "k": self.k,
            "tau_conf": float(self.tau_conf),
            "n_confirm": self.n_confirm,
        }

    def _smoothed(self, p: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if self.smoothing == "none":
            return p
        out = np.empty_like(p)
        if self.smoothing == "mean":
            total = np.zeros_like(p[:, 0])
            for t in range(self.k):
                total = total + p[:, t]
                out[:, t] = total / float(t + 1)
            return out
        alpha = 2.0 / (self.k + 1.0)
        state = p[:, 0]
        out[:, 0] = state
        for t in range(1, self.k):
            state = alpha * p[:, t] + (1.0 - alpha) * state
            out[:, t] = state
        return out

    def apply(self, proba: object) -> PostprocessOutput:
        """Post-process ``(n, k, 3)`` calibrated probabilities; see the module docstring."""
        p = np.asarray(proba, dtype=np.float64)
        if p.ndim != _PROBA_NDIM or p.shape[1] != self.k or p.shape[2] != _N_CLASSES:
            msg = f"expected probabilities of shape (n, {self.k}, {_N_CLASSES}), got {p.shape}"
            raise DataValidationError(msg)
        if not np.isfinite(p).all() or (p < 0.0).any():
            msg = "probabilities must be finite and non-negative"
            raise DataValidationError(msg)
        if not ((p[..., 0] + p[..., 1] + p[..., 2]) > 0.0).all():
            msg = "every probability row must have a positive sum"
            raise DataValidationError(msg)
        smooth = self._smoothed(p)
        last = smooth[:, -1]
        last = last / (last[:, 0] + last[:, 1] + last[:, 2])[:, None]
        end = p[:, -1]
        end = end / (end[:, 0] + end[:, 1] + end[:, 2])[:, None]
        top = np.argmax(last, axis=1)
        rows = np.arange(p.shape[0])
        abstained = last[rows, top] < self.tau_conf
        held = (np.argmax(smooth[:, self.k - self.n_confirm :], axis=2) == top[:, None]).all(axis=1)
        unconfirmed = ~abstained & (top != _NEUTRAL) & ~held
        chosen = np.where(abstained | unconfirmed, _NEUTRAL, top)
        codes = np.asarray(CLASS_CODES, dtype=np.int8)
        return PostprocessOutput(
            labels=codes[chosen],
            raw_labels=codes[top],
            proba=last,
            last_proba=end,
            confidence=last[rows, chosen],
            abstained=abstained,
            unconfirmed=unconfirmed,
        )


def position_index(
    symbols: Sequence[object] | npt.NDArray[np.object_] | pd.Series,
    timestamps_ms: npt.NDArray[np.int64],
    k: int,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.bool_]]:
    """For each row, the rows of its ``k`` window positions: ``(index (n, k), complete (n,))``.

    Column ``j`` (0 = oldest, ``k-1`` = the row itself) is the row of the same symbol whose
    timestamp is ``k-1-j`` minutes earlier, or ``-1`` if the table has none. Consecutive minutes of
    a symbol are one data segment (a gap is a segment break), so a complete row has all its
    positions inside its own segment. ``complete`` is ``True`` where no column is ``-1``. The rows
    may be in any order; a duplicated (symbol, minute) key is a ``DataValidationError``.
    """
    if k < 1:
        msg = "k must be >= 1"
        raise DataValidationError(msg)
    stamps = np.asarray(timestamps_ms, dtype=np.int64)
    if stamps.ndim != 1 or (stamps % MINUTE_MS != 0).any() or (stamps < 0).any():
        msg = "timestamps must be non-negative whole minutes in epoch milliseconds"
        raise DataValidationError(msg)
    codes, _ = pd.factorize(pd.Series(symbols).astype(str))
    if codes.shape != stamps.shape:
        msg = "symbols and timestamps differ in length"
        raise DataValidationError(msg)
    minutes = stamps // MINUTE_MS
    span = int(minutes.max(initial=0)) + k + 2
    key = codes.astype(np.int64) * span + minutes
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    if (np.diff(sorted_key) == 0).any():
        msg = "duplicate (symbol, timestamp) keys"
        raise DataValidationError(msg)
    index = np.full((stamps.size, k), -1, dtype=np.intp)
    for j in range(k):
        want = key - (k - 1 - j)
        pos = np.searchsorted(sorted_key, want)
        pos_in = np.minimum(pos, max(sorted_key.size - 1, 0))
        hit = (pos < sorted_key.size) & (sorted_key[pos_in] == want)
        index[:, j] = np.where(hit, order[pos_in], -1)
    return index, np.asarray((index >= 0).all(axis=1), dtype=np.bool_)


def contiguous_groups(
    symbols: Sequence[object] | npt.NDArray[np.object_] | pd.Series,
    timestamps_ms: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """Run ids for rows in the given order: a new id where the symbol changes or the step is not
    exactly one minute. Use them as ``groups`` of ``evaluation.direction_metrics`` (switches and
    delays never cross a run)."""
    stamps = np.asarray(timestamps_ms, dtype=np.int64)
    names = np.asarray(pd.Series(symbols).astype(str).to_numpy())
    if names.shape != stamps.shape:
        msg = "symbols and timestamps differ in length"
        raise DataValidationError(msg)
    if stamps.size == 0:
        return np.zeros(0, dtype=np.int64)
    new = np.concatenate(([False], (names[1:] != names[:-1]) | (np.diff(stamps) != MINUTE_MS)))
    return np.asarray(np.cumsum(new), dtype=np.int64)
