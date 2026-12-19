"""Direction-state baselines (Arch. §8.1): majority, stratified random, rule-based.

All three follow the :class:`~ms_trend.core.protocols.Model` protocol, classes ``(-1, 0, 1)``,
and persist as ``model.baseline.json`` (JSON only, format ``baseline-json``) inside a regular
artifact written by :func:`make_baseline_artifact`.

* :class:`MajorityBaseline` -- ``fit`` takes the labels it is given; the caller passes TRAIN labels
  of the universe only (``y[split.parts['train'].mask]``), never val/test. ``predict_proba`` returns
  the (weighted) train class shares, so argmax is the majority class (ties -> lowest code).
* :class:`StratifiedRandomBaseline` -- one-hot of a class drawn with the train class shares. The
  draw is a pure function of ``(seed, row content)`` (blake2b of the row), so it does not depend
  on batch composition or call history: same input, same seed -> same class, offline and online.
* :class:`RuleBasedDirection` -- mirror of the label rule on the PAST. Its input is the raw
  window ``(N, L, 6)`` in ``DS_COLUMNS`` order (the model has nothing else online), not features;
  ``input_kind == "windows"``. Arrays are converted to float64 (feed float64: float32 closes lose
  parity with the labeler).
* :class:`RdMomentumRule` -- not an artifact: a parameter-free reading of ``rd_value`` (labeler
  ``H`` and ``k``, the model's rd lag) that ``evaluate`` scores next to the baselines.

Rule-based definition at window position ``i`` (``close`` only, ``lc = ln close``)::

    b       = i - H
    p_j     = lc[b + j] - lc[b],  j = 1..H          (p_H = lc[i] - lc[i-H])
    sigma_i = std_ddof0(lc[x] - lc[x-1], x = i-W+1..i)        # W returns = W+1 closes
    delta_i = max(k * sigma_i * sqrt(H), delta_min_bps / 1e4)
    raw_i   = BUY / SELL by the same three conditions as the labeler (deadband, share >= rho,
              drawdown <= alpha * delta)

DEVIATION (documented, forced by the 64-bar window): the labeler's analogue of the path start
``b`` would use ``sigma_b`` (volatility BEFORE the path); that needs ``H + W + 1 = 71 > 64``
closes. Here ``sigma_i`` (volatility ending at the evaluated bar, which includes the path) is used.

Causal duration filter: the output at the last bar ``t`` is BUY/SELL only if ``raw`` is the same
non-neutral class at the last ``m`` positions ``t-m+1..t``; otherwise NEUTRAL. Each of these
positions needs its own sigma, so ``(W + 1) + (m - 1) <= L`` i.e. ``m <= L - W`` (``m <= 4`` for
``W = 60, L = 64``); the oldest path start ``t-m+1-H`` must also be inside the window. A
violation is a ``ConfigError``. Only bars of the window are read; ``signal_barrier``, ``rating``,
``rd_value``, ``volume`` and future bars cannot influence the output.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import platform
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, Self

import numpy as np

from ms_trend.core.errors import ArtifactError, ConfigError
from ms_trend.core.types import (
    DS_COLUMNS,
    LOOKBACK_STEPS,
    DirectionState,
    Task,
    Timeframe,
    class_names,
)
from ms_trend.core.vcs import git_sha
from ms_trend.models.artifact import (
    CALIBRATOR_NAME,
    FEATURE_SCHEMA_NAME,
    LABEL_DEFINITION_NAME,
    METRICS_NAME,
    MODEL_FILES,
    POSTPROCESS_NAME,
    write_artifact,
)
from ms_trend.service.contract import DS_ENVELOPE_VERSION, MS_RESULT_VERSION

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy.typing as npt

    from ms_trend.core.config import DirectionStateLabelerConfig

BASELINE_FORMAT: Final = "baseline-json"
BASELINE_MODEL_FILE: Final = MODEL_FILES[BASELINE_FORMAT]
CLASS_CODES: Final[tuple[int, int, int]] = (-1, 0, 1)
Kind = Literal["majority", "stratified", "rule_based"]
_CLOSE: Final = DS_COLUMNS.index("close")
_RD: Final = DS_COLUMNS.index("rd_value")
_N_COLUMNS: Final = len(DS_COLUMNS)
_MINUTE_MS: Final = 60_000
_DAY_MS: Final = 86_400_000
_BPS: Final = 1e-4
_CHUNK_ROWS: Final = 1 << 15
_SUM_TOL: Final = 1e-6
_MIN_VOL_WINDOW: Final = 2
_U64: Final = float(1 << 64)

_PostFloat = np.float32


def _as_matrix(X: npt.NDArray[Any]) -> npt.NDArray[Any]:  # noqa: N803  # sklearn convention
    arr = np.asarray(X)
    if arr.ndim < 1:
        msg = "X must have at least one dimension"
        raise ValueError(msg)
    return arr


def _shares(
    y: npt.NDArray[Any], sample_weight: npt.NDArray[np.float64] | None
) -> tuple[float, float, float]:
    labels = np.asarray(y)
    if labels.ndim != 1 or labels.size == 0:
        msg = "y must be a non-empty 1-D array"
        raise ValueError(msg)
    if not np.isin(labels, CLASS_CODES).all():
        msg = "y may only contain classes -1, 0, 1"
        raise ValueError(msg)
    if sample_weight is None:
        weights = np.ones(labels.size, dtype=np.float64)
    else:
        weights = np.asarray(sample_weight, dtype=np.float64)
        if weights.shape != labels.shape or not np.isfinite(weights).all() or (weights < 0).any():
            msg = "sample_weight must be finite, non-negative and match y"
            raise ValueError(msg)
    totals = np.array([weights[labels == c].sum() for c in CLASS_CODES], dtype=np.float64)
    total = float(totals.sum())
    if total <= 0.0:
        msg = "total sample weight must be positive"
        raise ValueError(msg)
    shares = totals / total
    return float(shares[0]), float(shares[1]), float(shares[2])


def _check_shares(value: object, where: str) -> tuple[float, float, float]:
    if not isinstance(value, list | tuple) or len(value) != len(CLASS_CODES):
        msg = f"{where}: shares must be a list of 3 numbers"
        raise ArtifactError(msg)
    try:
        shares = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        msg = f"{where}: invalid shares: {exc}"
        raise ArtifactError(msg) from exc
    if not all(math.isfinite(s) and s >= 0.0 for s in shares) or abs(sum(shares) - 1.0) > _SUM_TOL:
        msg = f"{where}: shares must be finite, non-negative and sum to 1"
        raise ArtifactError(msg)
    return shares[0], shares[1], shares[2]


class _BaselineBase:
    """Shared protocol surface and JSON persistence."""

    kind: ClassVar[Kind]

    @property
    def task(self) -> Task:
        """Task this model serves."""
        return Task.DIRECTION_STATE

    @property
    def classes_(self) -> tuple[int, ...]:
        """Class codes, in the column order of ``predict_proba``."""
        return CLASS_CODES

    def _params(self) -> dict[str, Any]:
        raise NotImplementedError

    def to_bytes(self) -> bytes:
        """Canonical JSON encoding of the model."""
        doc = {"format": BASELINE_FORMAT, "kind": self.kind, "params": self._params()}
        return f"{json.dumps(doc, sort_keys=True, indent=2)}\n".encode()

    def save(self, path: Path) -> None:
        """Write ``model.baseline.json`` into the directory ``path`` (created if missing)."""
        path.mkdir(parents=True, exist_ok=True)
        (path / BASELINE_MODEL_FILE).write_bytes(self.to_bytes())

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read ``model.baseline.json`` from the directory ``path``; JSON only."""
        try:
            data = (path / BASELINE_MODEL_FILE).read_bytes()
        except OSError as exc:
            msg = f"cannot read {BASELINE_MODEL_FILE} in {path}: {exc}"
            raise ArtifactError(msg) from exc
        model = load_baseline(data)
        if not isinstance(model, cls):
            msg = f"{BASELINE_MODEL_FILE}: holds {model.kind}, expected {cls.kind}"
            raise ArtifactError(msg)
        return model

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> Self:
        """Restore from the ``params`` object of the JSON document."""
        raise NotImplementedError


class MajorityBaseline(_BaselineBase):
    """No-skill model: train class shares; argmax = most frequent train class."""

    kind: ClassVar[Kind] = "majority"
    input_kind: ClassVar[str] = "any"

    def __init__(self, shares: tuple[float, float, float] | None = None) -> None:
        self._shares = None if shares is None else _check_shares(list(shares), "shares")

    @property
    def shares(self) -> tuple[float, float, float] | None:
        """Class shares in ``classes_`` order; ``None`` until fitted."""
        return self._shares

    @property
    def majority_class(self) -> int:
        """Most frequent class (ties -> lowest code)."""
        return CLASS_CODES[int(np.argmax(self._fitted()))]

    def _fitted(self) -> tuple[float, float, float]:
        if self._shares is None:
            msg = "MajorityBaseline is not fitted"
            raise ValueError(msg)
        return self._shares

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803  # sklearn convention
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Take class shares of ``y`` (pass TRAIN labels only); ``eval_set`` is ignored."""
        self._shares = _shares(y, sample_weight)
        return self

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:  # noqa: N803  # sklearn convention
        """Constant rows ``(len(X), 3)`` with the train shares."""
        shares = self._fitted()
        n = len(_as_matrix(X))
        return np.tile(np.asarray(shares, dtype=_PostFloat), (n, 1))

    def _params(self) -> dict[str, Any]:
        return {"shares": None if self._shares is None else list(self._shares)}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> Self:
        """Restore from JSON params."""
        raw = params.get("shares")
        return cls(None if raw is None else _check_shares(raw, "majority"))


class StratifiedRandomBaseline(_BaselineBase):
    """No-skill model: one-hot of a class drawn with train shares, deterministic per row."""

    kind: ClassVar[Kind] = "stratified"
    input_kind: ClassVar[str] = "any"

    def __init__(self, seed: int = 0, shares: tuple[float, float, float] | None = None) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 1 << 63:
            msg = "seed must be an int in [0, 2**63)"
            raise ValueError(msg)
        self._seed = seed
        self._shares = None if shares is None else _check_shares(list(shares), "shares")

    @property
    def seed(self) -> int:
        """Draw seed."""
        return self._seed

    @property
    def shares(self) -> tuple[float, float, float] | None:
        """Class shares in ``classes_`` order; ``None`` until fitted."""
        return self._shares

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803  # sklearn convention
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Take class shares of ``y`` (pass TRAIN labels only); ``eval_set`` is ignored."""
        self._shares = _shares(y, sample_weight)
        return self

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:  # noqa: N803  # sklearn convention
        """One-hot ``(len(X), 3)``; the class of a row is a pure function of seed and row."""
        if self._shares is None:
            msg = "StratifiedRandomBaseline is not fitted"
            raise ValueError(msg)
        arr = _as_matrix(X)
        n = len(arr)
        rows = np.ascontiguousarray(arr.reshape(n, arr.size // n if n else 0), dtype=np.float32)
        prefix = self._seed.to_bytes(8, "little")
        edges = np.cumsum(np.asarray(self._shares, dtype=np.float64))
        edges[-1] = 1.0
        out = np.zeros((n, len(CLASS_CODES)), dtype=_PostFloat)
        for i in range(n):
            digest = hashlib.blake2b(prefix + rows[i].tobytes(), digest_size=8).digest()
            u = int.from_bytes(digest, "little") / _U64
            out[i, min(int(np.searchsorted(edges, u, side="right")), len(CLASS_CODES) - 1)] = 1.0
        return out

    def _params(self) -> dict[str, Any]:
        return {"seed": self._seed, "shares": None if self._shares is None else list(self._shares)}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> Self:
        """Restore from JSON params."""
        raw = params.get("shares")
        seed = params.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            msg = "stratified: seed must be an int"
            raise ArtifactError(msg)
        try:
            return cls(seed, None if raw is None else _check_shares(raw, "stratified"))
        except ValueError as exc:
            raise ArtifactError(str(exc)) from exc


class RuleBasedDirection(_BaselineBase):
    """Causal mirror of the direction labeler on the last ``H`` bars of a ``(L, 6)`` window."""

    kind: ClassVar[Kind] = "rule_based"
    input_kind: ClassVar[str] = "windows"

    def __init__(  # noqa: PLR0913  # mirrors the labeler config
        self,
        *,
        horizon: int = 10,
        vol_window: int = 60,
        k: float = 0.5,
        delta_min_bps: float = 5.0,
        rho: float = 0.7,
        alpha: float = 0.5,
        min_duration: int = 3,
        window_length: int = LOOKBACK_STEPS,
    ) -> None:
        if horizon < 1 or vol_window < _MIN_VOL_WINDOW or min_duration < 1:
            msg = "horizon >= 1, vol_window >= 2, min_duration >= 1 required"
            raise ConfigError(msg)
        if not (math.isfinite(k) and k > 0 and math.isfinite(delta_min_bps) and delta_min_bps >= 0):
            msg = "k must be > 0 and delta_min_bps >= 0 (finite)"
            raise ConfigError(msg)
        if not (0.0 < rho <= 1.0 and math.isfinite(alpha) and alpha >= 0.0):
            msg = "rho must be in (0, 1] and alpha >= 0"
            raise ConfigError(msg)
        if min_duration > window_length - vol_window:
            msg = (
                f"min_duration={min_duration} too large for window_length={window_length}, "
                f"vol_window={vol_window}: every one of the last m positions needs vol_window+1 "
                f"closes, so min_duration <= window_length - vol_window "
                f"(= {window_length - vol_window})"
            )
            raise ConfigError(msg)
        if min_duration + horizon > window_length:
            msg = (
                f"min_duration={min_duration} + horizon={horizon} exceeds "
                f"window_length={window_length}: the oldest path start leaves the window"
            )
            raise ConfigError(msg)
        self.horizon = int(horizon)
        self.vol_window = int(vol_window)
        self.k = float(k)
        self.delta_min_bps = float(delta_min_bps)
        self.rho = float(rho)
        self.alpha = float(alpha)
        self.min_duration = int(min_duration)
        self.window_length = int(window_length)

    @classmethod
    def from_labeler_config(
        cls, cfg: DirectionStateLabelerConfig, *, window_length: int = LOOKBACK_STEPS
    ) -> Self:
        """Same deadband / robustness / duration parameters as the labels."""
        return cls(
            horizon=cfg.horizon,
            vol_window=cfg.vol_window,
            k=cfg.k,
            delta_min_bps=cfg.delta_min_bps,
            rho=cfg.rho,
            alpha=cfg.alpha,
            min_duration=cfg.min_duration,
            window_length=window_length,
        )

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803  # sklearn convention
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """No-op (parameters come from the labeler config); returns self."""
        return self

    def _raw_states(self, lc: npt.NDArray[np.float64]) -> npt.NDArray[np.int8]:
        """Raw state at the last ``m`` positions of every window: ``(n, m)`` of -1/0/1."""
        length = self.window_length
        m, h, w = self.min_duration, self.horizon, self.vol_window
        pos = np.arange(length - m, length)
        returns = np.diff(lc, axis=1)  # returns[:, x-1] = lc[x] - lc[x-1]
        sigma = returns[:, (pos[:, None] - w) + np.arange(w)].std(axis=2)
        delta = np.maximum(self.k * sigma * math.sqrt(h), self.delta_min_bps * _BPS)
        base = lc[:, pos - h]
        paths = lc[:, (pos[:, None] - h) + np.arange(1, h + 1)] - base[..., None]
        final = paths[..., -1]
        up_share = (paths > 0).sum(axis=2) / h
        down_share = (paths < 0).sum(axis=2) / h
        buy = (final >= delta) & (up_share >= self.rho) & (paths.min(axis=2) >= -self.alpha * delta)
        sell = (
            (final <= -delta) & (down_share >= self.rho) & (paths.max(axis=2) <= self.alpha * delta)
        )
        return np.asarray(buy.astype(np.int8) - sell.astype(np.int8), dtype=np.int8)

    def predict_class(self, X: npt.NDArray[Any]) -> npt.NDArray[np.int8]:  # noqa: N803  # sklearn convention
        """Hard classes ``(n,)`` of windows ``(n, L, 6)`` (DS_COLUMNS order)."""
        arr = np.asarray(X)
        if arr.ndim != 3 or arr.shape[1:] != (self.window_length, _N_COLUMNS):  # noqa: PLR2004
            msg = f"X must have shape (n, {self.window_length}, {_N_COLUMNS}), got {arr.shape}"
            raise ValueError(msg)
        close = arr[:, :, _CLOSE].astype(np.float64)
        if not (np.isfinite(close).all() and (close > 0).all()):
            msg = "close must be finite and positive"
            raise ValueError(msg)
        lc = np.log(close)
        out = np.zeros(len(lc), dtype=np.int8)
        for begin in range(0, len(lc), _CHUNK_ROWS):
            raw = self._raw_states(lc[begin : begin + _CHUNK_ROWS])
            last = raw[:, -1]
            stable = (raw == last[:, None]).all(axis=1)
            out[begin : begin + _CHUNK_ROWS] = np.where(stable, last, 0)
        return out

    def predict_proba(self, X: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float32]:  # noqa: N803  # sklearn convention
        """One-hot ``(n, 3)``; ``X`` is a window batch ``(n, L, 6)``, see the module docstring."""
        classes = self.predict_class(X)
        out = np.zeros((len(classes), len(CLASS_CODES)), dtype=_PostFloat)
        out[np.arange(len(classes)), classes.astype(np.int64) + 1] = 1.0
        return out

    def _params(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "vol_window": self.vol_window,
            "k": self.k,
            "delta_min_bps": self.delta_min_bps,
            "rho": self.rho,
            "alpha": self.alpha,
            "min_duration": self.min_duration,
            "window_length": self.window_length,
        }

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> Self:
        """Restore from JSON params; invalid values raise ``ArtifactError``."""
        try:
            return cls(**dict(params))
        except (TypeError, ConfigError) as exc:
            msg = f"rule_based: invalid params: {exc}"
            raise ArtifactError(msg) from exc


class RdMomentumRule:
    """Reference rule on ``rd_value``: no fitted state, no artifact; scored by ``evaluate``.

    With ``e = L - 1 - lag`` (the newest rd row the model may read)::

        move    = rd[e] - rd[e - H]
        sigma   = std_ddof0(rd[x] - rd[x-1], x = 1..e, steps across 00:00 UTC left out)
        BUY  if move >=  k * sigma * sqrt(H),   SELL if move <= -k * sigma * sqrt(H)

    and NEUTRAL when ``sigma == 0`` or a UTC midnight (the rd reset) lies in ``(e - H, e]``. ``H``
    and ``k`` are the labeler's; the deadband is in units of rd's own steps, because the scale of
    rd differs between instruments. The rule shows what a transparent reading of rd gets, so the
    model is not only compared with price rules. Rows of the window are minutes ending at
    ``end_ts``; nothing after row ``e`` is read.
    """

    def __init__(
        self, *, horizon: int, k: float, lag: int, window_length: int = LOOKBACK_STEPS
    ) -> None:
        if horizon < 1 or lag < 0 or k <= 0 or lag + horizon + 2 > window_length:
            msg = (
                f"rd rule needs horizon >= 1, lag >= 0, k > 0 and lag + horizon + 2 <= "
                f"{window_length}; got horizon={horizon}, lag={lag}, k={k}"
            )
            raise ConfigError(msg)
        self.horizon, self.k, self.lag, self.window_length = horizon, k, lag, window_length

    @classmethod
    def from_labeler_config(cls, config: DirectionStateLabelerConfig, *, lag: int) -> Self:
        return cls(horizon=config.horizon, k=config.k, lag=lag)

    def params(self) -> dict[str, Any]:
        return {"horizon": self.horizon, "k": self.k, "lag": self.lag}

    def predict_class(
        self,
        X: npt.NDArray[Any],  # noqa: N803  # sklearn convention
        end_ts_ms: npt.NDArray[np.int64],
    ) -> npt.NDArray[np.int8]:
        """Hard classes ``(n,)`` of windows ``(n, L, 6)`` ending at ``end_ts_ms``."""
        arr = np.asarray(X, dtype=np.float64)
        ends = np.asarray(end_ts_ms, dtype=np.int64)
        if arr.ndim != 3 or arr.shape[1:] != (self.window_length, _N_COLUMNS):  # noqa: PLR2004
            msg = f"X must have shape (n, {self.window_length}, {_N_COLUMNS}), got {arr.shape}"
            raise ValueError(msg)
        if ends.shape != (arr.shape[0],):
            msg = "end_ts_ms must hold one timestamp per window"
            raise ValueError(msg)
        e = self.window_length - 1 - self.lag
        rd = arr[:, : e + 1, _RD]
        if not np.isfinite(rd).all():
            msg = "rd_value must be finite"
            raise ValueError(msg)
        offsets = (self.window_length - 1 - np.arange(e + 1)) * _MINUTE_MS
        day = (ends[:, None] - offsets[None, :]) // _DAY_MS
        crossing = np.diff(day, axis=1) != 0
        steps = np.where(crossing, np.nan, np.diff(rd, axis=1))
        counts = (~crossing).sum(axis=1)
        mean = np.nansum(steps, axis=1) / np.maximum(counts, 1)
        var = np.nansum((steps - mean[:, None]) ** 2, axis=1) / np.maximum(counts, 1)
        band = self.k * np.sqrt(var) * math.sqrt(self.horizon)
        move = rd[:, e] - rd[:, e - self.horizon]
        clean = ~crossing[:, e - self.horizon :].any(axis=1) & (band > 0.0)
        buy = clean & (move >= band)
        sell = clean & (move <= -band)
        return np.asarray(buy.astype(np.int8) - sell.astype(np.int8), dtype=np.int8)


def load_baseline(data: bytes) -> MajorityBaseline | StratifiedRandomBaseline | RuleBasedDirection:
    """Parse ``model.baseline.json``; JSON only, any irregularity is an ``ArtifactError``."""
    try:
        raw: object = json.loads(data.decode("utf-8"))
    except ValueError as exc:
        msg = f"{BASELINE_MODEL_FILE}: invalid JSON: {exc}"
        raise ArtifactError(msg) from exc
    if not isinstance(raw, dict) or raw.get("format") != BASELINE_FORMAT:
        msg = f"{BASELINE_MODEL_FILE}: unexpected format"
        raise ArtifactError(msg)
    params = raw.get("params")
    if not isinstance(params, dict):
        msg = f"{BASELINE_MODEL_FILE}: params must be an object"
        raise ArtifactError(msg)
    kind = raw.get("kind")
    if kind == "majority":
        return MajorityBaseline.from_params(params)
    if kind == "stratified":
        return StratifiedRandomBaseline.from_params(params)
    if kind == "rule_based":
        return RuleBasedDirection.from_params(params)
    msg = f"{BASELINE_MODEL_FILE}: unknown kind {kind!r}"
    raise ArtifactError(msg)


_MODEL_NAMES: Final[Mapping[str, str]] = {
    "majority": "majority-direction",
    "stratified": "stratified-direction",
    "rule_based": "rule-based-direction",
}


def _json_bytes(obj: object) -> bytes:
    return f"{json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False)}\n".encode()


def make_baseline_artifact(  # noqa: PLR0913  # explicit lineage inputs
    artifacts_dir: Path,
    model: MajorityBaseline | StratifiedRandomBaseline | RuleBasedDirection,
    *,
    created_at: dt.datetime | None = None,
    feature_schema: Mapping[str, object] | None = None,
    label_definition: Mapping[str, object] | None = None,
    metrics: Mapping[str, object] | None = None,
) -> Path:
    """Write a ``direction_state/1m`` artifact holding ``model``; return its directory.

    Same inputs and ``created_at`` produce byte-identical files and the same version. The default
    feature schema is a placeholder: majority/stratified read no features, rule-based reads raw
    ``(64, 6)`` windows (``input: raw_windows``).
    """
    if isinstance(model, MajorityBaseline | StratifiedRandomBaseline) and model.shares is None:
        msg = "model must be fitted before it is written to an artifact"
        raise ArtifactError(msg)
    stamp = created_at or dt.datetime.now(dt.UTC).replace(microsecond=0)
    if feature_schema is None:
        feature_schema = (
            {"version": "raw-windows-v1", "input": "raw_windows", "columns": list(DS_COLUMNS)}
            if isinstance(model, RuleBasedDirection)
            else {"version": "baseline-0", "features": []}
        )
    schema = dict(feature_schema)
    definition = dict(label_definition or {"version": "baseline-0"})
    calibration = {"method": "identity"}
    postprocess = {"smoothing": "none", "k": 1, "tau_conf": 0.0, "n_confirm": 1}
    payload = {
        BASELINE_MODEL_FILE: model.to_bytes(),
        CALIBRATOR_NAME: _json_bytes(calibration),
        POSTPROCESS_NAME: _json_bytes(postprocess),
        FEATURE_SCHEMA_NAME: _json_bytes(schema),
        LABEL_DEFINITION_NAME: _json_bytes(definition),
        METRICS_NAME: _json_bytes(dict(metrics or {})),
    }
    names = class_names(DirectionState)
    manifest_fields: dict[str, object] = {
        "model_name": _MODEL_NAMES[model.kind],
        "task": Task.DIRECTION_STATE,
        "timeframe": Timeframe.M1,
        "created_at": stamp,
        "code_version": git_sha(),
        "training_env": {
            "python": platform.python_version(),
            "lightgbm": None,
            "platform": platform.platform(),
        },
        "data": {
            "dataset_manifest_sha256": None,
            "derived_manifest_ids": [],
            "periods": {"train": None, "val": None, "test": None},
        },
        "feature_schema": {"version": str(schema.get("version", "baseline-0"))},
        "label_definition": {"version": str(definition.get("version", "baseline-0"))},
        "classes": {str(int(c)): c.name for c in sorted(DirectionState)},
        "output_mapping": {name: name for name in names},
        "params": model._params(),  # same module
        "calibration": calibration,
        "postprocess": postprocess,
        "metrics_summary": {},
        "compat": {
            "result_contract_version": MS_RESULT_VERSION,
            "ds_contract_version": DS_ENVELOPE_VERSION,
        },
        "model_format": BASELINE_FORMAT,
    }
    return write_artifact(artifacts_dir, manifest_fields=manifest_fields, payload=payload)
