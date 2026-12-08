"""Per-period / per-instrument / per-volatility-regime breakdowns (Arch. §7.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ms_trend.evaluation._result import Result
from ms_trend.evaluation._sequences import group_bounds, group_ids

if TYPE_CHECKING:
    from collections.abc import Callable

VOL_LOW = "low"
VOL_MID = "mid"
VOL_HIGH = "high"
VOL_UNKNOWN = "unknown"


def week_labels(timestamps: object) -> np.ndarray:
    """UTC ISO-week labels ``"YYYY-Www"`` from datetimes or integer epoch-ms.

    Naive datetimes are treated as UTC.
    """
    arr = np.asarray(timestamps)
    if arr.dtype.kind in "iu":
        idx = pd.to_datetime(arr, unit="ms", utc=True)
    else:
        idx = pd.DatetimeIndex(pd.Series(timestamps))
        idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    iso = idx.isocalendar()
    labels = [
        f"{int(y)}-W{int(w):02d}"
        for y, w in zip(iso["year"].to_numpy(), iso["week"].to_numpy(), strict=True)
    ]
    return np.array(labels, dtype=str)


def rolling_sigma(
    close: np.ndarray, *, window: int, groups: np.ndarray | None = None
) -> np.ndarray:
    """Causal std (ddof=1) of the last ``window`` log-returns ending at ``t``, per group.

    Returns are ``log(close[t] / close[t-1])`` inside a group; ``sigma[t]`` is NaN
    until ``window`` returns are available and never uses data after ``t``.
    """
    if window < 2:  # noqa: PLR2004
        raise ValueError("window must be >= 2")
    c = np.asarray(close, dtype=np.float64)
    if c.ndim != 1:
        raise ValueError("close must be 1-D")
    if not np.isfinite(c).all() or (c <= 0).any():
        raise ValueError("close must be finite and positive")
    gid = group_ids(groups, len(c))
    out = np.full(len(c), np.nan)
    gstart, gend = group_bounds(gid)
    pos = 0
    while pos < len(c):
        a, b = int(gstart[pos]), int(gend[pos])
        if b - a > window:
            rets = np.diff(np.log(c[a:b]))
            sig = pd.Series(rets).rolling(window, min_periods=window).std(ddof=1).to_numpy()
            out[a + 1 : b] = sig
        pos = b
    return out


@dataclass(frozen=True)
class VolTerciles(Result):
    """Volatility tercile cut points fitted on train."""

    q1: float
    q2: float


def fit_vol_terciles(train_sigma: np.ndarray) -> VolTerciles:
    """1/3 and 2/3 quantiles of the finite train sigma values."""
    s = np.asarray(train_sigma, dtype=np.float64)
    s = s[np.isfinite(s)]
    if s.size == 0:
        raise ValueError("no finite sigma values to fit terciles")
    q1, q2 = np.quantile(s, [1 / 3, 2 / 3], method="linear")
    return VolTerciles(q1=float(q1), q2=float(q2))


def assign_vol_regime(sigma: np.ndarray, terciles: VolTerciles) -> np.ndarray:
    """``low`` (<= q1), ``mid`` (q1, q2], ``high`` (> q2) or ``unknown`` (NaN)."""
    s = np.asarray(sigma, dtype=np.float64)
    out = np.full(s.shape, VOL_UNKNOWN, dtype=object)
    finite = np.isfinite(s)
    out[finite & (s <= terciles.q1)] = VOL_LOW
    out[finite & (s > terciles.q1) & (s <= terciles.q2)] = VOL_MID
    out[finite & (s > terciles.q2)] = VOL_HIGH
    return out.astype(str)


@dataclass(frozen=True)
class SegmentValue(Result):
    """Metric value of one segment (``None`` if too small or undefined)."""

    label: str
    size: int
    value: float | None


@dataclass(frozen=True)
class SegmentReport(Result):
    """Per-segment values and their spread over the defined ones."""

    segments: tuple[SegmentValue, ...]
    n_segments: int
    min: float | None
    max: float | None
    mean: float | None
    std: float | None


def by_segment(
    labels: np.ndarray,
    metric_fn: Callable[..., float],
    *arrays: np.ndarray,
    min_size: int = 1,
) -> SegmentReport:
    """Apply ``metric_fn(*arrays[mask])`` per label (sorted); spread uses ``std`` ddof=0."""
    if min_size < 1:
        raise ValueError("min_size must be >= 1")
    lab = np.asarray(labels)
    if lab.ndim != 1:
        raise ValueError("labels must be 1-D")
    arrs = [np.asarray(a) for a in arrays]
    for a in arrs:
        if len(a) != len(lab):
            raise ValueError(f"length mismatch: labels={len(lab)}, array={len(a)}")
    segs: list[SegmentValue] = []
    for name in sorted(str(v) for v in np.unique(lab)):
        mask = lab.astype(str) == name
        size = int(mask.sum())
        value: float | None = None
        if size >= min_size:
            raw = float(metric_fn(*[a[mask] for a in arrs]))
            value = raw if math.isfinite(raw) else None
        segs.append(SegmentValue(name, size, value))
    vals = np.array([s.value for s in segs if s.value is not None], dtype=np.float64)
    return SegmentReport(
        segments=tuple(segs),
        n_segments=int(vals.size),
        min=float(vals.min()) if vals.size else None,
        max=float(vals.max()) if vals.size else None,
        mean=float(vals.mean()) if vals.size else None,
        std=float(vals.std(ddof=0)) if vals.size else None,
    )
