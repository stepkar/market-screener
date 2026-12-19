"""Direction-state v1 labels (Arch. §5.1 and the v3 implementation rules).

For bar ``t`` of one ``(symbol, segment)`` with ``C`` = close, ``H`` = horizon, ``W`` = vol window::

    p_j     = ln(C[t+j] / C[t]),  j = 1..H              (p_H = r_t)
    sigma_t = std_ddof0( ln(C[i] / C[i-1]) , i = t-W+1..t )   # W returns = W+1 closes
    delta_t = max(k * sigma_t * sqrt(H), delta_min_bps / 1e4)
    BUY_HOLD : r_t >= delta_t  and  #{p_j > 0} / H >= rho  and  min_j p_j >= -alpha * delta_t
    SELL_HOLD: r_t <= -delta_t and  #{p_j < 0} / H >= rho  and  max_j p_j <=  alpha * delta_t
    otherwise NEUTRAL (both conditions at once, possible only for delta_t = 0, is NEUTRAL too)

The duration filter then turns BUY/SELL series shorter than ``m`` into NEUTRAL; ``<NA>`` labels
break a series, and a short series that touches ``<NA>`` or the segment edge on either side gets
``<NA>`` / ``duration_censored`` (its true length is unknown).

``timestamp`` is the OPEN time of the minute, so bar ``t`` closes at ``ts_t + 60 000``:
``event_ts = ts_t`` and ``label_available_ts = ts_t + (H + m) * 60 000`` (close of bar
``t+H+m-1``). Everything is evaluated inside one ``(symbol, segment_id)`` block; neither the
horizon nor the volatility window crosses a block edge. ``rd_value``, ``outlier`` and
``signal_barrier`` are never read. No Python loop runs over bars.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import DirectionState
from ms_trend.data.sampling import MINUTE_MS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ms_trend.core.config import DirectionStateLabelerConfig

Array = np.ndarray[Any, Any]

LABEL_COLUMNS: Final = (
    "timestamp",
    "symbol",
    "segment_id",
    "label",
    "reason",
    "event_ts",
    "label_available_ts",
)
_REQUIRED: Final = ("timestamp", "symbol", "segment_id", "stale_run", "close")
_BPS: Final = 1e-4
_CHUNK_ROWS: Final = 1 << 16


class UndefinedReason(StrEnum):
    """Why a bar has no label; one reason per bar, in priority order."""

    VOL_WARMUP = "vol_warmup"  # fewer than W+1 closes up to t in the segment
    TAIL_NO_FUTURE = "tail_no_future"  # fewer than H bars after t in the file
    GAP_IN_HORIZON = "gap_in_horizon"  # the segment ends inside t..t+H
    STALE_IN_HORIZON = "stale_in_horizon"  # a stale_run bar in t..t+H
    DURATION_CENSORED = "duration_censored"  # short series next to <NA> / the segment edge


UNDEFINED_REASONS: Final = tuple(UndefinedReason)
_REASON_NAMES: Final = np.array([None, *(r.value for r in UNDEFINED_REASONS)], dtype=object)
_CODE: Final = {reason: i + 1 for i, reason in enumerate(UNDEFINED_REASONS)}


def _timestamps_ms(symbol: str, frame: pd.DataFrame) -> Array:
    column = frame["timestamp"]
    if pd.api.types.is_datetime64_any_dtype(column):
        return np.asarray(pd.DatetimeIndex(column).as_unit("ms").asi8, dtype=np.int64)
    if pd.api.types.is_integer_dtype(column):
        return np.asarray(column.to_numpy(), dtype=np.int64)
    raise DataValidationError(f"{symbol}: timestamp must be datetime64 (UTC) or int64 ms")


def _ts_series(ms: Array, template: pd.Series[Any]) -> pd.Series[Any]:
    """``ms`` as a series of the same kind as ``template`` (int64 ms or datetime64[ms, tz])."""
    if not pd.api.types.is_datetime64_any_dtype(template):
        return pd.Series(ms, dtype="int64")
    index = pd.DatetimeIndex(ms.astype("datetime64[ms]"))
    template_index = pd.DatetimeIndex(template)
    if template_index.tz is not None:
        index = index.tz_localize("UTC").tz_convert(template_index.tz)
    return pd.Series(index.as_unit(template_index.unit))


def rolling_sigma(log_close: Array, rows: Array, window: int) -> Array:
    """Sigma at each of ``rows``: std (ddof=0) of the ``window`` log-returns ending at that row.

    That is the returns ``log_close[i] - log_close[i-1]`` for ``i = row-window+1..row``, built from
    ``window + 1`` closes ``row-window..row``; the caller guarantees ``row >= window``.
    """
    out = np.empty(rows.size, dtype=np.float64)
    if rows.size == 0:
        return out
    returns = np.diff(log_close)  # returns[i-1] = ln(C[i] / C[i-1])
    windows = sliding_window_view(returns, window)  # windows[s] = returns[s..s+window-1]
    for begin in range(0, rows.size, _CHUNK_ROWS):
        part = rows[begin : begin + _CHUNK_ROWS]
        out[begin : begin + _CHUNK_ROWS] = windows[part - window].std(axis=1)
    return out


def horizon_paths(log_close: Array, rows: Array, horizon: int) -> Array:
    """``p[i, j-1] = ln(C[t+j] / C[t])`` for ``t = rows[i]``, ``j = 1..horizon``: shape (n, H)."""
    steps = np.arange(1, horizon + 1)
    return log_close[rows[:, None] + steps] - log_close[rows][:, None]


def apply_duration_filter(
    labels: Array, defined: Array, block: Array, min_duration: int
) -> tuple[Array, Array]:
    """Duration filter over series of equal defined labels inside one block.

    Returns ``(filtered, censored)``: a BUY/SELL series shorter than ``min_duration`` becomes
    NEUTRAL (0) when both neighbours are defined bars of the same block, and is ``censored``
    (label undefined) when either side is ``<NA>`` or the block / array edge.
    """
    n = labels.size
    if n == 0:
        return labels.copy(), np.zeros(0, dtype=bool)
    new_run = np.ones(n, dtype=bool)
    new_run[1:] = (
        (labels[1:] != labels[:-1]) | (defined[1:] != defined[:-1]) | (block[1:] != block[:-1])
    )
    starts = np.flatnonzero(new_run)
    lengths = np.diff(np.append(starts, n))
    run_label = labels[starts]
    run_defined = defined[starts]
    run_block = block[starts]
    edge = run_block[1:] != run_block[:-1]
    left_open = np.concatenate(([True], edge | ~run_defined[:-1]))
    right_open = np.concatenate((edge | ~run_defined[1:], [True]))
    short = run_defined & (run_label != 0) & (lengths < min_duration)
    censored_run = short & (left_open | right_open)
    flip_run = short & ~censored_run
    run_of_row = np.cumsum(new_run) - 1
    filtered = labels.copy()
    filtered[flip_run[run_of_row]] = 0
    return filtered, censored_run[run_of_row]


def _raw_labels(log_close: Array, rows: Array, cfg: DirectionStateLabelerConfig) -> Array:
    """Deadband + robustness label (-1/0/1) at ``rows``; all of them have a full window/horizon."""
    horizon = cfg.horizon
    sigma = rolling_sigma(log_close, rows, cfg.vol_window)
    delta = np.maximum(cfg.k * sigma * np.sqrt(horizon), cfg.delta_min_bps * _BPS)
    paths = horizon_paths(log_close, rows, horizon)
    final = paths[:, -1]
    up_share = (paths > 0).sum(axis=1) / horizon
    down_share = (paths < 0).sum(axis=1) / horizon
    buy = (final >= delta) & (up_share >= cfg.rho) & (paths.min(axis=1) >= -cfg.alpha * delta)
    sell = (final <= -delta) & (down_share >= cfg.rho) & (paths.max(axis=1) <= cfg.alpha * delta)
    return np.asarray(buy.astype(np.int8) - sell.astype(np.int8), dtype=np.int8)


def _reason_codes(
    rows: Array, pos: Array, remaining: Array, stale: Array, cfg: DirectionStateLabelerConfig
) -> Array:
    n = rows.size
    horizon = cfg.horizon
    warm = pos < cfg.vol_window
    tail = ~warm & (rows + horizon > n - 1)
    gap = ~warm & ~tail & (remaining < horizon)
    stale_cum = np.concatenate(([0], np.cumsum(stale, dtype=np.int64)))
    last = np.minimum(rows + horizon, n - 1)
    stale_in = ~warm & ~tail & ~gap & ((stale_cum[last + 1] - stale_cum[rows]) > 0)
    return np.select(
        [warm, tail, gap, stale_in],
        [
            _CODE[UndefinedReason.VOL_WARMUP],
            _CODE[UndefinedReason.TAIL_NO_FUTURE],
            _CODE[UndefinedReason.GAP_IN_HORIZON],
            _CODE[UndefinedReason.STALE_IN_HORIZON],
        ],
        0,
    ).astype(np.int8)


def _check(symbol: str, frame: pd.DataFrame, ts: Array, seg: Array, close: Array) -> None:
    if len(frame["symbol"].unique()) > 1:
        raise DataValidationError(f"{symbol}: frame holds several symbols")
    if ts.size > 1 and (np.diff(ts) <= 0).any():
        raise DataValidationError(f"{symbol}: timestamps not strictly increasing")
    if seg.size > 1 and (np.diff(seg) < 0).any():
        raise DataValidationError(f"{symbol}: segment_id not non-decreasing")
    if not (np.isfinite(close).all() and (close > 0).all()):
        raise DataValidationError(f"{symbol}: close must be finite and positive")


def build_direction_labels(frame: pd.DataFrame, cfg: DirectionStateLabelerConfig) -> pd.DataFrame:
    """Labels of one symbol from its ``clean-v1`` frame (rows ordered by time).

    Returns ``timestamp, symbol, segment_id, label (Int8, <NA> = undefined), reason (string),
    event_ts, label_available_ts`` aligned row by row with ``frame``. ``timestamp``,
    ``event_ts`` and ``label_available_ts`` share the kind of ``frame['timestamp']``.
    """
    name = str(frame["symbol"].iloc[0]) if len(frame) and "symbol" in frame.columns else ""
    missing = [c for c in _REQUIRED if c not in frame.columns]
    if missing:
        raise DataValidationError(f"{name}: clean frame lacks columns {missing}")
    ts = _timestamps_ms(name, frame)
    seg = frame["segment_id"].to_numpy(dtype=np.int64)
    stale = frame["stale_run"].to_numpy(dtype=bool)
    close = frame["close"].to_numpy(dtype=np.float64)
    _check(name, frame, ts, seg, close)
    n = ts.size

    rows = np.arange(n)
    new_block = np.ones(n, dtype=bool)
    new_block[1:] = (np.diff(seg) != 0) | (np.diff(ts) != MINUTE_MS)
    block = np.cumsum(new_block) - 1
    starts = np.flatnonzero(new_block)
    sizes = np.diff(np.append(starts, n))
    pos = rows - starts[block]
    remaining = sizes[block] - 1 - pos

    code = _reason_codes(rows, pos, remaining, stale, cfg)
    defined = code == 0
    raw = np.zeros(n, dtype=np.int8)
    ok_rows = np.flatnonzero(defined)
    if ok_rows.size:
        raw[ok_rows] = _raw_labels(np.log(close), ok_rows, cfg)
    final, censored = apply_duration_filter(raw, defined, block, cfg.min_duration)
    code[censored] = _CODE[UndefinedReason.DURATION_CENSORED]
    undefined = code != 0

    lag_ms = (cfg.horizon + cfg.min_duration) * MINUTE_MS
    template = frame["timestamp"]
    return pd.DataFrame(
        {
            "timestamp": template.reset_index(drop=True),
            "symbol": frame["symbol"].reset_index(drop=True),
            "segment_id": frame["segment_id"].to_numpy(dtype=np.int32),
            "label": pd.arrays.IntegerArray(
                np.where(undefined, 0, final).astype(np.int8), undefined
            ),
            "reason": pd.array(_REASON_NAMES[code], dtype="string"),
            "event_ts": template.reset_index(drop=True),
            "label_available_ts": _ts_series(ts + lag_ms, template),
        },
        columns=list(LABEL_COLUMNS),
    )


def build_direction_labels_by_symbol(
    clean: Mapping[str, pd.DataFrame], cfg: DirectionStateLabelerConfig
) -> dict[str, pd.DataFrame]:
    """Labels for every symbol of ``read_clean`` output (sorted by symbol)."""
    return {symbol: build_direction_labels(clean[symbol], cfg) for symbol in sorted(clean)}


CLASS_NAMES: Final = {int(state): state.name for state in DirectionState}
"""Label code -> class name (``-1: SELL_HOLD, 0: NEUTRAL, 1: BUY_HOLD``)."""
