"""Window feature builder v1 (Arch. §6.1, ADR-2): one pure function of a window.

``build_window_features(windows (..., L, 6) float64, end_ts_ms (...,) int64) -> (..., F) float32``.
Offline (``SymbolWindows.gather`` chunks) and online (``ValidatedWindow.as_batch``) call exactly
this function, so train/serve parity holds by construction.

Rules (Arch. §6.1, v3):

* The feature at ``t`` reads only the last ``window_length + rd_lag_bars`` rows of the window
  (no centered windows, no look-ahead, no whole-period statistics). Every row is a minute.
* Only scale-free quantities: log-returns, ratios, z-scores. ``log1p(volume)``. Prices in
  absolute units never enter.
* ``rd_value`` is an intraday cumulative indicator reset at 00:00 UTC. Its step on a row with
  ``ts % 86_400_000 == 0`` is masked to 0 in every difference, slope and correlation; level
  features use the cumulative sum of the masked steps. ``minutes_since_utc_midnight`` and
  ``rd_rows_since_reset`` tell the model where in the day it is. ``rd_lag_bars=k`` moves the whole
  rd block (including the close used for its correlation) ``k`` rows into the past.
* Divisions by a volatility use ``max(sigma, eps)``; zero variance gives correlation 0, a flat
  window gives finite values (nothing is ever ``log(0)`` or ``x/0``).
* Everything is computed in float64 on contiguous per-column copies (so the memory layout of
  the input cannot change the summation order) and cast to float32 last.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from ms_trend.core.config import FeatureSetConfig
from ms_trend.core.types import DS_COLUMNS, LOOKBACK_STEPS

if TYPE_CHECKING:
    from collections.abc import Callable

Array = np.ndarray[Any, Any]

STEP_MS: Final = 60_000
DAY_MS: Final = 86_400_000
HOUR_MS: Final = 3_600_000
MINUTES_PER_DAY: Final = 1440
MIN_WINDOW_LENGTH: Final = 3
BUILDER_VERSION: Final = 1
"""Bump on any change of the maths (it is part of ``schema_hash``)."""

EPS_SIGMA: Final = 1e-6
"""Floor of a log-return sigma (0.01 bp)."""
EPS_VALUE: Final = 1e-9
"""Floor of a z-score denominator for rd and log volume."""
EPS_VARIANCE: Final = 1e-24
"""Below this variance a correlation is 0."""
EPS_SSE: Final = 1e-16
"""Below this total sum of squares of ``log close`` the window counts as flat."""
T_CLIP: Final = 50.0
"""Clip of the OLS t-statistic (a perfect fit has an infinite one)."""
Z_CLIP: Final = 100.0
"""Clip of the wick distances in sigma (a wick over flat closes divides by the sigma floor)."""

GROUP_ORDER: Final = (
    "returns",
    "volatility",
    "trend",
    "position",
    "candle",
    "volume",
    "rd_value",
    "time",
)
CONSTANTS: Final = {
    "eps_sigma": EPS_SIGMA,
    "eps_value": EPS_VALUE,
    "eps_variance": EPS_VARIANCE,
    "eps_sse": EPS_SSE,
    "t_clip": T_CLIP,
    "z_clip": Z_CLIP,
    "step_ms": STEP_MS,
    "day_ms": DAY_MS,
}

_COL: Final = {name: i for i, name in enumerate(DS_COLUMNS)}
_BPS: Final = 1e4
_MIN_NDIM: Final = 2
_CANDLE_BARS: Final = 5
_ATR_BARS: Final = 14
_LN2: Final = math.log(2.0)
_RD_DIFF_LAGS: Final = (1, 5, 10)
_ANGLE: Final = 2.0 * math.pi * np.arange(MINUTES_PER_DAY, dtype=np.float64) / MINUTES_PER_DAY
_SIN_TABLE: Final = np.sin(_ANGLE)
_COS_TABLE: Final = np.cos(_ANGLE)


@dataclass(frozen=True)
class FeatureSpec:
    """One output column; ``lookback`` = rows from the window end that the column reads."""

    name: str
    group: str
    description: str
    columns: tuple[str, ...]
    lookback: int
    uses_end_ts: bool = False


@dataclass(frozen=True)
class _Feature:
    spec: FeatureSpec
    compute: Callable[[_Ctx], Array]


def _pick(base: tuple[int, ...], limit: int) -> tuple[int, ...]:
    """The ``base`` values below ``limit`` plus ``limit`` itself, ascending."""
    return tuple(sorted({b for b in base if b < limit} | {limit}))


def _std(x: Array) -> Array:
    """Population std over the last axis."""
    centered = x - x.mean(axis=-1, keepdims=True)
    return np.sqrt((centered * centered).mean(axis=-1))


def _safe_div(num: Array, den: Array, default: float) -> Array:
    ok = den > 0
    return np.where(ok, num / np.where(ok, den, 1.0), default)


def _ols(y: Array, n: int) -> tuple[Array, Array, Array]:
    """OLS of the last ``n`` points on ``0..n-1``: slope, residual SS, total SS."""
    tail = y[:, -n:]
    xc = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    sxx = n * (n * n - 1) / 12.0
    yc = tail - tail.mean(axis=-1, keepdims=True)
    beta = (xc * yc).sum(axis=-1) / sxx
    resid = yc - beta[:, None] * xc
    return beta, (resid * resid).sum(axis=-1), (yc * yc).sum(axis=-1)


def _corr(a: Array, b: Array) -> Array:
    """Pearson correlation over the last axis; 0 where either series is constant."""
    ac = a - a[:, -1:]
    bc = b - b[:, -1:]
    ac = ac - ac.mean(axis=-1, keepdims=True)
    bc = bc - bc.mean(axis=-1, keepdims=True)
    va = (ac * ac).mean(axis=-1)
    vb = (bc * bc).mean(axis=-1)
    ok = (va > EPS_VARIANCE) & (vb > EPS_VARIANCE)
    corr = (ac * bc).mean(axis=-1) / np.sqrt(np.where(ok, va * vb, 1.0))
    return np.where(ok, np.clip(corr, -1.0, 1.0), 0.0)


@lru_cache(maxsize=32)
def _ema_weights(span: int, length: int) -> Array:
    """Weights of ``ema_{T-1}`` with ``ema_0 = x_0`` and ``alpha = 2 / (span + 1)``."""
    alpha = 2.0 / (span + 1.0)
    weights = [(1.0 - alpha) ** (length - 1)]
    weights += [alpha * (1.0 - alpha) ** (length - 1 - i) for i in range(1, length)]
    out = np.array(weights, dtype=np.float64)
    out.setflags(write=False)
    return out


class _Ctx:
    """Per-call inputs and lazily computed shared series (all float64, contiguous, ``(N, ...)``)."""

    def __init__(self, cfg: FeatureSetConfig, windows: Array, end_ts: Array) -> None:
        self.cfg = cfg
        self.lf = cfg.window_length
        self.nr = self.lf - 1
        self.end_ts = end_ts
        length = windows.shape[1]
        lag = cfg.rd_lag_bars

        def column(name: str, lagged: int = 0) -> Array:
            return np.ascontiguousarray(
                windows[:, length - self.lf - lagged : length - lagged, _COL[name]]
            )

        self.o = column("open")
        self.h = column("high")
        self.low = column("low")
        self.c = column("close")
        self.v = column("volume")
        self.rd = column("rd_value", lag)
        self.c_rd = column("close", lag)
        self._memo: dict[str, Array] = {}
        self._ols: dict[int, tuple[Array, Array, Array]] = {}

    def cached(self, key: str, make: Callable[[], Array]) -> Array:
        value = self._memo.get(key)
        if value is None:
            value = self._memo[key] = make()
        return value

    @property
    def lc(self) -> Array:
        return self.cached("lc", lambda: np.log(self.c))

    @property
    def r(self) -> Array:
        return self.cached("r", lambda: self.lc[:, 1:] - self.lc[:, :-1])

    @property
    def sig(self) -> Array:
        return self.cached("sig", lambda: np.maximum(_std(self.r), EPS_SIGMA))

    def r_std(self, n: int) -> Array:
        return self.cached(f"r_std_{n}", lambda: _std(self.r[:, -n:]))

    def ols_lc(self, n: int) -> tuple[Array, Array, Array]:
        """OLS of the last ``n`` points of ``log close``: slope, residual SS, total SS."""
        found = self._ols.get(n)
        if found is None:
            found = self._ols[n] = _ols(self.lc, n)
        return found

    @property
    def lv(self) -> Array:
        return self.cached("lv", lambda: np.log1p(self.v))

    @property
    def lv_c(self) -> Array:
        """``log1p(volume)`` relative to its last value (exact zero for a constant series)."""
        return self.cached("lv_c", lambda: self.lv - self.lv[:, -1:])

    @property
    def r_rd(self) -> Array:
        def make() -> Array:
            lc_rd = np.log(self.c_rd)
            return lc_rd[:, 1:] - lc_rd[:, :-1]

        return self.cached("r_rd", make)

    @property
    def end_rd(self) -> Array:
        return self.cached(
            "end_rd", lambda: self.end_ts - np.int64(self.cfg.rd_lag_bars) * np.int64(STEP_MS)
        )

    @property
    def rd_step(self) -> Array:
        """``Delta rd`` with the 00:00 UTC step masked to 0, ``(N, L_f - 1)``."""

        def make() -> Array:
            offsets = (np.arange(self.lf, dtype=np.int64) - (self.lf - 1)) * np.int64(STEP_MS)
            rows_ts = self.end_rd[:, None] + offsets[None, :]
            reset = (rows_ts[:, 1:] % (np.int64(self.cfg.rd_mask_hours) * HOUR_MS)) == 0
            return np.where(reset, 0.0, self.rd[:, 1:] - self.rd[:, :-1])

        return self.cached("rd_step", make)

    @property
    def rd_level(self) -> Array:
        """Cumulative masked rd steps (0 at the first row), ``(N, L_f)``."""

        def make() -> Array:
            steps = self.rd_step
            return np.concatenate(
                [np.zeros((steps.shape[0], 1)), np.cumsum(steps, axis=-1)], axis=-1
            )

        return self.cached("rd_level", make)

    @property
    def rd_sigma(self) -> Array:
        return self.cached("rd_sigma", lambda: np.maximum(_std(self.rd_step), EPS_VALUE))


# --------------------------------------------------------------------------- group definitions


def _f(  # noqa: PLR0913, PLR0917  # one spec field per argument
    name: str,
    group: str,
    description: str,
    columns: tuple[str, ...],
    lookback: int,
    compute: Callable[[_Ctx], Array],
    *,
    uses_end_ts: bool = False,
) -> _Feature:
    return _Feature(FeatureSpec(name, group, description, columns, lookback, uses_end_ts), compute)


def _returns(cfg: FeatureSetConfig) -> list[_Feature]:
    def make(n: int) -> _Feature:
        def compute(c: _Ctx) -> Array:
            net: Array = c.lc[:, -1] - c.lc[:, -1 - n]
            return net / (c.sig * math.sqrt(n))

        return _f(
            f"ret_z_{n}",
            "returns",
            f"log return over {n} bars / (window sigma of 1-bar log returns * sqrt({n}))",
            ("close",),
            cfg.window_length,  # the sigma reads the whole window
            compute,
        )

    return [make(n) for n in _pick((1, 2, 3, 5, 10, 20), cfg.window_length - 1)]


def _volatility(cfg: FeatureSetConfig) -> list[_Feature]:
    nr = cfg.window_length - 1
    windows = _pick((10, 20), nr)
    short, long = windows[0], windows[-1]
    atr_n = min(_ATR_BARS, nr)
    out: list[_Feature] = []

    def std_feature(n: int) -> _Feature:
        return _f(
            f"vol_std_{n}_bps",
            "volatility",
            f"std of the last {n} 1-bar log returns, bps",
            ("close",),
            n + 1,
            lambda c: _BPS * c.r_std(n),
        )

    out.extend(std_feature(n) for n in windows)
    out.append(
        _f(
            f"vol_ratio_{short}_{long}",
            "volatility",
            f"std of the last {short} returns / max(std of the last {long}, eps)",
            ("close",),
            long + 1,
            lambda c: c.r_std(short) / np.maximum(c.r_std(long), EPS_SIGMA),
        )
    )

    def parkinson(c: _Ctx) -> Array:
        spread = np.log(c.h / c.low)
        return _BPS * np.sqrt((spread * spread).mean(axis=-1) / (4.0 * _LN2))

    out.append(
        _f(
            "parkinson_bps",
            "volatility",
            "Parkinson volatility from high/low over the window, bps",
            ("high", "low"),
            cfg.window_length,
            parkinson,
        )
    )

    def atr(c: _Ctx) -> Array:
        prev = c.c[:, :-1]
        high, low = c.h[:, 1:], c.low[:, 1:]
        true_range = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
        mean_range: Array = true_range[:, -atr_n:].mean(axis=-1)
        return _BPS * mean_range / c.c[:, -1]

    out.append(
        _f(
            f"atr_{atr_n}_bps",
            "volatility",
            f"mean true range of the last {atr_n} bars / last close, bps",
            ("high", "low", "close"),
            atr_n + 1,
            atr,
        )
    )
    return out


def _trend(cfg: FeatureSetConfig) -> list[_Feature]:
    lf, nr = cfg.window_length, cfg.window_length - 1
    out: list[_Feature] = []

    def slope(n: int) -> _Feature:
        return _f(
            f"trend_slope_z_{n}",
            "trend",
            f"OLS slope of log close over the last {n} bars / window sigma",
            ("close",),
            lf,  # the sigma reads the whole window
            lambda c: c.ols_lc(n)[0] / c.sig,
        )

    def tstat(n: int) -> _Feature:
        def compute(c: _Ctx) -> Array:
            beta, ssr, sst = c.ols_lc(n)
            sxx = n * (n * n - 1) / 12.0
            se = np.sqrt(np.maximum(ssr, 0.0) / (n - 2) / sxx)
            t = np.clip(beta / np.maximum(se, EPS_VALUE), -T_CLIP, T_CLIP)
            return np.where(sst > EPS_SSE, t, 0.0)

        return _f(
            f"trend_tstat_{n}",
            "trend",
            f"t-statistic of the OLS slope of log close over {n} bars, clipped to +-{T_CLIP:g}",
            ("close",),
            n,
            compute,
        )

    def r2(n: int) -> _Feature:
        def compute(c: _Ctx) -> Array:
            beta, _, sst = c.ols_lc(n)
            sxx = n * (n * n - 1) / 12.0
            share = _safe_div(beta * beta * sxx, np.where(sst > EPS_SSE, sst, 0.0), 0.0)
            return np.clip(share, 0.0, 1.0)

        return _f(
            f"trend_r2_{n}",
            "trend",
            f"R^2 of the OLS fit of log close over {n} bars (0 for a flat window)",
            ("close",),
            n,
            compute,
        )

    def efficiency(n: int) -> _Feature:
        def compute(c: _Ctx) -> Array:
            net = np.abs(c.lc[:, -1] - c.lc[:, -1 - n])
            path = np.abs(c.r[:, -n:]).sum(axis=-1)
            return _safe_div(net, path, 0.0)

        return _f(
            f"trend_er_{n}",
            "trend",
            f"efficiency ratio |net move| / sum |step| over the last {n} returns",
            ("close",),
            n + 1,
            compute,
        )

    def up_share(n: int) -> _Feature:
        return _f(
            f"trend_up_share_{n}",
            "trend",
            f"share of the last {n} returns that are positive",
            ("close",),
            n + 1,
            lambda c: (c.r[:, -n:] > 0).mean(axis=-1),
        )

    for n in (m for m in _pick((10, 20), lf) if m >= MIN_WINDOW_LENGTH):
        out += [slope(n), tstat(n), r2(n)]
    out += [efficiency(n) for n in _pick((10, 20), nr)]

    def ema_diff(c: _Ctx) -> Array:
        rel = c.lc - c.lc[:, -1:]
        fast = (rel * _ema_weights(5, lf)).sum(axis=-1)
        slow = (rel * _ema_weights(20, lf)).sum(axis=-1)
        spread: Array = fast - slow
        return spread / c.sig

    out.append(
        _f(
            "trend_ema_diff_5_20_z",
            "trend",
            "(EMA5 - EMA20) of log close, EMA seeded with the first window row, / window sigma",
            ("close",),
            lf,
            ema_diff,
        )
    )
    out += [up_share(n) for n in _pick((10,), nr)]
    return out


def _position(cfg: FeatureSetConfig) -> list[_Feature]:
    lf = cfg.window_length

    def stoch(n: int) -> _Feature:
        def compute(c: _Ctx) -> Array:
            top = c.h[:, -n:].max(axis=-1)
            bottom = c.low[:, -n:].min(axis=-1)
            return _safe_div(c.c[:, -1] - bottom, top - bottom, 0.5)

        return _f(
            f"stoch_k_{n}",
            "position",
            f"stochastic %K over the last {n} bars (0.5 when the range is 0)",
            ("high", "low", "close"),
            n,
            compute,
        )

    out = [stoch(n) for n in _pick((14,), lf)]
    out.append(
        _f(
            "dist_high_z",
            "position",
            f"log(window max high / last close) / window sigma, capped at {Z_CLIP:g}",
            ("high", "close"),
            lf,
            lambda c: np.minimum(np.log(c.h.max(axis=-1) / c.c[:, -1]) / c.sig, Z_CLIP),
        )
    )
    out.append(
        _f(
            "dist_low_z",
            "position",
            f"log(last close / window min low) / window sigma, capped at {Z_CLIP:g}",
            ("low", "close"),
            lf,
            lambda c: np.minimum(np.log(c.c[:, -1] / c.low.min(axis=-1)) / c.sig, Z_CLIP),
        )
    )
    out.append(
        _f(
            "drawdown_z",
            "position",
            "(max log close - last log close) / window sigma",
            ("close",),
            lf,
            lambda c: (c.lc.max(axis=-1) - c.lc[:, -1]) / c.sig,
        )
    )
    return out


def _candle_ratios(c: _Ctx, m: int) -> tuple[Array, Array, Array]:
    o, h, low, close = (a[:, -m:] for a in (c.o, c.h, c.low, c.c))
    span = h - low
    body = _safe_div(close - o, span, 0.0)
    upper = _safe_div(h - np.maximum(o, close), span, 0.0)
    lower = _safe_div(np.minimum(o, close) - low, span, 0.0)
    return body, upper, lower


def _candle(cfg: FeatureSetConfig) -> list[_Feature]:
    m = min(_CANDLE_BARS, cfg.window_length)
    cols = ("open", "high", "low", "close")
    out: list[_Feature] = []
    for index, (name, text) in enumerate(
        (
            ("body", "signed body (close - open) / (high - low)"),
            ("upper_wick", "upper wick (high - max(open, close)) / (high - low)"),
            ("lower_wick", "lower wick (min(open, close) - low) / (high - low)"),
        )
    ):

        def last(c: _Ctx, i: int = index) -> Array:
            return _candle_ratios(c, 1)[i][:, -1]

        def mean(c: _Ctx, i: int = index) -> Array:
            return _candle_ratios(c, m)[i].mean(axis=-1)

        out.append(_f(f"candle_{name}_last", "candle", f"{text}, last bar", cols, 1, last))
        out.append(
            _f(f"candle_{name}_mean{m}", "candle", f"{text}, mean of {m} bars", cols, m, mean)
        )
    return out


def _volume(cfg: FeatureSetConfig) -> list[_Feature]:
    lf, nr = cfg.window_length, cfg.window_length - 1

    def z_last(c: _Ctx) -> Array:
        return -c.lv_c.mean(axis=-1) / np.maximum(_std(c.lv_c), EPS_VALUE)

    def slope(c: _Ctx) -> Array:
        beta, _, _ = _ols(c.lv_c, lf)
        return beta / np.maximum(_std(c.lv_c), EPS_VALUE)

    def signed(n: int) -> _Feature:
        def compute(c: _Ctx) -> Array:
            volume = c.v[:, -n:]
            flow = (np.sign(c.r[:, -n:]) * volume).sum(axis=-1)
            return _safe_div(flow, volume.sum(axis=-1), 0.0)

        return _f(
            f"signed_volume_{n}",
            "volume",
            f"sum(sign(return) * volume) / sum(volume) over the last {n} bars (0 without volume)",
            ("close", "volume"),
            n + 1,
            compute,
        )

    out = [
        _f(
            "volume_z_last",
            "volume",
            "z-score of the last log1p(volume) within the window",
            ("volume",),
            lf,
            z_last,
        ),
        _f(
            "volume_slope_z",
            "volume",
            "OLS slope of log1p(volume) over the window / its std",
            ("volume",),
            lf,
            slope,
        ),
    ]
    out += [signed(n) for n in _pick((10,), nr)]
    out += [
        _f(
            "volume_absret_corr",
            "volume",
            "correlation of log1p(volume) and |1-bar log return| (0 for a constant series)",
            ("close", "volume"),
            lf,
            lambda c: _corr(c.lv[:, 1:], np.abs(c.r)),
        ),
        _f(
            "zero_volume_share",
            "volume",
            "share of window bars with volume == 0",
            ("volume",),
            lf,
            lambda c: (c.v == 0).mean(axis=-1),
        ),
        _f(
            "flat_close_share",
            "volume",
            "share of window returns equal to 0 (close unchanged)",
            ("close",),
            lf,
            lambda c: (c.r == 0).mean(axis=-1),
        ),
    ]
    return out


def _rd_value(cfg: FeatureSetConfig) -> list[_Feature]:
    lf, nr, lag = cfg.window_length, cfg.window_length - 1, cfg.rd_lag_bars
    span = lf + lag
    cols = ("rd_value", "close")

    def level_z(c: _Ctx) -> Array:
        rel = c.rd_level - c.rd_level[:, -1:]
        return -rel.mean(axis=-1) / np.maximum(_std(rel), EPS_VALUE)

    def diff(n: int) -> _Feature:
        def compute(c: _Ctx) -> Array:
            move: Array = c.rd_level[:, -1] - c.rd_level[:, -1 - n]
            return move / (c.rd_sigma * math.sqrt(n))

        return _f(
            f"rd_diff_{n}_z",
            "rd_value",
            f"rd change over {n} bars (00:00 UTC step masked) / (step std * sqrt({n}))",
            ("rd_value",),
            span,
            compute,
        )

    def range_pos(c: _Ctx) -> Array:
        level = c.rd_level
        low = level.min(axis=-1)
        return _safe_div(level[:, -1] - low, level.max(axis=-1) - low, 0.5)

    def rows_since_reset(c: _Ctx) -> Array:
        since = (c.end_rd % DAY_MS) // STEP_MS
        rows: Array = np.minimum(lf, since + 1)
        return rows / lf

    def minutes_since_midnight(c: _Ctx) -> Array:
        return ((c.end_ts % DAY_MS) // STEP_MS) / MINUTES_PER_DAY

    out = [
        _f(
            "rd_last",
            "rd_value",
            "last rd_value (lagged by rd_lag_bars)",
            ("rd_value",),
            lag + 1,
            lambda c: c.rd[:, -1],
        ),
        _f(
            "rd_level_z",
            "rd_value",
            "z-score of the last masked-cumulative rd level within the window",
            ("rd_value",),
            span,
            level_z,
        ),
    ]
    out += [diff(n) for n in _RD_DIFF_LAGS if n <= nr]
    out += [
        _f(
            "rd_slope_z",
            "rd_value",
            "OLS slope of the masked-cumulative rd level over the window / step std",
            ("rd_value",),
            span,
            lambda c: _ols(c.rd_level, lf)[0] / c.rd_sigma,
        ),
        _f(
            "rd_range_pos",
            "rd_value",
            "position of the last rd level in the window range (0.5 when the range is 0)",
            ("rd_value",),
            span,
            range_pos,
        ),
        _f(
            "rd_ret_corr",
            "rd_value",
            "correlation of the masked rd step and the 1-bar log return",
            cols,
            span,
            lambda c: _corr(c.rd_step, c.r_rd),
        ),
        _f(
            "minutes_since_utc_midnight",
            "rd_value",
            "minutes since 00:00 UTC of the window end / 1440",
            (),
            1,
            minutes_since_midnight,
            uses_end_ts=True,
        ),
        _f(
            "rd_rows_since_reset",
            "rd_value",
            "min(L_f, minutes since 00:00 UTC of the last rd row + 1) / L_f",
            (),
            lag + 1,
            rows_since_reset,
            uses_end_ts=True,
        ),
    ]
    return out


def _time(cfg: FeatureSetConfig) -> list[_Feature]:
    del cfg

    def minute_of_day(c: _Ctx) -> Array:
        return (c.end_ts % DAY_MS) // STEP_MS

    return [
        _f(
            "time_of_day_sin",
            "time",
            "sin(2 pi * minute of the UTC day / 1440) of the window end",
            (),
            1,
            lambda c: _SIN_TABLE[minute_of_day(c)],
            uses_end_ts=True,
        ),
        _f(
            "time_of_day_cos",
            "time",
            "cos(2 pi * minute of the UTC day / 1440) of the window end",
            (),
            1,
            lambda c: _COS_TABLE[minute_of_day(c)],
            uses_end_ts=True,
        ),
    ]


_GROUPS: Final = {
    "returns": _returns,
    "volatility": _volatility,
    "trend": _trend,
    "position": _position,
    "candle": _candle,
    "volume": _volume,
    "rd_value": _rd_value,
    "time": _time,
}


# --------------------------------------------------------------------------- public API


def default_config() -> FeatureSetConfig:
    """The ``configs/features/window_v1.yaml`` feature set (all groups but ``time``)."""
    return FeatureSetConfig(groups=tuple(g for g in GROUP_ORDER if g != "time"))


def check_config(config: FeatureSetConfig) -> None:
    """Raise ``ValueError`` if the builder cannot serve ``config`` on a 64-row window."""
    if config.window_length < MIN_WINDOW_LENGTH:
        msg = f"window_length must be >= {MIN_WINDOW_LENGTH}"
        raise ValueError(msg)
    if min_rows(config) > LOOKBACK_STEPS:
        msg = f"window_length + rd_lag_bars must be <= {LOOKBACK_STEPS}"
        raise ValueError(msg)


@lru_cache(maxsize=16)
def _features(config: FeatureSetConfig) -> tuple[_Feature, ...]:
    check_config(config)
    found = [f for g in GROUP_ORDER if g in config.groups for f in _GROUPS[g](config)]
    names = [f.spec.name for f in found]
    if len(set(names)) != len(names):
        msg = "duplicate feature names"
        raise ValueError(msg)
    return tuple(found)


def feature_specs(config: FeatureSetConfig | None = None) -> tuple[FeatureSpec, ...]:
    """Output columns in order (the source of ``feature-schema.json``)."""
    return tuple(f.spec for f in _features(config or default_config()))


def feature_names(config: FeatureSetConfig | None = None) -> tuple[str, ...]:
    """Output column names in order."""
    return tuple(s.name for s in feature_specs(config))


def min_rows(config: FeatureSetConfig) -> int:
    """Window rows (from the end) the builder needs: ``window_length + rd_lag_bars``."""
    return config.window_length + config.rd_lag_bars


def _checked_inputs(
    windows: Array, end_ts_ms: Array, config: FeatureSetConfig
) -> tuple[Array, Array, tuple[int, ...]]:
    w = np.asarray(windows, dtype=np.float64)
    if w.ndim < _MIN_NDIM or w.shape[-1] != len(DS_COLUMNS):
        msg = f"windows must have shape (..., L, {len(DS_COLUMNS)}), got {w.shape}"
        raise ValueError(msg)
    length = w.shape[-2]
    need = min_rows(config)
    if length < need:
        msg = f"window has {length} rows, the feature set needs {need}"
        raise ValueError(msg)
    lead = w.shape[:-2]
    ts = np.asarray(end_ts_ms)
    if ts.dtype.kind not in "iu":
        msg = "end_ts_ms must be integer milliseconds"
        raise ValueError(msg)
    if (ts % STEP_MS != 0).any():
        msg = "end_ts_ms must be a whole minute (the 00:00 UTC mask needs aligned timestamps)"
        raise ValueError(msg)
    if ts.shape != lead:
        msg = f"end_ts_ms shape {ts.shape} does not match windows {lead}"
        raise ValueError(msg)
    flat = w.reshape(-1, length, len(DS_COLUMNS))
    used = flat[:, length - need :, :]
    if not np.isfinite(used).all():
        msg = "windows contain NaN or infinity"
        raise ValueError(msg)
    prices = used[:, :, _COL["open"] : _COL["close"] + 1]
    if (prices <= 0).any() or (used[:, :, _COL["volume"]] < 0).any():
        msg = "windows need positive prices and non-negative volume"
        raise ValueError(msg)
    return flat, ts.astype(np.int64).reshape(-1), lead


def compute_window_features(
    windows: Array, end_ts_ms: Array, config: FeatureSetConfig | None = None
) -> Array:
    """The float64 feature matrix ``(..., F)`` that ``build_window_features`` rounds to float32."""
    cfg = config or default_config()
    flat, ts, lead = _checked_inputs(windows, end_ts_ms, cfg)
    features = _features(cfg)
    ctx = _Ctx(cfg, flat, ts)
    out = np.empty((flat.shape[0], len(features)), dtype=np.float64)
    for j, feature in enumerate(features):
        out[:, j] = feature.compute(ctx)
    return out.reshape(*lead, len(features))


def build_window_features(
    windows: Array, end_ts_ms: Array, config: FeatureSetConfig | None = None
) -> Array:
    """Features of windows ``(..., L, 6)`` (``DS_COLUMNS`` order) ending at ``end_ts_ms``.

    ``end_ts_ms`` is the open time (ms, UTC) of each window's last row. Returns ``(..., F)``
    float32, C-contiguous; raises ``ValueError`` for malformed input and for any non-finite
    result (a bug, never a value).
    """
    result = compute_window_features(windows, end_ts_ms, config).astype(np.float32)
    if not np.isfinite(result).all():
        msg = "non-finite feature value"
        raise ValueError(msg)
    return np.ascontiguousarray(result)
