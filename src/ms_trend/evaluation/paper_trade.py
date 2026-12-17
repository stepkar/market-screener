"""Offline paper trading engine (F5a): positions from signals, bar returns, costs, metrics.

Pure numpy/pandas, no I/O. Timing rule (the main pitfall): the window that ends at bar ``t``
(``t`` = bar OPEN time) closes at ``t + 60 000`` ms, so the earliest executable price is the OPEN
of bar ``t + 1``. The signal of bar ``t`` is held over bar ``t + 1 + delay``:
``pos[t + 1 + delay] = f(signal[t])``. A bar return is open-to-open; a position that has no
contiguous next bar in the same segment is closed at that bar's close. A missing signal is flat.
Nothing is forward-filled and nothing is synthesised.

Bars are one frame sorted by ``(symbol, ts_ms)``; every array of a run is aligned with its rows.
"""

# ruff: noqa: RUF001

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from ms_trend.evaluation.bootstrap import (
    PANEL_BLOCK_MINUTES,
    block_bootstrap_ci,
    panel_bootstrap_ci,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt
    import pandas as pd

    from ms_trend.core.config import PaperTradeConfig

BAR_MS: Final = 60_000
DAY_MS: Final = 86_400_000
BPS: Final = 10_000.0
NOT_SCORED: Final = -128
"""``no_rd`` value of a row the control model did not score."""

DISCLAIMER: Final = (
    "Not a profitability claim. Offline replay of 5-6 days, idealized execution at the next bar "
    "open, fixed costs, no slippage model beyond a constant, no funding, no liquidity limits. "
    "Real trading is out of scope (ТЗ)."
)
STRATEGIES: Final = {
    "model": ("strategy", "shipped model (postprocessed)"),
    "model_raw": ("strategy", "model, raw argmax (no postprocess)"),
    "no_rd": ("strategy", "no-rd control model"),
    "rule_based": ("strategy", "rule-based baseline"),
    "flat": ("reference", "flat (always out of the market)"),
    "buy_and_hold": ("reference", "buy and hold"),
    "oracle_label": ("upper_bound", "ORACLE: true labels, uses the future (upper bound)"),
}
_SIGNAL_STRATEGIES: Final = ("model", "model_raw", "no_rd", "rule_based", "oracle_label")


@dataclass(frozen=True)
class BarContext:
    """Per-row facts of the bar frame that do not depend on a strategy."""

    symbols: tuple[str, ...]  # symbol_code -> name
    symbol_code: npt.NDArray[np.int64]
    ts_ms: npt.NDArray[np.int64]
    segment: npt.NDArray[np.int64]
    ret: npt.NDArray[np.float64]  # return of the bar when held
    last: npt.NDArray[np.bool_]  # no contiguous next bar: a position is closed at this close
    prev_ok: npt.NDArray[np.bool_]  # the previous row is the contiguous previous bar


@dataclass(frozen=True)
class StrategyRun:
    """Positions of one strategy at one entry delay, and what its costs depend on."""

    pos: npt.NDArray[np.int8]
    units: npt.NDArray[np.float64]  # |position change| incl. the close at a break, per bar
    changes: npt.NDArray[np.bool_]  # a position change happens at this bar


def prepare_bars(bars: pd.DataFrame) -> BarContext:
    """Contiguity and return of every bar. ``bars``: symbol, ts_ms, open, close, segment_id."""
    n = len(bars)
    cat = bars["symbol"].astype("category")
    codes = np.asarray(cat.cat.codes, dtype=np.int64)
    ts = np.asarray(bars["ts_ms"], dtype=np.int64)
    seg = np.asarray(bars["segment_id"], dtype=np.int64)
    opn = np.asarray(bars["open"], dtype=np.float64)
    cls = np.asarray(bars["close"], dtype=np.float64)
    if n and (
        np.any(codes[1:] < codes[:-1])
        or np.any((codes[1:] == codes[:-1]) & (ts[1:] <= ts[:-1]))
        or not (np.isfinite(opn).all() and np.isfinite(cls).all() and (opn > 0).all())
    ):
        msg = "bars must be sorted by (symbol, ts_ms) with finite positive prices"
        raise ValueError(msg)
    nxt = np.zeros(n, dtype=bool)
    nxt[:-1] = (codes[1:] == codes[:-1]) & (seg[1:] == seg[:-1]) & (ts[1:] - ts[:-1] == BAR_MS)
    ret = cls / opn - 1.0
    ret[:-1] = np.where(nxt[:-1], opn[1:] / opn[:-1] - 1.0, ret[:-1])
    prev_ok = np.zeros(n, dtype=bool)
    prev_ok[1:] = nxt[:-1]
    return BarContext(
        symbols=tuple(str(c) for c in cat.cat.categories),
        symbol_code=codes,
        ts_ms=ts,
        segment=seg,
        ret=ret,
        last=~nxt,
        prev_ok=prev_ok,
    )


def bar_returns(bars: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Return of each bar when held (open to open; close to open at a break)."""
    return prepare_bars(bars).ret


def positions_from_signals(
    ctx: BarContext, signal: npt.NDArray[np.int8], delay: int = 0
) -> npt.NDArray[np.int8]:
    """``pos[b] = signal[b - 1 - delay]`` if bars ``b - 1 - delay .. b`` are one contiguous run."""
    if delay < 0:
        msg = "delay must be >= 0"
        raise ValueError(msg)
    n = len(ctx.ts_ms)
    if signal.shape != (n,):
        msg = "signal must be aligned with the bars"
        raise ValueError(msg)
    k = 1 + delay
    pos = np.zeros(n, dtype=np.int8)
    if n <= k:
        return pos
    ok = (
        (ctx.symbol_code[k:] == ctx.symbol_code[:-k])
        & (ctx.segment[k:] == ctx.segment[:-k])
        & (ctx.ts_ms[k:] - ctx.ts_ms[:-k] == k * BAR_MS)
    )
    pos[k:] = np.where(ok, signal[:-k], 0)
    return pos


def costs_of(ctx: BarContext, pos: npt.NDArray[np.int8]) -> StrategyRun:
    """Cost units: |change| from the previous bar (flat after a break) plus the close at a break."""
    p = pos.astype(np.float64)
    prev = np.zeros_like(p)
    prev[1:] = np.where(ctx.prev_ok[1:], p[:-1], 0.0)
    exit_units = np.where(ctx.last, np.abs(p), 0.0)
    return StrategyRun(
        pos=pos,
        units=np.abs(p - prev) + exit_units,
        changes=(pos != prev) | (ctx.last & (pos != 0)),
    )


def align_signals(
    bars: pd.DataFrame,
    predictions: pd.DataFrame,
    column: str,
    *,
    missing: int | None = None,
) -> npt.NDArray[np.int8]:
    """Signal of each bar row from predictions (``symbol``, ``timestamp_ms``, ``column``).

    No row, or the value ``missing``, is flat (0). Duplicated prediction keys are an error.
    """
    keys = predictions[["symbol", "timestamp_ms", column]]
    if keys.duplicated(["symbol", "timestamp_ms"]).any():
        msg = "duplicated (symbol, timestamp_ms) in predictions"
        raise ValueError(msg)
    joined = (
        bars[["symbol", "ts_ms"]]
        .reset_index(drop=True)
        .merge(
            keys.rename(columns={"timestamp_ms": "ts_ms"}),
            on=["symbol", "ts_ms"],
            how="left",
            validate="one_to_one",
        )
    )
    values = joined[column].fillna(0).to_numpy(dtype=np.int64)
    if missing is not None:
        values = np.where(values == missing, 0, values)
    if not np.isin(values, (-1, 0, 1)).all():
        msg = f"{column}: signals must be -1, 0 or 1"
        raise ValueError(msg)
    return values.astype(np.int8)


def simulate(
    ctx: BarContext,
    signals: Mapping[str, npt.NDArray[np.int8]],
    delays: Sequence[int],
) -> dict[int, dict[str, StrategyRun]]:
    """Positions and cost units per delay and strategy (``flat``, ``buy_and_hold`` are added)."""
    n = len(ctx.ts_ms)
    out: dict[int, dict[str, StrategyRun]] = {}
    for delay in delays:
        runs = {
            name: costs_of(ctx, positions_from_signals(ctx, sig, delay))
            for name, sig in signals.items()
        }
        runs["flat"] = costs_of(ctx, np.zeros(n, dtype=np.int8))
        runs["buy_and_hold"] = costs_of(ctx, np.ones(n, dtype=np.int8))
        out[delay] = runs
    return out


# ------------------------------------------------------------------ metrics


def _r(x: float, digits: int = 4) -> float:
    return round(float(x), digits)


class _Panel:
    """Equal-weight aggregation over the symbols that have a bar at each minute."""

    def __init__(self, ctx: BarContext) -> None:
        self.minutes, self.inv = np.unique(ctx.ts_ms, return_inverse=True)
        self.count = np.bincount(self.inv).astype(np.float64)
        self.day_of_minute = self.minutes // DAY_MS
        self.days, self.day_inv = np.unique(self.day_of_minute, return_inverse=True)

    def mean(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.asarray(np.bincount(self.inv, weights=x) / self.count, dtype=np.float64)

    def per_day(self, port: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.asarray(np.bincount(self.day_inv, weights=port), dtype=np.float64)


def _trade_gross(
    ctx: BarContext, run: StrategyRun
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Gross return and length of each trade (a run of one non-zero position without a break)."""
    pos = run.pos
    n = len(pos)
    start = np.zeros(n, dtype=bool)
    start[:1] = pos[:1] != 0
    start[1:] = (pos[1:] != 0) & (~ctx.prev_ok[1:] | (pos[1:] != pos[:-1]))
    nz = np.flatnonzero(pos != 0)
    if nz.size == 0:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    trade_id = np.cumsum(start)[nz] - 1
    n_trades = int(trade_id[-1]) + 1
    gross = np.bincount(trade_id, weights=pos[nz] * ctx.ret[nz], minlength=n_trades)
    length = np.bincount(trade_id, minlength=n_trades).astype(np.int64)
    return np.asarray(gross, dtype=np.float64), length


def _max_drawdown(equity_bps: npt.NDArray[np.float64]) -> float:
    curve = np.concatenate([[0.0], equity_bps])
    return float(np.max(np.maximum.accumulate(curve) - curve))


def _day_names(days: npt.NDArray[np.int64]) -> list[str]:
    return [str(np.datetime64(int(d), "D")) for d in days]


def summarize(
    ctx: BarContext,
    runs: Mapping[int, Mapping[str, StrategyRun]],
    cfg: PaperTradeConfig,
) -> dict[str, Any]:
    """Metrics, per-day series, 5-min equity curves, per-symbol PnL and paired CIs (JSON-ready)."""
    panel = _Panel(ctx)
    n_bars = len(ctx.ts_ms)
    day_names = _day_names(panel.days)
    default = cfg.default_cost_bps
    grid = cfg.cost_grid_bps
    step = cfg.equity_step_min * BAR_MS
    sample = np.flatnonzero(panel.minutes % step == 0)
    results: dict[str, Any] = {}
    equity: dict[str, Any] = {}
    per_symbol: dict[str, Any] = {}
    daily: dict[int, dict[str, npt.NDArray[np.float64]]] = {}
    minute_bps: dict[int, dict[str, npt.NDArray[np.float64]]] = {}
    n_sym = len(ctx.symbols)
    for delay, by_name in runs.items():
        results[str(delay)] = {}
        equity[str(delay)] = {}
        per_symbol[str(delay)] = {}
        daily[delay] = {}
        minute_bps[delay] = {}
        for name, run in by_name.items():
            gross_bar = run.pos * ctx.ret
            gross, length = _trade_gross(ctx, run)
            fixed = {
                "trades": len(gross),
                "mean_trade_bars": _r(float(length.mean()), 2) if len(length) else None,
                "turnover_per_1000_bars": _r(1000.0 * float(run.changes.sum()) / max(n_bars, 1), 2),
                "exposure_pct": _r(100.0 * float((run.pos != 0).mean()) if n_bars else 0.0, 2),
                "long_gross_bps": _r(
                    BPS * panel.mean(np.where(run.pos > 0, gross_bar, 0.0)).sum(), 3
                ),
                "short_gross_bps": _r(
                    BPS * panel.mean(np.where(run.pos < 0, gross_bar, 0.0)).sum(), 3
                ),
            }
            results[str(delay)][name] = {}
            equity[str(delay)][name] = {}
            for cost in grid:
                c = cost / BPS
                port = panel.mean(gross_bar - run.units * c)
                eq_bps = np.cumsum(port) * BPS
                total = float(eq_bps[-1]) if len(eq_bps) else 0.0
                day_bps = panel.per_day(port) * BPS
                net = gross - 2.0 * c
                results[str(delay)][name][f"{cost:g}"] = {
                    **fixed,
                    "total_bps": _r(total, 3),
                    "mean_per_day_bps": _r(total / max(len(day_bps), 1), 3),
                    "hit_rate_pct": _r(100.0 * float((net > 0).mean()), 2) if len(net) else None,
                    "max_drawdown_bps": _r(_max_drawdown(eq_bps), 3),
                    "cost_bps": _r(BPS * panel.mean(run.units * c).sum(), 3),
                    "per_day_bps": {d: _r(v, 3) for d, v in zip(day_names, day_bps, strict=True)},
                }
                equity[str(delay)][name][f"{cost:g}"] = [_r(v, 3) for v in eq_bps[sample]]
                if cost == default:
                    daily[delay][name] = day_bps
                    minute_bps[delay][name] = port * BPS
                    sym_bps = (
                        np.bincount(
                            ctx.symbol_code, weights=gross_bar - run.units * c, minlength=n_sym
                        )
                        * BPS
                    )
                    per_symbol[str(delay)][name] = {
                        s: _r(v, 3) for s, v in zip(ctx.symbols, sym_bps, strict=True)
                    }
    paired: dict[str, Any] = {}
    for delay in runs:
        paired[str(delay)] = {
            f"model_vs_{ref}": _paired(
                daily[delay]["model"],
                daily[delay][ref],
                minute_bps[delay]["model"] - minute_bps[delay][ref],
                panel,
                cfg,
            )
            for ref in ("buy_and_hold", "flat")
        }
    return {
        "days": day_names,
        "bars": n_bars,
        "equity": {
            "step_min": cfg.equity_step_min,
            "ts_ms": [int(t) for t in panel.minutes[sample]],
            "curves": equity,
        },
        "results": results,
        "per_symbol_bps": per_symbol,
        "paired": paired,
    }


def _paired(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    minute_diff: npt.NDArray[np.float64],
    panel: _Panel,
    cfg: PaperTradeConfig,
) -> dict[str, Any]:
    """Mean daily difference ``a - b`` (bps): 60-minute block CI (primary), UTC-day CI (secondary).

    The primary CI resamples calendar blocks of ``minute_diff`` (``panel_bootstrap_ci``, the
    blocks of ``reports/evaluation.md``); a replicate's sum is rescaled to the observed number of
    minutes, then divided by the number of days.
    """
    diff = a - b
    n_days = len(diff)
    scale = len(minute_diff) / max(n_days, 1)
    hourly = panel_bootstrap_ci(
        lambda x: float(np.mean(x)) * scale,
        [minute_diff],
        timestamps_ms=panel.minutes,
        block_minutes=PANEL_BLOCK_MINUTES,
        n_boot=cfg.n_boot,
        alpha=cfg.alpha,
        seed=cfg.seed,
    )
    daily = block_bootstrap_ci(
        lambda x: float(np.mean(x)),
        [diff],
        block_len=1,
        n_boot=cfg.n_boot,
        alpha=cfg.alpha,
        seed=cfg.seed,
    )

    def val(x: float | None) -> float | None:
        return None if x is None or not math.isfinite(x) else _r(x, 3)

    return {
        "n_days": n_days,
        "total_diff_bps": _r(float(diff.sum()), 3),
        "mean_daily_diff_bps": val(hourly.point),
        "block_minutes": PANEL_BLOCK_MINUTES,
        "n_blocks": len(np.unique(panel.minutes // (PANEL_BLOCK_MINUTES * BAR_MS))),
        "ci_low_bps": val(hourly.low),
        "ci_high_bps": val(hourly.high),
        "daily_ci_low_bps": val(daily.low),
        "daily_ci_high_bps": val(daily.high),
        "n_boot": cfg.n_boot,
        "alpha": cfg.alpha,
    }
