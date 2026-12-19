"""Markdown of the paper trading report, rendered from the report JSON (no number typed here)."""

from __future__ import annotations

from typing import Any, Final

from ms_trend.evaluation.paper_trade import DISCLAIMER, STRATEGIES

_ORDER: Final = (
    "model",
    "model_raw",
    "no_rd",
    "rule_based",
    "buy_and_hold",
    "flat",
    "oracle_label",
)
_FIGURES: Final = (
    ("equity", "Portfolio equity (cumulative PnL, bps)"),
    ("costs", "Total PnL against cost per side"),
    ("days", "PnL by UTC day"),
)


def _f(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _name(name: str) -> str:
    return f"`{name}`" + (
        " (ORACLE: uses the future, upper bound)" if name == "oracle_label" else ""
    )


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out.extend("| " + " | ".join(r) + " |" for r in rows)
    return [*out, ""]


def _present(part: dict[str, Any], delay: str) -> list[str]:
    return [n for n in _ORDER if n in part["results"][delay]]


def _main_table(part: dict[str, Any], delay: str, cost: str) -> list[str]:
    header = [
        "strategy",
        "total bps",
        "per day bps",
        "hit rate %",
        "trades",
        "mean trade bars",
        "changes per 1k bars",
        "exposure %",
        "max DD bps",
        "long gross bps",
        "short gross bps",
        "cost bps",
    ]
    rows = []
    for name in _present(part, delay):
        m = part["results"][delay][name][cost]
        rows.append(
            [
                _name(name),
                _f(m["total_bps"]),
                _f(m["mean_per_day_bps"]),
                _f(m["hit_rate_pct"]),
                str(m["trades"]),
                _f(m["mean_trade_bars"]),
                _f(m["turnover_per_1000_bars"]),
                _f(m["exposure_pct"]),
                _f(m["max_drawdown_bps"]),
                _f(m["long_gross_bps"]),
                _f(m["short_gross_bps"]),
                _f(m["cost_bps"]),
            ]
        )
    return _table(header, rows)


def _cost_table(part: dict[str, Any], delay: str, costs: list[str]) -> list[str]:
    rows = [
        [_name(n), *[_f(part["results"][delay][n][c]["total_bps"]) for c in costs]]
        for n in _present(part, delay)
    ]
    return _table(["strategy", *[f"{c} bps" for c in costs]], rows)


def _day_table(part: dict[str, Any], delay: str, cost: str) -> list[str]:
    days = part["days"]
    rows = [
        [_name(n), *[_f(part["results"][delay][n][cost]["per_day_bps"][d]) for d in days]]
        for n in _present(part, delay)
    ]
    return _table(["strategy", *days], rows)


def _block_minutes(part: dict[str, Any]) -> int:
    return int(next(iter(next(iter(part["paired"].values())).values()))["block_minutes"])


def _paired_table(part: dict[str, Any]) -> list[str]:
    rows = []
    for delay, pairs in part["paired"].items():
        for key, p in pairs.items():
            rows.append(
                [
                    delay,
                    f"`{key}`",
                    str(p["n_days"]),
                    _f(p["total_diff_bps"]),
                    _f(p["mean_daily_diff_bps"]),
                    f"[{_f(p['ci_low_bps'])}, {_f(p['ci_high_bps'])}]",
                    f"[{_f(p['daily_ci_low_bps'])}, {_f(p['daily_ci_high_bps'])}] "
                    f"({p['n_days']} дневных блоков, интервал приблизительный)",
                ]
            )
    return _table(
        [
            "delay bars",
            "pair",
            "days",
            "total diff bps",
            "mean daily diff bps",
            "CI, calendar blocks",
            "CI, UTC-day blocks (secondary)",
        ],
        rows,
    )


def _part(name: str, part: dict[str, Any], report: dict[str, Any]) -> list[str]:
    cfg = report["config"]
    default = f"{cfg['fee_bps'] + cfg['slippage_bps']:g}"
    delays = [str(d) for d in cfg["entry_delay_bars"]]
    costs = [f"{c:g}" for c in cfg["cost_grid_bps"]]
    rb = part["rule_based"]
    out = [
        f"## Part `{name}`",
        "",
        f"- Window: {part['window']['start']} to {part['window']['end']} (UTC, half-open), "
        f"{len(part['days'])} days with bars: {', '.join(part['days'])}.",
        f"- Symbols: {part['symbols']}; bars: {part['bars']}; prediction rows: "
        f"{part['prediction_rows']}, of them on a bar of the window: "
        f"{part['prediction_rows_on_bars']}.",
        f"- Bars without a prediction row ({part['bars_without_signal']}) have no signal: "
        "missing signal = flat. Signals are never forward-filled.",
        f"- `no_rd` rows not scored by the control model (flat): {part['no_rd_unscored']}.",
        "- `rule_based`: "
        + (
            "included (same windows, same rows)."
            if rb["included"]
            else f"SKIPPED ({rb['reason']})."
        ),
        "",
        f"### Main rows: entry delay {delays[0]} bars, cost {default} bps per side",
        "",
        *_main_table(part, delays[0], default),
    ]
    for delay in delays[1:]:
        out += [
            f"### Entry delay {delay} bars (mimics the observed API delivery delay), "
            f"cost {default} bps per side",
            "",
            *_main_table(part, delay, default),
        ]
    out += [
        f"### Cost sensitivity: total PnL (bps), entry delay {delays[0]} bars",
        "",
        *_cost_table(part, delays[0], costs),
        f"### PnL by UTC day (bps), entry delay {delays[0]} bars, cost {default} bps per side",
        "",
        *_day_table(part, delays[0], default),
        f"### Paired differences, cost {default} bps per side",
        "",
        "Per-minute portfolio PnL differences. Primary CI: block bootstrap over calendar blocks of "
        f"{_block_minutes(part)} minutes, all symbols of a block together (as in "
        "`reports/evaluation.md`), the sum rescaled to the observed minutes and shown per day. "
        "Secondary CI: block bootstrap over UTC days. "
        f"{cfg['n_boot']} resamples, alpha {cfg['alpha']}, seed {cfg['seed']}.",
        "",
        *_paired_table(part),
    ]
    for key, caption in _FIGURES:
        out += [f"![{caption}](figures/paper-trading/{key}_{name}.png)", ""]
    return out


def render_paper_trading(report: dict[str, Any]) -> str:
    """The whole markdown of ``reports/paper-trading.md``."""
    cfg = report["config"]
    lines = [
        "# Paper trading (offline replay of saved predictions)",
        "",
        f"> **{DISCLAIMER}**",
        "",
        "## Rules (frozen in `configs/paper_trade.yaml`)",
        "",
        "- Position from a signal: BUY_HOLD long, SELL_HOLD short, NEUTRAL flat. One unit "
        "notional per symbol, no leverage, no compounding, no allocation across symbols.",
        "- Timing: the window that ends at bar t closes one bar later; the position is held over "
        "the bar after the signal bar plus the delay, and enters at its open. Bar return is open "
        "to open; a position with no contiguous next bar in the same segment is closed at that "
        "bar's close.",
        "- Missing signal = flat. A gap or a segment change closes the position.",
        f"- Cost per side = fee {cfg['fee_bps']:g} bps + slippage {cfg['slippage_bps']:g} bps, "
        "charged on every position change (a flip pays twice), and on the close at a gap and "
        "at the end of the data.",
        "- Simple returns, summed. Portfolio = equal-weight mean over the symbols with a bar at "
        "that minute. No Sharpe is shown: a few days are too few to annualise.",
        "- Hit rate: share of closed trades whose gross PnL minus the round-trip cost is positive.",
        "- No funding, no borrow cost; long and short are symmetric. Liquidity terciles are not "
        "in the saved predictions, so no tercile table.",
        "- `oracle_label` trades the true labels: an upper bound that uses the future, never a "
        "strategy. `flat` is the zero line. `buy_and_hold` closes at gaps and re-enters.",
        "",
    ]
    for name, part in report["parts"].items():
        lines += _part(name, part, report)
    lines += [
        "## Strategies",
        "",
        *_table(
            ["name", "kind", "description"],
            [[f"`{k}`", v[0], v[1]] for k, v in STRATEGIES.items()],
        ),
        f"Config hash: `{report['config_sha256']}`.",
        "",
    ]
    return "\n".join(lines)
