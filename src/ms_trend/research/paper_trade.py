"""``ms-trend research paper-trade``: replay saved predictions through the paper trading engine.

Reads saved predictions (``runs/.../*_predictions.parquet``) and clean bars; never calls
``evaluate`` and never writes the test access journal. Re-running one part keeps the other part
of ``reports/paper-trading.json`` while the rules (everything but ``parts``) are unchanged.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from ms_trend.core.config import (
    DirectionStateLabelerConfig,
    PaperTradeConfig,
    ServiceSettings,
    config_hash,
    load_config,
)
from ms_trend.core.errors import ConfigError, DataValidationError
from ms_trend.core.types import ALL_SYMBOLS
from ms_trend.data.clean import read_clean
from ms_trend.data.splits import to_ms
from ms_trend.evaluation.online_paper import OnlinePaperTrader
from ms_trend.evaluation.paper_trade import (
    DISCLAIMER,
    NOT_SCORED,
    align_signals,
    prepare_bars,
    simulate,
    summarize,
)
from ms_trend.research.paper_trade_figures import write_figures
from ms_trend.research.paper_trade_text import render_paper_trading
from ms_trend.service.app import build_pipeline, model_problems
from ms_trend.service.clock import ReplayClock, datetime_to_ms
from ms_trend.service.state import MEMORY, StateStore
from ms_trend.transport.live_status import LiveMonitor
from ms_trend.transport.sources import RecordedSource, recorded_start

REPORT_VERSION: Final = 1
DEFAULT_LIVE_PAPER_JSON: Final = Path("state/live-paper-trading.json")  # state/ is git-ignored
_LOG = logging.getLogger(__name__)
_EPOCH: Final = pd.Timestamp("1970-01-01", tz="UTC")
_REQUIRED: Final = ("symbol", "timestamp_ms", "label", "model", "model_raw", "no_rd")
_SIGNAL_COLUMNS: Final = {
    "model": "model",
    "model_raw": "model_raw",
    "no_rd": "no_rd",
    "oracle_label": "label",
}


@dataclass(frozen=True)
class PaperTradeRequest:
    """Inputs and outputs of one run."""

    config: Path
    part: str
    clean_dir: Path
    out_json: Path
    out_md: Path
    figures_dir: Path
    predictions: Path | None = None
    rule_based: bool = True


def timestamps_to_ms(ts: pd.Series[Any]) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Epoch milliseconds of a tz-aware datetime column, whatever its unit."""
    if getattr(ts.dt, "tz", None) is None:
        msg = "clean timestamps must be timezone-aware UTC"
        raise DataValidationError(msg)
    return np.asarray((ts - _EPOCH) // pd.Timedelta(milliseconds=1), dtype=np.int64)


def bars_frame(frames: dict[str, pd.DataFrame], start_ms: int, end_ms: int) -> pd.DataFrame:
    """One bar frame sorted by (symbol, ts_ms), restricted to ``[start_ms, end_ms)``."""
    parts = []
    for symbol in sorted(frames):
        f = frames[symbol]
        ts = timestamps_to_ms(f["timestamp"])
        keep = (ts >= start_ms) & (ts < end_ms)
        parts.append(
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "ts_ms": ts[keep],
                    "open": f["open"].to_numpy()[keep],
                    "close": f["close"].to_numpy()[keep],
                    "segment_id": f["segment_id"].to_numpy()[keep],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def replay(bars: pd.DataFrame, predictions: pd.DataFrame, cfg: PaperTradeConfig) -> dict[str, Any]:
    """Run every strategy on the bars (pure): the summary dict of ``summarize`` plus counts."""
    ctx = prepare_bars(bars)
    signals = {
        name: align_signals(bars, predictions, col, missing=NOT_SCORED if name == "no_rd" else None)
        for name, col in _SIGNAL_COLUMNS.items()
    }
    if "rule_based" in predictions.columns:
        signals["rule_based"] = align_signals(bars, predictions, "rule_based")
    runs = simulate(ctx, signals, cfg.entry_delay_bars)
    out = summarize(ctx, runs, cfg)
    keys = pd.MultiIndex.from_frame(bars[["symbol", "ts_ms"]])
    pred_keys = pd.MultiIndex.from_frame(
        predictions[["symbol", "timestamp_ms"]].rename(columns={"timestamp_ms": "ts_ms"})
    )
    matched = int(pred_keys.isin(keys).sum())
    out["symbols"] = len(ctx.symbols)
    out["prediction_rows"] = len(predictions)
    out["prediction_rows_on_bars"] = matched
    out["bars_without_signal"] = len(bars) - matched
    out["no_rd_unscored"] = int((predictions["no_rd"] == NOT_SCORED).sum())
    return out


def _rule_based_signal(
    predictions: pd.DataFrame, frames: dict[str, pd.DataFrame], labeler_config: Path
) -> np.ndarray[Any, np.dtype[np.int8]]:
    # private helper of `evaluate`, reused on purpose: the same windows and rows as its baseline
    from ms_trend.evaluate import _rule_predictions  # noqa: PLC0415  # heavy, only needed here
    from ms_trend.models.baselines import RuleBasedDirection  # noqa: PLC0415

    labeler = load_config(labeler_config, DirectionStateLabelerConfig)
    rule = RuleBasedDirection.from_labeler_config(labeler)
    return np.asarray(
        _rule_predictions(
            rule,
            frames,
            predictions["symbol"].to_numpy(dtype=str),
            predictions["timestamp_ms"].to_numpy(dtype=np.int64),
        ),
        dtype=np.int8,
    )


def run_paper_trade(request: PaperTradeRequest) -> dict[str, Any]:
    """Replay one part, merge it into the report JSON, write md and figures; return the report."""
    cfg = load_config(request.config, PaperTradeConfig)
    if request.part not in cfg.parts:
        msg = f"unknown part {request.part!r}; configured: {sorted(cfg.parts)}"
        raise ConfigError(msg)
    part_cfg = cfg.parts[request.part]
    path = request.predictions or part_cfg.predictions
    start_ms, end_ms = to_ms(part_cfg.start), to_ms(part_cfg.end)
    preds = pd.read_parquet(path)
    missing = [c for c in _REQUIRED if c not in preds.columns]
    if missing:
        msg = f"{path}: missing columns {missing}"
        raise DataValidationError(msg)
    preds = preds[(preds["timestamp_ms"] >= start_ms) & (preds["timestamp_ms"] < end_ms)]
    preds = preds.sort_values(["symbol", "timestamp_ms"], kind="stable").reset_index(drop=True)
    if preds.empty:
        msg = f"{path}: no prediction rows inside the {request.part} window"
        raise DataValidationError(msg)
    frames = read_clean(request.clean_dir, symbols=sorted(set(preds["symbol"].astype(str))))
    rule: dict[str, Any] = {"included": False, "reason": "disabled by --no-rule-based"}
    if request.rule_based and cfg.include_rule_based:
        try:
            preds["rule_based"] = _rule_based_signal(preds, frames, cfg.labeler_config)
            rule = {"included": True, "reason": None}
        except DataValidationError as exc:
            _LOG.warning("paper-trade: rule_based skipped (%s): %s", type(exc).__name__, exc)
            rule = {
                "included": False,
                "reason": f"windows not available ({type(exc).__name__}): {exc}",
            }
    elif not cfg.include_rule_based:
        rule = {"included": False, "reason": "include_rule_based is false in the config"}
    bars = bars_frame(frames, start_ms, end_ms)
    part = replay(bars, preds, cfg)
    part.update(
        {
            "window": {
                "start": part_cfg.start.astimezone(dt.UTC).strftime("%Y-%m-%d"),
                "end": part_cfg.end.astimezone(dt.UTC).strftime("%Y-%m-%d"),
            },
            "predictions": path.as_posix(),
            "rule_based": rule,
        }
    )
    report = _merge(request.out_json, cfg, request.part, part)
    _write(report, request)
    return report


def _merge(
    out_json: Path, cfg: PaperTradeConfig, name: str, part: dict[str, Any]
) -> dict[str, Any]:
    """Add ``part``; saved parts of other rules (hash without ``parts``) are dropped."""
    sha = config_hash(cfg.model_copy(update={"parts": {}}))
    parts: dict[str, Any] = {}
    if out_json.exists():
        old = json.loads(out_json.read_text(encoding="utf-8"))
        if old.get("config_sha256") == sha:
            parts = dict(old.get("parts", {}))
        elif old.get("parts"):
            _LOG.warning(
                "paper-trade: rules changed (config hash %s -> %s): dropping the saved parts %s",
                old.get("config_sha256"),
                sha,
                sorted(old["parts"]),
            )
    parts[name] = part
    return {
        "version": REPORT_VERSION,
        "disclaimer": DISCLAIMER,
        "config": cfg.model_dump(mode="json"),
        "config_sha256": sha,
        "parts": dict(sorted(parts.items())),
    }


def _write(report: dict[str, Any], request: PaperTradeRequest) -> None:
    request.out_json.parent.mkdir(parents=True, exist_ok=True)
    request.out_json.write_text(
        json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    write_figures(report, request.figures_dir)
    request.out_md.parent.mkdir(parents=True, exist_ok=True)
    request.out_md.write_text(render_paper_trading(report), encoding="utf-8", newline="\n")


def run_recorded_paper_trade(
    recorded: Path, out_json: Path, *, settings: ServiceSettings | None = None
) -> dict[str, Any]:
    """Online paper trading from API recordings; writes and returns the report.

    Replays the recorded bodies through the real pipeline (fresh in-memory state, clock = each
    poll's ``receive_ts_ms``) and feeds the same ``LiveMonitor`` the live worker uses, so the
    report equals what ``/live/paper`` showed (up to the boundary effect described in
    ``transport.sources``). The model artifact and the staleness settings come from ``MS_*``.
    """
    base = ServiceSettings() if settings is None else settings
    if not base.allowed_symbols:
        base = base.model_copy(update={"allowed_symbols": (ALL_SYMBOLS,)})
    if not recorded.exists():
        msg = f"recording not found: {recorded}"
        raise ConfigError(msg)
    clock = ReplayClock(recorded_start(recorded))
    source = RecordedSource(recorded, clock)
    with StateStore(MEMORY) as store:
        pipeline = build_pipeline(base, store, clock)
        problems = model_problems(pipeline)
        if problems:
            msg = f"no usable model: {', '.join(problems)}"
            raise ConfigError(msg)
        trader = OnlinePaperTrader(source="recorded")
        monitor = LiveMonitor(clock=clock, trader=trader, kind="recorded")
        failures = 0
        for raw in source.read():
            receive_ts = datetime_to_ms(clock.now())
            try:
                outcome = pipeline.process(raw)
            except Exception as exc:  # one bad body must not end the replay
                failures += 1
                _LOG.warning("paper-trade: pipeline failure (%s)", type(exc).__name__)
                continue
            monitor.observe(raw, outcome, receive_ts)
        status = monitor.status()
        report = {
            "version": REPORT_VERSION,
            "recorded": recorded.name,
            "envelopes": status["envelopes"],
            "pipeline_failures": failures,
            "status": status,
            "paper": monitor.paper(),
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report
