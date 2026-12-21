"""Движок paper trading: эталонный PnL, тайминг (без lookahead), издержки, разрывы, отчёт."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.config import PaperTradeConfig, PaperTradePart, load_config
from ms_trend.core.errors import ConfigError, DataValidationError
from ms_trend.evaluation.paper_trade import (
    BAR_MS,
    DISCLAIMER,
    align_signals,
    bar_returns,
    costs_of,
    positions_from_signals,
    prepare_bars,
    simulate,
    summarize,
)
from ms_trend.research.paper_trade import (
    PaperTradeRequest,
    replay,
    run_paper_trade,
    timestamps_to_ms,
)
from ms_trend.research.paper_trade_figures import write_figures
from ms_trend.research.paper_trade_text import render_paper_trading

_PART = PaperTradePart(
    start=dt.datetime(2026, 10, 1, tzinfo=dt.UTC),
    end=dt.datetime(2026, 10, 2, tzinfo=dt.UTC),
    predictions="unused.parquet",  # type: ignore[arg-type]
)


def _cfg(delays: tuple[int, ...] = (0,), n_boot: int = 20) -> PaperTradeConfig:
    return PaperTradeConfig(
        fee_bps=8.0,
        slippage_bps=2.0,
        cost_grid_bps=(0.0, 10.0),
        entry_delay_bars=delays,
        n_boot=n_boot,
        parts={"val": _PART},
    )


def _bars(  # noqa: PLR0913
    opens: list[float],
    closes: list[float] | None = None,
    *,
    symbol: str = "AAA",
    segments: list[int] | None = None,
    skip: set[int] | None = None,
    base: int = 0,
) -> pd.DataFrame:
    """Бары на минутах 0..n-1 (минуты из ``skip`` пропущены — образуют разрыв)."""
    n = len(opens)
    closes = closes or opens
    keep = [i for i in range(n) if i not in (skip or set())]
    return pd.DataFrame(
        {
            "symbol": symbol,
            "ts_ms": [base + i * BAR_MS for i in keep],
            "open": [opens[i] for i in keep],
            "close": [closes[i] for i in keep],
            "segment_id": [(segments or [0] * n)[i] for i in keep],
        }
    )


_OPENS = [100.0, 110.0, 121.0, 121.0, 121.0, 108.9, 108.9, 98.01]
_CLOSES = [*_OPENS[:7], 98.01 * 1.02]
_SIGNALS = np.array([1, 1, 0, -1, -1, 0, 1, 1], dtype=np.int8)


def test_golden_hand_computed_pnl() -> None:
    bars = _bars(_OPENS, _CLOSES)
    ctx = prepare_bars(bars)
    np.testing.assert_allclose(
        bar_returns(bars), [0.1, 0.1, 0.0, 0.0, -0.1, 0.0, -0.1, 0.02], atol=1e-12
    )
    runs = simulate(ctx, {"model": _SIGNALS}, (0,))
    run = runs[0]["model"]
    assert run.pos.tolist() == [0, 1, 1, 0, -1, -1, 0, 1]
    # входы/развороты/выходы: b1 1, b3 1, b4 1, b6 1, b7 вход 1 + выход в конце ряда 1
    assert run.units.tolist() == [0, 1, 0, 1, 1, 0, 1, 2]
    assert run.changes.sum() == 5
    out = summarize(ctx, runs, _cfg())
    m = out["results"]["0"]["model"]
    assert m["10"]["total_bps"] == pytest.approx(2140.0, abs=1e-6)
    # грязный PnL .1 + .1 + .02 = .22, издержки 6 ед. x 10 б.п. = .006
    assert m["0"]["total_bps"] == pytest.approx(2200.0, abs=1e-6)
    assert m["10"]["trades"] == 3
    assert m["10"]["hit_rate_pct"] == pytest.approx(100.0, abs=1e-6)
    assert m["10"]["exposure_pct"] == pytest.approx(100.0 * 5 / 8)
    assert m["10"]["long_gross_bps"] == pytest.approx(1200.0, abs=1e-6)
    assert m["10"]["short_gross_bps"] == pytest.approx(1000.0, abs=1e-6)
    assert m["10"]["cost_bps"] == pytest.approx(60.0, abs=1e-6)
    assert out["results"]["0"]["flat"]["10"]["total_bps"] == 0.0


def test_golden_hit_rate_counts_round_trip_cost() -> None:
    # грязный PnL трёх сделок: 1000, 1000 и 200 б.п.; круг при 150 б.п. на сторону = 300
    bars = _bars(_OPENS, _CLOSES)
    ctx = prepare_bars(bars)
    runs = simulate(ctx, {"model": _SIGNALS}, (0,))
    cfg = PaperTradeConfig(
        fee_bps=148.0,
        slippage_bps=2.0,
        cost_grid_bps=(150.0,),
        entry_delay_bars=(0,),
        n_boot=5,
        parts={"val": _PART},
    )
    m = summarize(ctx, runs, cfg)["results"]["0"]["model"]["150"]
    assert m["trades"] == 3
    assert m["hit_rate_pct"] == pytest.approx(100.0 * 2 / 3, abs=0.01)


@pytest.mark.parametrize("delay", [0, 2])
def test_no_lookahead_prices_at_and_before_t_do_not_move_pos_at_t(delay: int) -> None:
    n, t = 40, 25
    rng = np.random.default_rng(3)
    price = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.003, n + 1)))
    sig = rng.integers(-1, 2, n).astype(np.int8)
    base = simulate(prepare_bars(_bars(list(price[:-1]), list(price[1:]))), {"m": sig}, (delay,))
    shocked = price.copy()
    shocked[: t + 1] *= rng.uniform(0.5, 2.0, t + 1)  # open и close баров <= t
    ctx2 = prepare_bars(_bars(list(shocked[:-1]), list(shocked[1:])))
    other = simulate(ctx2, {"m": sig}, (delay,))
    assert not np.allclose(prepare_bars(_bars(list(price[:-1]), list(price[1:]))).ret, ctx2.ret)
    np.testing.assert_array_equal(base[delay]["m"].pos, other[delay]["m"].pos)
    np.testing.assert_array_equal(base[delay]["m"].units, other[delay]["m"].units)
    # цены после t тоже не влияют: позиции зависят только от сигналов
    future = price.copy()
    future[t + 1 :] *= 3.0
    ctx3 = prepare_bars(_bars(list(future[:-1]), list(future[1:])))
    np.testing.assert_array_equal(
        base[delay]["m"].pos, simulate(ctx3, {"m": sig}, (delay,))[delay]["m"].pos
    )


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_signal_at_t_changes_only_positions_from_t_plus_1_plus_delay(delay: int) -> None:
    ctx = prepare_bars(_bars(_OPENS, _CLOSES))
    base = np.zeros(8, dtype=np.int8)
    t = 2
    changed = base.copy()
    changed[t] = 1
    diff = np.flatnonzero(
        positions_from_signals(ctx, base, delay) != positions_from_signals(ctx, changed, delay)
    )
    assert diff.tolist() == [t + 1 + delay]


def test_shifting_signal_by_one_bar_changes_the_result() -> None:
    bars = _bars(_OPENS, _CLOSES)
    ctx = prepare_bars(bars)
    shifted = np.concatenate([[0], _SIGNALS[:-1]]).astype(np.int8)
    cfg = _cfg()
    a = summarize(ctx, simulate(ctx, {"model": _SIGNALS}, (0,)), cfg)["results"]["0"]["model"]
    b = summarize(ctx, simulate(ctx, {"model": shifted}, (0,)), cfg)["results"]["0"]["model"]
    assert a["10"]["total_bps"] != b["10"]["total_bps"]


def test_entry_delay_shifts_positions_exactly() -> None:
    ctx = prepare_bars(_bars(_OPENS, _CLOSES))
    p0 = positions_from_signals(ctx, _SIGNALS, 0)
    p3 = positions_from_signals(ctx, _SIGNALS, 3)
    assert p3[4:].tolist() == p0[1:5].tolist()
    assert p3[:4].tolist() == [0, 0, 0, 0]


def test_flip_costs_twice_one_side() -> None:
    ctx = prepare_bars(_bars([100.0] * 6))
    pos = np.array([0, 1, -1, -1, 0, 0], dtype=np.int8)
    run = costs_of(ctx, pos)
    assert run.units.tolist() == [0, 1, 2, 0, 1, 0]
    assert run.changes.tolist() == [False, True, True, False, True, False]


def test_gap_closes_position_and_blocks_entry_across_it() -> None:
    # минута 3 пропущена: бары 0, 1, 2 | 4, 5, 6
    bars = _bars([100.0, 101.0, 102.0, 0.0, 104.0, 105.0, 106.0], skip={3})
    ctx = prepare_bars(bars)
    assert ctx.last.tolist() == [False, False, True, False, False, True]
    sig = np.ones(6, dtype=np.int8)
    pos = positions_from_signals(ctx, sig, 0)
    # нет позиции на первом баре после разрыва (его бар сигнала не смежен с ним)
    assert pos.tolist() == [0, 1, 1, 0, 1, 1]
    # закрытие по close бара с индексом 2 (доходность close/open - 1), там же комиссия выхода
    run = costs_of(ctx, pos)
    assert run.units.tolist() == [0, 1, 1, 0, 1, 1]
    assert ctx.ret[2] == pytest.approx(102.0 / 102.0 - 1.0)
    pos_delay = positions_from_signals(ctx, sig, 1)
    assert pos_delay.tolist() == [0, 0, 1, 0, 0, 1]


def test_segment_change_without_gap_is_a_break() -> None:
    bars = _bars([100.0, 101.0, 102.0, 103.0], segments=[0, 0, 1, 1])
    ctx = prepare_bars(bars)
    assert ctx.last.tolist() == [False, True, False, True]
    assert positions_from_signals(ctx, np.ones(4, dtype=np.int8), 0).tolist() == [0, 1, 0, 1]


def test_missing_signal_is_flat_and_never_forward_filled() -> None:
    bars = _bars([100.0] * 5)
    preds = pd.DataFrame(
        {"symbol": "AAA", "timestamp_ms": [0, BAR_MS, 3 * BAR_MS], "model": [1, 1, 1]}
    )
    sig = align_signals(bars, preds, "model")
    assert sig.tolist() == [1, 1, 0, 1, 0]
    ctx = prepare_bars(bars)
    assert positions_from_signals(ctx, sig, 0).tolist() == [0, 1, 1, 0, 1]


def test_not_scored_rows_are_flat_and_bad_values_rejected() -> None:
    bars = _bars([100.0] * 3)
    preds = pd.DataFrame({"symbol": "AAA", "timestamp_ms": [0, BAR_MS], "no_rd": [-128, 1]})
    assert align_signals(bars, preds, "no_rd", missing=-128).tolist() == [0, 1, 0]
    with pytest.raises(ValueError, match="signals must be"):
        align_signals(bars, preds, "no_rd")
    dup = pd.DataFrame({"symbol": "AAA", "timestamp_ms": [0, 0], "no_rd": [1, 1]})
    with pytest.raises(ValueError, match="duplicated"):
        align_signals(bars, dup, "no_rd")


def test_unsorted_or_bad_bars_rejected() -> None:
    bars = _bars([100.0, 101.0, 102.0]).iloc[::-1]
    with pytest.raises(ValueError, match="sorted"):
        prepare_bars(bars)
    with pytest.raises(ValueError, match="delay"):
        positions_from_signals(prepare_bars(_bars([1.0, 1.0])), np.zeros(2, dtype=np.int8), -1)
    with pytest.raises(ValueError, match="aligned"):
        positions_from_signals(prepare_bars(_bars([1.0, 1.0])), np.zeros(3, dtype=np.int8), 0)


def _panel(seed: int = 0, n: int = 400) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    frames, preds = [], []
    for sym in ("AAA", "BBB"):
        price = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.001, n + 1)))
        frames.append(_bars(list(price[:-1]), list(price[1:]), symbol=sym, base=1_790_000_000_000))
        step = rng.integers(0, 3, n)  # метка держится несколько баров подряд
        label = np.repeat(rng.integers(-1, 2, n // 4 + 1), 4)[:n]
        preds.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "timestamp_ms": 1_790_000_000_000 + np.arange(n) * BAR_MS,
                    "label": label.astype(np.int8),
                    "model": np.where(step == 0, 0, label).astype(np.int8),
                    "model_raw": rng.integers(-1, 2, n).astype(np.int8),
                    "no_rd": np.where(step == 1, -128, label).astype(np.int16),
                }
            )
        )
    return pd.concat(frames, ignore_index=True), pd.concat(preds, ignore_index=True)


def test_flat_is_exactly_zero_and_oracle_beats_model_on_a_toy_series() -> None:
    # метка равна знаку доходности следующего бара: идеальный оракул
    n = 60
    rng = np.random.default_rng(1)
    price = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.002, n + 1)))
    bars = _bars(list(price[:-1]), list(price[1:]))
    ctx = prepare_bars(bars)
    ret = ctx.ret
    label = np.zeros(n, dtype=np.int8)
    label[:-1] = np.sign(ret[1:]).astype(np.int8)  # сигнал на t = знак доходности бара t+1
    model = rng.integers(-1, 2, n).astype(np.int8)
    runs = simulate(ctx, {"model": model, "oracle_label": label}, (0,))
    res = summarize(ctx, runs, _cfg())["results"]["0"]
    assert res["flat"]["10"]["total_bps"] == 0.0
    assert res["flat"]["0"]["exposure_pct"] == 0.0
    assert res["oracle_label"]["0"]["total_bps"] >= res["model"]["0"]["total_bps"]


def test_poison_shuffled_label_changes_only_oracle() -> None:
    bars, preds = _panel()
    cfg = _cfg(delays=(0, 2))
    base = replay(bars, preds, cfg)
    shuffled = preds.copy()
    rng = np.random.default_rng(7)
    shuffled["label"] = rng.permutation(shuffled["label"].to_numpy())
    other = replay(bars, shuffled, cfg)
    for delay in ("0", "2"):
        for name, by_cost in base["results"][delay].items():
            if name == "oracle_label":
                assert by_cost != other["results"][delay][name]
            else:
                assert by_cost == other["results"][delay][name]
    assert base["equity"]["curves"]["0"]["model"] == other["equity"]["curves"]["0"]["model"]


def test_timestamps_to_ms_any_unit() -> None:
    base = pd.Series(pd.to_datetime(["2026-10-01 00:00:00", "2026-10-01 00:01:00"], utc=True))
    expected = [1_790_812_800_000, 1_790_812_860_000]
    for unit in ("s", "ms", "us", "ns"):
        got = timestamps_to_ms(base.dt.as_unit(unit))
        assert got.tolist() == expected
        assert got.dtype == np.int64
    with pytest.raises(Exception, match="timezone-aware"):
        timestamps_to_ms(pd.Series(pd.to_datetime(["2026-10-01"])))


_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _report() -> dict[str, Any]:
    bars, preds = _panel()
    cfg = _cfg(delays=(0, 2))
    part = replay(bars, preds, cfg)
    part.update(
        {
            "window": {"start": "2026-10-01", "end": "2026-10-02"},
            "predictions": "x.parquet",
            "rule_based": {"included": False, "reason": "not in this test"},
        }
    )
    return {
        "version": 1,
        "disclaimer": DISCLAIMER,
        "config": cfg.model_dump(mode="json"),
        "config_sha256": "abc",
        "parts": {"val": part},
    }


def _json_numbers(node: Any, out: list[float]) -> None:
    if isinstance(node, bool):
        return
    if isinstance(node, int | float):
        out.append(float(node))
    elif isinstance(node, dict):
        for v in node.values():
            _json_numbers(v, out)
    elif isinstance(node, list):
        for v in node:
            _json_numbers(v, out)


def test_markdown_numbers_exist_in_json_and_disclaimer_present() -> None:
    report = json.loads(json.dumps(_report()))
    md = render_paper_trading(report)
    assert f"> **{DISCLAIMER}**" in md
    assert "ORACLE" in md
    pair = report["parts"]["val"]["paired"]["0"]["model_vs_flat"]
    assert f"{pair['n_days']} дневных блоков, интервал приблизительный" in md
    assert f"{pair['block_minutes']} minutes" in md
    assert "missing signal = flat" in md.lower()
    text = md.replace(DISCLAIMER, "")
    text = re.sub(r"`[^`\n]*`", "", text)  # фрагменты кода
    text = re.sub(r"\]\([^)]*\)", "]", text)  # адреса ссылок
    text = _DATE.sub("", text)
    numbers: list[float] = []
    _json_numbers(report, numbers)
    tokens = _NUM.findall(text)
    assert len(tokens) > 100
    for token in tokens:
        digits = len(token.split(".")[1]) if "." in token else 0
        assert any(f"{v:.{digits}f}" == token for v in numbers), token


def test_config_requires_default_cost_in_grid() -> None:
    with pytest.raises(ValueError, match="cost_grid_bps"):
        PaperTradeConfig(
            fee_bps=5.5, slippage_bps=2.0, cost_grid_bps=(0.0, 2.0), parts={"v": _PART}
        )
    with pytest.raises(ValueError, match="entry_delay_bars"):
        PaperTradeConfig(
            fee_bps=8.0,
            slippage_bps=2.0,
            cost_grid_bps=(10.0,),
            entry_delay_bars=(0, 0),
            parts={"v": _PART},
        )


def test_repo_config_loads() -> None:
    root = Path(__file__).resolve().parents[3]
    cfg = load_config(root / "configs/paper_trade.yaml", PaperTradeConfig)
    assert cfg.default_cost_bps == 7.5
    assert set(cfg.parts) == {"val", "test"}
    assert cfg.entry_delay_bars == (0, 5)


def _clean_frame(symbol: str, seed: int, n: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-10-01", periods=n, freq="min", tz="UTC").as_unit("ms"),
            "symbol": pd.array([symbol] * n, dtype="string"),
            "rd_value": rng.normal(size=n),
            "open": open_,
            "high": np.maximum(open_, close) * 1.0005,
            "low": np.minimum(open_, close) * 0.9995,
            "close": close,
            "volume": rng.uniform(1, 2, n),
            "segment_id": np.zeros(n, dtype=np.int32),
            "stale_run": np.zeros(n, dtype=bool),
            "outlier": np.zeros(n, dtype=bool),
        }
    )


_START_MS = 1_790_812_800_000  # 2026-10-01 00:00 UTC


def _write_preds(path: Path, first_minute: int, seed: int) -> None:
    frames = []
    for i, sym in enumerate(("AAA", "BBB")):
        n = 200
        rng = np.random.default_rng(seed + i)
        label = rng.integers(-1, 2, n).astype(np.int8)
        frames.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "timestamp_ms": _START_MS + (first_minute + np.arange(n)) * BAR_MS,
                    "label": label,
                    "model": label,
                    "model_raw": rng.integers(-1, 2, n).astype(np.int8),
                    "no_rd": rng.integers(-1, 2, n).astype(np.int16),
                }
            )
        )
    pd.concat(frames, ignore_index=True).to_parquet(path)


class _Synthetic:
    """Синтетические чистые бары и две части (``val`` 00–06ч, ``test`` 06–12ч одного дня)."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.clean = tmp_path / "clean"
        self.clean.mkdir()
        for i, sym in enumerate(("AAA", "BBB")):
            _clean_frame(sym, i).to_parquet(self.clean / f"{sym}.parquet")
        self.val_preds = tmp_path / "val.parquet"
        self.test_preds = tmp_path / "test.parquet"
        _write_preds(self.val_preds, 70, 10)
        _write_preds(self.test_preds, 400, 20)
        self.config = tmp_path / "pt.yaml"
        self.write_config(fee=8)

    def write_config(self, fee: int) -> None:
        labeler = Path(__file__).resolve().parents[3] / "configs/labels/direction_state/1m.yaml"
        self.config.write_text(
            f"fee_bps: {fee}\nslippage_bps: {10 - fee}\ncost_grid_bps: [0, 10]\n"
            f"entry_delay_bars: [0, 5]\nn_boot: 10\nlabeler_config: {labeler}\n"
            "parts:\n  val:\n    start: 2026-10-01T00:00:00Z\n    end: 2026-10-01T06:00:00Z\n"
            f"    predictions: {self.val_preds}\n"
            "  test:\n    start: 2026-10-01T06:00:00Z\n    end: 2026-10-01T12:00:00Z\n"
            f"    predictions: {self.test_preds}\n",
            encoding="utf-8",
        )

    def request(self, part: str, *, rule_based: bool = True) -> PaperTradeRequest:
        out = self.tmp / "out"
        return PaperTradeRequest(
            config=self.config,
            part=part,
            clean_dir=self.clean,
            out_json=out / "r.json",
            out_md=out / "r.md",
            figures_dir=out / "figs",
            rule_based=rule_based,
        )


def test_run_paper_trade_end_to_end_writes_outputs(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    syn = _Synthetic(tmp_path)
    report = run_paper_trade(syn.request("val"))
    part = report["parts"]["val"]
    assert part["rule_based"]["included"] is True
    assert "rule_based" in part["results"]["0"]
    assert part["prediction_rows"] == 400
    assert part["bars"] == 720
    assert part["prediction_rows_on_bars"] == 400
    assert part["bars_without_signal"] == 320
    assert sorted(p.name for p in (tmp_path / "out" / "figs").iterdir()) == [
        "costs_val.png",
        "days_val.png",
        "equity_val.png",
    ]
    assert DISCLAIMER in (tmp_path / "out" / "r.md").read_text(encoding="utf-8")
    assert run_paper_trade(syn.request("val")) == report  # детерминированность
    with pytest.raises(ConfigError, match="unknown part"):
        run_paper_trade(syn.request("nope"))
    no_rule = run_paper_trade(syn.request("val", rule_based=False))
    assert no_rule["parts"]["val"]["rule_based"]["included"] is False
    assert "SKIPPED" in (tmp_path / "out" / "r.md").read_text(encoding="utf-8")


def test_second_part_keeps_first_part_results(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    syn = _Synthetic(tmp_path)
    first = run_paper_trade(syn.request("val"))["parts"]["val"]
    both = run_paper_trade(syn.request("test"))
    assert sorted(both["parts"]) == ["test", "val"]
    assert both["parts"]["val"] == first
    assert both["parts"]["test"]["prediction_rows"] == 400
    saved = json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))
    assert sorted(saved["parts"]) == ["test", "val"]
    md = (tmp_path / "out" / "r.md").read_text(encoding="utf-8")
    assert "## Part `val`" in md
    assert "## Part `test`" in md


def test_changed_rules_discard_saved_parts_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("matplotlib")
    syn = _Synthetic(tmp_path)
    old = run_paper_trade(syn.request("val"))
    syn.write_config(fee=5)  # другая комиссия при той же сумме -> другой хэш конфига
    with caplog.at_level("WARNING", logger="ms_trend.research.paper_trade"):
        new = run_paper_trade(syn.request("test"))
    assert sorted(new["parts"]) == ["test"]
    assert new["config_sha256"] != old["config_sha256"]
    assert any("dropping the saved parts" in r.getMessage() for r in caplog.records)


def test_part_paths_do_not_change_the_rules_hash(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    syn = _Synthetic(tmp_path)
    first = run_paper_trade(syn.request("val"))
    other = tmp_path / "moved.parquet"
    syn.val_preds.rename(other)
    syn.val_preds = other
    syn.write_config(fee=8)
    again = run_paper_trade(syn.request("test"))
    assert again["config_sha256"] == first["config_sha256"]
    assert sorted(again["parts"]) == ["test", "val"]


def test_rule_based_skipped_only_on_data_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("matplotlib")
    from ms_trend.research import paper_trade as mod  # noqa: PLC0415

    syn = _Synthetic(tmp_path)

    def boom(*_a: object, **_k: object) -> None:
        raise DataValidationError("no windows")

    monkeypatch.setattr(mod, "_rule_based_signal", boom)
    with caplog.at_level("WARNING", logger="ms_trend.research.paper_trade"):
        rule = run_paper_trade(syn.request("val"))["parts"]["val"]["rule_based"]
    assert rule["included"] is False
    assert "DataValidationError" in rule["reason"]
    assert any("DataValidationError" in r.getMessage() for r in caplog.records)

    def bug(*_a: object, **_k: object) -> None:
        raise ValueError("a bug")

    monkeypatch.setattr(mod, "_rule_based_signal", bug)
    with pytest.raises(ValueError, match="a bug"):
        run_paper_trade(syn.request("val"))


def test_test_access_journal_is_neither_referenced_nor_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    src = Path(__file__).resolve().parents[3] / "src/ms_trend/research"
    files = sorted(src.glob("paper_trade*.py"))
    assert files
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "access_log" not in text, f
        assert "test-access-log" not in text, f
    syn = _Synthetic(tmp_path)
    monkeypatch.chdir(tmp_path)
    run_paper_trade(syn.request("test"))
    assert not (tmp_path / "reports").exists()
    assert not list(tmp_path.rglob("test-access-log*"))


def test_figures_are_byte_identical_when_rendered_twice(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    report = _report()
    a = write_figures(report, tmp_path / "a")
    b = write_figures(report, tmp_path / "b")
    assert sorted(a) == sorted(b) == ["costs_val", "days_val", "equity_val"]
    for key in a:
        assert a[key].read_bytes() == b[key].read_bytes()
        assert a[key].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
