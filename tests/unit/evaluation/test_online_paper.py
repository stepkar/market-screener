"""Онлайн paper trading: вход по первому open после получения сигнала, расчёт баров, издержки.

Сигнал всегда приходит до открытия бара входа, поэтому в тестах сначала регистрируются сигналы,
а затем подаются окна (как в боевом воркере).
"""

from __future__ import annotations

import math
import threading
from typing import Any

import pytest

from ms_trend.evaluation import online_paper
from ms_trend.evaluation.online_paper import (
    ONLINE_DISCLAIMER,
    OnlinePaperTrader,
    default_cost_bps,
    entry_bar,
)

BAR = 60_000
T0 = 1_800_000_000_000  # граница минуты
COST = 7.5
OPENS = [100.0, 101.0, 103.0, 102.0, 104.0, 103.0, 106.0, 107.0]
CLOSES = [100.5, 102.0, 102.5, 103.5, 103.5, 105.0, 106.5, 107.5]


def ts(i: int) -> int:
    return T0 + i * BAR


def sig(trader: OnlinePaperTrader, symbol: str, bar: int, value: int, window: int = 0) -> bool:
    """Сигнал, удерживаемый на баре ``bar`` (получен прямо перед его открытием)."""
    return trader.add_signal(symbol, ts(window), ts(bar) - 1, value)


def feed(
    trader: OnlinePaperTrader,
    symbol: str = "AAA",
    opens: list[float] | None = None,
    closes: list[float] | None = None,
    first: int = 0,
) -> None:
    o = OPENS if opens is None else opens
    c = CLOSES if closes is None else closes
    assert trader.add_window(symbol, ts(first + len(o) - 1), o, c)


def pnl(report: dict[str, object]) -> float:
    portfolio = report["portfolio"]
    assert isinstance(portfolio, dict)
    return float(portfolio["total_bps"])


def test_entry_bar_is_the_first_open_at_or_after_receive() -> None:
    assert entry_bar(ts(3)) == ts(3)
    assert entry_bar(ts(3) + 1) == ts(4)
    assert entry_bar(ts(3) - 1) == ts(3)


def test_default_cost_is_fee_plus_slippage() -> None:
    assert default_cost_bps() == COST


def test_golden_long_trade_pays_entry_and_exit() -> None:
    trader = OnlinePaperTrader(cost_bps=COST)
    # получен на 10-й секунде бара 2 -> вход по open бара 3 (а не t + 1)
    assert trader.add_signal("AAA", ts(0), ts(2) + 10_000, 1)
    feed(trader)
    report = trader.report(ts(8))
    gross = (OPENS[4] / OPENS[3] - 1.0) * 1e4
    assert pnl(report) == pytest.approx(gross - 2 * COST, abs=1e-3)
    assert report["portfolio"]["trades"] == 1
    assert report["portfolio"]["gross_bps"] == pytest.approx(gross, abs=1e-3)
    assert report["portfolio"]["cost_bps"] == pytest.approx(2 * COST, abs=1e-3)
    assert report["per_symbol"]["AAA"]["trades"] == 1
    assert report["disclaimer"] == ONLINE_DISCLAIMER


def test_short_trade_profits_from_a_fall() -> None:
    trader = OnlinePaperTrader(cost_bps=0.0)
    trader.add_signal("AAA", ts(0), ts(1) + 1, -1)  # вход на баре 2: open 103 -> 102
    feed(trader)
    assert pnl(trader.report(ts(8))) == pytest.approx((1.0 - OPENS[3] / OPENS[2]) * 1e4, abs=1e-3)


def test_entry_follows_receive_time_not_window_end() -> None:
    """Сигнал, доставленный на d баров позже, входит на d баров позже (без lookahead t + 1)."""
    fast = OnlinePaperTrader(cost_bps=0.0)
    slow = OnlinePaperTrader(cost_bps=0.0)
    fast.add_signal("AAA", ts(0), ts(0) + 1, 1)  # вход на баре 1
    slow.add_signal("AAA", ts(0), ts(0) + 1 + 2 * BAR, 1)  # вход на баре 3
    for trader in (fast, slow):
        feed(trader)
    assert pnl(fast.report(ts(8))) == pytest.approx((OPENS[2] / OPENS[1] - 1.0) * 1e4, abs=1e-3)
    assert pnl(slow.report(ts(8))) == pytest.approx((OPENS[4] / OPENS[3] - 1.0) * 1e4, abs=1e-3)


def test_last_bar_of_the_latest_window_is_not_settled() -> None:
    trader = OnlinePaperTrader(cost_bps=0.0)
    sig(trader, "AAA", 4, 1)
    sig(trader, "AAA", 6, 1, window=1)
    feed(trader)  # бары 0..7: до 5-го включительно закрыты, для 6-го нужен open[7] (последний)
    before = pnl(trader.report(ts(8)))
    assert before == pytest.approx((OPENS[5] / OPENS[4] - 1.0) * 1e4, abs=1e-3)
    revised = [*OPENS[:7], 120.0]
    feed(trader, opens=revised)  # API обновил последнюю свечу: бар 6 всё ещё не закрыт
    assert pnl(trader.report(ts(8))) == before
    # более свежее окно фиксирует бар 6 по обновлённому open бара 7
    feed(trader, opens=[*revised, 121.0], closes=[*CLOSES, 121.5])
    assert pnl(trader.report(ts(9))) == pytest.approx(
        before + (120.0 / OPENS[6] - 1.0) * 1e4, abs=1e-3
    )


def test_revised_last_candle_decides_the_return() -> None:
    trader = OnlinePaperTrader(cost_bps=0.0)
    sig(trader, "AAA", 2, 1)
    feed(trader, opens=OPENS[:4], closes=CLOSES[:4])  # бары 0..3
    feed(
        trader, opens=[*OPENS[2:3], 110.0, 111.0, 112.0, 113.0, 114.0], closes=CLOSES[2:8], first=2
    )
    # бар 3 был обновлён со 102 до 110 более поздним окном
    assert pnl(trader.report(ts(9))) == pytest.approx((110.0 / OPENS[2] - 1.0) * 1e4, abs=1e-3)


def test_an_older_window_never_overwrites_a_newer_revision() -> None:
    trader = OnlinePaperTrader(cost_bps=0.0)
    sig(trader, "AAA", 3, 1)
    newer = [100.0, 101.0, 103.0, 110.0, 104.0]  # бары 0..4, конец окна 4
    trader.add_window("AAA", ts(4), newer, newer)
    older = [100.0, 101.0, 103.0, 90.0]  # бары 0..3, конец окна 3: устаревшая версия бара 3
    trader.add_window("AAA", ts(3), older, older)
    trader.add_window("AAA", ts(6), [104.0, 103.0, 106.0], [104.0, 103.0, 106.0])  # бары 4..6
    assert pnl(trader.report(ts(8))) == pytest.approx((104.0 / 110.0 - 1.0) * 1e4, abs=1e-3)


def test_no_signal_and_missing_signal_are_flat() -> None:
    trader = OnlinePaperTrader(cost_bps=COST)
    trader.add_signal("AAA", ts(0), ts(2) - 1, 0)  # без сигнала (NO_SIGNAL)
    feed(trader)
    report = trader.report(ts(8))
    assert pnl(report) == 0.0
    assert report["portfolio"]["trades"] == 0
    assert report["positions"] == {}
    assert report["settled_bars"] == 6


def test_flip_pays_twice_the_one_side_cost() -> None:
    trader = OnlinePaperTrader(cost_bps=COST)
    sig(trader, "AAA", 2, 1)
    sig(trader, "AAA", 3, -1, window=1)
    feed(trader)
    report = trader.report(ts(8))
    gross = (OPENS[3] / OPENS[2] - 1.0) - (OPENS[4] / OPENS[3] - 1.0)
    # вход (1) + разворот (2) + выход на баре 4 (1) = 4 стороны
    assert pnl(report) == pytest.approx(gross * 1e4 - 4 * COST, abs=1e-3)
    assert report["portfolio"]["trades"] == 2


def test_first_receipt_of_a_window_counts_and_the_later_window_wins_a_bar() -> None:
    trader = OnlinePaperTrader(cost_bps=0.0)
    assert trader.add_signal("AAA", ts(0), ts(2) - 1, 1)  # вход на баре 2
    assert not trader.add_signal("AAA", ts(0), ts(5) - 1, -1)  # повторная доставка не меняет вход
    # два окна на один бар входа: побеждает окно с более поздним концом
    assert trader.add_signal("AAA", ts(1), ts(2) - 2, 0)
    assert trader.report(ts(2) + 1)["positions"] == {}
    assert trader.add_signal("AAA", ts(0) - BAR, ts(2) - 3, 1)  # старое окно не перетирает
    assert trader.report(ts(2) + 1)["positions"] == {}
    feed(trader)
    assert pnl(trader.report(ts(8))) == 0.0


def test_transient_failure_does_not_block_a_later_ok_of_the_same_window() -> None:
    trader = OnlinePaperTrader(cost_bps=0.0)
    # UNCLOSED_BAR / MODEL_*: сигнал не пишется, окно не помечается
    assert not trader.add_signal("AAA", ts(0), ts(0) + 10, 0, terminal=False)
    assert trader.report(ts(3))["pending_signals"] == 0
    assert trader.add_signal("AAA", ts(0), ts(2) - 1, 1)  # то же окно позже — успешно
    assert trader.report(ts(2) + 1)["positions"]["AAA"]["position"] == 1
    feed(trader)
    assert pnl(trader.report(ts(8))) == pytest.approx((OPENS[3] / OPENS[2] - 1.0) * 1e4, abs=1e-3)


def test_a_late_signal_for_a_booked_bar_is_refused() -> None:
    trader = OnlinePaperTrader(cost_bps=0.0)
    feed(trader)
    assert not trader.add_signal("AAA", ts(0), ts(2) - 1, 1)  # бар 2 уже учтён
    assert pnl(trader.report(ts(8))) == 0.0
    assert trader.add_signal("AAA", ts(0), ts(7) - 1, 1)  # бар 7 ещё нет


def test_a_gap_closes_the_position_and_no_position_crosses_it() -> None:
    trader = OnlinePaperTrader(cost_bps=COST)
    sig(trader, "AAA", 3, 1)  # бар 3 — последний перед разрывом: закрытие по его close
    sig(trader, "AAA", 4, 1, window=1)  # бар 4 так и не пришёл
    feed(trader, opens=OPENS[:4], closes=CLOSES[:4])
    feed(trader, opens=OPENS[4:], closes=CLOSES[4:], first=10)  # бары 10..13
    report = trader.report(ts(14))
    expected = (CLOSES[3] / OPENS[3] - 1.0) * 1e4 - 2 * COST
    assert pnl(report) == pytest.approx(expected, abs=1e-3)
    assert report["portfolio"]["trades"] == 1


def test_portfolio_is_the_equal_weight_mean_of_the_symbols() -> None:
    trader = OnlinePaperTrader(cost_bps=0.0)
    sig(trader, "AAA", 2, 1)
    feed(trader, "AAA")
    feed(trader, "BBB", opens=[200.0 * v / 100.0 for v in OPENS])
    report = trader.report(ts(8))
    one = (OPENS[3] / OPENS[2] - 1.0) * 1e4
    assert report["per_symbol"]["AAA"]["pnl_bps"] == pytest.approx(one, abs=1e-3)
    assert report["per_symbol"]["BBB"]["pnl_bps"] == 0.0
    assert pnl(report) == pytest.approx(one / 2, abs=1e-3)
    assert report["symbols"] == 2


def test_current_positions_are_the_signals_of_this_bar() -> None:
    trader = OnlinePaperTrader()
    trader.add_signal("AAA", ts(1), ts(3) - 5, -1)  # вход на баре 3
    assert trader.report(ts(2) + 5)["positions"] == {}
    held = trader.report(ts(3) + 5)["positions"]
    assert held == {"AAA": {"position": -1, "signal_window_end_ts": ts(1)}}
    assert trader.report(ts(4))["positions"] == {}


def test_equity_curve_is_sampled_every_five_minutes() -> None:
    n = 16
    opens = [100.0 + i for i in range(n)]
    trader = OnlinePaperTrader(cost_bps=0.0)
    for i in range(n):
        sig(trader, "AAA", i + 1, 1, window=i)
    assert trader.add_window("AAA", ts(n - 1), opens, opens)
    curve = trader.report(ts(n + 1))["portfolio"]["equity"]
    assert curve["step_min"] == 5
    assert all(t % (5 * BAR) == 0 for t in curve["ts_ms"])
    assert len(curve["ts_ms"]) == len(curve["bps"]) > 0
    assert curve["bps"] == sorted(curve["bps"])  # цены растут, позиция в лонге


def test_empty_trader_reports_zero() -> None:
    report = OnlinePaperTrader().report(ts(0))
    assert report["symbols"] == 0
    assert report["portfolio"]["total_bps"] == 0.0
    assert report["portfolio"]["equity"]["ts_ms"] == []
    assert report["per_symbol"] == {}


def test_bad_prices_and_arguments_are_refused() -> None:
    trader = OnlinePaperTrader()
    assert not trader.add_window("AAA", ts(1), [1.0, math.nan], [1.0, 1.0])
    assert not trader.add_window("AAA", ts(1), [1.0, 0.0], [1.0, 1.0])
    assert not trader.add_window("AAA", ts(1), [1.0, 2.0], [1.0])
    assert not trader.add_window("AAA", ts(1), [], [])
    assert trader.symbols == 0
    with pytest.raises(ValueError, match="signal"):
        trader.add_signal("AAA", ts(0), ts(1), 2)
    with pytest.raises(ValueError, match="cost_bps"):
        OnlinePaperTrader(cost_bps=-1.0)


def run_long(keep_ms: int, n: int = 120) -> dict[str, Any]:
    """Один тикер в лонге на барах 1..n-1, окна по 8 баров приходят по одному бару."""
    opens = [100.0 + 0.37 * i + (i % 5) * 0.8 for i in range(n)]
    trader = OnlinePaperTrader(cost_bps=COST, keep_ms=keep_ms)
    for i in range(n):
        sig(trader, "AAA", i + 1, 1, window=i)
        if i >= 7:
            trader.add_window("AAA", ts(i), opens[i - 7 : i + 1], opens[i - 7 : i + 1])
    return trader.report(ts(n + 1))


def test_pnl_is_cumulative_over_pruned_bars_without_a_fake_entry_cost() -> None:
    n = 120
    opens = [100.0 + 0.37 * i + (i % 5) * 0.8 for i in range(n)]
    # закрыты бары 0..n-3; сигнал бара i держится на баре i + 1, т.е. удержание на барах 1..n-3
    gross = sum(opens[b + 1] / opens[b] - 1.0 for b in range(1, n - 2)) * 1e4
    expected = gross - COST  # один вход, позиция ещё открыта: выход не учтён
    pruned = run_long(keep_ms=10 * BAR, n=n)
    full = run_long(keep_ms=10_000 * BAR, n=n)
    assert pnl(pruned) == pytest.approx(expected, abs=1e-2)
    assert pnl(pruned) == pytest.approx(pnl(full), abs=1e-6)
    assert pruned["portfolio"]["cost_bps"] == pytest.approx(COST, abs=1e-3)
    assert pruned["portfolio"]["trades"] == 1
    assert pruned["per_symbol"] == full["per_symbol"]
    assert pruned["settled_bars"] == n - 2
    assert pruned["retained_bars"] <= 3
    pruned_ts = pruned["portfolio"]["equity"]["ts_ms"]
    assert len(pruned_ts) < len(full["portfolio"]["equity"]["ts_ms"])  # старые точки свёрнуты
    # оставшиеся точки сохраняют накопленный уровень — это хвост полной кривой
    tail = len(pruned_ts)
    assert pruned["portfolio"]["equity"]["bps"] == full["portfolio"]["equity"]["bps"][-tail:]


def test_signal_memory_is_bounded() -> None:
    trader = OnlinePaperTrader(cost_bps=0.0, keep_ms=10 * BAR)
    for i in range(100):
        trader.add_signal("AAA", ts(i), ts(i) + 1, 1)
    assert trader.report(ts(100))["pending_signals"] <= 11


def test_symbol_count_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(online_paper, "MAX_SYMBOLS", 2)
    trader = OnlinePaperTrader()
    assert trader.add_window("A", ts(0), [1.0], [1.0])
    assert trader.add_window("B", ts(0), [1.0], [1.0])
    assert not trader.add_window("C", ts(0), [1.0], [1.0])
    assert trader.add_signal("A", ts(0), ts(1), 1)
    assert trader.add_signal("B", ts(0), ts(1), 1)
    assert not trader.add_signal("C", ts(0), ts(1), 1)
    assert trader.add_window("A", ts(1), [1.0], [1.0])  # уже известные тикеры работают


def test_concurrent_feed_and_reports_stay_consistent() -> None:
    trader = OnlinePaperTrader(cost_bps=COST, keep_ms=30 * BAR)
    errors: list[BaseException] = []
    done = threading.Event()

    def writer(symbol: str) -> None:
        try:
            for end in range(7, 200):
                opens = [100.0 + i for i in range(end - 7, end + 1)]
                trader.add_signal(symbol, ts(end), ts(end + 1) - 1, 1)
                trader.add_window(symbol, ts(end), opens, opens)
        except BaseException as exc:
            errors.append(exc)

    def reader() -> None:
        try:
            while not done.is_set():
                report = trader.report(ts(200))
                assert report["portfolio"]["trades"] >= 0
                assert len(report["portfolio"]["equity"]["ts_ms"]) == len(
                    report["portfolio"]["equity"]["bps"]
                )
        except BaseException as exc:
            errors.append(exc)

    writers = [threading.Thread(target=writer, args=(s,)) for s in ("AAA", "BBB", "CCC")]
    readers = [threading.Thread(target=reader) for _ in range(3)]
    for t in (*writers, *readers):
        t.start()
    for t in writers:
        t.join()
    done.set()
    for t in readers:
        t.join()
    assert errors == []
    final = trader.report(ts(200))
    assert final["symbols"] == 3
    assert final["portfolio"]["trades"] == 3


def test_reentry_after_a_gap_pays_a_new_entry_and_the_gap_exit() -> None:
    opens = [100.0 + i + (i % 3) * 0.5 for i in range(15)]
    closes = [v + 0.25 for v in opens]
    trader = OnlinePaperTrader(cost_bps=COST)
    for bar in (2, 3, 4, 10, 11):
        sig(trader, "AAA", bar, 1, window=bar)
    trader.add_window("AAA", ts(4), opens[:5], closes[:5])  # бары 0..4
    trader.add_window("AAA", ts(14), opens[8:], closes[8:])  # бары 8..14: 5..7 не пришли
    report = trader.report(ts(15))
    gross = (
        (opens[3] / opens[2] - 1.0)
        + (opens[4] / opens[3] - 1.0)
        + (closes[4] / opens[4] - 1.0)  # следующего бара нет: закрытие по close
        + (opens[11] / opens[10] - 1.0)
        + (opens[12] / opens[11] - 1.0)
    ) * 1e4
    # вход, выход на разрыве, повторный вход (через разрыв ничего не держим), выход на баре 12
    assert pnl(report) == pytest.approx(gross - 4 * COST, abs=1e-3)
    assert report["portfolio"]["trades"] == 2
    assert report["portfolio"]["cost_bps"] == pytest.approx(4 * COST, abs=1e-3)


def test_a_straggler_minute_after_the_fold_is_averaged_on_its_own() -> None:
    """Известное ограничение: минуты старше свёртки прибавляются, а не усредняются."""
    a_open = [100.0 + i for i in range(41)]
    b_open = [200.0 + 2 * i for i in range(8)]

    def run(keep_ms: int) -> float:
        trader = OnlinePaperTrader(cost_bps=0.0, keep_ms=keep_ms)
        for bar in range(1, 8):
            sig(trader, "AAA", bar, 1, window=bar)
            sig(trader, "BBB", bar, 1, window=bar)
        for end in range(7, 41):  # окна по 8 баров идут подряд; фиксируются минуты 0..38
            sig(trader, "AAA", end + 1, 1, window=end + 1)
            trader.add_window("AAA", ts(end), a_open[end - 7 : end + 1], a_open[end - 7 : end + 1])
        trader.add_window("BBB", ts(7), b_open, b_open)  # минуты 0..5, все старше свёртки
        return pnl(trader.report(ts(41)))

    a_ret = [a_open[b + 1] / a_open[b] - 1.0 for b in range(1, 39)]
    b_ret = [b_open[b + 1] / b_open[b] - 1.0 for b in range(1, 6)]
    both = [(a_ret[b - 1] + b_ret[b - 1]) / 2 for b in range(1, 6)]
    exact = (sum(a_ret[5:]) + sum(both)) * 1e4
    assert run(10_000 * BAR) == pytest.approx(exact, abs=1e-3)  # без свёртки: точное среднее
    folded = (sum(a_ret) + sum(b_ret)) * 1e4  # после свёртки: опоздавший добавляется отдельно
    assert run(10 * BAR) == pytest.approx(folded, abs=1e-3)
