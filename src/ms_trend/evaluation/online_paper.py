"""Онлайн paper trading: оффлайн-правила на окнах, поступающих из API.

Чистый Python/numpy, без I/O, потокобезопасный. От оффлайн-симуляции
(``evaluation.paper_trade``) два отличия — оба продиктованы задержкой доставки в минуты:

* **Момент входа.** Сигнал не существовал до получения его конверта, поэтому позиция
  держится на первом баре, чей OPEN >= времени приёма ``r`` (``ceil(r / 60 s)``), а не
  на ``t + 1``. В оффлайне это ``t + 1 + delay`` с фактическим ``delay`` доставки.
* **Инкрементальный учёт.** Цены берутся из самих READY-окон: на символ хранится
  ``ts -> (open, close)``; более позднее окно перезаписывает тот же ``ts`` (API уточняет
  последнюю свечу, побеждает последняя ревизия; старое окно не перетирает новое). Бар
  *фиксируется* ровно один раз, когда устаканился: ``ts < last_ts - 60 s`` (последняя
  свеча свежего окна ещё может измениться, а для доходности нужен следующий open). При
  фиксации бар добавляется к накопительным итогам (по символу, по минуте, сделки,
  экспозиция) и удаляется, так что память ограничена, а PnL накапливается за весь прогон
  с корректной прошлой позицией для комиссии входа. Сигнал всегда появляется до открытия
  бара входа, поэтому при фиксации позиция на баре уже окончательная.

Правила, общие с оффлайн-движком: один юнит на символ, ``BUY_HOLD +1 / SELL_HOLD -1 /
NEUTRAL 0``, доходности open-to-open (бар без смежного следующего закрывается по своему
close), комиссия за сторону на каждую смену позиции (после разрыва позиция плоская),
простое суммирование доходностей, равновесный портфель по символам с зафиксированным
баром в данную минуту. ``NO_SIGNAL`` или отсутствие сигнала — вне рынка. Поминутные
портфельные агрегаты старше ``keep_ms`` сворачиваются в скаляры; если символ фиксирует
бар старше порога уже после свёртки, он усредняется сам по себе.
"""

# ruff: noqa: RUF001

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from ms_trend.core.config import PaperTradeConfig
from ms_trend.evaluation.paper_trade import BAR_MS, BPS

if TYPE_CHECKING:
    import numpy.typing as npt

DAY_MS: Final = 86_400_000
EQUITY_STEP_MIN: Final = 5
MAX_SYMBOLS: Final = 2000
ONLINE_DISCLAIMER: Final = (
    "Not a profitability claim. Online paper trading on API data: a signal is entered at the "
    "first bar open after its envelope was received, fixed costs, no funding, no liquidity "
    "limits, the last candle of a window is not settled. No real trades (ТЗ)."
)
ENTRY_RULE: Final = "first bar whose OPEN >= receive time of the envelope that produced the signal"

__all__ = [
    "ENTRY_RULE",
    "ONLINE_DISCLAIMER",
    "OnlinePaperTrader",
    "default_cost_bps",
    "entry_bar",
]


def default_cost_bps() -> float:
    """Суммарные издержки за сторону из оффлайн-конфига (комиссия + проскальзывание)."""
    fields = PaperTradeConfig.model_fields
    return float(fields["fee_bps"].default) + float(fields["slippage_bps"].default)


def entry_bar(receive_ts_ms: int) -> int:
    """Время открытия первого бара с OPEN >= ``receive_ts_ms``."""
    return -(-receive_ts_ms // BAR_MS) * BAR_MS


def _r(x: float, digits: int = 3) -> float:
    return round(float(x), digits)


@dataclass(slots=True)
class _Book:
    """Состояние одного символа: незафиксированные бары, хвост контекста и итоги."""

    bars: dict[int, tuple[float, float, int]]  # ts -> (open, close, конец окна ревизии)
    booked_ts: int | None = None
    prev_pos: int = 0
    prev_ts: int | None = None
    net: float = 0.0  # доля, накопленная сумма
    trades: int = 0
    settled: int = 0
    exposed: int = 0


class OnlinePaperTrader:
    """Цены и сигналы живого прогона; :meth:`report` отдаёт текущее состояние paper trading."""

    def __init__(
        self,
        *,
        cost_bps: float | None = None,
        keep_ms: int = DAY_MS,
        source: str = "api",
    ) -> None:
        cost = default_cost_bps() if cost_bps is None else cost_bps
        if cost < 0 or keep_ms < 2 * BAR_MS:
            msg = "cost_bps must be >= 0 and keep_ms >= 2 bars"
            raise ValueError(msg)
        self._cost_bps = cost
        self._cost = cost / BPS
        self._keep_ms = keep_ms
        self._source = source
        self._lock = threading.Lock()
        self._books: dict[str, _Book] = {}
        # symbol -> бар входа -> (конец окна сигнала, сигнал); побеждает более новое окно
        self._signals: dict[str, dict[int, tuple[int, int]]] = {}
        self._seen: dict[str, set[int]] = {}
        # минута -> [net, gross, cost, число символов]; старые минуты сворачиваются в _fold
        self._minute: dict[int, list[float]] = {}
        self._fold = [0.0, 0.0, 0.0]
        self._bars_seen = 0
        self._version = 0
        self._cache: tuple[int, dict[str, Any]] | None = None

    @property
    def symbols(self) -> int:
        """Число символов хотя бы с одним баром цен."""
        with self._lock:
            return len(self._books)

    def add_window(
        self,
        symbol: str,
        window_end_ts: int,
        opens: npt.ArrayLike,
        closes: npt.ArrayLike,
    ) -> bool:
        """Сохранить бары окна (``window_end_ts`` = OPEN последнего бара) и зафиксировать готовые.

        Уже зафиксированный бар не трогается, а бар из более позднего окна не перетирается
        этим (более старым) окном. Возвращает ``False`` (ничего не сохранено) при неконечной
        или неположительной цене, несовпадении форм или превышении лимита :data:`MAX_SYMBOLS`.
        """
        o = np.asarray(opens, dtype=np.float64)
        c = np.asarray(closes, dtype=np.float64)
        if o.ndim != 1 or o.shape != c.shape or o.size == 0:
            return False
        if not (np.isfinite(o).all() and np.isfinite(c).all() and (o > 0).all() and (c > 0).all()):
            return False
        first = window_end_ts - (o.size - 1) * BAR_MS
        with self._lock:
            book = self._books.get(symbol)
            if book is None:
                if len(self._books) >= MAX_SYMBOLS:
                    return False
                book = self._books[symbol] = _Book(bars={})
            for i in range(o.size):
                ts = first + i * BAR_MS
                if book.booked_ts is not None and ts <= book.booked_ts:
                    continue
                old = book.bars.get(ts)
                if old is not None and old[2] > window_end_ts:
                    continue
                if old is None:
                    self._bars_seen += 1
                book.bars[ts] = (float(o[i]), float(c[i]), window_end_ts)
            self._settle(symbol, book)
            self._version += 1
        return True

    def add_signal(
        self,
        symbol: str,
        window_end_ts: int,
        receive_ts_ms: int,
        signal: int,
        *,
        terminal: bool = True,
    ) -> bool:
        """Зарегистрировать сигнал окна, полученный в ``receive_ts_ms`` (``0`` = вне рынка).

        Учитывается только терминальный исход (OK, NO_SIGNAL, DUPLICATE): ``terminal=False``
        (временный сбой вроде UNCLOSED_BAR или MODEL_*) ничего не записывает и не помечает
        окно, так что последующий OK того же окна получит свой вход. Засчитывается первый
        терминальный приём окна (повторная доставка не двигает вход). Если два окна попадают
        на один бар входа, побеждает более поздний ``window_end_ts``. Возвращает ``False``
        для временного/повторного окна, запоздавшего сигнала (бар входа уже зафиксирован)
        или символа сверх :data:`MAX_SYMBOLS`.
        """
        if signal not in (-1, 0, 1):
            msg = "signal must be -1, 0 or 1"
            raise ValueError(msg)
        if not terminal:
            return False
        entry = entry_bar(receive_ts_ms)
        with self._lock:
            if symbol not in self._signals and len(self._signals) >= MAX_SYMBOLS:
                return False
            book = self._books.get(symbol)
            if book is not None and book.booked_ts is not None and entry <= book.booked_ts:
                return False
            seen = self._seen.setdefault(symbol, set())
            if window_end_ts in seen:
                return False
            seen.add(window_end_ts)
            slots = self._signals.setdefault(symbol, {})
            old = slots.get(entry)
            if old is None or window_end_ts > old[0]:
                slots[entry] = (window_end_ts, signal)
            cutoff = entry - self._keep_ms
            for ts in [ts for ts in slots if ts < cutoff]:
                del slots[ts]
            for wend in [w for w in seen if w < cutoff]:
                seen.discard(wend)
            self._version += 1
        return True

    def report(self, now_ms: int) -> dict[str, Any]:
        """JSON-готовое состояние: портфельный и посимвольный PnL (bps), сделки, позиции.

        Снимок состояния копируется под локом, а массивы собираются уже вне лока.
        """
        now_bar = now_ms // BAR_MS * BAR_MS
        with self._lock:
            version = self._version
            cached = self._cache
            hit = cached[1] if cached is not None and cached[0] == version else None
            state = hit if hit is not None else self._copy_state()
            positions = {
                symbol: {"position": slots[now_bar][1], "signal_window_end_ts": slots[now_bar][0]}
                for symbol, slots in sorted(self._signals.items())
                if now_bar in slots and slots[now_bar][1] != 0
            }
            # слоты входа, ещё не зафиксированные (при фиксации бара слот удаляется)
            signals = sum(len(slots) for slots in self._signals.values())
        if isinstance(state, dict):
            core = state
        else:
            core = self._build(*state)
            with self._lock:
                if self._cache is None or self._cache[0] <= version:
                    self._cache = (version, core)
        return {
            "source": self._source,
            "disclaimer": ONLINE_DISCLAIMER,
            "entry_rule": ENTRY_RULE,
            "generated_at_ms": now_ms,
            "cost_bps_per_side": _r(self._cost_bps),
            **core,
            "pending_signals": signals,
            "positions": positions,
        }

    # --- внутренние методы ------------------------------------------------------------------

    def _settle(self, symbol: str, book: _Book) -> None:
        """Зафиксировать все готовые бары из ``book`` по порядку времени (под локом)."""
        if not book.bars:
            return
        limit = max(book.bars) - BAR_MS
        slots = self._signals.get(symbol, {})
        new_minute = False
        for ts in sorted(t for t in book.bars if t < limit):
            opn, cls, _ = book.bars.pop(ts)
            nxt = book.bars.get(ts + BAR_MS)
            ret = (nxt[0] if nxt is not None else cls) / opn - 1.0
            pos = slots.pop(ts, (0, 0))[1]
            contiguous = book.prev_ts == ts - BAR_MS
            prev = book.prev_pos if contiguous else 0
            units = abs(pos - prev) + (abs(pos) if nxt is None else 0)
            gross = pos * ret
            cost = units * self._cost
            net = gross - cost
            book.net += net
            book.settled += 1
            book.exposed += pos != 0
            book.trades += pos != 0 and (not contiguous or pos != prev)
            book.prev_pos, book.prev_ts, book.booked_ts = pos, ts, ts
            if ts not in self._minute:
                self._minute[ts] = [0.0, 0.0, 0.0, 0.0]
                new_minute = True
            acc = self._minute[ts]
            acc[0] += net
            acc[1] += gross
            acc[2] += cost
            acc[3] += 1.0
        for old in [t for t in slots if t <= (book.booked_ts or 0)]:
            del slots[old]
        if new_minute:
            self._fold_minutes()

    def _fold_minutes(self) -> None:
        if not self._minute:
            return
        cutoff = max(self._minute) - self._keep_ms
        for minute in sorted(m for m in self._minute if m < cutoff):
            net, gross, cost, count = self._minute.pop(minute)
            self._fold[0] += net / count
            self._fold[1] += gross / count
            self._fold[2] += cost / count

    def _copy_state(
        self,
    ) -> tuple[
        list[tuple[str, float, int, int, int]],
        list[tuple[int, list[float]]],
        list[float],
        int,
        int,
    ]:
        per_symbol = [
            (name, b.net, b.trades, b.settled, b.exposed) for name, b in sorted(self._books.items())
        ]
        minutes = [(m, list(v)) for m, v in sorted(self._minute.items())]
        retained = sum(len(b.bars) for b in self._books.values())
        return per_symbol, minutes, list(self._fold), self._bars_seen, retained

    @staticmethod
    def _build(
        per_symbol: list[tuple[str, float, int, int, int]],
        minutes: list[tuple[int, list[float]]],
        fold: list[float],
        bars_seen: int,
        retained: int,
    ) -> dict[str, Any]:
        settled = sum(s[3] for s in per_symbol)
        exposed = sum(s[4] for s in per_symbol)
        trades = sum(s[2] for s in per_symbol)
        total = gross = costs = 0.0
        eq_ts: list[int] = []
        eq_bps: list[float] = []
        if minutes:
            m = np.asarray([x[0] for x in minutes], dtype=np.int64)
            acc = np.asarray([x[1] for x in minutes], dtype=np.float64)
            count = acc[:, 3]
            curve = (fold[0] + np.cumsum(acc[:, 0] / count)) * BPS
            pick = np.flatnonzero(m % (EQUITY_STEP_MIN * BAR_MS) == 0)
            eq_ts = [int(t) for t in m[pick]]
            eq_bps = [_r(v) for v in curve[pick]]
            total = float(curve[-1])
            gross = fold[1] * BPS + float(np.sum(acc[:, 1] / count)) * BPS
            costs = fold[2] * BPS + float(np.sum(acc[:, 2] / count)) * BPS
        else:
            total, gross, costs = fold[0] * BPS, fold[1] * BPS, fold[2] * BPS
        return {
            "symbols": len(per_symbol),
            "bars": bars_seen,
            "settled_bars": settled,
            "retained_bars": retained,
            "portfolio": {
                "total_bps": _r(total),
                "gross_bps": _r(gross),
                "cost_bps": _r(costs),
                "trades": trades,
                "exposure_pct": _r(100.0 * exposed / settled if settled else 0.0, 2),
                "equity": {"step_min": EQUITY_STEP_MIN, "ts_ms": eq_ts, "bps": eq_bps},
            },
            "per_symbol": {
                name: {"pnl_bps": _r(net * BPS), "trades": n_trades}
                for name, net, n_trades, _, _ in per_symbol
            },
        }
