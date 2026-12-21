"""Имитатор API заказчика для демо и тестов: ``GET /windows`` отдаёт свежие конверты DS.

MOCK-ДАННЫЕ: окна нарезаются из синтетического ``sample_minutes.csv`` (fixtures/raw), а их
метки времени сдвигаются к «сейчас минус задержка доставки». Каждый ответ несёт ``X-Mock: 1`` и
честный ``generatedAt`` (по часам самого имитатора). Это заглушка на случай недоступности
реального API, а не данные заказчика.

Настройки (env): ``PORT`` (9100), ``MOCK_API_DATA`` (путь к CSV), ``MOCK_API_DELAY_MIN`` (минут
между закрытием последнего бара и ответом, 4), ``MOCK_API_WARMUP_SHARE`` (доля элементов
WARMUP, 0.1), ``MOCK_API_SYMBOLS`` (список через запятую, по умолчанию все символы из CSV),
``MOCK_API_TOKEN`` (если задан, требуется ``Authorization: Bearer <t>`` или ``X-API-Key: <t>``).
Параметр запроса ``readyOnly=true`` отфильтровывает WARMUP. В пределах одной минуты всегда
возвращаются одни и те же окна (повторный опрос воспринимается сервисом как DUPLICATE).
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
import os
import zlib
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

LOGGER = logging.getLogger(__name__)

BAR_MS = 60_000
LOOKBACK = 64
WARMUP_POINTS = 40
DEFAULT_PORT = 9100
DEFAULT_DATA = "/app/data/sample_minutes.csv"
COLUMNS = ("rd_value", "open", "high", "low", "close", "volume")
CONTRACT = "model-window-64x6-v1"

Row = list[float]


@dataclass(frozen=True)
class Settings:
    """Параметры поведения имитатора."""

    delay_min: float = 4.0
    warmup_share: float = 0.1
    token: str | None = None


def load_runs(path: Path, symbols: tuple[str, ...] = ()) -> dict[str, list[Row]]:
    """Самая длинная непрерывная серия минут по символу: ``{symbol: rows[(rd,o,h,l,c,v)]}``."""
    series: dict[str, list[tuple[int, Row]]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            symbol = record["symbol"]
            if symbols and symbol not in symbols:
                continue
            values = [float(record[name]) for name in COLUMNS]
            series.setdefault(symbol, []).append((int(record["timestamp"]), values))
    runs: dict[str, list[Row]] = {}
    for symbol, rows in series.items():
        rows.sort(key=lambda row: row[0])
        best: list[Row] = []
        current: list[Row] = []
        previous: int | None = None
        for ts, values in rows:
            if previous is not None and ts - previous != BAR_MS:
                current = []
            current.append(values)
            previous = ts
            if len(current) > len(best):
                best = list(current)
        if len(best) >= LOOKBACK:
            runs[symbol] = best
    return runs


def window_end_ms(now_ms: int, delay_min: float) -> int:
    """Время открытия последнего бара, закрывшегося не менее ``delay_min`` минут назад."""
    return (now_ms - int(delay_min * BAR_MS)) // BAR_MS * BAR_MS - BAR_MS


def _is_warmup(symbol: str, end_ms: int, share: float) -> bool:
    return zlib.crc32(f"{symbol}:{end_ms}".encode()) % 1000 < share * 1000


def build_envelope(
    runs: dict[str, list[Row]], now_ms: int, settings: Settings, *, ready_only: bool
) -> dict[str, object]:
    """Один конверт: по окну на символ, до последнего закрытого бара с нужной задержкой."""
    end_ms = window_end_ms(now_ms, settings.delay_min)
    items: list[dict[str, object]] = []
    for symbol in sorted(runs):
        run = runs[symbol]
        start_index = (end_ms // BAR_MS) % (len(run) - LOOKBACK + 1)
        if _is_warmup(symbol, end_ms, settings.warmup_share):
            if ready_only:
                continue
            rows = run[start_index + LOOKBACK - WARMUP_POINTS : start_index + LOOKBACK]
            items.append(_item(symbol, "WARMUP", "not_enough_points", rows, end_ms))
        else:
            items.append(
                _item(symbol, "READY", None, run[start_index : start_index + LOOKBACK], end_ms)
            )
    generated = dt.datetime.fromtimestamp(now_ms // 1000, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "contractVersion": CONTRACT,
        "timeframe": "1m",
        "lookbackSteps": LOOKBACK,
        "featureColumns": list(COLUMNS),
        "generatedAt": generated,
        "items": items,
    }


def _item(
    symbol: str, state: str, reason: str | None, rows: list[Row], end_ms: int
) -> dict[str, object]:
    ready = state == "READY"
    return {
        "symbol": symbol,
        "state": state,
        "reason": reason,
        "pointsCollected": len(rows),
        "expectedPoints": LOOKBACK,
        "windowStartTimestamp": end_ms - (len(rows) - 1) * BAR_MS,
        "windowEndTimestamp": end_ms,
        "features": rows if ready else [],
    }


def authorized(headers: dict[str, str], token: str | None) -> bool:
    """``True``, если токен не задан или передан совпадающий заголовок авторизации."""
    if token is None:
        return True
    lowered = {key.lower(): value for key, value in headers.items()}
    return lowered.get("authorization") == f"Bearer {token}" or lowered.get("x-api-key") == token


def make_handler(runs: dict[str, list[Row]], settings: Settings) -> type[BaseHTTPRequestHandler]:
    """Класс обработчика запросов, привязанный к данным и настройкам."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            LOGGER.info("%s - %s", self.address_string(), fmt % args)

        def _send(self, status: int, payload: object) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Mock", "1")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            if parts.path == "/health":
                self._send(200, {"status": "ok", "mock": True})
            elif parts.path == "/windows":
                if not authorized(dict(self.headers.items()), settings.token):
                    self._send(401, {"error": "unauthorized"})
                    return
                query = parse_qs(parts.query)
                ready_only = query.get("readyOnly", ["false"])[0].lower() == "true"
                now_ms = int(dt.datetime.now(dt.UTC).timestamp() * 1000)
                self._send(200, build_envelope(runs, now_ms, settings, ready_only=ready_only))
            else:
                self._send(404, {"error": "not found"})

    return Handler


def main() -> None:
    """Запускает имитатор API и обслуживает запросы до остановки."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    wanted = tuple(
        part.strip() for part in os.environ.get("MOCK_API_SYMBOLS", "").split(",") if part.strip()
    )
    runs = load_runs(Path(os.environ.get("MOCK_API_DATA", DEFAULT_DATA)), wanted)
    settings = Settings(
        delay_min=float(os.environ.get("MOCK_API_DELAY_MIN", "4")),
        warmup_share=float(os.environ.get("MOCK_API_WARMUP_SHARE", "0.1")),
        token=os.environ.get("MOCK_API_TOKEN") or None,
    )
    port = int(os.environ.get("PORT", str(DEFAULT_PORT)))
    # Контейнер должен принимать трафик от остальных контейнеров.
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(runs, settings))  # noqa: S104
    LOGGER.info("mock API (synthetic data) on port %s, symbols=%s", port, sorted(runs))
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
