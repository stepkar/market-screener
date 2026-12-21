"""HTTP-обёртка mock-receiver на stdlib: ``POST /results``, ``GET /received``, ``GET /health``.

``GET /health`` возвращает JSON с версией приёмника и поддерживаемыми версиями контрактов.
"""

from __future__ import annotations

import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from receiver import MAX_BODY_BYTES, Receiver

LOGGER = logging.getLogger(__name__)

DEFAULT_PORT = 9000
DEFAULT_SCHEMAS = (
    "/app/contracts/ms-result.v1.schema.json,/app/contracts/mifi-signal.v0.schema.json"
)
DEFAULT_JOURNAL = "/data/journal.jsonl"


def make_handler(receiver: Receiver) -> type[BaseHTTPRequestHandler]:
    """Класс обработчика запросов, привязанный к ``receiver``."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            LOGGER.info("%s - %s", self.address_string(), fmt % args)

        def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: object) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json(200, receiver.health())
            elif self.path == "/received":
                self._json(200, receiver.received())
            else:
                self._json(404, {"result": "not found"})

        def do_POST(self) -> None:
            if self.path != "/results":
                self._json(404, {"result": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"result": "rejected", "reason": "bad Content-Length"})
                return
            if length > MAX_BODY_BYTES:
                self._json(413, {"result": "rejected", "reason": "body too large"})
                return
            body = self.rfile.read(length)
            status, payload = receiver.handle_post(dict(self.headers.items()), body)
            self._json(status, payload)

    return Handler


def main() -> None:
    """Запускает mock-receiver и обслуживает запросы до остановки."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    port = int(os.environ.get("PORT", str(DEFAULT_PORT)))
    schemas = os.environ.get("MOCK_RECEIVER_SCHEMA", DEFAULT_SCHEMAS)
    receiver = Receiver.from_schema_file(
        [Path(part.strip()) for part in schemas.split(",") if part.strip()],
        Path(os.environ.get("MOCK_RECEIVER_JOURNAL", DEFAULT_JOURNAL)),
        token=os.environ.get("MOCK_RECEIVER_TOKEN"),
    )
    # Контейнер должен принимать трафик от остальных контейнеров.
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(receiver))  # noqa: S104
    LOGGER.info("mock receiver listening on port %s", port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
