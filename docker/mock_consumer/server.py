"""Stdlib HTTP server that records posted analytic signals as JSONL."""

from __future__ import annotations

import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOGGER = logging.getLogger(__name__)

DEFAULT_PORT = 9000
DEFAULT_OUT = "/data/signals.jsonl"


def _output_path() -> Path:
    return Path(os.environ.get("MOCK_CONSUMER_OUT", DEFAULT_OUT))


def _load_signals(path: Path) -> list[object]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _append_signal(payload: object) -> None:
    destination = _output_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload))
        handle.write("\n")


class SignalHandler(BaseHTTPRequestHandler):
    """Record POSTed signals and serve them back as JSON."""

    def log_message(self, fmt: str, *args: object) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, b"ok", "text/plain; charset=utf-8")
            return
        if self.path == "/signals":
            payload = json.dumps(_load_signals(_output_path())).encode("utf-8")
            self._send(200, payload, "application/json")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        if self.path != "/signals":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload: object = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send(400, b"invalid json", "text/plain; charset=utf-8")
            return
        _append_signal(payload)
        self.send_response(204)
        self.end_headers()


def main() -> None:
    """Bind the mock consumer and serve until interrupted."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    port = int(os.environ.get("PORT", str(DEFAULT_PORT)))
    # Container must accept traffic from the service container.
    server = ThreadingHTTPServer(("0.0.0.0", port), SignalHandler)  # noqa: S104
    LOGGER.info("mock consumer listening on port %s", port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
