"""Mock receiver core: validates ``ms-result.v1``, journals, dedups by ``Idempotency-Key``.

Transport-free (stdlib + ``jsonschema``), so the same logic runs behind the stdlib HTTP server
(``server.py``) and behind ``httpx.MockTransport`` in the in-process contour test.

Contract (mirrors ``ms_trend.transport.publishers.HttpPublisher``):

* ``POST`` body = one ``ms-result.v1`` JSON document; headers ``Idempotency-Key`` (required),
  ``X-Schema-Version: ms-result.v1`` (required), ``Authorization: Bearer`` (only when a token is
  configured).
* New key -> 200 ``accepted``. Known key -> 200 ``duplicate`` (counted, first version kept, the
  message is NOT stored again; a different body under a known key also counts as a conflict).
* Missing/invalid headers -> 400, bad token -> 401, not JSON / schema-invalid -> 422. These are
  non-retryable for the publisher, so rejected messages are journaled but never stored.
* Dedup is by ``Idempotency-Key`` (the delivery key), never by the bare ``processing_id``:
  NO_SIGNAL messages of one window share its ``processing_id`` with a later OK.
"""

from __future__ import annotations

import datetime as dt
import hmac
import json
import threading
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Final

import jsonschema

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

SCHEMA_VERSION: Final = "ms-result.v1"
IDEMPOTENCY_HEADER: Final = "idempotency-key"
SCHEMA_HEADER: Final = "x-schema-version"
AUTH_HEADER: Final = "authorization"
MAX_BODY_BYTES: Final = 1_048_576


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Receiver:
    """Thread-safe in-memory store backed by an optional JSONL journal."""

    def __init__(
        self,
        schema: Mapping[str, Any],
        journal: Path | None = None,
        *,
        token: str | None = None,
        clock: Callable[[], str] = _now,
    ) -> None:
        cls = jsonschema.validators.validator_for(schema)
        cls.check_schema(schema)
        self._validator = cls(schema)
        self._journal = journal
        self._token = token or None
        self._clock = clock
        self._lock = threading.Lock()
        self._received: dict[str, dict[str, Any]] = {}
        self._seq = 0
        self._duplicates = 0
        self._conflicts = 0
        self._rejected = 0
        if journal is not None:
            journal.parent.mkdir(parents=True, exist_ok=True)
            self._replay(journal)

    @classmethod
    def from_schema_file(
        cls, schema_path: Path, journal: Path | None = None, *, token: str | None = None
    ) -> Receiver:
        """Build a receiver from a JSON Schema file (``contracts/ms-result.v1.schema.json``)."""
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        return cls(schema, journal, token=token)

    # --- API ----------------------------------------------------------------------------------

    def handle_post(self, headers: Mapping[str, str], body: bytes) -> tuple[int, dict[str, Any]]:
        """Process one delivery; returns ``(http_status, json_body)``."""
        lowered = {k.lower(): v for k, v in headers.items()}
        key = lowered.get(IDEMPOTENCY_HEADER, "").strip()
        with self._lock:
            refusal = self._precheck(lowered, key, body)
            if refusal is not None:
                return self._reject(refusal[0], key, refusal[1], None)
            try:
                payload: object = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return self._reject(HTTPStatus.UNPROCESSABLE_ENTITY, key, "not JSON", None)
            errors = sorted(self._validator.iter_errors(payload), key=lambda e: list(e.path))
            if errors or not isinstance(payload, dict):
                detail = errors[0].message if errors else "not an object"
                return self._reject(HTTPStatus.UNPROCESSABLE_ENTITY, key, detail[:200], payload)
            return self._accept(key, payload)

    def received(self) -> dict[str, Any]:
        """Body of ``GET /received``: counters plus accepted messages in arrival order."""
        with self._lock:
            return {
                "count": len(self._received),
                "duplicates": self._duplicates,
                "conflicts": self._conflicts,
                "rejected": self._rejected,
                "items": list(self._received.values()),
            }

    # --- internals ----------------------------------------------------------------------------

    def _precheck(
        self, lowered: Mapping[str, str], key: str, body: bytes
    ) -> tuple[HTTPStatus, str] | None:
        if self._token is not None and not self._authorized(lowered.get(AUTH_HEADER, "")):
            return HTTPStatus.UNAUTHORIZED, "bad token"
        if not key:
            return HTTPStatus.BAD_REQUEST, "missing Idempotency-Key"
        if lowered.get(SCHEMA_HEADER, "") != SCHEMA_VERSION:
            return HTTPStatus.BAD_REQUEST, f"X-Schema-Version must be {SCHEMA_VERSION}"
        if len(body) > MAX_BODY_BYTES:
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large"
        return None

    def _authorized(self, header: str) -> bool:
        expected = f"Bearer {self._token}"
        return hmac.compare_digest(header.encode(), expected.encode())

    def _accept(self, key: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        known = self._received.get(key)
        if known is not None:
            self._duplicates += 1
            outcome = "duplicate"
            if known["payload"] != payload:
                self._conflicts += 1
                outcome = "conflict"
            self._write({"outcome": outcome, "idempotency_key": key})
            return HTTPStatus.OK, {"result": "duplicate", "idempotency_key": key}
        self._seq += 1
        entry = {
            "seq": self._seq,
            "idempotency_key": key,
            "processing_id": payload.get("processing_id"),
            "received_at": self._clock(),
            "payload": payload,
        }
        self._received[key] = entry
        self._write({"outcome": "accepted", **entry})
        return HTTPStatus.OK, {"result": "accepted", "idempotency_key": key}

    def _reject(
        self, status: HTTPStatus, key: str, reason: str, payload: object
    ) -> tuple[int, dict[str, Any]]:
        self._rejected += 1
        record: dict[str, Any] = {
            "outcome": "rejected",
            "http_status": int(status),
            "idempotency_key": key,
            "reason": reason,
        }
        if payload is not None:
            record["payload"] = payload
        self._write(record)
        return int(status), {"result": "rejected", "reason": reason}

    def _write(self, record: dict[str, Any]) -> None:
        if self._journal is None:
            return
        stamped = {"at": self._clock(), **record}
        with self._journal.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(stamped, separators=(",", ":"), sort_keys=True) + "\n")

    def _replay(self, journal: Path) -> None:
        if not journal.is_file():
            return
        for line in journal.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            outcome = record.get("outcome")
            if outcome == "accepted":
                entry = {k: v for k, v in record.items() if k not in {"outcome", "at"}}
                self._received[entry["idempotency_key"]] = entry
                self._seq = max(self._seq, int(entry["seq"]))
            elif outcome == "duplicate":
                self._duplicates += 1
            elif outcome == "conflict":
                self._duplicates += 1
                self._conflicts += 1
            elif outcome == "rejected":
                self._rejected += 1
