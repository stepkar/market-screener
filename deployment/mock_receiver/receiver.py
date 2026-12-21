"""Ядро mock-receiver: валидация ``ms-result.v1`` / ``mifi-signal.v0``, журнал, дедупликация.

Не зависит от транспорта (stdlib + ``jsonschema``), поэтому та же логика работает и за
HTTP-сервером из stdlib (``server.py``), и за ``httpx.MockTransport`` в in-process тесте контура.

Контракт (зеркалит ``ms_trend.transport.publishers.HttpPublisher``):

* Тело ``POST`` — один JSON-документ известного контракта (``ms-result.v1`` или чернового
  ``mifi-signal.v0``); заголовки ``Idempotency-Key`` (обязателен), ``X-Schema-Version`` = версия
  этого контракта (обязателен; по ней валидируется тело, а его поле ``schema_version`` /
  ``contract_version`` должно с ней совпадать), ``Authorization: Bearer`` (только если задан
  токен).
* Новый ключ -> 200 ``accepted``. Известный ключ -> 200 ``duplicate`` (учитывается в счётчике,
  сохраняется первая версия, повторно сообщение НЕ записывается; другое тело под тем же ключом
  дополнительно считается конфликтом).
* Нет или некорректные заголовки -> 400, неверный токен -> 401, не JSON / невалидная схема ->
  422. Для паблишера это неповторяемые ошибки, поэтому отклонённые сообщения пишутся в журнал,
  но не попадают в хранилище.
* Дедупликация идёт по ``Idempotency-Key`` (ключу доставки), но никогда не по одному
  ``processing_id``: сообщения NO_SIGNAL одного окна делят ``processing_id`` с последующим OK.
"""

from __future__ import annotations

import datetime as dt
import hmac
import json
import threading
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import jsonschema

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

RECEIVER_VERSION: Final = "mock-receiver/2.0"
IDEMPOTENCY_HEADER: Final = "idempotency-key"
SCHEMA_HEADER: Final = "x-schema-version"
AUTH_HEADER: Final = "authorization"
MAX_BODY_BYTES: Final = 1_048_576


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Receiver:
    """Потокобезопасное хранилище в памяти с опциональным JSONL-журналом."""

    def __init__(
        self,
        schema: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        journal: Path | None = None,
        *,
        token: str | None = None,
        clock: Callable[[], str] = _now,
    ) -> None:
        schemas = [schema] if isinstance(schema, dict) else list(schema)
        self._validators: dict[str, Any] = {}
        for item in schemas:
            cls = jsonschema.validators.validator_for(item)
            cls.check_schema(item)
            self._validators[str(item["$id"])] = cls(item)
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
        cls,
        schema_path: Path | Sequence[Path],
        journal: Path | None = None,
        *,
        token: str | None = None,
    ) -> Receiver:
        """Собирает приёмник по файлам JSON Schema (``contracts/*.schema.json``).

        Поле ``$id`` каждой схемы задаёт версию контракта, которую она валидирует.
        """
        paths = [schema_path] if isinstance(schema_path, Path) else list(schema_path)
        schemas = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        return cls(schemas, journal, token=token)

    @property
    def versions(self) -> list[str]:
        """Поддерживаемые версии контрактов."""
        return sorted(self._validators)

    def health(self) -> dict[str, Any]:
        """Тело ``GET /health``: версия приёмника и поддерживаемые версии контрактов."""
        return {"status": "ok", "receiver_version": RECEIVER_VERSION, "accepts": self.versions}

    # --- API ----------------------------------------------------------------------------------

    def handle_post(self, headers: Mapping[str, str], body: bytes) -> tuple[int, dict[str, Any]]:
        """Обрабатывает одну доставку; возвращает ``(http_status, json_body)``."""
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
            validator = self._validators[lowered[SCHEMA_HEADER]]
            errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.path))
            if errors or not isinstance(payload, dict):
                detail = errors[0].message if errors else "not an object"
                return self._reject(HTTPStatus.UNPROCESSABLE_ENTITY, key, detail[:200], payload)
            return self._accept(key, payload)

    def received(self) -> dict[str, Any]:
        """Тело ``GET /received``: счётчики и принятые сообщения в порядке поступления."""
        with self._lock:
            return {
                "count": len(self._received),
                "duplicates": self._duplicates,
                "conflicts": self._conflicts,
                "rejected": self._rejected,
                "items": list(self._received.values()),
            }

    # --- внутренняя логика --------------------------------------------------------------------

    def _precheck(
        self, lowered: Mapping[str, str], key: str, body: bytes
    ) -> tuple[HTTPStatus, str] | None:
        if self._token is not None and not self._authorized(lowered.get(AUTH_HEADER, "")):
            return HTTPStatus.UNAUTHORIZED, "bad token"
        if not key:
            return HTTPStatus.BAD_REQUEST, "missing Idempotency-Key"
        if lowered.get(SCHEMA_HEADER, "") not in self._validators:
            return HTTPStatus.BAD_REQUEST, f"X-Schema-Version must be one of {self.versions}"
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
