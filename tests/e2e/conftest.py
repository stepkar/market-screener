"""Shared pieces of the contour tests: mock receiver, golden payloads, stream expectations."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import httpx
import pytest

from ms_trend.core.config import ServiceSettings
from ms_trend.models.dummy import make_dummy_artifact
from ms_trend.models.registry import Registry
from ms_trend.service.clock import ms_to_datetime

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

ROOT = Path(__file__).resolve().parents[2]
STREAM = ROOT / "fixtures" / "streams" / "contour.jsonl"
GOLDEN = ROOT / "fixtures" / "expected" / "contour_results.jsonl"
SCHEMA = ROOT / "contracts" / "ms-result.v1.schema.json"
MIFI_SCHEMA = ROOT / "contracts" / "mifi-signal.v0.schema.json"
RECEIVER_PY = ROOT / "deployment" / "mock_receiver" / "receiver.py"
ARTIFACT_CREATED_AT = dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC)
KEY = "direction_state/1m"
URL = "http://mock-receiver:9000/results"

#: stream line -> items (symbol, status, reason) in file order (``EXPECTED.md``, "Streams").
EXPECTED_ITEMS: tuple[tuple[int, str, str, str | None], ...] = (
    (0, "BTCUSDT", "OK", None),
    (1, "BTCUSDT", "NO_SIGNAL", "WARMUP"),
    (2, "BTCUSDT", "NO_SIGNAL", "STALE"),
    (3, "BTCUSDT", "NO_SIGNAL", "GAP"),
    (4, "BTCUSDT", "NO_SIGNAL", "INVALID_VALUES"),
    (5, "DOGEUSDT", "NO_SIGNAL", "UNKNOWN_SYMBOL"),
    (6, "BTCUSDT", "OK", None),
    (7, "BTCUSDT", "NO_SIGNAL", "DUPLICATE"),
    (8, "ETHUSDT", "OK", None),
    (8, "BTCUSDT", "NO_SIGNAL", "WARMUP"),
    (8, "ETHUSDT", "NO_SIGNAL", "INVALID_VALUES"),
    (8, "DOGEUSDT", "NO_SIGNAL", "UNKNOWN_SYMBOL"),
)


class ReceiverLike(Protocol):
    """Surface of ``deployment/mock_receiver/receiver.py::Receiver`` used by the tests."""

    def handle_post(
        self, headers: Mapping[str, str], body: bytes
    ) -> tuple[int, dict[str, Any]]: ...

    def received(self) -> dict[str, Any]: ...

    def health(self) -> dict[str, Any]: ...


def load_receiver_module() -> Any:
    """Import ``deployment/mock_receiver/receiver.py`` (it is not part of the package)."""
    name = "mock_receiver_core"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RECEIVER_PY)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_receiver(journal: Path | None = None, *, token: str | None = None) -> ReceiverLike:
    """Receiver over the committed ``ms-result.v1`` and ``mifi-signal.v0`` JSON Schemas."""
    module = load_receiver_module()
    receiver: ReceiverLike = module.Receiver.from_schema_file(
        [SCHEMA, MIFI_SCHEMA], journal, token=token
    )
    return receiver


def transport_for(
    receiver: ReceiverLike, fault: Callable[[httpx.Request], httpx.Response | None] | None = None
) -> httpx.MockTransport:
    """``httpx`` transport that hands each request to ``receiver`` (after an optional ``fault``)."""

    def handler(request: httpx.Request) -> httpx.Response:
        if fault is not None:
            injected = fault(request)
            if injected is not None:
                return injected
        status, body = receiver.handle_post(dict(request.headers), request.content)
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


def normalize(message: dict[str, Any]) -> dict[str, Any]:
    """Golden form: ``latency_ms`` is wall-clock noise, everything else is deterministic."""
    out = dict(message)
    out["latency_ms"] = None
    return out


def golden() -> list[dict[str, Any]]:
    """Expected receiver payloads of ``contour.jsonl`` in delivery order."""
    return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line]


def stream_items() -> list[tuple[int, dict[str, Any]]]:
    """``(line, item)`` for every item of ``contour.jsonl`` in file order."""
    out: list[tuple[int, dict[str, Any]]] = []
    for number, line in enumerate(STREAM.read_text(encoding="utf-8").splitlines()):
        out.extend((number, item) for item in json.loads(line)["items"])
    return out


def window_end_iso(item: Mapping[str, Any]) -> str:
    """``windowEndTimestamp`` of an envelope item as the result's ``window_end_ts`` string."""
    stamp = ms_to_datetime(int(item["windowEndTimestamp"]))
    return stamp.isoformat().replace("+00:00", "Z")


def assert_matches_golden(messages: list[dict[str, Any]]) -> None:
    """Receiver messages equal the golden file (after :func:`normalize`)."""
    got = [normalize(m) for m in messages]
    if os.environ.get("UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(m, separators=(",", ":")) + "\n" for m in got)
        GOLDEN.write_text(text, encoding="utf-8", newline="\n")
    assert got == golden()


def check_contour(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Semantic checks of ``GET /received`` after one pass of ``contour.jsonl``; returns messages.

    Every non-DUPLICATE stream item must arrive with its status/reason and bound to its own
    ``window_end_ts``; DUPLICATE items must not arrive; the receiver saw no duplicates.
    """
    messages = [entry["payload"] for entry in report["items"]]
    assert report["duplicates"] == 0
    assert report["conflicts"] == 0
    assert report["rejected"] == 0
    assert report["count"] == len(messages)
    items = stream_items()
    assert len(items) == len(EXPECTED_ITEMS)
    seen: set[tuple[str, str, str, str | None]] = {
        (m["symbol"], m["window_end_ts"], m["status"], m["reason"]) for m in messages
    }
    for (line, item), (eline, symbol, status, reason) in zip(items, EXPECTED_ITEMS, strict=True):
        assert line == eline
        assert item["symbol"] == symbol
        wanted = (symbol, window_end_iso(item), status, reason)
        if reason == "DUPLICATE":
            assert not any(m["reason"] == "DUPLICATE" for m in messages)
            continue
        assert wanted in seen, wanted
    ok = [m for m in messages if m["status"] == "OK"]
    assert len(ok) == 3
    assert len({m["processing_id"] for m in ok}) == 3
    return messages


@dataclass(frozen=True)
class Prepared:
    """Artifacts and settings factory of one test."""

    artifacts: Path
    settings: Callable[..., ServiceSettings]


def prepare_artifacts(root: Path) -> Path:
    """Dummy artifact (fixed ``created_at`` => fixed ``model.version``), activated."""
    path = make_dummy_artifact(root, created_at=ARTIFACT_CREATED_AT)
    Registry(root).activate(KEY, path.name)
    return root


@pytest.fixture
def prepared(tmp_path: Path) -> Prepared:
    artifacts = prepare_artifacts(tmp_path / "artifacts")

    def settings(**overrides: object) -> ServiceSettings:
        values: dict[str, object] = {
            "mode": "shadow",
            "artifacts_dir": artifacts,
            "state_db": tmp_path / "state" / "ms.sqlite",
            "allowed_symbols": ("BTCUSDT", "ETHUSDT"),
            "max_staleness_s": 900.0,
            "publisher": "http",
            "publisher_url": URL,
            "retry_max_attempts": 3,
            "retry_max_elapsed_s": 5.0,
            "log_format": "json",
        }
        values.update(overrides)
        return ServiceSettings(**values)  # type: ignore[arg-type]

    return Prepared(artifacts, settings)


class Contour:
    """Helpers of the contour tests (conftest is not importable under ``importlib`` mode)."""

    make_receiver = staticmethod(make_receiver)
    transport_for = staticmethod(transport_for)
    normalize = staticmethod(normalize)
    golden = staticmethod(golden)
    stream_items = staticmethod(stream_items)
    window_end_iso = staticmethod(window_end_iso)
    assert_matches_golden = staticmethod(assert_matches_golden)
    check_contour = staticmethod(check_contour)
    prepare_artifacts = staticmethod(prepare_artifacts)
    stream = STREAM
    receiver_py = RECEIVER_PY
    schema = SCHEMA
    url = URL
    expected_items = EXPECTED_ITEMS


@pytest.fixture
def contour() -> type[Contour]:
    return Contour
