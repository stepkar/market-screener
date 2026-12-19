"""``mifi-signal.v0`` view: mapper, schema, publishers, examples; format never changes the key."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import jsonschema
import pytest

from ms_trend.service.contract import MIFI_SIGNAL_VERSION, MifiSignal, MsResult
from ms_trend.transport.formats import render_output, to_mifi_signal
from ms_trend.transport.outbox import Outbox, delivery_key
from ms_trend.transport.publishers import FilePublisher, HttpPublisher, build_publisher
from ms_trend.transport.worker import OutboxDispatcher

if TYPE_CHECKING:
    from collections.abc import Callable

    from ms_trend.core.config import ServiceSettings

ROOT = Path(__file__).resolve().parents[3]
CONTRACTS = ROOT / "contracts"
EXAMPLES = CONTRACTS / "examples"
GOLDEN = ROOT / "fixtures" / "expected" / "contour_results.jsonl"
URL = "https://receiver.example/v1/results"
FIELDS = {
    "contract_version",
    "processing_id",
    "generated_at",
    "status",
    "symbol",
    "windowEndTimestamp",
    "predicted_turn_event",
    "event_probabilities",
    "predicted_turn_state",
    "state_probabilities",
    "model_version",
    "feature_schema_version",
}


def _schema() -> dict[str, Any]:
    schema: dict[str, Any] = json.loads(
        (CONTRACTS / f"{MIFI_SIGNAL_VERSION}.schema.json").read_text("utf-8")
    )
    return schema


def _validate(message: object) -> None:
    jsonschema.Draft202012Validator(_schema()).validate(message)


def _golden() -> list[MsResult]:
    lines = GOLDEN.read_text("utf-8").splitlines()
    return [MsResult.model_validate_json(line) for line in lines if line]


def _abstained(result: MsResult) -> MsResult:
    data = result.model_dump(mode="json")
    data["prediction"].update(
        label="NEUTRAL", code=0, abstained=True, raw_label="BUY_HOLD", confidence=0.4
    )
    return MsResult.model_validate(data)


# --- mapper -----------------------------------------------------------------------------------


def test_ok_golden_message() -> None:
    ok = _golden()[0]
    assert ok.model is not None
    assert to_mifi_signal(ok) == {
        "contract_version": "mifi-signal.v0",
        "processing_id": "fd5c0cf2-bdb1-55e3-8c7e-7bb8eabb5f24",
        "generated_at": "2026-01-01T01:23:00Z",
        "status": "OK",
        "symbol": "BTCUSDT",
        "windowEndTimestamp": 1767230520000,
        "predicted_turn_event": None,
        "event_probabilities": None,
        "predicted_turn_state": "NEUTRAL",
        "state_probabilities": {"SELL_HOLD": 0.25, "NEUTRAL": 0.5, "BUY_HOLD": 0.25},
        "model_version": "ds-1m-20261207-2c06adf8",
        "feature_schema_version": ok.model.feature_schema_hash,
    }


def test_window_end_is_int_ms_of_the_open_of_the_last_bar() -> None:
    ok = _golden()[0]
    message = to_mifi_signal(ok)
    assert message is not None
    assert type(message["windowEndTimestamp"]) is int
    assert message["windowEndTimestamp"] == int(ok.window_end_ts.timestamp()) * 1000


def test_every_no_signal_maps_to_none() -> None:
    no_signal = [r for r in _golden() if r.status.value == "NO_SIGNAL"]
    assert len(no_signal) >= 4
    assert all(to_mifi_signal(r) is None for r in no_signal)
    assert all(render_output(r, MIFI_SIGNAL_VERSION) is None for r in no_signal)


def test_abstained_is_ok_neutral_not_a_skip() -> None:
    result = _abstained(_golden()[0])
    message = to_mifi_signal(result)
    assert message is not None
    assert message["status"] == "OK"
    assert message["predicted_turn_state"] == "NEUTRAL"
    _validate(message)


def test_non_direction_task_has_no_view() -> None:
    data = _golden()[0].model_dump(mode="json")
    data["task"] = "turn_detection"
    data["model"]["name"] = "turn_detection"
    data["prediction"].update(
        code=0,
        label="NO_TURN",
        raw_label="NO_TURN",
        probabilities={"TURN_DOWN": 0.1, "NO_TURN": 0.8, "TURN_UP": 0.1},
    )
    assert to_mifi_signal(MsResult.model_validate(data)) is None


def test_turn_event_fields_are_always_null() -> None:
    for result in _golden():
        message = to_mifi_signal(result)
        if message is not None:
            assert message["predicted_turn_event"] is None
            assert message["event_probabilities"] is None


def test_unknown_format_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown output format"):
        render_output(_golden()[0], "mifi-signal.v9")


# --- schema -----------------------------------------------------------------------------------


def test_schema_accepts_mapper_output_and_declares_the_customer_fields() -> None:
    schema = _schema()
    assert schema["$id"] == MIFI_SIGNAL_VERSION
    assert set(schema["properties"]) == FIELDS
    assert set(schema["required"]) == FIELDS
    assert schema["additionalProperties"] is False
    assert "DRAFT" in schema["description"]
    for result in _golden():
        message = to_mifi_signal(result)
        if message is not None:
            _validate(message)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.pop("windowEndTimestamp"),
        lambda m: m.update(windowEndTimestamp="2026-01-01T01:22:00Z"),
        lambda m: m.update(contract_version="mifi-signal.v1"),
        lambda m: m.update(status="NO_SIGNAL"),
        lambda m: m.update(predicted_turn_state="TURN_UP"),
        lambda m: m.update(predicted_turn_event="NO_TURN"),
        lambda m: m.update(event_probabilities={"NO_TURN": 1.0}),
        lambda m: m.update(extra=1),
    ],
)
def test_schema_rejects_violations(mutate: Callable[[dict[str, Any]], object]) -> None:
    message = to_mifi_signal(_golden()[0])
    assert message is not None
    mutate(message)
    with pytest.raises(jsonschema.ValidationError):
        _validate(message)


def test_model_rejects_probabilities_with_wrong_keys_or_sum() -> None:
    message = to_mifi_signal(_golden()[0])
    assert message is not None
    for bad in (
        {"SELL_HOLD": 0.5, "BUY_HOLD": 0.5},
        {"SELL_HOLD": 0.5, "NEUTRAL": 0.5, "BUY_HOLD": 0.5},
    ):
        with pytest.raises(ValueError, match="probabilities"):
            MifiSignal.model_validate({**message, "state_probabilities": bad})


# --- examples ---------------------------------------------------------------------------------


def test_success_example_is_the_mapper_output() -> None:
    example = json.loads((EXAMPLES / "success.json").read_text("utf-8"))
    internal = MsResult.model_validate(example["internal_record"])
    assert example["published"] == to_mifi_signal(internal)
    assert internal == _golden()[0]
    _validate(example["published"])


def test_skip_and_error_examples_publish_nothing() -> None:
    skip = json.loads((EXAMPLES / "skip_warmup.json").read_text("utf-8"))
    assert skip["published"] is None
    assert skip["input"]["items"][0]["features"] == []
    internal = MsResult.model_validate(skip["internal_record"])
    assert internal.reason is not None
    assert internal.reason.value == "WARMUP"
    assert to_mifi_signal(internal) is None
    error = json.loads((EXAMPLES / "error_schema.json").read_text("utf-8"))
    assert error["published"] is None
    assert error["http_response"] == {"envelope_reason": "SCHEMA_ERROR", "items": [], "results": []}


# --- publishers -------------------------------------------------------------------------------


def test_file_publisher_writes_the_view_and_skips_no_signal(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    publisher = FilePublisher(path, output_format=MIFI_SIGNAL_VERSION)
    for result in _golden():
        publisher.publish(result)
    lines = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    assert len(lines) == sum(1 for r in _golden() if r.status.value == "OK") == 3
    assert all(line["contract_version"] == MIFI_SIGNAL_VERSION for line in lines)
    for line in lines:
        _validate(line)


def test_file_publisher_default_stays_ms_result(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    FilePublisher(path).publish(_golden()[0])
    assert json.loads(path.read_text("utf-8"))["schema_version"] == "ms-result.v1"


def _client(seen: list[httpx.Request]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_http_publisher_sends_view_with_its_version_header_and_same_key() -> None:
    seen: list[httpx.Request] = []
    ok = _golden()[0]
    HttpPublisher(URL, client=_client(seen), output_format=MIFI_SIGNAL_VERSION).publish(ok)
    plain: list[httpx.Request] = []
    HttpPublisher(URL, client=_client(plain)).publish(ok)
    (request,) = seen
    (reference,) = plain
    assert request.headers["X-Schema-Version"] == MIFI_SIGNAL_VERSION
    assert reference.headers["X-Schema-Version"] == "ms-result.v1"
    assert request.headers["Idempotency-Key"] == reference.headers["Idempotency-Key"]
    assert request.headers["Idempotency-Key"] == delivery_key(ok)
    _validate(json.loads(request.content))


def test_http_publisher_sends_nothing_for_no_signal() -> None:
    seen: list[httpx.Request] = []
    publisher = HttpPublisher(URL, client=_client(seen), output_format=MIFI_SIGNAL_VERSION)
    for result in _golden():
        if result.status.value == "NO_SIGNAL":
            publisher.publish(result)
    assert seen == []


def test_dispatcher_marks_skipped_no_signal_as_delivered() -> None:
    seen: list[httpx.Request] = []
    publisher = HttpPublisher(URL, client=_client(seen), output_format=MIFI_SIGNAL_VERSION)
    outbox = Outbox(":memory:")
    dispatcher = OutboxDispatcher(outbox, publisher)
    for result in _golden():
        dispatcher.enqueue(result)
    assert outbox.pending_count() == 0
    assert len(seen) == 3
    assert len({r.headers["Idempotency-Key"] for r in seen}) == 3
    dispatcher.close()


def test_build_publisher_follows_output_format(
    make_settings: Callable[..., ServiceSettings], tmp_path: Path
) -> None:
    target = tmp_path / "dry.jsonl"
    settings = make_settings(output_format=MIFI_SIGNAL_VERSION)
    publisher = build_publisher(settings, dry_run_file=target)
    publisher.publish(_golden()[0])
    publisher.close()
    assert json.loads(target.read_text("utf-8"))["contract_version"] == MIFI_SIGNAL_VERSION


def test_unknown_output_format_is_rejected_by_settings(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    with pytest.raises(ValueError, match="output_format"):
        make_settings(output_format="mifi-signal.v9")
