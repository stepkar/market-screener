"""Mock receiver: JSON Schema validation, Idempotency-Key dedup, journal, HTTP front."""

from __future__ import annotations

import copy
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

    from e2e.conftest import Contour

PID = "5d1c0e7a-0000-5000-8000-000000000001"


def _ok(contour: type[Contour]) -> dict[str, Any]:
    return dict(contour.golden()[0])


def _headers(key: str = PID, **extra: str) -> dict[str, str]:
    base = {"Idempotency-Key": key, "X-Schema-Version": "ms-result.v1"}
    base.update(extra)
    return base


def _body(payload: object) -> bytes:
    return json.dumps(payload).encode()


def test_golden_payloads_are_schema_valid(contour: type[Contour]) -> None:
    receiver = contour.make_receiver()
    for number, message in enumerate(contour.golden()):
        status, _ = receiver.handle_post(_headers(f"k{number}"), _body(message))
        assert status == 200
    assert receiver.received()["count"] == len(contour.golden())


def _mifi(contour: type[Contour]) -> dict[str, Any]:
    from ms_trend.service.contract import MsResult  # noqa: PLC0415
    from ms_trend.transport.formats import to_mifi_signal  # noqa: PLC0415

    message = to_mifi_signal(MsResult.model_validate(_ok(contour)))
    assert message is not None
    return message


def test_mifi_signal_is_validated_by_its_version(contour: type[Contour]) -> None:
    receiver = contour.make_receiver()
    message = _mifi(contour)
    headers = _headers(PID, **{"X-Schema-Version": "mifi-signal.v0"})
    assert receiver.handle_post(headers, _body(message))[0] == 200
    assert receiver.handle_post(headers, _body(message))[1]["result"] == "duplicate"
    # the body of one contract under the header of the other is a schema violation
    assert receiver.handle_post(_headers("x"), _body(message))[0] == 422
    other = {**_ok(contour)}
    assert receiver.handle_post({**headers, "Idempotency-Key": "y"}, _body(other))[0] == 422
    broken = {**message, "predicted_turn_state": "BUY"}
    assert receiver.handle_post({**headers, "Idempotency-Key": "z"}, _body(broken))[0] == 422
    report = receiver.received()
    assert (report["count"], report["duplicates"], report["rejected"]) == (1, 1, 3)


def test_health_reports_receiver_and_contract_versions(contour: type[Contour]) -> None:
    health = contour.make_receiver().health()
    assert health["status"] == "ok"
    assert health["receiver_version"].startswith("mock-receiver/")
    assert health["accepts"] == ["mifi-signal.v0", "ms-result.v1"]


def test_dedup_by_idempotency_key_not_processing_id(contour: type[Contour]) -> None:
    """NO_SIGNAL and a later OK of one window share ``processing_id``; both must be kept."""
    receiver = contour.make_receiver()
    ok = _ok(contour)
    failed = copy.deepcopy(ok)
    failed.update(status="NO_SIGNAL", reason="MODEL_ERROR", prediction=None, model=None, price=None)
    pid = ok["processing_id"]
    assert receiver.handle_post(_headers(f"{pid}:NO_SIGNAL:MODEL_ERROR"), _body(failed))[0] == 200
    assert receiver.handle_post(_headers(pid), _body(ok))[0] == 200
    report = receiver.received()
    assert report["count"] == 2
    assert report["duplicates"] == 0
    assert [e["payload"]["status"] for e in report["items"]] == ["NO_SIGNAL", "OK"]


def test_repeat_is_counted_and_not_stored_twice(contour: type[Contour]) -> None:
    receiver = contour.make_receiver()
    ok = _ok(contour)
    first = receiver.handle_post(_headers(), _body(ok))
    second = receiver.handle_post(_headers(), _body(ok))
    assert first == (200, {"result": "accepted", "idempotency_key": PID})
    assert second == (200, {"result": "duplicate", "idempotency_key": PID})
    report = receiver.received()
    assert (report["count"], report["duplicates"], report["conflicts"]) == (1, 1, 0)


def test_same_key_other_body_is_a_conflict_first_wins(contour: type[Contour]) -> None:
    receiver = contour.make_receiver()
    ok = _ok(contour)
    other = copy.deepcopy(ok)
    other["price"] = 1.0
    receiver.handle_post(_headers(), _body(ok))
    receiver.handle_post(_headers(), _body(other))
    report = receiver.received()
    assert (report["count"], report["duplicates"], report["conflicts"]) == (1, 1, 1)
    assert report["items"][0]["payload"]["price"] == ok["price"]


@pytest.mark.parametrize(
    ("headers", "body", "status"),
    [
        ({"X-Schema-Version": "ms-result.v1"}, None, 400),  # no key
        ({"Idempotency-Key": "k"}, None, 400),  # no schema version
        ({"Idempotency-Key": "k", "X-Schema-Version": "ms-result.v2"}, None, 400),
        (_headers("k"), b"not json", 422),
        (_headers("k"), b"[]", 422),
        (_headers("k"), b'{"schema_version":"ms-result.v1"}', 422),
        (_headers("k"), b"\xff\xfe", 422),
    ],
)
def test_rejections_are_journaled_not_stored(
    contour: type[Contour],
    headers: dict[str, str],
    body: bytes | None,
    status: int,
) -> None:
    receiver = contour.make_receiver()
    code, answer = receiver.handle_post(headers, _body(_ok(contour)) if body is None else body)
    assert code == status
    assert answer["result"] == "rejected"
    report = receiver.received()
    assert (report["count"], report["rejected"]) == (0, 1)


def test_schema_violations_are_422(contour: type[Contour]) -> None:
    receiver = contour.make_receiver()
    bad_status = {**_ok(contour), "status": "MAYBE"}
    extra = {**_ok(contour), "surprise": 1}
    assert receiver.handle_post(_headers("a"), _body(bad_status))[0] == 422
    assert receiver.handle_post(_headers("b"), _body(extra))[0] == 422


def test_bearer_token(contour: type[Contour]) -> None:
    receiver = contour.make_receiver(token="s3cret")  # noqa: S106
    body = _body(_ok(contour))
    assert receiver.handle_post(_headers(), body)[0] == 401
    assert receiver.handle_post(_headers(Authorization="Bearer nope"), body)[0] == 401
    assert receiver.handle_post(_headers(Authorization="Bearer s3cret"), body)[0] == 200


def test_oversized_body_is_413(contour: type[Contour]) -> None:
    receiver = contour.make_receiver()
    assert receiver.handle_post(_headers(), b" " * (1_048_576 + 1))[0] == 413


def test_journal_survives_restart(contour: type[Contour], tmp_path: Path) -> None:
    journal = tmp_path / "data" / "journal.jsonl"
    ok = _ok(contour)
    first = contour.make_receiver(journal)
    first.handle_post(_headers(), _body(ok))
    first.handle_post(_headers(), _body(ok))
    first.handle_post(_headers(), _body({**ok, "price": 2.0}))
    first.handle_post({}, b"{}")
    lines = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert [r["outcome"] for r in lines] == ["accepted", "duplicate", "conflict", "rejected"]

    second = contour.make_receiver(journal)
    before = first.received()
    after = second.received()
    assert after == before
    assert second.handle_post(_headers(), _body(ok))[1]["result"] == "duplicate"
    assert second.handle_post(_headers("other"), _body(ok))[0] == 200
    assert [e["seq"] for e in second.received()["items"]] == [1, 2]


def test_http_front(contour: type[Contour]) -> None:
    """The stdlib server of the container image over a real socket."""
    import importlib.util  # noqa: PLC0415
    import sys  # noqa: PLC0415

    folder = contour.receiver_py.parent
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location("mock_receiver_server", folder / "server.py")
        assert spec is not None
        assert spec.loader is not None
        server_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server_module)
    finally:
        sys.path.remove(str(folder))

    receiver = contour.make_receiver()
    server = ThreadingHTTPServer(("127.0.0.1", 0), server_module.make_handler(receiver))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/health") as health:  # noqa: S310
            assert json.loads(health.read())["status"] == "ok"
        request = urllib.request.Request(  # noqa: S310
            f"{base}/results", data=_body(_ok(contour)), headers=_headers(), method="POST"
        )
        with urllib.request.urlopen(request) as response:  # noqa: S310
            assert json.load(response)["result"] == "accepted"
        with urllib.request.urlopen(f"{base}/received") as response:  # noqa: S310
            assert json.load(response)["count"] == 1
        bad = urllib.request.Request(f"{base}/results", data=b"{}", method="POST")  # noqa: S310
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(bad)  # noqa: S310
        assert caught.value.code == 400
        caught.value.close()
        for path in ("/nope",):
            with pytest.raises(urllib.error.HTTPError) as missing:
                urllib.request.urlopen(f"{base}{path}")  # noqa: S310
            assert missing.value.code == 404
            missing.value.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
