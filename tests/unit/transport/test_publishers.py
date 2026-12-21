"""Публикаторы: файловый, пустой, HTTP (MockTransport) и выбор по режиму работы."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import httpx
import pytest
from pydantic import SecretStr

from ms_trend.core.errors import ConfigError, PublishError
from ms_trend.service.contract import MsResult
from ms_trend.transport.publishers import (
    FilePublisher,
    HttpPublisher,
    NullPublisher,
    ResultPublisher,
    build_publisher,
    dry_run_path,
)
from ms_trend.transport.retry import RetryExhaustedError, RetryPolicy

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from ms_trend.core.config import ServiceSettings

TOKEN = "TOKEN_SECRET_zz91f3c"  # noqa: S105
URL = "https://receiver.example/v1/results"


class Receiver:
    """Обработчик MockTransport: отдаёт сценарий ответов/ошибок, затем 200; пишет запросы."""

    def __init__(self, *script: httpx.Response | Exception) -> None:
        self.script = list(script)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return httpx.Response(200)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def make(
    receiver: Receiver,
    *,
    token: str | None = None,
    policy: RetryPolicy | None = None,
    sleeps: list[float] | None = None,
) -> HttpPublisher:
    record = [] if sleeps is None else sleeps
    return HttpPublisher(
        URL,
        token=None if token is None else SecretStr(token),
        client=receiver.client(),
        policy=policy or RetryPolicy(max_elapsed_s=1000.0),
        sleep=record.append,
    )


def test_protocol_conformance() -> None:
    assert isinstance(NullPublisher(), ResultPublisher)


def test_post_headers_and_body_roundtrip(results: list[MsResult]) -> None:
    receiver = Receiver()
    make(receiver).publish(results[0])
    (request,) = receiver.requests
    assert request.method == "POST"
    assert request.headers["Idempotency-Key"] == results[0].processing_id
    assert request.headers["X-Schema-Version"] == "ms-result.v1"
    assert request.headers["Content-Type"] == "application/json"
    assert "Authorization" not in request.headers
    assert MsResult.model_validate_json(request.content) == results[0]
    assert request.content.decode() == results[0].model_dump_json()


def test_authorization_only_with_token(results: list[MsResult]) -> None:
    receiver = Receiver()
    make(receiver, token=TOKEN).publish(results[0])
    assert receiver.requests[0].headers["Authorization"] == f"Bearer {TOKEN}"


def test_5xx_then_success_retries_with_same_key(results: list[MsResult]) -> None:
    receiver = Receiver(httpx.Response(503), httpx.Response(500))
    sleeps: list[float] = []
    make(receiver, sleeps=sleeps).publish(results[0])
    assert len(receiver.requests) == 3
    assert {r.headers["Idempotency-Key"] for r in receiver.requests} == {results[0].processing_id}
    assert len(sleeps) == 2


@pytest.mark.parametrize("code", [400, 401, 404, 422])
def test_fatal_4xx_single_call(results: list[MsResult], code: int) -> None:
    receiver = Receiver(httpx.Response(code, text="body with TOKEN"))
    sleeps: list[float] = []
    with pytest.raises(PublishError) as info:
        make(receiver, sleeps=sleeps).publish(results[0])
    assert not isinstance(info.value, RetryExhaustedError)
    assert len(receiver.requests) == 1
    assert sleeps == []
    assert str(code) in str(info.value)
    assert "body with" not in str(info.value)


def test_fatal_is_logged_without_secrets(
    results: list[MsResult], caplog: pytest.LogCaptureFixture
) -> None:
    receiver = Receiver(httpx.Response(422, text="echo " + TOKEN))
    with caplog.at_level(logging.DEBUG), pytest.raises(PublishError):
        make(receiver, token=TOKEN).publish(results[0])
    record = next(r for r in caplog.records if r.getMessage() == "publish.contract_error")
    assert record.__dict__["status"] == 422
    assert record.__dict__["processing_id"] == results[0].processing_id
    assert TOKEN not in caplog.text


def test_429_honours_retry_after(results: list[MsResult]) -> None:
    receiver = Receiver(httpx.Response(429, headers={"Retry-After": "2"}))
    sleeps: list[float] = []
    make(receiver, sleeps=sleeps).publish(results[0])
    assert sleeps == [2.0]
    assert len(receiver.requests) == 2


@pytest.mark.parametrize("value", ["Wed, 21 Oct 2026 07:28:00 GMT", "soon", "-5", "nan"])
def test_unusable_retry_after_falls_back_to_backoff(results: list[MsResult], value: str) -> None:
    receiver = Receiver(httpx.Response(429, headers={"Retry-After": value}))
    sleeps: list[float] = []
    policy = RetryPolicy(base_delay_s=0.5, max_elapsed_s=1000.0, jitter=0.0)
    make(receiver, policy=policy, sleeps=sleeps).publish(results[0])
    assert sleeps == [0.5]


def test_retry_after_honoured_on_503(results: list[MsResult]) -> None:
    receiver = Receiver(httpx.Response(503, headers={"Retry-After": "3"}))
    sleeps: list[float] = []
    make(receiver, sleeps=sleeps).publish(results[0])
    assert sleeps == [3.0]


@pytest.mark.parametrize(
    "error",
    [httpx.ConnectError("boom"), httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("drop")],
)
def test_transport_errors_are_retried(results: list[MsResult], error: Exception) -> None:
    receiver = Receiver(error)
    make(receiver).publish(results[0])
    assert len(receiver.requests) == 2


def test_attempts_exhausted_raises_publish_error(results: list[MsResult]) -> None:
    receiver = Receiver(*(httpx.Response(503) for _ in range(10)))
    policy = RetryPolicy(max_attempts=4, max_elapsed_s=1000.0)
    with pytest.raises(RetryExhaustedError):
        make(receiver, policy=policy).publish(results[0])
    assert len(receiver.requests) == 4


def test_token_never_in_exception_repr_or_logs(
    results: list[MsResult], caplog: pytest.LogCaptureFixture
) -> None:
    receiver = Receiver(*(httpx.ConnectError(f"connect {TOKEN}") for _ in range(10)))
    publisher = make(receiver, token=TOKEN, policy=RetryPolicy(max_attempts=3, max_elapsed_s=99.0))
    with caplog.at_level(logging.DEBUG), pytest.raises(PublishError) as info:
        publisher.publish(results[0])
    assert TOKEN not in str(info.value)
    assert TOKEN not in repr(publisher)
    assert TOKEN not in caplog.text
    assert "set" in repr(publisher)


def test_constructor_validation() -> None:
    with pytest.raises(ConfigError):
        HttpPublisher("")
    with pytest.raises(ConfigError):
        HttpPublisher(URL, timeout_s=0.0)
    with pytest.raises(ConfigError):
        HttpPublisher(URL, timeout_s=float("nan"))


def test_owned_client_closed_injected_client_kept() -> None:
    owned = HttpPublisher(URL)
    owned.close()
    assert owned._client.is_closed
    client = httpx.Client(transport=httpx.MockTransport(Receiver()))
    with HttpPublisher(URL, client=client):
        pass
    assert not client.is_closed
    client.close()


def test_file_publisher_appends_canonical_lines(tmp_path: Path, results: list[MsResult]) -> None:
    path = tmp_path / "deep" / "dir" / "out.jsonl"
    with FilePublisher(path) as publisher:
        publisher.publish(results[0])
        publisher.publish(results[0])  # обычный журнал, без дедупликации
        publisher.publish(results[1])
    assert publisher.path == path
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == [r.model_dump_json() for r in (results[0], results[0], results[1])]
    assert all(json.loads(line)["schema_version"] == "ms-result.v1" for line in lines)


def test_file_publisher_errors(tmp_path: Path, results: list[MsResult]) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    with pytest.raises(PublishError):
        FilePublisher(blocker / "sub" / "out.jsonl")
    target = tmp_path / "is_dir"
    target.mkdir()
    with pytest.raises(PublishError):
        FilePublisher(target).publish(results[0])


def test_null_publisher_counts(results: list[MsResult]) -> None:
    publisher = NullPublisher()
    publisher.publish(results[0])
    publisher.publish(results[1])
    publisher.close()
    assert publisher.calls == 2


def test_dry_run_never_http(
    make_settings: Callable[..., ServiceSettings], results: list[MsResult]
) -> None:
    receiver = Receiver()
    settings = make_settings(mode="dry_run", publisher="http", publisher_url=URL)
    publisher = build_publisher(settings, client=receiver.client())
    assert isinstance(publisher, FilePublisher)
    assert publisher.path == dry_run_path(settings)
    publisher.publish(results[0])
    assert receiver.requests == []
    assert publisher.path.read_text(encoding="utf-8").strip() == results[0].model_dump_json()


def test_dry_run_custom_file(make_settings: Callable[..., ServiceSettings], tmp_path: Path) -> None:
    target = tmp_path / "x.jsonl"
    publisher = build_publisher(make_settings(mode="dry_run"), dry_run_file=target)
    assert isinstance(publisher, FilePublisher)
    assert publisher.path == target


def test_shadow_http_posts(
    make_settings: Callable[..., ServiceSettings], results: list[MsResult]
) -> None:
    receiver = Receiver()
    settings = make_settings(
        mode="shadow",
        publisher="http",
        publisher_url=URL,
        publisher_token=SecretStr(TOKEN),
        retry_max_attempts=2,
        retry_max_elapsed_s=5.0,
    )
    publisher = build_publisher(settings, client=receiver.client())
    assert isinstance(publisher, HttpPublisher)
    publisher.publish(results[0])
    assert len(receiver.requests) == 1
    assert receiver.requests[0].headers["Authorization"] == f"Bearer {TOKEN}"


def test_shadow_file_and_null(make_settings: Callable[..., ServiceSettings]) -> None:
    assert isinstance(
        build_publisher(make_settings(mode="shadow", publisher="file")), FilePublisher
    )
    assert isinstance(
        build_publisher(make_settings(mode="shadow", publisher="null")), NullPublisher
    )


def test_shadow_http_without_url_is_config_error(
    make_settings: Callable[..., ServiceSettings],
) -> None:
    settings = make_settings(mode="shadow", publisher="file").model_copy(
        update={"publisher": "http", "publisher_url": None}
    )
    with pytest.raises(ConfigError, match="MS_PUBLISHER_URL"):
        build_publisher(settings)
