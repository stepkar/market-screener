"""Источники: часы FixtureSource, разбор строк, опрос ApiSource и RecordedSource."""

from __future__ import annotations

import datetime as dt
import gzip
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest
from pydantic import SecretStr

from ms_trend.core.config import ServiceSettings
from ms_trend.core.errors import ConfigError
from ms_trend.service.clock import ReplayClock, datetime_to_ms, ms_to_datetime
from ms_trend.transport.recorder import PollRecord, PollRecorder, iter_records
from ms_trend.transport.retry import RetryPolicy
from ms_trend.transport.sources import (
    ApiSource,
    ApiSourceConfig,
    FixtureSource,
    RecordedSource,
    line_clock_target,
    recorded_start,
    stream_start,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from transport.conftest import FakeApi

STREAMS = Path(__file__).resolve().parents[3] / "fixtures" / "streams"
MIN = dt.timedelta(seconds=60)


def envelope(*ends: object) -> str:
    return json.dumps({"items": [{"windowEndTimestamp": e} for e in ends]})


class Recorder:
    def __init__(self, clock: ReplayClock) -> None:
        self.clock = clock
        self.times: list[dt.datetime] = []

    def drain(self, source: FixtureSource) -> list[str]:
        lines = []
        for line in source.read():
            self.times.append(self.clock.now())
            lines.append(line)
        return lines


def test_clock_moves_to_max_window_end_plus_60s(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text(envelope(1000, 5000) + "\n\n   \n" + envelope(9_000) + "\n", encoding="utf-8")
    clock = ReplayClock(ms_to_datetime(0))
    rec = Recorder(clock)
    lines = rec.drain(FixtureSource(path, clock))
    assert len(lines) == 2  # пустые строки пропускаются
    assert rec.times == [ms_to_datetime(5000) + MIN, ms_to_datetime(9000) + MIN]


def test_clock_never_goes_backwards(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text(envelope(9000) + "\n" + envelope(1000) + "\n" + envelope(2000) + "\n")
    clock = ReplayClock(ms_to_datetime(0))
    rec = Recorder(clock)
    rec.drain(FixtureSource(path, clock))
    assert rec.times == [ms_to_datetime(9000) + MIN] * 3


def test_unparsable_lines_pass_through_without_moving_clock(tmp_path: Path) -> None:
    bad = ["not json", "[1,2]", json.dumps({"items": "x"}), json.dumps({"items": [{}]}), "{}"]
    path = tmp_path / "s.jsonl"
    path.write_text("\n".join(bad) + "\n", encoding="utf-8")
    start = ms_to_datetime(123_000)
    clock = ReplayClock(start)
    rec = Recorder(clock)
    assert rec.drain(FixtureSource(path, clock)) == bad
    assert rec.times == [start] * len(bad)


@pytest.mark.parametrize("end", [True, "1000", 1.5, None, -1, [1]])
def test_line_clock_target_ignores_bad_ends(end: object) -> None:
    assert line_clock_target(envelope(end)) is None
    assert line_clock_target(envelope(end, 2000)) == ms_to_datetime(2000) + MIN


def test_line_clock_target_ignores_non_dict_items_and_overflow() -> None:
    assert line_clock_target(json.dumps({"items": ["x", 1]})) is None
    assert line_clock_target(envelope(10**30)) is None


def test_stream_start(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text("junk\n" + envelope(7000) + "\n" + envelope(1) + "\n")
    assert stream_start(path) == ms_to_datetime(7000) + MIN
    path.write_text("junk\n")
    assert stream_start(path) == ms_to_datetime(0)


@pytest.mark.parametrize("name", ["ready_sequence.jsonl", "contour.jsonl"])
def test_real_streams_clock_is_monotonic(name: str) -> None:
    clock = ReplayClock(stream_start(STREAMS / name))
    rec = Recorder(clock)
    assert rec.drain(FixtureSource(STREAMS / name, clock))
    assert rec.times == sorted(rec.times)


def test_missing_file_is_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        FixtureSource(tmp_path / "none.jsonl", ReplayClock(ms_to_datetime(0)))


def test_file_vanishing_or_undecodable_is_config_error(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_bytes(b"\xff\xfe\x00bad\n")
    clock = ReplayClock(ms_to_datetime(0))
    source = FixtureSource(path, clock)
    with pytest.raises(ConfigError, match="cannot read"):
        list(source)
    path.unlink()
    with pytest.raises(ConfigError, match="cannot read"):
        list(source.read())


# --- ApiSource ----------------------------------------------------------------------------

URL = "https://ds.example/api/v1/windows"
TOKEN = "SRC_TOKEN_zzz"  # noqa: S105
END_MS = 1_767_230_520_000
RECEIVE = ms_to_datetime(END_MS + 60_000 + 240_000)  # 4 мин после закрытия бара
FAST = RetryPolicy(max_attempts=3, max_elapsed_s=1000.0, base_delay_s=0.5, jitter=0.0)


def config(**overrides: object) -> ApiSourceConfig:
    values: dict[str, object] = {
        "url": URL,
        "token": SecretStr(TOKEN),
        "params": (("readyOnly", "true"),),
        "policy": FAST,
    }
    values.update(overrides)
    return ApiSourceConfig(**values)  # type: ignore[arg-type]


class Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def make_source(
    fake: FakeApi, cfg: ApiSourceConfig | None = None, **kwargs: object
) -> tuple[ApiSource, Sleeps]:
    sleeps = Sleeps()
    kwargs.setdefault("clock", ReplayClock(RECEIVE))
    source = ApiSource(cfg or config(), client=fake.client(), sleep=sleeps, **kwargs)  # type: ignore[arg-type]
    return source, sleeps


def test_poll_yields_exactly_the_body_and_sends_readyonly_and_bearer(fake_api: FakeApi) -> None:
    source, _ = make_source(fake_api)
    assert list(source.read()) == [fake_api.default]
    request = fake_api.requests[0]
    assert request.method == "GET"
    assert request.url.params["readyOnly"] == "true"
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert (source.polls_ok, source.polls_failed, source.last_status) == (1, 0, 200)
    assert source.last_receive_ts_ms == datetime_to_ms(RECEIVE)


def test_iter_is_read(fake_api: FakeApi) -> None:
    source, _ = make_source(fake_api)
    assert list(source) == [fake_api.default]


def test_auth_modes(fake_api: FakeApi) -> None:
    header, _ = make_source(
        fake_api, config(auth="header", auth_header="X-Key", token=SecretStr("t1"))
    )
    list(header.read())
    assert fake_api.requests[-1].headers["X-Key"] == "t1"
    assert "Authorization" not in fake_api.requests[-1].headers
    basic, _ = make_source(
        fake_api, config(auth="basic", token=None, user="u", password=SecretStr("p@ss"))
    )
    list(basic.read())
    assert fake_api.requests[-1].headers["Authorization"].startswith("Basic ")
    anon, _ = make_source(fake_api, config(auth="none", token=None))
    list(anon.read())
    assert not {"authorization", "x-api-key"} & set(fake_api.requests[-1].headers)


def test_extra_params_are_sent(fake_api: FakeApi) -> None:
    source, _ = make_source(
        fake_api, config(params=(("readyOnly", "true"), ("timeframe", "1m"), ("symbols", "A,B")))
    )
    list(source.read())
    params = fake_api.requests[0].url.params
    assert (params["timeframe"], params["symbols"]) == ("1m", "A,B")


def test_retry_on_5xx_then_success(fake_api: FakeApi) -> None:
    fake_api.script = [httpx.Response(500), httpx.Response(503)]
    source, sleeps = make_source(fake_api)
    assert list(source.read()) == [fake_api.default]
    assert len(fake_api.requests) == 3
    assert len(sleeps.calls) == 2


def test_retry_after_is_honoured(fake_api: FakeApi) -> None:
    fake_api.script = [httpx.Response(429, headers={"Retry-After": "7"})]
    source, sleeps = make_source(fake_api)
    assert list(source.read()) == [fake_api.default]
    assert sleeps.calls == [7.0]


def test_transport_errors_are_retried(fake_api: FakeApi) -> None:
    fake_api.script = [httpx.ReadTimeout("slow"), httpx.ConnectError("down")]
    source, _ = make_source(fake_api)
    assert list(source.read()) == [fake_api.default]


def test_exhausted_retries_skip_the_poll_and_log(
    fake_api: FakeApi, caplog: pytest.LogCaptureFixture
) -> None:
    fake_api.script = [httpx.Response(500)] * 3
    source, _ = make_source(fake_api)
    with caplog.at_level(logging.ERROR):
        assert list(source.read()) == []
    assert "api.poll_failed" in caplog.text
    assert (source.polls_ok, source.polls_failed, source.last_status) == (0, 1, 500)
    assert list(source.read()) == [fake_api.default]  # следующий опрос проходит


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_logs_once_and_raises_config_error(
    fake_api: FakeApi, caplog: pytest.LogCaptureFixture, status: int
) -> None:
    fake_api.script = [httpx.Response(status, text=f"denied {TOKEN}")]
    source, _ = make_source(fake_api)
    with caplog.at_level(logging.ERROR), pytest.raises(ConfigError, match=f"HTTP {status}"):
        list(source.read())
    assert caplog.text.count("api.auth_failed") == 1
    assert len(fake_api.requests) == 1  # при неверных кредах ретраев нет
    assert TOKEN not in caplog.text


def test_other_4xx_is_skipped_and_polling_goes_on(
    fake_api: FakeApi, caplog: pytest.LogCaptureFixture
) -> None:
    fake_api.script = [httpx.Response(404, text="nope")]
    source, _ = make_source(fake_api)
    with caplog.at_level(logging.ERROR):
        assert list(source.read()) == []
    assert "api.http_error" in caplog.text
    assert len(fake_api.requests) == 1
    assert list(source.read()) == [fake_api.default]


def test_body_over_the_cap_is_refused_and_recorded_as_marker(
    fake_api: FakeApi, tmp_path: Path
) -> None:
    fake_api.script = [httpx.Response(200, content=b"x" * 5000)]
    recorder = PollRecorder(tmp_path)
    source, _ = make_source(fake_api, config(max_bytes=1000), recorder=recorder)
    assert list(source.read()) == []
    (record,) = list(iter_records(tmp_path))
    assert record["body"] is None
    assert record["error"] == "body_too_large"
    assert record["sha256"] is None
    assert source.polls_failed == 1


def test_body_at_the_cap_is_accepted(fake_api: FakeApi) -> None:
    body = fake_api.default
    source, _ = make_source(fake_api, config(max_bytes=len(body.encode())))
    assert list(source.read()) == [body]


def test_invalid_utf8_is_refused(fake_api: FakeApi, tmp_path: Path) -> None:
    fake_api.script = [httpx.Response(200, content=b"\xff\xfe{}")]
    source, _ = make_source(fake_api, recorder=PollRecorder(tmp_path))
    assert list(source.read()) == []
    (record,) = list(iter_records(tmp_path))
    assert record["error"] == "not_utf8"


def test_non_json_and_wrapper_bodies_are_passed_on_as_is(
    fake_api: FakeApi, caplog: pytest.LogCaptureFixture
) -> None:
    wrapper = json.dumps({"data": {"items": []}, "meta": 1})
    fake_api.script = [
        httpx.Response(200, text="<html>oops</html>"),
        httpx.Response(200, text=wrapper),
        httpx.Response(200, text="[1, 2]"),
    ]
    source, _ = make_source(fake_api)
    with caplog.at_level(logging.WARNING):
        assert list(source.read()) == ["<html>oops</html>"]
        assert list(source.read()) == [wrapper]
        assert list(source.read()) == ["[1, 2]"]
    assert caplog.text.count("api.unexpected_shape") == 3
    assert [r.__dict__.get("top_level_keys") for r in caplog.records] == [
        "not-json",
        "data,meta",
        "not-an-object",
    ]


def test_multiline_body_is_one_item(fake_api: FakeApi) -> None:
    pretty = json.dumps(json.loads(fake_api.default), indent=2)
    fake_api.script = [httpx.Response(200, text=pretty)]
    source, _ = make_source(fake_api)
    assert list(source.read()) == [pretty]


def test_secrets_never_reach_repr_logs_or_recordings(
    fake_api: FakeApi, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    password = "PW_secret_123"  # noqa: S105
    fake_api.script = [httpx.Response(500), httpx.Response(404)]
    cfg = config(auth="basic", token=SecretStr(TOKEN), user="u", password=SecretStr(password))
    source, _ = make_source(fake_api, cfg, recorder=PollRecorder(tmp_path))
    with caplog.at_level(logging.DEBUG):
        list(source.read())
    list(source.read())
    for secret in (TOKEN, password):
        assert secret not in repr(source)
        assert secret not in repr(cfg)
        assert secret not in caplog.text
        for file in tmp_path.iterdir():
            assert secret.encode() not in file.read_bytes()
        for record in iter_records(tmp_path):
            assert secret not in json.dumps(record)
    assert "set" in repr(source)
    assert "unset" in repr(ApiSource(config(token=None, auth="none"), client=fake_api.client()))


def test_recorded_poll_has_receive_time_and_latency(fake_api: FakeApi, tmp_path: Path) -> None:
    clock = ReplayClock(RECEIVE)

    def slow(_request: httpx.Request) -> httpx.Response:
        clock.advance(dt.timedelta(milliseconds=250))
        return httpx.Response(200, text=fake_api.default)

    fake_api.script = [slow]
    source, _ = make_source(fake_api, clock=clock, recorder=PollRecorder(tmp_path))
    list(source.read())
    (record,) = list(iter_records(tmp_path))
    assert record["receive_ts_ms"] == datetime_to_ms(RECEIVE) + 250
    assert record["request_started_ms"] == datetime_to_ms(RECEIVE)
    assert record["latency_ms"] == 250
    assert record["url_path"] == "/api/v1/windows"
    assert record["params"] == [["readyOnly", "true"]]
    assert record["status"] == 200
    assert record["body"] == fake_api.default
    assert record["bytes"] == len(fake_api.default.encode())


def test_default_clock_is_the_system_clock(fake_api: FakeApi) -> None:
    source = ApiSource(config(), client=fake_api.client())
    before = datetime_to_ms(dt.datetime.now(dt.UTC))
    list(source.read())
    assert source.last_receive_ts_ms is not None
    assert before <= source.last_receive_ts_ms <= before + 60_000


def test_owned_client_is_closed_and_injected_is_not(fake_api: FakeApi) -> None:
    injected = fake_api.client()
    ApiSource(config(), client=injected).close()
    assert not injected.is_closed
    owned = ApiSource(config())
    owned.close()
    assert owned._client.is_closed


def test_config_validation() -> None:
    with pytest.raises(ConfigError, match="source_url"):
        ApiSourceConfig(url="")
    with pytest.raises(ConfigError, match="positive"):
        ApiSourceConfig(url=URL, timeout_s=0)


def _settings(**overrides: object) -> ServiceSettings:
    values: dict[str, object] = {
        "source": "api",
        "source_url": URL,
        "source_token": SecretStr(TOKEN),
    }
    values.update(overrides)
    return ServiceSettings(**values)  # type: ignore[arg-type]


def test_config_from_settings() -> None:
    cfg = ApiSourceConfig.from_settings(
        _settings(source_params="timeframe=1m&symbols=ASTR,ZEC", source_max_bytes=99)
    )
    assert cfg.params == (("readyOnly", "true"), ("timeframe", "1m"), ("symbols", "ASTR,ZEC"))
    assert (cfg.max_bytes, cfg.timeout_s) == (99, 20.0)
    assert cfg.policy.max_attempts == 5
    assert ApiSourceConfig.from_settings(_settings(source_ready_only=False)).params == ()
    own = ApiSourceConfig.from_settings(_settings(source_params="readyOnly=false"))
    assert own.params == (("readyOnly", "false"),)


def test_config_from_settings_rejects_missing_credentials_and_url() -> None:
    unvalidated = _settings().model_copy(update={"source_token": None})
    with pytest.raises(ConfigError, match="source_token"):
        ApiSourceConfig.from_settings(unvalidated)
    with pytest.raises(ConfigError, match="source_url"):
        ApiSourceConfig.from_settings(_settings().model_copy(update={"source_url": None}))


# --- RecordedSource -----------------------------------------------------------------------


def test_recorded_source_replays_bodies_and_moves_the_clock(
    fake_api: FakeApi, tmp_path: Path, make_envelope: Callable[..., str]
) -> None:
    clock = ReplayClock(RECEIVE)
    recorder = PollRecorder(tmp_path)
    fake_api.script = [
        httpx.Response(200, text=make_envelope(END_MS)),
        httpx.Response(500),
        httpx.Response(500),
        httpx.Response(500),
        httpx.Response(200, text=make_envelope(END_MS + 60_000)),
    ]
    source, _ = make_source(fake_api, clock=clock, recorder=recorder)
    live: list[str] = []
    for step in range(3):
        clock.advance(dt.timedelta(seconds=30 * (step + 1)))
        live.extend(source.read())
    assert len(live) == 2
    replay_clock = ReplayClock(recorded_start(tmp_path))
    replayed = RecordedSource(tmp_path, replay_clock)
    seen: list[tuple[str, dt.datetime]] = []
    for body in replayed:
        seen.append((body, replay_clock.now()))
    assert [body for body, _ in seen] == live  # упавший опрос без тела пропускается
    assert seen[0][1] == RECEIVE + dt.timedelta(seconds=30)
    assert seen[1][1] == RECEIVE + dt.timedelta(seconds=30 + 60 + 90)
    assert recorded_start(tmp_path) == seen[0][1]


def test_recorded_source_never_moves_the_clock_back(tmp_path: Path) -> None:
    recorder = PollRecorder(tmp_path)
    for ts in (5000, 3000):
        recorder.write(PollRecord(ts, ts, 200, "/w", (), json.dumps({"ts": ts}), size=1))
    clock = ReplayClock(ms_to_datetime(0))
    rec = Recorder(clock)
    bodies = []
    for body in RecordedSource(tmp_path, clock):
        rec.times.append(clock.now())
        bodies.append(body)
    assert len(bodies) == 2
    assert rec.times == [ms_to_datetime(5000)] * 2


def test_recorded_source_single_file_and_errors(tmp_path: Path) -> None:
    recorder = PollRecorder(tmp_path)
    recorder.write(PollRecord(1000, 900, 200, "/w", (), "{}", size=2))
    (file,) = tmp_path.iterdir()
    clock = ReplayClock(ms_to_datetime(0))
    assert list(RecordedSource(file, clock)) == ["{}"]
    assert list(iter(RecordedSource(file, ReplayClock(ms_to_datetime(0))))) == ["{}"]
    with pytest.raises(ConfigError, match="not found"):
        RecordedSource(tmp_path / "none", clock)
    file.write_bytes(b"not gzip")
    with pytest.raises(ConfigError, match="cannot read recording"):
        list(RecordedSource(file, clock))


def test_recorded_source_tolerates_a_truncated_tail(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recorder = PollRecorder(tmp_path)
    recorder.write(PollRecord(1000, 900, 200, "/w", (), '{"a": 1}', size=8))
    member = gzip.compress(b'{"receive_ts_ms": 2000, "body": "{}"}\n')
    with recorder.path_for(1000).open("ab") as handle:
        handle.write(member[: len(member) // 2])
    clock = ReplayClock(ms_to_datetime(0))
    with caplog.at_level(logging.WARNING):
        assert list(RecordedSource(tmp_path, clock)) == ['{"a": 1}']
    assert "api.recording_truncated" in caplog.text


def test_poll_record_covers_all_attempts(fake_api: FakeApi, tmp_path: Path) -> None:
    clock = ReplayClock(RECEIVE)

    def advance(seconds: float) -> None:
        clock.advance(dt.timedelta(seconds=seconds))

    fake_api.script = [httpx.Response(500), httpx.Response(500)]
    source = ApiSource(
        config(),
        client=fake_api.client(),
        clock=clock,
        sleep=advance,
        recorder=PollRecorder(tmp_path),
    )
    assert list(source.read())
    (record,) = list(iter_records(tmp_path))
    assert record["attempts"] == 3
    assert record["request_started_ms"] == datetime_to_ms(RECEIVE)  # первая попытка
    assert isinstance(record["receive_ts_ms"], int)
    assert record["latency_ms"] == record["receive_ts_ms"] - datetime_to_ms(RECEIVE) > 0


def test_failed_poll_records_attempts(fake_api: FakeApi, tmp_path: Path) -> None:
    fake_api.script = [httpx.Response(500)] * 3
    source, _ = make_source(fake_api, recorder=PollRecorder(tmp_path))
    assert list(source.read()) == []
    (record,) = list(iter_records(tmp_path))
    assert (record["attempts"], record["error"]) == (3, "retries_exhausted")


def test_stop_during_retries_aborts_without_another_request(fake_api: FakeApi) -> None:
    fake_api.script = [httpx.Response(500)] * 3
    stop = {"now": False}

    def sleep(_seconds: float) -> None:
        stop["now"] = True

    source = ApiSource(
        config(),
        client=fake_api.client(),
        clock=ReplayClock(RECEIVE),
        sleep=sleep,
        should_stop=lambda: stop["now"],
    )
    assert list(source.read()) == []
    assert len(fake_api.requests) == 1
    assert list(source.read()) == []  # остановка активна — запросы не отправляются
    assert len(fake_api.requests) == 1


def test_recorded_start_without_bodies_is_epoch(tmp_path: Path) -> None:
    PollRecorder(tmp_path).write(PollRecord(1000, 900, 500, "/w", (), None, "retries_exhausted"))
    assert recorded_start(tmp_path) == ms_to_datetime(0)
