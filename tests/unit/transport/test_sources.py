"""Sources: FixtureSource clock driving, line parsing, ApiSource stub."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from ms_trend.core.errors import ConfigError
from ms_trend.service.clock import ReplayClock, ms_to_datetime
from ms_trend.transport.sources import (
    ApiSource,
    FixtureSource,
    line_clock_target,
    stream_start,
)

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
    assert len(lines) == 2  # blank lines skipped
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


def test_api_source_is_a_stub_and_hides_token() -> None:
    source = ApiSource("https://ds.example/api", SecretStr("SRC_TOKEN_zzz"))
    assert "SRC_TOKEN_zzz" not in repr(source)
    assert "set" in repr(source)
    with pytest.raises(NotImplementedError, match="API contract not issued yet"):
        source.read()
    with pytest.raises(NotImplementedError):
        iter(source)
    assert "unset" in repr(ApiSource("https://ds.example/api"))


@pytest.mark.parametrize("url", [None, ""])
def test_api_source_requires_url(url: str | None) -> None:
    with pytest.raises(ConfigError, match="source_url"):
        ApiSource(url)
