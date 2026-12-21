"""Сверка валидатора с fixtures/windows/EXPECTED.md (таблица парсится, не хардкодится)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from ms_trend.core.types import ReasonCode, ResultStatus
from ms_trend.service.clock import FixedClock, ReplayClock, ms_to_datetime
from ms_trend.service.validator import EnvelopeVerdict, WindowKey, WindowValidator, WindowVerdict

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures"
EXPECTED_MD = (FIXTURES / "windows" / "EXPECTED.md").read_text(encoding="utf-8")


@dataclass(frozen=True)
class Row:
    fixture: str
    item: int
    symbol: str
    status: ResultStatus
    reason: ReasonCode | None


def _table(header_prefix: str) -> list[list[str]]:
    lines = EXPECTED_MD.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(header_prefix))
    rows: list[list[str]] = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def _reason(text: str) -> ReasonCode | None:
    return ReasonCode(text) if text else None


ROWS = [
    Row(r[0], int(r[1]), r[2], ResultStatus(r[4]), _reason(r[5]))
    for r in _table("| fixture | item |")
]
_NOW_MATCH = re.search(r"`NOW_MS` is .*?\(`(\d+)`\)|now=(\d+)", EXPECTED_MD)
assert _NOW_MATCH is not None
NOW_MS = int(_NOW_MATCH.group(1) or _NOW_MATCH.group(2))
ALLOWED = ("BTCUSDT", "ETHUSDT")


def make_validator(now_ms: int = NOW_MS, seen: set[WindowKey] | None = None) -> WindowValidator:
    return WindowValidator(
        allowed_symbols=ALLOWED,
        max_staleness_s=900,
        clock=FixedClock(ms_to_datetime(now_ms)),
        is_duplicate=(lambda k: k in seen) if seen is not None else None,
    )


def run(
    validator: WindowValidator, raw: bytes, seen: set[WindowKey] | None = None
) -> EnvelopeVerdict:
    result = validator.validate_envelope(raw)
    if seen is not None:
        seen.update(v.key for v in result.verdicts if v.ok and v.key is not None)
    return result


def _verdict(fixture: str, item: int, seen: set[WindowKey]) -> WindowVerdict:
    if fixture == "duplicate_b":  # требует предварительной обработки duplicate_a
        run(
            make_validator(seen=seen),
            (FIXTURES / "windows" / "duplicate_a.json").read_bytes(),
            seen,
        )
    raw = (FIXTURES / "windows" / f"{fixture}.json").read_bytes()
    return run(make_validator(seen=seen), raw, seen).verdicts[item]


@pytest.mark.parametrize("row", ROWS, ids=lambda r: f"{r.fixture}[{r.item}]")
def test_fixture_rows(row: Row) -> None:
    verdict = _verdict(row.fixture, row.item, set())
    assert verdict.item_index == row.item
    assert verdict.symbol == row.symbol
    assert verdict.ok == (row.status is ResultStatus.OK)
    assert verdict.reason == row.reason
    assert (verdict.window is not None) == verdict.ok


def test_every_fixture_file_is_in_table() -> None:
    files = {p.stem for p in (FIXTURES / "windows").glob("*.json")}
    assert files == {r.fixture for r in ROWS}


def test_reason_coverage() -> None:
    expected = {
        ReasonCode.NOT_READY,
        ReasonCode.WARMUP,
        ReasonCode.SCHEMA_ERROR,
        ReasonCode.WRONG_SHAPE,
        ReasonCode.NON_FINITE,
        ReasonCode.INVALID_VALUES,
        ReasonCode.UNKNOWN_SYMBOL,
        ReasonCode.GAP,
        ReasonCode.UNCLOSED_BAR,
        ReasonCode.STALE,
        ReasonCode.DUPLICATE,
    }
    assert {r.reason for r in ROWS if r.reason is not None} >= expected


def test_multi_mixed_isolated_items() -> None:
    raw = (FIXTURES / "windows" / "multi_mixed.json").read_bytes()
    result = make_validator().validate_envelope(raw)
    assert result.envelope_reason is None
    assert [v.item_index for v in result.verdicts] == [0, 1, 2, 3]
    assert [v.symbol for v in result.verdicts] == ["ETHUSDT", "BTCUSDT", "ETHUSDT", "DOGEUSDT"]
    assert [v.reason for v in result.verdicts] == [
        None,
        ReasonCode.WARMUP,
        ReasonCode.INVALID_VALUES,
        ReasonCode.UNKNOWN_SYMBOL,
    ]


def test_duplicate_pair_on_staleness_boundary() -> None:
    seen: set[WindowKey] = set()
    validator = make_validator(seen=seen)
    a = run(validator, (FIXTURES / "windows" / "duplicate_a.json").read_bytes(), seen).verdicts[0]
    b = run(validator, (FIXTURES / "windows" / "duplicate_b.json").read_bytes(), seen).verdicts[0]
    assert a.ok
    assert b.reason is ReasonCode.DUPLICATE
    assert a.key == b.key


def _stream_lines(name: str) -> list[bytes]:
    return [ln.encode() for ln in (FIXTURES / "streams" / name).read_text().splitlines() if ln]


def test_contour_stream_matches_table() -> None:
    stream_rows = _table("| line | fixture | item |")
    seen: set[WindowKey] = set()
    validator = make_validator(seen=seen)
    results = [run(validator, line, seen) for line in _stream_lines("contour.jsonl")]
    assert stream_rows
    for r in stream_rows:
        verdict = results[int(r[0])].verdicts[int(r[2])]
        assert verdict.symbol == r[3]
        assert verdict.ok == (r[4] == "OK")
        assert verdict.reason == _reason(r[5])


def test_ready_sequence_all_ok_with_replay_clock() -> None:
    lines = _stream_lines("ready_sequence.jsonl")
    assert len(lines) == 10
    clock = ReplayClock(ms_to_datetime(0))
    seen: set[WindowKey] = set()
    validator = WindowValidator(
        allowed_symbols=ALLOWED,
        max_staleness_s=900,
        clock=clock,
        is_duplicate=lambda k: k in seen,
    )
    table = _table("| line | symbol | windowEndTimestamp |")
    assert len(table) == len(lines)
    for row, line in zip(table, lines, strict=True):
        end = json.loads(line)["items"][0]["windowEndTimestamp"]
        assert end == int(row[2])
        clock.set(ms_to_datetime(end + 60_000))
        result = run(validator, line, seen)
        assert len(result.verdicts) == 1
        verdict = result.verdicts[0]
        assert verdict.ok == (row[3] == "OK")
        assert verdict.reason == _reason(row[4])
        assert verdict.symbol == row[1]
        assert verdict.key is not None
        assert verdict.key.window_end_ts_ms == int(row[2])
