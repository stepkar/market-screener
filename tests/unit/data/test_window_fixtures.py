"""Каталог оконных фикстур: детерминизм, схема и ожидаемые исходы валидатора."""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import Any, cast

import jsonschema
import pytest
from pydantic import ValidationError

from ms_trend.core.types import DS_COLUMNS, ReasonCode, ResultStatus
from ms_trend.data.window_fixtures import generate_window_fixtures
from ms_trend.service.contract import DsWindowEnvelope

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "fixtures"
RAW_DIR = FIXTURES / "raw"
WINDOWS = FIXTURES / "windows"
STREAMS = FIXTURES / "streams"
RAW_CSV = RAW_DIR / "sample_minutes.csv"
MINUTE = 60_000
SPAN = 63 * MINUTE
STALE_LAG = 20 * MINUTE
MAX_STALENESS_MS = 900_000
ALLOWED = frozenset({"BTCUSDT", "ETHUSDT"})
CONTOUR = (
    "ready",
    "warmup",
    "stale",
    "gap_point_count",
    "invalid_ohlc",
    "unknown_symbol",
    "duplicate_a",
    "duplicate_b",
    "multi_mixed",
)
OPEN_CLOSE_PERM = (0, 4, 2, 3, 1, 5)
SWAPPED_COLUMNS = ["rd_value", "close", "high", "low", "open", "volume"]

_Row = tuple[str, str, str, str, str, str, str]
# фикстура, элемент, символ, состояние, статус, причина, валидность по схеме
EXPECTED_ROWS: tuple[_Row, ...] = (
    ("ready", "0", "BTCUSDT", "READY", "OK", "", "yes"),
    ("warmup", "0", "BTCUSDT", "WARMUP", "NO_SIGNAL", "WARMUP", "yes"),
    ("not_ready", "0", "BTCUSDT", "NOT_READY", "NO_SIGNAL", "NOT_READY", "yes"),
    ("unclosed_bar", "0", "BTCUSDT", "READY", "NO_SIGNAL", "UNCLOSED_BAR", "yes"),
    ("stale", "0", "BTCUSDT", "READY", "NO_SIGNAL", "STALE", "yes"),
    ("gap_point_count", "0", "BTCUSDT", "READY", "NO_SIGNAL", "GAP", "yes"),
    ("gap_bounds", "0", "BTCUSDT", "READY", "NO_SIGNAL", "GAP", "yes"),
    ("nan", "0", "BTCUSDT", "READY", "NO_SIGNAL", "NON_FINITE", "no"),
    ("inf", "0", "BTCUSDT", "READY", "NO_SIGNAL", "NON_FINITE", "no"),
    ("wrong_shape", "0", "BTCUSDT", "READY", "NO_SIGNAL", "WRONG_SHAPE", "yes"),
    ("wrong_columns_order", "0", "BTCUSDT", "READY", "NO_SIGNAL", "SCHEMA_ERROR", "yes"),
    ("invalid_ohlc", "0", "BTCUSDT", "READY", "NO_SIGNAL", "INVALID_VALUES", "yes"),
    ("unknown_symbol", "0", "DOGEUSDT", "READY", "NO_SIGNAL", "UNKNOWN_SYMBOL", "yes"),
    ("duplicate_a", "0", "BTCUSDT", "READY", "OK", "", "yes"),
    ("duplicate_b", "0", "BTCUSDT", "READY", "NO_SIGNAL", "DUPLICATE", "yes"),
    ("multi_mixed", "0", "ETHUSDT", "READY", "OK", "", "yes"),
    ("multi_mixed", "1", "BTCUSDT", "WARMUP", "NO_SIGNAL", "WARMUP", "yes"),
    ("multi_mixed", "2", "ETHUSDT", "READY", "NO_SIGNAL", "INVALID_VALUES", "yes"),
    ("multi_mixed", "3", "DOGEUSDT", "READY", "NO_SIGNAL", "UNKNOWN_SYMBOL", "yes"),
)
_PHRASE_113 = (
    "ключ идемпотентности уже обработан: возвращаем сохранённый результат, повторно не публикуем"
)
_PHRASE_114 = (
    "Повтор возвращает тот же `processing_id` и тот же результат и не публикуется повторно."
)
_IDEMPOTENCY_KEY = (
    "idempotency_key = sha256(symbol | timeframe | windowEndTimestamp | task | model_version)"
)


def _is_finite_number(_checker: object, instance: object) -> bool:
    """Числа в JSON конечны; штатный jsonschema считает NaN/Inf числами."""
    if isinstance(instance, bool) or not isinstance(instance, int | float):
        return False
    return math.isfinite(instance)


def _schema() -> dict[str, Any]:
    loaded = json.loads((ROOT / "contracts" / "ds-window-envelope.v1.schema.json").read_text())
    if not isinstance(loaded, dict):
        raise TypeError("schema must be an object")
    return cast("dict[str, Any]", loaded)


_STOCK = jsonschema.Draft202012Validator(_schema())
_FINITE_CLS = jsonschema.validators.extend(  # type: ignore[no-untyped-call]
    jsonschema.Draft202012Validator,
    type_checker=_STOCK.TYPE_CHECKER.redefine("number", _is_finite_number),
)
_FINITE = cast("jsonschema.protocols.Validator", _FINITE_CLS(_schema()))


def _load_json(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(path.name)
    return cast("dict[str, Any]", loaded)


def _windows() -> dict[str, dict[str, Any]]:
    return {path.stem: _load_json(path) for path in sorted(WINDOWS.glob("*.json"))}


def _item(payload: dict[str, Any], index: int = 0) -> dict[str, Any]:
    items = payload["items"]
    if not isinstance(items, list):
        raise TypeError("items")
    item = items[index]
    if not isinstance(item, dict):
        raise TypeError("item")
    return cast("dict[str, Any]", item)


def _without(item: dict[str, Any], *keys: str) -> dict[str, Any]:
    skipped = set(keys)
    return {key: value for key, value in item.items() if key not in skipped}


def _iso(timestamp_ms: int) -> str:
    moment = dt.datetime.fromtimestamp(timestamp_ms // 1000, tz=dt.UTC)
    return moment.isoformat().replace("+00:00", "Z")


def _now_ms(windows: dict[str, dict[str, Any]]) -> int:
    return int(_item(windows["ready"])["windowEndTimestamp"]) + MINUTE


@cache
def _csv_rows() -> dict[tuple[str, int], list[float]]:
    found: dict[tuple[str, int], list[float]] = {}
    with RAW_CSV.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            key = (record["symbol"], int(record["timestamp"]))
            found[key] = [float(record[column]) for column in DS_COLUMNS]
    return found


@cache
def _banned() -> dict[str, set[int]]:
    payload = json.loads((RAW_DIR / "defects.json").read_text(encoding="utf-8"))
    covered: dict[str, set[int]] = {}
    for defect in payload["defects"]:
        symbol = str(defect["symbol"])
        start = int(defect["timestamp_ms"])
        kind = str(defect["kind"])
        details = defect["details"]
        count = 1
        if kind == "stale_run":
            count = int(details["length"])
        elif kind == "gap":
            count = int(details["missing_minutes"])
        bucket = covered.setdefault(symbol, set())
        bucket.update(start + offset * MINUTE for offset in range(count))
    return covered


def _ohlc_ok(row: list[float]) -> bool:
    _rd, open_, high, low, close, volume = row
    return (
        all(math.isfinite(value) for value in row)
        and open_ > 0
        and high > 0
        and low > 0
        and close > 0
        and volume >= 0
        and high >= max(open_, close)
        and low <= min(open_, close)
    )


def _assert_matches_csv(item: dict[str, Any], symbol: str) -> None:
    features = item["features"]
    start = int(item["windowStartTimestamp"])
    end = int(item["windowEndTimestamp"])
    assert isinstance(features, list)
    assert end - start == (len(features) - 1) * MINUTE
    banned = _banned()[symbol]
    rows = _csv_rows()
    for index, row in enumerate(features):
        assert isinstance(row, list)
        stamped = start + index * MINUTE
        assert stamped not in banned
        assert row == rows[(symbol, stamped)]
        assert _ohlc_ok([float(value) for value in row])


def _parse_main_table(text: str) -> list[_Row]:
    rows: list[_Row] = []
    started = False
    for line in text.splitlines():
        if line.startswith("| fixture |"):
            started = True
            continue
        if not started:
            continue
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and set(cells[0]) <= {"-", ":"}:
            continue
        if len(cells) != 7:
            raise AssertionError(line)
        rows.append((cells[0], cells[1], cells[2], cells[3], cells[4], cells[5], cells[6]))
    return rows


def _parse_pipe_table(section: str) -> list[list[str]]:
    rows: list[list[str]] = []
    seen_header = False
    for line in section.splitlines():
        if not line.startswith("|"):
            if rows:
                break
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not seen_header:
            seen_header = True
            continue
        if cells and set(cells[0]) <= {"-", ":"}:
            continue
        rows.append(cells)
    return rows


def _reject_constant(token: str) -> None:
    raise ValueError(token)


def _names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


# ---------------------------------------------------------------- детерминизм


def test_regenerate_byte_identical(tmp_path: Path) -> None:
    first = tmp_path / "first"
    for folder in ("windows", "streams"):
        path = first / folder
        path.mkdir(parents=True)
        (path / ".gitkeep").write_bytes(b"\n")
    generate_window_fixtures(RAW_CSV, first)
    assert not (first / "windows" / ".gitkeep").exists()
    assert not (first / "streams" / ".gitkeep").exists()

    second = tmp_path / "second"
    generate_window_fixtures(RAW_CSV, second)

    for folder in ("windows", "streams"):
        assert _names(FIXTURES / folder) == _names(first / folder) == _names(second / folder)
        assert ".gitkeep" not in _names(FIXTURES / folder)
        for name in _names(FIXTURES / folder):
            committed = (FIXTURES / folder / name).read_bytes()
            assert committed == (first / folder / name).read_bytes()
            assert committed == (second / folder / name).read_bytes()
            assert b"\r" not in committed
            assert committed.endswith(b"\n")


def test_script_matches_committed(tmp_path: Path) -> None:
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(ROOT / "fixtures" / "make_windows.py"),
            "--raw",
            str(RAW_CSV),
            "--out",
            str(tmp_path),
        ],
        check=True,
        cwd=ROOT,
    )
    for folder in ("windows", "streams"):
        for name in _names(FIXTURES / folder):
            assert (tmp_path / folder / name).read_bytes() == (
                FIXTURES / folder / name
            ).read_bytes()


# --------------------------------------------------------------- схема и таблица


def test_schema_and_model() -> None:
    windows = _windows()
    for name, payload in windows.items():
        raw = (WINDOWS / f"{name}.json").read_text(encoding="utf-8")
        if name in {"nan", "inf"}:
            token = "NaN" if name == "nan" else "Infinity"
            assert token in raw
            assert f'"{token}"' not in raw
            with pytest.raises(ValueError, match=token):
                json.loads(raw, parse_constant=_reject_constant)
            with pytest.raises(ValidationError):
                DsWindowEnvelope.model_validate(payload)
            with pytest.raises(jsonschema.ValidationError):
                _FINITE.validate(payload)
            continue
        DsWindowEnvelope.model_validate(payload)
        _STOCK.validate(payload)
        json.loads(raw, parse_constant=_reject_constant)


def test_expected_table_complete() -> None:
    text = (WINDOWS / "EXPECTED.md").read_text(encoding="utf-8")
    parsed = _parse_main_table(text)
    assert tuple(parsed) == EXPECTED_ROWS
    windows = _windows()
    assert set(windows) == {row[0] for row in EXPECTED_ROWS}
    assert {path.name for path in WINDOWS.iterdir()} == {f"{name}.json" for name in windows} | {
        "EXPECTED.md"
    }
    codes = {code.value for code in ReasonCode}
    statuses = {status.value for status in ResultStatus}
    counts: dict[str, int] = {}
    for fixture, item, symbol, state, status, reason, schema_valid in parsed:
        assert status in statuses
        if status == ResultStatus.OK.value:
            assert reason == ""
        else:
            assert reason in codes
        assert schema_valid in {"yes", "no"}
        payload_item = _item(windows[fixture], int(item))
        assert payload_item["symbol"] == symbol
        assert payload_item["state"] == state
        counts[fixture] = counts.get(fixture, 0) + 1
    for name, payload in windows.items():
        items = payload["items"]
        assert isinstance(items, list)
        assert counts[name] == len(items)


def test_expected_notes_and_streams_section() -> None:
    text = (WINDOWS / "EXPECTED.md").read_text(encoding="utf-8")
    now = _now_ms(_windows())
    assert "MS_ALLOWED_SYMBOLS=BTCUSDT,ETHUSDT" in text
    assert "MS_MAX_STALENESS_S=900" in text
    assert f"now={now}" in text
    assert "task `direction_state`" in text
    assert "timeframe `1m`" in text
    assert "pydantic rejects NaN/Inf before NON_FINITE check" in text
    assert "to `NON_FINITE` (not `SCHEMA_ERROR`)" in text
    assert "Only `1m` is a supported timeframe for this project." in text
    assert _PHRASE_113 in text
    assert _PHRASE_114 in text
    assert _IDEMPOTENCY_KEY in text
    assert "duplicate_a` then `duplicate_b`" in text
    assert "now = windowEnd + 60 s" in text

    contour = text.split("### `contour.jsonl`", 1)[1].split("### `ready_sequence.jsonl`", 1)[0]
    by_fixture: dict[str, list[_Row]] = {}
    for spec in EXPECTED_ROWS:
        by_fixture.setdefault(spec[0], []).append(spec)
    expected_contour: list[list[str]] = []
    for line_no, name in enumerate(CONTOUR):
        for spec in by_fixture[name]:
            expected_contour.append([str(line_no), name, spec[1], spec[2], spec[4], spec[5]])
    assert _parse_pipe_table(contour) == expected_contour

    sequence = text.split("### `ready_sequence.jsonl`", 1)[1]
    sequence_rows = _parse_pipe_table(sequence)
    assert len(sequence_rows) == 10
    for index, documented in enumerate(sequence_rows):
        assert documented[0] == str(index)
        assert documented[1] == "BTCUSDT"
        assert documented[3] == "OK"
        assert documented[4] == ""


# -------------------------------------------------------------------- свойства


def test_clock_and_envelope_shape() -> None:
    windows = _windows()
    now = _now_ms(windows)
    text = (WINDOWS / "EXPECTED.md").read_text(encoding="utf-8")
    assert f"now={now}" in text
    for name, payload in windows.items():
        assert payload["contractVersion"] == "model-window-64x6-v1"
        assert payload["timeframe"] == "1m"
        assert payload["lookbackSteps"] == 64
        if name == "wrong_columns_order":
            assert payload["featureColumns"] == SWAPPED_COLUMNS
        else:
            assert payload["featureColumns"] == list(DS_COLUMNS)
        if name == "duplicate_b":
            assert payload["generatedAt"] == _iso(now + 1000)
        else:
            assert payload["generatedAt"] == _iso(now)
        items = payload["items"]
        assert isinstance(items, list)
        for item in items:
            assert isinstance(item, dict)
            end = int(cast("dict[str, Any]", item)["windowEndTimestamp"])
            if name == "stale":
                assert end == now - STALE_LAG
                assert now - end > MAX_STALENESS_MS
            elif name == "unclosed_bar":
                assert end == now
                assert now < end + MINUTE
            else:
                assert MINUTE <= now - end <= MAX_STALENESS_MS


def test_ready_warmup_not_ready_and_stale() -> None:
    windows = _windows()
    ready = _item(windows["ready"])
    assert ready["symbol"] == "BTCUSDT"
    assert ready["state"] == "READY"
    assert ready["reason"] is None
    assert ready["pointsCollected"] == 64
    assert ready["expectedPoints"] == 64
    features = ready["features"]
    assert isinstance(features, list)
    assert len(features) == 64
    assert all(isinstance(row, list) and len(row) == 6 for row in features)
    assert int(ready["windowEndTimestamp"]) - int(ready["windowStartTimestamp"]) == SPAN
    _assert_matches_csv(ready, "BTCUSDT")

    warmup = _item(windows["warmup"])
    assert warmup["state"] == "WARMUP"
    assert warmup["reason"] == "not_enough_points"
    assert warmup["pointsCollected"] == 40
    assert warmup["expectedPoints"] == 64
    assert warmup["symbol"] == "BTCUSDT"
    assert warmup["features"] == features[-40:]
    assert warmup["windowEndTimestamp"] == ready["windowEndTimestamp"]
    assert int(warmup["windowEndTimestamp"]) - int(warmup["windowStartTimestamp"]) == 39 * MINUTE
    _assert_matches_csv(warmup, "BTCUSDT")

    not_ready = _item(windows["not_ready"])
    assert not_ready["state"] == "NOT_READY"
    assert not_ready["reason"] == "not_ready"
    assert not_ready["pointsCollected"] == 0
    assert not_ready["expectedPoints"] == 64
    assert not_ready["features"] == []
    assert _without(not_ready, "state", "reason", "pointsCollected", "features") == _without(
        ready, "state", "reason", "pointsCollected", "features"
    )

    stale = _item(windows["stale"])
    assert stale["state"] == "READY"
    assert stale["reason"] is None
    assert stale["pointsCollected"] == stale["expectedPoints"] == 64
    assert int(stale["windowEndTimestamp"]) - int(stale["windowStartTimestamp"]) == SPAN
    _assert_matches_csv(stale, "BTCUSDT")
    assert stale["windowEndTimestamp"] != ready["windowEndTimestamp"]

    unclosed = _item(windows["unclosed_bar"])
    assert unclosed["state"] == "READY"
    assert unclosed["pointsCollected"] == unclosed["expectedPoints"] == 64
    assert int(unclosed["windowEndTimestamp"]) - int(unclosed["windowStartTimestamp"]) == SPAN
    assert int(unclosed["windowEndTimestamp"]) == int(ready["windowEndTimestamp"]) + MINUTE
    _assert_matches_csv(unclosed, "BTCUSDT")


def test_broken_fixtures_differ_only_as_intended() -> None:
    windows = _windows()
    ready = _item(windows["ready"])
    ready_features = ready["features"]

    gap_count = _item(windows["gap_point_count"])
    assert gap_count["pointsCollected"] == 63
    assert gap_count["expectedPoints"] == 64
    assert len(gap_count["features"]) == 64
    assert all(len(row) == 6 for row in gap_count["features"])
    assert _without(gap_count, "pointsCollected") == _without(ready, "pointsCollected")

    gap_bounds = _item(windows["gap_bounds"])
    assert gap_bounds["pointsCollected"] == 64
    assert len(gap_bounds["features"]) == 64
    end = int(gap_bounds["windowEndTimestamp"])
    assert gap_bounds["windowStartTimestamp"] == end - 64 * MINUTE
    assert end - int(gap_bounds["windowStartTimestamp"]) != SPAN
    assert _without(gap_bounds, "windowStartTimestamp") == _without(ready, "windowStartTimestamp")

    nan = _item(windows["nan"])
    assert math.isnan(float(nan["features"][0][0]))
    assert _without(nan, "features") == _without(ready, "features")
    _assert_one_cell(nan["features"], ready_features, math.isnan)

    inf = _item(windows["inf"])
    assert math.isinf(float(inf["features"][0][0]))
    assert _without(inf, "features") == _without(ready, "features")
    _assert_one_cell(inf["features"], ready_features, math.isinf)

    wrong_shape = _item(windows["wrong_shape"])
    assert wrong_shape["pointsCollected"] == 64
    assert wrong_shape["features"] == ready_features[:63]
    assert len(wrong_shape["features"]) == 63
    assert _without(wrong_shape, "features") == _without(ready, "features")

    swapped = _item(windows["wrong_columns_order"])
    assert windows["wrong_columns_order"]["featureColumns"] == SWAPPED_COLUMNS
    for new, old in zip(swapped["features"], ready_features, strict=True):
        assert [new[index] for index in OPEN_CLOSE_PERM] == old
    assert _without(swapped, "features") == _without(ready, "features")

    invalid = _item(windows["invalid_ohlc"])
    assert _without(invalid, "features") == _without(ready, "features")
    _assert_single_high_break(invalid["features"], ready_features)

    unknown = _item(windows["unknown_symbol"])
    assert unknown["symbol"] == "DOGEUSDT"
    assert unknown["symbol"] not in ALLOWED
    assert _without(unknown, "symbol") == _without(ready, "symbol")


def test_duplicate_pair_uses_a_distinct_fresh_window() -> None:
    windows = _windows()
    ready = _item(windows["ready"])
    duplicate_a = windows["duplicate_a"]
    duplicate_b = windows["duplicate_b"]
    dup_item = _item(duplicate_a)
    now = _now_ms(windows)
    dup_end = int(dup_item["windowEndTimestamp"])
    assert dup_end != int(ready["windowEndTimestamp"])
    assert abs(now - dup_end) <= MAX_STALENESS_MS
    assert now - dup_end <= MAX_STALENESS_MS
    _assert_matches_csv(dup_item, "BTCUSDT")
    assert _item(duplicate_b) == dup_item
    assert _without(duplicate_b, "generatedAt") == _without(duplicate_a, "generatedAt")
    later = dt.datetime.fromisoformat(str(duplicate_b["generatedAt"]).replace("Z", "+00:00"))
    earlier = dt.datetime.fromisoformat(str(duplicate_a["generatedAt"]).replace("Z", "+00:00"))
    assert later - earlier == dt.timedelta(seconds=1)


def _assert_one_cell(
    mutated: list[list[float]],
    original: list[list[float]],
    predicate: Any,
) -> None:
    assert len(mutated) == len(original) == 64
    seen = False
    for row_index, (new, old) in enumerate(zip(mutated, original, strict=True)):
        assert len(new) == len(old) == 6
        for col_index, (left, right) in enumerate(zip(new, old, strict=True)):
            if row_index == 0 and col_index == 0:
                assert predicate(left)
                assert left != right
                seen = True
            else:
                assert left == right
    assert seen


def _assert_single_high_break(mutated: list[list[float]], original: list[list[float]]) -> None:
    diffs = [
        index for index, (new, old) in enumerate(zip(mutated, original, strict=True)) if new != old
    ]
    assert diffs == [0]
    new = mutated[0]
    old = original[0]
    assert new[0] == old[0]
    assert new[1] == old[1]
    assert new[2] != old[2]
    assert new[3:] == old[3:]
    _rd, open_, high, low, close, volume = (float(value) for value in new)
    assert high < max(open_, close)
    assert low <= min(open_, close)
    assert min(open_, high, low, close) > 0
    assert volume >= 0


def test_multi_mixed() -> None:
    windows = _windows()
    now = _now_ms(windows)
    items = windows["multi_mixed"]["items"]
    assert isinstance(items, list)
    assert len(items) == 4
    eth, warmup, invalid, unknown = (cast("dict[str, Any]", item) for item in items)
    assert eth["symbol"] == "ETHUSDT"
    assert eth["state"] == "READY"
    assert eth["reason"] is None
    assert eth["pointsCollected"] == 64
    assert int(eth["windowEndTimestamp"]) - int(eth["windowStartTimestamp"]) == SPAN
    _assert_matches_csv(eth, "ETHUSDT")
    assert abs(now - int(eth["windowEndTimestamp"])) <= MAX_STALENESS_MS

    assert warmup == _item(windows["warmup"])

    assert invalid["symbol"] == "ETHUSDT"
    assert invalid["state"] == "READY"
    assert invalid["pointsCollected"] == 64
    assert invalid["windowEndTimestamp"] != eth["windowEndTimestamp"]
    assert abs(now - int(invalid["windowEndTimestamp"])) <= MAX_STALENESS_MS
    assert int(invalid["windowEndTimestamp"]) - int(invalid["windowStartTimestamp"]) == SPAN
    _assert_csv_except_high(invalid, "ETHUSDT")

    assert unknown == _item(windows["unknown_symbol"])


def _assert_csv_except_high(item: dict[str, Any], symbol: str) -> None:
    features = item["features"]
    start = int(item["windowStartTimestamp"])
    assert isinstance(features, list)
    rows = _csv_rows()
    banned = _banned()[symbol]
    broken = 0
    for index, row in enumerate(features):
        assert isinstance(row, list)
        stamped = start + index * MINUTE
        assert stamped not in banned
        original = rows[(symbol, stamped)]
        if row == original:
            assert _ohlc_ok([float(value) for value in row])
            continue
        broken += 1
        assert [row[0], row[1], *row[3:]] == [original[0], original[1], *original[3:]]
        high = float(row[2])
        assert high < max(float(row[1]), float(row[4]))
        assert float(row[3]) <= min(float(row[1]), float(row[4]))
    assert broken == 1


# ----------------------------------------------------------------------- потоки


def test_streams_strict_and_sliding() -> None:
    contour = (STREAMS / "contour.jsonl").read_text(encoding="utf-8")
    assert contour.endswith("\n")
    lines = contour.splitlines()
    assert len(lines) == len(CONTOUR)
    windows = _windows()
    for name, line in zip(CONTOUR, lines, strict=True):
        loaded = json.loads(line, parse_constant=_reject_constant)
        assert isinstance(loaded, dict)
        assert line == json.dumps(loaded, separators=(",", ":"), sort_keys=False, allow_nan=False)
        assert " " not in line
        DsWindowEnvelope.model_validate(loaded)
        _STOCK.validate(loaded)
        assert loaded == windows[name]

    sequence_text = (STREAMS / "ready_sequence.jsonl").read_text(encoding="utf-8")
    assert sequence_text.endswith("\n")
    sequence = sequence_text.splitlines()
    assert len(sequence) == 10
    documented = _parse_pipe_table(
        (WINDOWS / "EXPECTED.md")
        .read_text(encoding="utf-8")
        .split("### `ready_sequence.jsonl`", 1)[1]
    )
    previous_end: int | None = None
    previous_features: list[list[float]] | None = None
    for index, line in enumerate(sequence):
        loaded = json.loads(line, parse_constant=_reject_constant)
        assert isinstance(loaded, dict)
        payload = cast("dict[str, Any]", loaded)
        assert line == json.dumps(payload, separators=(",", ":"), sort_keys=False, allow_nan=False)
        DsWindowEnvelope.model_validate(payload)
        _STOCK.validate(payload)
        assert payload["featureColumns"] == list(DS_COLUMNS)
        item = _item(payload)
        assert item["symbol"] == "BTCUSDT"
        assert item["state"] == "READY"
        assert item["reason"] is None
        assert item["pointsCollected"] == 64
        assert int(item["windowEndTimestamp"]) - int(item["windowStartTimestamp"]) == SPAN
        _assert_matches_csv(item, "BTCUSDT")
        end = int(item["windowEndTimestamp"])
        assert payload["generatedAt"] == _iso(end + MINUTE)
        assert documented[index][2] == str(end)
        features = item["features"]
        assert isinstance(features, list)
        if previous_end is not None and previous_features is not None:
            assert end == previous_end + MINUTE
            assert features[:-1] == previous_features[1:]
        previous_end = end
        previous_features = cast("list[list[float]]", features)


def test_contour_idempotency_keys_are_first_seen() -> None:
    """До идемпотентности доходят OK/DUPLICATE; DUPLICATE — только если ключ уже встречался.

    Stale — строго ``now - windowEnd > 900 s``; незакрытый бар — ``now < windowEnd + 60 s``.
    Ключи в ``ready_sequence.jsonl`` уникальны.
    """
    windows = _windows()
    now = _now_ms(windows)
    text = (WINDOWS / "EXPECTED.md").read_text(encoding="utf-8")
    contour_doc = text.split("### `contour.jsonl`", 1)[1].split("### `ready_sequence.jsonl`", 1)[0]
    documented: dict[int, list[list[str]]] = {}
    for row in _parse_pipe_table(contour_doc):
        documented.setdefault(int(row[0]), []).append(row)

    seen: set[tuple[str, str, int]] = set()
    lines = (STREAMS / "contour.jsonl").read_text(encoding="utf-8").splitlines()
    assert set(documented) == set(range(len(lines)))
    for line_no, line in enumerate(lines):
        payload = json.loads(line)
        assert isinstance(payload, dict)
        envelope = cast("dict[str, Any]", payload)
        items = envelope["items"]
        assert isinstance(items, list)
        rows = documented[line_no]
        assert len(rows) == len(items)
        timeframe = str(envelope["timeframe"])
        for index, (row, raw_item) in enumerate(zip(rows, items, strict=True)):
            assert isinstance(raw_item, dict)
            item = cast("dict[str, Any]", raw_item)
            status, reason = row[4], row[5]
            assert row[2] == str(index)
            assert row[3] == item["symbol"]
            end = int(item["windowEndTimestamp"])
            if reason == ReasonCode.STALE.value:
                assert now - end > MAX_STALENESS_MS
            if reason == ReasonCode.UNCLOSED_BAR.value:
                assert now < end + MINUTE
            reaches = status == ResultStatus.OK.value or reason == ReasonCode.DUPLICATE.value
            if not reaches:
                continue
            assert MINUTE <= now - end <= MAX_STALENESS_MS
            key = (str(item["symbol"]), timeframe, end)
            assert (reason == ReasonCode.DUPLICATE.value) is (key in seen)
            seen.add(key)

    sequence_keys: list[tuple[str, str, int]] = []
    sequence = (STREAMS / "ready_sequence.jsonl").read_text(encoding="utf-8").splitlines()
    for line in sequence:
        payload = json.loads(line)
        assert isinstance(payload, dict)
        envelope = cast("dict[str, Any]", payload)
        item = _item(envelope)
        sequence_keys.append(
            (str(item["symbol"]), str(envelope["timeframe"]), int(item["windowEndTimestamp"]))
        )
    assert len(sequence_keys) == len(set(sequence_keys))
    assert sequence_keys


def test_no_signal_barrier() -> None:
    for directory in (WINDOWS, STREAMS):
        for path in directory.iterdir():
            assert b"signal_barrier" not in path.read_bytes()
