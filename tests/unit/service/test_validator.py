"""Synthetic-mutation tests for service.validator (precedence, boundaries, fuzz)."""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ms_trend.core.types import ReasonCode
from ms_trend.service.clock import FixedClock, ReplayClock, ms_to_datetime
from ms_trend.service.validator import (
    EnvelopeVerdict,
    WindowKey,
    WindowValidator,
    WindowVerdict,
)

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "windows"
READY: dict[str, Any] = json.loads((FIXTURES / "ready.json").read_text())
END_MS: int = READY["items"][0]["windowEndTimestamp"]
NOW_MS = END_MS + 60_000
ALLOWED = ("BTCUSDT", "ETHUSDT")


def validator(**kwargs: Any) -> WindowValidator:
    params: dict[str, Any] = {
        "allowed_symbols": ALLOWED,
        "max_staleness_s": 900,
        "clock": FixedClock(ms_to_datetime(NOW_MS)),
    }
    params.update(kwargs)
    return WindowValidator(**params)


def payload() -> dict[str, Any]:
    return copy.deepcopy(READY)


def first(raw: Any, **kwargs: Any) -> WindowVerdict:
    result = validator(**kwargs).validate_envelope(raw)
    assert result.envelope_reason is None
    assert len(result.verdicts) == 1
    return result.verdicts[0]


def reason_of(raw: Any, **kwargs: Any) -> ReasonCode | None:
    return first(raw, **kwargs).reason


def test_ready_ok() -> None:
    v = first(payload())
    assert v.ok
    assert v.reason is None
    assert v.detail is None
    assert v.key == WindowKey("BTCUSDT", "1m", END_MS)
    assert v.window is not None


def test_input_forms_equivalent() -> None:
    text = json.dumps(payload())
    for raw in (payload(), text, text.encode()):
        assert first(raw).ok


# --- precedence matrix ----------------------------------------------------------------------


def _wrong_shape_and_nan(p: dict[str, Any]) -> None:
    p["items"][0]["features"] = p["items"][0]["features"][:-1]
    p["items"][0]["features"][0][0] = float("nan")


def _nan_and_invalid(p: dict[str, Any]) -> None:
    p["items"][0]["features"][0][0] = float("nan")
    p["items"][0]["features"][1][1] = -1.0


def _unknown_and_gap(p: dict[str, Any]) -> None:
    p["items"][0]["symbol"] = "DOGEUSDT"
    p["items"][0]["pointsCollected"] = 63


def _gap_and_stale(p: dict[str, Any]) -> None:
    p["items"][0]["pointsCollected"] = 63
    p["items"][0]["windowEndTimestamp"] -= 3_600_000
    p["items"][0]["windowStartTimestamp"] -= 3_600_000


def _warmup_and_columns(p: dict[str, Any]) -> None:
    p["items"][0]["state"] = "WARMUP"
    p["featureColumns"] = list(reversed(p["featureColumns"]))


def _invalid_and_unknown(p: dict[str, Any]) -> None:
    p["items"][0]["features"][5][2] = 0.0001
    p["items"][0]["symbol"] = "DOGEUSDT"


def _schema_and_shape(p: dict[str, Any]) -> None:
    p["featureColumns"] = []
    p["items"][0]["features"] = []


def _not_ready_and_extra(p: dict[str, Any]) -> None:
    p["items"][0]["state"] = "NOT_READY"
    p["items"][0]["extra"] = 1


def _stale_and_duplicate(p: dict[str, Any]) -> None:
    p["items"][0]["windowEndTimestamp"] -= 3_600_000
    p["items"][0]["windowStartTimestamp"] -= 3_600_000


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (_wrong_shape_and_nan, ReasonCode.WRONG_SHAPE),
        (_nan_and_invalid, ReasonCode.NON_FINITE),
        (_unknown_and_gap, ReasonCode.UNKNOWN_SYMBOL),
        (_gap_and_stale, ReasonCode.GAP),
        (_warmup_and_columns, ReasonCode.WARMUP),
        (_invalid_and_unknown, ReasonCode.INVALID_VALUES),
        (_schema_and_shape, ReasonCode.SCHEMA_ERROR),
        (_not_ready_and_extra, ReasonCode.NOT_READY),
        (_stale_and_duplicate, ReasonCode.STALE),
    ],
)
def test_precedence(mutate: Any, expected: ReasonCode) -> None:
    p = payload()
    mutate(p)
    assert reason_of(p, is_duplicate=lambda _k: True) == expected


def test_duplicate_is_last() -> None:
    assert reason_of(payload(), is_duplicate=lambda _k: True) is ReasonCode.DUPLICATE
    assert reason_of(payload(), is_duplicate=lambda _k: False) is None
    assert reason_of(payload()) is None


def test_duplicate_hook_receives_key() -> None:
    seen: list[WindowKey] = []

    def hook(key: WindowKey) -> bool:
        seen.append(key)
        return False

    first(payload(), is_duplicate=hook)
    assert seen == [WindowKey("BTCUSDT", "1m", END_MS)]


def test_duplicate_hook_failure_is_fail_closed() -> None:
    def boom(_k: WindowKey) -> bool:
        raise RuntimeError

    v = first(payload(), is_duplicate=boom)
    assert not v.ok
    assert v.reason is ReasonCode.SCHEMA_ERROR
    assert v.symbol == "BTCUSDT"
    assert v.key == WindowKey("BTCUSDT", "1m", END_MS)


def test_warmup_and_not_ready_carry_key_when_readable() -> None:
    for state in ("WARMUP", "NOT_READY"):
        p = payload()
        p["items"][0]["state"] = state
        assert first(p).key == WindowKey("BTCUSDT", "1m", END_MS)
    p = payload()
    p["items"][0]["state"] = "WARMUP"
    del p["items"][0]["windowEndTimestamp"]
    assert first(p).key is None
    p = payload()
    p["items"][0]["state"] = "WARMUP"
    p["items"][0]["symbol"] = ""
    assert first(p).key is None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1.0])
def test_constructor_rejects_bad_staleness(bad: float) -> None:
    with pytest.raises(ValueError, match="max_staleness_s"):
        validator(max_staleness_s=bad)


@pytest.mark.parametrize("bad", [0, -1])
def test_constructor_rejects_bad_lookback(bad: int) -> None:
    with pytest.raises(ValueError, match="lookback_steps"):
        validator(lookback_steps=bad)


def test_mapping_proxy_input_accepted() -> None:
    assert first(MappingProxyType(payload())).ok


def test_now_read_once_per_envelope() -> None:
    clock = ReplayClock(ms_to_datetime(NOW_MS))

    class Ticking:
        calls = 0

        def now(self) -> dt.datetime:
            self.calls += 1
            clock.advance(dt.timedelta(seconds=100))
            return clock.now()

    ticking = Ticking()
    p = payload()
    p["items"] = [copy.deepcopy(p["items"][0]) for _ in range(3)]
    # first read = END+160 s... would be STALE from the 2nd read on if read per item
    ticking_validator = validator(clock=ticking, max_staleness_s=170)
    result = ticking_validator.validate_envelope(p)
    assert ticking.calls == 1
    assert [v.ok for v in result.verdicts] == [True, True, True]


# --- GAP ------------------------------------------------------------------------------------


@pytest.mark.parametrize("count", [0, 63, 65, -1])
def test_gap_points_collected(count: int) -> None:
    p = payload()
    p["items"][0]["pointsCollected"] = count
    assert reason_of(p) is ReasonCode.GAP


@pytest.mark.parametrize("count", [0, 63, 65])
def test_gap_expected_points(count: int) -> None:
    p = payload()
    p["items"][0]["expectedPoints"] = count
    assert reason_of(p) is ReasonCode.GAP


def test_points_collected_differs_from_expected_points_is_gap() -> None:
    p = payload()
    p["items"][0]["pointsCollected"] = 60
    p["items"][0]["expectedPoints"] = 64
    assert reason_of(p) is ReasonCode.GAP


@pytest.mark.parametrize("delta", [-1, 1, -60_000, 60_000])
def test_gap_bounds(delta: int) -> None:
    p = payload()
    p["items"][0]["windowStartTimestamp"] += delta
    assert reason_of(p) is ReasonCode.GAP


def test_continuity_not_inferred_from_features() -> None:
    p = payload()
    p["items"][0]["features"] = [copy.copy(p["items"][0]["features"][0]) for _ in range(64)]
    assert reason_of(p) is None  # identical rows: still OK, only the counts and bounds matter


# --- STALE ----------------------------------------------------------------------------------


def test_stale_boundary() -> None:
    at_boundary = ms_to_datetime(END_MS) + dt.timedelta(seconds=900)
    assert reason_of(payload(), clock=FixedClock(at_boundary)) is None
    just_over = at_boundary + dt.timedelta(milliseconds=1)
    assert reason_of(payload(), clock=FixedClock(just_over)) is ReasonCode.STALE
    assert reason_of(payload(), max_staleness_s=900.001, clock=FixedClock(just_over)) is None


def test_default_like_age_of_five_minutes_is_fresh() -> None:
    five_min = ms_to_datetime(END_MS + 60_000 + 5 * 60_000)
    assert reason_of(payload(), clock=FixedClock(five_min)) is None


# --- UNCLOSED_BAR ---------------------------------------------------------------------------


def test_unclosed_bar_boundary() -> None:
    closes = END_MS + 60_000
    assert reason_of(payload(), clock=FixedClock(ms_to_datetime(closes))) is None
    verdict = first(payload(), clock=FixedClock(ms_to_datetime(closes - 1)))
    assert verdict.reason is ReasonCode.UNCLOSED_BAR
    assert verdict.key == WindowKey("BTCUSDT", "1m", END_MS)


def test_future_window_is_unclosed() -> None:
    clock = FixedClock(ms_to_datetime(END_MS - 10**6))
    assert reason_of(payload(), clock=clock) is ReasonCode.UNCLOSED_BAR


def test_clock_skew_tolerance_moves_the_boundary() -> None:
    clock = FixedClock(ms_to_datetime(END_MS + 60_000 - 1000))
    assert reason_of(payload(), clock=clock) is ReasonCode.UNCLOSED_BAR
    assert reason_of(payload(), clock=clock, clock_skew_s=1.0) is None
    assert reason_of(payload(), clock=clock, clock_skew_s=0.999) is ReasonCode.UNCLOSED_BAR


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_constructor_rejects_bad_clock_skew(bad: float) -> None:
    with pytest.raises(ValueError, match="clock_skew_s"):
        validator(clock_skew_s=bad)


def test_unclosed_precedes_stale_and_follows_gap() -> None:
    clock = FixedClock(ms_to_datetime(END_MS))
    p = payload()
    p["items"][0]["pointsCollected"] = 63
    assert reason_of(p, clock=clock) is ReasonCode.GAP
    assert reason_of(payload(), clock=clock, is_duplicate=lambda _k: True) is (
        ReasonCode.UNCLOSED_BAR
    )


def test_stale_ignores_generated_at() -> None:
    p = payload()
    p["generatedAt"] = "2000-01-01T00:00:00Z"
    assert reason_of(p) is None


def test_naive_clock_fails_closed() -> None:
    class NaiveClock:
        def now(self) -> dt.datetime:
            return dt.datetime(2026, 1, 1)

    result = validator(clock=NaiveClock()).validate_envelope(payload())
    assert result.envelope_reason is ReasonCode.SCHEMA_ERROR
    assert result.verdicts == ()


# --- symbol ---------------------------------------------------------------------------------


def test_empty_allowed_symbols() -> None:
    assert reason_of(payload(), allowed_symbols=()) is ReasonCode.UNKNOWN_SYMBOL


@pytest.mark.parametrize("symbol", ["btcusdt", "BTCUSDT ", " BTCUSDT"])
def test_symbol_exact_match(symbol: str) -> None:
    p = payload()
    p["items"][0]["symbol"] = symbol
    assert reason_of(p) is ReasonCode.UNKNOWN_SYMBOL


# --- shape / schema -------------------------------------------------------------------------


@pytest.mark.parametrize("steps", [0, 63, 65])
def test_lookback_value_is_wrong_shape(steps: int) -> None:
    p = payload()
    p["lookbackSteps"] = steps
    assert reason_of(p) is ReasonCode.WRONG_SHAPE


def test_configured_lookback() -> None:
    p = payload()
    p["lookbackSteps"] = 63
    p["items"][0]["features"] = p["items"][0]["features"][1:]
    p["items"][0]["pointsCollected"] = 63
    p["items"][0]["expectedPoints"] = 63
    p["items"][0]["windowStartTimestamp"] += 60_000
    assert reason_of(p, lookback_steps=63) is None


@pytest.mark.parametrize("steps", ["64", 64.0, True, None])
def test_lookback_wrong_type_is_schema_error(steps: object) -> None:
    p = payload()
    p["lookbackSteps"] = steps
    assert reason_of(p) is ReasonCode.SCHEMA_ERROR


def test_wrong_row_count_and_ragged() -> None:
    p = payload()
    p["items"][0]["features"].pop()
    assert reason_of(p) is ReasonCode.WRONG_SHAPE
    p = payload()
    p["items"][0]["features"][10].pop()
    assert reason_of(p) is ReasonCode.WRONG_SHAPE
    p = payload()
    p["items"][0]["features"][10].append(1.0)
    assert reason_of(p) is ReasonCode.WRONG_SHAPE
    p = payload()
    p["items"][0]["features"][10] = 5
    assert reason_of(p) is ReasonCode.WRONG_SHAPE


def test_point_counts_not_checked_by_shape() -> None:
    p = payload()
    p["items"][0]["pointsCollected"] = 10
    assert reason_of(p) is ReasonCode.GAP


def _columns(p: dict[str, Any], cols: list[str]) -> None:
    p["featureColumns"] = cols


@pytest.mark.parametrize(
    "cols",
    [
        ["open", "rd_value", "high", "low", "close", "volume"],
        [*READY["featureColumns"], "extra"],
        READY["featureColumns"][:-1],
        "rd_value",
        None,
    ],
)
def test_feature_columns_schema_error(cols: Any) -> None:
    p = payload()
    _columns(p, cols)
    assert reason_of(p) is ReasonCode.SCHEMA_ERROR


@pytest.mark.parametrize("tf", ["5m", "1h", "1M", "", None, 1])
def test_unsupported_timeframe(tf: Any) -> None:
    p = payload()
    p["timeframe"] = tf
    assert reason_of(p) is ReasonCode.SCHEMA_ERROR


@pytest.mark.parametrize("value", [None, "", "2026-01-01T03:29:00", "nope", 5])
def test_generated_at_schema_error(value: Any) -> None:
    p = payload()
    p["generatedAt"] = value
    assert reason_of(p) is ReasonCode.SCHEMA_ERROR


def test_missing_generated_at() -> None:
    p = payload()
    del p["generatedAt"]
    assert reason_of(p) is ReasonCode.SCHEMA_ERROR


def test_extra_keys_schema_error() -> None:
    p = payload()
    p["unknown"] = 1
    assert reason_of(p) is ReasonCode.SCHEMA_ERROR
    p = payload()
    p["items"][0]["unknown"] = 1
    assert reason_of(p) is ReasonCode.SCHEMA_ERROR


@pytest.mark.parametrize(
    "key",
    [
        "symbol",
        "state",
        "reason",
        "pointsCollected",
        "expectedPoints",
        "windowStartTimestamp",
        "windowEndTimestamp",
        "features",
    ],
)
def test_missing_item_key(key: str) -> None:
    p = payload()
    del p["items"][0][key]
    assert reason_of(p) is ReasonCode.SCHEMA_ERROR


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("symbol", 5),
        ("symbol", ""),
        ("symbol", None),
        ("reason", 5),
        ("pointsCollected", "64"),
        ("pointsCollected", 64.0),
        ("pointsCollected", True),
        ("expectedPoints", "64"),
        ("expectedPoints", None),
        ("windowStartTimestamp", None),
        ("windowStartTimestamp", 1.5),
        ("windowEndTimestamp", "x"),
        ("windowEndTimestamp", False),
        ("features", "abc"),
        ("features", None),
        ("features", {}),
        ("state", "ready"),
        ("state", None),
        ("state", 1),
        ("state", ["READY"]),
    ],
)
def test_item_field_types(key: str, value: Any) -> None:
    p = payload()
    p["items"][0][key] = value
    v = first(p)
    assert v.reason is ReasonCode.SCHEMA_ERROR


def test_item_not_object() -> None:
    p = payload()
    p["items"] = [1, None, "x", [], payload()["items"][0]]
    result = validator().validate_envelope(p)
    assert [v.reason for v in result.verdicts] == [ReasonCode.SCHEMA_ERROR] * 4 + [None]
    assert [v.item_index for v in result.verdicts] == [0, 1, 2, 3, 4]
    assert result.verdicts[0].symbol is None


def test_unreadable_symbol_gives_no_key() -> None:
    p = payload()
    p["items"][0]["symbol"] = 5
    v = first(p)
    assert v.symbol is None
    assert v.key is None


# --- NON_FINITE / INVALID_VALUES ------------------------------------------------------------


@pytest.mark.parametrize(
    "cell", [True, False, "1.0", None, float("nan"), float("inf"), float("-inf"), 10**400, [1], {}]
)
def test_non_finite_cells(cell: Any) -> None:
    p = payload()
    p["items"][0]["features"][7][3] = cell
    v = first(p)
    assert v.reason is ReasonCode.NON_FINITE
    assert v.detail == "row 7, column 3: not a finite number"


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_raw_json_tokens(token: str) -> None:
    cell = repr(READY["items"][0]["features"][7][3])  # a value only present in row 7
    text = json.dumps(payload()).replace(cell, token, 1)
    assert token in text
    assert reason_of(text) is ReasonCode.NON_FINITE
    assert reason_of(text.encode()) is ReasonCode.NON_FINITE


@pytest.mark.parametrize(
    ("col", "value"),
    [
        (1, 0.0),
        (2, -1.0),
        (3, 0.0),
        (4, -5.0),
        (5, -0.001),
    ],
)
def test_invalid_values(col: int, value: float) -> None:
    p = payload()
    p["items"][0]["features"][20][col] = value
    v = first(p)
    assert v.reason is ReasonCode.INVALID_VALUES
    assert v.detail is not None
    assert v.detail.startswith("row 20:")


def test_high_below_low_and_wicks() -> None:
    p = payload()
    row = p["items"][0]["features"][4]
    row[2], row[3] = 10.0, 20.0  # high < low
    row[1], row[4] = 15.0, 15.0
    assert reason_of(p) is ReasonCode.INVALID_VALUES
    p = payload()
    row = p["items"][0]["features"][4]
    row[1], row[2], row[3], row[4] = 10.0, 9.0, 8.0, 9.0  # high < open
    assert reason_of(p) is ReasonCode.INVALID_VALUES
    p = payload()
    row = p["items"][0]["features"][4]
    row[1], row[2], row[3], row[4] = 10.0, 12.0, 11.0, 11.5  # low > open
    assert reason_of(p) is ReasonCode.INVALID_VALUES


def test_zero_volume_and_negative_rd_ok() -> None:
    p = payload()
    p["items"][0]["features"][3][5] = 0.0
    p["items"][0]["features"][3][0] = -12.5
    p["items"][0]["features"][4][5] = 0
    assert first(p).ok


def test_integers_accepted_as_numbers() -> None:
    p = payload()
    row = p["items"][0]["features"][0]
    row[1], row[2], row[3], row[4] = 10, 12, 9, 11
    v = first(p)
    assert v.ok
    assert v.window is not None
    assert v.window.array[0, 2] == 12.0


def test_detail_never_contains_feature_values() -> None:
    p = payload()
    marker = 987654.3216
    p["items"][0]["features"][9] = [marker, marker, marker + 1, marker - 1, marker, -marker]
    v = first(p)
    assert v.reason is ReasonCode.INVALID_VALUES
    assert v.detail is not None
    assert "987654" not in v.detail
    p = payload()
    p["items"][0]["features"][9][1] = "secret-value-123"
    v = first(p)
    assert v.detail is not None
    assert "secret" not in v.detail
    p = payload()
    p["items"][0]["features"][9][1] = float("nan")
    v = first(p)
    assert v.detail is not None
    assert v.detail == "row 9, column 1: not a finite number"


# --- envelope-level -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"",
        "[1, 2]",
        b"[]",
        "null",
        "5",
        '"str"',
        '{"a": 1}',
        '{"items": {}}',
        b"\xff\xfe",
    ],
)
def test_unusable_payload(raw: Any) -> None:
    result = validator().validate_envelope(raw)
    assert result.envelope_reason is ReasonCode.SCHEMA_ERROR
    assert result.verdicts == ()


def test_non_mapping_object_input() -> None:
    result = validator().validate_envelope(None)  # type: ignore[arg-type]
    assert result.envelope_reason is ReasonCode.SCHEMA_ERROR


def test_deeply_nested_does_not_raise() -> None:
    result = validator().validate_envelope("[" * 100_000)
    assert result.envelope_reason is ReasonCode.SCHEMA_ERROR


def test_empty_items() -> None:
    p = payload()
    p["items"] = []
    result = validator().validate_envelope(p)
    assert result == EnvelopeVerdict(None, ())


def test_envelope_problem_applies_only_to_ready_items() -> None:
    p = payload()
    p["timeframe"] = "5m"
    warm = copy.deepcopy(p["items"][0])
    warm["state"] = "WARMUP"
    p["items"] = [warm, p["items"][0]]
    result = validator().validate_envelope(p)
    assert [v.reason for v in result.verdicts] == [ReasonCode.WARMUP, ReasonCode.SCHEMA_ERROR]


def test_verdict_invariants() -> None:
    with pytest.raises(ValueError, match="ok or carry"):
        WindowVerdict(0, None, True, ReasonCode.GAP, None, None, None)
    with pytest.raises(ValueError, match="ok or carry"):
        WindowVerdict(0, None, False, None, None, None, None)
    with pytest.raises(ValueError, match="window"):
        WindowVerdict(0, None, True, None, None, None, None)


# --- fuzz -----------------------------------------------------------------------------------

_json_leaf = st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=8)
_json = st.recursive(
    _json_leaf,
    lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=8), c, max_size=4),
    max_leaves=20,
)


@settings(max_examples=300, deadline=None)
@given(_json)
def test_fuzz_arbitrary_json_never_ok(value: Any) -> None:
    result = validator().validate_envelope(value)
    assert all(not v.ok for v in result.verdicts)


_ITEM_KEYS = sorted(READY["items"][0])
_ENVELOPE_KEYS = sorted(k for k in READY if k != "items")
_FEATURE_CELL = "features[row][col]"
_TARGETS = [("item", k) for k in _ITEM_KEYS] + [("envelope", k) for k in _ENVELOPE_KEYS]


@settings(max_examples=300, deadline=None)
@given(
    st.sampled_from([*_TARGETS, ("item", _FEATURE_CELL)]),
    st.integers(min_value=0, max_value=63),
    st.integers(min_value=0, max_value=5),
    _json,
)
def test_fuzz_mutated_ready_never_raises(
    target: tuple[str, str], row: int, col: int, value: Any
) -> None:
    p = payload()
    scope, key = target
    if key == _FEATURE_CELL:
        p["items"][0]["features"][row][col] = value
    elif scope == "item":
        p["items"][0][key] = value
    else:
        p[key] = value
    result = validator().validate_envelope(json.dumps(p, allow_nan=True))
    for v in result.verdicts:
        assert v.ok == (v.reason is None)
        if v.ok:
            assert v.window is not None
            assert v.window.array.shape == (64, 6)
            assert np.isfinite(v.window.array).all()
            mutated = json.loads(json.dumps(p, allow_nan=True))
            item = mutated["items"][0]
            assert np.array_equal(v.window.array, np.array(item["features"], dtype=np.float64))
            # independent OHLCV invariants (columns: rd_value, open, high, low, close, volume)
            for r in item["features"]:
                _rd, o, h, lo, c, vol = r
                assert min(o, h, lo, c) > 0
                assert vol >= 0
                assert h >= max(o, c)
                assert lo <= min(o, c)
            # a mutation may only touch features, reason and (to another allowed) symbol
            relevant = {
                "state",
                "pointsCollected",
                "expectedPoints",
                "windowStartTimestamp",
                "windowEndTimestamp",
            }
            assert all(item[k] == READY["items"][0][k] for k in relevant)
            assert item["symbol"] in ALLOWED
            assert v.symbol == item["symbol"]
            assert {k: mutated[k] for k in mutated if k != "items"} == {
                k: READY[k] for k in READY if k != "items"
            }


def test_validator_has_no_state() -> None:
    v = validator()
    assert v.validate_envelope(payload()).verdicts[0].ok
    assert v.validate_envelope(payload()).verdicts[0].ok


def test_adapter_failure_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: Any, **_k: Any) -> None:
        msg = "boom"
        raise ValueError(msg)

    monkeypatch.setattr("ms_trend.service.validator.to_validated_window", boom)
    v = first(payload())
    assert not v.ok
    assert v.reason is ReasonCode.SCHEMA_ERROR
    assert v.key == WindowKey("BTCUSDT", "1m", END_MS)


# --- contractVersion ------------------------------------------------------------------------


@pytest.mark.parametrize("version", ["ds-window-envelope.v1", "model-window-64x6-v2", "", None, 1])
def test_contract_version_mismatch_is_envelope_schema_error(version: object) -> None:
    p = payload()
    p["contractVersion"] = version
    result = validator().validate_envelope(p)
    assert result.envelope_reason is ReasonCode.SCHEMA_ERROR
    assert result.verdicts == ()


def test_missing_contract_version_is_envelope_schema_error() -> None:
    p = payload()
    del p["contractVersion"]
    result = validator().validate_envelope(p)
    assert result.envelope_reason is ReasonCode.SCHEMA_ERROR


# --- WARMUP with the customer reasons --------------------------------------------------------


@pytest.mark.parametrize(
    "customer_reason",
    ["missing_joined_rows", "gap_detected", "stale_data", "not_enough_points", "brand_new_reason"],
)
def test_warmup_with_empty_features_keeps_customer_reason_in_detail(
    customer_reason: str,
) -> None:
    p = payload()
    item = p["items"][0]
    item.update(state="WARMUP", reason=customer_reason, features=[], pointsCollected=0)
    verdict = first(p)
    assert not verdict.ok
    assert verdict.reason is ReasonCode.WARMUP
    assert verdict.detail is not None
    assert customer_reason in verdict.detail
    assert verdict.key == WindowKey("BTCUSDT", "1m", END_MS)


def test_warmup_detail_is_bounded_and_printable() -> None:
    p = payload()
    p["items"][0].update(state="WARMUP", reason="x\ny" + "z" * 500, features=[])
    verdict = first(p)
    assert verdict.reason is ReasonCode.WARMUP
    assert verdict.detail is not None
    assert "\n" not in verdict.detail
    assert len(verdict.detail) < 120


def test_warmup_without_reason_has_generic_detail() -> None:
    p = payload()
    p["items"][0].update(state="WARMUP", reason=None, features=[])
    verdict = first(p)
    assert verdict.reason is ReasonCode.WARMUP
    assert verdict.detail == "window is warming up"


# --- wildcard symbols ------------------------------------------------------------------------


def test_wildcard_allows_any_symbol() -> None:
    p = payload()
    p["items"][0]["symbol"] = "1000PEPE"
    assert reason_of(p) is ReasonCode.UNKNOWN_SYMBOL
    verdict = first(p, allowed_symbols=("*",))
    assert verdict.ok
    assert verdict.key == WindowKey("1000PEPE", "1m", END_MS)
    assert verdict.window is not None
    assert verdict.window.meta.symbol == "1000PEPE"


def test_wildcard_does_not_bypass_other_checks() -> None:
    p = payload()
    p["items"][0]["features"][0][2] = 0.0001
    assert reason_of(p, allowed_symbols=("*",)) is ReasonCode.INVALID_VALUES


def test_explicit_list_still_restricts() -> None:
    p = payload()
    p["items"][0]["symbol"] = "1000PEPE"
    assert reason_of(p, allowed_symbols=("BTCUSDT", "1000PEPE")) is None
    assert reason_of(p, allowed_symbols=("BTCUSDT",)) is ReasonCode.UNKNOWN_SYMBOL
