"""Pipeline tests: idempotency, restart, model failures, fixtures end-to-end, concurrency."""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ms_trend.core.protocols import WindowFeatureBuilder
from ms_trend.core.types import DS_COLUMNS, ReasonCode, ResultStatus, Task
from ms_trend.models.artifact import load_artifact
from ms_trend.models.dummy import DummyDirectionModel, make_dummy_artifact
from ms_trend.models.registry import Registry
from ms_trend.service.clock import FixedClock, ReplayClock, ms_to_datetime
from ms_trend.service.contract import MsResult
from ms_trend.service.pipeline import (
    FLATTEN_SCHEMA,
    FlattenWindowFeatures,
    ItemOutcome,
    Pipeline,
    PipelineOutcome,
)
from ms_trend.service.state import StateError, StateStore, idempotency_key, processing_id
from ms_trend.service.validator import EnvelopeVerdict, WindowVerdict

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures"
EXPECTED_MD = (FIXTURES / "windows" / "EXPECTED.md").read_text(encoding="utf-8")
_NOW = re.search(r"now=(\d+)", EXPECTED_MD)
assert _NOW is not None
NOW_MS = int(_NOW.group(1))
ALLOWED = ("BTCUSDT", "ETHUSDT")
KEY = "direction_state/1m"
CLOSE = DS_COLUMNS.index("close")


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / "windows" / f"{name}.json").read_bytes()


def fixture_json(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(fixture_bytes(name))
    return data


@dataclass
class Env:
    root: Path
    state: StateStore
    clock: FixedClock
    pipeline: Pipeline
    version: str


def activate(root: Path, *, day: int = 7, probs: tuple[float, float, float] | None = None) -> str:
    kwargs: dict[str, Any] = {} if probs is None else {"probs": probs}
    path = make_dummy_artifact(
        root, created_at=dt.datetime(2026, 12, day, 12, 0, tzinfo=dt.UTC), **kwargs
    )
    Registry(root).activate(KEY, path.name)
    return path.name


def build_pipeline(root: Path, state: StateStore, **kwargs: Any) -> Pipeline:
    return Pipeline(
        artifacts_dir=root,
        state=state,
        clock=kwargs.pop("clock", FixedClock(ms_to_datetime(NOW_MS))),
        allowed_symbols=ALLOWED,
        max_staleness_s=900,
        **kwargs,
    )


@pytest.fixture
def env(tmp_path: Path) -> Env:
    root = tmp_path / "artifacts"
    version = activate(root)
    state = StateStore(":memory:")
    clock = FixedClock(ms_to_datetime(NOW_MS))
    return Env(root, state, clock, build_pipeline(root, state, clock=clock), version)


@pytest.fixture
def bare(tmp_path: Path) -> Env:
    """No active model."""
    root = tmp_path / "artifacts"
    state = StateStore(":memory:")
    clock = FixedClock(ms_to_datetime(NOW_MS))
    return Env(root, state, clock, build_pipeline(root, state, clock=clock), "")


def only(outcome: PipelineOutcome) -> ItemOutcome:
    assert outcome.envelope_reason is None
    assert len(outcome.items) == 1
    return outcome.items[0]


def result_of(item: ItemOutcome) -> MsResult:
    assert item.result is not None
    return item.result


class Spy:
    """Replaces ``DummyDirectionModel.predict_proba`` and records calls."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, behaviour: Any = None) -> None:
        self.calls = 0
        self._lock = threading.Lock()
        original = DummyDirectionModel.predict_proba

        def predict_proba(model: DummyDirectionModel, x: Any) -> Any:
            with self._lock:
                self.calls += 1
                index = self.calls
            if behaviour is None:
                return original(model, x)
            return behaviour(index, original(model, x))

        monkeypatch.setattr(DummyDirectionModel, "predict_proba", predict_proba)


# --- happy path ---------------------------------------------------------------------------


def test_ready_window_ok_and_contract_valid(env: Env) -> None:
    item = only(env.pipeline.process(fixture_bytes("ready")))
    result = result_of(item)
    assert result.status is ResultStatus.OK
    assert result.reason is None
    assert item.duplicate is False
    assert item.publish is True
    assert item.reason is None
    assert item.task is Task.DIRECTION_STATE
    assert MsResult.model_validate(json.loads(result.model_dump_json())) == result
    raw = fixture_json("ready")["items"][0]
    assert result.symbol == "BTCUSDT"
    assert result.window_end_ts == ms_to_datetime(raw["windowEndTimestamp"])
    assert result.generated_at == env.clock.now()
    assert result.price == raw["features"][-1][CLOSE]
    assert result.latency_ms is not None
    assert result.latency_ms >= 0
    assert result.model is not None
    assert result.model.version == env.version
    assert result.model.name == "direction_state"
    prediction = result.prediction
    assert prediction is not None
    assert prediction.label == "NEUTRAL"
    assert prediction.code == 0
    assert prediction.confidence == 0.5
    assert prediction.abstained is False
    assert prediction.raw_label == "NEUTRAL"
    assert prediction.probabilities == {"SELL_HOLD": 0.25, "NEUTRAL": 0.5, "BUY_HOLD": 0.25}
    expected = idempotency_key(
        "BTCUSDT", "1m", raw["windowEndTimestamp"], Task.DIRECTION_STATE, env.version
    )
    assert item.processing_id == processing_id(expected) == result.processing_id
    assert env.state.has(expected)


def test_argmax_follows_probabilities_and_ties_pick_lowest_code(
    tmp_path: Path,
) -> None:
    for probs, label in (((0.1, 0.2, 0.7), "BUY_HOLD"), ((0.5, 0.5, 0.0), "SELL_HOLD")):
        root = tmp_path / label
        activate(root, probs=probs)
        with StateStore(":memory:") as state:
            result = result_of(only(build_pipeline(root, state).process(fixture_bytes("ready"))))
        assert result.prediction is not None
        assert result.prediction.label == label
        assert result.prediction.confidence == pytest.approx(max(probs), abs=1e-6)


# --- idempotency --------------------------------------------------------------------------


def test_repeat_returns_stored_result_without_inference(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = Spy(monkeypatch)
    first = only(env.pipeline.process(fixture_bytes("ready")))
    second = only(env.pipeline.process(fixture_bytes("ready")))
    assert spy.calls == 1
    assert first.duplicate is False
    assert second.duplicate is True
    assert second.publish is False
    assert second.reason is ReasonCode.DUPLICATE
    assert second.processing_id == first.processing_id
    assert result_of(second).model_dump_json() == result_of(first).model_dump_json()
    assert result_of(second).status is ResultStatus.OK


def test_duplicate_pair_from_fixtures(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    a = only(env.pipeline.process(fixture_bytes("duplicate_a")))
    b = only(env.pipeline.process(fixture_bytes("duplicate_b")))
    assert result_of(a).status is ResultStatus.OK
    assert b.reason is ReasonCode.DUPLICATE
    assert b.duplicate is True
    assert b.publish is False
    assert b.processing_id == a.processing_id
    assert result_of(b).model_dump_json() == result_of(a).model_dump_json()
    assert spy.calls == 1


def test_restart_keeps_idempotency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "artifacts"
    activate(root)
    db = tmp_path / "state" / "state.db"
    spy = Spy(monkeypatch)
    state = StateStore(db)
    first = only(build_pipeline(root, state).process(fixture_bytes("ready")))
    state.close()
    with StateStore(db) as reopened:
        second = only(build_pipeline(root, reopened).process(fixture_bytes("ready")))
    assert spy.calls == 1
    assert second.duplicate is True
    assert second.processing_id == first.processing_id
    assert result_of(second).model_dump_json() == result_of(first).model_dump_json()


def test_other_model_version_is_not_a_duplicate(env: Env) -> None:
    first = only(env.pipeline.process(fixture_bytes("ready")))
    new_version = activate(env.root, day=8, probs=(0.1, 0.1, 0.8))
    assert new_version != env.version
    assert only(env.pipeline.process(fixture_bytes("ready"))).duplicate is True  # cached model
    env.pipeline.reload()
    second = only(env.pipeline.process(fixture_bytes("ready")))
    assert second.duplicate is False
    assert second.processing_id != first.processing_id
    assert result_of(second).model is not None
    assert result_of(second).model.version == new_version  # type: ignore[union-attr]
    assert result_of(second).prediction is not None
    assert result_of(second).prediction.label == "BUY_HOLD"  # type: ignore[union-attr]
    # rolling back to the first version replays the first stored result
    Registry(env.root).rollback(KEY)
    env.pipeline.reload()
    third = only(env.pipeline.process(fixture_bytes("ready")))
    assert third.duplicate is True
    assert third.processing_id == first.processing_id


def test_concurrent_submissions_single_winner(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    threads = 12
    barrier = threading.Barrier(threads)

    def submit(_: int) -> ItemOutcome:
        barrier.wait()
        return only(env.pipeline.process(fixture_bytes("ready")))

    with ThreadPoolExecutor(threads) as pool:
        outcomes = list(pool.map(submit, range(threads)))
    assert sum(1 for o in outcomes if not o.duplicate) == 1
    assert sum(1 for o in outcomes if o.publish) == 1
    assert len({result_of(o).model_dump_json() for o in outcomes}) == 1
    assert len({o.processing_id for o in outcomes}) == 1
    assert spy.calls >= 1


def test_race_loser_returns_winner_result(env: Env) -> None:
    first = only(env.pipeline.process(fixture_bytes("ready")))
    real_get = env.state.get
    calls = {"n": 0}

    def get(key: str) -> Any:
        calls["n"] += 1
        return None if calls["n"] == 1 else real_get(key)

    env.state.get = get  # type: ignore[method-assign]
    env.state.has = lambda key: False  # type: ignore[method-assign]
    second = only(env.pipeline.process(fixture_bytes("ready")))
    assert second.duplicate is True
    assert second.publish is False
    assert result_of(second).model_dump_json() == result_of(first).model_dump_json()


# --- rejections ---------------------------------------------------------------------------


def _rows() -> list[tuple[str, int, str, ReasonCode | None]]:
    lines = EXPECTED_MD.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("| fixture | item |"))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        rows.append((c[0], int(c[1]), c[4], ReasonCode(c[5]) if c[5] else None))
    return rows


ROWS = _rows()


@pytest.mark.parametrize(("name", "index", "status", "reason"), ROWS)
def test_expected_rows_end_to_end(
    env: Env, name: str, index: int, status: str, reason: ReasonCode | None
) -> None:
    if name == "duplicate_b":
        env.pipeline.process(fixture_bytes("duplicate_a"))
    outcome = env.pipeline.process(fixture_bytes(name))
    assert outcome.envelope_reason is None
    item = outcome.items[index]
    result = result_of(item)
    if reason is ReasonCode.DUPLICATE:
        assert item.duplicate is True
        assert item.publish is False
        assert item.reason is ReasonCode.DUPLICATE
        return
    assert item.duplicate is False
    assert result.status.value == status
    assert result.reason == reason
    if status == "NO_SIGNAL":
        assert result.prediction is None
        assert result.price is None
        assert result.model is None
        assert item.publish is True
        assert item.reason is reason


def test_rejected_results_are_not_stored_and_ids_deterministic(env: Env) -> None:
    first = only(env.pipeline.process(fixture_bytes("warmup")))
    second = only(env.pipeline.process(fixture_bytes("warmup")))
    assert first.duplicate is False
    assert second.duplicate is False
    assert first.processing_id == second.processing_id
    raw = fixture_json("warmup")["items"][0]
    key = idempotency_key("BTCUSDT", "1m", raw["windowEndTimestamp"], Task.DIRECTION_STATE, "none")
    assert first.processing_id == processing_id(key)
    assert not env.state.has(key)


def test_contour_stream_matches_table(env: Env) -> None:
    lines = [
        ln.encode()
        for ln in (FIXTURES / "streams" / "contour.jsonl").read_text().splitlines()
        if ln
    ]
    start = next(
        i for i, ln in enumerate(EXPECTED_MD.splitlines()) if ln.startswith("| line | fixture |")
    )
    table = []
    for line in EXPECTED_MD.splitlines()[start + 2 :]:
        if not line.startswith("|"):
            break
        table.append([c.strip() for c in line.strip().strip("|").split("|")])
    outcomes = [env.pipeline.process(line) for line in lines]
    assert table
    for row in table:
        item = outcomes[int(row[0])].items[int(row[2])]
        result = result_of(item)
        assert result.symbol == row[3]
        if row[5] == "DUPLICATE":
            assert item.duplicate is True
            assert item.publish is False
        else:
            assert result.status.value == row[4]
            assert (result.reason.value if result.reason else "") == row[5]
            assert item.duplicate is False


def test_ready_sequence_replay_clock(env: Env) -> None:
    clock = ReplayClock(ms_to_datetime(0))
    pipeline = build_pipeline(env.root, env.state, clock=clock)
    lines = (FIXTURES / "streams" / "ready_sequence.jsonl").read_text().splitlines()
    ids = set()
    for line in (ln for ln in lines if ln):
        end = json.loads(line)["items"][0]["windowEndTimestamp"]
        clock.set(ms_to_datetime(end + 60_000))
        item = only(pipeline.process(line))
        assert result_of(item).status is ResultStatus.OK
        assert result_of(item).generated_at == ms_to_datetime(end + 60_000)
        ids.add(item.processing_id)
    assert len(ids) == 10


def test_multi_item_independent(env: Env) -> None:
    outcome = env.pipeline.process(fixture_bytes("multi_mixed"))
    statuses = [(i.symbol, result_of(i).status, result_of(i).reason) for i in outcome.items]
    assert statuses == [
        ("ETHUSDT", ResultStatus.OK, None),
        ("BTCUSDT", ResultStatus.NO_SIGNAL, ReasonCode.WARMUP),
        ("ETHUSDT", ResultStatus.NO_SIGNAL, ReasonCode.INVALID_VALUES),
        ("DOGEUSDT", ResultStatus.NO_SIGNAL, ReasonCode.UNKNOWN_SYMBOL),
    ]
    assert [i.item_index for i in outcome.items] == [0, 1, 2, 3]


def test_envelope_level_failures(env: Env) -> None:
    for raw in (b"not json", b"[]", b'{"items": 1}'):
        outcome = env.pipeline.process(raw)
        assert outcome.envelope_reason is ReasonCode.SCHEMA_ERROR
        assert outcome.items == ()
    empty = fixture_json("ready")
    empty["items"] = []
    outcome = env.pipeline.process(empty)
    assert outcome == PipelineOutcome(None, ())


def _warmup_with(**changes: Any) -> dict[str, Any]:
    payload = fixture_json("warmup")
    item = payload["items"][0]
    for name, value in changes.items():
        if name == "timeframe":
            payload["timeframe"] = value
        else:
            item[name] = value
    return payload


@pytest.mark.parametrize(
    "payload",
    [
        _warmup_with(windowEndTimestamp=10**30),
        _warmup_with(symbol="A|B"),
        _warmup_with(timeframe="7m"),
    ],
    ids=["huge-end", "separator-symbol", "unknown-timeframe"],
)
def test_unbuildable_identity_gives_no_result(env: Env, payload: dict[str, Any]) -> None:
    item = only(env.pipeline.process(payload))
    assert item.result is None
    assert item.processing_id is None or isinstance(item.processing_id, str)
    assert item.duplicate is False
    assert item.reason is not None


def test_unreadable_item_gives_no_result(env: Env) -> None:
    payload = fixture_json("ready")
    payload["items"] = [5, {"symbol": 1, "state": "READY"}]
    outcome = env.pipeline.process(payload)
    assert [i.result for i in outcome.items] == [None, None]
    assert [i.reason for i in outcome.items] == [ReasonCode.SCHEMA_ERROR] * 2
    assert [i.publish for i in outcome.items] == [False, False]
    assert [i.duplicate for i in outcome.items] == [False, False]


# --- model failures -----------------------------------------------------------------------


def test_no_active_model_is_unavailable(bare: Env) -> None:
    item = only(bare.pipeline.process(fixture_bytes("ready")))
    result = result_of(item)
    assert result.status is ResultStatus.NO_SIGNAL
    assert result.reason is ReasonCode.MODEL_UNAVAILABLE
    assert result.model is None
    assert item.publish is True


def test_failure_cached_until_reload(bare: Env) -> None:
    assert result_of(only(bare.pipeline.process(fixture_bytes("ready")))).reason is (
        ReasonCode.MODEL_UNAVAILABLE
    )
    activate(bare.root)
    assert result_of(only(bare.pipeline.process(fixture_bytes("ready")))).reason is (
        ReasonCode.MODEL_UNAVAILABLE
    )
    bare.pipeline.reload()
    assert result_of(only(bare.pipeline.process(fixture_bytes("ready")))).status is (
        ResultStatus.OK
    )


def test_wrong_feature_schema_hash_is_incompatible(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    path = make_dummy_artifact(root, feature_schema={"version": "other", "features": ["x"]})
    Registry(root).activate(KEY, path.name)
    with StateStore(":memory:") as state:
        result = result_of(only(build_pipeline(root, state).process(fixture_bytes("ready"))))
    assert result.status is ResultStatus.NO_SIGNAL
    assert result.reason is ReasonCode.MODEL_INCOMPATIBLE


def test_wrong_class_codes_are_incompatible(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DummyDirectionModel, "classes_", property(lambda _self: (0, 1, 2)))
    result = result_of(only(env.pipeline.process(fixture_bytes("ready"))))
    assert result.reason is ReasonCode.MODEL_INCOMPATIBLE


def test_unexpected_load_exception_is_unavailable(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise OSError

    monkeypatch.setattr("ms_trend.service.pipeline.load_active", boom)
    result = result_of(only(env.pipeline.process(fixture_bytes("ready"))))
    assert result.reason is ReasonCode.MODEL_UNAVAILABLE


def _nan(_i: int, p: Any) -> Any:
    out = p.copy()
    out[0, 0] = np.nan
    return out


@pytest.mark.parametrize(
    "behaviour",
    [
        pytest.param(lambda _i, _p: (_ for _ in ()).throw(RuntimeError("SECRET")), id="raises"),
        pytest.param(_nan, id="nan"),
        pytest.param(lambda _i, p: p[:, :2], id="wrong-columns"),
        pytest.param(lambda _i, p: np.vstack([p, p]), id="wrong-rows"),
        pytest.param(lambda _i, p: p.ravel(), id="wrong-ndim"),
        pytest.param(lambda _i, p: p * 1.5, id="not-summing"),
        pytest.param(lambda _i, p: np.array([[1.5, -0.5, 0.0]], dtype=np.float32), id="range"),
        pytest.param(lambda _i, _p: None, id="none"),
    ],
)
def test_model_error_is_no_signal_and_pipeline_continues(
    env: Env, monkeypatch: pytest.MonkeyPatch, behaviour: Any
) -> None:
    Spy(monkeypatch, lambda i, p: behaviour(i, p) if i == 1 else p)
    item = only(env.pipeline.process(fixture_bytes("ready")))
    result = result_of(item)
    assert result.status is ResultStatus.NO_SIGNAL
    assert result.reason is ReasonCode.MODEL_ERROR
    assert result.prediction is None
    assert result.model is not None
    assert result.model.version == env.version
    assert item.duplicate is False
    # a model error is never stored: the retry is a fresh inference with the same id
    again = only(env.pipeline.process(fixture_bytes("ready")))
    assert again.duplicate is False
    assert result_of(again).status is ResultStatus.OK
    assert again.processing_id == item.processing_id
    # another window is processed normally afterwards
    nxt = only(env.pipeline.process(fixture_bytes("duplicate_a")))
    assert result_of(nxt).status is ResultStatus.OK


def test_bad_item_does_not_affect_others(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    Spy(monkeypatch, lambda i, p: (_ for _ in ()).throw(RuntimeError) if i == 1 else p)
    payload = fixture_json("ready")
    payload["items"] = [*payload["items"], *fixture_json("duplicate_a")["items"]]
    outcome = env.pipeline.process(payload)
    reasons = [result_of(i).reason for i in outcome.items]
    assert reasons == [ReasonCode.MODEL_ERROR, None]
    assert [result_of(i).status for i in outcome.items] == [
        ResultStatus.NO_SIGNAL,
        ResultStatus.OK,
    ]


class _FixedFeatures(FlattenWindowFeatures):
    def __init__(self, output: Any) -> None:
        super().__init__()
        self._output = output

    def build(self, windows: Any) -> Any:
        return self._output


@pytest.mark.parametrize(
    "output",
    [
        np.full((1, 384), np.nan, dtype=np.float32),
        np.zeros((384,), dtype=np.float32),
        np.zeros((2, 384), dtype=np.float32),
        np.zeros((1, 0), dtype=np.float32),
        [[1.0]],
    ],
    ids=["nan", "ndim", "rows", "empty", "not-array"],
)
def test_invalid_features_are_model_error(tmp_path: Path, output: Any) -> None:
    root = tmp_path / "artifacts"
    activate(root)
    with StateStore(":memory:") as state:
        pipeline = build_pipeline(root, state, features=_FixedFeatures(output))
        result = result_of(only(pipeline.process(fixture_bytes("ready"))))
    assert result.reason is ReasonCode.MODEL_ERROR


def test_feature_builder_exception_is_model_error(tmp_path: Path) -> None:
    class Raising(FlattenWindowFeatures):
        def build(self, windows: Any) -> Any:
            raise RuntimeError

    root = tmp_path / "artifacts"
    activate(root)
    with StateStore(":memory:") as state:
        result = result_of(
            only(build_pipeline(root, state, features=Raising()).process(fixture_bytes("ready")))
        )
    assert result.reason is ReasonCode.MODEL_ERROR


# --- logging ------------------------------------------------------------------------------


def test_logs_contain_no_window_values(
    env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    Spy(monkeypatch, lambda _i, _p: (_ for _ in ()).throw(RuntimeError("SECRET-123")))
    raw = fixture_json("ready")
    closes = {repr(row[CLOSE]) for row in raw["items"][0]["features"]}
    with caplog.at_level(logging.DEBUG):
        env.pipeline.process(raw)
    assert "pipeline.model_error" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "SECRET-123" not in caplog.text
    assert not any(c in caplog.text for c in closes)
    assert env.pipeline.service_faults == 1


# --- storage faults -----------------------------------------------------------------------


def test_closed_state_fails_closed(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    env.state.close()
    with caplog.at_level(logging.WARNING):
        outcome = env.pipeline.process(fixture_bytes("ready"))
    item = only(outcome)
    assert result_of(item).status is ResultStatus.NO_SIGNAL
    assert result_of(item).reason is ReasonCode.SCHEMA_ERROR
    assert "pipeline.hook_failure component=is_duplicate" in caplog.text
    assert env.pipeline.service_faults == 1


def test_dropped_table_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    activate(root)
    db = tmp_path / "state.db"
    with StateStore(db) as state:
        pipeline = build_pipeline(root, state)
        side = sqlite3.connect(db)
        side.execute("DROP TABLE processed")
        side.commit()
        side.close()
        item = only(pipeline.process(fixture_bytes("ready")))
    assert result_of(item).status is ResultStatus.NO_SIGNAL


def test_read_failure_after_hook_is_model_unavailable(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_key: str) -> Any:
        raise StateError

    monkeypatch.setattr(env.state, "get", boom)
    item = only(env.pipeline.process(fixture_bytes("ready")))
    result = result_of(item)
    assert result.status is ResultStatus.NO_SIGNAL
    assert result.reason is ReasonCode.MODEL_UNAVAILABLE
    assert env.pipeline.service_faults == 1


def test_write_failure_never_returns_ok(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: Any, **_k: Any) -> bool:
        raise StateError

    monkeypatch.setattr(env.state, "put_if_absent", boom)
    item = only(env.pipeline.process(fixture_bytes("ready")))
    result = result_of(item)
    assert result.status is ResultStatus.NO_SIGNAL
    assert result.reason is ReasonCode.MODEL_UNAVAILABLE
    assert result.prediction is None
    assert item.publish is True


def test_model_error_never_touches_the_store(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    Spy(monkeypatch, lambda _i, _p: (_ for _ in ()).throw(RuntimeError))

    def boom(*_a: Any, **_k: Any) -> bool:
        raise AssertionError

    monkeypatch.setattr(env.state, "put_if_absent", boom)
    item = only(env.pipeline.process(fixture_bytes("ready")))
    assert result_of(item).reason is ReasonCode.MODEL_ERROR
    assert item.publish is True


def test_lost_race_with_vanished_row_fails_closed(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(env.state, "put_if_absent", lambda *_a, **_k: False)
    monkeypatch.setattr(env.state, "get", lambda _key: None)
    result = result_of(only(env.pipeline.process(fixture_bytes("ready"))))
    assert result.status is ResultStatus.NO_SIGNAL
    assert result.reason is ReasonCode.MODEL_UNAVAILABLE


def _store_garbage(env: Env, text: str) -> None:
    raw = fixture_json("ready")["items"][0]
    key = idempotency_key(
        "BTCUSDT", "1m", raw["windowEndTimestamp"], Task.DIRECTION_STATE, env.version
    )
    assert env.state.put_if_absent(
        key,
        processing_id=processing_id(key),
        task=Task.DIRECTION_STATE,
        symbol="BTCUSDT",
        timeframe="1m",
        window_end_ts_ms=raw["windowEndTimestamp"],
        model_version=env.version,
        result_json=text,
        created_at=env.clock.now(),
    )


def test_corrupt_stored_result_on_hook_path_is_duplicate_no_signal(env: Env) -> None:
    _store_garbage(env, "not json")
    item = only(env.pipeline.process(fixture_bytes("ready")))
    assert result_of(item).status is ResultStatus.NO_SIGNAL
    assert result_of(item).reason is ReasonCode.DUPLICATE
    assert item.duplicate is True
    assert item.publish is False
    assert env.pipeline.service_faults == 1


def test_corrupt_stored_result_on_read_path_is_unavailable(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store_garbage(env, "not json")
    monkeypatch.setattr(env.state, "has", lambda _key: False)
    item = only(env.pipeline.process(fixture_bytes("ready")))
    assert result_of(item).reason is ReasonCode.MODEL_UNAVAILABLE
    assert item.duplicate is False


def test_stored_result_of_other_task_is_rejected(env: Env) -> None:
    first = only(env.pipeline.process(fixture_bytes("ready")))
    other = result_of(first).model_copy(update={"processing_id": str(uuid.uuid4())})
    _store_garbage_replace(env, other.model_dump_json())
    item = only(env.pipeline.process(fixture_bytes("ready")))
    assert result_of(item).reason is ReasonCode.DUPLICATE
    assert result_of(item).status is ResultStatus.NO_SIGNAL


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(symbol="ETHUSDT"),
        lambda d: d.update(timeframe="5m"),
        lambda d: d.update(window_end_ts="2026-01-01T00:00:00Z"),
        lambda d: d["model"].update(version="ds-1m-20200101-00000000"),
        lambda d: d.update(model=None),
    ],
    ids=["symbol", "timeframe", "window-end", "model-version", "no-model"],
)
def test_stored_result_not_matching_key_is_corrupt(env: Env, mutate: Any) -> None:
    first = only(env.pipeline.process(fixture_bytes("ready")))
    data = json.loads(result_of(first).model_dump_json())
    mutate(data)
    _store_garbage_replace(env, json.dumps(data))
    item = only(env.pipeline.process(fixture_bytes("ready")))
    assert item.duplicate is True
    assert item.publish is False
    assert result_of(item).status is ResultStatus.NO_SIGNAL
    assert result_of(item).reason is ReasonCode.DUPLICATE
    assert result_of(item).symbol == "BTCUSDT"


def test_unsorted_classes_ties_go_to_lowest_code(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DummyDirectionModel, "classes_", property(lambda _s: (1, 0, -1)))
    Spy(monkeypatch, lambda _i, _p: np.array([[0.5, 0.5, 0.0]], dtype=np.float32))
    prediction = result_of(only(env.pipeline.process(fixture_bytes("ready")))).prediction
    assert prediction is not None
    assert prediction.label == "NEUTRAL"  # codes 1 and 0 tie; 0 is lower
    assert prediction.probabilities == {"SELL_HOLD": 0.0, "NEUTRAL": 0.5, "BUY_HOLD": 0.5}


def test_log_symbols_are_sanitized(
    env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(_verdict: Any, _generated_at: Any, _started: float) -> Any:
        raise RuntimeError

    monkeypatch.setattr(env.pipeline, "_item", boom)
    with caplog.at_level(logging.DEBUG):
        env.pipeline.process(fixture_bytes("multi_mixed"))
    assert "DOGEUSDT" not in caplog.text
    assert "<unlisted>" in caplog.text
    assert "symbol=ETHUSDT" in caplog.text
    assert env.pipeline._safe("A" * 100) == "<unlisted>"
    assert env.pipeline._safe(None) == "<unlisted>"


def test_wildcard_pipeline_serves_any_symbol(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    activate(root)
    state = StateStore(":memory:")
    pipeline = Pipeline(
        artifacts_dir=root,
        state=state,
        clock=FixedClock(ms_to_datetime(NOW_MS)),
        allowed_symbols=("*",),
        max_staleness_s=900,
    )
    result = result_of(only(pipeline.process(fixture_bytes("unknown_symbol"))))
    assert result.status is ResultStatus.OK
    assert result.symbol == "DOGEUSDT"
    assert pipeline._safe("1000PEPE") == "1000PEPE"
    assert pipeline._safe("A" * 100) == "<unlisted>"
    assert pipeline._safe("A\nB") == "<unlisted>"
    state.close()


def test_unclosed_bar_is_no_signal_through_the_pipeline(env: Env) -> None:
    result = result_of(only(env.pipeline.process(fixture_bytes("unclosed_bar"))))
    assert result.status is ResultStatus.NO_SIGNAL
    assert result.reason is ReasonCode.UNCLOSED_BAR
    assert result.prediction is None


def test_clock_skew_setting_reaches_the_validator(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    activate(root)
    state = StateStore(":memory:")
    pipeline = Pipeline(
        artifacts_dir=root,
        state=state,
        clock=FixedClock(ms_to_datetime(NOW_MS)),
        allowed_symbols=ALLOWED,
        max_staleness_s=900,
        clock_skew_s=60.0,
    )
    result = result_of(only(pipeline.process(fixture_bytes("unclosed_bar"))))
    assert result.status is ResultStatus.OK
    state.close()


def test_warmup_customer_reason_is_logged(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    payload = fixture_json("warmup")
    payload["items"][0]["reason"] = "gap_detected"
    with caplog.at_level(logging.INFO):
        result = result_of(only(env.pipeline.process(payload)))
    assert result.reason is ReasonCode.WARMUP
    assert "pipeline.warmup symbol=BTCUSDT detail=window is warming up: gap_detected" in (
        caplog.text
    )


def test_hook_failures_counted_per_failure(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    env.state.close()
    payload = fixture_json("ready")
    payload["items"] = [*payload["items"], *fixture_json("duplicate_a")["items"]]
    with caplog.at_level(logging.WARNING):
        outcome = env.pipeline.process(payload)
    assert len(outcome.items) == 2
    assert env.pipeline.service_faults == 2
    assert caplog.text.count("pipeline.hook_failure component=is_duplicate") == 2


def _store_garbage_replace(env: Env, text: str) -> None:
    raw = fixture_json("ready")["items"][0]
    key = idempotency_key(
        "BTCUSDT", "1m", raw["windowEndTimestamp"], Task.DIRECTION_STATE, env.version
    )
    env.state._conn.execute(  # type: ignore[union-attr]  # simulate corruption
        "UPDATE processed SET result_json = ? WHERE idempotency_key = ?", (text, key)
    )


def test_duplicate_hook_without_stored_row_is_unresolved(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(env.state, "has", lambda _key: True)
    item = only(env.pipeline.process(fixture_bytes("ready")))
    assert item.reason is ReasonCode.DUPLICATE
    assert item.duplicate is True
    assert item.publish is False
    assert result_of(item).status is ResultStatus.NO_SIGNAL


def test_duplicate_without_model_is_unresolved(bare: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    verdict = WindowVerdict(0, "BTCUSDT", False, ReasonCode.DUPLICATE, "d", None, None)
    validator = bare.pipeline._validator

    def fake(_raw: Any) -> EnvelopeVerdict:
        validator._clock.now()  # the real validator reads the clock first
        return EnvelopeVerdict(None, (verdict,))

    monkeypatch.setattr(validator, "validate_envelope", fake)
    item = only(bare.pipeline.process(b"{}"))
    assert item.result is None
    assert item.duplicate is True


# --- clock / hook faults, robustness ------------------------------------------------------


def test_clock_failure_is_logged_and_counted(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    class Broken:
        def now(self) -> Any:
            raise RuntimeError

    pipeline = build_pipeline(env.root, env.state, clock=Broken())
    with caplog.at_level(logging.WARNING):
        outcome = pipeline.process(fixture_bytes("ready"))
    assert outcome == PipelineOutcome(ReasonCode.SCHEMA_ERROR, ())
    assert "pipeline.hook_failure component=clock" in caplog.text
    assert pipeline.service_faults == 1


def test_naive_clock_is_a_clock_failure(env: Env) -> None:
    class Naive:
        def now(self) -> dt.datetime:
            return dt.datetime(2026, 1, 1)

    pipeline = build_pipeline(env.root, env.state, clock=Naive())
    assert pipeline.process(fixture_bytes("ready")).envelope_reason is ReasonCode.SCHEMA_ERROR
    assert pipeline.service_faults == 1


def test_non_utc_clock_is_normalized(env: Env) -> None:
    class Plus3:
        def now(self) -> dt.datetime:
            return ms_to_datetime(NOW_MS).astimezone(dt.timezone(dt.timedelta(hours=3)))

    pipeline = build_pipeline(env.root, env.state, clock=Plus3())
    result = result_of(only(pipeline.process(fixture_bytes("ready"))))
    assert result.generated_at == ms_to_datetime(NOW_MS)


def test_process_never_raises(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_raw: Any) -> Any:
        raise RuntimeError

    monkeypatch.setattr(env.pipeline._validator, "validate_envelope", boom)
    outcome = env.pipeline.process(fixture_bytes("ready"))
    assert outcome == PipelineOutcome(ReasonCode.MODEL_ERROR, ())
    assert env.pipeline.service_faults == 1


def test_item_level_crash_is_isolated(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    real = env.pipeline._item

    def flaky(verdict: WindowVerdict, generated_at: Any, started: float) -> Any:
        if verdict.item_index == 0:
            raise RuntimeError
        return real(verdict, generated_at, started)

    monkeypatch.setattr(env.pipeline, "_item", flaky)
    outcome = env.pipeline.process(fixture_bytes("multi_mixed"))
    assert [result_of(i).reason for i in outcome.items] == [
        ReasonCode.MODEL_ERROR,
        ReasonCode.WARMUP,
        ReasonCode.INVALID_VALUES,
        ReasonCode.UNKNOWN_SYMBOL,
    ]


def test_verdicts_without_clock_reading_fail_closed(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    verdict = WindowVerdict(0, "BTCUSDT", False, ReasonCode.GAP, "d", None, None)
    monkeypatch.setattr(
        env.pipeline._validator,
        "validate_envelope",
        lambda _raw: EnvelopeVerdict(None, (verdict,)),
    )
    assert env.pipeline.process(b"{}") == PipelineOutcome(ReasonCode.SCHEMA_ERROR, ())


# --- tasks --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tasks",
    [(), (Task.DIRECTION_STATE, Task.DIRECTION_STATE), (Task.DECISION,)],
)
def test_invalid_tasks_rejected(env: Env, tasks: tuple[Task, ...]) -> None:
    with pytest.raises(ValueError, match="tasks"):
        build_pipeline(env.root, env.state, tasks=tasks)


def test_multiple_tasks_one_result_each(env: Env) -> None:
    pipeline = build_pipeline(
        env.root, env.state, tasks=(Task.DIRECTION_STATE, Task.TURN_DETECTION)
    )
    first = pipeline.process(fixture_bytes("ready"))
    assert [i.task for i in first.items] == [Task.DIRECTION_STATE, Task.TURN_DETECTION]
    assert result_of(first.items[0]).status is ResultStatus.OK
    assert result_of(first.items[1]).reason is ReasonCode.MODEL_UNAVAILABLE
    again = pipeline.process(fixture_bytes("ready"))
    assert again.items[0].duplicate is True
    assert again.items[1].duplicate is False
    rejected = pipeline.process(fixture_bytes("warmup"))
    assert [result_of(i).task for i in rejected.items] == [
        Task.DIRECTION_STATE,
        Task.TURN_DETECTION,
    ]
    assert rejected.items[0].processing_id != rejected.items[1].processing_id


# --- feature builder ----------------------------------------------------------------------


def test_flatten_features() -> None:
    builder = FlattenWindowFeatures()
    assert isinstance(builder, WindowFeatureBuilder)
    window = np.arange(64 * 6, dtype=np.float64).reshape(64, 6)
    out = builder.build(window.reshape(1, 64, 6))
    assert out.shape == (1, 384)
    assert out.dtype == np.float32
    assert np.array_equal(out[0], window.ravel().astype(np.float32))
    assert builder.build(window).shape == (384,)
    assert len(builder.feature_names) == 384
    assert builder.feature_names[:2] == ("rd_value_0", "open_0")
    assert builder.window_length == 64
    assert builder.name == "flatten"
    assert builder.version == "dummy-0"
    assert builder.schema() == FLATTEN_SCHEMA


def test_flatten_hash_matches_dummy_artifact(tmp_path: Path) -> None:
    path = make_dummy_artifact(tmp_path)
    loaded = load_artifact(path)
    assert loaded.manifest.feature_schema.hash == FlattenWindowFeatures().schema_hash()


@pytest.mark.parametrize("shape", [(63, 6), (64, 5), (6,), (1, 64, 7)])
def test_flatten_rejects_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="shape"):
        FlattenWindowFeatures().build(np.zeros(shape))


def test_flatten_rejects_bad_length() -> None:
    with pytest.raises(ValueError, match="window_length"):
        FlattenWindowFeatures(0)
