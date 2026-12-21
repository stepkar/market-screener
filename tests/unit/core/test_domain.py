"""Тесты для core.domain."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from typing import Any

import numpy as np
import pytest

from ms_trend.core.domain import (
    DecisionInput,
    DecisionResult,
    ModelResult,
    Prediction,
    to_json_dict,
)
from ms_trend.core.types import (
    DecisionSignal,
    DirectionState,
    ModelVersion,
    ReasonCode,
    ResultStatus,
    Symbol,
    Task,
    Timeframe,
    TurnSignal,
)

TS = dt.datetime(2026, 12, 10, 12, 0, tzinfo=dt.UTC)
GEN = dt.datetime(2026, 12, 10, 12, 0, 5, 120000, tzinfo=dt.UTC)
DIR_PROBA = {"SELL_HOLD": 0.08, "NEUTRAL": 0.21, "BUY_HOLD": 0.71}
TURN_PROBA = {"TURN_DOWN": 0.1, "NO_TURN": 0.2, "TURN_UP": 0.7}
DEC_PROBA = {"SELL": 0.1, "NO_SIGNAL": 0.2, "BUY": 0.7}


def pred(**overrides: Any) -> Prediction:  # хелпер для проброса kwargs в тестах
    kwargs: dict[str, Any] = {
        "task": Task.DIRECTION_STATE,
        "label": DirectionState.BUY_HOLD,
        "probabilities": dict(DIR_PROBA),
        "confidence": 0.71,
    }
    kwargs.update(overrides)
    return Prediction(**kwargs)


def model_result(**overrides: Any) -> ModelResult:
    kwargs: dict[str, Any] = {
        "task": Task.DIRECTION_STATE,
        "symbol": Symbol("BTCUSDT"),
        "timeframe": Timeframe.M1,
        "window_end_ts": TS,
        "generated_at": GEN,
        "status": ResultStatus.OK,
        "reason": None,
        "prediction": pred(raw_label=DirectionState.BUY_HOLD),
        "model_version": ModelVersion("ds-1m-a1"),
        "feature_schema_hash": "abc",
        "price": 97005.0,
        "latency_ms": 7.4,
    }
    kwargs.update(overrides)
    return ModelResult(**kwargs)


def decision_input(**overrides: Any) -> DecisionInput:
    kwargs: dict[str, Any] = {
        "task": Task.DIRECTION_STATE,
        "timeframe": Timeframe.M1,
        "window_end_ts": TS,
        "available_at": TS + dt.timedelta(seconds=1),
        "model_version": ModelVersion("ds-1m-a1"),
        "label": DirectionState.BUY_HOLD,
        "probabilities": dict(DIR_PROBA),
        "stale": False,
        "missing": False,
    }
    kwargs.update(overrides)
    return DecisionInput(**kwargs)


def decision_result(**overrides: Any) -> DecisionResult:
    kwargs: dict[str, Any] = {
        "symbol": Symbol("BTCUSDT"),
        "timeframe": Timeframe.M1,
        "window_end_ts": TS,
        "generated_at": GEN,
        "status": ResultStatus.OK,
        "reason": None,
        "prediction": pred(
            task=Task.DECISION,
            label=DecisionSignal.BUY,
            probabilities=dict(DEC_PROBA),
            confidence=0.7,
        ),
        "model_version": ModelVersion("dec-1"),
        "inputs": (decision_input(),),
    }
    kwargs.update(overrides)
    return DecisionResult(**kwargs)


# --- Prediction ------------------------------------------------------------------------------


def test_prediction_valid_for_each_task() -> None:
    assert pred().code == 1
    assert pred(label=DirectionState.SELL_HOLD).code == -1
    turn = pred(task=Task.TURN_DETECTION, label=TurnSignal.NO_TURN, probabilities=dict(TURN_PROBA))
    assert turn.code == 0
    dec = pred(task=Task.DECISION, label=DecisionSignal.SELL, probabilities=dict(DEC_PROBA))
    assert dec.code == -1
    assert not pred().abstained
    assert pred().raw_label is None


def test_prediction_label_type_must_match_task() -> None:
    with pytest.raises(ValueError, match="label must be"):
        pred(label=TurnSignal.TURN_UP)
    with pytest.raises(ValueError, match="label must be"):
        pred(label=1)


def test_prediction_raw_label_type_must_match() -> None:
    assert pred(raw_label=DirectionState.NEUTRAL).raw_label is DirectionState.NEUTRAL
    with pytest.raises(ValueError, match="raw_label"):
        pred(raw_label=TurnSignal.TURN_UP)


@pytest.mark.parametrize(
    "proba",
    [
        {"SELL_HOLD": 0.5, "BUY_HOLD": 0.5},
        {"SELL_HOLD": 0.3, "NEUTRAL": 0.3, "BUY_HOLD": 0.4, "X": 0.0},
        {"DOWN": 0.3, "NEUTRAL": 0.3, "BUY_HOLD": 0.4},
    ],
)
def test_prediction_probability_keys(proba: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="exactly the keys"):
        pred(probabilities=proba)


@pytest.mark.parametrize(
    "values",
    [
        (-0.1, 0.6, 0.5),
        (1.1, -0.05, -0.05),
        (math.nan, 0.5, 0.5),
        (math.inf, 0.0, 0.0),
    ],
)
def test_prediction_probability_values(values: tuple[float, float, float]) -> None:
    proba = dict(zip(DIR_PROBA, values, strict=True))
    with pytest.raises(ValueError, match="finite and in"):
        pred(probabilities=proba)


def test_prediction_probability_sum() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        pred(probabilities={"SELL_HOLD": 0.3, "NEUTRAL": 0.3, "BUY_HOLD": 0.3})
    pred(probabilities={"SELL_HOLD": 0.3, "NEUTRAL": 0.3, "BUY_HOLD": 0.4 + 5e-7})


@pytest.mark.parametrize("conf", [-0.01, 1.01, math.nan, math.inf])
def test_prediction_confidence_range(conf: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        pred(confidence=conf)


def test_prediction_mapping_immutable_copy_and_ordered() -> None:
    src = {"BUY_HOLD": 0.71, "NEUTRAL": 0.21, "SELL_HOLD": 0.08}
    p = pred(probabilities=src)
    assert list(p.probabilities) == ["SELL_HOLD", "NEUTRAL", "BUY_HOLD"]
    src["BUY_HOLD"] = 0.0
    assert p.probabilities["BUY_HOLD"] == 0.71
    with pytest.raises(TypeError):
        p.probabilities["BUY_HOLD"] = 0.5  # type: ignore[index]  # отображение только для чтения
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.confidence = 0.0  # type: ignore[misc]  # замороженная модель


# --- ModelResult -----------------------------------------------------------------------------


def test_model_result_ok_and_no_signal() -> None:
    ok = model_result()
    assert ok.status is ResultStatus.OK
    ns = model_result(
        status=ResultStatus.NO_SIGNAL,
        reason=ReasonCode.WARMUP,
        prediction=None,
        model_version=None,
        price=None,
        latency_ms=None,
    )
    assert ns.reason is ReasonCode.WARMUP


def test_ok_result_requires_model_version() -> None:
    with pytest.raises(ValueError, match="model_version"):
        model_result(model_version=None)
    with pytest.raises(ValueError, match="model_version"):
        decision_result(model_version=None)


def test_non_numeric_probability_or_confidence_is_value_error() -> None:
    with pytest.raises(ValueError, match="real number"):
        pred(confidence="0.7")
    with pytest.raises(ValueError, match="real number"):
        pred(probabilities={"SELL_HOLD": "0.1", "NEUTRAL": 0.2, "BUY_HOLD": 0.7})
    with pytest.raises(ValueError, match="real number"):
        pred(confidence=None)


def test_model_result_requires_utc() -> None:
    naive = dt.datetime(2026, 12, 10, 12, 0)  # намеренно без tzinfo
    with pytest.raises(ValueError, match="window_end_ts must be timezone-aware"):
        model_result(window_end_ts=naive)
    with pytest.raises(ValueError, match="generated_at must be timezone-aware"):
        model_result(generated_at=naive)
    plus3 = dt.timezone(dt.timedelta(hours=3))
    with pytest.raises(ValueError, match="UTC"):
        model_result(window_end_ts=TS.astimezone(plus3))
    with pytest.raises(ValueError, match="UTC"):
        model_result(generated_at=GEN.astimezone(plus3))


def test_model_result_status_invariants() -> None:
    with pytest.raises(ValueError, match="OK result"):
        model_result(prediction=None)
    with pytest.raises(ValueError, match="OK result"):
        model_result(reason=ReasonCode.GAP)
    with pytest.raises(ValueError, match="NO_SIGNAL result"):
        model_result(status=ResultStatus.NO_SIGNAL, reason=None, prediction=None)
    with pytest.raises(ValueError, match="NO_SIGNAL result"):
        model_result(status=ResultStatus.NO_SIGNAL, reason=ReasonCode.GAP)


def test_model_result_task_invariants() -> None:
    with pytest.raises(ValueError, match=r"prediction\.task"):
        model_result(task=Task.TURN_DETECTION)
    with pytest.raises(ValueError, match="must not be DECISION"):
        model_result(task=Task.DECISION)


@pytest.mark.parametrize("price", [0.0, -1.0, math.nan, math.inf])
def test_model_result_price(price: float) -> None:
    with pytest.raises(ValueError, match="price"):
        model_result(price=price)


@pytest.mark.parametrize("latency", [-0.1, math.nan, math.inf])
def test_model_result_latency(latency: float) -> None:
    with pytest.raises(ValueError, match="latency_ms"):
        model_result(latency_ms=latency)
    assert model_result(latency_ms=0.0).latency_ms == 0.0


# --- DecisionInput / DecisionResult ----------------------------------------------------------


def test_decision_input_utc_and_mapping() -> None:
    naive = dt.datetime(2026, 12, 10, 12, 0)  # намеренно без tzinfo
    with pytest.raises(ValueError, match="window_end_ts"):
        decision_input(window_end_ts=naive)
    with pytest.raises(ValueError, match="available_at"):
        decision_input(available_at=naive)
    plus3 = dt.timezone(dt.timedelta(hours=3))
    with pytest.raises(ValueError, match="UTC"):
        decision_input(available_at=TS.astimezone(plus3))
    item = decision_input()
    with pytest.raises(TypeError):
        item.probabilities["NEUTRAL"] = 0.0  # type: ignore[index]  # отображение только для чтения
    missing = decision_input(label=None, probabilities=None, missing=True)
    assert missing.probabilities is None


def test_decision_input_label_must_match_task() -> None:
    with pytest.raises(ValueError, match="label must be"):
        decision_input(label=TurnSignal.TURN_UP)
    turn = decision_input(
        task=Task.TURN_DETECTION, label=TurnSignal.TURN_UP, probabilities=dict(TURN_PROBA)
    )
    assert turn.label is TurnSignal.TURN_UP


@pytest.mark.parametrize(
    "proba",
    [
        dict(TURN_PROBA),
        {"SELL_HOLD": 0.5, "BUY_HOLD": 0.5},
        {"SELL_HOLD": 0.5, "NEUTRAL": 0.5, "BUY_HOLD": 0.5},
        {"SELL_HOLD": -0.1, "NEUTRAL": 0.4, "BUY_HOLD": 0.7},
        {"SELL_HOLD": math.nan, "NEUTRAL": 0.5, "BUY_HOLD": 0.5},
    ],
)
def test_decision_input_probabilities_validated(proba: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="probabilities"):
        decision_input(probabilities=proba)


def test_decision_input_label_probabilities_pairing() -> None:
    with pytest.raises(ValueError, match="both set or both None"):
        decision_input(probabilities=None, missing=False)
    with pytest.raises(ValueError, match="both set or both None"):
        decision_input(label=None, missing=True)


def test_numpy_scalars_accepted_and_json_serializable() -> None:
    proba32 = {k: np.float32(v) for k, v in DIR_PROBA.items()}
    p = pred(probabilities=proba32, confidence=np.float32(0.71))
    assert all(type(v) is float for v in p.probabilities.values())
    assert type(p.confidence) is float
    out = to_json_dict(
        model_result(prediction=p, price=97005.0, latency_ms=7.4),
    )
    json.dumps(out)
    item = decision_input(probabilities=proba32)
    assert item.probabilities is not None
    assert all(type(v) is float for v in item.probabilities.values())
    json.dumps(to_json_dict(decision_result(inputs=(item,))))
    ints = pred(
        task=Task.DECISION,
        label=DecisionSignal.BUY,
        probabilities={"SELL": np.int64(0), "NO_SIGNAL": np.int64(0), "BUY": np.int64(1)},
        confidence=np.int64(1),
    )
    assert ints.confidence == 1.0
    with pytest.raises(ValueError, match="real number"):
        pred(confidence=True)


@pytest.mark.parametrize(
    "overrides",
    [
        {"missing": True},
        {"label": None, "probabilities": None, "missing": False},
    ],
)
def test_decision_input_missing_consistency(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="missing"):
        decision_input(**overrides)


def test_decision_result_invariants() -> None:
    res = decision_result()
    assert res.task is Task.DECISION
    assert len(res.inputs) == 1
    assert decision_result(inputs=()).inputs == ()
    with pytest.raises(ValueError, match=r"prediction\.task"):
        decision_result(prediction=pred())
    with pytest.raises(ValueError, match="OK result"):
        decision_result(prediction=None)
    with pytest.raises(ValueError, match=r"prediction\.task"):
        decision_result(
            prediction=pred(
                task=Task.TURN_DETECTION, label=TurnSignal.TURN_UP, probabilities=dict(TURN_PROBA)
            )
        )
    ns = decision_result(
        status=ResultStatus.NO_SIGNAL, reason=ReasonCode.MODEL_UNAVAILABLE, prediction=None
    )
    assert ns.prediction is None


# --- to_json_dict ----------------------------------------------------------------------------


def test_to_json_dict_direction() -> None:
    out = to_json_dict(model_result())
    assert out == {
        "task": "direction_state",
        "symbol": "BTCUSDT",
        "timeframe": "1m",
        "window_end_ts": "2026-12-10T12:00:00Z",
        "generated_at": "2026-12-10T12:00:05.120000Z",
        "status": "OK",
        "reason": None,
        "model": {"name": "direction_state", "version": "ds-1m-a1", "feature_schema_hash": "abc"},
        "prediction": {
            "code": 1,
            "label": "BUY_HOLD",
            "probabilities": DIR_PROBA,
            "confidence": 0.71,
            "abstained": False,
            "raw_label": "BUY_HOLD",
        },
        "price": 97005.0,
        "latency_ms": 7.4,
    }
    assert json.loads(json.dumps(out)) == out
    assert "inputs" not in out


def test_to_json_dict_turn_and_no_signal() -> None:
    turn = model_result(
        task=Task.TURN_DETECTION,
        prediction=pred(
            task=Task.TURN_DETECTION, label=TurnSignal.TURN_UP, probabilities=dict(TURN_PROBA)
        ),
    )
    out = to_json_dict(turn)
    prediction = out["prediction"]
    assert isinstance(prediction, dict)
    assert prediction["label"] == "TURN_UP"
    assert prediction["code"] == 1
    assert prediction["raw_label"] is None
    ns = to_json_dict(
        model_result(
            status=ResultStatus.NO_SIGNAL,
            reason=ReasonCode.STALE,
            prediction=None,
            model_version=None,
            feature_schema_hash=None,
        )
    )
    assert ns["status"] == "NO_SIGNAL"
    assert ns["reason"] == "STALE"
    assert ns["prediction"] is None
    assert ns["model"] is None
    assert json.loads(json.dumps(ns)) == ns
    with_hash = to_json_dict(
        model_result(
            status=ResultStatus.NO_SIGNAL,
            reason=ReasonCode.STALE,
            prediction=None,
            model_version=None,
            feature_schema_hash="abc",
        )
    )
    assert with_hash["model"] == {
        "name": "direction_state",
        "version": None,
        "feature_schema_hash": "abc",
    }
    with_version = to_json_dict(
        model_result(
            status=ResultStatus.NO_SIGNAL,
            reason=ReasonCode.STALE,
            prediction=None,
            feature_schema_hash=None,
        )
    )
    assert with_version["model"] == {
        "name": "direction_state",
        "version": "ds-1m-a1",
        "feature_schema_hash": None,
    }


def test_to_json_dict_timestamps_use_z_and_keep_instant() -> None:
    out = to_json_dict(model_result())
    assert str(out["window_end_ts"]).endswith("Z")
    assert "+00:00" not in json.dumps(out)


def test_to_json_dict_decision() -> None:
    out = to_json_dict(decision_result())
    assert out["task"] == "decision"
    prediction = out["prediction"]
    assert isinstance(prediction, dict)
    assert prediction["label"] == "BUY"
    assert prediction["code"] == 1
    inputs = out["inputs"]
    assert isinstance(inputs, list)
    assert inputs[0] == {
        "task": "direction_state",
        "timeframe": "1m",
        "window_end_ts": "2026-12-10T12:00:00Z",
        "available_at": "2026-12-10T12:00:01Z",
        "model_version": "ds-1m-a1",
        "label": "BUY_HOLD",
        "probabilities": DIR_PROBA,
        "stale": False,
        "missing": False,
    }
    assert json.loads(json.dumps(out)) == out
    missing = to_json_dict(
        decision_result(inputs=(decision_input(label=None, probabilities=None, missing=True),))
    )
    missing_inputs = missing["inputs"]
    assert isinstance(missing_inputs, list)
    assert missing_inputs[0]["label"] is None
    assert missing_inputs[0]["probabilities"] is None


# --- Приведение скаляров numpy ---------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_model_result_coerces_numpy_floats(dtype: Any) -> None:
    result = model_result(price=dtype(97005.0), latency_ms=dtype(7.5))
    assert type(result.price) is float
    assert type(result.latency_ms) is float
    assert json.loads(json.dumps(to_json_dict(result)))["price"] == 97005.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_decision_result_coerces_numpy_floats(dtype: Any) -> None:
    result = decision_result(price=dtype(97005.0), latency_ms=dtype(7.5))
    assert type(result.price) is float
    assert type(result.latency_ms) is float
    assert json.loads(json.dumps(to_json_dict(result)))["latency_ms"] == 7.5


def test_none_price_and_latency_stay_none() -> None:
    result = model_result(price=None, latency_ms=None)
    assert result.price is None
    assert result.latency_ms is None


@pytest.mark.parametrize("field", ["price", "latency_ms"])
@pytest.mark.parametrize("bad", [True, "1.0"])
def test_result_rejects_bool_and_non_real_price_latency(field: str, bad: object) -> None:
    with pytest.raises(ValueError, match=f"{field} must be a real number"):
        model_result(**{field: bad})
    with pytest.raises(ValueError, match=f"{field} must be a real number"):
        decision_result(**{field: bad})
