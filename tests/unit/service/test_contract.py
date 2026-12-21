"""Тесты для service.contract: модели, экспорт JSON Schema, проверка дрейфа."""

from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from pydantic import ValidationError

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
from ms_trend.service.contract import (
    DS_ENVELOPE_VERSION,
    MS_RESULT_VERSION,
    DsWindowEnvelope,
    MsResult,
    build_ms_result,
    export_json_schemas,
)

CONTRACTS_DIR = Path(__file__).resolve().parents[3] / "contracts"
TS = dt.datetime(2026, 12, 10, 12, 0, tzinfo=dt.UTC)
GEN = dt.datetime(2026, 12, 10, 12, 0, 5, 120000, tzinfo=dt.UTC)
PID = "5d1c0e7a-0000-5000-8000-000000000001"


# --- фикстуры контракта --------------------------------------------------------------------


def ds_envelope() -> dict[str, Any]:
    row0 = [0.12, 97000.0, 97010.0, 96990.0, 97005.0, 12.3]
    features = [[row0[0] + i * 0.001, *[v + i for v in row0[1:5]], row0[5]] for i in range(64)]
    return {
        "contractVersion": "model-window-64x6-v1",
        "timeframe": "1m",
        "lookbackSteps": 64,
        "featureColumns": ["rd_value", "open", "high", "low", "close", "volume"],
        "generatedAt": "2026-12-10T12:00:05Z",
        "items": [
            {
                "symbol": "BTCUSDT",
                "state": "READY",
                "reason": None,
                "pointsCollected": 64,
                "expectedPoints": 64,
                "windowStartTimestamp": 1765367940000,
                "windowEndTimestamp": 1765371720000,
                "features": features,
            }
        ],
    }


def ms_result_ok() -> dict[str, Any]:
    return {
        "schema_version": "ms-result.v1",
        "processing_id": "5d1c0e7a-0000-5000-8000-000000000001",
        "task": "direction_state",
        "symbol": "BTCUSDT",
        "timeframe": "1m",
        "window_end_ts": "2026-12-10T12:00:00Z",
        "generated_at": "2026-12-10T12:00:05.120Z",
        "status": "OK",
        "reason": None,
        "model": {
            "name": "direction_state",
            "version": "ds-1m-20261210-a1b2c3",
            "feature_schema_hash": "abc",
        },
        "prediction": {
            "code": 1,
            "label": "BUY_HOLD",
            "probabilities": {"SELL_HOLD": 0.08, "NEUTRAL": 0.21, "BUY_HOLD": 0.71},
            "confidence": 0.71,
            "abstained": False,
            "raw_label": "BUY_HOLD",
        },
        "price": 97005.0,
        "inputs": [
            {
                "timeframe": "1m",
                "window_end_ts": "2026-12-10T12:00:00Z",
                "available_at": "2026-12-10T12:00:01Z",
            }
        ],
        "latency_ms": 7.4,
    }


def ms_result_no_signal() -> dict[str, Any]:
    out = ms_result_ok()
    out.update(
        status="NO_SIGNAL",
        reason="GAP",
        prediction=None,
        price=None,
        inputs=[],
        latency_ms=None,
    )
    return out


def ms_result_decision() -> dict[str, Any]:
    out = ms_result_ok()
    out.update(
        task="decision",
        model={"name": "decision", "version": "dec-1", "feature_schema_hash": None},
        prediction={
            "code": 1,
            "label": "BUY",
            "probabilities": {"SELL": 0.1, "NO_SIGNAL": 0.2, "BUY": 0.7},
            "confidence": 0.7,
            "abstained": False,
            "raw_label": None,
        },
        inputs=[
            {
                "task": "direction_state",
                "timeframe": "1m",
                "window_end_ts": "2026-12-10T12:00:00Z",
                "available_at": "2026-12-10T12:00:01Z",
                "model_version": "ds-1m-a1",
                "label": "BUY_HOLD",
                "probabilities": {"SELL_HOLD": 0.08, "NEUTRAL": 0.21, "BUY_HOLD": 0.71},
                "stale": False,
                "missing": False,
            }
        ],
    )
    return out


def schema(name: str) -> dict[str, Any]:
    return json.loads((CONTRACTS_DIR / name).read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def js_validate(instance: object, name: str) -> None:
    jsonschema.Draft202012Validator(schema(name)).validate(instance)


# --- позитивные проверки: модели и экспортированные JSON Schema ----------------------------


def test_ds_envelope_valid() -> None:
    raw = ds_envelope()
    env = DsWindowEnvelope.model_validate(raw)
    js_validate(raw, f"{DS_ENVELOPE_VERSION}.schema.json")
    assert env.lookback_steps == 64
    assert len(env.items[0].features) == 64
    dumped = json.loads(env.model_dump_json())
    assert dumped == raw  # регистр alias-полей и Z-метки сохраняются при round-trip


def test_ds_envelope_validates_by_alias_only() -> None:
    raw = ds_envelope()
    raw["lookback_steps"] = raw.pop("lookbackSteps")
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(raw)


@pytest.mark.parametrize("make", [ms_result_ok, ms_result_no_signal, ms_result_decision])
def test_ms_result_valid(make: Any) -> None:
    raw = make()
    model = MsResult.model_validate(raw)
    js_validate(raw, f"{MS_RESULT_VERSION}.schema.json")
    assert MsResult.model_validate_json(model.model_dump_json()) == model
    js_validate(json.loads(model.model_dump_json()), f"{MS_RESULT_VERSION}.schema.json")


def test_non_utc_offset_is_normalized_to_z() -> None:
    raw = mutated(ms_result_ok(), ("window_end_ts",), "2026-12-10T15:00:00+03:00")
    model = MsResult.model_validate(raw)
    assert model.window_end_ts == TS
    dumped = json.loads(model.model_dump_json())
    assert dumped["window_end_ts"] == "2026-12-10T12:00:00Z"
    env = DsWindowEnvelope.model_validate(
        {**ds_envelope(), "generatedAt": "2026-12-10T15:00:05+03:00"}
    )
    assert json.loads(env.model_dump_json())["generatedAt"] == "2026-12-10T12:00:05Z"


def test_ms_result_dump_pins_null_and_default_fields() -> None:
    raw = ms_result_ok()  # минимальная форма inputs: заданы только три поля
    dumped = json.loads(MsResult.model_validate(raw).model_dump_json())
    assert dumped["inputs"] == [
        {
            "timeframe": "1m",
            "window_end_ts": "2026-12-10T12:00:00Z",
            "available_at": "2026-12-10T12:00:01Z",
            "task": None,
            "model_version": None,
            "label": None,
            "probabilities": None,
            "stale": False,
            "missing": False,
        }
    ]
    assert dumped["generated_at"] == "2026-12-10T12:00:05.120000Z"
    assert dumped["reason"] is None
    assert set(dumped) == set(raw)


def test_ms_result_serializes_utc_with_z() -> None:
    dumped = json.loads(MsResult.model_validate(ms_result_ok()).model_dump_json())
    assert dumped["generated_at"] == "2026-12-10T12:00:05.120000Z"
    assert dumped["window_end_ts"] == "2026-12-10T12:00:00Z"


# --- негативные проверки -------------------------------------------------------------------


def mutated(base: dict[str, Any], path: tuple[str | int, ...], value: object) -> dict[str, Any]:
    out = copy.deepcopy(base)
    node: Any = out
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return out


def test_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        MsResult.model_validate({**ms_result_ok(), "rating": 1})
    with pytest.raises(ValidationError):
        MsResult.model_validate(mutated(ms_result_ok(), ("prediction", "extra"), 1))
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate({**ds_envelope(), "extra": 1})
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(mutated(ds_envelope(), ("items", 0, "extra"), 1))


def test_missing_and_wrong_schema_version() -> None:
    raw = ms_result_ok()
    del raw["schema_version"]
    with pytest.raises(ValidationError):
        MsResult.model_validate(raw)
    with pytest.raises(ValidationError):
        MsResult.model_validate({**ms_result_ok(), "schema_version": "ms-result.v2"})


def test_ok_without_prediction_or_with_reason() -> None:
    with pytest.raises(ValidationError, match="OK result requires"):
        MsResult.model_validate({**ms_result_ok(), "prediction": None})
    with pytest.raises(ValidationError, match="OK result requires"):
        MsResult.model_validate({**ms_result_ok(), "reason": "GAP"})


def test_ok_without_model_version() -> None:
    with pytest.raises(ValidationError, match=r"model\.version"):
        MsResult.model_validate({**ms_result_ok(), "model": None})
    bad = mutated(ms_result_ok(), ("model", "version"), None)
    with pytest.raises(ValidationError, match=r"model\.version"):
        MsResult.model_validate(bad)


def test_no_signal_with_prediction_or_without_reason() -> None:
    with pytest.raises(ValidationError, match="NO_SIGNAL result requires"):
        MsResult.model_validate(
            {**ms_result_no_signal(), "prediction": ms_result_ok()["prediction"]}
        )
    with pytest.raises(ValidationError, match="NO_SIGNAL result requires"):
        MsResult.model_validate({**ms_result_no_signal(), "reason": None})


def test_label_not_in_task_classes() -> None:
    with pytest.raises(ValidationError, match="label must be one of"):
        MsResult.model_validate(mutated(ms_result_ok(), ("prediction", "label"), "BUY"))
    with pytest.raises(ValidationError, match="raw_label must be one of"):
        MsResult.model_validate(mutated(ms_result_ok(), ("prediction", "raw_label"), "TURN_UP"))
    with pytest.raises(ValidationError, match="label must be one of"):
        MsResult.model_validate(mutated(ms_result_decision(), ("prediction", "label"), "BUY_HOLD"))


def test_probability_keys_sum_and_code_mismatch() -> None:
    keys = mutated(
        ms_result_ok(),
        ("prediction", "probabilities"),
        {"SELL_HOLD": 0.5, "BUY_HOLD": 0.5},
    )
    with pytest.raises(ValidationError, match="exactly the keys"):
        MsResult.model_validate(keys)
    total = mutated(
        ms_result_ok(),
        ("prediction", "probabilities"),
        {"SELL_HOLD": 0.1, "NEUTRAL": 0.1, "BUY_HOLD": 0.1},
    )
    with pytest.raises(ValidationError, match="sum to 1"):
        MsResult.model_validate(total)
    with pytest.raises(ValidationError, match="code does not match"):
        MsResult.model_validate(mutated(ms_result_ok(), ("prediction", "code"), -1))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("prediction", "confidence"), 1.5),
        (("prediction", "probabilities", "BUY_HOLD"), float("nan")),
        (("price",), 0.0),
        (("price",), float("inf")),
        (("latency_ms",), -1.0),
    ],
)
def test_ms_result_numeric_bounds(path: tuple[str, ...], value: float) -> None:
    with pytest.raises(ValidationError):
        MsResult.model_validate(mutated(ms_result_ok(), path, value))


def test_model_name_must_equal_task() -> None:
    bad = mutated(ms_result_ok(), ("model", "name"), "turn_detection")
    with pytest.raises(ValidationError, match=r"model\.name must equal task"):
        MsResult.model_validate(bad)


def _decision_input_with(**changes: Any) -> dict[str, Any]:
    out = copy.deepcopy(ms_result_decision())
    out["inputs"][0].update(changes)
    return out


def test_result_input_missing_invariants() -> None:
    missing = _decision_input_with(label=None, probabilities=None, missing=True)
    assert MsResult.model_validate(missing).inputs[0].missing is True
    with pytest.raises(ValidationError, match="missing must be true"):
        MsResult.model_validate(_decision_input_with(missing=True))
    with pytest.raises(ValidationError, match="missing must be true"):
        MsResult.model_validate(_decision_input_with(label=None, probabilities=None))


def test_result_input_label_and_probabilities_both_or_neither() -> None:
    with pytest.raises(ValidationError, match="both set or both null"):
        MsResult.model_validate(_decision_input_with(probabilities=None))
    with pytest.raises(ValidationError, match="both set or both null"):
        MsResult.model_validate(_decision_input_with(label=None, missing=True))


def test_result_input_probability_keys_and_sum() -> None:
    with pytest.raises(ValidationError, match="exactly the keys"):
        MsResult.model_validate(
            _decision_input_with(probabilities={"SELL_HOLD": 0.5, "BUY_HOLD": 0.5})
        )
    with pytest.raises(ValidationError, match="sum to 1"):
        MsResult.model_validate(
            _decision_input_with(probabilities={"SELL_HOLD": 0.1, "NEUTRAL": 0.1, "BUY_HOLD": 0.1})
        )


def test_result_input_without_task_skips_task_invariants() -> None:
    raw = _decision_input_with(task=None, label="ANYTHING", probabilities=None, missing=True)
    assert MsResult.model_validate(raw).inputs[0].label == "ANYTHING"


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("price",), "97005.0"),
        (("latency_ms",), "7.4"),
        (("prediction", "confidence"), "0.71"),
        (("prediction", "probabilities", "BUY_HOLD"), "0.71"),
        (("prediction", "code"), 1.0),
        (("prediction", "code"), True),
        (("prediction", "abstained"), 0),
        (("price",), True),
    ],
)
def test_ms_result_strict_types(path: tuple[str, ...], value: object) -> None:
    with pytest.raises(ValidationError):
        MsResult.model_validate(mutated(ms_result_ok(), path, value))


def test_ms_result_float_fields_accept_ints() -> None:
    model = MsResult.model_validate(mutated(ms_result_ok(), ("price",), 97005))
    assert model.price == 97005.0


def test_result_input_strict_bools() -> None:
    with pytest.raises(ValidationError):
        MsResult.model_validate(_decision_input_with(stale=1))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("lookbackSteps",), "64"),
        (("lookbackSteps",), 64.0),
        (("items", 0, "pointsCollected"), "64"),
        (("items", 0, "pointsCollected"), True),
        (("items", 0, "expectedPoints"), "64"),
        (("items", 0, "expectedPoints"), 64.0),
        (("items", 0, "windowStartTimestamp"), True),
        (("items", 0, "windowEndTimestamp"), "1765371720000"),
        (("items", 0, "windowEndTimestamp"), 1765371720000.0),
        (("items", 0, "features", 0, 0), "0.12"),
        (("items", 0, "features", 0, 0), True),
    ],
)
def test_ds_envelope_strict_types(path: tuple[str | int, ...], value: object) -> None:
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(mutated(ds_envelope(), path, value))


def test_ds_envelope_float_features_accept_ints() -> None:
    env = DsWindowEnvelope.model_validate(
        mutated(ds_envelope(), ("items", 0, "features", 0, 5), 12)
    )
    assert env.items[0].features[0][5] == 12.0


def test_result_input_label_must_match_task() -> None:
    bad = mutated(ms_result_decision(), ("inputs", 0, "label"), "TURN_UP")
    with pytest.raises(ValidationError, match="input label"):
        MsResult.model_validate(bad)


def test_naive_datetime_rejected() -> None:
    with pytest.raises(ValidationError):
        MsResult.model_validate(mutated(ms_result_ok(), ("window_end_ts",), "2026-12-10T12:00:00"))
    with pytest.raises(ValidationError):
        MsResult.model_validate(mutated(ms_result_ok(), ("generated_at",), "2026-12-10T12:00:05"))
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate({**ds_envelope(), "generatedAt": "2026-12-10T12:00:05"})


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_features_rejected(bad: str) -> None:
    text = json.dumps(ds_envelope()).replace("97000.0", bad, 1)
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate_json(text)
    raw = mutated(
        ds_envelope(), ("items", 0, "features", 0, 0), float(bad.lower().replace("infinity", "inf"))
    )
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(raw)


def test_ds_envelope_structural_negatives() -> None:
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(mutated(ds_envelope(), ("timeframe",), "2m"))
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(mutated(ds_envelope(), ("lookbackSteps",), 0))
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(mutated(ds_envelope(), ("items", 0, "symbol"), ""))
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(mutated(ds_envelope(), ("items", 0, "state"), "BAD"))
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(mutated(ds_envelope(), ("items", 0, "pointsCollected"), -1))
    for key in ("pointsCollected", "expectedPoints", "reason"):
        raw = ds_envelope()
        del raw["items"][0][key]
        with pytest.raises(ValidationError):
            DsWindowEnvelope.model_validate(raw)
    with pytest.raises(ValidationError):  # старое имя поля удалено
        DsWindowEnvelope.model_validate(mutated(ds_envelope(), ("items", 0, "pointCount"), 64))


@pytest.mark.parametrize("version", ["ds-window-envelope.v1", "model-window-64x6-v2", ""])
def test_ds_envelope_contract_version_mismatch(version: str) -> None:
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(mutated(ds_envelope(), ("contractVersion",), version))
    with pytest.raises(jsonschema.ValidationError):
        js_validate(
            mutated(ds_envelope(), ("contractVersion",), version),
            f"{DS_ENVELOPE_VERSION}.schema.json",
        )
    raw = ds_envelope()
    del raw["contractVersion"]
    with pytest.raises(ValidationError):
        DsWindowEnvelope.model_validate(raw)


def test_ds_envelope_warmup_item_with_empty_features_and_customer_reason() -> None:
    raw = ds_envelope()
    raw["items"][0].update(
        state="WARMUP", reason="not_enough_points", pointsCollected=10, features=[]
    )
    envelope = DsWindowEnvelope.model_validate(raw)
    assert envelope.items[0].reason == "not_enough_points"
    assert envelope.items[0].features == []
    js_validate(raw, f"{DS_ENVELOPE_VERSION}.schema.json")


def test_ds_envelope_does_not_check_semantics() -> None:
    raw = mutated(ds_envelope(), ("items", 0, "features"), [[1.0, 2.0]])
    DsWindowEnvelope.model_validate(raw)  # форма, колонки и шаг — задача валидатора


def test_json_schema_rejects_what_models_reject() -> None:
    bad = mutated(ms_result_ok(), ("schema_version",), "ms-result.v2")
    with pytest.raises(jsonschema.ValidationError):
        js_validate(bad, f"{MS_RESULT_VERSION}.schema.json")
    with pytest.raises(jsonschema.ValidationError):
        js_validate({**ms_result_ok(), "rating": 1}, f"{MS_RESULT_VERSION}.schema.json")
    with pytest.raises(jsonschema.ValidationError):
        js_validate({**ds_envelope(), "extra": 1}, f"{DS_ENVELOPE_VERSION}.schema.json")


# --- build_ms_result -------------------------------------------------------------------------


def _pred(
    task: Task, label: Any, proba: dict[str, float], conf: float, raw: Any = None
) -> Prediction:
    return Prediction(task=task, label=label, probabilities=proba, confidence=conf, raw_label=raw)


def _model_ok() -> ModelResult:
    return ModelResult(
        task=Task.DIRECTION_STATE,
        symbol=Symbol("BTCUSDT"),
        timeframe=Timeframe.M1,
        window_end_ts=TS,
        generated_at=GEN,
        status=ResultStatus.OK,
        reason=None,
        prediction=_pred(
            Task.DIRECTION_STATE,
            DirectionState.BUY_HOLD,
            {"SELL_HOLD": 0.08, "NEUTRAL": 0.21, "BUY_HOLD": 0.71},
            0.71,
            DirectionState.BUY_HOLD,
        ),
        model_version=ModelVersion("ds-1m-a1"),
        feature_schema_hash="abc",
        price=97005.0,
        latency_ms=7.4,
    )


def _model_no_signal() -> ModelResult:
    return ModelResult(
        task=Task.TURN_DETECTION,
        symbol=Symbol("BTCUSDT"),
        timeframe=Timeframe.M1,
        window_end_ts=TS,
        generated_at=GEN,
        status=ResultStatus.NO_SIGNAL,
        reason=ReasonCode.GAP,
        prediction=None,
        model_version=None,
    )


def _decision() -> DecisionResult:
    return DecisionResult(
        symbol=Symbol("BTCUSDT"),
        timeframe=Timeframe.M1,
        window_end_ts=TS,
        generated_at=GEN,
        status=ResultStatus.OK,
        reason=None,
        prediction=_pred(
            Task.DECISION,
            DecisionSignal.BUY,
            {"SELL": 0.1, "NO_SIGNAL": 0.2, "BUY": 0.7},
            0.7,
        ),
        model_version=ModelVersion("dec-1"),
        price=97005.0,
        inputs=(
            DecisionInput(
                task=Task.TURN_DETECTION,
                timeframe=Timeframe.M1,
                window_end_ts=TS,
                available_at=TS + dt.timedelta(seconds=1),
                model_version=ModelVersion("td-1"),
                label=TurnSignal.TURN_UP,
                probabilities={"TURN_DOWN": 0.1, "NO_TURN": 0.2, "TURN_UP": 0.7},
                stale=False,
                missing=False,
            ),
            DecisionInput(
                task=Task.DIRECTION_STATE,
                timeframe=Timeframe.M1,
                window_end_ts=TS,
                available_at=TS,
                model_version=ModelVersion("ds-1m-a1"),
                label=None,
                probabilities=None,
                stale=False,
                missing=True,
            ),
        ),
    )


@pytest.mark.parametrize("make", [_model_ok, _model_no_signal, _decision])
def test_build_ms_result_round_trip(make: Any) -> None:
    result = make()
    built = build_ms_result(result, processing_id=PID)
    assert built.schema_version == "ms-result.v1"
    assert built.processing_id == PID
    reparsed = MsResult.model_validate_json(built.model_dump_json())
    assert reparsed == built
    wire = json.loads(built.model_dump_json())
    js_validate(wire, f"{MS_RESULT_VERSION}.schema.json")
    original = to_json_dict(result)
    wire.pop("schema_version")
    wire.pop("processing_id")
    wire.setdefault("inputs", [])
    original.setdefault("inputs", [])
    assert wire == original


# --- экспорт схем и дрейф ------------------------------------------------------------------


def test_export_json_schemas_deterministic_and_named() -> None:
    first = export_json_schemas()
    assert first == export_json_schemas()
    assert set(first) == {
        "ds-window-envelope.v1.schema.json",
        "ms-result.v1.schema.json",
        "mifi-signal.v0.schema.json",
    }
    for name, text in first.items():
        parsed = json.loads(text)
        version = name.removesuffix(".schema.json")
        assert parsed["$id"] == version
        assert parsed["title"] == version
        assert text.endswith("}\n")
        assert text == json.dumps(parsed, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def test_contract_schemas_match_models_on_disk() -> None:
    for name, text in export_json_schemas().items():
        path = CONTRACTS_DIR / name
        assert path.is_file(), f"{path} missing; run `make contracts`"
        assert path.read_bytes() == text.encode("utf-8"), (
            f"{name} drifted from the pydantic models; run `make contracts`"
        )


def test_no_stray_schema_files_on_disk() -> None:
    on_disk = {p.name for p in CONTRACTS_DIR.glob("*.schema.json")}
    assert on_disk == set(export_json_schemas()), (
        "stray or missing schema files; run `make contracts`"
    )


def test_exported_schemas_declare_dialect_and_description() -> None:
    for text in export_json_schemas().values():
        parsed = json.loads(text)
        assert parsed["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert "contract.py" in parsed["description"]


def test_enum_values_in_schema_match_core() -> None:
    ms = schema(f"{MS_RESULT_VERSION}.schema.json")
    assert set(ms["$defs"]["ReasonCode"]["enum"]) == {r.value for r in ReasonCode}
    assert set(ms["$defs"]["Task"]["enum"]) == {t.value for t in Task}
