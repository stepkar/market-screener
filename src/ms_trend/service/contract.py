"""Wire-contract models of the inference service (pydantic v2 boundary models).

Two versioned contracts live here:

* ``model-window-64x6-v1`` — input window envelope published by the customer (camelCase wire
  names; the file name keeps the historical ``ds-window-envelope.v1``).
* ``ms-result.v1`` — output message, one per task (snake_case wire names, architecture 11.5).

Models are structural only for the DS envelope: semantic window checks (shape, column order,
timestamp spacing) belong to the window validator, not here.

Invariants of ``ms-result.v1`` that JSON Schema cannot express and that are enforced only by
the validators in this module (the reference implementation):

* ``status == OK`` requires a prediction, no reason and ``model.version``; ``NO_SIGNAL`` requires
  a reason and no prediction;
* ``model.name == task``;
* ``prediction.label`` / ``raw_label`` are class names of ``task``; ``prediction.code`` equals
  the class code of ``label``;
* ``prediction.probabilities`` has exactly the class names of ``task`` as keys and sums to 1
  (tolerance 1e-6);
* ``ResultInput`` with a ``task``: ``label`` is a class name of that task, ``missing`` is true
  exactly when ``label`` is null, ``label`` and ``probabilities`` are both set or both null,
  and the probabilities follow the same key / sum rules;
* timestamps are timezone-aware.

Deliberate choices:

* Non-UTC offsets (e.g. ``+03:00``) are accepted and normalized to the same instant in UTC on
  output (``...Z``); inputs are not rejected for their offset.
* Output datetimes keep microseconds when present (``05.120000Z``, not the spec example's
  ``05.120Z``); both parse to the same instant.
* Numeric, integer and boolean fields are strict (no string -> number, float -> int or
  bool -> int coercion); float fields still accept JSON integers.
* DS models validate by alias only (``pointsCollected``, not ``points_collected``).
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Annotated, Final, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    StrictBool,
    StrictFloat,
    StrictInt,
    model_validator,
)

from ms_trend.core.domain import DecisionResult, ModelResult, to_json_dict
from ms_trend.core.types import (
    ReasonCode,
    ResultStatus,
    Task,
    Timeframe,
    WindowState,
    class_names,
)

DS_ENVELOPE_VERSION: Final = "ds-window-envelope.v1"
DS_CONTRACT_VERSION: Final = "model-window-64x6-v1"
MS_RESULT_VERSION: Final = "ms-result.v1"
MIFI_SIGNAL_VERSION: Final = "mifi-signal.v0"

_PROBA_TOL: Final = 1e-6


def _serialize_utc(value: dt.datetime) -> str:
    return value.astimezone(dt.UTC).isoformat().replace("+00:00", "Z")


UtcDatetime = Annotated[
    AwareDatetime,
    PlainSerializer(_serialize_utc, return_type=str, when_used="json"),
]
Probability = Annotated[StrictFloat, Field(ge=0.0, le=1.0)]
_SCHEMA_DIALECT: Final = "https://json-schema.org/draft/2020-12/schema"
_SCHEMA_DESCRIPTION: Final = (
    "Structural contract. Semantic invariants (status/prediction consistency, label and "
    "probability checks, model name) are enforced by the reference implementation "
    "(see ms_trend/service/contract.py)."
)
_MIFI_DESCRIPTION: Final = (
    "DRAFT compatibility view of ms-result.v1 with the customer's field names, until the "
    "organizer's final output contract. Only OK direction-state results exist in this format; "
    "turn fields are null (turn detection is not delivered). state_probabilities has exactly "
    "the keys SELL_HOLD, NEUTRAL, BUY_HOLD and sums to 1 (checked by ms_trend/service/contract.py)."
)


class _ContractModel(BaseModel):
    """Common base: immutable, no unknown fields, no NaN/inf."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_by_alias=True,
        validate_by_name=False,
        serialize_by_alias=True,
    )


# --- ds-window-envelope.v1 -------------------------------------------------------------------


class DsWindowItem(_ContractModel):
    """One symbol window of the DS envelope."""

    symbol: str = Field(min_length=1)
    state: WindowState
    reason: str | None
    points_collected: StrictInt = Field(alias="pointsCollected", ge=0)
    expected_points: StrictInt = Field(alias="expectedPoints", ge=0)
    window_start_timestamp: StrictInt = Field(alias="windowStartTimestamp")
    window_end_timestamp: StrictInt = Field(alias="windowEndTimestamp")
    features: list[list[StrictFloat]]


class DsWindowEnvelope(_ContractModel):
    """Input envelope ``model-window-64x6-v1``."""

    contract_version: Literal["model-window-64x6-v1"] = Field(alias="contractVersion")
    timeframe: Timeframe
    lookback_steps: StrictInt = Field(alias="lookbackSteps", ge=1)
    feature_columns: list[str] = Field(alias="featureColumns")
    generated_at: UtcDatetime = Field(alias="generatedAt")
    items: list[DsWindowItem]


# --- ms-result.v1 ----------------------------------------------------------------------------


def _check_probabilities(names: tuple[str, ...], probabilities: dict[str, float]) -> None:
    if set(probabilities) != set(names):
        msg = f"probabilities must have exactly the keys {names}"
        raise ValueError(msg)
    if abs(sum(probabilities.values()) - 1.0) > _PROBA_TOL:
        msg = "probabilities must sum to 1"
        raise ValueError(msg)


class ResultModelInfo(_ContractModel):
    """Model that produced the result."""

    name: str
    version: str | None
    feature_schema_hash: str | None


class ResultPrediction(_ContractModel):
    """Class prediction; labels are enum member names."""

    code: StrictInt
    label: str
    probabilities: dict[str, Probability]
    confidence: Probability
    abstained: StrictBool
    raw_label: str | None

    @model_validator(mode="after")
    def _check_probabilities_sum(self) -> ResultPrediction:
        if abs(sum(self.probabilities.values()) - 1.0) > _PROBA_TOL:
            msg = "probabilities must sum to 1"
            raise ValueError(msg)
        return self


class ResultInput(_ContractModel):
    """One input of a result; decision inputs carry the full model-output snapshot."""

    timeframe: Timeframe
    window_end_ts: UtcDatetime
    available_at: UtcDatetime
    task: Task | None = None
    model_version: str | None = None
    label: str | None = None
    probabilities: dict[str, Probability] | None = None
    stale: StrictBool = False
    missing: StrictBool = False

    @model_validator(mode="after")
    def _check_task_invariants(self) -> ResultInput:
        if self.task is None:
            return self
        names = class_names(self.task.classes)
        if self.label is not None and self.label not in names:
            msg = f"input label must be one of {names}"
            raise ValueError(msg)
        if self.missing != (self.label is None):
            msg = "input missing must be true exactly when label is null"
            raise ValueError(msg)
        if (self.label is None) != (self.probabilities is None):
            msg = "input label and probabilities must be both set or both null"
            raise ValueError(msg)
        if self.probabilities is not None:
            _check_probabilities(names, self.probabilities)
        return self


class MsResult(_ContractModel):
    """Output message ``ms-result.v1``."""

    schema_version: Literal["ms-result.v1"]
    processing_id: str
    task: Task
    symbol: str = Field(min_length=1)
    timeframe: Timeframe
    window_end_ts: UtcDatetime
    generated_at: UtcDatetime
    status: ResultStatus
    reason: ReasonCode | None
    model: ResultModelInfo | None
    prediction: ResultPrediction | None
    price: StrictFloat | None = Field(gt=0)
    inputs: list[ResultInput] = Field(default_factory=list)
    latency_ms: StrictFloat | None = Field(ge=0)

    @model_validator(mode="after")
    def _check_status(self) -> MsResult:
        if self.status is ResultStatus.OK:
            if self.prediction is None or self.reason is not None:
                msg = "OK result requires a prediction and no reason"
                raise ValueError(msg)
            if self.model is None or self.model.version is None:
                msg = "OK result requires model.version"
                raise ValueError(msg)
        elif self.prediction is not None or self.reason is None:
            msg = "NO_SIGNAL result requires a reason and no prediction"
            raise ValueError(msg)
        if self.model is not None and self.model.name != self.task.value:
            msg = "model.name must equal task"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _check_prediction(self) -> MsResult:
        pred = self.prediction
        if pred is None:
            return self
        names = class_names(self.task.classes)
        if pred.label not in names:
            msg = f"label must be one of {names}"
            raise ValueError(msg)
        if pred.raw_label is not None and pred.raw_label not in names:
            msg = f"raw_label must be one of {names}"
            raise ValueError(msg)
        if set(pred.probabilities) != set(names):
            msg = f"probabilities must have exactly the keys {names}"
            raise ValueError(msg)
        if pred.code != int(self.task.classes[pred.label]):
            msg = "prediction.code does not match prediction.label"
            raise ValueError(msg)
        return self


# --- mifi-signal.v0 (draft compatibility view of ms-result.v1) ---------------------------------


class MifiSignal(_ContractModel):
    """Draft output view ``mifi-signal.v0`` (customer field names; only ``OK`` results exist).

    ``predicted_turn_event`` / ``event_probabilities`` are always null: turn detection is not
    delivered. ``predicted_turn_state`` carries the direction-state class name (the customer's
    naming, not ours).
    """

    contract_version: Literal["mifi-signal.v0"]
    processing_id: str
    generated_at: UtcDatetime
    status: Literal["OK"]
    symbol: str = Field(min_length=1)
    window_end_timestamp: StrictInt = Field(alias="windowEndTimestamp")
    predicted_turn_event: None
    event_probabilities: None
    predicted_turn_state: Literal["SELL_HOLD", "NEUTRAL", "BUY_HOLD"]
    state_probabilities: dict[str, Probability]
    model_version: str
    feature_schema_version: str | None

    @model_validator(mode="after")
    def _check_probabilities_keys(self) -> MifiSignal:
        _check_probabilities(class_names(Task.DIRECTION_STATE.classes), self.state_probabilities)
        return self


def build_ms_result(result: ModelResult | DecisionResult, *, processing_id: str) -> MsResult:
    """Convert an internal result to its ``ms-result.v1`` wire model."""
    payload = to_json_dict(result)
    payload["schema_version"] = MS_RESULT_VERSION
    payload["processing_id"] = processing_id
    return MsResult.model_validate(payload)


def _schema_text(
    model: type[BaseModel], version: str, description: str = _SCHEMA_DESCRIPTION
) -> str:
    schema = model.model_json_schema(by_alias=True, mode="validation")
    schema["$schema"] = _SCHEMA_DIALECT
    schema["$id"] = version
    schema["description"] = description
    schema["title"] = version
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def export_json_schemas() -> dict[str, str]:
    """Deterministic JSON Schema text per contract file name."""
    return {
        f"{DS_ENVELOPE_VERSION}.schema.json": _schema_text(DsWindowEnvelope, DS_ENVELOPE_VERSION),
        f"{MS_RESULT_VERSION}.schema.json": _schema_text(MsResult, MS_RESULT_VERSION),
        f"{MIFI_SIGNAL_VERSION}.schema.json": _schema_text(
            MifiSignal, MIFI_SIGNAL_VERSION, _MIFI_DESCRIPTION
        ),
    }
