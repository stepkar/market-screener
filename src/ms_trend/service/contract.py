"""Wire-contract models of the inference service (pydantic v2 boundary models).

Two versioned contracts live here:

* ``ds-window-envelope.v1`` — input window envelope (camelCase wire names, architecture 11.2).
* ``ms-result.v1`` — output message, one per task (snake_case wire names, architecture 11.5).

Models are structural only. Semantic window checks (shape, column order, timestamp spacing) are
done by the window validator, not here.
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
MS_RESULT_VERSION: Final = "ms-result.v1"

_PROBA_TOL: Final = 1e-6


def _serialize_utc(value: dt.datetime) -> str:
    return value.astimezone(dt.UTC).isoformat().replace("+00:00", "Z")


UtcDatetime = Annotated[
    AwareDatetime,
    PlainSerializer(_serialize_utc, return_type=str, when_used="json"),
]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class _ContractModel(BaseModel):
    """Common base: immutable, no unknown fields, no NaN/inf."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        populate_by_name=True,
        serialize_by_alias=True,
    )


# --- ds-window-envelope.v1 -------------------------------------------------------------------


class DsWindowItem(_ContractModel):
    """One symbol window of the DS envelope."""

    symbol: str = Field(min_length=1)
    state: WindowState
    reason: str | None
    point_count: int = Field(alias="pointCount", ge=0)
    window_start_timestamp: int = Field(alias="windowStartTimestamp")
    window_end_timestamp: int = Field(alias="windowEndTimestamp")
    features: list[list[float]]


class DsWindowEnvelope(_ContractModel):
    """Input envelope ``ds-window-envelope.v1``."""

    timeframe: Timeframe
    lookback_steps: int = Field(alias="lookbackSteps", ge=1)
    feature_columns: list[str] = Field(alias="featureColumns")
    generated_at: UtcDatetime = Field(alias="generatedAt")
    items: list[DsWindowItem]


# --- ms-result.v1 ----------------------------------------------------------------------------


class ResultModelInfo(_ContractModel):
    """Model that produced the result."""

    name: str
    version: str | None
    feature_schema_hash: str | None


class ResultPrediction(_ContractModel):
    """Class prediction; labels are enum member names."""

    code: int
    label: str
    probabilities: dict[str, Probability]
    confidence: Probability
    abstained: bool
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
    stale: bool = False
    missing: bool = False

    @model_validator(mode="after")
    def _check_label(self) -> ResultInput:
        if self.task is not None and self.label is not None:
            names = class_names(self.task.classes)
            if self.label not in names:
                msg = f"input label must be one of {names}"
                raise ValueError(msg)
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
    price: float | None = Field(gt=0)
    inputs: list[ResultInput] = Field(default_factory=list)
    latency_ms: float | None = Field(ge=0)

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


def build_ms_result(result: ModelResult | DecisionResult, *, processing_id: str) -> MsResult:
    """Convert an internal result to its ``ms-result.v1`` wire model."""
    payload = to_json_dict(result)
    payload["schema_version"] = MS_RESULT_VERSION
    payload["processing_id"] = processing_id
    return MsResult.model_validate(payload)


def _schema_text(model: type[BaseModel], version: str) -> str:
    schema = model.model_json_schema(by_alias=True, mode="validation")
    schema["$id"] = version
    schema["title"] = version
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def export_json_schemas() -> dict[str, str]:
    """Deterministic JSON Schema text per contract file name."""
    return {
        f"{DS_ENVELOPE_VERSION}.schema.json": _schema_text(DsWindowEnvelope, DS_ENVELOPE_VERSION),
        f"{MS_RESULT_VERSION}.schema.json": _schema_text(MsResult, MS_RESULT_VERSION),
    }
