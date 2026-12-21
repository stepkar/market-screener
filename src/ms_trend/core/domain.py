"""Внутренние доменные объекты."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING

from ms_trend.core.types import (
    DecisionSignal,
    DirectionState,
    ResultStatus,
    Task,
    TurnSignal,
    class_names,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from enum import IntEnum

    from ms_trend.core.types import ModelVersion, ReasonCode, Symbol, Timeframe

Label = DirectionState | TurnSignal | DecisionSignal

_PROBA_TOL = 1e-6


def _in_unit(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        msg = f"expected a real number, got {type(value).__name__}"
        raise ValueError(msg)  # контракт на уровне значения, по спецификации ValueError
    number = float(value)
    return math.isfinite(number) and 0.0 <= number <= 1.0


def _require_real(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        msg = f"{name} must be a real number, got {type(value).__name__}"
        raise ValueError(msg)  # контракт на уровне значения, по спецификации ValueError


def _require_utc(name: str, value: dt.datetime) -> None:
    offset = value.utcoffset()
    if value.tzinfo is None or offset is None:
        msg = f"{name} must be timezone-aware"
        raise ValueError(msg)
    if offset != dt.timedelta(0):
        msg = f"{name} must be in UTC (offset 0)"
        raise ValueError(msg)


def _iso(value: dt.datetime) -> str:
    return value.astimezone(dt.UTC).isoformat().replace("+00:00", "Z")


def _label_name(label: IntEnum | None) -> str | None:
    return None if label is None else str(label.name)


def _check_probabilities(names: tuple[str, ...], probabilities: Mapping[str, float]) -> None:
    if set(probabilities) != set(names) or len(probabilities) != len(names):
        msg = f"probabilities must have exactly the keys {names}"
        raise ValueError(msg)
    if not all(_in_unit(p) for p in probabilities.values()):
        msg = "probabilities values must be finite and in [0, 1]"
        raise ValueError(msg)
    if abs(sum(probabilities.values()) - 1.0) > _PROBA_TOL:
        msg = "probabilities must sum to 1"
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Prediction:
    """Предсказание класса для одной задачи."""

    task: Task
    label: Label
    probabilities: Mapping[str, float]
    confidence: float
    abstained: bool = False
    raw_label: Label | None = None

    def __post_init__(self) -> None:
        classes = self.task.classes
        if not isinstance(self.label, classes):
            msg = f"label must be a {classes.__name__} for task {self.task.value}"
            raise ValueError(msg)  # контракт на уровне значения, по спецификации ValueError
        names = class_names(classes)
        _check_probabilities(names, self.probabilities)
        if not _in_unit(self.confidence):
            msg = "confidence must be in [0, 1]"
            raise ValueError(msg)
        if self.raw_label is not None and not isinstance(self.raw_label, classes):
            msg = f"raw_label must be a {classes.__name__}"
            raise ValueError(msg)  # контракт на уровне значения, по спецификации ValueError
        object.__setattr__(
            self,
            "probabilities",
            MappingProxyType({n: float(self.probabilities[n]) for n in names}),
        )
        object.__setattr__(self, "confidence", float(self.confidence))

    @property
    def code(self) -> int:
        """Целочисленный код метки."""
        return int(self.label)


def _check_result(  # noqa: PLR0913  # общие инварианты для обоих типов результата
    *,
    model_version: ModelVersion | None,
    task: Task,
    window_end_ts: dt.datetime,
    generated_at: dt.datetime,
    status: ResultStatus,
    reason: ReasonCode | None,
    prediction: Prediction | None,
    price: float | None,
    latency_ms: float | None,
) -> None:
    _require_utc("window_end_ts", window_end_ts)
    _require_utc("generated_at", generated_at)
    if status is ResultStatus.OK:
        if prediction is None or reason is not None:
            msg = "OK result requires a prediction and no reason"
            raise ValueError(msg)
        if model_version is None:
            msg = "OK result requires a model_version"
            raise ValueError(msg)
    elif prediction is not None or reason is None:
        msg = "NO_SIGNAL result requires a reason and no prediction"
        raise ValueError(msg)
    if prediction is not None and prediction.task != task:
        msg = "prediction.task must equal result task"
        raise ValueError(msg)
    if price is not None:
        _require_real("price", price)
    if latency_ms is not None:
        _require_real("latency_ms", latency_ms)
    if price is not None and not (math.isfinite(price) and price > 0):
        msg = "price must be positive and finite"
        raise ValueError(msg)
    if latency_ms is not None and not (math.isfinite(latency_ms) and latency_ms >= 0):
        msg = "latency_ms must be >= 0 and finite"
        raise ValueError(msg)


def _coerce_floats(result: ModelResult | DecisionResult) -> None:
    """Привести numpy-скаляры в ``price`` и ``latency_ms`` к обычным Python ``float``."""
    if result.price is not None:
        object.__setattr__(result, "price", float(result.price))
    if result.latency_ms is not None:
        object.__setattr__(result, "latency_ms", float(result.latency_ms))


@dataclass(frozen=True, slots=True)
class ModelResult:
    """Результат одной модельной задачи для конкретного тикера и окна."""

    task: Task
    symbol: Symbol
    timeframe: Timeframe
    window_end_ts: dt.datetime
    generated_at: dt.datetime
    status: ResultStatus
    reason: ReasonCode | None
    prediction: Prediction | None
    model_version: ModelVersion | None
    feature_schema_hash: str | None = None
    price: float | None = None
    latency_ms: float | None = None

    def __post_init__(self) -> None:
        if self.task is Task.DECISION:
            msg = "ModelResult task must not be DECISION; use DecisionResult"
            raise ValueError(msg)
        _check_result(
            task=self.task,
            model_version=self.model_version,
            window_end_ts=self.window_end_ts,
            generated_at=self.generated_at,
            status=self.status,
            reason=self.reason,
            prediction=self.prediction,
            price=self.price,
            latency_ms=self.latency_ms,
        )
        _coerce_floats(self)


@dataclass(frozen=True, slots=True)
class DecisionInput:
    """Выход одной модели, поступающий на вход слоя принятия решений."""

    task: Task
    timeframe: Timeframe
    window_end_ts: dt.datetime
    available_at: dt.datetime
    model_version: ModelVersion
    label: DirectionState | TurnSignal | DecisionSignal | None
    probabilities: Mapping[str, float] | None
    stale: bool
    missing: bool

    def __post_init__(self) -> None:
        _require_utc("window_end_ts", self.window_end_ts)
        _require_utc("available_at", self.available_at)
        classes = self.task.classes
        if self.label is not None and not isinstance(self.label, classes):
            msg = f"label must be a {classes.__name__} for task {self.task.value}"
            raise ValueError(msg)
        if (self.label is None) != (self.probabilities is None):
            msg = "label and probabilities must be both set or both None"
            raise ValueError(msg)
        if self.missing != (self.label is None):
            msg = "missing must be true exactly when label is None"
            raise ValueError(msg)
        if self.probabilities is not None:
            names = class_names(classes)
            _check_probabilities(names, self.probabilities)
            object.__setattr__(
                self,
                "probabilities",
                MappingProxyType({n: float(self.probabilities[n]) for n in names}),
            )


@dataclass(frozen=True, slots=True)
class DecisionResult:
    """Результат задачи принятия решений; ``task`` всегда ``DECISION``."""

    symbol: Symbol
    timeframe: Timeframe
    window_end_ts: dt.datetime
    generated_at: dt.datetime
    status: ResultStatus
    reason: ReasonCode | None
    prediction: Prediction | None
    model_version: ModelVersion | None
    feature_schema_hash: str | None = None
    price: float | None = None
    latency_ms: float | None = None
    inputs: tuple[DecisionInput, ...] = ()

    def __post_init__(self) -> None:
        _check_result(
            task=Task.DECISION,
            model_version=self.model_version,
            window_end_ts=self.window_end_ts,
            generated_at=self.generated_at,
            status=self.status,
            reason=self.reason,
            prediction=self.prediction,
            price=self.price,
            latency_ms=self.latency_ms,
        )
        _coerce_floats(self)

    @property
    def task(self) -> Task:
        """Всегда возвращает ``Task.DECISION``."""
        return Task.DECISION


def _input_to_json(item: DecisionInput) -> dict[str, object]:
    return {
        "task": item.task.value,
        "timeframe": item.timeframe.value,
        "window_end_ts": _iso(item.window_end_ts),
        "available_at": _iso(item.available_at),
        "model_version": str(item.model_version),
        "label": _label_name(item.label),
        "probabilities": None if item.probabilities is None else dict(item.probabilities),
        "stale": item.stale,
        "missing": item.missing,
    }


def _prediction_to_json(pred: Prediction) -> dict[str, object]:
    return {
        "code": pred.code,
        "label": pred.label.name,
        "probabilities": dict(pred.probabilities),
        "confidence": pred.confidence,
        "abstained": pred.abstained,
        "raw_label": _label_name(pred.raw_label),
    }


def to_json_dict(result: ModelResult | DecisionResult) -> dict[str, object]:
    """Словарь результата для сериализации в JSON: метки по имени, время в ISO-8601 с ``Z``.

    ``model.name`` всегда равно ``task.value`` (задача задаёт слот модели); ``model`` равно
    ``None`` только когда не заданы ни версия модели, ни хеш схемы фич.
    """
    model: dict[str, object] | None = None
    if result.model_version is not None or result.feature_schema_hash is not None:
        model = {
            "name": result.task.value,
            "version": None if result.model_version is None else str(result.model_version),
            "feature_schema_hash": result.feature_schema_hash,
        }
    out: dict[str, object] = {
        "task": result.task.value,
        "symbol": str(result.symbol),
        "timeframe": result.timeframe.value,
        "window_end_ts": _iso(result.window_end_ts),
        "generated_at": _iso(result.generated_at),
        "status": result.status.value,
        "reason": None if result.reason is None else result.reason.value,
        "model": model,
        "prediction": None if result.prediction is None else _prediction_to_json(result.prediction),
        "price": result.price,
        "latency_ms": result.latency_ms,
    }
    if isinstance(result, DecisionResult):
        out["inputs"] = [_input_to_json(i) for i in result.inputs]
    return out
