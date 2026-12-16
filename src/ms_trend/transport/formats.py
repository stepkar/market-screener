"""Output formats: ``ms-result.v1`` (internal, canonical) and ``mifi-signal.v0`` (draft view).

The format is a VIEW of the canonical result, applied only when a message leaves the process
(publishers). The state store, the outbox rows and the ``Idempotency-Key`` always use
``ms-result.v1``, so switching the format never changes a key or re-delivers a result.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final

from ms_trend.core.types import ResultStatus, Task
from ms_trend.service.clock import datetime_to_ms
from ms_trend.service.contract import MIFI_SIGNAL_VERSION, MS_RESULT_VERSION, MifiSignal

if TYPE_CHECKING:
    from ms_trend.service.contract import MsResult

OUTPUT_FORMATS: Final = (MS_RESULT_VERSION, MIFI_SIGNAL_VERSION)


def to_mifi_signal(result: MsResult) -> dict[str, Any] | None:
    """``mifi-signal.v0`` JSON object of an ``OK`` direction result, else ``None``.

    ``None`` means "publish nothing in this format": ``NO_SIGNAL`` results (warm-up, rejected
    or failed windows) and tasks other than ``direction_state`` have no representation. An
    abstained prediction is an ``OK`` result with the ``NEUTRAL`` class and is mapped as is.
    Turn fields stay ``null``: turn detection is not delivered, ``NO_TURN`` is never faked.
    """
    if result.status is not ResultStatus.OK or result.task is not Task.DIRECTION_STATE:
        return None
    prediction = result.prediction
    model = result.model
    if prediction is None or model is None or model.version is None:
        return None
    signal = MifiSignal.model_validate(
        {
            "contract_version": MIFI_SIGNAL_VERSION,
            "processing_id": result.processing_id,
            "generated_at": result.generated_at,
            "status": "OK",
            "symbol": result.symbol,
            "windowEndTimestamp": datetime_to_ms(result.window_end_ts),
            "predicted_turn_event": None,
            "event_probabilities": None,
            "predicted_turn_state": prediction.label,
            "state_probabilities": dict(prediction.probabilities),
            "model_version": model.version,
            "feature_schema_version": model.feature_schema_hash,
        }
    )
    dumped: dict[str, Any] = signal.model_dump(mode="json")
    return dumped


def render_output(result: MsResult, output_format: str) -> str | None:
    """JSON text of ``result`` in ``output_format``; ``None`` = nothing to publish."""
    if output_format == MS_RESULT_VERSION:
        return result.model_dump_json()
    if output_format == MIFI_SIGNAL_VERSION:
        payload = to_mifi_signal(result)
        if payload is None:
            return None
        return json.dumps(payload, separators=(",", ":"))
    msg = f"unknown output format: {output_format}"
    raise ValueError(msg)
