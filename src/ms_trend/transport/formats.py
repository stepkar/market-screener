"""Выходные форматы: ``ms-result.v1`` (внутренний канонический) и ``mifi-signal.v0`` (черновик).

Формат — это представление канонического результата, которое применяется только при выходе
сообщения из процесса (в публикаторах). Хранилище состояния, строки outbox и заголовок
``Idempotency-Key`` всегда используют ``ms-result.v1``, поэтому смена формата никогда не меняет
ключ и не приводит к повторной доставке результата.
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
    """JSON-объект ``mifi-signal.v0`` для ``OK``-результата направления, иначе ``None``.

    ``None`` означает «не публиковать в этом формате»: результаты ``NO_SIGNAL`` (warmup,
    отклонённые или сбойные окна) и задачи, отличные от ``direction_state``, не имеют
    представления. Предсказание с воздержанием — это ``OK``-результат с классом ``NEUTRAL``,
    который отображается как есть. Поля разворота остаются ``null``: детекция разворотов не
    поставляется, ``NO_TURN`` никогда не подделывается.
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
    """JSON-текст ``result`` в формате ``output_format``; ``None`` — публиковать нечего."""
    if output_format == MS_RESULT_VERSION:
        return result.model_dump_json()
    if output_format == MIFI_SIGNAL_VERSION:
        payload = to_mifi_signal(result)
        if payload is None:
            return None
        return json.dumps(payload, separators=(",", ":"))
    msg = f"unknown output format: {output_format}"
    raise ValueError(msg)
