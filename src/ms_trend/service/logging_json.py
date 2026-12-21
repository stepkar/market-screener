"""JSON-форматтер логов сервиса инференса.

Каждая строка — один JSON-объект с полями ``ts``, ``level``, ``event``, а при наличии в записи —
``symbol``, ``timeframe``, ``window_end_ts``, ``processing_id``, ``status``, ``reason``,
``latency_ms``, ``model_version``, а также длительностями этапов ``validate_ms``,
``features_ms``, ``predict_ms``, ``postprocess_ms``, ``other_ms`` (в сумме дают ``latency_ms``)
и ``publish_ms`` (выполняется после). Переданные форматтеру секреты маскируются.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import sys
from typing import Final

_HANDLER_NAME: Final = "ms_trend_service"
_NULL_HANDLER_NAME: Final = "ms_trend_null"
_PACKAGE_LOGGER: Final = "ms_trend"
_EXTRA_KEYS: Final = (
    "symbol",
    "timeframe",
    "window_end_ts",
    "processing_id",
    "status",
    "reason",
    "latency_ms",
    "model_version",
    "validate_ms",
    "features_ms",
    "predict_ms",
    "postprocess_ms",
    "other_ms",
    "publish_ms",
    "age_from_close_ms",
    "item_state",
    "rd_version",
    "rd_observation_mode",
    "rd_delay_ms",
    "rd_max_row_delay_ms",
    "http_status",
    "top_level_keys",
)
_REDACTED: Final = "***"


def redact_secrets(text: str, secrets: tuple[str, ...]) -> str:
    """Заменить каждый секрет (начиная с самых длинных) фиксированной заглушкой."""
    redacted = text
    for secret in sorted((item for item in secrets if item), key=len, reverse=True):
        redacted = redacted.replace(secret, _REDACTED)
        escaped = json.dumps(secret)[1:-1]
        if escaped != secret:
            redacted = redacted.replace(escaped, _REDACTED)
    return redacted


class JsonFormatter(logging.Formatter):
    """Один JSON-объект на запись; выводятся только разрешённые поля сервиса."""

    def __init__(self, secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._secrets = secrets

    def format(self, record: logging.LogRecord) -> str:
        """Сериализовать поля из белого списка записи ``record``."""
        payload: dict[str, object] = {
            "ts": _timestamp(record.created),
            "level": record.levelname,
            "event": _event(record),
        }
        extras = record.__dict__
        for key in _EXTRA_KEYS:
            if key in extras:
                payload[key] = _jsonable(extras[key])
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
        return redact_secrets(text, self._secrets)


def install_service_logging(level: str, log_format: str, secrets: tuple[str, ...]) -> None:
    """Подключить один обработчик сервиса к логгеру ``ms_trend``.

    Уровень самого логгера остаётся DEBUG, чтобы предупреждения библиотек доходили до корневого
    логгера (их перехватывают тесты). Уровень обработчика задаётся параметром ``level``.
    ``NullHandler`` на пустом корневом логгере не даёт last-resort обработчику писать вторую,
    не-JSON строку.
    """
    logger = logging.getLogger(_PACKAGE_LOGGER)
    logger.setLevel(logging.DEBUG)
    logger.propagate = True
    for handler in list(logger.handlers):
        if handler.get_name() == _HANDLER_NAME:
            logger.removeHandler(handler)
            handler.close()
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.setLevel(level.upper())
    if log_format == "json":
        handler.setFormatter(JsonFormatter(secrets))
    else:
        handler.setFormatter(_TextFormatter(secrets))
    logger.addHandler(handler)
    _silence_last_resort()


class _TextFormatter(logging.Formatter):
    def __init__(self, secrets: tuple[str, ...]) -> None:
        super().__init__("%(asctime)s %(levelname)s %(name)s: %(message)s")
        self._secrets = secrets

    def format(self, record: logging.LogRecord) -> str:
        return redact_secrets(super().format(record), self._secrets)


def _silence_last_resort() -> None:
    root = logging.getLogger()
    if any(handler.get_name() == _NULL_HANDLER_NAME for handler in root.handlers):
        return
    if root.handlers:
        return
    null = logging.NullHandler()
    null.set_name(_NULL_HANDLER_NAME)
    root.addHandler(null)


def _timestamp(created: float) -> str:
    stamp = dt.datetime.fromtimestamp(created, dt.UTC)
    return stamp.isoformat().replace("+00:00", "Z")


def _event(record: logging.LogRecord) -> str:
    event = record.__dict__.get("event")
    if isinstance(event, str):
        return event
    try:
        return record.getMessage()
    except (TypeError, ValueError):
        return str(record.msg)


def _jsonable(value: object) -> str | int | float | bool | None:
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return None
