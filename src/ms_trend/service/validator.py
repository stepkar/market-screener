"""Валидатор окон в режиме fail-closed.

Работает напрямую с сырым payload, минуя Pydantic-модели: контракт проверяет только структуру и
отбрасывает ``NaN`` / ``Infinity`` раньше, чем семантические проверки смогли бы сопоставить им
коды причин.

Порядок проверок для каждого элемента (побеждает первая ошибка): state, schema, shape,
finiteness, values, symbol, gap, unclosed bar, staleness, duplicate. Из
:meth:`WindowValidator.validate_envelope` не вылетает ни одно исключение; любая внутренняя
неожиданность даёт вердикт ``SCHEMA_ERROR``.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, TypeGuard

from ms_trend.core.types import (
    ALL_SYMBOLS,
    DS_COLUMNS,
    LOOKBACK_STEPS,
    ReasonCode,
    Timeframe,
    WindowState,
)
from ms_trend.service.adapter import ValidatedWindow, to_validated_window
from ms_trend.service.contract import DS_CONTRACT_VERSION

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from ms_trend.core.protocols import Clock

_SUPPORTED_TIMEFRAME: Final = Timeframe.M1
_STEP_MS: Final = _SUPPORTED_TIMEFRAME.minutes * 60_000
_EPOCH: Final = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_US: Final = dt.timedelta(microseconds=1)
_CONTRACT_VERSION: Final = DS_CONTRACT_VERSION
_ENVELOPE_KEYS: Final = frozenset(
    {"contractVersion", "timeframe", "lookbackSteps", "featureColumns", "generatedAt", "items"}
)
_REASON_DETAIL_MAX: Final = 64
_SYMBOL_LOG_MAX: Final = 32
_ITEM_KEYS: Final = frozenset(
    {
        "symbol",
        "state",
        "reason",
        "pointsCollected",
        "expectedPoints",
        "windowStartTimestamp",
        "windowEndTimestamp",
        "features",
    }
)
_RD_PROVENANCE: Final = "rdProvenance"
_ITEM_KEYS_WITH_PROVENANCE: Final = _ITEM_KEYS | {_RD_PROVENANCE}
_COL: Final = {name: i for i, name in enumerate(DS_COLUMNS)}


@dataclass(frozen=True, slots=True)
class WindowKey:
    """Идентификатор окна для проверки идемпотентности."""

    symbol: str
    timeframe: str
    window_end_ts_ms: int


@dataclass(frozen=True, slots=True, eq=False)
class WindowVerdict:
    """Исход проверки одного элемента: ``ok`` либо ``reason``; ``window`` задан при ``ok``."""

    item_index: int
    symbol: str | None
    ok: bool
    reason: ReasonCode | None
    detail: str | None
    key: WindowKey | None
    window: ValidatedWindow | None

    def __post_init__(self) -> None:
        if self.ok == (self.reason is not None):
            msg = "verdict must be either ok or carry a reason"
            raise ValueError(msg)
        if self.ok != (self.window is not None):
            msg = "window must be set iff verdict is ok"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class EnvelopeVerdict:
    """Вердикты всего конверта; ``envelope_reason`` задан, если payload непригоден."""

    envelope_reason: ReasonCode | None
    verdicts: tuple[WindowVerdict, ...]


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _provenance_problem(provenance: object, rows: int) -> str | None:
    """Структура опционального ``rdProvenance``: по записи на строку; не вход модели."""
    if not isinstance(provenance, list):
        return "rdProvenance is not a list"
    if len(provenance) != rows:
        return f"rdProvenance has {len(provenance)} entries for {rows} rows"
    for index, entry in enumerate(provenance):
        if not isinstance(entry, Mapping):
            return f"rdProvenance[{index}] is not an object"
        if not isinstance(entry.get("observationMode"), str) or not isinstance(
            entry.get("rdVersion"), str
        ):
            return f"rdProvenance[{index}]: observationMode/rdVersion must be strings"
        if not _is_int(entry.get("availableAt")):
            return f"rdProvenance[{index}]: availableAt is not an integer"
    return None


def _is_aware_iso(value: object) -> dt.datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = dt.datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed


def _finite_number(cell: object) -> float | None:
    if isinstance(cell, bool) or not isinstance(cell, int | float):
        return None
    try:
        value = float(cell)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _to_matrix(features: list[Any]) -> tuple[list[list[float]], str | None]:
    matrix: list[list[float]] = []
    for row_index, row in enumerate(features):
        values: list[float] = []
        for col_index, cell in enumerate(row):
            number = _finite_number(cell)
            if number is None:
                return [], f"row {row_index}, column {col_index}: not a finite number"
            values.append(number)
        matrix.append(values)
    return matrix, None


def is_log_safe_symbol(symbol: str) -> bool:
    """True для короткого печатного символа без пробелов (безопасно для логов при wildcard)."""
    return (
        0 < len(symbol) <= _SYMBOL_LOG_MAX
        and symbol.isprintable()
        and not any(ch.isspace() for ch in symbol)
    )


def _warmup_detail(reason: object) -> str:
    """Причина WARMUP от заказчика как ограниченная печатная строка (неизвестные сохраняются)."""
    if not isinstance(reason, str) or not reason:
        return "window is warming up"
    text = "".join(ch if ch.isprintable() else "?" for ch in reason)[:_REASON_DETAIL_MAX]
    return f"window is warming up: {text}"


def _bad(
    index: int,
    symbol: str | None,
    reason: ReasonCode,
    detail: str,
    key: WindowKey | None = None,
) -> WindowVerdict:
    return WindowVerdict(index, symbol, False, reason, detail, key, None)


def _readable_key(item: Mapping[str, Any], payload: Mapping[str, Any]) -> WindowKey | None:
    """Попытка собрать идентификатор окна из сырых полей; ``None``, если типы некорректны."""
    symbol = item.get("symbol")
    timeframe = payload.get("timeframe")
    end = item.get("windowEndTimestamp")
    if not isinstance(symbol, str) or not symbol or not isinstance(timeframe, str):
        return None
    if not _is_int(end):
        return None
    return WindowKey(symbol, timeframe, end)


class WindowValidator:
    """Stateless-валидатор конвертов окон DS (проверка дубликатов передаётся хуком)."""

    def __init__(  # noqa: PLR0913 # явная передача параметров через keyword-only
        self,
        *,
        allowed_symbols: Collection[str],
        max_staleness_s: float,
        clock: Clock,
        lookback_steps: int = LOOKBACK_STEPS,
        is_duplicate: Callable[[WindowKey], bool] | None = None,
        clock_skew_s: float = 0.0,
    ) -> None:
        if not math.isfinite(max_staleness_s) or max_staleness_s < 0:
            msg = "max_staleness_s must be finite and >= 0"
            raise ValueError(msg)
        if not math.isfinite(clock_skew_s) or clock_skew_s < 0:
            msg = "clock_skew_s must be finite and >= 0"
            raise ValueError(msg)
        if lookback_steps < 1:
            msg = "lookback_steps must be >= 1"
            raise ValueError(msg)
        self._allowed = frozenset(allowed_symbols)
        self._allow_all = ALL_SYMBOLS in self._allowed
        self._clock_skew_us = clock_skew_s * 1_000_000
        self._max_staleness_us = max_staleness_s * 1_000_000
        self._clock = clock
        self._lookback = lookback_steps
        self._is_duplicate = is_duplicate

    def validate_envelope(self, raw: bytes | str | Mapping[str, Any]) -> EnvelopeVerdict:
        """Провалидировать все элементы конверта; никогда не выбрасывает исключений."""
        try:
            return self._validate_envelope(raw)
        except Exception:  # fail-closed на любую неожиданность
            return EnvelopeVerdict(ReasonCode.SCHEMA_ERROR, ())

    def _validate_envelope(self, raw: bytes | str | Mapping[str, Any]) -> EnvelopeVerdict:
        payload: object = raw
        if isinstance(raw, bytes | str):
            payload = json.loads(raw)
        if not isinstance(payload, Mapping):
            return EnvelopeVerdict(ReasonCode.SCHEMA_ERROR, ())
        if payload.get("contractVersion") != _CONTRACT_VERSION:
            return EnvelopeVerdict(ReasonCode.SCHEMA_ERROR, ())
        items = payload.get("items")
        if not isinstance(items, list):
            return EnvelopeVerdict(ReasonCode.SCHEMA_ERROR, ())

        env_problem, generated_at = self._envelope_problem(payload)
        now_us = (self._clock.now() - _EPOCH) // _US  # единый момент времени для всего конверта
        verdicts: list[WindowVerdict] = []
        for index, item in enumerate(items):
            try:
                verdict = self._validate_item(
                    index, item, payload, env_problem, generated_at, now_us
                )
            except Exception:  # fail-closed на любую неожиданность
                verdict = self._internal_error(index, item, payload)
            verdicts.append(verdict)
        return EnvelopeVerdict(None, tuple(verdicts))

    @staticmethod
    def _internal_error(index: int, item: object, payload: Mapping[str, Any]) -> WindowVerdict:
        # Сохраняем всё, что удалось прочитать из идентификатора: аудит опирается на symbol/key.
        detail = "internal validation error"
        if not isinstance(item, Mapping):
            return _bad(index, None, ReasonCode.SCHEMA_ERROR, detail)
        raw_symbol = item.get("symbol")
        symbol = raw_symbol if isinstance(raw_symbol, str) else None
        return _bad(index, symbol, ReasonCode.SCHEMA_ERROR, detail, _readable_key(item, payload))

    def _envelope_problem(
        self, payload: Mapping[str, Any]
    ) -> tuple[str | None, dt.datetime | None]:
        if set(payload) != _ENVELOPE_KEYS:
            return "envelope keys mismatch", None
        if payload["timeframe"] != _SUPPORTED_TIMEFRAME.value or not isinstance(
            payload["timeframe"], str
        ):
            return "unsupported timeframe", None
        columns = payload["featureColumns"]
        if not isinstance(columns, list) or columns != list(DS_COLUMNS):
            return "featureColumns mismatch", None
        generated_at = _is_aware_iso(payload["generatedAt"])
        if generated_at is None:
            return "generatedAt is not an aware ISO datetime", None
        if not _is_int(payload["lookbackSteps"]):
            return "lookbackSteps is not an integer", None
        return None, generated_at

    def _validate_item(  # noqa: PLR0911, PLR0913, PLR0917 # цепочка проверок, первый отказ выходит
        self,
        index: int,
        item: object,
        payload: Mapping[str, Any],
        env_problem: str | None,
        generated_at: dt.datetime | None,
        now_us: int,
    ) -> WindowVerdict:
        if not isinstance(item, Mapping):
            return _bad(index, None, ReasonCode.SCHEMA_ERROR, "item is not an object")
        raw_symbol = item.get("symbol")
        symbol = raw_symbol if isinstance(raw_symbol, str) else None

        # 1. state важнее всего: не-READY элементы не содержат пригодных признаков.
        state = item.get("state")
        if state == WindowState.WARMUP.value:
            detail = _warmup_detail(item.get("reason"))
            return _bad(index, symbol, ReasonCode.WARMUP, detail, _readable_key(item, payload))
        if state == WindowState.NOT_READY.value:
            detail = "window is not ready"
            return _bad(index, symbol, ReasonCode.NOT_READY, detail, _readable_key(item, payload))
        if state != WindowState.READY.value:
            return _bad(index, symbol, ReasonCode.SCHEMA_ERROR, "invalid state")

        # 2. схема
        if env_problem is not None or generated_at is None:
            return _bad(index, symbol, ReasonCode.SCHEMA_ERROR, env_problem or "envelope invalid")
        item_problem = self._item_schema_problem(item)
        if item_problem is not None:
            return _bad(index, symbol, ReasonCode.SCHEMA_ERROR, item_problem)
        assert symbol is not None  # noqa: S101 # гарантировано проверкой схемы
        timeframe: str = payload["timeframe"]
        key = WindowKey(symbol, timeframe, item["windowEndTimestamp"])

        failure = self._semantic_failure(item, payload, symbol, key, now_us)
        if failure is not None:
            return WindowVerdict(index, symbol, False, failure[0], failure[1], key, None)
        try:
            window = to_validated_window(
                item, generated_at=generated_at, timeframe=timeframe, lookback_steps=self._lookback
            )
        except ValueError:
            detail = "window conversion failed"
            return WindowVerdict(index, symbol, False, ReasonCode.SCHEMA_ERROR, detail, key, None)
        return WindowVerdict(index, symbol, True, None, None, key, window)

    def _semantic_failure(  # noqa: PLR0911 # цепочка проверок, первый отказ выходит
        self,
        item: Mapping[str, Any],
        payload: Mapping[str, Any],
        symbol: str,
        key: WindowKey,
        now_us: int,
    ) -> tuple[ReasonCode, str] | None:
        """Проверки 3-9 в фиксированном порядке; побеждает первая ошибка."""
        features: list[Any] = item["features"]
        shape = self._shape_failure(payload["lookbackSteps"], features)
        if shape is not None:
            return ReasonCode.WRONG_SHAPE, shape
        matrix, non_finite = _to_matrix(features)
        if non_finite is not None:
            return ReasonCode.NON_FINITE, non_finite
        for row_index, values in enumerate(matrix):
            problem = self._row_problem(values)
            if problem is not None:
                return ReasonCode.INVALID_VALUES, f"row {row_index}: {problem}"
        if not self._allow_all and symbol not in self._allowed:
            return ReasonCode.UNKNOWN_SYMBOL, "symbol is not allowed"
        gap = self._gap_failure(item)
        if gap is not None:
            return ReasonCode.GAP, gap
        # Бар, открывшийся в windowEnd, закрывается в windowEnd + 1 мин; раньше он неполный.
        if now_us + self._clock_skew_us < (key.window_end_ts_ms + _STEP_MS) * 1000:
            return ReasonCode.UNCLOSED_BAR, "last bar is not closed yet"
        # Строгое ``>``: на границе окно ещё свежее. Будущие окна здесь не считаются stale.
        if now_us - key.window_end_ts_ms * 1000 > self._max_staleness_us:
            return ReasonCode.STALE, "window end is too old"
        if self._is_duplicate is not None and self._is_duplicate(key):
            return ReasonCode.DUPLICATE, "window already processed"
        return None

    def _shape_failure(self, lookback_steps: object, features: list[Any]) -> str | None:
        steps = self._lookback
        if lookback_steps != steps:
            return "lookbackSteps mismatch"
        if len(features) != steps:
            return f"features has {len(features)} rows"
        for row_index, row in enumerate(features):
            if not isinstance(row, list) or len(row) != len(DS_COLUMNS):
                return f"row {row_index}: wrong width"
        return None

    def _gap_failure(self, item: Mapping[str, Any]) -> str | None:
        # Только счётчики и границы; значения признаков для оценки непрерывности не используются.
        # Точка расширения: сейчас в контракте нет меток времени отдельных точек; если их добавят,
        # проверку непрерывности по ним нужно разместить здесь.
        collected: int = item["pointsCollected"]
        expected: int = item["expectedPoints"]
        if collected != self._lookback or expected != self._lookback:
            return f"pointsCollected={collected}, expectedPoints={expected}"
        span = item["windowEndTimestamp"] - item["windowStartTimestamp"]
        if span != (self._lookback - 1) * _STEP_MS:
            return "window bounds do not match lookback"
        return None

    @staticmethod
    def _item_schema_problem(item: Mapping[str, Any]) -> str | None:
        keys = set(item)
        if keys not in (_ITEM_KEYS, _ITEM_KEYS_WITH_PROVENANCE):
            return "item keys mismatch"
        symbol = item["symbol"]
        if not isinstance(symbol, str) or not symbol:
            return "symbol is not a non-empty string"
        reason = item["reason"]
        if reason is not None and not isinstance(reason, str):
            return "reason is not a string or null"
        for name in (
            "pointsCollected",
            "expectedPoints",
            "windowStartTimestamp",
            "windowEndTimestamp",
        ):
            if not _is_int(item[name]):
                return f"{name} is not an integer"
        if not isinstance(item["features"], list):
            return "features is not a list"
        return (
            _provenance_problem(item[_RD_PROVENANCE], len(item["features"]))
            if _RD_PROVENANCE in keys
            else None
        )

    @staticmethod
    def _row_problem(values: list[float]) -> str | None:
        o, h, low, c = (values[_COL[n]] for n in ("open", "high", "low", "close"))
        if min(o, h, low, c) <= 0:
            return "non-positive price"
        if values[_COL["volume"]] < 0:
            return "negative volume"
        if h < max(o, c):
            return "high < max(open, close)"
        if low > min(o, c):
            return "low > min(open, close)"
        return None
