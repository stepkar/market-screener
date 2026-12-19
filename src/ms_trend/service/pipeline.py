"""Inference pipeline: validate -> idempotency -> features -> model -> postprocess -> result.

Architecture 11.1, 11.3-11.5, ADR-8 (fail-closed). ``Pipeline.process`` never raises; every
failure becomes a ``NO_SIGNAL`` result (or, when the identity of an item is unreadable, an
outcome without a result) and is logged without any window values.

Decisions where the plan was ambiguous (all fail-closed):

* **One result per task per window.** ``ItemOutcome`` carries the task; with the default single
  task ``direction_state`` there is one outcome per envelope item.
* **Duplicate = stored result.** When the extended key (symbol, timeframe, window end, task,
  active ``model_version``) is already stored, ``ItemOutcome.result`` is the stored result
  unchanged (same ``processing_id``, ``generated_at``, ``latency_ms``), ``duplicate=True``,
  ``publish=False`` and ``ItemOutcome.reason`` is ``DUPLICATE`` (what ``fixtures/windows/EXPECTED``
  expects of the validator verdict) while ``result.status`` stays that of the original.
* **What is stored:** only ``OK`` results. ``MODEL_ERROR`` is never stored (a transient failure
  must not poison the window), nor are validator rejections, ``MODEL_UNAVAILABLE`` and
  ``MODEL_INCOMPATIBLE``. Their ``processing_id`` stays deterministic: ``uuid5`` of the key with
  the model version (``MODEL_ERROR``) or ``"none"`` (everything else).
* **Logs** never contain window values; a payload symbol is logged only if it is in the allowed
  set (capped at 32 chars), else a fixed placeholder.
* **Storage failure** (``StateError`` on read/write, corrupt stored JSON): no new reason codes
  exist, so the item becomes ``NO_SIGNAL`` with ``MODEL_UNAVAILABLE`` (the service cannot
  guarantee idempotency, hence cannot serve). An ``OK`` result is never returned unless it was
  durably stored first. Failure to open the store is raised by ``StateStore`` itself.
* **Hook / clock faults** (``is_duplicate`` hook or ``clock.now()`` raising) reach the caller as
  ``SCHEMA_ERROR`` (validator behaviour, unchanged). The pipeline additionally logs a WARNING
  ``pipeline.hook_failure`` and increments :attr:`Pipeline.service_faults`; storage faults of the
  main path increment the same counter.
* **Unreadable identity** (no usable symbol / timeframe / window end): no contract-valid
  ``MsResult`` can be built, so ``ItemOutcome.result`` is ``None`` (never a fabricated identity).
  The envelope-level reason is in ``PipelineOutcome.envelope_reason``.
* **Model output checks:** probabilities must be a finite ``(1, n_classes)`` array in ``[0, 1]``
  summing to 1 within 1e-6, and ``classes_`` must equal the task's class codes, else
  ``MODEL_ERROR`` / ``MODEL_INCOMPATIBLE`` (the latter at load time). Ties in argmax go to the
  lowest class code.
* **Artifacts** are loaded lazily and cached per key, failures included; :meth:`Pipeline.reload`
  drops the cache.
* The default feature builder, :class:`FlattenWindowFeatures`, reports the feature schema of the
  dummy artifact (``make_dummy_artifact`` default), so its hash matches that artifact.
* **Real direction models (S3.4).** Without an explicit ``features`` builder the pipeline accepts
  either the dummy artifact (flatten schema hash) or a trained direction artifact whose
  ``feature-schema.json`` describes a ``window_v1`` feature set: the feature config is rebuilt from
  that file and :meth:`DirectionHead.from_artifact` checks that this code produces the very same
  schema hash (other maths or parameters: ``MODEL_INCOMPATIBLE``). Such artifacts go through
  ``DirectionHead.predict_windows(window, window_end_ts)``: calibrated, smoothed over the ``k``
  last positions of the window and confirmed. An abstention (confidence below ``tau_conf``) is
  an ``OK`` result with ``abstained=true`` and the NEUTRAL label (the contract has no reason
  code for it); an unconfirmed switch is NEUTRAL with ``raw_label`` showing the unconfirmed side.
  A window end that is not on the minute grid cannot be featurized: ``NO_SIGNAL`` with ``GAP``.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from ms_trend.core.config import FeatureSetConfig
from ms_trend.core.domain import ModelResult, Prediction
from ms_trend.core.errors import ModelIncompatibleError
from ms_trend.core.types import (
    ALL_SYMBOLS,
    DS_COLUMNS,
    LOOKBACK_STEPS,
    DirectionState,
    ModelVersion,
    ReasonCode,
    ResultStatus,
    Symbol,
    Task,
    Timeframe,
)
from ms_trend.models.artifact import (
    FEATURE_SCHEMA_NAME,
    canonical_json_sha256,
    reason_for_model_error,
)
from ms_trend.models.direction_head import DirectionHead
from ms_trend.models.registry import format_key, load_active
from ms_trend.service.clock import ms_to_datetime
from ms_trend.service.contract import MsResult, build_ms_result
from ms_trend.service.state import (
    StateError,
    StateStore,
    StoredResult,
    idempotency_key,
    processing_id,
)
from ms_trend.service.validator import (
    WindowKey,
    WindowValidator,
    WindowVerdict,
    is_log_safe_symbol,
)

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Collection
    from pathlib import Path

    import numpy.typing as npt

    from ms_trend.core.protocols import Clock, WindowFeatureBuilder
    from ms_trend.models.artifact import LoadedArtifact

_log = logging.getLogger(__name__)

NO_MODEL_VERSION: Final = "none"
FLATTEN_SCHEMA: Final[Mapping[str, object]] = {"version": "dummy-0", "features": []}
_TIMEFRAME: Final = Timeframe.M1
_STEP_MS: Final = 60_000
_DIRECTION_CODES: Final = tuple(sorted(int(c) for c in DirectionState))
_CLOSE: Final = DS_COLUMNS.index("close")
_PROBA_TOL: Final = 1e-6
_MIN_NDIM: Final = 2
_LOG_SYMBOL_MAX: Final = 32
_BATCH_NDIM: Final = 2


class FlattenWindowFeatures:
    """Default builder for the dummy artifact: ``float32`` cast and flatten ``(..., L, 6)``."""

    def __init__(self, window_length: int = LOOKBACK_STEPS) -> None:
        if window_length < 1:
            msg = "window_length must be >= 1"
            raise ValueError(msg)
        self._length = window_length
        self._names = tuple(f"{col}_{i}" for i in range(window_length) for col in DS_COLUMNS)

    @property
    def name(self) -> str:
        """Feature set name."""
        return "flatten"

    @property
    def version(self) -> str:
        """Feature set version (equals the dummy artifact feature schema version)."""
        return str(FLATTEN_SCHEMA["version"])

    @property
    def window_length(self) -> int:
        """Bars per window."""
        return self._length

    @property
    def feature_names(self) -> tuple[str, ...]:
        """``<column>_<step>`` names, oldest step first."""
        return self._names

    def build(self, windows: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
        """Map ``(..., L, 6)`` to ``(..., L * 6)`` as ``float32``."""
        if windows.ndim < _MIN_NDIM or windows.shape[-2:] != (self._length, len(DS_COLUMNS)):
            msg = "unexpected window shape"
            raise ValueError(msg)
        flat = windows.astype(np.float32).reshape(*windows.shape[:-2], len(self._names))
        return np.ascontiguousarray(flat)

    def schema(self) -> Mapping[str, object]:
        """Feature schema; identical to the default dummy artifact schema."""
        return FLATTEN_SCHEMA

    def schema_hash(self) -> str:
        """Canonical hash of :meth:`schema`."""
        return canonical_json_sha256(FLATTEN_SCHEMA)


@dataclass(frozen=True, slots=True)
class StageTimes:
    """Wall time in milliseconds of the stages of one freshly computed ``OK`` result.

    ``validate_ms`` is the validation of the whole envelope. ``other_ms`` is the rest of
    ``MsResult.latency_ms`` (idempotency lookup, result building, durable store), so the five
    stages add up to ``latency_ms``; ``publish_ms`` happens after the result and is measured by
    the caller (the service app), it is not part of ``latency_ms``.
    """

    validate_ms: float
    features_ms: float
    predict_ms: float
    postprocess_ms: float
    other_ms: float


@dataclass(frozen=True, slots=True)
class ItemOutcome:
    """Outcome for one task of one envelope item.

    ``result`` is ``None`` only when the item identity is unreadable. ``reason`` is the result
    reason, or ``DUPLICATE`` for a replayed result. ``publish`` is ``False`` for duplicates and
    when there is no result.
    """

    item_index: int
    task: Task
    symbol: str | None
    result: MsResult | None
    reason: ReasonCode | None
    duplicate: bool
    publish: bool
    processing_id: str | None
    stages: StageTimes | None = None


@dataclass(frozen=True, slots=True)
class PipelineOutcome:
    """Outcome of one envelope; ``items`` is empty when ``envelope_reason`` is set."""

    envelope_reason: ReasonCode | None
    items: tuple[ItemOutcome, ...]


@dataclass(frozen=True, slots=True)
class _Resolved:
    artifact: LoadedArtifact | None
    reason: ReasonCode | None
    head: DirectionHead | None = None


class _GuardedClock:
    """Wraps the injected clock; records its value and failures for the current thread."""

    def __init__(self, clock: Clock, local: threading.local) -> None:
        self._clock = clock
        self._local = local

    def now(self) -> dt.datetime:
        try:
            value = self._clock.now()
            if value.tzinfo is None or value.utcoffset() is None:
                msg = "clock returned a naive datetime"
                raise ValueError(msg)  # recorded as a clock fault below
            utc = value.astimezone(UTC)
        except Exception:
            self._local.fault = "clock"
            raise
        self._local.now = utc
        return utc


def _feature_config(schema: Mapping[str, Any]) -> FeatureSetConfig:
    """The ``window_v1`` feature config a stored ``feature-schema.json`` describes."""
    if schema["feature_set"] != "window_v1":
        msg = f"unsupported feature set {schema['feature_set']!r}"
        raise ValueError(msg)
    return FeatureSetConfig(
        name=str(schema["feature_set"]),
        version=str(schema["version"]),
        window_length=int(schema["lookback"]),
        groups=tuple(str(g) for g in schema["groups"]),
        rd_lag_bars=int(schema["rd_lag_bars"]),
        include_time=bool(schema["include_time"]),
        rd_mask_hours=schema.get("rd_boundary_mask", {}).get("period_hours", 24),
    )


def _direction_head(artifact: LoadedArtifact) -> DirectionHead:
    """The head of a trained artifact; ``ModelIncompatibleError`` when this code cannot serve it.

    The feature config comes from the artifact's own schema file and the head then demands that
    the schema this code builds from it hashes to ``manifest.feature_schema.hash``.
    """
    try:
        document = json.loads((artifact.path / FEATURE_SCHEMA_NAME).read_text(encoding="utf-8"))
        return DirectionHead.from_artifact(artifact, _feature_config(document))
    except ModelIncompatibleError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        msg = (
            "feature schema hash mismatch: artifact="
            f"{artifact.manifest.feature_schema.hash[:12]} is not a feature set this code serves"
        )
        raise ModelIncompatibleError(msg) from exc


def _trace(exc: BaseException) -> str:
    """Frames only: exception messages may echo data, so they are never logged."""
    frames = traceback.extract_tb(exc.__traceback__)
    return " <- ".join(f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno}:{f.name}" for f in frames)


def _raw_identity(raw: bytes | str | Mapping[str, Any], index: int) -> WindowKey | None:
    """Best-effort window identity of a raw item; only exactly typed values are accepted."""
    try:
        payload: object = json.loads(raw) if isinstance(raw, bytes | str) else raw
        if not isinstance(payload, Mapping):
            return None
        items = payload["items"]
        item = items[index]
        symbol, timeframe, end = item["symbol"], payload["timeframe"], item["windowEndTimestamp"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    if not isinstance(symbol, str) or not symbol or not isinstance(timeframe, str):
        return None
    if isinstance(end, bool) or not isinstance(end, int):
        return None
    return WindowKey(symbol, timeframe, end)


def _replayed(stored: StoredResult, verdict: WindowVerdict, task: Task) -> ItemOutcome:
    """Outcome carrying the stored result unchanged; ``ValueError`` if it is inconsistent."""
    result = MsResult.model_validate_json(stored.result_json)
    key = verdict.key
    if (
        key is None
        or result.task is not task
        or result.processing_id != stored.processing_id
        or result.symbol != key.symbol
        or result.timeframe.value != key.timeframe
        or result.window_end_ts != ms_to_datetime(key.window_end_ts_ms)
        or result.model is None
        or result.model.version != stored.model_version
    ):
        msg = "stored result does not match its key"
        raise ValueError(msg)
    return ItemOutcome(
        verdict.item_index,
        task,
        verdict.symbol,
        result,
        ReasonCode.DUPLICATE,
        True,
        False,
        stored.processing_id,
    )


class Pipeline:
    """Validate, deduplicate, infer and wrap results of DS window envelopes."""

    def __init__(  # noqa: PLR0913 # explicit wiring of collaborators
        self,
        *,
        artifacts_dir: Path,
        state: StateStore,
        clock: Clock,
        allowed_symbols: Collection[str],
        max_staleness_s: float,
        features: WindowFeatureBuilder | None = None,
        tasks: tuple[Task, ...] = (Task.DIRECTION_STATE,),
        lookback_steps: int = LOOKBACK_STEPS,
        clock_skew_s: float = 0.0,
    ) -> None:
        if not tasks or len(set(tasks)) != len(tasks) or Task.DECISION in tasks:
            msg = "tasks must be a non-empty tuple of distinct model tasks"
            raise ValueError(msg)
        self._artifacts_dir = artifacts_dir
        self._state = state
        self._tasks = tasks
        self._allowed = frozenset(allowed_symbols)
        self._auto_features = features is None
        self._features: WindowFeatureBuilder = features or FlattenWindowFeatures(lookback_steps)
        self._local = threading.local()
        self._lock = threading.RLock()
        self._cache: dict[Task, _Resolved] = {}
        self._faults = 0
        self._validator = WindowValidator(
            allowed_symbols=allowed_symbols,
            max_staleness_s=max_staleness_s,
            clock=_GuardedClock(clock, self._local),
            lookback_steps=lookback_steps,
            is_duplicate=self._is_duplicate,
            clock_skew_s=clock_skew_s,
        )

    @property
    def service_faults(self) -> int:
        """Count of service-side faults (clock, duplicate hook, storage); not payload errors."""
        with self._lock:
            return self._faults

    def reload(self) -> None:
        """Forget cached artifacts (and cached load failures); the next call loads again."""
        with self._lock:
            self._cache.clear()

    # --- envelope ---------------------------------------------------------------------------

    def process(self, raw: bytes | str | Mapping[str, Any]) -> PipelineOutcome:
        """Process one envelope; never raises."""
        self._local.fault = None
        self._local.now = None
        self._local.validate_ms = 0.0
        try:
            return self._process(raw)
        except Exception as exc:
            self._bump()
            _log.error("pipeline.envelope_failure exc=%s trace=%s", type(exc).__name__, _trace(exc))
            return PipelineOutcome(ReasonCode.MODEL_ERROR, ())

    def _process(self, raw: bytes | str | Mapping[str, Any]) -> PipelineOutcome:
        started = time.monotonic()
        verdict = self._validator.validate_envelope(raw)
        self._local.validate_ms = self._latency_ms(started)
        if self._local.fault == "clock":
            self._bump()
            _log.warning("pipeline.hook_failure component=clock")
        if verdict.envelope_reason is not None:
            return PipelineOutcome(verdict.envelope_reason, ())
        generated_at: dt.datetime | None = self._local.now
        if generated_at is None and verdict.verdicts:
            return PipelineOutcome(ReasonCode.SCHEMA_ERROR, ())
        items: list[ItemOutcome] = []
        for item_verdict in verdict.verdicts:
            if not item_verdict.ok and item_verdict.key is None:
                item_verdict = replace(  # noqa: PLW2901 # identity recovered from the raw item
                    item_verdict, key=_raw_identity(raw, item_verdict.item_index)
                )
            assert generated_at is not None  # noqa: S101 # verdicts imply the clock was read
            try:
                items.extend(self._item(item_verdict, generated_at, started))
            except Exception as exc:  # one bad item must not affect the others
                self._bump()
                _log.error(
                    "pipeline.item_failure symbol=%s exc=%s trace=%s",
                    self._safe(item_verdict.symbol),
                    type(exc).__name__,
                    _trace(exc),
                )
                items.extend(
                    self._no_signal(
                        item_verdict, task, ReasonCode.MODEL_ERROR, generated_at, started
                    )
                    for task in self._tasks
                )
        return PipelineOutcome(None, tuple(items))

    def _item(
        self, verdict: WindowVerdict, generated_at: dt.datetime, started: float
    ) -> list[ItemOutcome]:
        if verdict.ok:
            return [self._run_task(verdict, task, generated_at, started) for task in self._tasks]
        reason = verdict.reason
        assert reason is not None  # noqa: S101 # verdict invariant
        if reason is ReasonCode.DUPLICATE:
            return [self._replay(verdict, task, generated_at, started) for task in self._tasks]
        if reason is ReasonCode.WARMUP:
            _log.info(
                "pipeline.warmup symbol=%s detail=%s", self._safe(verdict.symbol), verdict.detail
            )
        return [
            self._no_signal(verdict, task, reason, generated_at, started) for task in self._tasks
        ]

    # --- duplicate hook ---------------------------------------------------------------------

    def _is_duplicate(self, key: WindowKey) -> bool:
        """Validator hook: duplicate iff every task's extended key is already stored."""
        try:
            for task in self._tasks:
                artifact = self._resolve(task).artifact
                if artifact is None:
                    return False
                extended = idempotency_key(
                    key.symbol, key.timeframe, key.window_end_ts_ms, task, artifact.manifest.version
                )
                if not self._state.has(extended):
                    return False
            return True
        except Exception:
            self._bump()
            _log.warning("pipeline.hook_failure component=is_duplicate")
            raise

    # --- artifacts --------------------------------------------------------------------------

    def _resolve(self, task: Task) -> _Resolved:
        with self._lock:
            cached = self._cache.get(task)
            if cached is None:
                cached = self._load(task)
                self._cache[task] = cached
            return cached

    def _load(self, task: Task) -> _Resolved:
        key = format_key(task, _TIMEFRAME)
        try:
            head: DirectionHead | None = None
            if self._auto_features:
                artifact = load_active(self._artifacts_dir, key)
                if artifact.manifest.feature_schema.hash != self._features.schema_hash():
                    head = _direction_head(artifact)
            else:
                artifact = load_active(
                    self._artifacts_dir,
                    key,
                    expected_feature_schema_hash=self._features.schema_hash(),
                )
            if (
                artifact.manifest.task is not task
                or artifact.model.task is not task
                or sorted(artifact.model.classes_) != sorted(int(c) for c in task.classes)
            ):
                _log.warning("pipeline.model_load key=%s outcome=incompatible", key)
                return _Resolved(None, ReasonCode.MODEL_INCOMPATIBLE)
        except Exception as exc:
            reason = reason_for_model_error(exc)
            _log.warning("pipeline.model_load key=%s outcome=%s exc=%s", key, reason, exc)
            return _Resolved(None, reason)
        return _Resolved(artifact, None, head)

    # --- results ----------------------------------------------------------------------------

    def _latency_ms(self, started: float) -> float:
        return max(0.0, (time.monotonic() - started) * 1000.0)

    def _stages(self, timings: Mapping[str, float], latency_ms: float | None) -> StageTimes:
        validate = float(getattr(self._local, "validate_ms", 0.0))
        features = timings.get("features", 0.0)
        predict = timings.get("predict", 0.0)
        postprocess = timings.get("postprocess", 0.0)
        total = 0.0 if latency_ms is None else latency_ms
        other = max(0.0, total - validate - features - predict - postprocess)
        return StageTimes(validate, features, predict, postprocess, other)

    def _no_signal(  # noqa: PLR0913 # explicit result parameters
        self,
        verdict: WindowVerdict,
        task: Task,
        reason: ReasonCode,
        generated_at: dt.datetime,
        started: float,
        *,
        model_version: str | None = None,
        schema_hash: str | None = None,
        duplicate: bool = False,
    ) -> ItemOutcome:
        """``NO_SIGNAL`` outcome; ``result`` is ``None`` when the identity is unreadable."""
        key = verdict.key
        pid: str | None = None
        result: MsResult | None = None
        try:
            if key is not None:
                pid = processing_id(
                    idempotency_key(
                        key.symbol,
                        key.timeframe,
                        key.window_end_ts_ms,
                        task,
                        model_version or NO_MODEL_VERSION,
                    )
                )
                result = build_ms_result(
                    ModelResult(
                        task=task,
                        symbol=Symbol(key.symbol),
                        timeframe=Timeframe(key.timeframe),
                        window_end_ts=ms_to_datetime(key.window_end_ts_ms),
                        generated_at=generated_at,
                        status=ResultStatus.NO_SIGNAL,
                        reason=reason,
                        prediction=None,
                        model_version=None
                        if model_version is None
                        else ModelVersion(model_version),
                        feature_schema_hash=schema_hash,
                        price=None,
                        latency_ms=self._latency_ms(started),
                    ),
                    processing_id=pid,
                )
        except (ValueError, OverflowError):
            result = None
        return ItemOutcome(
            verdict.item_index,
            task,
            verdict.symbol,
            result,
            reason,
            duplicate,
            result is not None and not duplicate,
            pid,
        )

    def _run_task(  # noqa: PLR0911 # one fail-closed return per failure kind
        self, verdict: WindowVerdict, task: Task, generated_at: dt.datetime, started: float
    ) -> ItemOutcome:
        resolved = self._resolve(task)
        artifact = resolved.artifact
        if artifact is None:
            reason = resolved.reason or ReasonCode.MODEL_UNAVAILABLE
            return self._no_signal(verdict, task, reason, generated_at, started)
        version = artifact.manifest.version
        schema_hash = artifact.manifest.feature_schema.hash
        key = verdict.key
        window = verdict.window
        if key is None or window is None:  # unreachable for ok verdicts; fail closed
            return self._no_signal(verdict, task, ReasonCode.MODEL_ERROR, generated_at, started)
        try:
            ikey = idempotency_key(key.symbol, key.timeframe, key.window_end_ts_ms, task, version)
            stored = self._state.get(ikey)
        except StateError as exc:
            return self._state_fault(verdict, task, generated_at, started, exc, version=version)
        if stored is not None:
            return self._from_stored(stored, verdict, task, generated_at, started)
        if resolved.head is not None and key.window_end_ts_ms % _STEP_MS != 0:
            return self._no_signal(
                verdict,
                task,
                ReasonCode.GAP,
                generated_at,
                started,
                model_version=version,
                schema_hash=schema_hash,
            )
        timings: dict[str, float] = {}
        try:
            prediction = (
                self._predict_head(resolved.head, task, window.array, key.window_end_ts_ms, timings)
                if resolved.head is not None
                else self._predict(artifact, task, window.array, timings)
            )
            pid = processing_id(ikey)
            result = build_ms_result(
                ModelResult(
                    task=task,
                    symbol=Symbol(key.symbol),
                    timeframe=Timeframe(key.timeframe),
                    window_end_ts=ms_to_datetime(key.window_end_ts_ms),
                    generated_at=generated_at,
                    status=ResultStatus.OK,
                    reason=None,
                    prediction=prediction,
                    model_version=ModelVersion(version),
                    feature_schema_hash=schema_hash,
                    price=float(window.array[-1, _CLOSE]),
                    latency_ms=self._latency_ms(started),
                ),
                processing_id=pid,
            )
        except Exception as exc:  # model / features / postprocess: fail closed, keep going
            self._bump()
            _log.error(
                "pipeline.model_error task=%s symbol=%s window_end_ts_ms=%d exc=%s trace=%s",
                task.value,
                self._safe(key.symbol),
                key.window_end_ts_ms,
                type(exc).__name__,
                _trace(exc),
            )
            return self._no_signal(
                verdict,
                task,
                ReasonCode.MODEL_ERROR,
                generated_at,
                started,
                model_version=version,
                schema_hash=schema_hash,
            )
        outcome = ItemOutcome(
            verdict.item_index,
            task,
            key.symbol,
            result,
            None,
            False,
            True,
            pid,
            self._stages(timings, result.latency_ms),
        )
        return self._commit(
            outcome,
            verdict,
            ikey,
            model_version=version,
            generated_at=generated_at,
            started=started,
        )

    def _commit(  # noqa: PLR0913 # explicit storage parameters
        self,
        outcome: ItemOutcome,
        verdict: WindowVerdict,
        ikey: str,
        *,
        model_version: str | None,
        generated_at: dt.datetime,
        started: float,
    ) -> ItemOutcome:
        """Persist a new result; the loser of a race returns the winner's stored result.

        A result that cannot be made durable is never returned as ``OK``.
        """
        result, key, pid = outcome.result, verdict.key, outcome.processing_id
        assert result is not None  # noqa: S101 # callers guarantee a result
        assert key is not None  # noqa: S101 # a result implies a readable key
        assert pid is not None  # noqa: S101 # a result implies an id
        try:
            won = self._state.put_if_absent(
                ikey,
                processing_id=pid,
                task=outcome.task,
                symbol=key.symbol,
                timeframe=key.timeframe,
                window_end_ts_ms=key.window_end_ts_ms,
                model_version=model_version or NO_MODEL_VERSION,
                result_json=result.model_dump_json(),
                created_at=generated_at,
            )
            if won:
                return outcome
            stored = self._state.get(ikey)
            if stored is None:  # rows are never deleted: corruption, fail closed
                msg = "stored result vanished"
                raise StateError(msg)
            return _replayed(stored, verdict, outcome.task)
        except (StateError, ValueError) as exc:
            self._bump()
            _log.error(
                "pipeline.state_failure task=%s symbol=%s exc=%s",
                outcome.task.value,
                self._safe(verdict.symbol),
                type(exc).__name__,
            )
            return self._no_signal(
                verdict,
                outcome.task,
                ReasonCode.MODEL_UNAVAILABLE,
                generated_at,
                started,
                model_version=model_version,
            )

    def _state_fault(  # noqa: PLR0913 # explicit result parameters
        self,
        verdict: WindowVerdict,
        task: Task,
        generated_at: dt.datetime,
        started: float,
        exc: StateError,
        *,
        version: str | None,
    ) -> ItemOutcome:
        self._bump()
        _log.error(
            "pipeline.state_failure task=%s symbol=%s exc=%s",
            task.value,
            self._safe(verdict.symbol),
            type(exc).__name__,
        )
        return self._no_signal(
            verdict,
            task,
            ReasonCode.MODEL_UNAVAILABLE,
            generated_at,
            started,
            model_version=version,
        )

    def _from_stored(
        self,
        stored: StoredResult,
        verdict: WindowVerdict,
        task: Task,
        generated_at: dt.datetime,
        started: float,
    ) -> ItemOutcome:
        try:
            return _replayed(stored, verdict, task)
        except ValueError as exc:
            self._bump()
            _log.error(
                "pipeline.state_corrupt task=%s symbol=%s exc=%s",
                task.value,
                self._safe(verdict.symbol),
                type(exc).__name__,
            )
            return self._no_signal(
                verdict, task, ReasonCode.MODEL_UNAVAILABLE, generated_at, started
            )

    def _replay(
        self, verdict: WindowVerdict, task: Task, generated_at: dt.datetime, started: float
    ) -> ItemOutcome:
        """Validator said ``DUPLICATE``: return the stored result of this task."""
        key = verdict.key
        try:
            artifact = self._resolve(task).artifact
            if key is None or artifact is None:
                msg = "duplicate without a resolvable key"
                raise StateError(msg)
            stored = self._state.get(
                idempotency_key(
                    key.symbol,
                    key.timeframe,
                    key.window_end_ts_ms,
                    task,
                    artifact.manifest.version,
                )
            )
            if stored is None:
                msg = "duplicate without a stored result"
                raise StateError(msg)
            return _replayed(stored, verdict, task)
        except (ValueError, StateError) as exc:
            self._bump()
            _log.error(
                "pipeline.duplicate_unresolved task=%s symbol=%s exc=%s",
                task.value,
                self._safe(verdict.symbol),
                type(exc).__name__,
            )
            return self._no_signal(
                verdict, task, ReasonCode.DUPLICATE, generated_at, started, duplicate=True
            )

    # --- model ------------------------------------------------------------------------------

    def _predict(
        self,
        artifact: LoadedArtifact,
        task: Task,
        window: npt.NDArray[np.float64],
        timings: dict[str, float],
    ) -> Prediction:
        t0 = time.perf_counter()
        features = self._features.build(window.reshape(1, *window.shape))
        if (
            not isinstance(features, np.ndarray)
            or features.ndim != _BATCH_NDIM
            or features.shape[0] != 1
            or features.shape[1] < 1
            or not bool(np.isfinite(features).all())
        ):
            msg = "feature builder returned invalid features"
            raise ValueError(msg)
        model = artifact.model
        codes = tuple(model.classes_)
        t1 = time.perf_counter()
        raw = model.predict_proba(np.ascontiguousarray(features, dtype=np.float32))
        proba = np.asarray(raw, dtype=np.float64)
        timings["features"] = (t1 - t0) * 1000.0
        timings["predict"] = (time.perf_counter() - t1) * 1000.0
        if proba.shape != (1, len(codes)):
            msg = "predict_proba returned a wrong shape"
            raise ValueError(msg)
        row = proba[0]
        if not bool(np.isfinite(row).all()) or bool((row < 0.0).any()) or bool((row > 1.0).any()):
            msg = "predict_proba returned values outside [0, 1]"
            raise ValueError(msg)
        if not math.isclose(float(row.sum()), 1.0, rel_tol=0.0, abs_tol=_PROBA_TOL):
            msg = "predict_proba row does not sum to 1"
            raise ValueError(msg)
        order = sorted(range(len(codes)), key=lambda i: codes[i])
        codes = tuple(codes[i] for i in order)
        row = row[order]
        names = [task.classes(code).name for code in codes]
        probabilities = {name: float(p) for name, p in zip(names, row, strict=True)}
        best = int(np.argmax(row))  # first maximum = lowest class code
        label = task.classes(codes[best])
        return Prediction(
            task=task,
            label=label,
            probabilities=probabilities,
            confidence=float(row[best]),
            abstained=False,
            raw_label=label,
        )

    def _predict_head(
        self,
        head: DirectionHead,
        task: Task,
        window: npt.NDArray[np.float64],
        window_end_ts_ms: int,
        timings: dict[str, float],
    ) -> Prediction:
        """Calibrated, smoothed and confirmed decision of a trained direction model."""
        out = head.predict_windows(
            np.ascontiguousarray(window[None]),
            np.array([window_end_ts_ms], dtype=np.int64),
            timings=timings,
        )
        reported, confidence = out.reported()
        row = np.asarray(reported[0], dtype=np.float64)
        if (
            row.shape != (len(_DIRECTION_CODES),)
            or not bool(np.isfinite(row).all())
            or bool((row < 0.0).any())
            or bool((row > 1.0).any())
            or not math.isclose(float(row.sum()), 1.0, rel_tol=0.0, abs_tol=_PROBA_TOL)
        ):
            msg = "direction head returned invalid probabilities"
            raise ValueError(msg)
        names = [task.classes(code).name for code in _DIRECTION_CODES]
        return Prediction(
            task=task,
            label=task.classes(int(out.labels[0])),
            probabilities={name: float(p) for name, p in zip(names, row, strict=True)},
            confidence=float(np.clip(confidence[0], 0.0, 1.0)),
            abstained=bool(out.abstained[0]),
            raw_label=task.classes(int(out.raw_labels[0])),
        )

    def _safe(self, symbol: str | None) -> str:
        """Log-safe symbol: allowed symbols only (capped), else a placeholder."""
        if symbol is not None and (
            symbol in self._allowed or (ALL_SYMBOLS in self._allowed and is_log_safe_symbol(symbol))
        ):
            return symbol[:_LOG_SYMBOL_MAX]
        return "<unlisted>"

    def _bump(self) -> None:
        with self._lock:
            self._faults += 1
