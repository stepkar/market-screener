"""FastAPI-приложение: health, readiness, models, windows, metrics.

``create_app`` не открывает БД состояния — этим управляет lifespan и он же закрывает её при
остановке. Отсутствие модели считается неготовностью (readiness), а не ошибкой старта.
``POST /v1/windows`` читает сырое тело запроса (без Pydantic-модели) и не отвечает 5xx на
некорректный payload. Эндпоинты синхронные, так как пайплайн и SQLite блокирующие.

Проверка готовности обращается к ``Pipeline._resolve`` и ``Pipeline._state``, поскольку
пайплайн не предоставляет публичной пробы модели или БД. Проверка БД выполняется запросом
``SELECT 1``.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import sqlite3
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, JsonValue

from ms_trend import __version__
from ms_trend.core.config import ServiceSettings
from ms_trend.core.errors import MarketScreenerError
from ms_trend.core.types import ALL_SYMBOLS, ReasonCode, Task, Timeframe
from ms_trend.service.clock import SystemClock
from ms_trend.service.contract import MsResult
from ms_trend.service.logging_json import install_service_logging, redact_secrets
from ms_trend.service.metrics import ServiceMetrics
from ms_trend.service.pipeline import ItemOutcome, Pipeline, PipelineOutcome
from ms_trend.service.state import StateStore
from ms_trend.service.validator import is_log_safe_symbol

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from starlette.middleware.base import RequestResponseEndpoint
    from starlette.responses import Response

    from ms_trend.core.protocols import Clock
    from ms_trend.models.artifact import ModelManifest

_log = logging.getLogger(__name__)

MAX_BODY_BYTES: Final = 1024 * 1024
_PAYLOAD_TOO_LARGE: Final = 413
_SERVICE_UNAVAILABLE: Final = 503
_METRICS_MEDIA: Final = "text/plain; version=0.0.4; charset=utf-8"
_SYMBOL_MAX: Final = 32
_MIN_SECRET_PATH: Final = 8
_HIDDEN_PARTS: Final = ("path", "token", "secret", "password", "credential")


class HealthOut(BaseModel):
    """Ответ liveness-пробы."""

    model_config = ConfigDict(extra="forbid")

    status: str
    version: str


class ReadyOut(BaseModel):
    """Ответ readiness-пробы. Поле ``reasons`` никогда не содержит путей или секретов."""

    model_config = ConfigDict(extra="forbid")

    ready: bool
    reasons: list[str]


class ModelOut(BaseModel):
    """Одна активная модель. ``manifest`` очищен от путей ФС и секретов."""

    model_config = ConfigDict(extra="forbid")

    task: str
    timeframe: str
    version: str
    feature_schema_hash: str
    manifest: dict[str, JsonValue]


class WindowItemOut(BaseModel):
    """Метаданные обработки по элементу/задаче в порядке пайплайна."""

    model_config = ConfigDict(extra="forbid")

    duplicate: bool
    reason: str | None
    processing_id: str | None


class WindowsOut(BaseModel):
    """Ответ синхронного инференса. На некорректный payload возвращается HTTP 200."""

    model_config = ConfigDict(extra="forbid")

    envelope_reason: str | None
    results: list[MsResult]
    items: list[WindowItemOut]


@dataclass
class _Ctx:
    settings: ServiceSettings
    metrics: ServiceMetrics
    clock: Clock
    publish_hook: Callable[[MsResult], None] | None
    outbox_pending: Callable[[], int] | None = None
    outbox_dead: Callable[[], int] | None = None
    pipeline: Pipeline | None = None
    store: StateStore | None = None


def create_app(  # noqa: PLR0913 # явная передача зависимостей
    settings: ServiceSettings | None = None,
    *,
    clock: Clock | None = None,
    pipeline: Pipeline | None = None,
    publish_hook: Callable[[MsResult], None] | None = None,
    metrics: ServiceMetrics | None = None,
    outbox_pending: Callable[[], int] | None = None,
    outbox_dead: Callable[[], int] | None = None,
) -> FastAPI:
    """Создать приложение сервиса. При отсутствии ``settings`` настройки берутся из окружения.

    ``publish_hook`` вызывается для каждого результата с ``publish=True`` (диспетчер outbox в
    ``ms_trend.transport.worker``). Такие результаты учитываются в ``ms_published_total``;
    исключение в хуке увеличивает ``ms_publish_errors_total``. ``outbox_pending`` и
    ``outbox_dead`` питают gauge-метрики ``ms_outbox_pending`` и ``ms_outbox_dead``.
    Параметр ``metrics`` позволяет разделить счётчики с хуком.
    """
    resolved = ServiceSettings() if settings is None else settings
    install_service_logging(resolved.log_level, resolved.log_format, _sensitive(resolved))
    app = FastAPI(title="ms-trend", version=__version__, lifespan=_lifespan)
    app.state.ctx = _Ctx(
        settings=resolved,
        metrics=ServiceMetrics() if metrics is None else metrics,
        clock=SystemClock() if clock is None else clock,
        publish_hook=publish_hook,
        outbox_pending=outbox_pending,
        outbox_dead=outbox_dead,
        pipeline=pipeline,
    )
    _install_middleware(app)
    _install_routes(app)
    return app


def export_openapi_text() -> str:
    """Каноническая OpenAPI-спецификация. Её построение не открывает БД состояния."""
    return json.dumps(create_app().openapi(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    ctx = _require_ctx(app)
    store: StateStore | None = None
    try:
        pipeline = ctx.pipeline
        if pipeline is None:
            db = ctx.settings.state_db
            db.parent.mkdir(parents=True, exist_ok=True)
            store = StateStore(db)
            ctx.store = store
            pipeline = _new_pipeline(ctx, store)
            ctx.pipeline = pipeline
        _eager_load(pipeline)
        yield
    finally:
        if store is not None:
            store.close()
            ctx.store = None


def _install_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def capture_window_body(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method == "POST" and request.url.path == "/v1/windows":
            body = await _read_capped(request)
            if body is None:
                return JSONResponse({"detail": "payload too large"}, status_code=_PAYLOAD_TOO_LARGE)
            _set_body(request, body)
        return await call_next(request)


def _install_routes(app: FastAPI) -> None:
    app.add_api_route(
        "/health", health, methods=["GET"], response_model=HealthOut, operation_id="health"
    )
    app.add_api_route(
        "/ready",
        ready,
        methods=["GET"],
        response_model=None,
        operation_id="ready",
        responses={200: {"model": ReadyOut}, _SERVICE_UNAVAILABLE: {"model": ReadyOut}},
    )
    app.add_api_route(
        "/v1/models",
        list_models,
        methods=["GET"],
        response_model=list[ModelOut],
        operation_id="list_models",
    )
    app.add_api_route(
        "/v1/windows",
        post_windows,
        methods=["POST"],
        response_model=WindowsOut,
        operation_id="post_windows",
        responses={_PAYLOAD_TOO_LARGE: {"description": "Payload too large"}},
    )
    app.add_api_route(
        "/metrics",
        metrics,
        methods=["GET"],
        response_class=PlainTextResponse,
        operation_id="metrics",
    )


def health() -> HealthOut:
    """Процесс запущен."""
    return HealthOut(status="ok", version=__version__)


def ready(request: Request) -> JSONResponse:
    """Возвращает 200, когда включённые модели загружены и БД состояния отвечает на SELECT 1."""
    ctx = _require_ctx(request.app)
    pipeline = _pipeline(ctx)
    reasons: list[str] = []
    if not _state_ok(pipeline):
        reasons.append("state_unavailable")
    reasons.extend(_model_reasons(pipeline))
    payload = ReadyOut(ready=not reasons, reasons=reasons)
    code = 200 if payload.ready else _SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content=payload.model_dump())


def list_models(request: Request) -> list[ModelOut]:
    """Активные модели для включённых 1m-задач. Пустой список, если ни одна не загружена."""
    ctx = _require_ctx(request.app)
    return _model_views(_pipeline(ctx), _sensitive(ctx.settings))


def post_windows(request: Request) -> WindowsOut:
    """Прогнать пайплайн по сырому телу. Битый JSON даёт SCHEMA_ERROR, а не HTTP-ошибку."""
    ctx = _require_ctx(request.app)
    pipeline = _pipeline(ctx)
    started = time.perf_counter()
    outcome = pipeline.process(_raw_body(request))
    elapsed = max(0.0, (time.perf_counter() - started) * 1000.0)
    _note_latency(ctx, elapsed)
    _record_outcome(ctx, outcome)
    return _windows_response(outcome)


def metrics(request: Request) -> PlainTextResponse:
    """Метрики в текстовом формате Prometheus. ms_service_faults_total берётся из пайплайна."""
    ctx = _require_ctx(request.app)
    pipeline = _pipeline(ctx)
    text = ctx.metrics.render(
        service_faults=pipeline.service_faults,
        models_loaded=_models_loaded(pipeline),
        outbox_pending=_outbox_count(ctx.outbox_pending),
        outbox_dead=_outbox_count(ctx.outbox_dead),
    )
    safe = redact_secrets(text, _sensitive(ctx.settings))
    return PlainTextResponse(safe, media_type=_METRICS_MEDIA)


def _new_pipeline(ctx: _Ctx, store: StateStore) -> Pipeline:
    return build_pipeline(ctx.settings, store, ctx.clock)


def build_pipeline(settings: ServiceSettings, store: StateStore, clock: Clock) -> Pipeline:
    """Пайплайн включённых 1m-задач поверх ``store``; общий для HTTP-приложения и воркера."""
    return Pipeline(
        artifacts_dir=settings.artifacts_dir,
        state=store,
        clock=clock,
        allowed_symbols=settings.allowed_symbols,
        max_staleness_s=settings.max_staleness_s,
        clock_skew_s=settings.clock_skew_s,
        tasks=_model_tasks(settings),
    )


def model_problems(pipeline: Pipeline) -> list[str]:
    """Перезагрузить модели; по метке на каждую задачу без рабочей модели (пусто = готов)."""
    _eager_load(pipeline)
    return _model_reasons(pipeline)


def _outbox_count(probe: Callable[[], int] | None) -> int:
    if probe is None:
        return 0
    try:
        return probe()
    except MarketScreenerError:
        return 0


def _model_tasks(settings: ServiceSettings) -> tuple[Task, ...]:
    """Включённые 1m-задачи моделей без decision (у пайплайна нет модели решений)."""
    tasks: list[Task] = []
    for task, timeframe in settings.enabled_task_pairs():
        if task is Task.DECISION or timeframe is not Timeframe.M1:
            continue
        if task not in tasks:
            tasks.append(task)
    if not tasks:
        msg = "enabled_tasks must include at least one 1m model task"
        raise ValueError(msg)
    return tuple(tasks)


def _eager_load(pipeline: Pipeline) -> None:
    """Сбросить кеш и загрузить задачи. Отсутствующая модель кешируется как недоступная."""
    pipeline.reload()
    for task in pipeline._tasks:
        pipeline._resolve(task)


def _state_ok(pipeline: Pipeline) -> bool:
    """True, если запрос ``SELECT 1`` в хранилище пайплайна выполнен успешно."""
    store = pipeline._state
    try:
        with store._lock:
            conn = store._conn
            if conn is None:
                return False
            row = conn.execute("SELECT 1").fetchone()
    except sqlite3.Error:
        return False
    return row is not None


def _model_reasons(pipeline: Pipeline) -> list[str]:
    reasons: list[str] = []
    for task in pipeline._tasks:
        label = _model_problem(pipeline, task)
        if label is not None:
            reasons.append(label)
    return reasons


def _model_problem(pipeline: Pipeline, task: Task) -> str | None:
    resolved = pipeline._resolve(task)
    if resolved.artifact is not None:
        return None
    kind = (
        "model_incompatible"
        if resolved.reason is ReasonCode.MODEL_INCOMPATIBLE
        else "model_unavailable"
    )
    return f"{kind}:{task.value}/{Timeframe.M1.value}"


def _models_loaded(pipeline: Pipeline) -> int:
    return sum(pipeline._resolve(task).artifact is not None for task in pipeline._tasks)


def _model_views(pipeline: Pipeline, hidden: tuple[str, ...]) -> list[ModelOut]:
    views: list[ModelOut] = []
    for task in pipeline._tasks:
        artifact = pipeline._resolve(task).artifact
        if artifact is None:
            continue
        manifest = artifact.manifest
        views.append(
            ModelOut(
                task=manifest.task.value,
                timeframe=manifest.timeframe.value,
                version=manifest.version,
                feature_schema_hash=manifest.feature_schema.hash,
                manifest=_public_manifest(manifest, hidden),
            )
        )
    return views


def _public_manifest(manifest: ModelManifest, hidden: tuple[str, ...]) -> dict[str, JsonValue]:
    try:
        raw: object = json.loads(manifest.model_dump_json())
    except (TypeError, ValueError):
        return {}
    parsed = _scrub_json(raw, hidden)
    if isinstance(parsed, dict):
        return parsed
    return {}


def _scrub_json(value: object, hidden: tuple[str, ...]) -> JsonValue:
    if value is None or isinstance(value, str | bool | int | float):
        return _scrub_scalar(value, hidden)
    if isinstance(value, list):
        return [_scrub_json(item, hidden) for item in value]
    if isinstance(value, dict):
        cleaned: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str) or _hidden_key(key):
                continue
            cleaned[key] = _scrub_json(item, hidden)
        return cleaned
    return None


def _scrub_scalar(value: str | bool | int | float | None, hidden: tuple[str, ...]) -> JsonValue:
    if isinstance(value, str):
        return redact_secrets(value, hidden)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _hidden_key(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in _HIDDEN_PARTS)


def _windows_response(outcome: PipelineOutcome) -> WindowsOut:
    results = [item.result for item in outcome.items if item.result is not None]
    items = [
        WindowItemOut(
            duplicate=item.duplicate,
            reason=None if item.reason is None else item.reason.value,
            processing_id=item.processing_id,
        )
        for item in outcome.items
    ]
    envelope = None if outcome.envelope_reason is None else outcome.envelope_reason.value
    return WindowsOut(envelope_reason=envelope, results=results, items=items)


def _record_outcome(ctx: _Ctx, outcome: PipelineOutcome) -> None:
    if not outcome.items:
        reason = "" if outcome.envelope_reason is None else outcome.envelope_reason.value
        ctx.metrics.inc_window("NO_SIGNAL", reason)
        _log_rejected(reason)
        return
    for item in outcome.items:
        _record_item(ctx, item)


def _record_item(ctx: _Ctx, item: ItemOutcome) -> None:
    result = item.result
    status = result.status.value if result is not None else "NO_SIGNAL"
    reason = "" if item.reason is None else item.reason.value
    ctx.metrics.inc_window(status, reason)
    if item.duplicate:
        ctx.metrics.inc_duplicate()
    publish_ms: float | None = None
    if item.publish and result is not None:
        ctx.metrics.inc_published()
        if ctx.publish_hook is not None:
            hook_started = time.perf_counter()
            _invoke_hook(ctx, ctx.publish_hook, result, item.processing_id)
            publish_ms = (time.perf_counter() - hook_started) * 1000.0
    _observe_stages(ctx, item, publish_ms)
    _log_item(ctx, item, publish_ms)


def _observe_stages(ctx: _Ctx, item: ItemOutcome, publish_ms: float | None) -> None:
    stages = item.stages
    if stages is None:
        return
    ctx.metrics.observe_stage("validate", stages.validate_ms)
    ctx.metrics.observe_stage("features", stages.features_ms)
    ctx.metrics.observe_stage("predict", stages.predict_ms)
    ctx.metrics.observe_stage("postprocess", stages.postprocess_ms)
    ctx.metrics.observe_stage("other", stages.other_ms)
    if publish_ms is not None:
        ctx.metrics.observe_stage("publish", publish_ms)


def _invoke_hook(
    ctx: _Ctx, hook: Callable[[MsResult], None], result: MsResult, processing_id: str | None
) -> None:
    try:
        hook(result)
    except Exception as exc:  # ошибка хука остаётся внутри процесса; ответ всё равно HTTP 200
        ctx.metrics.inc_publish_error()
        _log.warning(
            "publish.failed",
            extra={
                "event": "publish.failed",
                "processing_id": processing_id,
                "reason": type(exc).__name__,
            },
        )


def _note_latency(ctx: _Ctx, latency_ms: float) -> None:
    ctx.metrics.observe_latency(latency_ms)
    if latency_ms <= ctx.settings.latency_budget_ms:
        return
    ctx.metrics.inc_budget_exceeded()
    _log.warning(
        "latency.budget_exceeded",
        extra={"event": "latency.budget_exceeded", "latency_ms": latency_ms},
    )


def _log_item(ctx: _Ctx, item: ItemOutcome, publish_ms: float | None = None) -> None:
    result = item.result
    model_version: str | None = None
    timeframe: str | None = None
    window_end: str | None = None
    latency: float | None = None
    status: str | None = None
    if result is not None:
        status = result.status.value
        timeframe = result.timeframe.value
        window_end = _iso(result.window_end_ts)
        latency = result.latency_ms
        if result.model is not None and result.model.version is not None:
            model_version = result.model.version
    _log.info(
        "window.processed",
        extra={
            "event": "window.processed",
            "symbol": _safe_symbol(item.symbol, ctx.settings.allowed_symbols),
            "timeframe": timeframe,
            "window_end_ts": window_end,
            "processing_id": item.processing_id,
            "status": status,
            "reason": None if item.reason is None else item.reason.value,
            "latency_ms": latency,
            "model_version": model_version,
            **_stage_fields(item, publish_ms),
        },
    )


def _stage_fields(item: ItemOutcome, publish_ms: float | None) -> dict[str, float]:
    fields: dict[str, float] = {}
    stages = item.stages
    if stages is not None:
        fields.update(
            validate_ms=stages.validate_ms,
            features_ms=stages.features_ms,
            predict_ms=stages.predict_ms,
            postprocess_ms=stages.postprocess_ms,
            other_ms=stages.other_ms,
        )
    if publish_ms is not None:
        fields["publish_ms"] = publish_ms
    return fields


def _log_rejected(reason: str) -> None:
    _log.info(
        "window.rejected",
        extra={
            "event": "window.rejected",
            "symbol": None,
            "timeframe": None,
            "window_end_ts": None,
            "processing_id": None,
            "status": "NO_SIGNAL",
            "reason": reason or None,
            "latency_ms": None,
            "model_version": None,
        },
    )


def _safe_symbol(symbol: str | None, allowed: tuple[str, ...]) -> str | None:
    if symbol is None:
        return None
    if symbol in allowed or (ALL_SYMBOLS in allowed and is_log_safe_symbol(symbol)):
        return symbol[:_SYMBOL_MAX]
    return "<unlisted>"


def _iso(value: dt.datetime) -> str:
    return value.astimezone(dt.UTC).isoformat().replace("+00:00", "Z")


def _require_ctx(app: FastAPI) -> _Ctx:
    ctx: object = getattr(app.state, "ctx", None)
    if not isinstance(ctx, _Ctx):
        msg = "service app is not initialized"
        raise RuntimeError(msg)
    return ctx


def _pipeline(ctx: _Ctx) -> Pipeline:
    pipeline = ctx.pipeline
    if pipeline is None:
        msg = "service pipeline is not ready"
        raise RuntimeError(msg)
    return pipeline


def _sensitive(settings: ServiceSettings) -> tuple[str, ...]:
    """Значения секретных токенов и абсолютные пути состояния/артефактов, длинные первыми."""
    values = list(_secret_values(settings))
    for path in (settings.artifacts_dir, settings.state_db):
        text = str(path.resolve())
        if len(text) >= _MIN_SECRET_PATH:
            values.append(text)
    return tuple(sorted(set(values), key=len, reverse=True))


def _secret_values(settings: ServiceSettings) -> tuple[str, ...]:
    values: list[str] = []
    for secret in (settings.source_token, settings.source_password, settings.publisher_token):
        if secret is None:
            continue
        text = secret.get_secret_value()
        if text:
            values.append(text)
    return tuple(values)


def _content_length(request: Request) -> int | None:
    raw = request.headers.get("content-length")
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    if value < 0:
        return None
    return value


async def _read_capped(request: Request) -> bytes | None:
    declared = _content_length(request)
    if declared is not None and declared > MAX_BODY_BYTES:
        return None
    if declared is not None:
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return None
        return body
    return await _read_stream_capped(request)


async def _read_stream_capped(request: Request) -> bytes | None:
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_BODY_BYTES:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _set_body(request: Request, body: bytes) -> None:
    raw: object = request.scope.setdefault("state", {})
    if isinstance(raw, dict):
        raw["body"] = body


def _raw_body(request: Request) -> bytes:
    raw: object = request.scope.get("state")
    if isinstance(raw, dict):
        body: object = raw.get("body")
        if isinstance(body, bytes):
            return body
    return b""
