FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev

FROM python:3.12-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/state /app/artifacts \
    && chown -R app:app /app/state /app/artifacts

WORKDIR /app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=builder --chown=app:app /app/src /app/src

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MS_ARTIFACTS_DIR=/app/artifacts \
    MS_STATE_DB=/app/state/ms.sqlite \
    MS_HOST=0.0.0.0 \
    MS_PORT=8000

USER app

EXPOSE 8000

# Liveness only: /ready is 503 until a model is active and must not restart the container.
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD curl -fsS "http://localhost:${MS_PORT}/health" || exit 1

# Service with the outbox (state -> outbox reconcile, background flush). Settings: MS_* env only.
CMD ["sh", "-c", "exec uvicorn ms_trend.transport.worker:service_app_from_env --factory --host \"$MS_HOST\" --port \"$MS_PORT\""]
