# Service image. Build context: repository root.
#   docker buildx build -f deployment/Dockerfile -t ms-trend-service:$(git rev-parse --short HEAD) .
# Base images are pinned by digest (multi-arch index: linux/amd64 and linux/arm64). Dependencies
# come from requirements.txt (`make export-requirements`, exported from uv.lock with hashes) and
# are installed with --require-hashes; only the runtime learner library (LightGBM) is included.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN uv venv /app/.venv
COPY requirements.txt ./
RUN uv pip install --python /app/.venv/bin/python --require-hashes --no-deps -r requirements.txt

# The project wheel is built offline by a hash-pinned hatchling in its own venv (no build isolation,
# so nothing unpinned is fetched); the runtime venv gets only the wheel.
COPY requirements-build.txt ./
RUN uv venv /opt/build \
    && uv pip install --python /opt/build/bin/python --require-hashes --no-deps -r requirements-build.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN /opt/build/bin/python -m hatchling build -t wheel -d /tmp/wheel \
    && uv pip install --python /app/.venv/bin/python --no-deps /tmp/wheel/*.whl

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/state /app/artifacts \
    && chown -R app:app /app/state /app/artifacts

WORKDIR /app

COPY --from=builder --chown=app:app /app/.venv /app/.venv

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
