"""Static checks of the deployment files (no docker): non-root, healthcheck, outbox factory."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (ROOT / "deployment" / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = (ROOT / "deployment" / "docker-compose.yml").read_text(encoding="utf-8")
RUNTIME = DOCKERFILE.split("AS runtime", 1)[1]


def test_runtime_runs_as_non_root_uid_10001() -> None:
    assert "--uid 10001" in RUNTIME
    users = re.findall(r"^USER (\S+)", RUNTIME, re.MULTILINE)
    assert users
    assert users[-1] == "app"


def test_state_and_artifact_dirs_belong_to_the_runtime_user() -> None:
    for path in ("/app/state", "/app/artifacts"):
        assert path in RUNTIME
    assert re.search(r"chown\s+-R\s+app:app[^\n]*/app/state[^\n]*/app/artifacts", RUNTIME)
    assert "MS_STATE_DB=/app/state/ms.sqlite" in RUNTIME


def test_no_profile_garbage_and_healthcheck_present() -> None:
    assert "MS_PROFILE" not in DOCKERFILE
    assert "MS_PROFILE" not in COMPOSE
    assert re.search(r"^HEALTHCHECK .*--interval", RUNTIME, re.MULTILINE)
    assert "/health" in RUNTIME


def test_cmd_uses_the_outbox_factory_that_exists() -> None:
    cmd = RUNTIME.rsplit("CMD", 1)[1]
    assert "ms_trend.transport.worker:service_app_from_env" in cmd
    assert "--factory" in cmd
    module, _, name = "ms_trend.transport.worker:service_app_from_env".partition(":")
    assert callable(getattr(importlib.import_module(module), name))


def test_worker_container_has_no_http_healthcheck() -> None:
    worker = COMPOSE.split("fixture-source:", 1)[1]
    assert re.search(r"healthcheck:\s*\n\s+disable: true", worker)
