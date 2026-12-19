"""Static checks of the deployment files (no docker): non-root, healthcheck, outbox factory."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import yaml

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


TRAIN = (ROOT / "deployment" / "Dockerfile.train").read_text(encoding="utf-8")


def test_train_image_is_cpu_only_and_locked() -> None:
    assert TRAIN.startswith("# ") or "FROM python:3.12-slim" in TRAIN
    assert re.search(r"^FROM python:3\.12-slim", TRAIN, re.MULTILINE)
    assert "--require-hashes" in TRAIN
    assert "requirements-train.txt" in TRAIN
    assert "uv sync" not in TRAIN
    assert "libgomp1" in TRAIN
    for gpu in ("cuda", "nvidia"):
        assert gpu not in TRAIN.lower().replace("no gpu", "")


def test_train_image_runs_reproduce_part1_unprivileged() -> None:
    assert "UV_NO_SYNC=1" in TRAIN  # `uv run` must not reach for the network at run time
    assert re.search(r"^CMD \[.*reproduce-part1", TRAIN, re.MULTILINE)
    assert "make" in TRAIN
    users = re.findall(r"^USER (\S+)", TRAIN, re.MULTILINE)
    assert users
    assert users[-1] == "app"


def test_train_image_copies_what_the_chain_reads() -> None:
    copied = " ".join(re.findall(r"^COPY (?:--\S+ )*(.+)$", TRAIN, re.MULTILINE))
    for needed in ("configs", "fixtures", "manifests", "Makefile", "src", "uv.lock"):
        assert needed in copied, needed
    for rel in ("configs", "fixtures", "manifests", "Makefile", "src", "uv.lock", "README.md"):
        assert (ROOT / rel).exists(), rel


MOCK_RECEIVER = (ROOT / "deployment" / "mock_receiver" / "Dockerfile").read_text(encoding="utf-8")
SERVICE_BUILDER = DOCKERFILE.split("AS runtime", 1)[0]
DIGEST = re.compile(r"^FROM python:3\.12-slim@sha256:[0-9a-f]{64}( AS \w+)?$", re.MULTILINE)
SERVICES = yaml.safe_load(COMPOSE)["services"]


def test_base_images_are_pinned_by_digest() -> None:
    for text, count in ((DOCKERFILE, 2), (TRAIN, 1), (MOCK_RECEIVER, 1)):
        assert len(DIGEST.findall(text)) == count
        assert not re.search(r"^FROM [^@\n]+$", text.replace("FROM scratch", ""), re.MULTILINE)
        assert ":latest" not in text
    for text in (DOCKERFILE, TRAIN):
        assert re.search(r"--from=ghcr\.io/astral-sh/uv:\d+\.\d+\.\d+@sha256:[0-9a-f]{64} ", text)


def test_dependencies_install_from_hashed_requirements() -> None:
    assert "--require-hashes" in SERVICE_BUILDER
    assert "requirements.txt" in SERVICE_BUILDER
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    train_requirements = (ROOT / "requirements-train.txt").read_text(encoding="utf-8")
    for text in (requirements, train_requirements):
        assert "--hash=sha256:" in text
    packages = [ln for ln in requirements.splitlines() if re.match(r"^[A-Za-z0-9_.\-\[\]]+==", ln)]
    assert packages
    assert all("\\" in ln for ln in packages)  # every pin is followed by hashes
    assert not re.search(
        r"^(xgboost|catboost|torch)==", requirements, re.MULTILINE
    )  # LightGBM only
    assert re.search(r"^lightgbm==", requirements, re.MULTILINE)


def test_dockerignore_keeps_requirements_and_data_out() -> None:
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for kept in ("requirements.txt", "requirements-train.txt", "requirements-build.txt"):
        assert kept not in ignored
    for name in ("data", "artifacts", ".git", "dist", "build", "runs", ".env", "**/.env"):
        assert name in ignored, name


def test_project_wheel_is_built_by_a_hash_pinned_hatchling() -> None:
    build = (ROOT / "requirements-build.txt").read_text(encoding="utf-8")
    pin = re.search(r"^hatchling==(\S+) \\$", build, re.MULTILINE)
    assert pin
    assert f'requires = ["hatchling=={pin.group(1)}"]' in (ROOT / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert f"HATCHLING_VERSION := {pin.group(1)}" in (ROOT / "Makefile").read_text(encoding="utf-8")
    packages = [ln for ln in build.splitlines() if re.match(r"^[A-Za-z0-9_.\-]+==", ln)]
    assert all(ln.endswith("\\") for ln in packages)  # every pin is followed by hashes
    for dockerfile in (SERVICE_BUILDER, TRAIN):
        assert "--require-hashes --no-deps -r requirements-build.txt" in dockerfile
        assert "-m hatchling build -t wheel" in dockerfile
        assert not re.search(r"uv pip install [^\n]*--no-deps \.\s*$", dockerfile, re.MULTILINE)


def test_train_profile_writes_only_to_its_output_directory() -> None:
    train = SERVICES["train"]
    targets = {v.split("}:")[1].removesuffix(":ro") for v in train["volumes"]}
    assert targets == {"/app/data/marketscreener-2026-10-v1", "/app/out"}
    assert "WORKDIR=/app/out" in train["command"]
    assert "${MS_TRAIN_OUT_HOST:-../build/train-out}:/app/out" in train["volumes"]
    # the frozen split and the reference baked into the image stay read-only for the app user
    chowned = re.search(r"chown -R app:app ([^\n]+)", TRAIN)
    assert chowned
    assert "/app/manifests" not in chowned.group(1)


def test_live_worker_keeps_state_across_restarts() -> None:
    worker = SERVICES["api-worker"]
    assert "tmpfs" not in worker
    assert "live-state:/app/state" in worker["volumes"]
    assert worker["environment"]["MS_STATE_DB"] == "/app/state/ms.sqlite"
    assert "live-state" in yaml.safe_load(COMPOSE)["volumes"]


def test_compose_profiles() -> None:
    profiles = {name: set(service["profiles"]) for name, service in SERVICES.items()}
    assert profiles == {
        "mock-receiver": {"contour", "live", "live-mock"},
        "service": {"contour", "live", "live-mock"},
        "fixture-source": {"contour"},
        "api-worker": {"live"},
        "mock-api": {"live-mock"},
        "api-worker-mock": {"live-mock"},
        "train": {"train"},
    }


def test_compose_mounts_data_and_artifacts_not_copies() -> None:
    for name in ("service", "fixture-source", "api-worker", "api-worker-mock"):
        assert any(v.endswith("/artifacts:ro") for v in SERVICES[name]["volumes"]), name
    raw = [v for v in SERVICES["train"]["volumes"] if "marketscreener-2026-10-v1" in v]
    assert len(raw) == 1
    assert raw[0].endswith(":ro")
    for dockerfile in (DOCKERFILE, TRAIN):
        copied = " ".join(re.findall(r"^COPY (?:--\S+ )*(.+)$", dockerfile, re.MULTILINE))
        assert "data" not in copied.split()
        assert "artifacts" not in copied.split()


def test_compose_keeps_wildcard_symbols_and_staleness_defaults() -> None:
    environment = SERVICES["service"]["environment"]
    assert environment["MS_ALLOWED_SYMBOLS"] == "${MS_ALLOWED_SYMBOLS:-*}"
    assert environment["MS_MAX_STALENESS_S"] == "${MS_MAX_STALENESS_S:-900}"


def test_env_example_has_no_secrets_and_covers_compose_variables() -> None:
    example = (ROOT / "deployment" / ".env.example").read_text(encoding="utf-8")
    values = dict(
        line.split("=", 1) for line in example.splitlines() if line and not line.startswith("#")
    )
    for token in ("MS_PUBLISHER_TOKEN", "MS_SOURCE_TOKEN"):
        assert values[token] == ""
    for variable in set(re.findall(r"\$\{(MS_[A-Z_]+)[:}]", COMPOSE)):
        assert variable in values, variable


def test_images_are_tagged_by_git_sha_or_version() -> None:
    assert SERVICES["service"]["image"] == "ms-trend-service:${MS_IMAGE_TAG:-dev}"
    assert SERVICES["train"]["image"] == "ms-trend-train:${MS_IMAGE_TAG:-dev}"
    assert SERVICES["mock-receiver"]["image"] == "ms-mock-receiver:${MS_RECEIVER_VERSION:-2.0}"
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "MS_IMAGE_TAG=$(GIT_SHA)" in makefile
    assert "linux/amd64,linux/arm64" in makefile


def test_api_workers_record_into_their_state_volume() -> None:
    for name, volume in (("api-worker", "live-state"), ("api-worker-mock", "live-mock-state")):
        worker = SERVICES[name]
        assert "tmpfs" not in worker
        assert f"{volume}:/app/state" in worker["volumes"]
        env = worker["environment"]
        assert env["MS_SOURCE"] == "api"
        assert env["MS_SOURCE_RECORD_DIR"] == "/app/state/api-raw"  # inside the volume
        assert env["MS_STATE_DB"] == "/app/state/ms.sqlite"
        assert worker["command"][-1] == "--loop"
        assert worker["stop_grace_period"] == "30s"
    assert set(yaml.safe_load(COMPOSE)["volumes"]) == {"live-state", "live-mock-state"}


def test_api_workers_publish_the_status_port_on_loopback_only() -> None:
    for name in ("api-worker", "api-worker-mock"):
        worker = SERVICES[name]
        assert worker["ports"] == ["127.0.0.1:8100:8100"], name
        env = worker["environment"]
        assert env["MS_STATUS_PORT"] == "8100"
        assert env["MS_STATUS_HOST"] == "0.0.0.0"  # noqa: S104 # in the container; the host side is loopback
    assert SERVICES["api-worker-mock"]["environment"]["MS_STATUS_KIND"] == "mock"
    assert "MS_STATUS_KIND" not in SERVICES["api-worker"]["environment"]
    for name in ("service", "mock-receiver", "mock-api"):
        assert not any("8100" in str(p) for p in SERVICES[name].get("ports", [])), name


def test_mock_worker_points_at_the_mock_and_never_gets_credentials() -> None:
    env = SERVICES["api-worker-mock"]["environment"]
    assert env["MS_SOURCE_URL"].startswith("http://mock-api:")
    assert env["MS_SOURCE_AUTH"] == "none"
    assert not {"MS_SOURCE_TOKEN", "MS_SOURCE_PASSWORD"} & set(env)
    assert "mock-api" in SERVICES["api-worker-mock"]["depends_on"]


def test_live_worker_takes_credentials_only_from_the_environment() -> None:
    env = SERVICES["api-worker"]["environment"]
    for name in ("TOKEN", "PASSWORD", "USER", "URL"):
        assert env[f"MS_SOURCE_{name}"] == f"${{MS_SOURCE_{name}:-}}"
    assert "mock-api" not in SERVICES["api-worker"].get("depends_on", {})


MOCK_API = (ROOT / "deployment" / "mock_api" / "Dockerfile").read_text(encoding="utf-8")


def test_mock_api_image_is_pinned_unprivileged_and_has_no_real_data() -> None:
    assert len(DIGEST.findall(MOCK_API)) == 1
    users = re.findall(r"^USER (\S+)", MOCK_API, re.MULTILINE)
    assert users
    assert users[-1] == "app"
    copied = " ".join(re.findall(r"^COPY (?:--\S+ )*(.+)$", MOCK_API, re.MULTILINE))
    assert "fixtures/raw/sample_minutes.csv" in copied
    assert "data/marketscreener" not in copied
    assert "/data" not in copied.replace("./data/sample_minutes.csv", "")


def test_recordings_never_enter_git_or_images() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert "/state/" in gitignore
    assert "state" in (ROOT / ".dockerignore").read_text(encoding="utf-8").split()


def test_make_targets_for_live_profiles() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert re.search(r"^live:.*\n\t.*--profile live up", makefile, re.MULTILINE)
    assert re.search(r"^live-mock:.*\n\t.*--profile live-mock up", makefile, re.MULTILINE)
    assert "--profile live-mock --profile train down" in makefile
