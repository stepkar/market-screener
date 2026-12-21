"""Docker-контур: fixture-source -> mock-receiver (``make e2e``, маркер ``e2e``).

Тот же сценарий и эталонные ответы, что в ``test_contour_inprocess.py``, но в реальных
контейнерах (``deployment/docker-compose.yml``). Пропускается, если Docker недоступен.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import urllib.request
import uuid
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

    from e2e.conftest import Contour

pytestmark = pytest.mark.e2e

COMPOSE_TIMEOUT_S = 900


def _docker_ready() -> bool:
    docker = shutil.which("docker")
    if docker is None:
        return False
    probe = subprocess.run(  # noqa: S603
        [docker, "info"], capture_output=True, check=False, timeout=60
    )
    return probe.returncode == 0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def compose(request: pytest.FixtureRequest, contour: type[Contour]) -> Iterator[Any]:
    """Пара ``(run, port)``; доп. env задаётся через ``parametrize(..., indirect=True)``."""
    if not _docker_ready():
        pytest.skip("docker is not available")
    root = contour.stream.parents[2]
    artifacts = root / ".e2e" / "artifacts"
    shutil.rmtree(artifacts, ignore_errors=True)
    contour.prepare_artifacts(artifacts)
    port = _free_port()
    env = {
        **os.environ,
        "MS_ARTIFACTS_HOST": str(artifacts),
        "MS_RECEIVER_PORT": str(port),
        # эталонный поток ждёт UNKNOWN_SYMBOL для DOGEUSDT; по умолчанию в compose стоит `*`
        "MS_ALLOWED_SYMBOLS": "BTCUSDT,ETHUSDT",
        **getattr(request, "param", {}),
    }
    base = [
        "docker",
        "compose",
        "-f",
        str(root / "deployment" / "docker-compose.yml"),
        "--profile",
        "contour",
        "-p",
        f"ms-e2e-{uuid.uuid4().hex[:8]}",
    ]

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            [*base, *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=COMPOSE_TIMEOUT_S,
        )

    try:
        yield run, port
    finally:
        run("down", "-v", "--remove-orphans")


def _received(port: int) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/received"
    with urllib.request.urlopen(url, timeout=10) as response:
        payload: dict[str, Any] = json.load(response)
    return payload


def test_contour_in_docker(compose: Any, contour: type[Contour]) -> None:
    run, port = compose
    up = run("up", "--build", "-d", "--wait", "mock-receiver")
    assert up.returncode == 0, up.stderr
    worker = run("run", "--rm", "--build", "fixture-source")
    assert worker.returncode == 0, worker.stdout + worker.stderr
    assert "published=11" in worker.stdout + worker.stderr
    report = _received(port)
    assert report["count"] == 9
    contour.assert_matches_golden(contour.check_contour(report))

    # перезапуск воркера с чистым state (tmpfs): те же ключи снова -> дедупликация на приёмнике
    again = run("run", "--rm", "fixture-source")
    assert again.returncode == 0, again.stdout + again.stderr
    after = _received(port)
    assert after["count"] == 9
    assert after["duplicates"] == 9
    assert [e["payload"] for e in after["items"]] == [e["payload"] for e in report["items"]]


@pytest.mark.parametrize("compose", [{"MS_OUTPUT_FORMAT": "mifi-signal.v0"}], indirect=True)
def test_mifi_signal_contour_in_docker(compose: Any, contour: type[Contour]) -> None:
    """Контейнеры с ``MS_OUTPUT_FORMAT=mifi-signal.v0``: приходят только OK-окна, по одному разу."""
    run, port = compose
    up = run("up", "--build", "-d", "--wait", "mock-receiver")
    assert up.returncode == 0, up.stderr
    worker = run("run", "--rm", "--build", "fixture-source")
    assert worker.returncode == 0, worker.stdout + worker.stderr
    report = _received(port)
    assert (report["count"], report["duplicates"], report["rejected"]) == (3, 0, 0)
    payloads = [e["payload"] for e in report["items"]]
    assert {p["contract_version"] for p in payloads} == {"mifi-signal.v0"}
    assert {p["status"] for p in payloads} == {"OK"}
    ok_golden = [m for m in contour.golden() if m["status"] == "OK"]
    assert [e["idempotency_key"] for e in report["items"]] == [
        m["processing_id"] for m in ok_golden
    ]
