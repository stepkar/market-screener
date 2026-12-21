"""Тест контура на обученном артефакте LightGBM вместо dummy-модели (без Docker).

Артефакт обучается через ``reproduce part1 --fixtures`` во временном каталоге модуля; второй кейс
прогоняет активный артефакт репозитория (на реальных данных) и пропускается, если его нет. Эталон
относится к dummy-артефакту, поэтому здесь проверяется семантика: статусы, причины, привязка к
модели, вероятности, совпадение с офлайн-головой и идемпотентность повторного прохода.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pytest

from ms_trend.core.config import ServiceSettings
from ms_trend.core.types import RunMode
from ms_trend.models.artifact import load_artifact
from ms_trend.models.registry import Registry
from ms_trend.reproduce import run_reproduce_part1
from ms_trend.service.pipeline import _direction_head
from ms_trend.transport.worker import run_source

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from e2e.conftest import Contour

ROOT = Path(__file__).resolve().parents[2]
KEY = "direction_state/1m"
NAMES = ("SELL_HOLD", "NEUTRAL", "BUY_HOLD")
REPO_ARTIFACTS = ROOT / "artifacts"


@contextmanager
def _in_repo() -> Iterator[None]:
    old = Path.cwd()
    os.chdir(ROOT)
    try:
        yield
    finally:
        os.chdir(old)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Каталог артефактов с активной моделью LightGBM, обученной на фикстурах."""
    work = tmp_path_factory.mktemp("trained")
    with _in_repo():
        run_reproduce_part1(raw_dir=Path(), workdir=work, fixtures=True)
    return work / "artifacts"


def _active(artifacts: Path) -> Path | None:
    try:
        version = Registry(artifacts).active(KEY)
    except Exception:  # нет реестра или указателя — запускать нечего
        return None
    if version is None:
        return None
    path = artifacts / KEY / str(version)
    return path if path.is_dir() else None


def _settings(artifacts: Path, state: Path) -> ServiceSettings:
    return ServiceSettings(
        mode=RunMode.SHADOW,
        artifacts_dir=artifacts,
        state_db=state / "ms.sqlite",
        allowed_symbols=("BTCUSDT", "ETHUSDT"),
        max_staleness_s=900.0,
        publisher="http",
        publisher_url="http://mock-receiver:9000/results",
        retry_max_attempts=3,
        retry_max_elapsed_s=5.0,
        log_format="json",
    )


@pytest.fixture
def via_mock(monkeypatch: pytest.MonkeyPatch) -> Callable[[httpx.MockTransport], None]:
    real = httpx.Client

    def install(transport: httpx.MockTransport) -> None:
        def factory(**kwargs: Any) -> httpx.Client:
            return real(transport=transport, **kwargs)

        monkeypatch.setattr(httpx, "Client", factory)

    return install


def _offline(artifact: Path, item: dict[str, Any]) -> tuple[list[float], int, float]:
    """Итоговые вероятности, код класса и уверенность головы на окне элемента.

    Конфиг признаков берётся из самого артефакта, как в сервисе: модель из репозитория
    может использовать более старую версию признаков, чем текущий конфиг задачи.
    """
    head = _direction_head(load_artifact(artifact))
    window = np.asarray(item["features"], dtype=np.float64)
    end = np.asarray([int(item["windowEndTimestamp"])], dtype=np.int64)
    out = head.predict_windows(window[None, :, :], end)
    proba, confidence = out.reported()
    return proba[0].tolist(), int(out.labels[0]), float(confidence[0])


def _run_contour(
    artifacts: Path,
    tmp_path: Path,
    contour: type[Contour],
    via_mock: Callable[[httpx.MockTransport], None],
) -> None:
    artifact = _active(artifacts)
    assert artifact is not None
    manifest = load_artifact(artifact).manifest
    receiver = contour.make_receiver()
    via_mock(contour.transport_for(receiver))
    settings = _settings(artifacts, tmp_path / "state")
    counters = run_source(settings, contour.stream)
    assert counters.failed == 0
    assert counters.pending == 0
    first = receiver.received()
    messages = contour.check_contour(first)
    items = {
        (item["symbol"], contour.window_end_iso(item)): item
        for _, item in contour.stream_items()
        if item["state"] == "READY" and len(item["features"]) == item["pointsCollected"] == 64
    }
    for message in messages:
        if message["status"] != "OK":
            assert message["prediction"] is None
            continue
        assert message["model"]["version"] == artifact.name
        assert message["model"]["feature_schema_hash"] == manifest.feature_schema.hash
        probabilities = message["prediction"]["probabilities"]
        assert set(probabilities) == set(NAMES)
        assert math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-9)
        confidence = message["prediction"]["confidence"]
        assert 0.0 <= confidence <= 1.0
        code = message["prediction"]["code"]
        assert confidence == pytest.approx(probabilities[NAMES[code + 1]], abs=1e-12)
        item = items[(message["symbol"], message["window_end_ts"])]
        proba, label, offline_confidence = _offline(artifact, item)
        assert [probabilities[n] for n in NAMES] == pytest.approx(proba, abs=1e-6)
        assert code == label
        assert confidence == pytest.approx(offline_confidence, abs=1e-6)
    again = run_source(settings, contour.stream)
    second = receiver.received()
    assert again.duplicates == 4  # 3 OK-окна из хранилища состояния + duplicate_b
    assert second["count"] == first["count"]
    assert second["duplicates"] == 0
    assert second["items"] == first["items"]


def test_contour_on_the_fixture_trained_model(
    trained: Path,
    tmp_path: Path,
    contour: type[Contour],
    via_mock: Callable[[httpx.MockTransport], None],
) -> None:
    artifact = _active(trained)
    assert artifact is not None
    manifest = load_artifact(artifact).manifest
    assert "lightgbm" in str(manifest.model_format)
    assert manifest.calibration["method"] == "prior_shift"
    _run_contour(trained, tmp_path, contour, via_mock)


def test_contour_on_the_active_repository_model(
    tmp_path: Path,
    contour: type[Contour],
    via_mock: Callable[[httpx.MockTransport], None],
) -> None:
    if _active(REPO_ARTIFACTS) is None:
        pytest.skip("no active direction_state/1m artifact in artifacts/ (trained on real data)")
    _run_contour(REPO_ARTIFACTS, tmp_path, contour, via_mock)
