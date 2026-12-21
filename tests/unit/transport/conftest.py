"""Общие фикстуры: реальные ``MsResult`` и фабрика настроек для тестов транспорта."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest

from ms_trend.core.config import ServiceSettings
from ms_trend.models.dummy import make_dummy_artifact
from ms_trend.models.registry import Registry
from ms_trend.service.clock import ReplayClock
from ms_trend.service.contract import MsResult
from ms_trend.service.pipeline import Pipeline
from ms_trend.service.state import StateStore
from ms_trend.transport.sources import FixtureSource, stream_start

if TYPE_CHECKING:
    from collections.abc import Callable


ROOT = Path(__file__).resolve().parents[3]
STREAMS = ROOT / "fixtures" / "streams"
KEY = "direction_state/1m"


@pytest.fixture
def artifacts(tmp_path: Path) -> Path:
    root = tmp_path / "artifacts"
    path = make_dummy_artifact(root, created_at=dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC))
    Registry(root).activate(KEY, path.name)
    return root


@pytest.fixture
def make_settings(tmp_path: Path, artifacts: Path) -> Callable[..., ServiceSettings]:
    def factory(**overrides: object) -> ServiceSettings:
        values: dict[str, object] = {
            "artifacts_dir": artifacts,
            "state_db": tmp_path / "state" / "ms.sqlite",
            "allowed_symbols": ("BTCUSDT", "ETHUSDT"),
            "max_staleness_s": 900.0,
            "log_format": "json",
        }
        values.update(overrides)
        return ServiceSettings(**values)  # type: ignore[arg-type]

    return factory


@pytest.fixture
def replay(
    make_settings: Callable[..., ServiceSettings],
) -> Callable[[str], tuple[Pipeline, FixtureSource, StateStore]]:
    """``replay("contour.jsonl") -> (pipeline, source, store)`` поверх ReplayClock."""

    def build(name: str) -> tuple[Pipeline, FixtureSource, StateStore]:
        settings = make_settings()
        path = STREAMS / name
        clock = ReplayClock(stream_start(path))
        store = StateStore(":memory:")
        pipeline = Pipeline(
            artifacts_dir=settings.artifacts_dir,
            state=store,
            clock=clock,
            allowed_symbols=settings.allowed_symbols,
            max_staleness_s=settings.max_staleness_s,
        )
        return pipeline, FixtureSource(path, clock), store

    return build


@pytest.fixture
def as_no_signal() -> Callable[[MsResult, str], MsResult]:
    """``as_no_signal(ok_result, "MODEL_ERROR")``: то же окно и processing_id, но NO_SIGNAL."""

    def convert(result: MsResult, reason: str) -> MsResult:
        data = result.model_dump(mode="json")
        data.update(status="NO_SIGNAL", reason=reason, prediction=None)
        return MsResult.model_validate(data)

    return convert


@pytest.fixture
def results(
    replay: Callable[[str], tuple[Pipeline, FixtureSource, StateStore]],
) -> list[MsResult]:
    """Десять OK-результатов из ``ready_sequence.jsonl`` с разными processing_id."""
    pipeline, source, _ = replay("ready_sequence.jsonl")
    out: list[MsResult] = []
    for line in source.read():
        for item in pipeline.process(line).items:
            assert item.result is not None
            out.append(item.result)
    assert len({r.processing_id for r in out}) == len(out) == 10
    return out


# --- Заглушки API-клиента -----------------------------------------------------------------

WINDOW_END_MS = 1_767_230_520_000  # windowEnd из fixtures/windows/ready.json
BAR_MS = 60_000


def api_envelope(end_ms: int = WINDOW_END_MS, symbols: tuple[str, ...] = ("BTCUSDT",)) -> str:
    """Конверт ``ready.json`` с пересчитанным концом каждого окна на ``end_ms`` (open бара)."""
    base = json.loads((ROOT / "fixtures" / "windows" / "ready.json").read_text("utf-8"))
    template = base["items"][0]
    items = []
    for symbol in symbols:
        item = dict(template)
        item.update(
            symbol=symbol,
            windowEndTimestamp=end_ms,
            windowStartTimestamp=end_ms - 63 * BAR_MS,
        )
        items.append(item)
    base["items"] = items
    return json.dumps(base)


class FakeApi:
    """Обработчик для ``httpx.MockTransport``: отдаёт сценарий, затем ``default``.

    Элемент сценария — ``httpx.Response``, исключение или функция ``request -> Response``.
    """

    def __init__(self, default: str | None = None) -> None:
        self.default = default if default is not None else api_envelope()
        self.script: list[httpx.Response | Exception | Callable[[httpx.Request], httpx.Response]]
        self.script = []
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            if callable(step):
                return step(request)
            return step
        return httpx.Response(200, text=self.default)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


@pytest.fixture
def fake_api() -> FakeApi:
    return FakeApi()


@pytest.fixture
def make_envelope() -> Callable[..., str]:
    return api_envelope
