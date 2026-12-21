"""Live-статус: счётчики, кольцевые буферы, снапшот, HTTP, без секретов, связка с воркером."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pandas as pd
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.core.errors import ConfigError
from ms_trend.core.types import ReasonCode, ResultStatus
from ms_trend.evaluation.online_paper import OnlinePaperTrader
from ms_trend.evaluation.paper_trade import positions_from_signals, prepare_bars
from ms_trend.research.paper_trade import DEFAULT_LIVE_PAPER_JSON, run_recorded_paper_trade
from ms_trend.service.clock import ReplayClock, datetime_to_ms, ms_to_datetime
from ms_trend.service.pipeline import Pipeline, PipelineOutcome
from ms_trend.service.state import StateStore
from ms_trend.transport import live_status, worker
from ms_trend.transport.live_status import MAX_KEYS, LiveMonitor, StatusServer, snapshot_path
from ms_trend.transport.recorder import PollRecord, PollRecorder, body_digest
from ms_trend.transport.sources import ApiSource, ApiSourceConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from ms_trend.core.config import ServiceSettings
    from transport.conftest import FakeApi

BAR = 60_000
END = 1_767_230_520_000  # windowEnd из fixtures/windows/ready.json
ROOT = Path(__file__).resolve().parents[3]
TOKEN = "LIVE_TOKEN_987"  # noqa: S105
SECRET_URL = "https://ds.example:8443/secret/path?apikey=QUERYSECRET"  # noqa: S105


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def get(port: int, path: str) -> tuple[int, Any]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


class Rig:
    """Реальный пайплайн на ReplayClock и монитор с подачей данных как в воркере."""

    def __init__(self, settings: ServiceSettings, **monitor_args: Any) -> None:
        self.clock = ReplayClock(ms_to_datetime(END + 5 * BAR))
        self.pipeline = Pipeline(
            artifacts_dir=settings.artifacts_dir,
            state=StateStore(":memory:"),
            clock=self.clock,
            allowed_symbols=settings.allowed_symbols,
            max_staleness_s=settings.max_staleness_s,
        )
        self.trader = OnlinePaperTrader(cost_bps=0.0)
        self.monitor = LiveMonitor(clock=self.clock, trader=self.trader, **monitor_args)

    def feed(self, raw: str, receive_ts_ms: int | None = None) -> None:
        if receive_ts_ms is not None:
            self.clock.set(ms_to_datetime(receive_ts_ms))
        self.monitor.observe(raw, self.pipeline.process(raw), receive_ts_ms)


@pytest.fixture
def rig(make_settings: Callable[..., ServiceSettings]) -> Rig:
    return Rig(make_settings(), kind="mock", url=SECRET_URL)


def with_warmup(raw: str) -> str:
    envelope = json.loads(raw)
    warm = json.loads((ROOT / "fixtures" / "windows" / "warmup.json").read_text("utf-8"))
    item = dict(warm["items"][0])
    item["symbol"] = "ETHUSDT"
    envelope["items"].append(item)
    return json.dumps(envelope)


def test_status_counts_states_results_and_age(rig: Rig, make_envelope: Callable[..., str]) -> None:
    raw = with_warmup(make_envelope(END, ("BTCUSDT",)))
    rig.feed(raw, END + 5 * BAR)
    rig.feed(raw, END + 5 * BAR + 30_000)  # те же окна повторно — дубликаты
    status = rig.monitor.status()
    assert status["source"] == "mock"
    assert status["api_host"] == "ds.example:8443"  # только хост, без пути и query
    assert status["envelopes"] == 2
    assert status["items_by_state"] == {"READY": 2, "WARMUP": 2}
    assert status["warmup_reasons"] == {"not_enough_points": 2}
    results = status["results"]
    # WARMUP не сохраняется, поэтому учитывается в каждом опросе; OK-окно повторяется один раз
    assert results == {"NO_SIGNAL/WARMUP": 2, "OK": 1, "OK/DUPLICATE": 1}
    age = status["age_from_close"]
    assert age["n"] == 1  # дубликаты не считаются новыми окнами
    assert age["median_ms"] == age["p95_ms"] == age["max_ms"] == 4 * BAR
    assert age["share_over_15min"] == 0.0
    assert status["poll"] is None
    assert status["uptime_s"] >= 0


def test_age_stats_share_over_the_limit(rig: Rig, make_envelope: Callable[..., str]) -> None:
    for i, minutes in enumerate((4, 5, 20, 30)):
        raw = make_envelope(END + i * BAR, ("BTCUSDT",))
        rig.feed(raw, END + i * BAR + BAR + minutes * BAR)
    age = rig.monitor.status()["age_from_close"]
    assert age["n"] == 4
    assert age["median_ms"] == 12.5 * BAR
    assert age["max_ms"] == 30 * BAR
    assert age["p95_ms"] == 30 * BAR
    assert age["share_over_15min"] == 0.5


def test_recent_is_newest_first_without_duplicates(
    rig: Rig, make_envelope: Callable[..., str]
) -> None:
    first = make_envelope(END, ("BTCUSDT", "ETHUSDT"))
    rig.feed(first, END + 5 * BAR)
    rig.feed(first, END + 5 * BAR + 1000)
    rig.feed(make_envelope(END + BAR, ("BTCUSDT",)), END + 6 * BAR)
    rows = rig.monitor.recent(50)
    assert [r["window_end_ts"] for r in rows] == [END + BAR, END, END]
    top = rows[0]
    assert top["symbol"] == "BTCUSDT"
    assert top["receive_ts"] == END + 6 * BAR
    assert top["age_from_close_ms"] == 4 * BAR
    assert top["status"] == "OK"
    assert set(top["probabilities"]) == {"SELL_HOLD", "NEUTRAL", "BUY_HOLD"}
    assert 0.0 <= top["confidence"] <= 1.0
    assert len(rig.monitor.recent(2)) == 2
    assert rig.monitor.recent(0) == []
    assert rig.monitor.status()["model_version"]


def test_rejected_envelope_is_counted(rig: Rig) -> None:
    rig.feed("not json", END + 5 * BAR)
    status = rig.monitor.status()
    assert status["envelopes"] == 1
    assert status["envelopes_rejected"] == {"SCHEMA_ERROR": 1}
    assert status["items_by_state"] == {}
    assert rig.monitor.recent() == []


def test_unsafe_labels_are_not_echoed(rig: Rig, make_envelope: Callable[..., str]) -> None:
    envelope = json.loads(with_warmup(make_envelope(END, ("BTCUSDT",))))
    envelope["items"][1]["reason"] = "<script>alert(1)</script>"
    rig.feed(json.dumps(envelope), END + 5 * BAR)
    assert rig.monitor.status()["warmup_reasons"] == {"other": 1}


def test_ring_buffers_are_bounded(
    make_settings: Callable[..., ServiceSettings], make_envelope: Callable[..., str]
) -> None:
    rig = Rig(make_settings(), recent_max=3, age_window=2)
    for i in range(6):
        rig.feed(make_envelope(END + i * BAR, ("BTCUSDT",)), END + (i + 6) * BAR)
    assert len(rig.monitor.recent(100)) == 3
    assert rig.monitor.status()["age_from_close"]["n"] == 2


def test_paper_state_feeds_from_ready_windows_and_receive_time(
    rig: Rig, make_envelope: Callable[..., str]
) -> None:
    rig.feed(make_envelope(END, ("BTCUSDT",)), END + 5 * BAR)  # получено через 5 мин после конца
    paper = rig.monitor.paper()
    assert paper["source"] == "api"  # метка самого трейдера (стенд создаёт его вручную)
    assert paper["symbols"] == 1
    assert paper["bars"] == 64
    assert paper["pending_signals"] == 1
    assert paper["disclaimer"].startswith("Not a profitability claim")
    # бар входа — первый open >= времени приёма, т.е. END + 5 баров (офлайн был бы END + 1)
    assert rig.trader.add_signal("BTCUSDT", END + BAR, END + 5 * BAR, 1) is True
    report = rig.trader.report(END + 5 * BAR)
    assert report["pending_signals"] == 1  # тот же бар входа — слот остаётся один
    assert report["positions"] == {"BTCUSDT": {"position": 1, "signal_window_end_ts": END + BAR}}


def test_no_secrets_in_any_view(rig: Rig, make_envelope: Callable[..., str]) -> None:
    rig.feed(make_envelope(END, ("BTCUSDT",)), END + 5 * BAR)
    text = json.dumps([rig.monitor.status(), rig.monitor.recent(), rig.monitor.paper()])
    for secret in ("QUERYSECRET", "secret/path", "apikey", "https://"):
        assert secret not in text


def test_observe_never_raises(rig: Rig, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        rig.monitor.observe("{}", object(), END)  # type: ignore[arg-type]
    assert "live.observe_failed" in caplog.text


class Stepper(ReplayClock):
    def step(self, seconds: float) -> None:
        self.set(self.now() + dt.timedelta(seconds=seconds))


def test_snapshot_is_written_periodically_and_atomically(
    tmp_path: Path, make_envelope: Callable[..., str], make_settings: Callable[..., ServiceSettings]
) -> None:
    target = snapshot_path(tmp_path / "state" / "ms.sqlite")
    assert target == tmp_path / "state" / "live-paper.json"
    clock = Stepper(ms_to_datetime(END + 5 * BAR))
    monitor = LiveMonitor(
        clock=clock,
        trader=OnlinePaperTrader(),
        snapshot=target,
        snapshot_every_s=60.0,
    )
    pipeline = Pipeline(
        artifacts_dir=make_settings().artifacts_dir,
        state=StateStore(":memory:"),
        clock=clock,
        allowed_symbols=("BTCUSDT",),
        max_staleness_s=900.0,
    )
    raw = make_envelope(END, ("BTCUSDT",))
    monitor.observe(raw, pipeline.process(raw), datetime_to_ms(clock.now()))
    assert not target.exists()  # интервал ещё не истёк
    clock.step(61)
    raw2 = make_envelope(END + BAR, ("BTCUSDT",))
    monitor.observe(raw2, pipeline.process(raw2), datetime_to_ms(clock.now()))
    written = json.loads(target.read_text("utf-8"))
    assert written["pending_signals"] == 2
    assert written["written_at_ms"] == written["generated_at_ms"]
    assert not list(target.parent.glob("*.tmp"))
    assert LiveMonitor(clock=clock, trader=OnlinePaperTrader()).write_snapshot() is False


def test_snapshot_failure_is_logged_not_raised(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monitor = LiveMonitor(
        clock=ReplayClock(ms_to_datetime(END)),
        trader=OnlinePaperTrader(),
        snapshot=blocker / "live-paper.json",  # родительский путь — файл
    )
    with caplog.at_level(logging.ERROR):
        assert monitor.write_snapshot() is False
    assert "live.snapshot_failed" in caplog.text


@pytest.fixture
def served(rig: Rig, make_envelope: Callable[..., str]) -> Iterator[StatusServer]:
    rig.feed(make_envelope(END, ("BTCUSDT", "ETHUSDT")), END + 5 * BAR)
    server = StatusServer(rig.monitor, "127.0.0.1", 0)
    server.start()
    server.start()  # идемпотентный вызов
    try:
        yield server
    finally:
        server.stop()


def test_http_endpoints(served: StatusServer) -> None:
    code, status = get(served.port, "/live/status")
    assert code == 200
    assert status["source"] == "mock"
    assert status["envelopes"] == 1
    code, recent = get(served.port, "/live/recent?limit=1")
    assert (code, len(recent)) == (200, 1)
    assert len(get(served.port, "/live/recent")[1]) == 2
    code, paper = get(served.port, "/live/paper")
    assert code == 200
    assert paper["symbols"] == 2
    assert "equity" in paper["portfolio"]


def test_http_errors_and_no_secrets(served: StatusServer) -> None:
    assert get(served.port, "/nope")[0] == 404
    assert get(served.port, "/live/recent?limit=abc")[0] == 400
    assert get(served.port, "/live/recent?limit=0")[0] == 400
    assert get(served.port, "/live/recent?limit=99999")[0] == 400
    request = urllib.request.Request(
        f"http://127.0.0.1:{served.port}/live/status", data=b"x", method="POST"
    )
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request, timeout=5)  # noqa: S310
    assert caught.value.code == 501  # только чтение
    for path in ("/live/status", "/live/recent", "/live/paper"):
        with urllib.request.urlopen(f"http://127.0.0.1:{served.port}{path}", timeout=5) as response:
            body = response.read().decode()
            assert response.headers["Cache-Control"] == "no-store"
        assert "QUERYSECRET" not in body
        assert "secret/path" not in body


def test_server_stop_frees_the_port(rig: Rig) -> None:
    server = StatusServer(rig.monitor, "127.0.0.1", 0)
    port = server.port
    server.stop()  # сервер не запускался, но сокет всё равно закрывается
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))


# --- Счётчики ApiSource ---------------------------------------------------------------------


def test_api_source_stats_cover_success_failure_and_auth(
    fake_api: FakeApi, make_envelope: Callable[..., str]
) -> None:
    clock = ReplayClock(ms_to_datetime(END + 5 * BAR))
    fake_api.default = make_envelope(END)
    config = ApiSourceConfig(url="https://ds.example/w", auth="bearer", token=SecretStr(TOKEN))
    source = ApiSource(config, client=fake_api.client(), clock=clock, sleep=lambda _s: None)
    list(source.read())
    ok = source.stats()
    assert (ok.polls_ok, ok.polls_failed, ok.last_status) == (1, 0, 200)
    assert ok.last_latency_ms == 0  # часы заморожены
    assert ok.last_poll_ts_ms == END + 5 * BAR
    assert not ok.auth_failed
    fake_api.script = [httpx.Response(404)]
    assert list(source.read()) == []
    assert (source.stats().polls_failed, source.stats().last_status) == (1, 404)
    fake_api.script = [httpx.Response(401)]
    with pytest.raises(ConfigError):
        list(source.read())
    assert source.stats().auth_failed
    assert TOKEN not in repr(source.stats())


# --- Связка с воркером -----------------------------------------------------------------------


class _Loop:
    def __init__(self, passes: int, probe: Callable[[], None]) -> None:
        self.passes = passes
        self.probe = probe
        self.checks = 0

    def should_stop(self) -> bool:
        self.checks += 1
        return self.checks >= self.passes

    def sleep(self, _seconds: float) -> None:
        self.probe()


def _fresh_end() -> int:
    now = datetime_to_ms(dt.datetime.now(dt.UTC))
    return now // BAR * BAR - 5 * BAR


def test_worker_serves_status_and_writes_the_snapshot(
    make_settings: Callable[..., ServiceSettings],
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    port = free_port()
    settings = make_settings(
        source="api",
        source_url=SECRET_URL.split("?", maxsplit=1)[0],
        source_token=SecretStr(TOKEN),
        source_record_dir=tmp_path / "raw",
        status_port=port,
        status_kind="mock",
    )
    fake_api.default = make_envelope(_fresh_end(), ("BTCUSDT", "ETHUSDT"))
    seen: dict[str, Any] = {}

    def probe() -> None:
        seen["status"] = get(port, "/live/status")
        seen["recent"] = get(port, "/live/recent")
        seen["paper"] = get(port, "/live/paper")

    loop = _Loop(2, probe)
    with caplog.at_level(logging.INFO):
        counters = worker.run_source(
            settings,
            Path("unused"),
            once=False,
            should_stop=loop.should_stop,
            sleep=loop.sleep,
            client=fake_api.client(),
        )
    assert counters.published == 2
    code, status = seen["status"]
    assert code == 200
    assert status["source"] == "mock"
    assert status["api_host"] == "ds.example:8443"
    assert status["poll"]["polls_ok"] == 1
    assert status["poll"]["last_http_status"] == 200
    assert status["poll"]["auth_ok"] is True
    assert status["items_by_state"] == {"READY": 2}
    assert status["results"] == {"OK": 2}
    assert len(seen["recent"][1]) == 2
    assert seen["paper"][1]["symbols"] == 2
    everything = json.dumps(seen)
    assert TOKEN not in everything
    assert TOKEN not in caplog.text
    snapshot = settings.state_db.parent / "live-paper.json"
    saved = json.loads(snapshot.read_text("utf-8"))
    assert saved["symbols"] == 2
    assert TOKEN not in snapshot.read_text("utf-8")
    with pytest.raises(urllib.error.URLError):  # после завершения сервер остановлен
        get(port, "/live/status")


def test_worker_without_status_port_still_writes_the_snapshot(
    make_settings: Callable[..., ServiceSettings],
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
    tmp_path: Path,
) -> None:
    settings = make_settings(
        source="api",
        source_url="https://ds.example/w",
        source_token=SecretStr(TOKEN),
        source_record_dir=tmp_path / "raw",
    )
    assert settings.status_port is None
    fake_api.default = make_envelope(_fresh_end())
    worker.run_source(settings, Path("unused"), client=fake_api.client())
    saved = json.loads((settings.state_db.parent / "live-paper.json").read_text("utf-8"))
    assert saved["symbols"] == 1


def test_worker_refuses_a_busy_status_port(
    make_settings: Callable[..., ServiceSettings], fake_api: FakeApi, tmp_path: Path
) -> None:
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        settings = make_settings(
            source="api",
            source_url="https://ds.example/w",
            source_token=SecretStr(TOKEN),
            source_record_dir=tmp_path / "raw",
            status_port=busy.getsockname()[1],
        )
        with pytest.raises(ConfigError, match="status port"):
            worker.run_source(settings, Path("unused"), client=fake_api.client())


def test_status_settings_validation(make_settings: Callable[..., ServiceSettings]) -> None:
    assert make_settings().status_port is None
    assert make_settings().status_host == "127.0.0.1"
    assert make_settings(status_port="").status_port is None
    assert make_settings(status_port="8100").status_port == 8100
    with pytest.raises(ValueError, match="status_port"):
        make_settings(status_port=0)
    with pytest.raises(ValueError, match="status_kind"):
        make_settings(status_kind="live")


# --- Режим research paper-trade --recorded ---------------------------------------------------


def record_polls(directory: Path, make_envelope: Callable[..., str]) -> None:
    recorder = PollRecorder(directory)
    for i in range(3):
        receive = END + (i + 5) * BAR
        body = make_envelope(END + i * BAR, ("BTCUSDT", "ETHUSDT"))
        digest = body_digest(body.encode())
        assert recorder.write(
            PollRecord(
                receive, receive - 80, 200, "/windows", (), body, size=len(body), sha256=digest
            )
        )
    assert recorder.write(
        PollRecord(END + 9 * BAR, END + 9 * BAR - 5, 500, "/windows", (), None, "http_500")
    )


def test_recorded_paper_trading_is_reproducible(
    tmp_path: Path, make_settings: Callable[..., ServiceSettings], make_envelope: Callable[..., str]
) -> None:
    record_polls(tmp_path / "raw", make_envelope)
    settings = make_settings()
    first = run_recorded_paper_trade(tmp_path / "raw", tmp_path / "a.json", settings=settings)
    second = run_recorded_paper_trade(tmp_path / "raw", tmp_path / "b.json", settings=settings)
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert first == second
    assert first["envelopes"] == 3  # у упавшего опроса нет тела ответа
    assert first["pipeline_failures"] == 0
    assert first["recorded"] == "raw"
    paper = first["paper"]
    assert paper["source"] == "recorded"
    assert paper["symbols"] == 2
    assert paper["pending_signals"] == 6
    assert paper["disclaimer"].startswith("Not a profitability claim")
    # время приёма берётся из записи: окна доставлены через 4 минуты после закрытия
    assert first["status"]["age_from_close"]["median_ms"] == 4 * BAR
    assert json.loads((tmp_path / "a.json").read_text("utf-8")) == first


def test_recorded_paper_trading_needs_a_recording_and_a_model(
    tmp_path: Path, make_settings: Callable[..., ServiceSettings]
) -> None:
    with pytest.raises(ConfigError, match="recording not found"):
        run_recorded_paper_trade(
            tmp_path / "missing", tmp_path / "o.json", settings=make_settings()
        )
    (tmp_path / "raw").mkdir()
    no_model = make_settings(artifacts_dir=tmp_path / "no-artifacts")
    with pytest.raises(ConfigError, match="no usable model"):
        run_recorded_paper_trade(tmp_path / "raw", tmp_path / "o.json", settings=no_model)


def test_paper_trade_cli_recorded(
    tmp_path: Path,
    make_settings: Callable[..., ServiceSettings],
    make_envelope: Callable[..., str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record_polls(tmp_path / "raw", make_envelope)
    monkeypatch.setenv("MS_ARTIFACTS_DIR", str(make_settings().artifacts_dir))
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    out = tmp_path / "live.json"
    done = runner.invoke(
        app,
        ["research", "paper-trade", "--recorded", str(tmp_path / "raw"), "--out-json", str(out)],
    )
    assert done.exit_code == 0, done.output
    assert "3 envelopes" in done.output
    assert json.loads(out.read_text("utf-8"))["paper"]["pending_signals"] == 6
    again = tmp_path / "live-again.json"
    repeat = runner.invoke(
        app,
        ["research", "paper-trade", "--recorded", str(tmp_path / "raw"), "--out-json", str(again)],
    )
    assert repeat.exit_code == 0, repeat.output
    assert again.read_bytes() == out.read_bytes()  # повторный прогон идентичен побайтово
    default = runner.invoke(app, ["research", "paper-trade", "--recorded", str(tmp_path / "raw")])
    assert default.exit_code == 0, default.output
    assert (tmp_path / DEFAULT_LIVE_PAPER_JSON).is_file()  # не путь офлайн-отчёта
    assert not (tmp_path / "reports" / "paper-trading.json").exists()
    missing = runner.invoke(app, ["research", "paper-trade", "--recorded", str(tmp_path / "nope")])
    assert missing.exit_code == 1


# --- Граничные случаи и потокобезопасность ---------------------------------------------------


def forced(
    outcome: PipelineOutcome,
    *,
    code: int | None = None,
    reason: ReasonCode | None = None,
) -> PipelineOutcome:
    """Результат пайплайна с заданным сигналом (``code``) или временной ошибкой (``reason``)."""
    items = []
    for item in outcome.items:
        result = item.result
        assert result is not None
        assert result.prediction is not None
        if code is not None:
            label = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}[code]
            prediction = result.prediction.model_copy(update={"code": code, "label": label})
            result = result.model_copy(update={"prediction": prediction, "reason": None})
        if reason is not None:
            result = result.model_copy(
                update={"status": ResultStatus.NO_SIGNAL, "reason": reason, "prediction": None}
            )
        items.append(dataclasses.replace(item, result=result, reason=reason))
    return dataclasses.replace(outcome, items=tuple(items))


def test_entry_is_five_bars_later_than_the_offline_entry(
    make_settings: Callable[..., ServiceSettings], make_envelope: Callable[..., str]
) -> None:
    """Приём через 5 минут после закрытия окна: онлайн-вход = офлайн-вход + 5 баров."""
    rig = Rig(make_settings())
    raw = make_envelope(END, ("BTCUSDT",))
    receive = END + BAR + 5 * BAR  # закрывается на END + 1 бар, приходит через 5 мин
    rig.clock.set(ms_to_datetime(receive))
    outcome = forced(rig.pipeline.process(raw), code=1)
    rig.monitor.observe(raw, outcome, receive)
    # офлайн-правило: сигнал бара t удерживается на баре t + 1
    frame = pd.DataFrame(
        {
            "symbol": "BTCUSDT",
            "ts_ms": [END + i * BAR for i in range(10)],
            "open": 1.0,
            "close": 1.0,
            "segment_id": 0,
        }
    )
    signal = np.zeros(10, dtype=np.int8)
    signal[0] = 1
    offline = positions_from_signals(prepare_bars(frame), signal, 0)
    offline_entry = int(frame["ts_ms"][int(np.flatnonzero(offline)[0])])
    assert offline_entry == END + BAR
    entry = END + 6 * BAR
    for now, expected in ((entry - 1, set()), (offline_entry + 1, set()), (entry + 1, {"BTCUSDT"})):
        assert set(rig.trader.report(now)["positions"]) == expected
    assert entry - offline_entry == 5 * BAR


def test_transient_failure_then_ok_of_the_same_window_is_entered(
    make_settings: Callable[..., ServiceSettings], make_envelope: Callable[..., str]
) -> None:
    rig = Rig(make_settings())
    raw = make_envelope(END, ("BTCUSDT",))
    rig.clock.set(ms_to_datetime(END + 5 * BAR))
    outcome = rig.pipeline.process(raw)
    rig.monitor.observe(raw, forced(outcome, reason=ReasonCode.UNCLOSED_BAR), END + 30_000)
    assert rig.trader.report(END + 3 * BAR)["pending_signals"] == 0  # ничего не зарегистрировано
    rig.monitor.observe(raw, forced(outcome, code=-1), END + 3 * BAR)
    held = rig.trader.report(END + 3 * BAR + 1)["positions"]
    assert held == {"BTCUSDT": {"position": -1, "signal_window_end_ts": END}}
    # терминальный NO_SIGNAL (STALE) окончателен: последующий OK по этому окну не открывает вход
    rig.monitor.observe(raw, forced(outcome, reason=ReasonCode.STALE), END + 4 * BAR)
    rig.monitor.observe(raw, forced(outcome, code=1), END + 9 * BAR)
    assert rig.trader.report(END + 9 * BAR + 1)["positions"] == {}


def test_state_and_reason_keys_are_capped(rig: Rig) -> None:
    items = [
        {"symbol": f"S{i}", "state": f"ST{i}", "reason": f"r{i}", "features": []} for i in range(80)
    ]
    items += [
        {"symbol": f"W{i}", "state": "WARMUP", "reason": f"reason{i}", "features": []}
        for i in range(80)
    ]
    raw = json.dumps({"items": items})
    rig.monitor.observe(raw, PipelineOutcome(None, ()), END)
    status = rig.monitor.status()
    states = status["items_by_state"]
    assert len(states) == MAX_KEYS + 1  # 50 уникальных ключей и "other"
    assert states["other"] == 160 - MAX_KEYS
    assert len(status["warmup_reasons"]) == MAX_KEYS + 1
    assert status["warmup_reasons"]["other"] == 80 - MAX_KEYS


def test_monitor_is_thread_safe(
    tmp_path: Path,
    make_settings: Callable[..., ServiceSettings],
    make_envelope: Callable[..., str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    target = tmp_path / "live-paper.json"
    rig = Rig(make_settings(), snapshot=target, snapshot_every_s=0.0)
    feeds = []
    for i in range(24):
        raw = make_envelope(END + i * BAR, ("BTCUSDT", "ETHUSDT"))
        feeds.append((raw, rig.pipeline.process(raw), END + (i + 5) * BAR))
    errors: list[BaseException] = []
    done = threading.Event()

    def writer(part: int) -> None:
        try:
            for raw, outcome, receive in feeds[part::3]:
                rig.monitor.observe(raw, outcome, receive)
        except BaseException as exc:
            errors.append(exc)

    def reader() -> None:
        try:
            while not done.is_set():
                assert rig.monitor.status()["envelopes"] >= 0
                rig.monitor.recent(50)
                rig.monitor.paper()
                rig.monitor.write_snapshot()
        except BaseException as exc:
            errors.append(exc)

    with caplog.at_level(logging.ERROR):
        threads = [threading.Thread(target=writer, args=(p,)) for p in range(3)]
        readers = [threading.Thread(target=reader) for _ in range(3)]
        for t in (*threads, *readers):
            t.start()
        for t in threads:
            t.join()
        done.set()
        for t in readers:
            t.join()
    assert errors == []
    assert "live.observe_failed" not in caplog.text
    assert "live.snapshot_failed" not in caplog.text
    assert rig.monitor.status()["envelopes"] == 24
    assert len(rig.monitor.recent(100)) == 48
    assert json.loads(target.read_text("utf-8"))["symbols"] == 2


def test_server_closes_idle_connections_and_caps_concurrency(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live_status, "REQUEST_TIMEOUT_S", 0.4)
    server = StatusServer(rig.monitor, "127.0.0.1", 0, max_connections=1)
    server.start()
    try:
        idle = socket.create_connection(("127.0.0.1", server.port), timeout=5)  # занимает слот
        time.sleep(0.15)
        second = socket.create_connection(("127.0.0.1", server.port), timeout=5)
        second.sendall(b"GET /live/status HTTP/1.0\r\n\r\n")
        try:
            refused = second.recv(1024) == b""
        except ConnectionResetError:
            refused = True
        assert refused  # сверх лимита: закрыто без ответа
        second.close()
        assert idle.recv(1024) == b""  # обработчик закрыл неактивное соединение по таймауту
        idle.close()
        assert get(server.port, "/live/status")[0] == 200  # слот снова свободен
    finally:
        server.stop()


def test_poll_stats_are_consistent_under_concurrent_polls(
    fake_api: FakeApi, make_envelope: Callable[..., str]
) -> None:
    fake_api.default = make_envelope(END)
    clock = ReplayClock(ms_to_datetime(END + 5 * BAR))
    config = ApiSourceConfig(url="https://ds.example/w", auth="none")
    source = ApiSource(config, client=fake_api.client(), clock=clock, sleep=lambda _s: None)
    errors: list[BaseException] = []
    done = threading.Event()

    def poll() -> None:
        try:
            for _ in range(10):
                list(source.read())
        except BaseException as exc:
            errors.append(exc)

    def watch() -> None:
        while not done.is_set():
            stats = source.stats()
            assert stats.polls_ok >= 0
            assert stats.polls_failed == 0

    pollers = [threading.Thread(target=poll) for _ in range(4)]
    watcher = threading.Thread(target=watch)
    for t in (*pollers, watcher):
        t.start()
    for t in pollers:
        t.join()
    done.set()
    watcher.join()
    assert errors == []
    assert source.stats().polls_ok == 40


def test_worker_warns_when_the_status_host_is_not_loopback(
    make_settings: Callable[..., ServiceSettings],
    fake_api: FakeApi,
    make_envelope: Callable[..., str],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_api.default = make_envelope(_fresh_end())
    for host, warns in (("0.0.0.0", True), ("127.0.0.1", False), ("localhost", False)):  # noqa: S104
        caplog.clear()
        settings = make_settings(
            source="api",
            source_url="https://ds.example/w",
            source_token=SecretStr(TOKEN),
            source_record_dir=tmp_path / f"raw-{host}",
            status_port=free_port(),
            status_host=host,
        )
        with caplog.at_level(logging.WARNING):
            worker.run_source(settings, Path("unused"), client=fake_api.client())
        assert ("live.status_not_loopback" in caplog.text) is warns, host
    assert not worker._is_loopback("not-an-ip")
    assert worker._is_loopback("::1")
