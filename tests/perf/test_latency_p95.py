"""Latency of the inference pipeline: p95 over 1000 distinct valid windows against the budget.

Marker ``perf``: excluded from ``make check`` (a loaded machine must not fail the build). Run with
``make perf`` or ``uv run pytest -m perf --no-cov tests/perf``.

* The real test needs a trained artifact: ``MS_PERF_ARTIFACTS_DIR`` or ``artifacts/`` of the
  checkout with an active ``direction_state/1m``. ``artifacts/`` is not in git, so CI skips it.
* The soft test runs on the dummy artifact (anywhere) with a loose budget.
* Warm-up calls (model load, first LightGBM predictions) are timed but excluded from the
  statistics; they are reported separately. Every window has its own ``window_end_ts`` (hence its
  own ``processing_id``), otherwise the SQLite idempotency check would be measured instead of
  inference.
* ``MS_PERF_REPORT=<file.json>`` writes the numbers (used for ``reports/integration.md``).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pytest

from ms_trend.core.config import ServiceSettings
from ms_trend.core.types import ResultStatus
from ms_trend.models.dummy import make_dummy_artifact
from ms_trend.models.registry import Registry
from ms_trend.service.clock import ms_to_datetime
from ms_trend.service.pipeline import Pipeline, PipelineOutcome
from ms_trend.service.state import StateStore

if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = pytest.mark.perf

ROOT = Path(__file__).resolve().parents[2]
KEY: Final = "direction_state/1m"
SYMBOL: Final = "ASTR"
MINUTE_MS: Final = 60_000
LOOKBACK: Final = 64
N_WINDOWS: Final = 1000
N_WARMUP: Final = 20
START_TS: Final = 1_791_400_000_000 - 1_791_400_000_000 % MINUTE_MS  # a minute boundary, Oct 2026
STAGES: Final = ("validate_ms", "features_ms", "predict_ms", "postprocess_ms", "other_ms")


class _Clock:
    """Mutable clock: each window is processed one minute after its end (fresh, not stale)."""

    def __init__(self) -> None:
        self.value = ms_to_datetime(START_TS)

    def now(self) -> dt.datetime:
        return self.value


def _series(n_bars: int, seed: int) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Plausible 1m bars ``(n, 6)``: rd_value, open, high, low, close, volume (rd resets daily)."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0, 0.0018, n_bars)
    close = 1.0 * np.exp(np.cumsum(ret))
    open_ = np.concatenate(([close[0]], close[:-1]))
    spread = np.abs(rng.normal(0.0, 0.0008, (2, n_bars))) * close
    high = np.maximum(open_, close) + spread[0]
    low = np.minimum(open_, close) - spread[1]
    volume = rng.lognormal(3.0, 1.0, n_bars) * (rng.random(n_bars) > 0.15)
    stamps = START_TS + np.arange(n_bars) * MINUTE_MS
    day = stamps // 86_400_000
    rd = np.zeros(n_bars)
    for d in np.unique(day):
        mask = day == d
        rd[mask] = np.cumsum(ret[mask]) * 100.0
    return np.column_stack([rd, open_, high, low, close, volume]).round(8)


def _envelopes(n: int, seed: int, *, first_end: int) -> list[tuple[int, bytes]]:
    """``n`` single-item READY envelopes with consecutive window ends starting at ``first_end``."""
    bars = _series(n + LOOKBACK - 1, seed)
    out: list[tuple[int, bytes]] = []
    for i in range(n):
        end = first_end + i * MINUTE_MS
        window = bars[i : i + LOOKBACK]
        payload = {
            "contractVersion": "model-window-64x6-v1",
            "timeframe": "1m",
            "lookbackSteps": LOOKBACK,
            "featureColumns": ["rd_value", "open", "high", "low", "close", "volume"],
            "generatedAt": ms_to_datetime(end + MINUTE_MS).isoformat().replace("+00:00", "Z"),
            "items": [
                {
                    "symbol": SYMBOL,
                    "state": "READY",
                    "reason": None,
                    "pointsCollected": LOOKBACK,
                    "expectedPoints": LOOKBACK,
                    "windowStartTimestamp": end - (LOOKBACK - 1) * MINUTE_MS,
                    "windowEndTimestamp": end,
                    "features": window.tolist(),
                }
            ],
        }
        out.append((end, json.dumps(payload).encode()))
    return out


@dataclass(frozen=True)
class Run:
    wall_ms: list[float]  # process() wall time per measured window
    latency_ms: list[float]  # MsResult.latency_ms per measured window
    stages: dict[str, list[float]]
    warmup_wall_ms: list[float]
    first_call_ms: float
    processing_ids: list[str]
    statuses: list[ResultStatus]
    stored_rows: int


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


def _one(pipeline: Pipeline, clock: _Clock, end: int, raw: bytes) -> tuple[float, PipelineOutcome]:
    clock.value = ms_to_datetime(end + MINUTE_MS)
    started = time.perf_counter()
    outcome = pipeline.process(raw)
    return (time.perf_counter() - started) * 1000.0, outcome


def _run(artifacts: Path, tmp_path: Path, n: int) -> Run:
    clock = _Clock()
    state = StateStore(tmp_path / "perf-state.sqlite")
    pipeline = Pipeline(
        artifacts_dir=artifacts,
        state=state,
        clock=clock,
        allowed_symbols=(SYMBOL,),
        max_staleness_s=900.0,
    )
    warmup = _envelopes(N_WARMUP, seed=1, first_end=START_TS + LOOKBACK * MINUTE_MS)
    measured = _envelopes(n, seed=2, first_end=START_TS + (LOOKBACK + N_WARMUP + 5) * MINUTE_MS)
    warm_ms: list[float] = []
    for end, raw in warmup:
        wall, _ = _one(pipeline, clock, end, raw)
        warm_ms.append(wall)
    wall_ms: list[float] = []
    latency: list[float] = []
    stages: dict[str, list[float]] = {name: [] for name in STAGES}
    pids: list[str] = []
    statuses: list[ResultStatus] = []
    for end, raw in measured:
        wall, outcome = _one(pipeline, clock, end, raw)
        wall_ms.append(wall)
        item = outcome.items[0]
        assert item.result is not None
        assert item.stages is not None
        assert not item.duplicate
        latency.append(float(item.result.latency_ms or 0.0))
        statuses.append(item.result.status)
        pids.append(item.result.processing_id)
        for name in STAGES:
            stages[name].append(float(getattr(item.stages, name)))
    return Run(
        wall_ms=wall_ms,
        latency_ms=latency,
        stages=stages,
        warmup_wall_ms=warm_ms,
        first_call_ms=warm_ms[0],
        processing_ids=pids,
        statuses=statuses,
        stored_rows=len(list(state.iter_results())),
    )


def _summary(run: Run, budget_ms: float, artifact: str) -> dict[str, Any]:
    return {
        "artifact": artifact,
        "windows": len(run.wall_ms),
        "warmup_windows": len(run.warmup_wall_ms),
        "budget_ms": budget_ms,
        "first_call_ms": run.first_call_ms,
        "warmup_excluding_first_ms": _percentiles(run.warmup_wall_ms[1:]),
        "wall_ms": _percentiles(run.wall_ms),
        "result_latency_ms": _percentiles(run.latency_ms),
        "stages_ms": {name: _percentiles(values) for name, values in run.stages.items()},
        "cpu_count": os.cpu_count(),
    }


def _write_report(summary: dict[str, Any]) -> None:
    target = os.environ.get("MS_PERF_REPORT")
    if target:
        Path(target).write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def _check_run(run: Run, n: int) -> None:
    assert len(run.wall_ms) == n
    assert set(run.statuses) == {ResultStatus.OK}
    # distinct ids and one stored row each: inference was measured, not the dedup branch
    assert len(set(run.processing_ids)) == n
    assert run.stored_rows == n + N_WARMUP


def _real_artifacts() -> Path | None:
    override = os.environ.get("MS_PERF_ARTIFACTS_DIR")
    root = Path(override) if override else ROOT / "artifacts"
    if not (root / "registry.json").is_file():
        return None
    return root if Registry(root).active(KEY) else None


def test_p95_on_the_real_artifact_within_budget(tmp_path: Path) -> None:
    root = _real_artifacts()
    if root is None:
        pytest.skip(
            "no trained direction_state/1m artifact (artifacts/ is not in git; "
            "set MS_PERF_ARTIFACTS_DIR to run this test)"
        )
    budget = ServiceSettings().latency_budget_ms
    version = Registry(root).active(KEY) or ""
    run = _run(root, tmp_path, N_WINDOWS)
    _check_run(run, N_WINDOWS)
    summary = _summary(run, budget, version)
    _write_report(summary)
    p95 = summary["wall_ms"]["p95"]
    assert p95 <= budget, f"p95 {p95:.2f} ms > budget {budget} ms ({summary['wall_ms']})"


def test_soft_budget_on_the_fixture_artifact(tmp_path: Path) -> None:
    """Dummy artifact: the pipeline overhead alone stays far inside the budget."""
    root = tmp_path / "artifacts"
    path = make_dummy_artifact(root, created_at=dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC))
    Registry(root).activate(KEY, path.name)
    budget = ServiceSettings().latency_budget_ms
    run = _run(root, tmp_path, 300)
    _check_run(run, 300)
    assert _percentiles(run.wall_ms)["p95"] <= 4 * budget


def test_warmup_is_excluded_but_reported(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    path = make_dummy_artifact(root, created_at=dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC))
    Registry(root).activate(KEY, path.name)
    run = _run(root, tmp_path, 50)
    assert len(run.warmup_wall_ms) == N_WARMUP
    assert len(run.wall_ms) == 50  # warm-up windows are not among the measured ones
    summary = _summary(run, 100.0, path.name)
    assert summary["first_call_ms"] == run.warmup_wall_ms[0]
    assert summary["warmup_windows"] == N_WARMUP


def test_stage_times_add_up_to_the_result_latency(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    path = make_dummy_artifact(root, created_at=dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC))
    Registry(root).activate(KEY, path.name)
    run = _run(root, tmp_path, 100)
    for i, latency in enumerate(run.latency_ms):
        total = sum(run.stages[name][i] for name in STAGES)
        assert all(run.stages[name][i] >= 0.0 for name in STAGES)
        assert total == pytest.approx(latency, abs=1e-6) or total > latency  # other_ms clipped
    # process() wall time covers the result latency plus the work after the result was built
    assert all(w >= latency - 1e-6 for w, latency in zip(run.wall_ms, run.latency_ms, strict=True))
