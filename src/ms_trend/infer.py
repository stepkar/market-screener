"""Inference on a window file: ``ms-trend infer --window fixtures/windows/ready.json``.

Runs the same ``Pipeline`` the service runs (validator, idempotency, features, model head,
result contract) over one DS envelope and returns the ``ms-result.v1`` of every item, in item
order. Nothing is published; the state store lives in memory unless a path is given, so repeating
the command gives the same answer instead of ``DUPLICATE``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import ReasonCode
from ms_trend.service.clock import FixedClock, SystemClock
from ms_trend.service.pipeline import Pipeline
from ms_trend.service.state import StateStore

if TYPE_CHECKING:
    import datetime as dt
    from pathlib import Path

    from ms_trend.service.contract import MsResult


@dataclass(frozen=True)
class InferRequest:
    """One envelope, the artifacts to serve it with and the clock to judge staleness by."""

    window: Path
    artifacts_dir: Path
    symbols: tuple[str, ...] | None = None
    now: dt.datetime | None = None
    max_staleness_s: float = 900.0
    state_db: Path | None = None


def _symbols_of(document: object) -> tuple[str, ...]:
    if not isinstance(document, dict) or not isinstance(document.get("items"), list):
        return ()
    found = {
        item["symbol"]
        for item in document["items"]
        if isinstance(item, dict) and isinstance(item.get("symbol"), str)
    }
    return tuple(sorted(found))


def run_infer(request: InferRequest) -> list[MsResult]:
    """``ms-result.v1`` of every item of the envelope in ``request.window``.

    ``DataValidationError`` when the file is unreadable or the pipeline gives no result for the
    envelope (envelope-level rejection); item-level problems are ``NO_SIGNAL`` results.
    """
    try:
        raw = request.window.read_text(encoding="utf-8")
        document = json.loads(raw)
    except (OSError, ValueError) as exc:
        msg = f"cannot read window file {request.window}: {exc}"
        raise DataValidationError(msg) from exc
    symbols = request.symbols if request.symbols else _symbols_of(document)
    clock = SystemClock() if request.now is None else FixedClock(request.now)
    store = StateStore(request.state_db if request.state_db is not None else ":memory:")
    try:
        pipeline = Pipeline(
            artifacts_dir=request.artifacts_dir,
            state=store,
            clock=clock,
            allowed_symbols=symbols,
            max_staleness_s=request.max_staleness_s,
        )
        outcome = pipeline.process(raw)
    finally:
        store.close()
    if outcome.envelope_reason is not None:
        msg = f"envelope rejected: {outcome.envelope_reason.value}"
        raise DataValidationError(msg)
    results = [item.result for item in outcome.items if item.result is not None]
    if len(results) != len(outcome.items):
        msg = f"an item has no readable identity: {ReasonCode.SCHEMA_ERROR.value}"
        raise DataValidationError(msg)
    return results
