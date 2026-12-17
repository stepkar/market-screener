"""Deterministic DS window fixtures and JSONL replays (architecture 11.2-11.4).

Clean windows are runs of consecutive minutes of one symbol: strict 60_000 ms steps,
and no minute covered by ``defects.json``. A catalog entry covers its ``timestamp_ms``;
``stale_run`` covers ``length`` minutes and ``gap`` covers ``missing_minutes`` (those
minutes are already absent). Misaligned extra rows are skipped and do not split a run
whose on-grid neighbors are still 60_000 ms apart.

Timestamps are the CSV timestamps (never rewritten). The shared clock is
``NOW_MS = ready.windowEndTimestamp + 60_000``. ``ready`` is the earliest BTCUSDT
clean 64-minute window with end ``E`` such that a clean BTCUSDT window ends at
``NOW - 10 min`` and at least two clean ETHUSDT windows end within 120 s of ``NOW``.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, cast

from ms_trend.core.types import (
    DS_COLUMNS,
    LOOKBACK_STEPS,
    ReasonCode,
    ResultStatus,
    Timeframe,
    WindowState,
)
from ms_trend.service.contract import DS_CONTRACT_VERSION, DsWindowEnvelope

if TYPE_CHECKING:
    from pathlib import Path

MINUTE_MS: Final = 60_000
_WARMUP_POINTS: Final = 40
_SEQUENCE_COUNT: Final = 10
_MIN_ETH_WINDOWS: Final = 2
_DUPLICATE_LAG_MS: Final = 1_000
_MAX_STALENESS_S: Final = 900
_MAX_STALENESS_MS: Final = _MAX_STALENESS_S * 1_000
_STALE_LAG_MS: Final = 20 * MINUTE_MS
_UNKNOWN_SYMBOL: Final = "DOGEUSDT"
_ALLOWED_SYMBOLS: Final = ("BTCUSDT", "ETHUSDT")
_CONTRACT_VERSION: Final = DS_CONTRACT_VERSION
_TASK: Final = "direction_state"
_SPAN_MS: Final = (LOOKBACK_STEPS - 1) * MINUTE_MS
_CONTOUR: Final = (
    "ready",
    "warmup",
    "stale",
    "gap_point_count",
    "invalid_ohlc",
    "unknown_symbol",
    "duplicate_a",
    "duplicate_b",
    "multi_mixed",
)
_NOTE_NON_FINITE: Final = (
    "pydantic rejects NaN/Inf before NON_FINITE check; S4.1 validator must map "
    "finite-number errors on `items[*].features` to `NON_FINITE` (not `SCHEMA_ERROR`)."
)
_NOTE_TIMEFRAME: Final = "Only `1m` is a supported timeframe for this project."
_NOTE_DUPLICATE_LEAD: Final = (
    "`duplicate_a` then `duplicate_b`, same task `direction_state` and the same model: "
    "duplicate_b returns the stored result and is not republished."
)
# Literal architecture §11.3 / §11.4 wording (Cyrillic is intentional).
_NOTE_DUPLICATE_113: Final = (
    "ключ идемпотентности уже обработан: возвращаем сохранённый результат, повторно не публикуем"
)
_NOTE_DUPLICATE_114: Final = (
    "Повтор возвращает тот же `processing_id` и тот же результат и не публикуется повторно."
)
_NOTE_IDEMPOTENCY_KEY: Final = (
    "`idempotency_key = sha256(symbol | timeframe | windowEndTimestamp | task | model_version)`"
)


@dataclass(frozen=True, slots=True)
class _Minute:
    timestamp_ms: int
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _Window:
    symbol: str
    rows: tuple[_Minute, ...]

    @property
    def start_ms(self) -> int:
        """Timestamp of the oldest minute."""
        return self.rows[0].timestamp_ms

    @property
    def end_ms(self) -> int:
        """Timestamp of the newest minute."""
        return self.rows[-1].timestamp_ms


@dataclass(frozen=True, slots=True)
class _Item:
    symbol: str
    state: str
    reason: str | None
    points_collected: int
    expected_points: int
    start_ms: int
    end_ms: int
    features: tuple[tuple[float, ...], ...]

    def to_dict(self) -> dict[str, object]:
        """§11.2 item object, alias field order."""
        return {
            "symbol": self.symbol,
            "state": self.state,
            "reason": self.reason,
            "pointsCollected": self.points_collected,
            "expectedPoints": self.expected_points,
            "windowStartTimestamp": self.start_ms,
            "windowEndTimestamp": self.end_ms,
            "features": [list(row) for row in self.features],
        }


@dataclass(frozen=True, slots=True)
class _Outcome:
    item: _Item
    status: ResultStatus
    reason: ReasonCode | None


@dataclass(frozen=True, slots=True)
class _Spec:
    name: str
    outcomes: tuple[_Outcome, ...]
    generated_at_ms: int
    columns: tuple[str, ...] = DS_COLUMNS
    non_finite: bool = False


@dataclass(frozen=True, slots=True)
class _Anchor:
    ready: _Window
    stale: _Window
    eth_ready: _Window
    eth_other: _Window
    duplicate: _Window
    unclosed: _Window
    now_ms: int


def generate_window_fixtures(raw_csv: Path, out_dir: Path) -> None:
    """Write ``windows/`` and ``streams/`` under ``out_dir``.

    ``defects.json`` is read from the same directory as ``raw_csv``.
    """
    minutes = _load_minutes(raw_csv)
    covered = _covered_timestamps(raw_csv.with_name("defects.json"))
    btc = _clean_windows(minutes["BTCUSDT"], covered["BTCUSDT"], "BTCUSDT")
    eth = _clean_windows(minutes["ETHUSDT"], covered["ETHUSDT"], "ETHUSDT")
    anchor = _select_anchor(btc, eth)
    sequence = _ready_sequence(btc)
    specs = _specs(anchor)
    payloads = {spec.name: _payload(spec) for spec in specs}
    windows_dir = out_dir / "windows"
    streams_dir = out_dir / "streams"
    _prepare(windows_dir)
    _prepare(streams_dir)
    for spec in specs:
        _write(windows_dir / f"{spec.name}.json", _pretty(payloads[spec.name]))
    _write(windows_dir / "EXPECTED.md", _render_expected(anchor, specs, sequence))
    contour = [_compact(payloads[name]) for name in _CONTOUR]
    _write(streams_dir / "contour.jsonl", "\n".join(contour) + "\n")
    ready_lines = [_compact(_sequence_payload(window)) for window in sequence]
    _write(streams_dir / "ready_sequence.jsonl", "\n".join(ready_lines) + "\n")


def _load_minutes(path: Path) -> dict[str, list[_Minute]]:
    grouped: dict[str, list[tuple[int, _Minute]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for index, record in enumerate(csv.DictReader(handle)):
            values = tuple(float(record[column]) for column in DS_COLUMNS)
            minute = _Minute(int(record["timestamp"]), values)
            grouped.setdefault(record["symbol"], []).append((index, minute))
    ordered: dict[str, list[_Minute]] = {}
    for symbol, entries in grouped.items():
        entries.sort(key=lambda entry: (entry[1].timestamp_ms, entry[0]))
        ordered[symbol] = [entry[1] for entry in entries]
    return ordered


def _covered_timestamps(path: Path) -> dict[str, set[int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    covered: dict[str, set[int]] = {}
    for defect in payload["defects"]:
        symbol = str(defect["symbol"])
        start = int(defect["timestamp_ms"])
        kind = str(defect["kind"])
        details = defect["details"]
        count = 1
        if kind == "stale_run":
            count = int(details["length"])
        elif kind == "gap":
            count = int(details["missing_minutes"])
        bucket = covered.setdefault(symbol, set())
        bucket.update(start + offset * MINUTE_MS for offset in range(count))
    return covered


def _clean_windows(minutes: list[_Minute], banned: set[int], symbol: str) -> list[_Window]:
    windows: list[_Window] = []
    run: list[_Minute] = []
    for minute in minutes:
        if minute.timestamp_ms in banned:
            continue
        if run and minute.timestamp_ms - run[-1].timestamp_ms != MINUTE_MS:
            _emit(windows, symbol, run)
            run = []
        run.append(minute)
    _emit(windows, symbol, run)
    return windows


def _emit(windows: list[_Window], symbol: str, run: list[_Minute]) -> None:
    count = len(run) - LOOKBACK_STEPS + 1
    if count <= 0:
        return
    windows.extend(
        _Window(symbol, tuple(run[offset : offset + LOOKBACK_STEPS])) for offset in range(count)
    )


def _select_anchor(btc: list[_Window], eth: list[_Window]) -> _Anchor:
    btc_by_end = {window.end_ms: window for window in btc}
    eth_by_end = {window.end_ms: window for window in eth}
    for ready in btc:
        now_ms = ready.end_ms + MINUTE_MS
        stale = btc_by_end.get(now_ms - _STALE_LAG_MS)
        unclosed = btc_by_end.get(now_ms)  # opens at NOW, closes at NOW + 1 min
        eth_ends = sorted(end for end in eth_by_end if _is_fresh_closed(now_ms, end))
        dup_ends = sorted(
            end for end in btc_by_end if end != ready.end_ms and _is_fresh_closed(now_ms, end)
        )
        if (
            stale is not None
            and unclosed is not None
            and len(eth_ends) >= _MIN_ETH_WINDOWS
            and dup_ends
        ):
            return _Anchor(
                ready=ready,
                stale=stale,
                eth_ready=eth_by_end[eth_ends[0]],
                eth_other=eth_by_end[eth_ends[1]],
                duplicate=btc_by_end[dup_ends[0]],
                unclosed=unclosed,
                now_ms=now_ms,
            )
    msg = "no BTCUSDT clean window satisfies the shared fixture clock"
    raise ValueError(msg)


def _is_fresh_closed(now_ms: int, end_ms: int) -> bool:
    """Last bar closed (``now >= end + 1 min``) and not stale (``now - end <= max staleness``)."""
    return MINUTE_MS <= now_ms - end_ms <= _MAX_STALENESS_MS


def _ready_sequence(windows: list[_Window]) -> tuple[_Window, ...]:
    need = _SEQUENCE_COUNT
    for index in range(len(windows) - need + 1):
        group = windows[index : index + need]
        origin = group[0].start_ms
        if all(group[i].start_ms == origin + i * MINUTE_MS for i in range(need)):
            return tuple(group)
    msg = "no 10 consecutive clean BTCUSDT windows"
    raise ValueError(msg)


def _from_window(window: _Window, *, symbol: str | None = None) -> _Item:
    return _Item(
        symbol=window.symbol if symbol is None else symbol,
        state=WindowState.READY.value,
        reason=None,
        points_collected=LOOKBACK_STEPS,
        expected_points=LOOKBACK_STEPS,
        start_ms=window.start_ms,
        end_ms=window.end_ms,
        features=tuple(row.values for row in window.rows),
    )


def _warmup_item(window: _Window) -> _Item:
    rows = window.rows[-_WARMUP_POINTS:]
    return _Item(
        symbol=window.symbol,
        state=WindowState.WARMUP.value,
        reason="not_enough_points",
        points_collected=_WARMUP_POINTS,
        expected_points=LOOKBACK_STEPS,
        start_ms=rows[0].timestamp_ms,
        end_ms=rows[-1].timestamp_ms,
        features=tuple(row.values for row in rows),
    )


def _not_ready_item(window: _Window) -> _Item:
    return _Item(
        symbol=window.symbol,
        state=WindowState.NOT_READY.value,
        reason="not_ready",
        points_collected=0,
        expected_points=LOOKBACK_STEPS,
        start_ms=window.start_ms,
        end_ms=window.end_ms,
        features=(),
    )


def _with_value(item: _Item, value: float) -> _Item:
    first = (value, *item.features[0][1:])
    return replace(item, features=(first, *item.features[1:]))


def _break_high(item: _Item) -> _Item:
    """Lower the first high so it is strictly below ``max(open, close)``."""
    rows = [list(row) for row in item.features]
    row = rows[0]
    open_at = DS_COLUMNS.index("open")
    high_at = DS_COLUMNS.index("high")
    low_at = DS_COLUMNS.index("low")
    close_at = DS_COLUMNS.index("close")
    top = max(row[open_at], row[close_at])
    low = row[low_at]
    row[high_at] = low + (top - low) / 2.0
    return replace(item, features=tuple(tuple(values) for values in rows))


def _swap_open_close(item: _Item) -> tuple[_Item, tuple[str, ...]]:
    names = list(DS_COLUMNS)
    open_at = names.index("open")
    close_at = names.index("close")
    names[open_at], names[close_at] = names[close_at], names[open_at]
    perm = tuple(DS_COLUMNS.index(name) for name in names)
    features = tuple(tuple(row[index] for index in perm) for row in item.features)
    return replace(item, features=features), tuple(names)


def _one(name: str, item: _Item, generated_at_ms: int, reason: ReasonCode | None) -> _Spec:
    status = ResultStatus.OK if reason is None else ResultStatus.NO_SIGNAL
    return _Spec(name, (_Outcome(item, status, reason),), generated_at_ms)


def _specs(anchor: _Anchor) -> tuple[_Spec, ...]:
    ready = _from_window(anchor.ready)
    warmup = _warmup_item(anchor.ready)
    unknown = _from_window(anchor.ready, symbol=_UNKNOWN_SYMBOL)
    duplicate = _from_window(anchor.duplicate)
    swapped, columns = _swap_open_close(ready)
    now = anchor.now_ms
    nan = replace(
        _one("nan", _with_value(ready, math.nan), now, ReasonCode.NON_FINITE),
        non_finite=True,
    )
    inf = replace(
        _one("inf", _with_value(ready, math.inf), now, ReasonCode.NON_FINITE),
        non_finite=True,
    )
    wrong_columns = replace(
        _one("wrong_columns_order", swapped, now, ReasonCode.SCHEMA_ERROR),
        columns=columns,
    )
    multi = _Spec(
        "multi_mixed",
        (
            _Outcome(_from_window(anchor.eth_ready), ResultStatus.OK, None),
            _Outcome(warmup, ResultStatus.NO_SIGNAL, ReasonCode.WARMUP),
            _Outcome(
                _break_high(_from_window(anchor.eth_other)),
                ResultStatus.NO_SIGNAL,
                ReasonCode.INVALID_VALUES,
            ),
            _Outcome(unknown, ResultStatus.NO_SIGNAL, ReasonCode.UNKNOWN_SYMBOL),
        ),
        now,
    )
    return (
        _one("ready", ready, now, None),
        _one("warmup", warmup, now, ReasonCode.WARMUP),
        _one("not_ready", _not_ready_item(anchor.ready), now, ReasonCode.NOT_READY),
        _one("unclosed_bar", _from_window(anchor.unclosed), now, ReasonCode.UNCLOSED_BAR),
        _one("stale", _from_window(anchor.stale), now, ReasonCode.STALE),
        _one(
            "gap_point_count",
            replace(ready, points_collected=LOOKBACK_STEPS - 1),
            now,
            ReasonCode.GAP,
        ),
        _one(
            "gap_bounds",
            replace(ready, start_ms=ready.end_ms - LOOKBACK_STEPS * MINUTE_MS),
            now,
            ReasonCode.GAP,
        ),
        nan,
        inf,
        _one(
            "wrong_shape",
            replace(ready, features=ready.features[:-1]),
            now,
            ReasonCode.WRONG_SHAPE,
        ),
        wrong_columns,
        _one("invalid_ohlc", _break_high(ready), now, ReasonCode.INVALID_VALUES),
        _one("unknown_symbol", unknown, now, ReasonCode.UNKNOWN_SYMBOL),
        _one("duplicate_a", duplicate, now, None),
        _one("duplicate_b", duplicate, now + _DUPLICATE_LAG_MS, ReasonCode.DUPLICATE),
        multi,
    )


def _payload(spec: _Spec) -> dict[str, object]:
    """Envelope dict. NaN/Inf skip the model: it rejects them before NON_FINITE exists."""
    body: dict[str, object] = {
        "contractVersion": _CONTRACT_VERSION,
        "timeframe": Timeframe.M1.value,
        "lookbackSteps": LOOKBACK_STEPS,
        "featureColumns": list(spec.columns),
        "generatedAt": _iso(spec.generated_at_ms),
        "items": [outcome.item.to_dict() for outcome in spec.outcomes],
    }
    if spec.non_finite:
        return body
    model = DsWindowEnvelope.model_validate(body)
    return cast("dict[str, object]", model.model_dump(mode="json", by_alias=True))


def _sequence_payload(window: _Window) -> dict[str, object]:
    spec = _one("ready_sequence", _from_window(window), window.end_ms + MINUTE_MS, None)
    return _payload(spec)


def _iso(timestamp_ms: int) -> str:
    moment = dt.datetime.fromtimestamp(timestamp_ms // 1_000, tz=dt.UTC).replace(
        microsecond=(timestamp_ms % 1_000) * 1_000
    )
    return moment.isoformat().replace("+00:00", "Z")


def _pretty(payload: dict[str, object]) -> str:
    return json.dumps(payload, indent=2, sort_keys=False, allow_nan=True) + "\n"


def _compact(payload: dict[str, object]) -> str:
    return json.dumps(payload, separators=(",", ":"), sort_keys=False, allow_nan=False)


def _prepare(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    gitkeep = directory / ".gitkeep"
    if gitkeep.is_file():
        gitkeep.unlink()


def _write(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))


def _reason_cell(reason: ReasonCode | None) -> str:
    return "" if reason is None else reason.value


def _render_expected(
    anchor: _Anchor,
    specs: tuple[_Spec, ...],
    sequence: tuple[_Window, ...],
) -> str:
    parts = (
        _header(anchor),
        _main_table(specs),
        _notes(),
        _streams(specs, sequence),
    )
    return "\n\n".join(parts) + "\n"


def _header(anchor: _Anchor) -> str:
    now = anchor.now_ms
    generated = _iso(now)
    allowed = ",".join(_ALLOWED_SYMBOLS)
    return "\n".join(
        (
            "# Window fixtures",
            "",
            "Assumed settings: "
            f"`MS_ALLOWED_SYMBOLS={allowed}`, "
            f"`MS_MAX_STALENESS_S={_MAX_STALENESS_S}`, "
            f"`now={now}`, "
            f"task `{_TASK}`, "
            f"timeframe `{Timeframe.M1.value}`.",
            "",
            f"`NOW_MS` is the `windowEndTimestamp` of `ready` plus {MINUTE_MS} "
            f"(`{now}`). `generatedAt` is that instant as UTC (`{generated}`), "
            f"except `duplicate_b` (`{_iso(now + _DUPLICATE_LAG_MS)}`).",
            "",
            "Timestamp choice: real clean-row timestamps, no rewriting. "
            "`ready` is the earliest BTCUSDT clean 64-minute window with end `E` such that "
            "a clean BTCUSDT window ends at `NOW - 20 min` and at `NOW`, and at least two clean "
            "ETHUSDT windows are closed and fresh at `NOW` "
            f"(60000 ms <= now - windowEnd <= {_MAX_STALENESS_MS} ms). "
            "A window is stale iff `now - windowEnd > 900 s` (strict; the boundary is fresh; "
            "measured from the OPEN time of the last bar). A window is unclosed iff "
            "`now < windowEnd + 60 s` (`now == windowEnd + 60 s` passes). "
            "Other single-item fixtures mutate that ready window in the intended field only, "
            "except `stale` (real window ending at `NOW - 20 min`), `unclosed_bar` (real window "
            "ending at `NOW`), `warmup` "
            f"(last {_WARMUP_POINTS} minutes of the ready window, customer reason "
            "`not_enough_points`), and "
            "`duplicate_a` / `duplicate_b` (earliest other clean BTCUSDT window that is closed, "
            "fresh at `NOW` and is not `E`, so the pair is the first idempotency key "
            "for that end; `duplicate_b` differs only in `generatedAt`, +1 s). "
            "A defect row is a minute covered by `defects.json`: the listed timestamp, "
            "every minute of a `stale_run` (`length`), and gap minutes (already absent). "
            "Misaligned extra rows are skipped and do not break a 60_000 ms run.",
            "",
            f"Envelope `contractVersion` is `{_CONTRACT_VERSION}`. "
            f"Correct 64-point span is {_SPAN_MS} ms (63 minutes). "
            "`gap_bounds` sets `windowStartTimestamp` to `windowEnd - 64 min`.",
        )
    )


def _main_table(specs: tuple[_Spec, ...]) -> str:
    lines = [
        "| fixture | item | symbol | state | expected status | expected reason | schema-valid |",
        "|---|---|---|---|---|---|---|",
    ]
    for spec in specs:
        valid = "no" if spec.non_finite else "yes"
        for index, outcome in enumerate(spec.outcomes):
            lines.append(
                f"| {spec.name} | {index} | {outcome.item.symbol} | {outcome.item.state} | "
                f"{outcome.status.value} | {_reason_cell(outcome.reason)} | {valid} |"
            )
    return "\n".join(lines)


def _notes() -> str:
    duplicate = (
        f"{_NOTE_DUPLICATE_LEAD} "
        f"Architecture §11.3: {_NOTE_DUPLICATE_113}. "
        f"Architecture §11.4: {_NOTE_DUPLICATE_114} "
        f"{_NOTE_IDEMPOTENCY_KEY}."
    )
    return "\n".join(
        (
            "## Notes",
            "",
            f"- {_NOTE_NON_FINITE}",
            "- `nan` writes one `NaN` token and `inf` one `Infinity` token, "
            "both at `items[0].features[0][0]`.",
            f"- {_NOTE_TIMEFRAME}",
            f"- {duplicate}",
        )
    )


def _streams(specs: tuple[_Spec, ...], sequence: tuple[_Window, ...]) -> str:
    by_name = {spec.name: spec for spec in specs}
    lines = [
        "## Streams",
        "",
        "### `contour.jsonl`",
        "",
        "Shared clock `now=NOW_MS`. One envelope per line. "
        "Expected result of each item, in file order:",
        "",
        "| line | fixture | item | symbol | expected status | expected reason |",
        "|---|---|---|---|---|---|",
    ]
    for line_no, name in enumerate(_CONTOUR):
        spec = by_name[name]
        for index, outcome in enumerate(spec.outcomes):
            lines.append(
                f"| {line_no} | {name} | {index} | {outcome.item.symbol} | "
                f"{outcome.status.value} | {_reason_cell(outcome.reason)} |"
            )
    lines.extend(
        (
            "",
            "### `ready_sequence.jsonl`",
            "",
            "10 consecutive READY `BTCUSDT` windows sliding by 1 minute from the earliest "
            "clean run. Replay clock sets `now = windowEnd + 60 s` for each line. "
            "Every item is `OK` with no reason.",
            "",
            "| line | symbol | windowEndTimestamp | expected status | expected reason |",
            "|---|---|---|---|---|---|",
        )
    )
    for index, window in enumerate(sequence):
        lines.append(
            f"| {index} | {window.symbol} | {window.end_ms} | {ResultStatus.OK.value} |  |"
        )
    return "\n".join(lines)
