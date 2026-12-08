"""Window sources: raw DS envelope lines for the worker (architecture 11.7).

``FixtureSource`` replays a JSONL file and drives a :class:`ReplayClock`: before each line the
clock is set to ``max(windowEnd) + 60 s`` of that line's items, never backwards (a line whose
target is earlier than the current clock leaves the clock as it is). A line that is not a
parsable envelope does not move the clock; it is still yielded, the pipeline answers NO_SIGNAL.

``ApiSource`` is a stub until the API contract is issued (arch §11.7).
"""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Final, Protocol

from ms_trend.core.errors import ConfigError
from ms_trend.service.clock import ms_to_datetime

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from pydantic import SecretStr

    from ms_trend.service.clock import ReplayClock

CLOCK_LEAD: Final = dt.timedelta(seconds=60)
_EPOCH: Final = ms_to_datetime(0)


class WindowSource(Protocol):
    """Iterable of raw envelope lines (one JSON document per line)."""

    def read(self) -> Iterator[str]:
        """Raw lines, in order."""
        ...

    def __iter__(self) -> Iterator[str]:
        """Same as :meth:`read`."""
        ...


def line_clock_target(line: str) -> dt.datetime | None:
    """``max(windowEndTimestamp) + 60 s`` over the items of an envelope line, else ``None``."""
    try:
        payload: object = json.loads(line)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    items: object = payload.get("items")
    if not isinstance(items, list):
        return None
    ends: list[int] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        end: object = item.get("windowEndTimestamp")
        if isinstance(end, int) and not isinstance(end, bool) and end >= 0:
            ends.append(end)
    if not ends:
        return None
    try:
        return ms_to_datetime(max(ends)) + CLOCK_LEAD
    except OverflowError:
        return None


def _lines(path: Path) -> Iterator[str]:
    try:
        with path.open(encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if line:
                    yield line
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"cannot read stream {path}: {type(exc).__name__}"
        raise ConfigError(msg) from exc


def stream_start(path: Path) -> dt.datetime:
    """Clock target of the first parsable line (epoch when there is none)."""
    for line in _lines(path):
        target = line_clock_target(line)
        if target is not None:
            return target
    return _EPOCH


class FixtureSource:
    """Replay of a JSONL stream; moves ``clock`` forward before each line."""

    def __init__(self, path: Path, clock: ReplayClock) -> None:
        if not path.is_file():
            msg = f"stream file not found: {path}"
            raise ConfigError(msg)
        self._path = path
        self._clock = clock

    def read(self) -> Iterator[str]:
        """Yield non-blank lines, advancing the clock first."""
        for line in _lines(self._path):
            target = line_clock_target(line)
            if target is not None and target > self._clock.now():
                self._clock.set(target)
            yield line

    def __iter__(self) -> Iterator[str]:
        return self.read()


class ApiSource:
    """Stub: the DS API contract is not issued yet."""

    def __init__(self, url: str | None, token: SecretStr | None = None) -> None:
        if not url:
            msg = "source_url is required for the api source"
            raise ConfigError(msg)
        self._url = url
        self._token = token

    def __repr__(self) -> str:
        return f"ApiSource(token={'set' if self._token is not None else 'unset'})"

    def read(self) -> Iterator[str]:
        """Not implemented until the API contract is issued."""
        msg = "API contract not issued yet (see arch §11.7)"
        raise NotImplementedError(msg)

    def __iter__(self) -> Iterator[str]:
        return self.read()
