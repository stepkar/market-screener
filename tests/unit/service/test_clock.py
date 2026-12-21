"""Тесты для service.clock."""

from __future__ import annotations

import datetime as dt

import pytest

from ms_trend.core.protocols import Clock
from ms_trend.service.clock import (
    FixedClock,
    ReplayClock,
    SystemClock,
    datetime_to_ms,
    ms_to_datetime,
)

T0 = dt.datetime(2026, 1, 1, 3, 29, tzinfo=dt.UTC)


def test_all_clocks_satisfy_protocol() -> None:
    assert isinstance(SystemClock(), Clock)
    assert isinstance(FixedClock(T0), Clock)
    assert isinstance(ReplayClock(T0), Clock)


def test_system_clock_is_aware_utc() -> None:
    now = SystemClock().now()
    assert now.utcoffset() == dt.timedelta(0)


def test_fixed_clock_constant_and_normalized() -> None:
    plus3 = dt.timezone(dt.timedelta(hours=3))
    clock = FixedClock(T0.astimezone(plus3))
    assert clock.now() == T0
    assert clock.now().tzinfo is dt.UTC
    assert clock.now() == clock.now()


def test_naive_rejected() -> None:
    naive = dt.datetime(2026, 1, 1)
    with pytest.raises(ValueError, match="aware"):
        FixedClock(naive)
    with pytest.raises(ValueError, match="aware"):
        ReplayClock(naive)
    with pytest.raises(ValueError, match="aware"):
        ReplayClock(T0).set(naive)
    with pytest.raises(ValueError, match="aware"):
        datetime_to_ms(naive)


def test_replay_clock_moves_forward_only() -> None:
    clock = ReplayClock(T0)
    clock.advance(dt.timedelta(seconds=5))
    assert clock.now() == T0 + dt.timedelta(seconds=5)
    clock.advance(dt.timedelta(0))
    clock.set(T0 + dt.timedelta(minutes=1))
    assert clock.now() == T0 + dt.timedelta(minutes=1)
    clock.set(T0 + dt.timedelta(minutes=1))
    with pytest.raises(ValueError, match="backwards"):
        clock.set(T0)
    with pytest.raises(ValueError, match="backwards"):
        clock.advance(dt.timedelta(seconds=-1))
    assert clock.now() == T0 + dt.timedelta(minutes=1)


def test_ms_roundtrip() -> None:
    ms = 1767238140000
    assert datetime_to_ms(ms_to_datetime(ms)) == ms
    assert ms_to_datetime(ms) == dt.datetime(2026, 1, 1, 3, 29, tzinfo=dt.UTC)
