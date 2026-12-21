"""Политика ретраев: backoff, бюджет времени, Retry-After и классификация статусов."""

from __future__ import annotations

import pytest

from ms_trend.core.errors import PublishError
from ms_trend.transport.retry import (
    RetryableError,
    RetryExhaustedError,
    RetryPolicy,
    call_with_retry,
    classify_status,
)


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Flaky:
    """Падает с заданными ошибками по очереди, затем возвращает ``"ok"``."""

    def __init__(self, *errors: Exception) -> None:
        self.errors = list(errors)
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


def run(fn: Flaky, policy: RetryPolicy, clock: FakeTime, rand: float = 0.0) -> str:
    return call_with_retry(
        fn, policy=policy, sleep=clock.sleep, monotonic=clock.monotonic, rand=lambda: rand
    )


def test_two_failures_then_success_within_backoff_envelope() -> None:
    clock = FakeTime()
    fn = Flaky(RetryableError("HTTP 503"), RetryableError("HTTP 503"))
    policy = RetryPolicy(base_delay_s=0.5, max_delay_s=8.0)
    assert run(fn, policy, clock, rand=0.0) == "ok"
    assert fn.calls == 3
    assert clock.sleeps == [0.5, 1.0]  # rand=0 — без уменьшения джиттером


def test_full_jitter_scales_delay() -> None:
    clock = FakeTime()
    fn = Flaky(RetryableError("x"), RetryableError("x"))
    run(fn, RetryPolicy(base_delay_s=1.0, max_delay_s=8.0), clock, rand=0.5)
    assert clock.sleeps == [0.5, 1.0]
    for index, delay in enumerate(clock.sleeps, start=1):
        assert 0.0 <= delay <= min(8.0, 1.0 * 2 ** (index - 1))


def test_delay_capped_by_max_delay() -> None:
    clock = FakeTime()
    fn = Flaky(*(RetryableError("x") for _ in range(5)))
    policy = RetryPolicy(max_attempts=6, max_elapsed_s=1000.0, base_delay_s=1.0, max_delay_s=3.0)
    run(fn, policy, clock)
    assert clock.sleeps == [1.0, 2.0, 3.0, 3.0, 3.0]


def test_publish_error_is_not_retried() -> None:
    clock = FakeTime()
    fn = Flaky(PublishError("HTTP 400"))
    with pytest.raises(PublishError) as info:
        run(fn, RetryPolicy(), clock)
    assert not isinstance(info.value, RetryExhaustedError)
    assert fn.calls == 1
    assert clock.sleeps == []


def test_attempts_exhausted_after_exactly_max_attempts() -> None:
    clock = FakeTime()
    fn = Flaky(*(RetryableError("HTTP 503") for _ in range(10)))
    policy = RetryPolicy(max_attempts=3, max_elapsed_s=1000.0)
    with pytest.raises(RetryExhaustedError) as info:
        run(fn, policy, clock)
    assert fn.calls == 3
    assert len(clock.sleeps) == 2
    assert isinstance(info.value.__cause__, RetryableError)
    assert "3 attempts" in str(info.value)


def test_single_attempt_never_sleeps() -> None:
    clock = FakeTime()
    fn = Flaky(RetryableError("x"))
    with pytest.raises(RetryExhaustedError):
        run(fn, RetryPolicy(max_attempts=1), clock)
    assert fn.calls == 1
    assert clock.sleeps == []


def test_retry_after_is_honoured() -> None:
    clock = FakeTime()
    fn = Flaky(RetryableError("HTTP 429", retry_after_s=2.0))
    assert run(fn, RetryPolicy(base_delay_s=0.5), clock) == "ok"
    assert clock.sleeps == [2.0]


def test_retry_after_capped_by_remaining_budget() -> None:
    clock = FakeTime()
    fn = Flaky(RetryableError("HTTP 429", retry_after_s=100.0))
    assert run(fn, RetryPolicy(max_elapsed_s=10.0), clock) == "ok"
    assert clock.sleeps == [10.0]
    assert clock.now <= 10.0


def test_budget_never_exceeded_by_backoff() -> None:
    clock = FakeTime()
    fn = Flaky(*(RetryableError("x") for _ in range(50)))
    policy = RetryPolicy(max_attempts=50, max_elapsed_s=5.0, base_delay_s=1.0, max_delay_s=4.0)
    with pytest.raises(RetryExhaustedError) as info:
        run(fn, policy, clock)
    assert clock.now <= 5.0
    assert "budget" in str(info.value)
    assert fn.calls < 50


def test_budget_already_spent_by_slow_attempt() -> None:
    clock = FakeTime()

    def slow() -> str:
        clock.now += 40.0
        raise RetryableError("timeout")

    with pytest.raises(RetryExhaustedError):
        call_with_retry(
            slow,
            policy=RetryPolicy(max_elapsed_s=30.0),
            sleep=clock.sleep,
            monotonic=clock.monotonic,
            rand=lambda: 0.0,
        )
    assert clock.sleeps == []


def test_default_time_sources_work() -> None:
    fn = Flaky()
    assert call_with_retry(fn, policy=RetryPolicy()) == "ok"


@pytest.mark.parametrize(
    ("code", "verdict"),
    [
        (200, "ok"),
        (204, "ok"),
        (299, "ok"),
        (429, "retry"),
        (500, "retry"),
        (503, "retry"),
        (599, "retry"),
        (400, "fatal"),
        (401, "fatal"),
        (404, "fatal"),
        (422, "fatal"),
        (301, "fatal"),
        (100, "fatal"),
        (600, "fatal"),
    ],
)
def test_classify_status(code: int, verdict: str) -> None:
    assert classify_status(code) == verdict


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"max_attempts": True},
        {"max_elapsed_s": 0.0},
        {"base_delay_s": -1.0},
        {"max_delay_s": float("inf")},
        {"max_delay_s": float("nan")},
        {"jitter": 1.5},
        {"jitter": -0.1},
    ],
)
def test_policy_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="must be"):
        RetryPolicy(**kwargs)  # type: ignore[arg-type]
