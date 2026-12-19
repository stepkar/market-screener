"""Tests for the direction baselines: majority, stratified random, rule-based."""

from __future__ import annotations

import datetime as dt
import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ms_trend.core.config import DirectionStateLabelerConfig
from ms_trend.core.errors import ArtifactError, ConfigError
from ms_trend.core.protocols import Model
from ms_trend.core.types import DS_COLUMNS, FORBIDDEN_MODEL_INPUTS, Task
from ms_trend.data.sampling import sample_symbol
from ms_trend.labels.direction_state import horizon_paths, rolling_sigma
from ms_trend.models import baselines
from ms_trend.models.artifact import load_artifact, verify_artifact
from ms_trend.models.baselines import (
    MajorityBaseline,
    RuleBasedDirection,
    StratifiedRandomBaseline,
    load_baseline,
    make_baseline_artifact,
)
from ms_trend.service.clock import FixedClock, ms_to_datetime
from ms_trend.service.validator import WindowValidator

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pandas as pd

Array = np.ndarray[Any, Any]
L = 64
MINUTE = 60_000
T0 = dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC)
CLOSE = DS_COLUMNS.index("close")


def windows_from_close(close: Array, length: int | None = None) -> Array:
    """``(n, length, 6)`` windows whose close is given as ``(n, length)``; other columns junk."""
    n = len(close)
    length = close.shape[1] if length is None else length
    out = np.ones((n, length, 6), dtype=np.float64)
    out[:, :, CLOSE] = close
    return out


def small(**kw: Any) -> RuleBasedDirection:
    params: dict[str, Any] = {"horizon": 3, "vol_window": 3, "min_duration": 2, "window_length": 8}
    params.update(kw)
    return RuleBasedDirection(**params)


# ---------------------------------------------------------------- majority / stratified


def test_protocol_and_task() -> None:
    for model in (
        MajorityBaseline(),
        StratifiedRandomBaseline(3),
        RuleBasedDirection(),
    ):
        assert isinstance(model, Model)
        assert model.task is Task.DIRECTION_STATE
        assert model.classes_ == (-1, 0, 1)


def test_majority_uses_only_the_given_train_labels() -> None:
    y = np.array([1, 1, 1, 1, 0, -1, -1, 0, 0, 0], dtype=np.int8)
    train = np.arange(y.size) < 6  # the mask of the split's train part
    model = MajorityBaseline().fit(np.zeros((6, 2), dtype=np.float32), y[train])
    assert model.shares == (1 / 6, 1 / 6, 4 / 6)
    assert model.majority_class == 1
    all_rows = MajorityBaseline().fit(np.zeros((10, 2), dtype=np.float32), y)
    assert all_rows.majority_class == 0  # would differ if val/test labels leaked in
    proba = model.predict_proba(np.zeros((5, 2), dtype=np.float32))
    assert proba.dtype == np.float32
    assert proba.shape == (5, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba.argmax(axis=1) == 2).all()


def test_majority_weights_ties_and_errors() -> None:
    x = np.zeros((4, 1), dtype=np.float32)
    tie = MajorityBaseline().fit(x, np.array([-1, 0, 1, 1], dtype=np.int8))
    assert tie.majority_class == 1
    tie = MajorityBaseline().fit(x, np.array([-1, -1, 1, 1], dtype=np.int8))
    assert tie.majority_class == -1  # lowest code on ties
    weighted = MajorityBaseline().fit(
        x, np.array([-1, 0, 0, 1], dtype=np.int8), sample_weight=np.array([5.0, 1, 1, 1])
    )
    assert weighted.majority_class == -1
    with pytest.raises(ValueError, match="not fitted"):
        MajorityBaseline().predict_proba(x)
    with pytest.raises(ValueError, match="classes"):
        MajorityBaseline().fit(x, np.array([0, 1, 2, 0], dtype=np.int8))
    with pytest.raises(ValueError, match="non-empty"):
        MajorityBaseline().fit(x[:0], np.zeros(0, dtype=np.int8))
    with pytest.raises(ValueError, match="sample_weight"):
        MajorityBaseline().fit(x, np.zeros(4, dtype=np.int8), sample_weight=-np.ones(4))


def _features(n: int, seed: int = 0) -> Array:
    return np.random.default_rng(seed).normal(size=(n, 7)).astype(np.float32)


def test_stratified_deterministic_classes_and_shares() -> None:
    y = np.array([-1] * 2 + [0] * 5 + [1] * 3, dtype=np.int8)
    x = _features(4000)
    a = StratifiedRandomBaseline(7).fit(x[:10], y).predict_proba(x)
    b = StratifiedRandomBaseline(7).fit(x[:10], y).predict_proba(x)
    c = StratifiedRandomBaseline(8).fit(x[:10], y).predict_proba(x)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.dtype == np.float32
    assert set(np.unique(a)) == {0.0, 1.0}
    assert (a.sum(axis=1) == 1.0).all()
    freq = a.mean(axis=0)
    assert np.allclose(freq, [0.2, 0.5, 0.3], atol=0.04)
    # a class may only be drawn if the train had it
    only = StratifiedRandomBaseline(1).fit(x[:3], np.array([0, 0, 1], dtype=np.int8))
    assert only.predict_proba(x)[:, 0].sum() == 0.0


def test_stratified_row_is_independent_of_batch_and_history() -> None:
    y = np.array([-1, 0, 1, 0], dtype=np.int8)
    x = _features(50, 3)
    model = StratifiedRandomBaseline(5).fit(x[:4], y)
    batch = model.predict_proba(x)
    for i in (0, 17, 49):
        assert np.array_equal(model.predict_proba(x[i : i + 1])[0], batch[i])
    assert np.array_equal(model.predict_proba(x[::-1])[::-1], batch)
    assert model.predict_proba(x[:0]).shape == (0, 3)


def test_stratified_errors() -> None:
    with pytest.raises(ValueError, match="seed"):
        StratifiedRandomBaseline(-1)
    with pytest.raises(ValueError, match="not fitted"):
        StratifiedRandomBaseline(0).predict_proba(_features(2))


@pytest.mark.parametrize("kind", ["majority", "stratified"])
def test_save_load_same_predictions(tmp_path: Path, kind: str) -> None:
    y = np.array([-1, 0, 0, 1, 1, 1], dtype=np.int8)
    x = _features(300, 9)
    model: MajorityBaseline | StratifiedRandomBaseline
    if kind == "majority":
        model = MajorityBaseline().fit(x[:6], y)
    else:
        model = StratifiedRandomBaseline(11).fit(x[:6], y)
    model.save(tmp_path)
    loaded = type(model).load(tmp_path)
    assert np.array_equal(loaded.predict_proba(x), model.predict_proba(x))
    assert loaded.to_bytes() == model.to_bytes()
    raw = json.loads((tmp_path / "model.baseline.json").read_text(encoding="utf-8"))
    assert raw["format"] == "baseline-json"
    assert raw["kind"] == kind


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        '{"format": "other", "kind": "majority", "params": {}}',
        '{"format": "baseline-json", "kind": "nope", "params": {}}',
        '{"format": "baseline-json", "kind": "majority", "params": []}',
        '{"format": "baseline-json", "kind": "majority", "params": {"shares": [1, 1, 1]}}',
        '{"format": "baseline-json", "kind": "majority", "params": {"shares": ["a", 0, 0]}}',
        '{"format": "baseline-json", "kind": "stratified", "params": {"seed": "x"}}',
        '{"format": "baseline-json", "kind": "rule_based", "params": {"horizon": 0}}',
        '{"format": "baseline-json", "kind": "rule_based", "params": {"bogus": 1}}',
    ],
)
def test_load_rejects_bad_documents(content: str) -> None:
    with pytest.raises(ArtifactError):
        load_baseline(content.encode())


def test_load_wrong_kind_and_missing(tmp_path: Path) -> None:
    MajorityBaseline((0.2, 0.5, 0.3)).save(tmp_path)
    with pytest.raises(ArtifactError, match="expected"):
        RuleBasedDirection.load(tmp_path)
    with pytest.raises(ArtifactError, match="cannot read"):
        MajorityBaseline.load(tmp_path / "missing")


# ---------------------------------------------------------------- rule-based: config


def test_config_limit_on_min_duration() -> None:
    RuleBasedDirection(min_duration=4)  # W=60, L=64: 61 + 3 = 64 closes
    with pytest.raises(ConfigError, match=r"min_duration=5.*<= window_length - vol_window"):
        RuleBasedDirection(min_duration=5)
    with pytest.raises(ConfigError, match="exceeds"):
        RuleBasedDirection(horizon=62, vol_window=2, min_duration=3, window_length=64)
    with pytest.raises(ConfigError):
        RuleBasedDirection(rho=0.0)
    with pytest.raises(ConfigError):
        RuleBasedDirection(k=-1.0)


def test_from_labeler_config_copies_all_parameters() -> None:
    cfg = DirectionStateLabelerConfig(
        kind="direction_state", horizon=8, vol_window=40, k=0.7, rho=0.8, alpha=0.4, min_duration=3
    )
    model = RuleBasedDirection.from_labeler_config(cfg)
    assert model._params() == {
        "horizon": 8,
        "vol_window": 40,
        "k": 0.7,
        "delta_min_bps": 5.0,
        "rho": 0.8,
        "alpha": 0.4,
        "min_duration": 3,
        "window_length": 64,
    }
    default = RuleBasedDirection.from_labeler_config(
        DirectionStateLabelerConfig(kind="direction_state")
    )
    assert default.min_duration == 3


def test_shape_and_close_validation() -> None:
    model = small()
    with pytest.raises(ValueError, match="shape"):
        model.predict_proba(np.ones((2, 7, 6)))
    with pytest.raises(ValueError, match="shape"):
        model.predict_proba(np.ones((2, 8)))
    bad = windows_from_close(np.full((1, 8), 100.0))
    bad[0, 3, CLOSE] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model.predict_proba(bad)
    bad[0, 3, CLOSE] = 0.0
    with pytest.raises(ValueError, match="positive"):
        model.predict_proba(bad)
    assert model.predict_proba(np.ones((0, 8, 6))).shape == (0, 3)


# ---------------------------------------------------------------- rule-based: hand numbers


def _predict(model: RuleBasedDirection, close: list[float]) -> int:
    return int(model.predict_class(windows_from_close(np.array([close])))[0])


def test_golden_hand_cases_h3_w3_m2() -> None:
    # i=7: base=4 (100), path ln(101.5/100), ln(103/100), ln(104.5/100) > 0, share 3/3, final 4.4%.
    # i=6: base=3 (100), path 0, ln(101.5/100), ln(103/100): share 2/3 < rho=0.7 -> raw NEUTRAL.
    up = [100, 100, 100, 100, 100, 101.5, 103, 104.5]
    assert _predict(small(min_duration=1), up) == 1
    assert _predict(small(min_duration=2), up) == 0  # duration filter needs 2 raw BUY in a row
    # one more bar of the same drift: i=6 has share 3/3 as well -> BUY with m=2.
    up2 = [100, 100, 100, 100.5, 101.5, 103, 104.5, 106]
    assert _predict(small(min_duration=2), up2) == 1
    down = [100, 100, 100, 100, 100, 98.5, 97, 95.5]
    assert _predict(small(min_duration=1), down) == -1
    assert _predict(small(min_duration=2), down) == 0
    down2 = [100, 100, 100, 99.5, 98.5, 97, 95.5, 94]
    assert _predict(small(min_duration=2), down2) == -1
    # a move below the delta_min deadband (5 bps) is NEUTRAL
    tiny = [100.0, 100.0, 100.0, 100.0, 100.01, 100.02, 100.03, 100.04]
    assert _predict(small(min_duration=1), tiny) == 0
    assert _predict(small(min_duration=1, delta_min_bps=1.0), tiny) == 1
    assert _predict(small(min_duration=1), [100.0] * 8) == 0


def test_shot_and_retreat_and_drawdown_are_neutral() -> None:
    # base=100, path 100.8 / 100 / 100.6: positive share 2/3, final 0.6% >= delta
    shot = [100, 100, 100, 100, 100, 100.8, 100, 100.6]
    assert _predict(small(min_duration=1, rho=0.7, k=0.1), shot) == 0
    assert _predict(small(min_duration=1, rho=0.6, k=0.1), shot) == 1
    # dip first: base=100, path 99 / 101 / 102 -> drawdown 1% beyond alpha * delta
    dip = [100, 100, 100, 100, 100, 99.0, 101.0, 102.0]
    assert _predict(small(min_duration=1, rho=0.6, k=0.1), dip) == 0
    assert _predict(small(min_duration=1, rho=0.6, alpha=10.0, k=0.1), dip) == 1


def test_sigma_uses_w_returns_and_oldest_close_matters_exactly_for_m4() -> None:
    drift = 100.0 * np.exp(0.001 * np.arange(L))
    base = RuleBasedDirection(min_duration=4)
    three = RuleBasedDirection(min_duration=3)
    assert int(base.predict_class(windows_from_close(drift[None]))[0]) == 1
    shifted = drift.copy()
    shifted[0] *= 1.5  # the oldest close enters sigma of position 60 only (closes 0..60)
    batch = windows_from_close(shifted[None])
    assert int(base.predict_class(batch)[0]) == 0  # sigma_60 explodes -> raw_60 NEUTRAL
    assert int(three.predict_class(batch)[0]) == 1  # positions 61..63 never see close[0]
    shifted = drift.copy()
    shifted[1] *= 1.5  # inside every sigma window of positions 61..63 and of 60
    assert int(three.predict_class(windows_from_close(shifted[None]))[0]) == 0


def test_documented_sigma_t_instead_of_sigma_t_minus_h() -> None:
    # Calm until the path start, then a volatile but net rising path (+2% / -1% steps).
    steps = np.concatenate([np.zeros(54), np.tile([0.02, -0.01], 5)])
    close = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(steps)]))[1:]
    assert close.size == L
    lc = np.log(close)
    sigma_t = float(rolling_sigma(lc, np.array([63]), 60)[0])
    padded = np.concatenate([np.full(10, lc[0]), lc])  # calm history before the window
    sigma_before = float(rolling_sigma(padded, np.array([63]), 60)[0])
    path = horizon_paths(lc, np.array([53]), 10)[0]
    assert sigma_before == 0.0
    assert (path > 0).all()
    assert path[-1] >= 5e-4  # sigma_{t-H} = 0 would give BUY ...
    assert path[-1] < 3.0 * sigma_t * math.sqrt(10)  # ... but delta from sigma_t blocks it
    model = RuleBasedDirection(k=3.0, min_duration=1)
    assert int(model.predict_class(windows_from_close(close[None]))[0]) == 0


# ---------------------------------------------------------------- rule-based: reference loop


def _reference(model: RuleBasedDirection, close: Array) -> int:
    """Per-bar loop using the labeler's own sigma / path helpers."""
    lc = np.log(close)
    h, w = model.horizon, model.vol_window
    raws = []
    for i in range(model.window_length - model.min_duration, model.window_length):
        sigma = float(rolling_sigma(lc, np.array([i]), w)[0])
        delta = max(model.k * sigma * math.sqrt(h), model.delta_min_bps * 1e-4)
        path = horizon_paths(lc, np.array([i - h]), h)[0]
        buy = (
            path[-1] >= delta
            and (path > 0).sum() / h >= model.rho
            and path.min() >= -model.alpha * delta
        )
        sell = (
            path[-1] <= -delta
            and (path < 0).sum() / h >= model.rho
            and path.max() <= model.alpha * delta
        )
        raws.append(int(buy) - int(sell))
    return raws[-1] if len(set(raws)) == 1 else 0


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"min_duration": 1},
        {"horizon": 5, "vol_window": 10, "min_duration": 3, "window_length": 20},
        {"horizon": 4, "vol_window": 6, "min_duration": 2, "window_length": 12, "rho": 1.0},
        {"horizon": 6, "vol_window": 8, "min_duration": 4, "window_length": 12, "alpha": 0.0},
    ],
)
def test_matches_loop_reference_on_random_walks(params: dict[str, Any]) -> None:
    model = RuleBasedDirection(**params)
    length = model.window_length
    rng = np.random.default_rng(42)
    n = 600
    drift = rng.normal(0.0, 6e-4, size=(n, 1))
    steps = drift + rng.normal(0.0, 4e-4, size=(n, length))
    steps[rng.random((n, length)) < 0.15] = 0.0
    close = 100.0 * np.exp(np.cumsum(steps, axis=1))
    got = model.predict_class(windows_from_close(close, length))
    want = np.array([_reference(model, row) for row in close])
    assert np.array_equal(got, want)
    assert set(np.unique(got)) >= {-1, 0, 1}
    proba = model.predict_proba(windows_from_close(close, length))
    assert np.array_equal(proba.argmax(axis=1) - 1, got)
    assert (proba.sum(axis=1) == 1.0).all()


def test_chunking_does_not_change_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 5e-4, size=(100, L)), axis=1))
    win = windows_from_close(close)
    whole = RuleBasedDirection(min_duration=2).predict_class(win)
    monkeypatch.setattr(baselines, "_CHUNK_ROWS", 7)
    assert np.array_equal(RuleBasedDirection(min_duration=2).predict_class(win), whole)


# ---------------------------------------------------------------- causality / poison / parity


def _trending_frame(
    make_series: Callable[..., pd.DataFrame], rows: int = 900, seed: int = 4
) -> pd.DataFrame:
    """Valid clean-like frame with trending closes (all three classes appear)."""
    frame = make_series(seed, rows)
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.normal(0.0, 1.2e-3, rows // 40 + 1), 40)[:rows]
    close = 100.0 * np.exp(np.cumsum(drift + rng.normal(0.0, 3e-4, rows)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    frame["close"] = close
    frame["open"] = open_
    frame["high"] = np.maximum(open_, close) * 1.0001
    frame["low"] = np.minimum(open_, close) * 0.9999
    return frame


def _offline(frame: pd.DataFrame) -> tuple[Array, Array]:
    sw = sample_symbol("AAA", frame)
    return sw.gather(), sw.positions


def test_trending_fixture_has_all_classes(make_series: Callable[..., pd.DataFrame]) -> None:
    windows, _ = _offline(_trending_frame(make_series))
    classes = RuleBasedDirection().predict_class(windows)
    assert set(np.unique(classes)) == {-1, 0, 1}


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    end=st.integers(L - 1, 399),
    scale=st.floats(0.1, 10.0),
)
def test_future_bars_do_not_change_the_prediction(seed: int, end: int, scale: float) -> None:
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.normal(0.0, 1.2e-3, 10), 40)
    close = 100.0 * np.exp(np.cumsum(drift + rng.normal(0.0, 3e-4, 400)))
    mutated = close.copy()
    mutated[end + 1 :] *= np.exp(rng.normal(0.0, 0.2 * scale, close.size - end - 1))
    model = RuleBasedDirection()

    def at(series: Array) -> int:
        window = windows_from_close(series[end - (L - 1) : end + 1][None])
        return int(model.predict_class(window)[0])

    assert at(close) == at(mutated)


def test_only_close_is_read_and_poison_columns_do_not_matter(
    make_series: Callable[..., pd.DataFrame],
) -> None:
    frame = _trending_frame(make_series)
    windows, _ = _offline(frame)
    model = RuleBasedDirection()
    base = model.predict_proba(windows)

    rng = np.random.default_rng(0)
    poisoned = windows.copy()
    for column in ("rd_value", "open", "high", "low", "volume"):
        idx = DS_COLUMNS.index(column)
        poisoned[:, :, idx] = rng.normal(size=poisoned.shape[:2])
    assert np.array_equal(model.predict_proba(poisoned), base)

    # signal_barrier / rating are not window columns at all and cannot be fed
    assert FORBIDDEN_MODEL_INPUTS.isdisjoint(DS_COLUMNS)
    with_extra = frame.copy()
    with_extra["signal_barrier"] = rng.choice([-1, 1], size=len(frame))
    with_extra["rating"] = rng.normal(size=len(frame))
    w_extra, _ = _offline(with_extra)
    assert np.array_equal(w_extra, windows)
    shuffled = with_extra.assign(
        signal_barrier=with_extra["signal_barrier"].sample(frac=1, random_state=1).to_numpy()
    )
    w_shuffled, _ = _offline(shuffled)
    assert np.array_equal(model.predict_proba(w_shuffled), base)
    for model2 in (MajorityBaseline((0.2, 0.5, 0.3)), StratifiedRandomBaseline(2, (0.2, 0.5, 0.3))):
        assert np.array_equal(model2.predict_proba(w_shuffled), model2.predict_proba(windows))


def _online_window(frame: pd.DataFrame, end_row: int) -> Array:
    """JSON envelope -> WindowValidator -> ValidatedWindow.array (batch of one)."""
    symbol = str(frame["symbol"].iloc[0])
    first = end_row - (L - 1)
    end_ts = int(frame["timestamp"].iloc[end_row])
    generated = ms_to_datetime(end_ts + MINUTE).isoformat().replace("+00:00", "Z")
    envelope = {
        "contractVersion": "model-window-64x6-v1",
        "timeframe": "1m",
        "lookbackSteps": L,
        "featureColumns": list(DS_COLUMNS),
        "generatedAt": generated,
        "items": [
            {
                "symbol": symbol,
                "state": "READY",
                "reason": None,
                "pointsCollected": L,
                "expectedPoints": L,
                "windowStartTimestamp": int(frame["timestamp"].iloc[first]),
                "windowEndTimestamp": end_ts,
                "features": frame.iloc[first : end_row + 1][list(DS_COLUMNS)].to_numpy().tolist(),
            }
        ],
    }
    validator = WindowValidator(
        allowed_symbols=[symbol],
        max_staleness_s=900,
        clock=FixedClock(ms_to_datetime(end_ts + MINUTE)),
    )
    verdict = validator.validate_envelope(json.dumps(envelope)).verdicts[0]
    assert verdict.ok, verdict.detail
    assert verdict.window is not None
    return np.ascontiguousarray(verdict.window.as_batch())


def test_offline_equals_online_for_every_shifted_window(
    make_series: Callable[..., pd.DataFrame], tmp_path: Path
) -> None:
    frame = _trending_frame(make_series)
    windows, positions = _offline(frame)
    y = np.array([-1, 0, 0, 1, 1, 1], dtype=np.int8)
    models: list[Any] = [
        RuleBasedDirection(),
        MajorityBaseline().fit(windows[:6], y),
        StratifiedRandomBaseline(5).fit(windows[:6], y),
    ]
    for model in models:
        # save -> load must not change a single prediction
        model.save(tmp_path / model.kind)
        model = type(model).load(tmp_path / model.kind)  # noqa: PLW2901
        offline = model.predict_proba(windows)
        ends = list(range(0, len(positions), 7))
        for pos in ends:
            end_row = int(positions[pos]) + (L - 1)
            online = model.predict_proba(_online_window(frame, end_row))
            assert np.array_equal(online[0], offline[pos]), (model.kind, end_row)
        # shifting the window by one bar equals the offline window of the next end
        a, b = int(positions[10]), int(positions[11])
        assert b == a + 1
        assert np.array_equal(model.predict_proba(_online_window(frame, b + L - 1))[0], offline[11])


# ---------------------------------------------------------------- artifact


def test_artifact_roundtrip_and_determinism(tmp_path: Path) -> None:
    y = np.array([-1, 0, 0, 1, 1, 1], dtype=np.int8)
    x = _features(200, 2)
    windows = windows_from_close(
        100.0 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 7e-4, (50, L)), axis=1))
    )
    cases: list[tuple[MajorityBaseline | StratifiedRandomBaseline | RuleBasedDirection, Array]] = [
        (MajorityBaseline().fit(x[:6], y), x),
        (StratifiedRandomBaseline(3).fit(x[:6], y), x),
        (RuleBasedDirection(), windows),
    ]
    for model, data in cases:
        assert isinstance(model, MajorityBaseline | StratifiedRandomBaseline | RuleBasedDirection)
        root = tmp_path / model.kind
        path = make_baseline_artifact(root, model, created_at=T0)
        manifest = verify_artifact(path)
        assert manifest.model_format == "baseline-json"
        assert manifest.task is Task.DIRECTION_STATE
        loaded = load_artifact(path)
        assert type(loaded.model) is type(model)
        assert np.array_equal(loaded.model.predict_proba(data), model.predict_proba(data))
        again = make_baseline_artifact(tmp_path / f"{model.kind}2", model, created_at=T0)
        assert again.name == path.name
        assert (again / "model.baseline.json").read_bytes() == (
            path / "model.baseline.json"
        ).read_bytes()
        (path / "model.baseline.json").write_bytes(b"{}")
        with pytest.raises(ArtifactError):
            load_artifact(path)


def test_artifact_requires_fitted_model(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="fitted"):
        make_baseline_artifact(tmp_path, MajorityBaseline(), created_at=T0)
