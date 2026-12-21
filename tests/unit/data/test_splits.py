"""Календарный сплит, purge, embargo и walk-forward фолды."""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.config import DirectionStateLabelerConfig, SplitConfig
from ms_trend.core.errors import ConfigError, DataValidationError, LeakageError
from ms_trend.data.sampling import MINUTE_MS, build_sample_index
from ms_trend.data.splits import (
    Selection,
    SplitError,
    SplitResult,
    build_examples,
    build_split,
    make_folds,
    resolve_boundaries,
    select_interval,
    to_ms,
    verify_split,
)
from ms_trend.labels.direction_state import build_direction_labels

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

Array = np.ndarray[Any, Any]
LAG = 13  # H + m разметчика по умолчанию: label_available_ts = ts + 13 минут
PURGE_BARS = 12  # H + m - 1
MIN = MINUTE_MS
TRAIN_END = dt.datetime(2026, 10, 16, tzinfo=dt.UTC)
VAL_END = dt.datetime(2026, 10, 22, tzinfo=dt.UTC)


def utc(day: int, hour: int = 0, minute: int = 0) -> int:
    return to_ms(dt.datetime(2026, 10, day, hour, minute, tzinfo=dt.UTC))


def frame_of(series: Mapping[str, Array], lag: int = LAG) -> pd.DataFrame:
    """Таблица примеров: ``series[symbol]`` — метки времени, label по циклу -1/0/1, ts + lag."""
    names = sorted(series)
    parts = [np.asarray(series[s], dtype=np.int64) for s in names]
    ts = np.concatenate(parts)
    codes = np.concatenate([np.full(p.size, i, dtype=np.int32) for i, p in enumerate(parts)])
    return pd.DataFrame(
        {
            "symbol": pd.Categorical.from_codes(codes, categories=pd.Index(names)),
            "timestamp": ts,
            "label": ((ts // MIN) % 3 - 1).astype(np.int8),
            "label_available_ts": ts + lag * MIN,
        }
    )


def v3_config(**kw: Any) -> SplitConfig:
    return SplitConfig(train_end=TRAIN_END, val_end=VAL_END, **kw)


def dense(start: int, end: int, step: int = 1) -> Array:
    return np.arange(start, end, step * MIN, dtype=np.int64)


def kept(frame: pd.DataFrame, selection: Selection, symbol: str | None = None) -> Array:
    mask = selection.mask
    if symbol is not None:
        mask = mask & (frame["symbol"] == symbol).to_numpy()
    return np.asarray(frame["timestamp"].to_numpy()[mask])


def october(days: list[int], step: int = 10) -> Array:
    return np.concatenate([dense(utc(d), utc(d + 1), step) for d in days])


V3_DAYS = [*range(1, 16), *range(17, 29)]  # 16.10 без данных; 22..28 — test


# ------------------------------------------------------------------ purge


def test_purge_boundary_is_strict_on_label_available_ts() -> None:
    end = utc(16)
    ts = np.array([end - LAG * MIN, end - LAG * MIN + 1], dtype=np.int64)  # намеренно +1 мс
    avail = ts + LAG * MIN
    assert avail.tolist() == [end, end + 1]
    sel = select_interval(ts, avail, start=None, end=end, embargo_ms=0)
    assert sel.mask.tolist() == [True, False]  # == end остаётся, end + 1 мс удаляется
    assert (sel.purged, sel.embargoed) == (1, 0)


def test_purge_uses_label_available_ts_not_timestamp() -> None:
    end = utc(16)
    ts = np.array([end - 14 * MIN, end - 13 * MIN, end - 12 * MIN, end - MIN], dtype=np.int64)
    sel = select_interval(ts, ts + LAG * MIN, start=None, end=end, embargo_ms=0)
    assert sel.mask.tolist() == [True, True, False, False]
    # все timestamp до `end`, поэтому режет только доступность; долгая метка отбрасывается,
    # даже если её timestamp далеко от границы
    far = np.array([end - 60 * MIN], dtype=np.int64)
    sel = select_interval(far, far + 61 * MIN, start=None, end=end, embargo_ms=0)
    assert not sel.mask.any()
    assert sel.purged == 1


def test_split_purges_exactly_the_labeler_purge_bars_before_each_boundary() -> None:
    cfg = DirectionStateLabelerConfig(kind="direction_state")
    assert cfg.purge_bars == PURGE_BARS == LAG - 1
    end = utc(16)
    series = np.concatenate([october([1, 17, 22, 23]), dense(end - 30 * MIN, end)])
    frame = frame_of({"A": series})
    result = build_split(frame, v3_config(), labeler_purge_bars=cfg.purge_bars)
    train = kept(frame, result.parts["train"])
    assert train.max() == end - LAG * MIN  # end-12 .. end-1 (12 баров) вычищены
    assert result.parts["train"].purged == PURGE_BARS
    assert (train + LAG * MIN <= end).all()


def test_purge_margin_from_split_config_adds_bars() -> None:
    ts = np.array([utc(16) - 14 * MIN], dtype=np.int64)
    frame = frame_of({"A": np.concatenate([ts, october([3, 17, 21, 23])])})
    base = build_split(frame, v3_config(), labeler_purge_bars=PURGE_BARS)
    assert ts[0] in kept(frame, base.parts["train"])
    wide = build_split(frame, v3_config(purge_bars=PURGE_BARS + 2), labeler_purge_bars=PURGE_BARS)
    assert ts[0] not in kept(frame, wide.parts["train"])
    assert wide.purge_bars == PURGE_BARS + 2
    with pytest.raises(ConfigError, match="below the labeler"):
        build_split(frame, v3_config(purge_bars=PURGE_BARS - 1), labeler_purge_bars=PURGE_BARS)


# ------------------------------------------------------------------ embargo


def test_embargo_is_calendar_bars_from_part_start_not_rows_of_a_symbol() -> None:
    start = utc(16)  # начало val
    full = dense(start, start + 200 * MIN)
    gapped = dense(start + 30 * MIN, start + 200 * MIN)  # первые 30 минут без строк
    frame = frame_of({"FULL": full, "GAP": gapped, "TRAIN": october([2]), "TEST": october([23])})
    result = build_split(frame, v3_config(embargo_bars=64), labeler_purge_bars=PURGE_BARS)
    val = result.parts["val"]
    for symbol in ("FULL", "GAP"):
        got = kept(frame, val, symbol)
        # первый оставленный бар — ровно start + 64 мин для обоих (эмбарго по числу строк дало бы
        # start + 30 + 64 для GAP)
        assert got.min() == start + 64 * MIN
    assert len(kept(frame, val, "GAP")) == (200 - 64) - 0
    assert val.embargoed == 64 + (64 - 30)


def test_embargo_applies_to_test_and_not_to_train() -> None:
    frame = frame_of({"A": october([1, 15, 21, 22])})
    result = build_split(frame, v3_config(embargo_bars=64), labeler_purge_bars=PURGE_BARS)
    test_ts = kept(frame, result.parts["test"])
    assert test_ts.min() == utc(22) + 70 * MIN  # сетка 10 мин: первая >= start + 64 мин
    assert kept(frame, result.parts["train"]).min() == utc(1)  # первая часть: без embargo
    assert result.parts["train"].embargoed == 0


def test_embargo_zero_keeps_the_first_bar() -> None:
    frame = frame_of({"A": october([1, 15, 17, 21, 22])})
    result = build_split(frame, v3_config(embargo_bars=0), labeler_purge_bars=PURGE_BARS)
    assert kept(frame, result.parts["test"]).min() == utc(22)


# ------------------------------------------------------------------ общие границы для всех символов


def test_boundaries_are_identical_for_symbols_with_different_data_starts() -> None:
    early = october([1, 2, 3, 15, 17, 18, 21, 22, 23])
    late = october([8, 9, 15, 17, 21, 23])  # стартует на неделю позже
    frame = frame_of({"EARLY": early, "LATE": late})
    result = build_split(frame, v3_config(), labeler_purge_bars=PURGE_BARS)
    cut = result.boundaries
    assert (cut.train_end_ms, cut.val_end_ms) == (utc(16), utc(22))
    for symbol in ("EARLY", "LATE"):
        t = kept(frame, result.parts["train"], symbol)
        v = kept(frame, result.parts["val"], symbol)
        x = kept(frame, result.parts["test"], symbol)
        assert t.max() < cut.train_end_ms <= v.min()
        assert v.max() < cut.val_end_ms <= x.min()
        assert v.min() >= cut.train_end_ms + 64 * MIN
        assert x.min() >= cut.val_end_ms + 64 * MIN


def test_fraction_boundaries_come_from_the_global_span_not_from_one_symbol() -> None:
    cfg = SplitConfig(train_frac=0.6, val_frac=0.15, test_frac=0.25)
    early = dense(utc(1), utc(11))
    late = dense(utc(6), utc(11))  # символ стартует с середины периода
    cut = resolve_boundaries(cfg, int(early.min()), int(early.max()))
    assert cut.mode == "fractions"
    assert (cut.train_end_ms, cut.val_end_ms) == (utc(7), utc(8, 12))
    frame = frame_of({"EARLY": early, "LATE": late})
    result = build_split(
        frame, cfg.model_copy(update={"n_folds": 2}), labeler_purge_bars=PURGE_BARS
    )
    assert result.boundaries == cut
    assert kept(frame, result.parts["train"], "LATE").min() == utc(6)
    assert kept(frame, result.parts["train"], "LATE").max() < utc(7)


def test_val_end_at_or_after_the_end_of_the_data_is_rejected() -> None:
    with pytest.raises(SplitError, match="test would be empty"):
        resolve_boundaries(v3_config(), utc(1), utc(22) - MIN)  # данные обрываются на val_end
    resolve_boundaries(v3_config(), utc(1), utc(22))  # один бар в test — допустимо


def test_resolve_boundaries_validation() -> None:
    with pytest.raises(SplitError, match="empty or unordered"):
        resolve_boundaries(v3_config(), utc(20), utc(25))  # train_end раньше данных
    fuzzy = SplitConfig.model_construct(
        train_end=dt.datetime(2026, 10, 16, 0, 0, 30, tzinfo=dt.UTC),
        val_end=VAL_END,
        train_frac=0.6,
        val_frac=0.15,
        test_frac=0.25,
        embargo_bars=64,
        n_folds=5,
        purge_bars=None,
        fold_scheme="expanding",
    )
    with pytest.raises(SplitError, match="whole minutes"):
        resolve_boundaries(fuzzy, utc(1), utc(25))
    with pytest.raises(SplitError, match="timezone-aware"):
        to_ms(dt.datetime(2026, 10, 1))  # намеренно без tzinfo


# ------------------------------------------------------------------ фолды


def test_folds_are_expanding_day_blocks_inside_train_plus_val() -> None:
    frame = frame_of({"A": october(V3_DAYS), "B": october(V3_DAYS[3:])})
    result = build_split(frame, v3_config(), labeler_purge_bars=PURGE_BARS)
    assert result.fold_unit == "day"
    assert [f.fold.val_start_ms for f in result.folds] == [
        utc(6),
        utc(9),
        utc(12),
        utc(15),
        utc(19),
    ]  # 20 дней с данными -> блоки по 3, первые 5 дней только в train
    assert [f.fold.val_end_ms for f in result.folds][-1] == utc(22)
    assert [f.fold.val_end_ms for f in result.folds][:-1] == [
        f.fold.val_start_ms for f in result.folds
    ][1:]
    ts = frame["timestamp"].to_numpy()
    for fs in result.folds:
        train, val = ts[fs.train.mask], ts[fs.val.mask]
        assert train.max() < fs.fold.val_start_ms <= val.min()
        assert val.max() < fs.fold.val_end_ms
        assert val.min() >= fs.fold.val_start_ms + 64 * MIN  # embargo на старте фолда
        assert not (fs.train.mask & fs.val.mask).any()
    sizes = [int(f.train.mask.sum()) for f in result.folds]
    assert sizes == sorted(sizes)
    assert len(set(sizes)) == len(sizes)  # расширяющееся окно


def test_folds_never_touch_test_by_example_or_by_label_available_ts() -> None:
    frame = frame_of({"A": october(V3_DAYS), "B": october([2, 3, 20, 21, 22, 23])})
    result = build_split(frame, v3_config(), labeler_purge_bars=PURGE_BARS)
    test = result.parts["test"].mask
    avail = frame["label_available_ts"].to_numpy()
    ts = frame["timestamp"].to_numpy()
    assert (ts[test] >= utc(22)).all()
    for fs in result.folds:
        used = fs.train.mask | fs.val.mask
        assert not (used & test).any()
        assert avail[used].max() <= utc(22)  # все метки фолда известны до начала test
        assert ts[used].max() < utc(22)
    last = result.folds[-1]
    assert avail[last.val.mask].max() <= utc(22) < ts[test].min()


def test_folds_fall_back_to_time_chunks_when_there_are_too_few_days() -> None:
    ts = dense(utc(1), utc(5), 10)
    folds, unit = make_folds(ts, n_folds=5, val_end_ms=utc(4, 12))
    assert unit == "time"
    assert len(folds) == 5
    chunk = (utc(4, 12) - utc(1)) // 6 // MIN * MIN
    assert [f.val_start_ms for f in folds] == [utc(1) + (k + 1) * chunk for k in range(5)]
    assert folds[-1].val_end_ms == utc(4, 12)
    with pytest.raises(SplitError, match="no examples before val_end"):
        make_folds(ts, n_folds=2, val_end_ms=utc(1))


def test_empty_parts_are_rejected() -> None:
    with pytest.raises(SplitError, match="no examples"):
        build_split(
            frame_of({"A": np.array([], dtype=np.int64)}), v3_config(), labeler_purge_bars=1
        )


# ------------------------------------------------------------------ самопроверка ловит утечки


def _result(frame: pd.DataFrame) -> SplitResult:
    return build_split(frame, v3_config(), labeler_purge_bars=PURGE_BARS)


def test_verify_split_rejects_a_train_label_that_reaches_into_val() -> None:
    frame = frame_of({"A": october(V3_DAYS)})
    result = _result(frame)
    verify_split(frame, result)  # честный сплит проходит
    leaky = frame.copy()
    leaky.loc[leaky["timestamp"] == utc(16) - 10 * MIN, "label_available_ts"] = utc(16) + 1
    train = result.parts["train"]
    forged = dataclasses.replace(
        result,
        parts={
            **result.parts,
            "train": Selection(
                train.mask | (leaky["timestamp"] == utc(16) - 10 * MIN).to_numpy(), 0, 0
            ),
        },
    )
    with pytest.raises(LeakageError, match="reaches past"):
        verify_split(leaky, forged)


def test_verify_split_rejects_embargo_and_fold_test_overlap() -> None:
    frame = frame_of({"A": october(list(range(1, 29)))})
    result = _result(frame)
    verify_split(frame, result)
    ts = frame["timestamp"].to_numpy()
    early_val = Selection(result.parts["val"].mask | (ts == utc(16) + 10 * MIN), 0, 0)
    with pytest.raises(LeakageError, match="embargo"):
        verify_split(frame, dataclasses.replace(result, parts={**result.parts, "val": early_val}))
    fold = result.folds[0]
    mixed = Selection(fold.val.mask | result.parts["test"].mask, 0, 0)
    bad = dataclasses.replace(fold, val=mixed)
    with pytest.raises(LeakageError):
        verify_split(frame, dataclasses.replace(result, folds=(bad, *result.folds[1:])))


# ------------------------------------------------------------------ примеры из сэмплера и меток


@pytest.fixture
def labelled(
    make_series: Callable[..., pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    cfg = DirectionStateLabelerConfig(kind="direction_state")
    clean = {s: make_series(seed=i, rows=500, symbol=s) for i, s in enumerate(["AAA", "BBB"])}
    clean["BBB"] = clean["BBB"].iloc[40:].reset_index(drop=True)  # BBB начинается позже
    return clean, {s: build_direction_labels(f, cfg) for s, f in clean.items()}


def test_examples_are_sampler_windows_with_defined_labels(
    labelled: tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]],
) -> None:
    clean, labels = labelled
    index = build_sample_index(clean)
    ex = build_examples(index, labels)
    frame = ex.frame
    assert ex.sampled == len(index) == 437 + 397
    # хвост без будущего (H=10 баров) не определён; прогрев сэмплер уже пропустил
    assert 0 < ex.label_undefined < ex.sampled
    assert len(frame) == ex.sampled - ex.label_undefined
    assert set(frame["label"].unique()) <= {-1, 0, 1}
    for symbol, windows in index.symbols.items():
        got = frame.loc[frame["symbol"] == symbol, "timestamp"].to_numpy()
        assert np.isin(got, windows.timestamps).all()
    avail = frame["label_available_ts"].to_numpy() - frame["timestamp"].to_numpy()
    assert (avail == LAG * MIN).all()


def test_examples_restricted_to_a_universe(
    labelled: tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]],
) -> None:
    clean, labels = labelled
    index = build_sample_index(clean)
    only = build_examples(index, labels, symbols=["BBB"])
    assert set(only.frame["symbol"].astype(str)) == {"BBB"}
    assert only.sampled == len(index.symbols["BBB"])
    with pytest.raises(DataValidationError, match="NOPE"):
        build_examples(index, labels, symbols=["AAA", "NOPE"])


def test_examples_require_labels_to_cover_the_sampler(
    labelled: tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]],
) -> None:
    clean, labels = labelled
    labels = {**labels, "AAA": labels["AAA"].iloc[:-5]}
    with pytest.raises(DataValidationError, match="do not cover"):
        build_examples(build_sample_index(clean), labels)
