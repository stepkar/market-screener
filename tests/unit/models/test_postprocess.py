"""Post-processing: hand-computed golden cases, statelessness, strictness, position lookup."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from ms_trend.core.errors import ArtifactError, DataValidationError
from ms_trend.models.postprocess import (
    REASON_LOW_CONFIDENCE,
    REASON_UNCONFIRMED,
    Postprocessor,
    contiguous_groups,
    position_index,
)

Array = np.ndarray[Any, Any]
MINUTE = 60_000
SELL, NEUTRAL, BUY = -1, 0, 1

# three positions, classes (SELL, NEUTRAL, BUY): the last is a clear BUY, the first two lean to it
P3 = np.array([[[0.2, 0.2, 0.6], [0.1, 0.3, 0.6], [0.1, 0.1, 0.8]]])


def test_mean_golden() -> None:
    out = Postprocessor("mean", 3, 0.0, 2).apply(P3)
    # running means: s1 = (0.1+0.2)/2 ... ; s2 = (0.2+0.1+0.1)/3, (0.2+0.3+0.1)/3, (0.6+0.6+0.8)/3
    assert out.proba[0] == pytest.approx([0.4 / 3, 0.2, 2.0 / 3])
    assert out.labels.tolist() == [BUY]
    assert out.confidence[0] == pytest.approx(2.0 / 3)
    assert out.raw_labels.tolist() == [BUY]
    assert not out.abstained[0]
    assert not out.unconfirmed[0]
    assert out.reasons() == [None]


def test_ema_golden() -> None:
    out = Postprocessor("ema", 3, 0.0, 2).apply(P3)
    # a = 2 / (3 + 1) = 0.5: s0 = p0, s1 = [0.15, 0.25, 0.6], s2 = [0.125, 0.175, 0.7]
    assert out.proba[0] == pytest.approx([0.125, 0.175, 0.7])
    assert out.labels.tolist() == [BUY]
    assert out.confidence[0] == pytest.approx(0.7)


def test_none_uses_the_last_position_only() -> None:
    out = Postprocessor("none", 3, 0.0, 1).apply(P3)
    assert out.proba[0] == pytest.approx([0.1, 0.1, 0.8])


def test_low_confidence_abstains_to_neutral_and_keeps_the_raw_class() -> None:
    out = Postprocessor("ema", 3, 0.75, 1).apply(P3)  # 0.7 < 0.75
    assert out.labels.tolist() == [NEUTRAL]
    assert out.raw_labels.tolist() == [BUY]
    assert out.abstained.tolist() == [True]
    assert out.unconfirmed.tolist() == [False]
    assert out.confidence[0] == pytest.approx(0.175)  # probability of the OUTPUT class
    assert out.reasons() == [REASON_LOW_CONFIDENCE]
    assert Postprocessor("ema", 3, 0.7, 1).apply(P3).labels.tolist() == [BUY]  # not strict below
    assert Postprocessor("ema", 3, 0.7000001, 1).apply(P3).labels.tolist() == [NEUTRAL]


def test_hysteresis_needs_the_class_at_each_of_the_last_n_positions() -> None:
    held_back = np.array([[[0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]]])
    one = Postprocessor("none", 3, 0.0, 1).apply(held_back)
    assert one.labels.tolist() == [BUY]
    two = Postprocessor("none", 3, 0.0, 2).apply(held_back)  # positions 1, 2: NEUTRAL, BUY
    assert two.labels.tolist() == [NEUTRAL]
    assert two.raw_labels.tolist() == [BUY]
    assert two.unconfirmed.tolist() == [True]
    assert two.abstained.tolist() == [False]
    assert two.reasons() == [REASON_UNCONFIRMED]
    steady = np.array([[[0.1, 0.2, 0.7], [0.1, 0.2, 0.7], [0.1, 0.2, 0.7]]])
    assert Postprocessor("none", 3, 0.0, 3).apply(steady).labels.tolist() == [BUY]
    flipped = np.array([[[0.7, 0.2, 0.1], [0.1, 0.2, 0.7], [0.1, 0.2, 0.7]]])
    assert Postprocessor("none", 3, 0.0, 3).apply(flipped).labels.tolist() == [NEUTRAL]
    assert Postprocessor("none", 3, 0.0, 2).apply(flipped).labels.tolist() == [BUY]


def test_sell_is_confirmed_like_buy_and_neutral_needs_no_confirmation() -> None:
    sell = np.array([[[0.6, 0.3, 0.1], [0.6, 0.3, 0.1], [0.6, 0.3, 0.1]]])
    assert Postprocessor("none", 3, 0.0, 3).apply(sell).labels.tolist() == [SELL]
    neutral_last = np.array([[[0.1, 0.2, 0.7], [0.1, 0.2, 0.7], [0.1, 0.8, 0.1]]])
    out = Postprocessor("none", 3, 0.0, 3).apply(neutral_last)
    assert out.labels.tolist() == [NEUTRAL]
    assert out.unconfirmed.tolist() == [False]


def test_a_tie_goes_to_the_lowest_class_code() -> None:
    tie = np.array([[[0.5, 0.0, 0.5]]])
    assert Postprocessor("none", 1, 0.0, 1).apply(tie).labels.tolist() == [SELL]


def test_k_one_is_the_raw_argmax() -> None:
    rng = np.random.default_rng(0)
    proba = rng.dirichlet([1, 1, 1], size=(400, 1))
    out = Postprocessor("none", 1, 0.0, 1).apply(proba)
    assert np.array_equal(out.labels, np.asarray([-1, 0, 1])[np.argmax(proba[:, 0], axis=1)])
    assert not out.abstained.any()
    assert not out.unconfirmed.any()


@pytest.mark.parametrize("smoothing", ["none", "mean", "ema"])
def test_the_output_does_not_depend_on_the_batch_or_the_history(smoothing: str) -> None:
    rng = np.random.default_rng(3)
    proba = rng.dirichlet([0.7, 0.7, 0.7], size=(300, 5))
    processor = Postprocessor(smoothing, 5, 0.5, 3)
    original = proba.copy()
    batch = processor.apply(proba)
    assert np.array_equal(proba, original)  # the input is not touched
    # earlier calls with other inputs must not matter
    processor.apply(rng.dirichlet([1, 1, 1], size=(7, 5)))
    for row in rng.permutation(300)[:60]:
        alone = processor.apply(proba[row : row + 1])
        assert alone.labels[0] == batch.labels[row]
        assert alone.raw_labels[0] == batch.raw_labels[row]
        assert alone.abstained[0] == batch.abstained[row]
        assert alone.unconfirmed[0] == batch.unconfirmed[row]
        assert np.array_equal(alone.proba[0], batch.proba[row])
        assert alone.confidence[0] == batch.confidence[row]
    shuffled = rng.permutation(300)
    again = Postprocessor(smoothing, 5, 0.5, 3).apply(proba[shuffled])
    assert np.array_equal(again.proba, batch.proba[shuffled])
    assert np.array_equal(again.labels, batch.labels[shuffled])
    readonly = proba.copy()
    readonly.flags.writeable = False
    assert np.array_equal(processor.apply(readonly).labels, batch.labels)


def test_the_output_is_a_valid_distribution_and_labels_are_codes() -> None:
    rng = np.random.default_rng(4)
    proba = rng.dirichlet([0.5, 0.5, 0.5], size=(500, 9))
    for smoothing in ("none", "mean", "ema"):
        out = Postprocessor(smoothing, 9, 0.6, 4).apply(proba)
        assert np.allclose(out.proba.sum(axis=1), 1.0, atol=1e-12)
        assert set(np.unique(out.labels).tolist()) <= {-1, 0, 1}
        assert ((out.confidence >= 0.0) & (out.confidence <= 1.0)).all()
        assert (out.labels[out.abstained] == NEUTRAL).all()
        assert (out.labels[out.unconfirmed] == NEUTRAL).all()
        assert not (out.abstained & out.unconfirmed).any()


def test_a_higher_threshold_abstains_at_least_as_often() -> None:
    rng = np.random.default_rng(5)
    proba = rng.dirichlet([1, 1, 1], size=(800, 5))
    shares = [
        Postprocessor("ema", 5, tau, 1).apply(proba).abstained.mean() for tau in (0, 0.4, 0.6, 0.8)
    ]
    assert shares[0] == 0.0
    assert shares == sorted(shares)
    assert shares[-1] > shares[1]


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 3)),
        np.zeros((4, 2, 3)),
        np.zeros((4, 5, 2)),
        np.full((4, 5, 3), np.nan),
        np.full((4, 5, 3), -0.5),
        np.zeros((4, 5, 3)),
    ],
)
def test_apply_refuses_malformed_input(bad: Array) -> None:
    with pytest.raises(DataValidationError):
        Postprocessor("ema", 5, 0.0, 1).apply(bad)


@pytest.mark.parametrize(
    ("smoothing", "k", "tau", "n_confirm"),
    [
        ("median", 3, 0.0, 1),
        ("ema", 0, 0.0, 1),
        ("ema", 18, 0.0, 1),
        ("ema", 3, 1.5, 1),
        ("ema", 3, -0.1, 1),
        ("ema", 3, 0.0, 0),
        ("ema", 3, 0.0, 4),
    ],
)
def test_invalid_parameters_are_refused(smoothing: str, k: int, tau: float, n_confirm: int) -> None:
    with pytest.raises(DataValidationError):
        Postprocessor(smoothing, k, tau, n_confirm)


def test_json_round_trip_and_the_strict_loader() -> None:
    processor = Postprocessor("ema", 7, 0.55, 3)
    text = json.dumps(processor.to_json(), sort_keys=True)
    assert Postprocessor.from_json(json.loads(text)) == processor
    assert Postprocessor.from_json(
        {"smoothing": "none", "k": 1, "tau_conf": 0, "n_confirm": 1}
    ) == (Postprocessor("none", 1, 0.0, 1))
    good = processor.to_json()
    for bad in (
        {**good, "extra": 1},
        {key: value for key, value in good.items() if key != "k"},
        {**good, "k": True},
        {**good, "k": 7.0},
        {**good, "k": "7"},
        {**good, "tau_conf": "0.5"},
        {**good, "tau_conf": True},
        {**good, "smoothing": None},
        {**good, "n_confirm": 9},
        [1, 2],
    ):
        with pytest.raises(ArtifactError):
            Postprocessor.from_json(bad)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- positions


def _table(spec: dict[str, list[int]]) -> tuple[Array, Array]:
    symbols, stamps = [], []
    for name, minutes in spec.items():
        symbols += [name] * len(minutes)
        stamps += [m * MINUTE for m in minutes]
    return np.asarray(symbols, dtype=object), np.asarray(stamps, dtype=np.int64)


def test_position_index_by_hand() -> None:
    # A has a gap before minute 6; B starts at minute 1 (A's minute 0 must not be B's neighbour)
    symbols, stamps = _table({"A": [0, 1, 2, 3, 5, 6], "B": [1, 2, 3]})
    index, complete = position_index(symbols, stamps, 3)
    assert index.tolist() == [
        [-1, -1, 0],  # A@0
        [-1, 0, 1],  # A@1
        [0, 1, 2],  # A@2
        [1, 2, 3],  # A@3
        [3, -1, 4],  # A@5: minutes 3, 4, 5; minute 4 is the gap
        [-1, 4, 5],  # A@6
        [-1, -1, 6],  # B@1
        [-1, 6, 7],  # B@2
        [6, 7, 8],  # B@3
    ]
    assert complete.tolist() == [False, False, True, True, False, False, False, False, True]


def test_position_index_places_each_position_by_minute() -> None:
    symbols, stamps = _table({"A": [10, 11, 12, 13, 14], "B": [10, 11, 12, 13, 14]})
    index, complete = position_index(symbols, stamps, 4)
    # columns: 3, 2, 1, 0 minutes back
    assert index[3].tolist() == [0, 1, 2, 3]
    assert index[9].tolist() == [6, 7, 8, 9]
    assert complete.tolist() == [False, False, False, True, True] * 2


def test_position_index_does_not_need_sorted_rows() -> None:
    symbols, stamps = _table({"A": [0, 1, 2, 3], "B": [0, 1, 2, 3]})
    order = np.random.default_rng(0).permutation(8)
    index, complete = position_index(symbols[order], stamps[order], 3)
    inverse = {int(source): position for position, source in enumerate(order)}
    base, base_complete = position_index(symbols, stamps, 3)
    for position, source in enumerate(order):
        expected = [-1 if v < 0 else inverse[int(v)] for v in base[source]]
        assert index[position].tolist() == expected
        assert complete[position] == base_complete[source]


def test_position_index_k_one_is_the_row_itself() -> None:
    symbols, stamps = _table({"A": [0, 5, 9]})
    index, complete = position_index(symbols, stamps, 1)
    assert index[:, 0].tolist() == [0, 1, 2]
    assert complete.all()


def test_position_index_refuses_duplicates_and_unaligned_times() -> None:
    symbols, stamps = _table({"A": [0, 1, 1]})
    with pytest.raises(DataValidationError, match="duplicate"):
        position_index(symbols, stamps, 2)
    with pytest.raises(DataValidationError, match="whole minutes"):
        position_index(np.asarray(["A"], dtype=object), np.asarray([1_000], dtype=np.int64), 2)
    with pytest.raises(DataValidationError, match="k must"):
        position_index(np.asarray(["A"], dtype=object), np.asarray([0], dtype=np.int64), 0)


def test_contiguous_groups_break_on_symbol_and_gap() -> None:
    symbols, stamps = _table({"A": [0, 1, 2, 4, 5], "B": [5, 6]})
    assert contiguous_groups(symbols, stamps).tolist() == [0, 0, 0, 1, 1, 2, 2]
    assert contiguous_groups(symbols[:0], stamps[:0]).tolist() == []


def test_warmup_rows_of_the_fixture_matrix_are_exactly_the_incomplete_ones(
    direction_matrix: Any,
) -> None:
    matrix, k = direction_matrix, 5
    symbols = matrix.keys["symbol"].astype(str).to_numpy()
    stamps = matrix.timestamps
    index, complete = position_index(symbols, stamps, k)
    known = {(s, int(t)) for s, t in zip(symbols, stamps, strict=True)}
    brute = np.array(
        [
            all((s, int(t) - back * MINUTE) in known for back in range(k))
            for s, t in zip(symbols, stamps, strict=True)
        ]
    )
    assert np.array_equal(complete, brute)
    assert 0 < (~complete).sum() < len(matrix) * 0.05  # a few rows per segment start, not many
    rows = np.flatnonzero(complete)
    for j in range(k):
        assert (stamps[index[rows, j]] == stamps[rows] - (k - 1 - j) * MINUTE).all()
        assert (symbols[index[rows, j]] == symbols[rows]).all()


def test_the_raw_end_of_window_distribution_is_kept() -> None:
    out = Postprocessor("ema", 3, 0.0, 1).apply(P3)
    assert out.last_proba[0] == pytest.approx([0.1, 0.1, 0.8])  # unsmoothed end position
    assert out.proba[0] != pytest.approx(out.last_proba[0])
    assert out.model_proba is None  # filled by DirectionHead
