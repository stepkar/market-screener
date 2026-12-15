"""Fit the calibrator and the post-processing numbers on val, without reusing a single row.

Val has already been spent once: LightGBM chose its number of trees on it. So val is cut IN TIME
into three pieces that share no row and are separated by a purge and an embargo, and each decision
gets a piece of its own (the cut is calendar time, never random rows; neighbouring minutes are
nearly the same example):

* ``calib`` (the first ``calib_frac`` of val; the cut moves to the nearest UTC midnight if that is
  within 20 % of val): the calibrator, and only it.
* ``tune_a`` / ``tune_b`` (the two halves of the rest): the post-processing ``(k, tau_conf,
  n_confirm)``. The choice is cross-fitted: parameters picked on ``tune_a`` are scored on
  ``tune_b`` and vice versa, and those held-out numbers are the estimate that is reported.
  The returned parameters are picked on ``tune_a`` + ``tune_b`` together; their score on those
  rows is optimistic and is labelled so.

With ``method="prior_shift"`` the decision calibrator is the temperature map, and once the
post-processing is chosen, the map of the reported probabilities (``fit_output_map``) is fitted
on ``calib`` as well, on the smoothed distributions of the chosen ``k``; its log-loss on the tune
rows is reported as the held-out check.

Between two pieces, rows of the earlier piece whose label becomes known after the cut are purged
(``label_available_ts > cut``, the rule of ``data/splits.py``), and rows of the later piece within
the split embargo (64 minutes) after the cut are dropped. The test part is never read: only val
rows (by the split's ``val`` mask) are examples, and the earlier-minute neighbours that the
smoothing needs are looked up among rows no later than the last val example.

Objective (Arch. §8.1): maximise macro-F1 subject to a cap on false switches per 1000 bars
(``evaluation.direction_metrics.false_switches`` with ``tol = horizon``). The cap is
``max_false_ratio`` times the false-switch rate of the unprocessed predictions (``k=1``,
``tau_conf=0``, ``n_confirm=1``) on the same rows, or ``max_false_per_1000`` when given. If no
candidate meets the cap, the one with the fewest false switches wins and ``constraint_met`` is
``False``. Every candidate is scored on the same rows (those with all ``k_max`` positions).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd

from ms_trend.core.errors import DataValidationError, LeakageError
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.evaluation.direction_metrics import classification_report, false_switches
from ms_trend.models.calibration import (
    HEAD_METHODS,
    PriorShiftCalibrator,
    TemperatureCalibrator,
    fit_calibrator,
    fit_output_map,
    log_loss_of,
)
from ms_trend.models.direction_head import max_positions
from ms_trend.models.postprocess import Postprocessor, contiguous_groups, position_index

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt
    from pydantic import JsonValue

    from ms_trend.core.config import FeatureSetConfig
    from ms_trend.core.protocols import Model
    from ms_trend.data.splits import SplitResult
    from ms_trend.models.calibration import Calibrator
    from ms_trend.models.dataset import DirectionMatrix

DAY_MS: Final = 86_400_000
MIN_PART_ROWS: Final = 50
DEFAULT_KS: Final[tuple[int, ...]] = (1, 3, 5, 9, 13)
DEFAULT_TAUS: Final[tuple[float, ...]] = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8)
DEFAULT_CONFIRMS: Final[tuple[int, ...]] = (1, 2, 3, 5)
_TIE: Final = 1e-12
_MIDNIGHT_SLACK: Final = 0.2
"""Largest share of a span that a cut may move to land on a UTC midnight."""


@dataclass(frozen=True, eq=False)
class ValParts:
    """Matrix row positions of the three disjoint val pieces and the cuts between them (ms)."""

    calib: npt.NDArray[np.intp]
    tune_a: npt.NDArray[np.intp]
    tune_b: npt.NDArray[np.intp]
    calib_cut_ms: int
    fold_cut_ms: int


@dataclass(frozen=True, eq=False)
class HeadFit:
    """The fitted calibrator and post-processor and the JSON report of how they were chosen."""

    calibrator: Calibrator
    postprocessor: Postprocessor
    report: dict[str, JsonValue]


def _val_rows(matrix: DirectionMatrix, split: SplitResult) -> npt.NDArray[np.intp]:
    mask = np.asarray(split.parts["val"].mask, dtype=bool)
    if mask.shape != (len(matrix),):
        msg = f"the val mask must cover the {len(matrix)} rows of the matrix"
        raise DataValidationError(msg)
    rows = np.flatnonzero(mask)
    if rows.size == 0:
        msg = "the val part holds no examples"
        raise DataValidationError(msg)
    cut, ts = split.boundaries, matrix.timestamps[rows]
    available = matrix.available_ts[rows]
    if (
        (ts < cut.train_end_ms + split.embargo_ms).any()
        or (ts >= cut.val_end_ms).any()
        or (available > cut.val_end_ms - split.purge_margin_ms).any()
    ):
        msg = "rows under the val mask lie outside the calendar of the split (wrong row order?)"
        raise LeakageError(msg)
    return rows


def _before(
    rows: npt.NDArray[np.intp], matrix: DirectionMatrix, cut: int, margin: int
) -> npt.NDArray[np.intp]:
    """Rows of ``rows`` before ``cut`` whose labels are known by ``cut`` (``> cut`` is purged)."""
    keep = (matrix.timestamps[rows] < cut) & (matrix.available_ts[rows] <= cut - margin)
    return np.asarray(rows[keep], dtype=np.intp)


def _after(
    rows: npt.NDArray[np.intp], matrix: DirectionMatrix, cut: int, embargo: int
) -> npt.NDArray[np.intp]:
    """Rows of ``rows`` from ``cut + embargo`` on."""
    return np.asarray(rows[matrix.timestamps[rows] >= cut + embargo], dtype=np.intp)


def _snap(cut: int, lo: int, hi: int) -> int:
    """``cut`` snapped to a near UTC midnight inside ``(lo, hi)``, else floored to the minute."""
    midnight = round(cut / DAY_MS) * DAY_MS
    near = lo < midnight < hi and abs(midnight - cut) <= _MIDNIGHT_SLACK * (hi - lo)
    return midnight if near else cut // MINUTE_MS * MINUTE_MS


def _by_symbol_and_time(
    matrix: DirectionMatrix, rows: npt.NDArray[np.intp]
) -> npt.NDArray[np.intp]:
    """``rows`` ordered by (symbol, timestamp): the order every later step relies on.

    Switch and delay metrics read consecutive rows as consecutive minutes, so the order must not
    depend on how the caller laid out the matrix; a fixed order also makes every sum reproducible.
    """
    names = matrix.keys["symbol"].to_numpy()[rows].astype(str)
    codes, _ = pd.factorize(names, sort=True)
    order = np.lexsort((matrix.timestamps[rows], codes))
    return np.asarray(rows[order], dtype=np.intp)


def split_val(matrix: DirectionMatrix, split: SplitResult, *, calib_frac: float = 0.4) -> ValParts:
    """Cut the val part of ``split`` in time into ``calib``, ``tune_a`` and ``tune_b``."""
    if not 0.0 < calib_frac < 1.0:
        msg = "calib_frac must be in (0, 1)"
        raise DataValidationError(msg)
    rows = _by_symbol_and_time(matrix, _val_rows(matrix, split))
    ts = matrix.timestamps[rows]
    lo, hi = int(ts.min()), int(ts.max()) + MINUTE_MS
    cut = _snap(lo + int(calib_frac * (hi - lo)), lo, hi)
    margin, embargo = split.purge_margin_ms, split.embargo_ms
    calib = _before(rows, matrix, cut, margin)
    tune = _after(rows, matrix, cut, embargo)
    if tune.size == 0:
        msg = "no val rows are left for tuning after the calibration cut"
        raise DataValidationError(msg)
    tune_ts = matrix.timestamps[tune]
    low, high = int(tune_ts.min()), int(tune_ts.max()) + MINUTE_MS
    fold_cut = _snap(low + (high - low) // 2, low, high)
    tune_a = _before(tune, matrix, fold_cut, margin)
    tune_b = _after(tune, matrix, fold_cut, embargo)
    for name, part in (("calib", calib), ("tune_a", tune_a), ("tune_b", tune_b)):
        if part.size < MIN_PART_ROWS:
            msg = (
                f"the val piece {name!r} has {part.size} rows (< {MIN_PART_ROWS}); val is too short"
            )
            raise DataValidationError(msg)
    return ValParts(
        calib=calib, tune_a=tune_a, tune_b=tune_b, calib_cut_ms=cut, fold_cut_ms=fold_cut
    )


@dataclass(frozen=True)
class _Candidate:
    smoothing: str
    k: int
    tau: float
    n_confirm: int

    def processor(self) -> Postprocessor:
        return Postprocessor(self.smoothing, self.k, self.tau, self.n_confirm)

    def as_json(self) -> dict[str, JsonValue]:
        return self.processor().to_json()


def _candidates(
    ks: Sequence[int], taus: Sequence[float], confirms: Sequence[int], smoothing: str, k_cap: int
) -> list[_Candidate]:
    grid = [
        _Candidate(smoothing if k > 1 else "none", k, float(tau), n)
        for k, tau, n in itertools.product(
            sorted(set(ks)), sorted(set(taus)), sorted(set(confirms))
        )
        if k <= k_cap and n <= k
    ]
    raw = _Candidate("none", 1, 0.0, 1)
    if raw not in grid:
        grid.insert(0, raw)
    return grid


@dataclass(frozen=True)
class _Score:
    macro_f1: float
    false_per_1000: float
    n: int

    def as_json(self) -> dict[str, JsonValue]:
        return {"macro_f1": self.macro_f1, "false_per_1000": self.false_per_1000, "n": self.n}


def _score(
    y: npt.NDArray[np.int8],
    pred: npt.NDArray[np.int8],
    symbols: npt.NDArray[Any],
    ts: npt.NDArray[np.int64],
    horizon: int,
) -> _Score:
    if y.size == 0:
        msg = "cannot score an empty set of rows"
        raise DataValidationError(msg)
    groups = contiguous_groups(symbols, ts)
    report = classification_report(y, pred)
    false = false_switches(y, pred, tol=horizon, groups=groups)
    rate = false.false_per_1000_bars
    return _Score(float(report.macro_f1), 0.0 if rate is None else float(rate), int(y.size))


def _cap(raw: _Score, ratio: float, absolute: float | None) -> float:
    return absolute if absolute is not None else ratio * raw.false_per_1000


def _select(table: dict[_Candidate, _Score], cap: float) -> tuple[_Candidate, bool]:
    """Best candidate under the cap by macro-F1 (ties: fewer false switches, smaller k, n, tau)."""
    feasible = {c: s for c, s in table.items() if s.false_per_1000 <= cap + _TIE}
    if feasible:
        best = min(
            feasible,
            key=lambda c: (
                -round(feasible[c].macro_f1, 9),
                round(feasible[c].false_per_1000, 9),
                c.k,
                c.n_confirm,
                c.tau,
            ),
        )
        return best, True
    best = min(
        table,
        key=lambda c: (
            round(table[c].false_per_1000, 9),
            -round(table[c].macro_f1, 9),
            c.k,
            c.n_confirm,
            c.tau,
        ),
    )
    return best, False


def _need_rows(
    matrix: DirectionMatrix, rows: npt.NDArray[np.intp], k_max: int
) -> npt.NDArray[np.intp]:
    """Pool of matrix rows that can be neighbours of ``rows``: no later than the last of them."""
    ts = matrix.timestamps
    lo = int(ts[rows].min()) - (k_max - 1) * MINUTE_MS
    hi = int(ts[rows].max())
    return np.flatnonzero((ts >= lo) & (ts <= hi))


def _fit_output(  # noqa: PLR0913  # the pieces of one fit, all explicit
    matrix: DirectionMatrix,
    calib: npt.NDArray[np.intp],
    model: Model,
    *,
    decision: Calibrator,
    processor: Postprocessor,
    symbols: npt.NDArray[Any],
    tune_proba: npt.NDArray[np.float64],
    tune_labels: npt.NDArray[np.int8],
) -> tuple[PriorShiftCalibrator, dict[str, JsonValue]]:
    """``prior_shift`` calibrator: ``decision``'s temperature plus the output map fitted on
    the smoothed ``calib`` distributions of ``processor``; the report adds the log-loss of the
    smoothed ``tune_proba`` before and after the map."""
    rows = _by_symbol_and_time(matrix, calib)
    pool = _need_rows(matrix, rows, processor.k)
    index, complete = position_index(symbols[pool], matrix.timestamps[pool], processor.k)
    local = np.searchsorted(pool, rows)
    usable = complete[local]
    neighbours = index[local[usable]]
    needed = np.unique(neighbours)
    proba = np.zeros((pool.size, 3), dtype=np.float64)
    proba[needed] = decision.apply(
        np.asarray(
            model.predict_proba(np.ascontiguousarray(matrix.X[pool[needed]])), dtype=np.float64
        )
    )
    smoothed = processor.apply(proba[neighbours]).proba
    t_out, bias, report = fit_output_map(smoothed, matrix.labels[rows[usable]])
    temperature = decision.temperature if isinstance(decision, TemperatureCalibrator) else 1.0
    calibrator = PriorShiftCalibrator(temperature, t_out, bias)
    return calibrator, {
        **report.to_json(),
        "log_loss_tune_before": log_loss_of(tune_proba, tune_labels),
        "log_loss_tune_after": log_loss_of(calibrator.output(tune_proba), tune_labels),
    }


def fit_head(  # noqa: PLR0913, PLR0915  # explicit tuning knobs; one linear procedure
    matrix: DirectionMatrix,
    split: SplitResult,
    model: Model,
    config: FeatureSetConfig,
    *,
    horizon: int,
    method: str = "temperature",
    calib_frac: float = 0.4,
    ks: Sequence[int] = DEFAULT_KS,
    taus: Sequence[float] = DEFAULT_TAUS,
    n_confirms: Sequence[int] = DEFAULT_CONFIRMS,
    smoothing: str = "ema",
    max_false_ratio: float = 0.5,
    max_false_per_1000: float | None = None,
) -> HeadFit:
    """Fit the calibrator on ``calib`` and the post-processing on ``tune_a`` + ``tune_b`` of val.

    The scored rows are those that have all ``k_max`` positions, ``k_max`` being the largest ``k``
    of the grid; reports of different grids are comparable only for the same ``k_max``
    (``report['parts']['k_max']``). When ``constraint_met`` is ``False`` no candidate kept the
    false switches under the cap; the returned processor is then the one with the fewest, and the
    caller must treat it as a failure to meet the objective, not as a tuned result.
    """
    if horizon < 1 or max_false_ratio < 0.0 or (max_false_per_1000 or 0.0) < 0.0:
        msg = "horizon must be >= 1 and the false-switch caps >= 0"
        raise DataValidationError(msg)
    if method not in HEAD_METHODS:
        msg = f"unknown calibration method {method!r}; supported: {list(HEAD_METHODS)}"
        raise DataValidationError(msg)
    parts = split_val(matrix, split, calib_frac=calib_frac)
    calibrator, calib_report = fit_calibrator(
        model.predict_proba(matrix.X[parts.calib]),
        matrix.labels[parts.calib],
        "temperature" if method == "prior_shift" else method,
    )
    k_cap = max_positions(config)
    grid = _candidates(ks, taus, n_confirms, smoothing, k_cap)
    k_max = max(c.k for c in grid)
    tune = _by_symbol_and_time(matrix, np.concatenate([parts.tune_a, parts.tune_b]))
    pool = _need_rows(matrix, tune, k_max)
    symbols = np.asarray(matrix.keys["symbol"].astype(str).to_numpy())
    index, complete = position_index(symbols[pool], matrix.timestamps[pool], k_max)
    local = np.searchsorted(pool, tune)
    usable = complete[local]
    rows = tune[usable]
    in_a = np.isin(rows, parts.tune_a)
    if min(int(in_a.sum()), int((~in_a).sum())) < MIN_PART_ROWS:
        msg = f"each tuning fold needs {MIN_PART_ROWS} rows that have all {k_max} window positions"
        raise DataValidationError(msg)
    neighbours = index[local[usable]]
    needed = np.unique(neighbours)
    proba = np.zeros((pool.size, 3), dtype=np.float64)
    proba[needed] = calibrator.apply(
        np.asarray(
            model.predict_proba(np.ascontiguousarray(matrix.X[pool[needed]])), dtype=np.float64
        )
    )
    stacked = proba[neighbours]
    y = matrix.labels[rows]
    sym, stamps = symbols[rows], matrix.timestamps[rows]
    subsets = {"a": in_a, "b": ~in_a, "all": np.ones(rows.size, dtype=bool)}
    tables: dict[str, dict[_Candidate, _Score]] = {name: {} for name in subsets}
    for cand in grid:
        pred = cand.processor().apply(stacked[:, k_max - cand.k :]).labels
        for name, mask in subsets.items():
            tables[name][cand] = _score(y[mask], pred[mask], sym[mask], stamps[mask], horizon)
    raw = _Candidate("none", 1, 0.0, 1)
    caps = {name: _cap(tables[name][raw], max_false_ratio, max_false_per_1000) for name in subsets}
    folds: list[JsonValue] = []
    heldout: list[_Score] = []
    heldout_raw: list[_Score] = []
    for fit_on, eval_on in (("a", "b"), ("b", "a")):
        chosen, met = _select(tables[fit_on], caps[fit_on])
        held = tables[eval_on][chosen]
        heldout.append(held)
        heldout_raw.append(tables[eval_on][raw])
        folds.append(
            {
                "fit_on": f"tune_{fit_on}",
                "eval_on": f"tune_{eval_on}",
                "params": chosen.as_json(),
                "constraint_met_on_fit": met,
                "heldout": held.as_json(),
                "heldout_raw": tables[eval_on][raw].as_json(),
                "heldout_cap": caps[eval_on],
                "heldout_constraint_met": held.false_per_1000 <= caps[eval_on] + _TIE,
            }
        )
    final, met_final = _select(tables["all"], caps["all"])
    output_map: dict[str, JsonValue] | None = None
    if method == "prior_shift":
        calibrator, output_map = _fit_output(
            matrix,
            parts.calib,
            model,
            decision=calibrator,
            processor=final.processor(),
            symbols=symbols,
            tune_proba=final.processor().apply(stacked[:, k_max - final.k :]).proba,
            tune_labels=y,
        )
    tune_raw = np.asarray(model.predict_proba(matrix.X[tune]), dtype=np.float64)
    tune_cal = calibrator.apply(tune_raw)
    before_tune = log_loss_of(tune_raw, matrix.labels[tune])
    after_tune = log_loss_of(tune_cal, matrix.labels[tune])
    tune_note = (
        ""
        if after_tune <= before_tune
        else f"the calibrator fitted on calib makes the log-loss of the later tune part worse "
        f"({before_tune:.6f} -> {after_tune:.6f}); its gain on calib did not carry over"
    )
    report: dict[str, JsonValue] = {
        "parts": {
            "calib": {"n": int(parts.calib.size), "cut_ms": parts.calib_cut_ms},
            "tune_a": {"n": int(parts.tune_a.size), "cut_ms": parts.fold_cut_ms},
            "tune_b": {"n": int(parts.tune_b.size)},
            "rows_scored": int(rows.size),
            "k_max": k_max,
            "rule": "calibrator on calib only; post-processing on tune_a + tune_b; pieces are "
            "disjoint in time, purged by label_available_ts and separated by the split embargo",
        },
        "calibration": {
            **calib_report.to_json(),
            "log_loss_tune_before": before_tune,
            "log_loss_tune_after": after_tune,
            "improved_on_tune": after_tune < before_tune,
            "note_tune": tune_note,
            **({} if output_map is None else {"method": "prior_shift", "output_map": output_map}),
        },
        "postprocess": {
            "params": final.as_json(),
            "constraint_met": met_final,
            "false_cap_per_1000": caps["all"],
            "in_sample": tables["all"][final].as_json(),
            "in_sample_raw": tables["all"][raw].as_json(),
            "cross_fit": folds,
            "heldout_mean": {
                "macro_f1": float(np.mean([s.macro_f1 for s in heldout])),
                "false_per_1000": float(np.mean([s.false_per_1000 for s in heldout])),
                "raw_macro_f1": float(np.mean([s.macro_f1 for s in heldout_raw])),
                "raw_false_per_1000": float(np.mean([s.false_per_1000 for s in heldout_raw])),
            },
            "grid_size": len(grid),
            "horizon": horizon,
            "note": "in_sample is optimistic (the parameters were chosen on these rows). "
            "heldout_mean averages two different parameter sets, each scored on rows it was not "
            "chosen on; it is the honest estimate of the procedure, still somewhat optimistic "
            "because val also chose the number of trees",
        },
    }
    return HeadFit(calibrator=calibrator, postprocessor=final.processor(), report=report)
