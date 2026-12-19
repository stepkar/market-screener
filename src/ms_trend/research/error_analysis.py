"""Error analysis of the 1m direction model: ``ms-trend research error-analysis`` (plan S3.6).

Two sources, never mixed in one number:

* **test** is read from the saved ``evaluation.json`` of the journaled final run only (the
  ceiling of two journaled test accesses is spent; this module has no way to open the test part).
  Its numbers are copied into the analysis as they are.
* **val** is scored again by the active model: the same rows as ``evaluate`` (universe symbols, the
  rows that have all ``k`` window positions), the same five predictors. New cuts that the test
  report does not have (error types by regime, hour, distance to the nearest true state change)
  exist on val only. Val is the part the head was tuned on, so its numbers are optimistic.

``run_error_analysis`` writes the analysis JSON, the figures and the Markdown text; the figures and
the text are pure functions of the analysis dict (``error_figures``, ``error_text``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from ms_trend.core.errors import ConfigError, DataValidationError
from ms_trend.data.clean import read_clean
from ms_trend.data.derived_manifest import sha256_file
from ms_trend.evaluate import (
    _load_baselines,
    _resolve_model,
    _rule_predictions,
    _segment_context,
    macro_f1,
)
from ms_trend.evaluation.access_log import read_access_log
from ms_trend.evaluation.direction_metrics import reliability
from ms_trend.models.artifact import load_artifact
from ms_trend.models.baselines import RuleBasedDirection
from ms_trend.models.calibration import CLASS_CODES
from ms_trend.models.direction_head import DirectionHead
from ms_trend.models.postprocess import contiguous_groups
from ms_trend.runlog import canonical_text
from ms_trend.workflow import DataPaths, load_matrix, load_task, prepare, restrict

if TYPE_CHECKING:
    import numpy.typing as npt


ANALYSIS_VERSION: Final = 1
PREDICTORS: Final = ("majority", "stratified", "rule_based", "model_raw", "model")
CONFUSION_PREDICTORS: Final = ("rule_based", "model_raw", "model")
_MS_PER_HOUR: Final = 3_600_000
_REGIME_ORDER: Final = ("low", "mid", "high", "unknown")
_NEAR_EDGES: Final = (2, 7)
_NONE_DISTANCE: Final = np.iinfo(np.int64).max
FAR_KEY: Final = "far"
NO_CHANGE_KEY: Final = "no change in run"
RD_VARIANTS: Final = ("rd_lag_1", "rd_lag_2", "rd_lag_5", "no_rd", "no_rd_time")


@dataclass(frozen=True)
class ErrorAnalysisRequest:
    """Inputs of :func:`run_error_analysis`."""

    config: Path
    paths: DataPaths
    artifacts_dir: Path
    model: str
    evaluation_json: Path
    out_json: Path
    out_md: Path
    figures_dir: Path
    split_config: Path | None = None
    labeler_config: Path | None = None
    ablation_json: Path | None = None
    access_log: Path | None = None
    require_frozen: bool = True


@dataclass(frozen=True, eq=False)
class ValScores:
    """Row-aligned val predictions of the five predictors and the labels of every cut."""

    version: str
    horizon: int
    y: npt.NDArray[np.int8]
    ts: npt.NDArray[np.int64]
    groups: npt.NDArray[np.int64]
    predictions: dict[str, npt.NDArray[np.int8]]
    head_proba: npt.NDArray[np.float64]
    abstained: npt.NDArray[np.bool_]
    context: dict[str, npt.NDArray[Any]]
    rows_in_part: int
    symbols: int


# ------------------------------------------------------------------ pure metrics


def confusion(y: npt.NDArray[Any], pred: npt.NDArray[Any]) -> list[list[int]]:
    """3x3 counts, rows = true class, columns = predicted (order SELL_HOLD, NEUTRAL, BUY_HOLD)."""
    cells = (np.asarray(y, dtype=np.int64) + 1) * 3 + (np.asarray(pred, dtype=np.int64) + 1)
    return [[int(v) for v in row] for row in np.bincount(cells, minlength=9).reshape(3, 3)]


def _ratio(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def error_types(cm: list[list[int]]) -> dict[str, Any]:
    """Error types of a confusion matrix; ``event`` = BUY_HOLD or SELL_HOLD.

    ``hit`` / ``miss`` / ``wrong_sign`` are shares of the true event rows (they sum to 1);
    ``false_alarm`` is the share of true NEUTRAL rows predicted as an event. ``neutral_share`` is
    the part of all errors that confuses NEUTRAL with an event (miss + false alarm).
    """
    sell, neutral, buy = cm
    event_rows = sum(sell) + sum(buy)
    neutral_rows = sum(neutral)
    total = event_rows + neutral_rows
    miss = sell[1] + buy[1]
    false_alarm = neutral[0] + neutral[2]
    wrong = sell[2] + buy[0]
    hit = sell[0] + buy[2]
    errors = miss + false_alarm + wrong
    predicted_events = sell[0] + sell[2] + neutral[0] + neutral[2] + buy[0] + buy[2]
    return {
        "n": total,
        "event_rows": event_rows,
        "neutral_rows": neutral_rows,
        "prevalence": _ratio(event_rows, total),
        "predicted_event_share": _ratio(predicted_events, total),
        "hit": _ratio(hit, event_rows),
        "miss": _ratio(miss, event_rows),
        "wrong_sign": _ratio(wrong, event_rows),
        "false_alarm": _ratio(false_alarm, neutral_rows),
        "event_precision": _ratio(hit, predicted_events),
        "errors": errors,
        "error_rate": _ratio(errors, total),
        "neutral_share": _ratio(miss + false_alarm, errors),
        "wrong_sign_share": _ratio(wrong, errors),
    }


def boundary_distance(
    y: npt.NDArray[Any], groups: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Rows to the nearest true state change of the same contiguous run, and its side.

    A change sits between rows ``p - 1`` and ``p`` (``y[p] != y[p-1]`` inside one run). A row
    ``i >= p`` is ``i - p`` rows after it, a row ``i < p`` is ``p - 1 - i`` rows before it. Returns
    ``(distance, after)``: the smaller of the two distances (a tie counts as after) and whether
    the nearest change lies behind the row. A run without a change gets ``_NONE_DISTANCE``.
    """
    n = len(y)
    index = np.arange(n, dtype=np.int64)
    changes = np.flatnonzero((y[1:] != y[:-1]) & (groups[1:] == groups[:-1])) + 1
    after = np.full(n, _NONE_DISTANCE, dtype=np.int64)
    before = np.full(n, _NONE_DISTANCE, dtype=np.int64)
    if changes.size:
        at = np.searchsorted(changes, index, side="right")
        has_prev = at > 0
        prev = changes[np.maximum(at - 1, 0)]
        ok = has_prev & (groups[prev] == groups)
        after[ok] = (index - prev)[ok]
        has_next = at < changes.size
        nxt = changes[np.minimum(at, changes.size - 1)]
        ok = has_next & (groups[nxt] == groups)
        before[ok] = (nxt - 1 - index)[ok]
    return np.minimum(after, before), after <= before


def _edges(horizon: int) -> list[int]:
    return sorted({e for e in _NEAR_EDGES if e < horizon} | {horizon})


def _bucket_names(edges: list[int]) -> list[str]:
    starts = [0, *[e + 1 for e in edges[:-1]]]
    return [f"{lo}-{hi}" for lo, hi in zip(starts, edges, strict=True)]


def boundary_order(horizon: int) -> list[str]:
    """Display order of the boundary cut keys."""
    names = _bucket_names(_edges(horizon))
    return [
        *[f"{side} {name}" for side in ("after", "before") for name in names],
        FAR_KEY,
        NO_CHANGE_KEY,
    ]


def boundary_keys(
    y: npt.NDArray[Any], groups: npt.NDArray[np.int64], horizon: int
) -> tuple[npt.NDArray[Any], list[str]]:
    """Per-row cut key (side and distance bucket) and the keys in display order."""
    distance, after = boundary_distance(y, groups)
    edges = _edges(horizon)
    names = _bucket_names(edges)
    keys = np.full(len(y), FAR_KEY, dtype=object)
    keys[distance == _NONE_DISTANCE] = NO_CHANGE_KEY
    near = distance <= horizon
    bucket = np.searchsorted(np.asarray(edges), distance, side="left")
    for side, mask in (("after", after), ("before", ~after)):
        for i, name in enumerate(names):
            keys[near & mask & (bucket == i)] = f"{side} {name}"
    return keys.astype(str), boundary_order(horizon)


def _ordered(present: set[str], preferred: tuple[str, ...] = ()) -> list[str]:
    first = [k for k in preferred if k in present]
    return first + sorted(present - set(first))


def segment_errors(
    y: npt.NDArray[Any],
    model: npt.NDArray[Any],
    rule: npt.NDArray[Any],
    keys: npt.NDArray[Any],
    order: list[str],
) -> list[dict[str, Any]]:
    """Per segment: rows, error types of the model, macro-F1 of the model and of rule-based.

    Every row falls into exactly one segment, so the row counts add up to ``len(y)``.
    """
    total = len(y)
    wrong_all = int(np.count_nonzero(y != model))
    rows: list[dict[str, Any]] = []
    for key in _ordered(set(keys.tolist()), tuple(order)):
        mask = keys == key
        n = int(mask.sum())
        types = error_types(confusion(y[mask], model[mask]))
        rows.append(
            {
                "key": key,
                "n": n,
                "share": n / total,
                "macro_f1": macro_f1(y[mask], model[mask]),
                "rule_macro_f1": macro_f1(y[mask], rule[mask]),
                "error_share": _ratio(types["errors"], wrong_all),
                **{
                    k: types[k]
                    for k in (
                        "prevalence",
                        "predicted_event_share",
                        "hit",
                        "miss",
                        "wrong_sign",
                        "false_alarm",
                        "error_rate",
                    )
                },
            }
        )
    return rows


# ------------------------------------------------------------------ val scoring


def score_val(request: ErrorAnalysisRequest) -> ValScores:
    """Score the model and its baselines on val (the rows of ``evaluate`` on val)."""
    task, split_cfg, labeler = load_task(
        request.config, split_config=request.split_config, labeler_config=request.labeler_config
    )
    artifact = load_artifact(_resolve_model(request.model, request.artifacts_dir))
    baseline_artifacts = _load_baselines(artifact, request.artifacts_dir)
    prepared = prepare(
        task, split_cfg, labeler, request.paths, require_frozen=request.require_frozen
    )
    head = DirectionHead.from_artifact(artifact, task.features)
    rows, cut = restrict(prepared, ("val",))
    matrix = load_matrix(prepared, rows)
    if (
        matrix.timestamps.size
        and int(matrix.timestamps.max()) >= prepared.split.boundaries.val_end_ms
    ):
        msg = "the rows loaded for the error analysis reach the test part"
        raise DataValidationError(msg)
    symbols_all = np.asarray(matrix.keys["symbol"].astype(str).to_numpy())
    pred = head.predict_matrix(matrix.X, symbols_all, matrix.timestamps)
    ev = pred.rows
    if ev.size == 0:
        msg = "no scorable rows in the val part"
        raise DataValidationError(msg)
    y = np.asarray(matrix.labels[ev], dtype=np.int8)
    symbols, ts = symbols_all[ev], matrix.timestamps[ev]
    frames = read_clean(
        request.paths.clean_dir,
        manifest=request.paths.clean_manifest,
        symbols=sorted(set(symbols.tolist())),
    )
    x_eval = np.ascontiguousarray(matrix.X[ev])
    classes = np.asarray(CLASS_CODES, dtype=np.int8)
    predictions: dict[str, npt.NDArray[np.int8]] = {}
    for name in ("majority", "stratified"):
        proba = np.asarray(baseline_artifacts[name].model.predict_proba(x_eval), dtype=np.float64)
        predictions[name] = classes[np.argmax(proba, axis=1)]
    rule = baseline_artifacts["rule_based"].model
    if not isinstance(rule, RuleBasedDirection):
        msg = "the rule_based baseline artifact does not hold a RuleBasedDirection"
        raise DataValidationError(msg)
    predictions["rule_based"] = _rule_predictions(rule, frames, symbols, ts)
    out = pred.output
    predictions["model_raw"] = classes[np.argmax(np.asarray(out.model_proba), axis=1)]
    predictions["model"] = np.asarray(out.labels, dtype=np.int8)
    context = _segment_context(
        frames,
        symbols,
        ts,
        train_end_ms=prepared.split.boundaries.train_end_ms,
        vol_window=labeler.vol_window,
    )
    context["hour"] = np.asarray([f"{h:02d}" for h in (ts // _MS_PER_HOUR) % 24], dtype=str)
    groups = contiguous_groups(symbols, ts)
    context["boundary"], _ = boundary_keys(y, groups, labeler.horizon)
    return ValScores(
        version=artifact.manifest.version,
        horizon=labeler.horizon,
        y=y,
        ts=ts,
        groups=groups,
        predictions=predictions,
        head_proba=np.asarray(out.reported()[0], dtype=np.float64),
        abstained=np.asarray(out.abstained, dtype=bool),
        context=context,
        rows_in_part=int(cut.parts["val"].mask.sum()),
        symbols=len(set(symbols.tolist())),
    )


# ------------------------------------------------------------------ analysis


_CLASS_NAMES: Final = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}


def analyse_val(val: ValScores) -> dict[str, Any]:
    """Tables of the val part: predictors, error types, every cut, reliability."""
    y, model, rule = val.y, val.predictions["model"], val.predictions["rule_based"]
    n = len(y)
    cuts = {
        "day": (val.context["day"], []),
        "sigma": (val.context["sigma"], list(_REGIME_ORDER)),
        "liquidity": (val.context["liquidity"], list(_REGIME_ORDER)),
        "hour": (val.context["hour"], []),
        "boundary": (val.context["boundary"], boundary_order(val.horizon)),
    }
    tables = {
        name: segment_errors(y, model, rule, keys, order) for name, (keys, order) in cuts.items()
    }
    sums = {name: int(sum(r["n"] for r in rows)) for name, rows in tables.items()}
    if any(total != n for total in sums.values()):
        msg = f"val cuts do not add up to the {n} scored rows: {sums}"
        raise DataValidationError(msg)
    confusions = {name: confusion(y, val.predictions[name]) for name in CONFUSION_PREDICTORS}
    rel = reliability(y, val.head_proba).to_dict()
    return {
        "rows_scored": n,
        "rows_in_part": val.rows_in_part,
        "symbols": val.symbols,
        "first_ts_ms": int(val.ts.min()),
        "last_ts_ms": int(val.ts.max()),
        "class_counts": {
            _CLASS_NAMES[c]: int(np.count_nonzero(y == c)) for c in sorted(_CLASS_NAMES)
        },
        "macro_f1": {name: macro_f1(y, val.predictions[name]) for name in PREDICTORS},
        "confusion": confusions,
        "error_types": {name: error_types(cm) for name, cm in confusions.items()},
        "abstention_share": float(np.count_nonzero(val.abstained)) / n,
        "reliability": rel,
        "tables": tables,
        "cut_row_sums": sums,
    }


def _segments(period: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"key": s["label"], "n": int(s["size"]), "macro_f1": s["value"]} for s in period["segments"]
    ]


def read_test_report(path: Path, model_version: str) -> dict[str, Any]:
    """The numbers of the journaled final run, copied from its ``evaluation.json``."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not doc.get("final") or doc.get("part") != "test":
        msg = f"{path} is not the report of the final test evaluation"
        raise DataValidationError(msg)
    if doc["model"]["version"] != model_version:
        msg = (
            f"{path} scores model {doc['model']['version']}, "
            f"the error analysis was asked for {model_version}"
        )
        raise DataValidationError(msg)
    models = doc["models"]
    comparison = {row["name"]: row for row in doc["comparison"]}
    confusions = {
        name: [[int(v) for v in row] for row in models[name]["classification"]["confusion"]]
        for name in CONFUSION_PREDICTORS
    }
    periods = {
        level: {name: _segments(rep) for name, rep in doc["periods"][level].items()}
        for level in ("day", "sigma", "liquidity")
    }
    outside = doc.get("outside_universe")
    return {
        "source": {
            "path": path.as_posix(),
            "sha256": sha256_file(path),
            "run_id": doc["run_id"],
            "model_version": doc["model"]["version"],
            "generated_at": doc["generated_at"],
            "first_ts_ms": doc["data"]["first_ts_ms"],
            "last_ts_ms": doc["data"]["last_ts_ms"],
            "rows_scored": doc["data"]["rows_scored"],
            "rows_in_part": doc["data"]["rows_in_part"],
            "symbols": doc["data"]["symbols"],
            "class_counts": doc["data"]["class_counts"],
        },
        "comparison": {
            name: {
                k: row[k]
                for k in (
                    "macro_f1",
                    "ci_low",
                    "ci_high",
                    "false_per_1000",
                    "switches_per_1000",
                    "delay_median",
                    "missed_share",
                    "abstention_share",
                )
            }
            for name, row in comparison.items()
        },
        "confusion": confusions,
        "error_types": {name: error_types(cm) for name, cm in confusions.items()},
        "periods": periods,
        "reliability": models["model"]["reliability"],
        "significance": {
            key: {k: doc["significance"][key][k] for k in ("point", "low", "high", "verdict")}
            for key in ("model_minus_rule_based", "model_minus_majority", "model_minus_model_raw")
        },
        "outside_universe": (
            None
            if not isinstance(outside, dict)
            else {
                "symbols": outside["symbols"],
                "rows": outside["rows"],
                "scores": outside["scores"],
                "model_minus_rule_based": outside["model_minus_rule_based"],
            }
        ),
        "false_switch_share": {
            name: models[name]["false_switches"]["false_share"] for name in CONFUSION_PREDICTORS
        },
    }


def read_ablation(path: Path | None) -> dict[str, Any] | None:
    """Ablation rows (val) with the share of the reference gain over rule-based each one keeps."""
    if path is None or not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = doc["rows"]
    reference = next((r for r in rows if r["name"] == doc.get("reference")), None)
    gain = None if reference is None else reference["minus_rule_based"]
    out = []
    for row in rows:
        kept = None if not gain or gain <= 0 else row["minus_rule_based"] / gain
        out.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "name",
                        "note",
                        "macro_f1",
                        "ci_low",
                        "ci_high",
                        "delta_vs_reference",
                        "minus_rule_based",
                        "minus_rule_based_low",
                        "minus_rule_based_high",
                        "n_features",
                    )
                },
                "kept": kept,
            }
        )
    return {
        "reference": doc.get("reference"),
        "sha256": sha256_file(path),
        "generated_at": doc.get("generated_at"),
        "rows": out,
    }


def build_analysis(
    val: ValScores,
    test: dict[str, Any],
    ablation: dict[str, Any] | None,
    *,
    journal_entries: int | None,
    journal_models: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The whole analysis; the journal numbers are those of the test accesses (None: no log)."""
    return {
        "analysis_version": ANALYSIS_VERSION,
        "model": val.version,
        "horizon": val.horizon,
        "journal_entries": journal_entries,
        "journal_models": sorted(set(journal_models)),
        "test": test,
        "val": analyse_val(val),
        "ablation": ablation,
    }


# ------------------------------------------------------------------ orchestration


def default_evaluation_json(runs_dir: Path) -> Path:
    """The newest ``runs/evaluate-final-*/evaluation.json`` (run ids sort by their UTC stamp)."""
    found = sorted(runs_dir.glob("evaluate-final-*/evaluation.json"))
    if not found:
        msg = f"no final evaluation under {runs_dir}: run `ms-trend evaluate --final` first"
        raise ConfigError(msg)
    return found[-1]


def run_error_analysis(request: ErrorAnalysisRequest) -> dict[str, Any]:
    """Write ``out_json``, the figures and ``out_md``; return the analysis dict."""
    from ms_trend.research.error_figures import write_figures  # noqa: PLC0415
    from ms_trend.research.error_text import render_error_analysis  # noqa: PLC0415

    val = score_val(request)
    test = read_test_report(request.evaluation_json, val.version)
    entries: int | None = None
    models: tuple[str, ...] = ()
    if request.access_log is not None and request.access_log.is_file():
        journal = read_access_log(request.access_log)
        entries, models = len(journal), tuple(str(e["model"]) for e in journal)
    analysis = build_analysis(
        val,
        test,
        read_ablation(request.ablation_json),
        journal_entries=entries,
        journal_models=models,
    )
    figures = write_figures(analysis, request.figures_dir)
    analysis["figure_links"] = {
        name: Path(os.path.relpath(path, request.out_md.parent)).as_posix()
        for name, path in figures.items()
    }
    request.out_json.parent.mkdir(parents=True, exist_ok=True)
    request.out_json.write_text(canonical_text(analysis), encoding="utf-8", newline="\n")
    request.out_md.parent.mkdir(parents=True, exist_ok=True)
    request.out_md.write_text(render_error_analysis(analysis), encoding="utf-8", newline="\n")
    return analysis


__all__ = [
    "ErrorAnalysisRequest",
    "ValScores",
    "analyse_val",
    "boundary_distance",
    "boundary_keys",
    "boundary_order",
    "build_analysis",
    "confusion",
    "default_evaluation_json",
    "error_types",
    "read_ablation",
    "read_test_report",
    "run_error_analysis",
    "score_val",
    "segment_errors",
]
