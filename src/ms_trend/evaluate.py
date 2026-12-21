"""Оценка модели направления на фоне бейзлайнов: ``ms-trend evaluate``.

Единый код оценивает модель и бейзлайны на ОДНИХ И ТЕХ ЖЕ строках выбранной части сплита:

* ``val`` (разработка): на этой части выполнялись ранняя остановка, калибровка и подбор порогов,
  поэтому оценки оптимистичны, о чём прямо говорится в отчёте;
* ``test`` (``--final``): читается только после проверки замороженного манифеста сплита
  (``evaluation.access_log.final_evaluation`` передаёт валидированный манифест и записывает
  факт обращения в журнал только при успешном завершении этой функции).

Оцениваются строки части, для которых доступны все ``k`` позиций окна (первые ``k - 1`` минут
каждого непрерывного сегмента не оцениваются одинаково для всех кандидатов). Бейзлайны majority и
stratified работают по матрице фич, а rule-based — по сырым окнам ``(64, 6)`` тех же строк. Модель
в отчёте фигурирует дважды: ``model_raw`` — argmax некалиброванных вероятностей (без сглаживания и
порогов), ``model`` — полная голова (калибровка, сглаживание, порог уверенности, подтверждение).

Артефакты запуска (``runs/<run_id>/``): ``evaluation.json``, ``evaluation.md``, ``model-card.md``.
Финальный прогон также пишет ``reports/evaluation.md``,
``reports/evaluation-direction_state-1m.md`` и ``reports/model-card.md``; рабочий прогон пишет их в
``reports/dev/``, чтобы не перезаписать финальный отчёт. При ошибке ничего на диск не записывается.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from ms_trend.core.config import config_hash, load_symbols_file
from ms_trend.core.errors import ConfigError, DataValidationError
from ms_trend.core.types import DS_COLUMNS, LOOKBACK_STEPS
from ms_trend.data.clean import read_clean
from ms_trend.data.derived_manifest import sha256_file
from ms_trend.data.sampling import build_sample_index
from ms_trend.data.splits import SplitError, build_split, prepare_examples
from ms_trend.evaluation.bootstrap import (
    PANEL_BLOCK_MINUTES,
    panel_bootstrap_ci,
    panel_paired_difference_ci,
)
from ms_trend.evaluation.direction_metrics import evaluate_direction
from ms_trend.evaluation.segments import (
    assign_vol_regime,
    by_segment,
    fit_vol_terciles,
    rolling_sigma,
)
from ms_trend.models.artifact import LoadedArtifact, load_artifact
from ms_trend.models.baselines import RdMomentumRule, RuleBasedDirection
from ms_trend.models.calibration import CLASS_CODES
from ms_trend.models.direction_head import DirectionHead
from ms_trend.models.postprocess import contiguous_groups
from ms_trend.models.registry import Registry
from ms_trend.reports import rd_reading, render_evaluation, render_model_card
from ms_trend.runlog import canonical_text, write_run
from ms_trend.workflow import DataPaths, Prepared, load_matrix, load_task, prepare, restrict

if TYPE_CHECKING:
    import numpy.typing as npt
    import pandas as pd

    from ms_trend.core.config import TaskConfig
    from ms_trend.data.split_manifest import SplitManifest
    from ms_trend.models.dataset import DirectionMatrix

Part = Literal["val", "test"]
REPORT_VERSION: Final = 1
_KEY: Final = "direction_state/1m"
_CLASS_NAMES: Final = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}
_CLOSE: Final = DS_COLUMNS.index("close")
_VOLUME: Final = DS_COLUMNS.index("volume")
_WINDOW_CHUNK: Final = 50_000
_MS_PER_DAY: Final = 86_400_000
_MIN_SEGMENT_ROWS: Final = 200
_MIN_SYMBOL_ROWS: Final = 500
_BASELINES: Final = ("majority", "stratified", "rule_based")
_N_ABLATION_KEYS: Final = 1
_ECE_NOTE: Final = 0.05
"""Выше этого порога ECE в разделе ограничений выводится предупреждение по вероятностям."""
ABLATION_NAME: Final = "ablation.json"
_MS_PER_MINUTE: Final = 60_000
_RD_BOUNDARY_MS: Final = 4 * 3_600_000
"""rd_value сбрасывается в 00:00 UTC и скачет на остальных 4-часовых границах UTC."""
RD_BOUNDARY_SEGMENTS: Final = ("midnight", "other_4h", "inside")
PREDICTIONS_NAME: Final = "{part}_predictions.parquet"


@dataclass(frozen=True)
class CompareModel:
    """Дополнительная модель для оценки на строках основной (например, тот же бустинг без rd).

    ``config`` — её task-конфиг со своим набором фич; разметка, сплит и юниверс берутся из
    основного запуска, причём разметчик должен совпадать.
    """

    name: str
    model: str
    config: Path


@dataclass(frozen=True)
class EvaluateRequest:
    """Входные параметры для ``run_evaluation``."""

    config: Path
    paths: DataPaths
    artifacts_dir: Path
    runs_dir: Path
    reports_dir: Path
    model: str
    part: Part = "val"
    final: bool = False
    split_config: Path | None = None
    labeler_config: Path | None = None
    require_frozen: bool = False
    n_boot: int = 300
    seed: int = 20_261_210
    ablation: Path | None = None
    now: dt.datetime | None = None
    compare: tuple[CompareModel, ...] = ()


@dataclass(frozen=True, eq=False)
class EvaluationOutcome:
    """Результат запуска оценки: словарь отчёта и пути записанных файлов."""

    run_id: str
    run_dir: Path
    report: dict[str, Any]
    written: tuple[Path, ...]


# ------------------------------------------------------------------ вспомогательные функции


def macro_f1(y_true: npt.NDArray[Any], y_pred: npt.NDArray[Any]) -> float:
    """Macro-F1 по трём классам (класс без support и без предсказаний получает 0)."""
    cells = (np.asarray(y_true, dtype=np.int64) + 1) * 3 + (np.asarray(y_pred, dtype=np.int64) + 1)
    cm = np.bincount(cells, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2.0 * tp, denom, out=np.zeros(3), where=denom > 0)
    return float(f1.mean())


def _strip_delays(report: dict[str, Any]) -> dict[str, Any]:
    """Убрать списки задержек по каждому входу в тренд (сотни тысяч чисел) из словаря отчёта."""
    delay = report.get("delay")
    if isinstance(delay, dict):
        for entry in [*delay.get("per_class", {}).values(), delay.get("overall", {})]:
            if isinstance(entry, dict):
                entry.pop("delays", None)
    return report


def _resolve_model(model: str, artifacts_dir: Path) -> Path:
    candidate = Path(model)
    if candidate.is_dir():
        return candidate
    version = Registry(artifacts_dir).active(_KEY) if model == "active" else model
    if version is None:
        msg = f"no active {_KEY} model in {artifacts_dir}"
        raise ConfigError(msg)
    return artifacts_dir / "direction_state" / "1m" / version


def _load_baselines(artifact: LoadedArtifact, artifacts_dir: Path) -> dict[str, LoadedArtifact]:
    named = artifact.manifest.metrics_summary.get("baselines")
    if not isinstance(named, dict) or set(named) != set(_BASELINES):
        msg = (
            f"model {artifact.manifest.version} names no baselines in its metrics "
            f"({sorted(_BASELINES)} expected): it was not written by `ms-trend train`"
        )
        raise ConfigError(msg)
    return {
        name: load_artifact(artifacts_dir / "direction_state" / "1m" / str(named[name]))
        for name in _BASELINES
    }


def _runs(symbols: npt.NDArray[Any]) -> list[tuple[str, int, int]]:
    """Диапазоны ``(symbol, start, stop)`` непрерывных серий тикеров в отсортированном массиве."""
    change = np.flatnonzero(symbols[1:] != symbols[:-1]) + 1
    bounds = [0, *change.tolist(), len(symbols)]
    return [(str(symbols[a]), a, b) for a, b in itertools.pairwise(bounds)]


def _rule_predictions(
    model: RuleBasedDirection,
    frames: dict[str, pd.DataFrame],
    symbols: npt.NDArray[Any],
    ts: npt.NDArray[np.int64],
) -> npt.NDArray[np.int8]:
    """Классы rule-based модели на сырых окнах, заканчивающихся в каждой точке (symbol, ts)."""
    index = build_sample_index(frames, window=LOOKBACK_STEPS)
    out = np.zeros(len(ts), dtype=np.int8)
    for symbol, a, b in _runs(symbols):
        windows = index.symbols[symbol]
        pos = np.searchsorted(windows.timestamps, ts[a:b])
        if (pos >= len(windows.timestamps)).any() or (windows.timestamps[pos] != ts[a:b]).any():
            msg = f"{symbol}: evaluated timestamps are not all sampled windows of clean data"
            raise DataValidationError(msg)
        for start in range(0, b - a, _WINDOW_CHUNK):
            sel = pos[start : start + _WINDOW_CHUNK]
            out[a + start : a + start + len(sel)] = model.predict_class(windows.gather(sel))
    return out


def _rd_rule_predictions(
    rule: RdMomentumRule,
    frames: dict[str, pd.DataFrame],
    symbols: npt.NDArray[Any],
    ts: npt.NDArray[np.int64],
) -> npt.NDArray[np.int8]:
    """Классы ``RdMomentumRule`` на сырых окнах, заканчивающихся в каждой точке (symbol, ts)."""
    index = build_sample_index(frames, window=LOOKBACK_STEPS)
    out = np.zeros(len(ts), dtype=np.int8)
    for symbol, a, b in _runs(symbols):
        windows = index.symbols[symbol]
        pos = np.searchsorted(windows.timestamps, ts[a:b])
        if (pos >= len(windows.timestamps)).any() or (windows.timestamps[pos] != ts[a:b]).any():
            msg = f"{symbol}: evaluated timestamps are not all sampled windows of clean data"
            raise DataValidationError(msg)
        for start in range(0, b - a, _WINDOW_CHUNK):
            sel = pos[start : start + _WINDOW_CHUNK]
            stop = a + start + len(sel)
            out[a + start : stop] = rule.predict_class(windows.gather(sel), ts[a + start : stop])
    return out


# ------------------------------------------------------------------ контекст для сегментов


def _frame_ms(frame: pd.DataFrame) -> npt.NDArray[np.int64]:
    return np.asarray(
        frame["timestamp"].dt.as_unit("ms").astype("int64").to_numpy(), dtype=np.int64
    )


def _segment_context(
    frames: dict[str, pd.DataFrame],
    symbols: npt.NDArray[Any],
    ts: npt.NDArray[np.int64],
    *,
    train_end_ms: int,
    vol_window: int,
) -> dict[str, npt.NDArray[Any]]:
    """Метки сегментов по строкам: UTC-день, тикер, режим волатильности и ликвидность (по train).

    Волатильность — скользящее std последних ``vol_window`` лог-доходностей (каузально, внутри
    сегмента); тертили подгоняются на train-строках тех же тикеров. Ликвидность — средний оборот
    (``volume * close``) тикера по его train-строкам, разбитый на тертили по тикерам.
    """
    sigma_train: list[npt.NDArray[np.float64]] = []
    liquidity: dict[str, float] = {}
    sigma_rows: dict[str, tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]] = {}
    for symbol, frame in frames.items():
        stamps = _frame_ms(frame)
        close = frame["close"].to_numpy(dtype=np.float64)
        sigma = rolling_sigma(close, window=vol_window, groups=frame["segment_id"].to_numpy())
        sigma_rows[symbol] = (stamps, sigma)
        before = stamps < train_end_ms
        if before.any():
            sigma_train.append(sigma[before])
            traded = frame["volume"].to_numpy(dtype=np.float64)[before] * close[before]
            liquidity[symbol] = float(traded.mean())
    pooled = np.concatenate(sigma_train) if sigma_train else np.empty(0)
    vol_regime = np.full(len(ts), "unknown", dtype=object)
    liquidity_level = np.full(len(ts), "unknown", dtype=object)
    if np.isfinite(pooled).any():
        cut = fit_vol_terciles(pooled)
        for symbol, a, b in _runs(symbols):
            stamps, sigma = sigma_rows[symbol]
            at = np.searchsorted(stamps, ts[a:b])
            vol_regime[a:b] = assign_vol_regime(sigma[at], cut)
    if liquidity:
        values = np.array(list(liquidity.values()))
        level = assign_vol_regime(values, fit_vol_terciles(values))
        by_symbol = dict(zip(liquidity, level, strict=True))
        for symbol, a, b in _runs(symbols):
            liquidity_level[a:b] = by_symbol.get(symbol, "unknown")
    day = (ts // _MS_PER_DAY * _MS_PER_DAY).astype("datetime64[ms]").astype("datetime64[D]")
    return {
        "day": np.asarray(day.astype(str), dtype=str),
        "sigma": vol_regime.astype(str),
        "liquidity": liquidity_level.astype(str),
        "symbol": np.asarray(symbols, dtype=str),
    }


def rd_boundary_segment(
    ts: npt.NDArray[np.int64], *, window_length: int, rd_lag_bars: int
) -> npt.NDArray[np.str_]:
    """Для конца окна ``ts``: попадает ли в его rd-окно сброс в 00:00 UTC или другая 4ч граница?

    Фичи rd читают бары ``t - lag - (L - 1) .. t - lag`` (``L`` = ``window_length``, ``lag`` =
    ``rd_lag_bars``, время бара — время открытия). Граничный бар ``b`` (шаг rd ``b - 1 -> b``)
    попадает внутрь при ``first < b <= last``. Поскольку ``L`` меньше 4 часов, в интервал попадает
    не более одной границы. Возвращает ``midnight`` / ``other_4h`` / ``inside``.
    """
    last = np.asarray(ts, dtype=np.int64) - rd_lag_bars * _MS_PER_MINUTE
    first = last - (window_length - 1) * _MS_PER_MINUTE
    boundary = last // _RD_BOUNDARY_MS * _RD_BOUNDARY_MS
    crosses = boundary > first
    midnight = crosses & (boundary % _MS_PER_DAY == 0)
    return np.where(midnight, "midnight", np.where(crosses, "other_4h", "inside")).astype(str)


# ------------------------------------------------------------------ отчёт


def _verdict(diff: dict[str, Any], other: str) -> str:
    low, high = diff.get("low"), diff.get("high")
    if low is None or high is None:
        return f"vs {other}: undefined"
    if low > 0:
        return f"better than {other}"
    if high < 0:
        return f"worse than {other}"
    return f"not distinguishable from {other}"


def _comparison(
    reports: dict[str, dict[str, Any]], cis: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, rep in reports.items():
        cls, ci = rep["classification"], cis[name]
        rows.append(
            {
                "name": name,
                "macro_f1": cls["macro_f1"],
                "ci_low": ci["low"],
                "ci_high": ci["high"],
                "balanced_accuracy": cls["balanced_accuracy"],
                "mcc": cls["mcc"],
                "log_loss": cls["log_loss"],
                "false_per_1000": rep["false_switches"]["false_per_1000_bars"],
                "switches_per_1000": rep["switches"]["pred"]["per_1000_bars"],
                "delay_median": rep["delay"]["overall"]["median"],
                "missed_share": rep["delay"]["overall"]["missed_share"],
                "abstention_share": rep.get("abstention_share"),
            }
        )
    return rows


def _outside_universe(  # noqa: PLR0913  # явные входы одного прохода оценки
    request: EvaluateRequest,
    prepared: Prepared,
    head: DirectionHead,
    baselines: dict[str, LoadedArtifact],
    rule: RuleBasedDirection,
    *,
    n_boot: int,
) -> dict[str, Any] | None:
    """Инструменты clean-v1 вне юниверса, оценённые на той же части сплита.

    Их примеры получают тот же календарный сплит (даты, purge, embargo), что и юниверс; при
    обучении модель их не видела. Возвращает ``None``, если запуск не ограничен юниверсом.
    """
    paths = prepared.paths
    if paths.universe is None:
        return None
    universe = set(load_symbols_file(paths.universe))
    outside = sorted({p.stem for p in paths.clean_dir.glob("*.parquet")} - universe)
    report: dict[str, Any] = {"symbols": 0, "rows": 0}
    if not outside:
        return report
    examples = prepare_examples(
        paths.clean_dir,
        paths.labels_dir,
        clean_manifest=paths.clean_manifest,
        labels_manifest=paths.labels_manifest,
        symbols=outside,
    )
    split = build_split(
        examples.frame, prepared.split_config, labeler_purge_bars=prepared.labeler.purge_bars
    )
    other = dataclasses.replace(prepared, examples=examples, split=split, frozen=None)
    rows, _ = restrict(other, (request.part,))
    if rows.size == 0:
        return report
    matrix = load_matrix(other, rows)
    symbols_all = np.asarray(matrix.keys["symbol"].astype(str).to_numpy())
    pred = head.predict_matrix(matrix.X, symbols_all, matrix.timestamps)
    ev = pred.rows
    if ev.size == 0:
        return report
    y = matrix.labels[ev]
    symbols, ts = symbols_all[ev], matrix.timestamps[ev]
    frames = read_clean(
        paths.clean_dir, manifest=paths.clean_manifest, symbols=sorted(set(symbols.tolist()))
    )
    classes = np.asarray(CLASS_CODES, dtype=np.int8)
    majority = baselines["majority"].model.predict_proba(np.ascontiguousarray(matrix.X[ev]))
    labels = {
        "majority": classes[np.argmax(np.asarray(majority), axis=1)],
        "rule_based": _rule_predictions(rule, frames, symbols, ts),
        "model_raw": classes[np.argmax(np.asarray(pred.output.model_proba), axis=1)],
        "model": np.asarray(pred.output.labels, dtype=np.int8),
    }
    scores = {}
    for name, lab in labels.items():
        ci = panel_bootstrap_ci(
            macro_f1,
            [y, lab],
            timestamps_ms=ts,
            block_minutes=PANEL_BLOCK_MINUTES,
            n_boot=n_boot,
            seed=request.seed,
        ).to_dict()
        scores[name] = {"macro_f1": macro_f1(y, lab), "ci_low": ci["low"], "ci_high": ci["high"]}
    diff = panel_paired_difference_ci(
        macro_f1,
        y,
        labels["model"],
        labels["rule_based"],
        timestamps_ms=ts,
        block_minutes=PANEL_BLOCK_MINUTES,
        n_boot=n_boot,
        seed=request.seed,
    ).to_dict()
    diff["verdict"] = _verdict(diff, "rule_based")
    spread = by_segment(symbols, macro_f1, y, labels["model"], min_size=_MIN_SYMBOL_ROWS)
    return {
        "symbols": len(set(symbols.tolist())),
        "rows": int(ev.size),
        "class_counts": {
            _CLASS_NAMES[int(c)]: int(np.count_nonzero(y == c)) for c in sorted(_CLASS_NAMES)
        },
        "scores": scores,
        "model_minus_rule_based": diff,
        "symbol_spread": spread.to_dict(),
    }


def _compare_paths(paths: DataPaths, task: TaskConfig) -> DataPaths:
    """Пути основного запуска с манифестом фич под версию фич из ``task``."""
    manifest = None
    if paths.features_manifest is not None:
        manifest = paths.features_manifest.with_name(f"features-1m-{task.features.version}.json")
        if not manifest.is_file():
            msg = f"no feature manifest {manifest} for the compared feature set"
            raise ConfigError(msg)
    return dataclasses.replace(paths, features_manifest=manifest)


def _ci(
    request: EvaluateRequest,
    y: npt.NDArray[Any],
    labels: npt.NDArray[Any],
    ts: npt.NDArray[np.int64],
) -> dict[str, Any]:
    return panel_bootstrap_ci(
        macro_f1,
        [y, labels],
        timestamps_ms=ts,
        block_minutes=PANEL_BLOCK_MINUTES,
        n_boot=request.n_boot,
        seed=request.seed,
    ).to_dict()


def _compare_models(  # noqa: PLR0913, PLR0917  # явные входы одного прохода оценки
    request: EvaluateRequest,
    prepared: Prepared,
    matrix: DirectionMatrix,
    rows: npt.NDArray[np.intp],
    ev: npt.NDArray[np.intp],
    model_labels: npt.NDArray[np.int8],
    boundary: npt.NDArray[np.str_],
    *,
    frozen: SplitManifest | None,
) -> tuple[list[dict[str, Any]], dict[str, npt.NDArray[Any]]]:
    """Оценить каждую модель из ``request.compare`` на строках, общих с основной моделью.

    Примеры (разметка, сплит, юниверс) те же, что у основной модели; отличаются только фичи и сама
    модель. Возвращает записи отчёта и, для каждого имени, предсказания на оценённых строках
    основной модели (-128 там, где модель ничего не предсказала). Парная разность: основная минус
    сравниваемая модель.
    """
    entries: list[dict[str, Any]] = []
    labels_on_ev: dict[str, npt.NDArray[Any]] = {}
    symbols_all = np.asarray(matrix.keys["symbol"].astype(str).to_numpy())
    for item in request.compare:
        task, _, labeler = load_task(
            item.config,
            split_config=request.split_config,
            labeler_config=request.labeler_config,
        )
        if config_hash(labeler) != config_hash(prepared.labeler):
            msg = f"compared model {item.name}: its labeler differs from the main run's"
            raise ConfigError(msg)
        artifact = load_artifact(_resolve_model(item.model, request.artifacts_dir))
        if request.final:
            if frozen is None:
                msg = "the final evaluation needs the validated split manifest"
                raise SplitError(msg)
            _check_final(artifact, frozen)
        other = dataclasses.replace(prepared, task=task, paths=_compare_paths(prepared.paths, task))
        other_matrix = load_matrix(other, rows)
        if not (
            np.array_equal(other_matrix.timestamps, matrix.timestamps)
            and np.array_equal(other_matrix.labels, matrix.labels)
        ):
            msg = f"compared model {item.name}: its rows differ from the main run's"
            raise DataValidationError(msg)
        head = DirectionHead.from_artifact(artifact, task.features)
        pred = head.predict_matrix(other_matrix.X, symbols_all, other_matrix.timestamps)
        common, at_main, at_other = np.intersect1d(
            ev, pred.rows, assume_unique=True, return_indices=True
        )
        if common.size == 0:
            msg = f"compared model {item.name}: no rows scored by both models"
            raise DataValidationError(msg)
        theirs = np.asarray(pred.output.labels, dtype=np.int8)
        on_ev = np.full(ev.size, -128, dtype=np.int16)
        on_ev[at_main] = theirs[at_other]
        labels_on_ev[item.name] = on_ev
        y = matrix.labels[common]
        sym, ts = symbols_all[common], matrix.timestamps[common]
        ours, cmp = model_labels[at_main], theirs[at_other]
        report = _strip_delays(
            evaluate_direction(
                y,
                cmp,
                proba=np.asarray(pred.output.reported()[0], dtype=np.float64)[at_other],
                abstained=np.asarray(pred.output.abstained, dtype=bool)[at_other],
                groups=contiguous_groups(sym, ts),
                horizon=prepared.labeler.horizon,
            ).to_dict()
        )

        diff = panel_paired_difference_ci(
            macro_f1,
            y,
            ours,
            cmp,
            timestamps_ms=ts,
            block_minutes=PANEL_BLOCK_MINUTES,
            n_boot=request.n_boot,
            seed=request.seed,
        ).to_dict()
        diff["verdict"] = _verdict(diff, item.name)
        seg = boundary[at_main]
        entries.append(
            {
                "name": item.name,
                "version": artifact.manifest.version,
                "config": str(item.config),
                "feature_schema_hash": artifact.manifest.feature_schema.hash,
                "feature_groups": list(task.features.groups),
                "rows": int(common.size),
                "macro_f1": macro_f1(y, cmp),
                "ci": _ci(request, y, cmp, ts),
                "model_macro_f1_same_rows": macro_f1(y, ours),
                "model_ci_same_rows": _ci(request, y, ours, ts),
                "model_minus_compared": diff,
                "classification": report["classification"],
                "false_per_1000": report["false_switches"]["false_per_1000_bars"],
                "rd_boundary": {
                    "model": by_segment(
                        seg, macro_f1, y, ours, min_size=_MIN_SEGMENT_ROWS
                    ).to_dict(),
                    item.name: by_segment(
                        seg, macro_f1, y, cmp, min_size=_MIN_SEGMENT_ROWS
                    ).to_dict(),
                },
            }
        )
    return entries, labels_on_ev


def _reading_notes(
    reports: dict[str, dict[str, Any]],
    *,
    rd_lag: int | None,
    calibration: str | None,
    significance: dict[str, Any] | None,
) -> list[str]:
    """Пояснения по чтению лага rd, калиброванных вероятностей и rule-based бейзлайна."""
    notes: list[str] = []
    if rd_lag:
        notes.append(
            f"This model reads rd_value {rd_lag} bars late (rd_lag_bars={rd_lag}): in the "
            "delivered CSV the steps of rd_value move with the minute returns of the next "
            "bars, as a centred smoother would (reports/data-audit.md, section 9), so the "
            "newest rd values carry the future. The ablation was run against the lag-0 model; "
            "its rd_lag rows are development numbers on val."
        )
    if calibration == "prior_shift":
        notes.append(
            "Labels and probabilities are separate outputs: the label is the post-processed "
            "decision tuned for macro-F1 on temperature-scaled scores; the reported "
            "probabilities and confidence are those scores shifted to the label shares "
            "(per-class bias and temperature fitted on the calibration piece of val). A BUY or "
            "SELL label can therefore come with a probability below that of NEUTRAL; compare "
            "it with the class share (about 15%), not with 0.5."
        )
    rule, strat = reports.get("rule_based"), reports.get("stratified")
    if rule is not None and strat is not None:
        rule_cls = rule["classification"]
        text = (
            "The rule-based baseline mirrors the label rule on the past H bars. At 1m the past "
            "trend says almost nothing about the next H bars (rule-based MCC "
            f"{rule_cls['mcc']:.3f}, macro-F1 {rule_cls['macro_f1']:.4f} against "
            f"{strat['classification']['macro_f1']:.4f} for stratified random), so it marks what "
            "price-only rules reach, not a strong competitor."
        )
        diff = (significance or {}).get("model_minus_rule_rd")
        rd_rep = reports.get("rule_rd")
        if diff is not None and rd_rep is not None:
            text += (
                " `rule_rd` reads rd_value transparently (rd move over H bars against "
                "k * sigma * sqrt(H) of its own steps, with the model's rd lag): macro-F1 "
                f"{rd_rep['classification']['macro_f1']:.4f}; model - rule_rd "
                f"{diff['point']:+.4f} [{diff['low']:+.4f}, {diff['high']:+.4f}] "
                f"({diff['verdict']})."
            )
        notes.append(text)
    return notes


def _limitations(  # noqa: PLR0913, PLR0917  # по одному факту на аргумент
    part: str,
    head_fit: dict[str, Any],
    n_incomplete: int,
    ablation: dict[str, Any] | None,
    reports: dict[str, dict[str, Any]],
    outside: dict[str, Any] | None,
    *,
    rd_lag: int | None = None,
    calibration: str | None = None,
    significance: dict[str, Any] | None = None,
) -> list[str]:
    notes = [
        "Only the 1m direction-state task is evaluated here; 5m-1D, turn detection and the "
        "decision layer are other parts.",
        f"{n_incomplete} rows of the part are not scored: they lack the full window of "
        "positions the post-processing reads (the first minutes of every contiguous run). "
        "All candidates are scored on the same remaining rows.",
        "Confidence intervals resample 60-minute calendar blocks of all instruments together; "
        "they cover sampling variability within the period, not a change of market regime.",
        "`label_available_ts` = timestamp + (H + m) minutes, the nominal close of the last bar "
        "that confirms a label: an assumption about when a label is known (it sets the purge), "
        "not a measured delivery time.",
    ]
    if rd_lag is not None:
        notes += [
            "rd_value of the archive is not the rd_value of the live API: the organisers compared "
            "2 snapshots of 32 windows (2048 minute keys) and rd differed in all 2048, while "
            "OHLCV differed only on the last candle of 23 windows (Dec 15, 2026). rd can be "
            "recomputed after the fact and has no final moment. Metrics computed on archive rd "
            "are therefore not proof of online quality; the same learner without rd (section 4, "
            "compared models) is the floor if the live rd carries no usable signal.",
            "rd_value v2 is announced by the organisers: it changes the input, hence the feature "
            "schema hash, and the model must be retrained on it.",
        ]
    if part == "val":
        notes.append(
            "DEVELOPMENT estimate: val was used for early stopping, calibration and "
            "thresholds, so these numbers are optimistic; the held-out figures are those of "
            "`evaluate --final` on test."
        )
    post = head_fit.get("postprocess", {}) if isinstance(head_fit, dict) else {}
    if post.get("constraint_met") is False:
        notes.append(
            "FAILURE: the false-switch constraint of the post-processing was NOT met on val; "
            "the processor with the fewest false switches was used instead."
        )
    rows = (ablation or {}).get("rows") or []
    if not rows:
        notes.append(
            "No ablation table was supplied: the effect of `rd_value` (lag 0/1/2/5, removal) and "
            "of the feature groups is not covered by this report."
        )
    else:
        notes.append(
            "rd_value (ablation on val, section 9): "
            + rd_reading(rows)
            + " The organisers define the actual availability moment of rd_value; if it comes "
            "later than the bar it belongs to, the honest figure is the ablation row of that lag."
        )
    notes += _reading_notes(
        reports, rd_lag=rd_lag, calibration=calibration, significance=significance
    )
    model = reports.get("model")
    if model is not None:
        ece = model["reliability"]["ece"]
        if ece > _ECE_NOTE and calibration == "prior_shift":
            notes.append(
                f"The reported probabilities still have an expected calibration error of "
                f"{ece:.3f} after the prior shift."
            )
        elif ece > _ECE_NOTE:
            notes.append(
                f"Probabilities are poorly calibrated (ECE {ece:.3f}): the class weights of "
                "training flatten the mean probabilities towards uniform, and temperature scaling "
                "cannot move them to the class shares. Classes and thresholds are what is "
                "evaluated; read the probabilities as scores, not frequencies."
            )
        missed = model["delay"]["overall"]["missed_share"]
        rule = reports.get("rule_based")
        if missed is not None and rule is not None:
            notes.append(
                f"The post-processing misses {100.0 * missed:.1f}% of the true BUY/SELL onsets "
                f"(rule-based {100.0 * rule['delay']['overall']['missed_share']:.1f}%): the price "
                f"of {model['false_switches']['false_per_1000_bars']:.1f} false switches per "
                "1000 bars instead of "
                f"{reports['model_raw']['false_switches']['false_per_1000_bars']:.1f} raw."
            )
    if outside is not None and outside.get("rows"):
        diff = outside["model_minus_rule_based"]
        notes.append(
            f"Instruments outside the universe ({outside['symbols']}, {outside['rows']} rows; "
            "short coverage or illiquid in train): model macro-F1 "
            f"{outside['scores']['model']['macro_f1']:.4f}, model - rule_based "
            f"{diff['point']:+.4f} [{diff['low']:+.4f}, {diff['high']:+.4f}] ({diff['verdict']})."
        )
    return notes


def _head_fit(manifest_metrics: dict[str, Any]) -> dict[str, Any]:
    fit = manifest_metrics.get("head_fit")
    return fit if isinstance(fit, dict) else {}


def _check_final(artifact: LoadedArtifact, manifest: SplitManifest) -> None:
    """Модель должна соответствовать замороженному сплиту: конец её val равен началу test."""
    periods = artifact.manifest.data.periods
    frozen = manifest.boundaries
    if periods.val is None or int(periods.val.end.timestamp() * 1000) != frozen.test_start.ms:
        msg = (
            f"model {artifact.manifest.version} was trained with another split than the frozen "
            "one (its val period does not end at the frozen test start)"
        )
        raise SplitError(msg)


def run_evaluation(  # noqa: PLR0915  # линейный пайплайн; секции вынесены в хелперы
    request: EvaluateRequest, *, frozen: SplitManifest | None = None
) -> EvaluationOutcome:
    """Оценить модель и бейзлайны на ``request.part``; записать отчёты и журнал запуска."""
    if request.final != (request.part == "test"):
        msg = "the test part is evaluated by `--final` only, and `--final` evaluates test only"
        raise ConfigError(msg)
    task, split_cfg, labeler = load_task(
        request.config, split_config=request.split_config, labeler_config=request.labeler_config
    )
    artifact = load_artifact(_resolve_model(request.model, request.artifacts_dir))
    baseline_artifacts = _load_baselines(artifact, request.artifacts_dir)
    require = request.require_frozen or request.final
    prepared = prepare(task, split_cfg, labeler, request.paths, require_frozen=require)
    if request.final:
        if frozen is None:
            msg = "the final evaluation needs the validated split manifest"
            raise SplitError(msg)
        _check_final(artifact, frozen)
    head = DirectionHead.from_artifact(artifact, task.features)

    rows, cut = restrict(prepared, (request.part,))
    matrix: DirectionMatrix = load_matrix(prepared, rows)
    part_symbols = np.asarray(matrix.keys["symbol"].astype(str).to_numpy())
    part_ts = matrix.timestamps
    pred = head.predict_matrix(matrix.X, part_symbols, part_ts)
    ev = pred.rows
    if ev.size == 0:
        msg = f"no scorable rows in the {request.part} part"
        raise DataValidationError(msg)
    y = matrix.labels[ev]
    symbols, ts = part_symbols[ev], part_ts[ev]
    groups = contiguous_groups(symbols, ts)
    out = pred.output
    horizon = labeler.horizon

    frames = read_clean(
        request.paths.clean_dir,
        manifest=request.paths.clean_manifest,
        symbols=sorted(set(symbols.tolist())),
    )
    x_eval = np.ascontiguousarray(matrix.X[ev])
    classes = np.asarray(CLASS_CODES, dtype=np.int8)
    predictions: dict[str, tuple[npt.NDArray[np.int8], Any, Any]] = {}
    for name in ("majority", "stratified"):
        proba = np.asarray(baseline_artifacts[name].model.predict_proba(x_eval), dtype=np.float64)
        predictions[name] = (classes[np.argmax(proba, axis=1)], proba, None)
    rule = baseline_artifacts["rule_based"].model
    if not isinstance(rule, RuleBasedDirection):
        msg = "the rule_based baseline artifact does not hold a RuleBasedDirection"
        raise DataValidationError(msg)
    predictions["rule_based"] = (_rule_predictions(rule, frames, symbols, ts), None, None)
    rd_rule: RdMomentumRule | None = None
    if "rd_value" in task.features.groups:
        rd_rule = RdMomentumRule.from_labeler_config(labeler, lag=task.features.rd_lag_bars)
        predictions["rule_rd"] = (_rd_rule_predictions(rd_rule, frames, symbols, ts), None, None)
    model_proba = np.asarray(out.model_proba, dtype=np.float64)
    predictions["model_raw"] = (classes[np.argmax(model_proba, axis=1)], model_proba, None)
    predictions["model"] = (
        np.asarray(out.labels, dtype=np.int8),
        np.asarray(out.reported()[0], dtype=np.float64),
        np.asarray(out.abstained, dtype=bool),
    )

    reports: dict[str, dict[str, Any]] = {}
    for name, (labels, proba, abstained) in predictions.items():
        reports[name] = _strip_delays(
            evaluate_direction(
                y, labels, proba=proba, abstained=abstained, groups=groups, horizon=horizon
            ).to_dict()
        )

    cis = {
        name: panel_bootstrap_ci(
            macro_f1,
            [y, labels],
            timestamps_ms=ts,
            block_minutes=PANEL_BLOCK_MINUTES,
            n_boot=request.n_boot,
            seed=request.seed,
        ).to_dict()
        for name, (labels, _, _) in predictions.items()
    }
    model_labels = predictions["model"][0]
    significance: dict[str, Any] = {}
    for other in ("rule_based", "rule_rd", "majority", "stratified", "model_raw"):
        if other not in predictions:
            continue
        diff = panel_paired_difference_ci(
            macro_f1,
            y,
            model_labels,
            predictions[other][0],
            timestamps_ms=ts,
            block_minutes=PANEL_BLOCK_MINUTES,
            n_boot=request.n_boot,
            seed=request.seed,
        ).to_dict()
        diff["verdict"] = _verdict(diff, other)
        significance[f"model_minus_{other}"] = diff

    context = _segment_context(
        frames,
        symbols,
        ts,
        train_end_ms=prepared.split.boundaries.train_end_ms,
        vol_window=labeler.vol_window,
    )
    context["rd_boundary"] = rd_boundary_segment(
        ts,
        window_length=task.features.window_length,
        rd_lag_bars=task.features.rd_lag_bars,
    )
    periods: dict[str, Any] = {}
    for level in ("day", "liquidity", "sigma", "rd_boundary"):
        periods[level] = {
            name: by_segment(
                context[level], macro_f1, y, labels, min_size=_MIN_SEGMENT_ROWS
            ).to_dict()
            for name, (labels, _, _) in predictions.items()
            if name in {"model", "rule_based", "rule_rd", "majority"}
        }
    periods["symbol"] = {
        name: by_segment(
            context["symbol"], macro_f1, y, predictions[name][0], min_size=_MIN_SYMBOL_ROWS
        ).to_dict()
        for name in ("model", "rule_based")
    }

    compared, compared_labels = _compare_models(
        request,
        prepared,
        matrix,
        rows,
        ev,
        model_labels,
        context["rd_boundary"],
        frozen=frozen,
    )
    outside = _outside_universe(
        request, prepared, head, baseline_artifacts, rule, n_boot=request.n_boot
    )
    summary = artifact.manifest.metrics_summary
    head_fit = _head_fit(summary)
    ablation: Any = None
    if request.ablation is not None and request.ablation.is_file():
        ablation = json.loads(request.ablation.read_text(encoding="utf-8"))
    class_counts = {
        _CLASS_NAMES[int(c)]: int(np.count_nonzero(y == c)) for c in sorted(_CLASS_NAMES)
    }
    boundaries = prepared.split.boundaries
    now = request.now or dt.datetime.now(dt.UTC)
    report: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "task": "direction_state",
        "timeframe": "1m",
        "part": request.part,
        "final": request.final,
        "generated_at": now.astimezone(dt.UTC).isoformat(timespec="seconds"),
        "model": {
            "version": artifact.manifest.version,
            "name": artifact.manifest.model_name,
            "format": artifact.manifest.model_format,
            "created_at": artifact.manifest.created_at.isoformat(),
            "code_version": artifact.manifest.code_version,
            "feature_schema_hash": artifact.manifest.feature_schema.hash,
            "label_version": artifact.manifest.label_definition.version,
            "params": artifact.manifest.params,
            "calibration": artifact.manifest.calibration,
            "postprocess": artifact.manifest.postprocess,
            "files": artifact.manifest.files,
            "training": {
                k: summary.get(k) for k in ("train", "val", "best_iteration", "train_stride")
            },
            "head_fit": head_fit,
            "periods": artifact.manifest.data.periods.model_dump(mode="json"),
        },
        "baselines": {name: a.manifest.version for name, a in baseline_artifacts.items()},
        "label": {
            "version": labeler.label_version,
            "horizon": horizon,
            "params": labeler.model_dump(mode="json"),
            "params_hash": config_hash(labeler),
        },
        "split": {
            "mode": boundaries.mode,
            "train_end_ms": boundaries.train_end_ms,
            "val_end_ms": boundaries.val_end_ms,
            "data_start_ms": boundaries.data_start_ms,
            "data_end_ms": boundaries.data_end_ms,
            "purge_bars": prepared.split.purge_bars,
            "embargo_bars": prepared.split.embargo_ms // 60_000,
            "config_hash": config_hash(split_cfg),
            "frozen": prepared.frozen is not None,
            "frozen_at": None if prepared.frozen is None else prepared.frozen.frozen_at,
            "manifest_sha256": (
                sha256_file(request.paths.split_manifest)
                if prepared.frozen is not None and request.paths.split_manifest is not None
                else None
            ),
        },
        "data": {
            "rows_in_part": int(cut.parts[request.part].mask.sum()),
            "rows_scored": int(ev.size),
            "rows_not_scored": int(len(matrix) - ev.size),
            "symbols": len(set(symbols.tolist())),
            "class_counts": class_counts,
            "first_ts_ms": int(ts.min()),
            "last_ts_ms": int(ts.max()),
        },
        "models": reports,
        "comparison": _comparison(reports, cis),
        "bootstrap": {
            "kind": "panel",
            "block_minutes": PANEL_BLOCK_MINUTES,
            "n_boot": request.n_boot,
            "seed": request.seed,
        },
        "significance": significance,
        "periods": periods,
        "ablation": ablation,
        "outside_universe": outside,
        "limitations": _limitations(
            request.part,
            head_fit,
            int(len(matrix) - ev.size),
            ablation,
            reports,
            outside,
            rd_lag=task.features.rd_lag_bars if "rd_value" in task.features.groups else None,
            calibration=str(artifact.manifest.calibration.get("method")),
            significance=significance,
        ),
        "reference_rules": {} if rd_rule is None else {"rule_rd": rd_rule.params()},
        "compared": compared,
    }
    reported = np.asarray(out.reported()[0], dtype=np.float32)
    predictions_frame = {
        "symbol": symbols,
        "timestamp_ms": ts,
        "label": y.astype(np.int8),
        "model": model_labels,
        "model_raw": predictions["model_raw"][0],
        "p_sell": reported[:, 0],
        "p_neutral": reported[:, 1],
        "p_buy": reported[:, 2],
        "rd_boundary": context["rd_boundary"],
        **compared_labels,
    }
    return _write(request, report, prepared, predictions_frame)


def _write(
    request: EvaluateRequest,
    report: dict[str, Any],
    prepared: Prepared,
    predictions: dict[str, npt.NDArray[Any]],
) -> EvaluationOutcome:
    """Записать журнал запуска, предсказания по строкам и отчёты (после всех расчётов).

    ``<run>/<part>_predictions.parquet``: одна строка на оценённую точку (тикер, время открытия
    бара в мс, истинная метка, предсказания model / raw / сравниваемых моделей с -128 для
    непокрытых строк, итоговые вероятности, сегмент rd-границы) — вход для эмуляции paper-трейдинга.
    """
    import pandas as pd  # noqa: PLC0415  # нужен в рантайме только здесь

    root = request.reports_dir if request.final else request.reports_dir / "dev"
    texts: dict[str, str] = {}

    def files(run_id: str) -> dict[str, str]:
        report["run_id"] = run_id
        texts["evaluation.md"] = render_evaluation(report)
        texts["model-card.md"] = render_model_card(report)
        return {**texts, "evaluation.json": canonical_text(report)}

    run_id, run_dir = write_run(
        request.runs_dir,
        kind="evaluate-final" if request.final else "evaluate",
        document={
            "config": {
                "task": config_hash(prepared.task),
                "split": config_hash(prepared.split_config),
                "labeler": config_hash(prepared.labeler),
            },
            "inputs": {
                "model": report["model"]["version"],
                "baselines": report["baselines"],
                "compared": {c["name"]: c["version"] for c in report["compared"]},
                "split_manifest_sha256": report["split"]["manifest_sha256"],
            },
            "part": request.part,
            "final": request.final,
            "outputs": {"report": str(root / "evaluation.md")},
            "metrics": {
                row["name"]: {"macro_f1": row["macro_f1"], "false_per_1000": row["false_per_1000"]}
                for row in report["comparison"]
            },
        },
        files=files,
        now=request.now,
    )
    table = run_dir / PREDICTIONS_NAME.format(part=request.part)
    pd.DataFrame(predictions).to_parquet(table, index=False)
    written: list[Path] = []
    for path, name in (
        (root / "evaluation.md", "evaluation.md"),
        (root / "evaluation-direction_state-1m.md", "evaluation.md"),
        (root / "model-card.md", "model-card.md"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(texts[name], encoding="utf-8", newline="\n")
        written.append(path)
    return EvaluationOutcome(run_id, run_dir, report, tuple(written))


def evaluate_final(manifest: SplitManifest, request: EvaluateRequest) -> EvaluationOutcome:
    """Финальная оценка на замороженном test; ``manifest`` предварительно проверен гардом."""
    return run_evaluation(request, frozen=manifest)
