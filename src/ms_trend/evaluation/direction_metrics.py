"""Метрики состояния направления: классификация, серии, переключения, задержка, уверенность."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ms_trend.core.types import DirectionState
from ms_trend.evaluation._result import Result
from ms_trend.evaluation._sequences import (
    CLASS_CODES,
    CLASS_NAMES,
    ONSET_CODES,
    bars_per_day,
    check_labels,
    check_minutes,
    check_proba,
    check_same_length,
    check_tol,
    code_name,
    dist_stats,
    group_ids,
    match_onsets,
    match_switches,
    onset_indices,
    runs,
    scale,
    switch_indices,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ms_trend.core.config import DirectionStateLabelerConfig

_EPS = 1e-15
_N_CLASSES = len(CLASS_CODES)
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


# --------------------------------------------------------------------------- классификация


@dataclass(frozen=True)
class ClassMetrics(Result):
    """Precision / recall / F1 / support для одного класса."""

    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class ClassificationMetrics(Result):
    """Отчёт классификации; порядок строк/столбцов матриц — ``CLASS_CODES`` (строки = истина)."""

    n: int
    per_class: dict[str, ClassMetrics]
    macro_f1: float
    balanced_accuracy: float
    mcc: float
    accuracy: float
    confusion: tuple[tuple[int, ...], ...]
    confusion_normalized: tuple[tuple[float, ...], ...]
    log_loss: float | None
    brier: float | None


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Матрица ошибок 3x3: строки — истина, столбцы — прогноз, порядок -1, 0, 1."""
    idx = (y_true + 1) * _N_CLASSES + (y_pred + 1)
    counts = np.bincount(idx, minlength=_N_CLASSES * _N_CLASSES)
    return counts.reshape(_N_CLASSES, _N_CLASSES).astype(np.int64)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _prf(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(np.float64)
    pred_n = cm.sum(axis=0).astype(np.float64)
    true_n = cm.sum(axis=1).astype(np.float64)
    prec = np.array([_safe_div(tp[k], pred_n[k]) for k in range(_N_CLASSES)])
    rec = np.array([_safe_div(tp[k], true_n[k]) for k in range(_N_CLASSES)])
    f1 = np.array([_safe_div(2 * prec[k] * rec[k], prec[k] + rec[k]) for k in range(_N_CLASSES)])
    return prec, rec, f1


def _balanced_accuracy(cm: np.ndarray) -> float:
    true_n = cm.sum(axis=1)
    has = true_n > 0
    rec = np.diag(cm)[has] / true_n[has]
    return float(rec.mean())


def _mcc(cm: np.ndarray) -> float:
    s = float(cm.sum())
    c = float(np.trace(cm))
    t = cm.sum(axis=1).astype(np.float64)
    p = cm.sum(axis=0).astype(np.float64)
    den = math.sqrt((s * s - float(p @ p)) * (s * s - float(t @ t)))
    return (c * s - float(p @ t)) / den if den > 0 else 0.0


def classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None = None,
) -> ClassificationMetrics:
    """P/R/F1 по классам, macro-F1, balanced accuracy, MCC, confusion, log-loss, Brier.

    При делении на ноль precision/recall/F1 равны 0.0. Balanced accuracy усредняет recall
    по классам с support > 0. В log-loss вероятности обрезаются к ``[1e-15, 1]``; Brier —
    мультиклассовая сумма по классам (диапазон [0, 2]).
    """
    yt = check_labels("y_true", y_true)
    yp = check_labels("y_pred", y_pred)
    n = check_same_length(y_true=yt, y_pred=yp)
    if n == 0:
        raise ValueError("empty input")
    pr = check_proba(proba, n) if proba is not None else None

    cm = _confusion(yt, yp)
    prec, rec, f1 = _prf(cm)
    support = cm.sum(axis=1)
    row_sums = support.astype(np.float64)
    norm = np.zeros(cm.shape, dtype=np.float64)
    for k in range(_N_CLASSES):
        if row_sums[k] > 0:
            norm[k] = cm[k] / row_sums[k]

    log_loss: float | None = None
    brier: float | None = None
    if pr is not None:
        rows = np.arange(n)
        p_true = np.clip(pr[rows, yt + 1], _EPS, 1.0)
        log_loss = float(-np.log(p_true).mean())
        onehot = np.zeros_like(pr)
        onehot[rows, yt + 1] = 1.0
        brier = float(((pr - onehot) ** 2).sum(axis=1).mean())

    return ClassificationMetrics(
        n=n,
        per_class={
            CLASS_NAMES[k]: ClassMetrics(
                precision=float(prec[k]),
                recall=float(rec[k]),
                f1=float(f1[k]),
                support=int(support[k]),
            )
            for k in range(_N_CLASSES)
        },
        macro_f1=float(f1.mean()),
        balanced_accuracy=_balanced_accuracy(cm),
        mcc=_mcc(cm),
        accuracy=float(np.trace(cm) / n),
        confusion=tuple(tuple(int(v) for v in row) for row in cm),
        confusion_normalized=tuple(tuple(float(v) for v in row) for row in norm),
        log_loss=log_loss,
        brier=brier,
    )


# --------------------------------------------------------------------------- длительности


@dataclass(frozen=True)
class RunStats(Result):
    """Статистика длин серий в барах и минутах (включая цензурированные)."""

    n_runs: int
    n_censored: int
    median: float | None
    p90: float | None
    mean: float | None
    median_minutes: float | None
    p90_minutes: float | None
    mean_minutes: float | None


@dataclass(frozen=True)
class DurationStats(Result):
    """Длительности серий по классам и в целом."""

    per_class: dict[str, RunStats]
    overall: RunStats


def _run_stats(lengths: np.ndarray, censored: np.ndarray, minutes_per_bar: int) -> RunStats:
    med, p90, mean = dist_stats(lengths)
    return RunStats(
        n_runs=len(lengths),
        n_censored=int(censored.sum()),
        median=med,
        p90=p90,
        mean=mean,
        median_minutes=scale(med, minutes_per_bar),
        p90_minutes=scale(p90, minutes_per_bar),
        mean_minutes=scale(mean, minutes_per_bar),
    )


def state_durations(
    y: np.ndarray,
    groups: np.ndarray | None = None,
    minutes_per_bar: int = 1,
) -> DurationStats:
    """Распределение длин максимальных серий без пересечения границ групп.

    Серия, касающаяся начала или конца группы, считается цензурированной (отражается
    в ``n_censored``, но остаётся в расчёте статистик).
    """
    yy = check_labels("y", y)
    check_minutes(minutes_per_bar)
    gid = group_ids(groups, len(yy))
    starts, ends, values, censored = runs(yy, gid)
    lengths = ends - starts
    per_class = {
        code_name(c): _run_stats(lengths[values == c], censored[values == c], minutes_per_bar)
        for c in CLASS_CODES
    }
    return DurationStats(per_class, _run_stats(lengths, censored, minutes_per_bar))


# --------------------------------------------------------------------------- переключения


@dataclass(frozen=True)
class SwitchRate(Result):
    """Число переключений и их частота."""

    n_switches: int
    per_1000_bars: float | None
    per_day: float | None


@dataclass(frozen=True)
class SwitchStats(Result):
    """Переключения истинной и предсказанной последовательностей состояний."""

    n_bars: int
    true: SwitchRate
    pred: SwitchRate


def _rate(count: int, n_bars: int, minutes_per_bar: int) -> SwitchRate:
    if n_bars == 0:
        return SwitchRate(count, None, None)
    return SwitchRate(
        count,
        1000.0 * count / n_bars,
        count / (n_bars / bars_per_day(minutes_per_bar)),
    )


def switch_rates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray | None = None,
    minutes_per_bar: int = 1,
) -> SwitchStats:
    """Подсчитать переключения состояний (``y[i] != y[i-1]`` внутри группы) и их частоту."""
    yt = check_labels("y_true", y_true)
    yp = check_labels("y_pred", y_pred)
    n = check_same_length(y_true=yt, y_pred=yp)
    check_minutes(minutes_per_bar)
    gid = group_ids(groups, n)
    return SwitchStats(
        n_bars=n,
        true=_rate(len(switch_indices(yt, gid)), n, minutes_per_bar),
        pred=_rate(len(switch_indices(yp, gid)), n, minutes_per_bar),
    )


@dataclass(frozen=True)
class DestFalseSwitches(Result):
    """Ложные переключения для одного целевого класса."""

    n_pred_switches: int
    n_false: int
    false_share: float | None


@dataclass(frozen=True)
class FalseSwitchStats(Result):
    """Предсказанные переключения без парного истинного в пределах ``tol`` баров."""

    tol: int
    n_pred_switches: int
    n_false: int
    false_share: float | None
    false_per_1000_bars: float | None
    false_per_day: float | None
    per_destination: dict[str, DestFalseSwitches]


def _share(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def false_switches(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    tol: int,
    groups: np.ndarray | None = None,
    minutes_per_bar: int = 1,
) -> FalseSwitchStats:
    """Предсказанные переключения, не нашедшие пары среди истинных в пределах ``tol``.

    Сопоставление жадное по порядку предсказаний: та же группа, тот же целевой класс,
    ``|i_pred - i_true| <= tol``, минимальная дистанция; при равенстве — более раннее
    истинное переключение.
    """
    yt = check_labels("y_true", y_true)
    yp = check_labels("y_pred", y_pred)
    n = check_same_length(y_true=yt, y_pred=yp)
    check_tol(tol)
    check_minutes(minutes_per_bar)
    gid = group_ids(groups, n)
    t_idx = switch_indices(yt, gid)
    p_idx = switch_indices(yp, gid)
    matched = match_switches(t_idx, yt[t_idx], p_idx, yp[p_idx], gid, tol)
    is_false = matched < 0
    n_false = int(is_false.sum())
    rate = _rate(n_false, n, minutes_per_bar)
    dests = yp[p_idx]
    per_dest = {
        code_name(c): DestFalseSwitches(
            n_pred_switches=int((dests == c).sum()),
            n_false=int((is_false & (dests == c)).sum()),
            false_share=_share(int((is_false & (dests == c)).sum()), int((dests == c).sum())),
        )
        for c in CLASS_CODES
    }
    return FalseSwitchStats(
        tol=tol,
        n_pred_switches=len(p_idx),
        n_false=n_false,
        false_share=_share(n_false, len(p_idx)),
        false_per_1000_bars=rate.per_1000_bars,
        false_per_day=rate.per_day,
        per_destination=per_dest,
    )


# --------------------------------------------------------------------------- задержка входа


@dataclass(frozen=True)
class DelayClassStats(Result):
    """Статистика задержки входа (отрицательная = прогноз сработал раньше метки)."""

    n_onsets: int
    n_missed: int
    missed_share: float | None
    median: float | None
    p90: float | None
    mean: float | None
    median_minutes: float | None
    p90_minutes: float | None
    mean_minutes: float | None
    delays: tuple[int, ...]


@dataclass(frozen=True)
class DelayStats(Result):
    """Задержка начала серий по BUY_HOLD / SELL_HOLD и суммарно."""

    tol: int
    horizon: int
    per_class: dict[str, DelayClassStats]
    overall: DelayClassStats


def _delay_stats(n_onsets: int, delays: Sequence[int], minutes_per_bar: int) -> DelayClassStats:
    med, p90, mean = dist_stats(delays)
    n_missed = n_onsets - len(delays)
    return DelayClassStats(
        n_onsets=n_onsets,
        n_missed=n_missed,
        missed_share=_share(n_missed, n_onsets),
        median=med,
        p90=p90,
        mean=mean,
        median_minutes=scale(med, minutes_per_bar),
        p90_minutes=scale(p90, minutes_per_bar),
        mean_minutes=scale(mean, minutes_per_bar),
        delays=tuple(int(d) for d in delays),
    )


def onset_delay(  # noqa: PLR0913
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    tol: int,
    horizon: int,
    groups: np.ndarray | None = None,
    minutes_per_bar: int = 1,
) -> DelayStats:
    """Задержка предсказанных начал серий BUY_HOLD / SELL_HOLD относительно истинных.

    Истинное начало ``s`` на баре ``i`` требует ``y_true[i] == s`` и ``y_true[i-1] != s``
    в той же группе (серия от начала группы цензурирована и не считается началом).
    Предсказанные начала определяются так же по ``y_pred``; серия прогноза, начавшаяся
    до окна и заходящая в него, НЕ засчитывается. Для каждого истинного начала по порядку
    времени берётся самое раннее свободное предсказанное начало того же класса в
    ``[i - tol, i + 2*horizon]`` (в пределах группы); задержка = ``j - i`` баров.
    Нет кандидата -> пропуск.
    """
    yt = check_labels("y_true", y_true)
    yp = check_labels("y_pred", y_pred)
    n = check_same_length(y_true=yt, y_pred=yp)
    check_tol(tol)
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    check_minutes(minutes_per_bar)
    gid = group_ids(groups, n)
    per_class: dict[str, DelayClassStats] = {}
    all_delays: list[int] = []
    total_onsets = 0
    for s in ONSET_CODES:
        t_on = onset_indices(yt, gid, s)
        p_on = onset_indices(yp, gid, s)
        matched = match_onsets(t_on, p_on, gid, tol, horizon)
        ok = matched >= 0
        delays = [int(d) for d in (matched[ok] - t_on[ok])]
        per_class[code_name(s)] = _delay_stats(len(t_on), delays, minutes_per_bar)
        all_delays.extend(delays)
        total_onsets += len(t_on)
    return DelayStats(
        tol=tol,
        horizon=horizon,
        per_class=per_class,
        overall=_delay_stats(total_onsets, all_delays, minutes_per_bar),
    )


# --------------------------------------------------------------------------- уверенность


@dataclass(frozen=True)
class ReliabilityBin(Result):
    """Один равномерный бин уверенности."""

    lower: float
    upper: float
    count: int
    mean_confidence: float | None
    accuracy: float | None


@dataclass(frozen=True)
class ReliabilityStats(Result):
    """Данные диаграммы калибровки и ожидаемая ошибка калибровки (ECE)."""

    n_bins: int
    bins: tuple[ReliabilityBin, ...]
    ece: float


def reliability(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> ReliabilityStats:
    """Бины калибровки на ``[0, 1]`` (последний бин замкнут) и взвешенный по числу точек ECE.

    Уверенность = max вероятности; прогноз = argmax (при равенстве — меньший код).
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    yt = check_labels("y_true", y_true)
    pr = check_proba(proba, len(yt))
    if len(yt) == 0:
        raise ValueError("empty input")
    conf = pr.max(axis=1)
    correct = (np.argmax(pr, axis=1) - 1) == yt
    edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    bin_idx = np.searchsorted(edges, conf, side="right")
    bins: list[ReliabilityBin] = []
    ece = 0.0
    for b in range(n_bins):
        m = bin_idx == b
        cnt = int(m.sum())
        mean_c = float(conf[m].mean()) if cnt else None
        acc = float(correct[m].mean()) if cnt else None
        if mean_c is not None and acc is not None:
            ece += cnt / len(yt) * abs(acc - mean_c)
        bins.append(ReliabilityBin(b / n_bins, (b + 1) / n_bins, cnt, mean_c, acc))
    return ReliabilityStats(n_bins=n_bins, bins=tuple(bins), ece=float(ece))


def abstention_share(abstained: np.ndarray) -> float:
    """Доля строк с отказом от прогноза (``low_confidence``)."""
    arr = np.asarray(abstained)
    if arr.ndim != 1 or arr.dtype != np.bool_:
        raise ValueError("abstained must be a 1-D boolean array")
    if arr.size == 0:
        raise ValueError("empty input")
    return float(arr.mean())


@dataclass(frozen=True)
class ThresholdPoint(Result):
    """Метрики при переводе строк с низкой уверенностью в NEUTRAL."""

    threshold: float
    abstain_share: float
    coverage: float
    macro_f1: float
    balanced_accuracy: float


def threshold_sweep(
    y_true: np.ndarray, proba: np.ndarray, thresholds: Sequence[float]
) -> list[ThresholdPoint]:
    """Метрики по порогам уверенности: ``conf < tau`` -> NEUTRAL и отказ."""
    yt = check_labels("y_true", y_true)
    n = len(yt)
    pr = check_proba(proba, n)
    if n == 0:
        raise ValueError("empty input")
    conf = pr.max(axis=1)
    base = np.argmax(pr, axis=1).astype(np.int64) - 1
    out: list[ThresholdPoint] = []
    for tau in thresholds:
        abstain = conf < tau
        pred = np.where(abstain, int(DirectionState.NEUTRAL), base)
        cm = _confusion(yt, pred)
        share = float(abstain.mean())
        out.append(
            ThresholdPoint(
                threshold=float(tau),
                abstain_share=share,
                coverage=1.0 - share,
                macro_f1=float(_prf(cm)[2].mean()),
                balanced_accuracy=_balanced_accuracy(cm),
            )
        )
    return out


# --------------------------------------------------------------------------- сводный отчёт


@dataclass(frozen=True)
class DirectionReport(Result):
    """Полный набор метрик состояния направления для одного набора прогнозов."""

    classification: ClassificationMetrics
    durations_true: DurationStats
    durations_pred: DurationStats
    switches: SwitchStats
    false_switches: FalseSwitchStats
    delay: DelayStats
    reliability: ReliabilityStats | None
    abstention_share: float | None
    threshold_sweep: list[ThresholdPoint] | None


def default_horizon(cfg: DirectionStateLabelerConfig) -> int:
    """Горизонт H разметчика (по умолчанию ``tol`` равен H)."""
    return int(cfg.horizon)


def evaluate_direction(  # noqa: PLR0913
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    proba: np.ndarray | None = None,
    abstained: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    tol: int | None = None,
    horizon: int,
    minutes_per_bar: int = 1,
) -> DirectionReport:
    """Собрать метрики классификации, длительностей, переключений, задержки и уверенности.

    По умолчанию ``tol`` равен ``horizon``. ``y_pred`` оценивается как есть (строки с отказом
    уже должны быть NEUTRAL); ``abstained`` используется только для доли отказов.
    """
    yt = check_labels("y_true", y_true)
    yp = check_labels("y_pred", y_pred)
    n = check_same_length(y_true=yt, y_pred=yp)
    if abstained is not None:
        ab = np.asarray(abstained)
        if len(ab) != n:
            raise ValueError(f"length mismatch: abstained={len(ab)}, y_true={n}")
    eff_tol = horizon if tol is None else tol
    return DirectionReport(
        classification=classification_report(yt, yp, proba),
        durations_true=state_durations(yt, groups, minutes_per_bar),
        durations_pred=state_durations(yp, groups, minutes_per_bar),
        switches=switch_rates(yt, yp, groups, minutes_per_bar),
        false_switches=false_switches(
            yt, yp, tol=eff_tol, groups=groups, minutes_per_bar=minutes_per_bar
        ),
        delay=onset_delay(
            yt, yp, tol=eff_tol, horizon=horizon, groups=groups, minutes_per_bar=minutes_per_bar
        ),
        reliability=reliability(yt, proba) if proba is not None else None,
        abstention_share=abstention_share(abstained) if abstained is not None else None,
        threshold_sweep=(
            threshold_sweep(yt, proba, DEFAULT_THRESHOLDS) if proba is not None else None
        ),
    )
