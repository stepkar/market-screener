"""Чувствительность разметки direction-state к H, k, rho, m только на обучающем периоде.

В анализ попадают только строки ``start <= timestamp < train_end`` по символам universe; срез
делается ДО расчёта sigma, горизонта и сегментов, чтобы более поздние данные никак не влияли на
результат. Метка учитывается только при ``label_available_ts <= train_end`` (тот же purge, что у
сплита). Метрики внутренние для разметки: баланс классов, длительности состояний, переключения,
стабильность по суткам UTC (``ts // 86_400_000``; сутки без размеченных баров пропускаются, а не
даются нулём) и по терцилям ликвидности (медиана ``close * volume`` по символу за тот же период).
Без моделей, без val и без test. Детерминированно: фиксированный порядок сетки, без случайности.
"""
# ruff: noqa: RUF001

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd

from ms_trend.core.errors import DataValidationError
from ms_trend.labels.direction_state import CLASS_NAMES, build_direction_labels
from ms_trend.labels.stats import direction_label_stats

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from ms_trend.core.config import DirectionStateLabelerConfig

Array = np.ndarray[Any, Any]

DAY_MS: Final = 86_400_000
N_TERCILES: Final = 3
_CLASSES: Final = tuple(sorted(CLASS_NAMES))  # -1, 0, 1
_SELL, _NEUTRAL, _BUY = (CLASS_NAMES[c] for c in _CLASSES)
KEY_COLUMNS: Final = ("horizon", "k", "rho", "min_duration")
_NDIGITS: Final = 5
_V1: Final = {"horizon": 10, "k": 0.5, "rho": 0.7, "min_duration": 3}


@dataclass(frozen=True)
class SensitivityGrid:
    """Сетка параметров (порядок декартова произведения задаёт порядок строк таблицы)."""

    horizons: tuple[int, ...] = (5, 10, 15)
    ks: tuple[float, ...] = (0.3, 0.5, 0.8)
    rhos: tuple[float, ...] = (0.6, 0.7)
    min_durations: tuple[int, ...] = (2, 3, 5)

    def points(self) -> list[tuple[int, float, float, int]]:
        return list(itertools.product(self.horizons, self.ks, self.rhos, self.min_durations))


@dataclass(frozen=True)
class Guidelines:
    """Пороги-ориентиры для отбора кандидатов (не жёсткие правила)."""

    min_side_share: float = 0.15
    min_day_side_share: float = 0.10
    min_tercile_side_share: float = 0.10
    max_candidates: int = 3


def _ms(column: pd.Series) -> Array:
    if pd.api.types.is_datetime64_any_dtype(column):
        return np.asarray(pd.DatetimeIndex(column).as_unit("ms").asi8, dtype=np.int64)
    return np.asarray(column.to_numpy(), dtype=np.int64)


def cut_train(
    clean: Mapping[str, pd.DataFrame], *, start_ms: int | None, end_ms: int
) -> dict[str, pd.DataFrame]:
    """Строки с ``start <= timestamp < end`` (срез до разметки); пустые символы отбрасываются."""
    result: dict[str, pd.DataFrame] = {}
    for symbol in sorted(clean):
        frame = clean[symbol]
        ts = _ms(frame["timestamp"])
        keep = ts < end_ms if start_ms is None else (ts >= start_ms) & (ts < end_ms)
        if keep.any():
            result[symbol] = frame.loc[keep].reset_index(drop=True)
    if not result:
        raise DataValidationError("no training rows in the requested period")
    return result


def liquidity_terciles(frames: Mapping[str, pd.DataFrame]) -> dict[str, int]:
    """0 = наименее ликвидные .. 2 = наиболее ликвидные по медиане ``close * volume``."""
    symbols = sorted(frames)
    score = np.array(
        [
            float(np.median(frames[s]["close"].to_numpy("f8") * frames[s]["volume"].to_numpy("f8")))
            for s in symbols
        ]
    )
    order = np.lexsort((np.arange(len(symbols)), score))
    out: dict[str, int] = {}
    for tercile, part in enumerate(np.array_split(order, N_TERCILES)):
        for idx in part:
            out[symbols[int(idx)]] = tercile
    return out


def _shares(counts: Array) -> Array:
    total = counts.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, counts / np.maximum(total, 1), np.nan)


def evaluate_point(  # noqa: PLR0913
    frames: Mapping[str, pd.DataFrame],
    terciles: Mapping[str, int],
    cfg: DirectionStateLabelerConfig,
    *,
    end_ms: int,
    day0: int,
    n_days: int,
) -> dict[str, float | int]:
    """Все метрики для одной точки сетки."""
    labels: dict[str, pd.DataFrame] = {}
    by_day = np.zeros((n_days, 3), dtype=np.int64)
    by_tercile = np.zeros((N_TERCILES, 3), dtype=np.int64)
    for symbol, frame in frames.items():
        lab = build_direction_labels(frame, cfg)
        labels[symbol] = lab
        known = _ms(lab["label_available_ts"]) <= end_ms
        value = lab["label"].to_numpy(dtype="float64", na_value=np.nan)
        rows = known & ~np.isnan(value)
        code = value[rows].astype(np.int64) + 1
        day = _ms(lab["timestamp"])[rows] // DAY_MS - day0
        by_day += np.bincount(day * 3 + code, minlength=n_days * 3).reshape(n_days, 3)
        by_tercile[terciles[symbol]] += np.bincount(code, minlength=3)

    def mask(frame: pd.DataFrame) -> Array:
        return np.asarray(_ms(frame["label_available_ts"]) <= end_ms, dtype=bool)

    stats = direction_label_stats(labels, mask=mask)
    day_share = _shares(by_day)[by_day.sum(axis=1) > 0]
    terc_share = _shares(by_tercile)
    row: dict[str, float | int] = {
        "horizon": cfg.horizon,
        "k": cfg.k,
        "rho": cfg.rho,
        "min_duration": cfg.min_duration,
        "rows": stats.rows,
        "defined": stats.defined,
        "defined_share": round(stats.defined / max(stats.rows, 1), _NDIGITS),
        "sell": stats.class_share[_SELL],
        "neutral": stats.class_share[_NEUTRAL],
        "buy": stats.class_share[_BUY],
        "min_side": min(stats.class_share[_SELL], stats.class_share[_BUY]),
        "switches_per_1000": stats.switches_per_1000_bars,
    }
    for name, label in ((_SELL, "sell"), (_NEUTRAL, "neutral"), (_BUY, "buy")):
        row[f"run_mean_{label}"] = stats.runs[name].mean
        row[f"run_median_{label}"] = stats.runs[name].median
    row["days_used"] = int(day_share.shape[0])
    for col, label in ((0, "sell"), (2, "buy")):
        row[f"day_min_{label}"] = round(float(day_share[:, col].min()), _NDIGITS)
        row[f"day_max_{label}"] = round(float(day_share[:, col].max()), _NDIGITS)
        row[f"day_std_{label}"] = round(float(day_share[:, col].std()), _NDIGITS)
        for tercile in range(N_TERCILES):
            row[f"liq{tercile}_{label}"] = round(float(terc_share[tercile, col]), _NDIGITS)
    row["day_min_side"] = min(row["day_min_sell"], row["day_min_buy"])
    row["tercile_min_side"] = min(
        row[f"liq{t}_{s}"] for t in range(N_TERCILES) for s in ("sell", "buy")
    )
    return row


def run_grid(
    clean: Mapping[str, pd.DataFrame],
    base: DirectionStateLabelerConfig,
    grid: SensitivityGrid,
    *,
    train_end_ms: int,
    train_start_ms: int | None = None,
) -> pd.DataFrame:
    """По строке на каждую точку сетки на train; бары с ``timestamp >= train_end`` отсекаются."""
    frames = cut_train(clean, start_ms=train_start_ms, end_ms=train_end_ms)
    first = min(int(_ms(f["timestamp"]).min()) for f in frames.values())
    day0 = first // DAY_MS
    n_days = (train_end_ms - 1) // DAY_MS - day0 + 1
    terciles = liquidity_terciles(frames)
    rows = [
        evaluate_point(
            frames,
            terciles,
            base.model_copy(update={"horizon": h, "k": k, "rho": rho, "min_duration": m}),
            end_ms=train_end_ms,
            day0=day0,
            n_days=n_days,
        )
        for h, k, rho, m in grid.points()
    ]
    return pd.DataFrame(rows)


def select_candidates(table: pd.DataFrame, guide: Guidelines | None = None) -> pd.DataFrame:
    """Отобрать 2–3 кандидата: сначала допустимые, самые спокойные, по одному на горизонт.

    Допустимая точка — доли BUY и SELL в целом, в худшие сутки UTC и в худшем терциле ликвидности
    выше порогов-ориентиров. Если таких нет, возвращаются точки с наибольшим ``min_side``
    (с флагом ``feasible=False``).
    """
    g = guide or Guidelines()
    ok = (
        (table["min_side"] >= g.min_side_share)
        & (table["day_min_side"] >= g.min_day_side_share)
        & (table["tercile_min_side"] >= g.min_tercile_side_share)
    )
    if ok.any():
        pool = table[ok].sort_values(
            ["switches_per_1000", "day_std_buy", *KEY_COLUMNS], kind="mergesort"
        )
    else:
        pool = table.sort_values(["min_side", *KEY_COLUMNS], ascending=[False, *[True] * 4])
    order = [int(i) for i in np.asarray(pool.index)]
    horizons = [int(h) for h in pool["horizon"].to_numpy()]
    picked: list[int] = []
    seen: set[int] = set()
    for idx, horizon in zip(order, horizons, strict=True):
        if horizon not in seen:
            picked.append(idx)
            seen.add(horizon)
    for idx in order:
        if len(picked) >= g.max_candidates:
            break
        if idx not in picked:
            picked.append(idx)
    result = table.loc[picked[: g.max_candidates]].copy()
    result["feasible"] = bool(ok.any())
    return result


def marginal_effects(table: pd.DataFrame) -> pd.DataFrame:
    """Средние ключевых метрик по каждому значению каждого параметра (по остальным усреднено)."""
    metrics = ["min_side", "neutral", "switches_per_1000", "day_min_side", "tercile_min_side"]
    parts = []
    for column in KEY_COLUMNS:
        agg = table.groupby(column, sort=True)[metrics].mean().round(_NDIGITS).reset_index()
        agg.insert(0, "param", column)
        parts.append(agg.rename(columns={column: "value"}))
    return pd.concat(parts, ignore_index=True)


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if abs(value) < 100 else f"{value:.0f}"  # noqa: PLR2004
    return str(value)


def _md(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += [
        "| " + " | ".join(_fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)
    ]
    return "\n".join(lines)


_SHOWN = [
    "horizon",
    "k",
    "rho",
    "min_duration",
    "sell",
    "neutral",
    "buy",
    "defined_share",
    "run_median_buy",
    "run_median_sell",
    "switches_per_1000",
    "day_min_side",
    "day_std_buy",
    "tercile_min_side",
]


def render_report(
    table: pd.DataFrame,
    candidates: pd.DataFrame,
    *,
    meta: Mapping[str, Any],
    guide: Guidelines | None = None,
) -> str:
    """Markdown с сеткой, кандидатами и обоснованием выбора параметров."""
    g = guide or Guidelines()
    ok = (
        (table["min_side"] >= g.min_side_share)
        & (table["day_min_side"] >= g.min_day_side_share)
        & (table["tercile_min_side"] >= g.min_tercile_side_share)
    )
    n_ok = int(ok.sum())
    feasible = table[ok].sort_values(["switches_per_1000", *KEY_COLUMNS], kind="mergesort")
    v1 = table[
        (table["horizon"] == _V1["horizon"])
        & (table["k"] == _V1["k"])
        & (table["rho"] == _V1["rho"])
        & (table["min_duration"] == _V1["min_duration"])
    ]
    best = candidates.iloc[0]
    out = [
        "# Чувствительность разметки direction-state (только train)",
        "",
        f"Период: `[{meta['period_start']}, {meta['period_end']})` UTC, "
        f"{meta['symbols']} инструментов universe, {meta['days']} суток с метками. "
        f"Модели, val и test не использовались; записей в журнале доступа к test: "
        f"{meta['test_access_entries']}.",
        "",
        "Строки с `timestamp >= train_end` отбрасываются до расчёта σ/горизонта/сегментов; метка "
        "учитывается, только если `label_available_ts <= train_end` (тот же purge, что у сплита). "
        "Доли считаются по размеченным барам; бары без метки (прогрев σ, хвост, разрыв, stale) "
        "в `defined_share`. Сутки — UTC (`ts // 86_400_000`), сутки без размеченных баров "
        "пропускаются. Терцили ликвидности — по медиане `close·volume` символа.",
        "",
        f"Сетка: {len(table)} точек. Критерии-ориентиры: BUY и SELL ≥ {g.min_side_share:.0%}; "
        f"худшие сутки ≥ {g.min_day_side_share:.0%}; худший терциль ликвидности "
        f"≥ {g.min_tercile_side_share:.0%}. Удовлетворяют: {n_ok} из {len(table)}.",
        "",
        "## Кандидаты",
        "",
        _md(candidates[_SHOWN]),
        "",
        "## Почему такие параметры",
        "",
        "Автоматический отбор (итоговый выбор и его обоснование — `reports/label-parameters.md`): "
        "сначала отсекаются точки, где "
        "BUY/SELL < ориентира в целом, по худшим суткам или в наименее ликвидном терциле "
        "(метки не должны превращаться в «NEUTRAL почти всегда» для части рынка). Среди "
        "оставшихся — минимум переключений на 1000 баров (состояние устойчивое, а не шум), "
        "затем минимальный разброс долей по суткам; по одному кандидату на каждый H, чтобы "
        "показать компромисс. "
        f"Лидер: H={int(best['horizon'])}, k={best['k']}, ρ={best['rho']}, "
        f"m={int(best['min_duration'])}: SELL/NEUTRAL/BUY = {best['sell']:.1%}/"
        f"{best['neutral']:.1%}/{best['buy']:.1%}, {best['switches_per_1000']:.1f} переключений "
        f"на 1000 баров, худшие сутки BUY/SELL ≥ {best['day_min_side']:.1%}, худший терциль "
        f"≥ {best['tercile_min_side']:.1%}.",
        "",
        "## Все точки, удовлетворяющие ориентирам",
        "",
        _md(feasible[_SHOWN]) if n_ok else "нет",
        "",
        "## Стартовые параметры v1 (H=10, k=0.5, ρ=0.7, m=3)",
        "",
        _md(v1[_SHOWN]) if len(v1) else "не входят в сетку",
        "",
        "## Влияние параметров (среднее по остальным)",
        "",
        _md(marginal_effects(table)),
        "",
        "## Вся сетка",
        "",
        _md(table[_SHOWN]),
        "",
    ]
    return "\n".join(out)


def run_label_sensitivity(  # noqa: PLR0913
    clean: Mapping[str, pd.DataFrame],
    base: DirectionStateLabelerConfig,
    *,
    grid: SensitivityGrid,
    train_end_ms: int,
    interim_dir: Path,
    report_path: Path,
    access_log_entries: int,
    guide: Guidelines | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сетка и кандидаты; пишет ``grid.csv``/``candidates.csv`` в interim и Markdown-отчёт."""
    table = run_grid(clean, base, grid, train_end_ms=train_end_ms)
    candidates = select_candidates(table, guide)
    frames = cut_train(clean, start_ms=None, end_ms=train_end_ms)
    first = min(int(_ms(f["timestamp"]).min()) for f in frames.values())
    stamp = "%Y-%m-%dT%H:%M:%SZ"
    meta = {
        "period_start": pd.Timestamp(first, unit="ms", tz="UTC").strftime(stamp),
        "period_end": pd.Timestamp(train_end_ms, unit="ms", tz="UTC").strftime(stamp),
        "symbols": len(frames),
        "days": int(table["days_used"].max()),
        "test_access_entries": access_log_entries,
    }
    interim_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(interim_dir / "grid.csv", index=False)
    candidates.to_csv(interim_dir / "candidates.csv", index=False)
    (interim_dir / "meta.json").write_text(
        json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_report(table, candidates, meta=meta, guide=guide), encoding="utf-8"
    )
    return table, candidates
