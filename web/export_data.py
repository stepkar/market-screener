"""Экспорт статических JSON из отчётов, манифестов, чистых данных и прогнозов для web/."""

# ruff: noqa: RUF001

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ms_trend.core.config import DirectionStateLabelerConfig
from ms_trend.labels.direction_state import build_direction_labels

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "public" / "data"
RUN_DIR = ROOT / "runs" / "evaluate-final-20261216T233040Z-6dab545c"

TEST_SYMBOLS = ("ARB", "NEAR", "1000PEPE", "DYDX", "ZEC", "UNI", "SAND", "WLD")
HEATMAP_DAYS = [f"2026-10-{d:02d}" for d in range(1, 28)]
LABEL_SYMBOL = "ARB"
GRID_COLS = 14
MIN_SIDE_SHARE = 0.15
MIN_SLICE_SIDE_SHARE = 0.10
MIN_CONTIGUOUS_BARS = 300
MINUTE_MS = 60_000


def _read_json(path: Path) -> Any:  # noqa: ANN401
    return json.loads(path.read_text(encoding="utf-8"))


def _ts_ms(val: object) -> int:
    if isinstance(val, (int, np.integer)):
        return int(val)
    return int(pd.Timestamp(val).value // 1_000_000)


def _write_json(name: str, payload: object) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def _clean_float(val: object, ndigits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)  # type: ignore[arg-type]
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _export_overview(ev: dict[str, Any]) -> None:
    by_name = {row["name"]: row for row in ev["comparison"]}
    comp_nord = ev["compared"][0]
    sig = ev["significance"]
    payload = {
        "model_version": ev["model"]["version"],
        "run_id": ev["run_id"],
        "evaluated_part": ev["part"],
        "rows_scored": ev["data"]["rows_scored"],
        "rows_in_part": ev["data"]["rows_in_part"],
        "symbols_scored": ev["data"]["symbols"],
        "kpis": {
            "model": {
                "macro_f1": _clean_float(by_name["model"]["macro_f1"], 4),
                "ci_low": _clean_float(by_name["model"]["ci_low"], 4),
                "ci_high": _clean_float(by_name["model"]["ci_high"], 4),
            },
            "rule_based": {
                "macro_f1": _clean_float(by_name["rule_based"]["macro_f1"], 4),
                "ci_low": _clean_float(by_name["rule_based"]["ci_low"], 4),
                "ci_high": _clean_float(by_name["rule_based"]["ci_high"], 4),
            },
            "majority": {
                "macro_f1": _clean_float(by_name["majority"]["macro_f1"], 4),
                "ci_low": _clean_float(by_name["majority"]["ci_low"], 4),
                "ci_high": _clean_float(by_name["majority"]["ci_high"], 4),
            },
            "no_rd": {
                "macro_f1": _clean_float(comp_nord["macro_f1"], 4),
                "ci_low": _clean_float(comp_nord["ci"]["low"], 4),
                "ci_high": _clean_float(comp_nord["ci"]["high"], 4),
                "diff_point": _clean_float(comp_nord["model_minus_compared"]["point"], 4),
                "diff_low": _clean_float(comp_nord["model_minus_compared"]["low"], 4),
                "diff_high": _clean_float(comp_nord["model_minus_compared"]["high"], 4),
            },
            "diff_vs_rule": {
                "point": _clean_float(sig["model_minus_rule_based"]["point"], 4),
                "low": _clean_float(sig["model_minus_rule_based"]["low"], 4),
                "high": _clean_float(sig["model_minus_rule_based"]["high"], 4),
            },
        },
        "reproducibility": {
            "tests_passed": 2558,
            "coverage_pct": 96.36,
            "clean_room_commit": "6627433",
            "clean_room_wall_time": "5 мин 57 с",
            "clean_room_steps": 13,
            "peak_memory_gib": 7.87,
            "docker_min_ram_gb": 12,
            "rebuilt_model": "ds-1m-20261217-cabb52be",
            "model_sha256_prefix": "e7de36d64713",
            "archive_name": "dist/ds-1m-20261214-b4f13d2e.tar.gz",
            "archive_sha256": "17e05b22947c6851f09bf9b449d685a26505438a7ad5e87a144b1a4cb8153c52",
            "val_raw_macro_f1": 0.340514,
            "val_full_macro_f1": 0.3995,
            "demo_received": 9,
            "demo_duplicates": 0,
            "demo_ok": 4,
            "demo_no_signal": 5,
            "perf_p95_ms": 1.53,
            "perf_p50_ms": 1.20,
            "perf_budget_ms": 100,
        },
    }
    _write_json("overview.json", payload)


def _export_audit() -> None:
    au = _read_json(ROOT / "data" / "interim" / "audit.json")
    universe_doc = _read_json(ROOT / "manifests" / "universe-v1.json")
    universe_set = set(universe_doc["symbols"])

    # Гистограмма доли баров с нулевым объёмом по всем 243 символам
    shares: list[float] = []
    for info in au["symbols"].values():
        rows = max(int(info["rows"]), 1)
        zv = int(info["zero_volume"]["count"])
        shares.append((zv / rows) * 100.0)

    bins = list(range(0, 105, 10))
    hist_counts, _ = np.histogram(shares, bins=bins)
    zero_vol_hist = [
        {"range": f"{bins[i]}–{bins[i + 1]}%", "count": int(hist_counts[i]), "bin_start": bins[i]}
        for i in range(len(hist_counts))
    ]

    # Тепловая карта покрытия: 24 символа (полные, поздние листинги, делистинги, с пропусками)
    picked_heatmap = [
        "ARB",
        "NEAR",
        "1000PEPE",
        "DYDX",
        "ZEC",
        "UNI",
        "SAND",
        "WLD",
        "ASTR",
        "XLM",
        "HBAR",
        "IOTA",
        "CELO",
        "DRIFT",
        "AVA",
        "EPIC",
        "Q",
        "ATH",
        "ORCA",
        "ETHFI",
        "1000RATS",
        "BMT",
        "BLAST",
        "PUFFER",
    ]
    heatmap_rows: list[dict[str, Any]] = []
    for sym in picked_heatmap:
        pq_path = ROOT / "data" / "interim" / "clean" / "v1" / f"{sym}.parquet"
        if not pq_path.exists():
            continue
        df = pq.read_table(pq_path, columns=["timestamp"]).to_pandas()
        days = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
        counts = days.value_counts().to_dict()
        cells = [round(min(counts.get(day, 0) / 1440.0, 1.0), 3) for day in HEATMAP_DAYS]
        heatmap_rows.append({"symbol": sym, "in_universe": sym in universe_set, "days": cells})

    # Реальный 48-часовой профиль rd_value через полночь UTC (ASTR, 18–19 окт 2026)
    astr_df = pq.read_table(
        ROOT / "data" / "interim" / "clean" / "v1" / "ASTR.parquet",
        columns=["timestamp", "rd_value", "close"],
    ).to_pandas()
    ts_utc = pd.to_datetime(astr_df["timestamp"], unit="ms", utc=True)
    mask = (ts_utc >= "2026-10-18T12:00:00Z") & (ts_utc <= "2026-10-20T00:00:00Z")
    sub = astr_df.loc[mask].iloc[::5]  # шаг 5 мин для чёткой отрисовки графика (~432 точки)
    rd_profile = [
        {
            "ts": _ts_ms(r.timestamp),
            "label": pd.Timestamp(r.timestamp).tz_convert("UTC").strftime("%m-%d %H:%M"),
            "rd": round(float(r.rd_value), 4),
            "close": round(float(r.close), 6),
            "is_midnight": _ts_ms(r.timestamp) % 86_400_000 == 0,
        }
        for r in sub.itertuples()
    ]

    # Сводная корреляция опережения rd_value против автокорреляции доходностей
    pooled = au["rd_lead_pooled"]
    lags = ["-2", "-1", "0", "1", "2", "3", "4", "5"]
    rd_lead = [
        {
            "lag": int(k),
            "lag_label": f"k={k}" if int(k) <= 0 else f"k=+{k}",
            "rd_corr": _clean_float(pooled["corr"].get(k), 4),
            "ret_autocorr": _clean_float(pooled["return_autocorr"].get(k), 4),
        }
        for k in lags
    ]

    payload = {
        "cards": {
            "files": 5698,
            "symbols": 243,
            "rows": 8184077,
            "days": 26,
            "period": "2026-10-01 .. 2026-10-27 UTC",
            "missing_days": "16 окт, 28–31 окт",
            "sha_verified": "5 698 / 5 698 OK",
            "coverage_pct": 95.9,
            "duplicates": 0,
            "nan_count": 0,
            "ohlc_violations": 0,
            "gaps": 1847,
            "missing_minutes": 351917,
            "segments": 2090,
            "short_segments": 110,
            "zero_volume_rows": 1497244,
            "zero_volume_pct": 18.3,
            "flat_ohlc_runs": 16302,
            "outliers_flagged": 64298,
            "universe_symbols": len(universe_set),
            "outside_universe_symbols": 243 - len(universe_set),
            "midnight_resets": 5225,
            "midnight_jump_median": 1.22,
            "intraday_step_median": 0.017,
            "rd_day_ret_corr": 0.84,
        },
        "days": HEATMAP_DAYS,
        "heatmap": heatmap_rows,
        "zero_vol_hist": zero_vol_hist,
        "rd_profile_symbol": "ASTR",
        "rd_profile": rd_profile,
        "rd_lead": rd_lead,
        "signal_barrier": {
            "values_neg1": 4034377,
            "values_pos1": 4149700,
            "past_10m_agree": 0.6061,
            "future_10m_agree": 0.4844,
            "risk": "LOW",
            "policy": "Исключён на входе clean (RAW_ONLY_COLUMNS), проверен отравляющим тестом",
        },
    }
    _write_json("audit.json", payload)


def _parse_sensitivity_grid() -> list[dict[str, Any]]:
    text = (ROOT / "reports" / "label-sensitivity.md").read_text(encoding="utf-8")
    section = text.split("## Вся сетка", 1)[1]
    rows: list[dict[str, Any]] = []
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) != GRID_COLS or not re.fullmatch(r"\d+", parts[0]):
            continue
        sell = float(parts[4])
        neutral = float(parts[5])
        buy = float(parts[6])
        day_min = float(parts[11])
        tercile_min = float(parts[13])
        passes = (
            sell >= MIN_SIDE_SHARE
            and buy >= MIN_SIDE_SHARE
            and day_min >= MIN_SLICE_SIDE_SHARE
            and tercile_min >= MIN_SLICE_SIDE_SHARE
        )
        rows.append(
            {
                "horizon": int(parts[0]),
                "k": float(parts[1]),
                "rho": float(parts[2]),
                "min_duration": int(parts[3]),
                "sell": round(sell * 100, 1),
                "neutral": round(neutral * 100, 1),
                "buy": round(buy * 100, 1),
                "defined_share": round(float(parts[7]) * 100, 1),
                "run_median_buy": float(parts[8]),
                "run_median_sell": float(parts[9]),
                "switches_per_1000": round(float(parts[10]), 1),
                "day_min_side": round(day_min * 100, 1),
                "day_std_buy": round(float(parts[12]) * 100, 2),
                "tercile_min_side": round(tercile_min * 100, 1),
                "passes": passes,
            }
        )
    return rows


def _export_labeling() -> None:
    grid = _parse_sensitivity_grid()
    fschema = _read_json(ROOT / "manifests" / "feature-schema.json")
    ldef = _read_json(ROOT / "manifests" / "label-definition.json")["tasks"]["direction_state/1m"]

    groups_order = fschema["groups"]
    groups: list[dict[str, Any]] = []
    for g in groups_order:
        items = [
            {"name": f["name"], "description": f["description"], "lookback": f["lookback"]}
            for f in fschema["features"]
            if f["group"] == g
        ]
        groups.append({"group": g, "count": len(items), "features": items})

    # Реальный 300-минутный срез ARB (26 окт 2026) с предрасчётом меток для всех 54 точек сетки
    df = pq.read_table(
        ROOT / "data" / "interim" / "clean" / "v1" / f"{LABEL_SYMBOL}.parquet",
    ).to_pandas()
    ts_utc = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    # Запас 120 баров до и 30 после, чтобы внутри окна не было NA от прогрева и горизонта
    full_mask = (ts_utc >= "2026-10-26T06:00:00Z") & (ts_utc <= "2026-10-26T14:30:00Z")
    work = df.loc[full_mask].reset_index(drop=True)
    view_mask = (
        pd.to_datetime(work["timestamp"], unit="ms", utc=True) >= "2026-10-26T08:00:00Z"
    ) & (pd.to_datetime(work["timestamp"], unit="ms", utc=True) < "2026-10-26T13:00:00Z")
    view_idx = np.flatnonzero(view_mask.to_numpy())
    view_df = work.iloc[view_idx]

    candles = [
        {
            "time": _ts_ms(r.timestamp) // 1000,
            "open": round(float(r.open), 6),
            "high": round(float(r.high), 6),
            "low": round(float(r.low), 6),
            "close": round(float(r.close), 6),
            "volume": round(float(r.volume), 2),
        }
        for r in view_df.itertuples()
    ]

    # Предрасчёт меток для всех 54 комбинаций сетки на этом 5-часовом срезе
    labels_by_key: dict[str, list[int | None]] = {}
    for pt in grid:
        cfg = DirectionStateLabelerConfig(
            kind="direction_state",
            horizon=pt["horizon"],
            vol_window=60,
            k=pt["k"],
            delta_min_bps=5.0,
            rho=pt["rho"],
            alpha=0.5,
            min_duration=pt["min_duration"],
            label_version="grid",
        )
        res = build_direction_labels(work, cfg)
        vals = res["label"].iloc[view_idx].tolist()
        key = f"{pt['horizon']}_{pt['k']}_{pt['rho']}_{pt['min_duration']}"
        labels_by_key[key] = [None if pd.isna(v) else int(v) for v in vals]

    payload = {
        "symbol": LABEL_SYMBOL,
        "slice_label": "2026-10-26 08:00–13:00 UTC (300 минут)",
        "selected": {"horizon": 15, "k": 0.5, "rho": 0.6, "min_duration": 3},
        "v1": {"horizon": 10, "k": 0.5, "rho": 0.7, "min_duration": 3},
        "params": ldef["params"],
        "purge_bars": ldef["purge_bars"],
        "label_available_offset_min": int(ldef["label_available_offset_ms"]) // 60000,
        "excluded_counts": ldef["excluded_counts"],
        "grid": grid,
        "candles": candles,
        "labels_by_key": labels_by_key,
        "feature_schema": {
            "version": fschema["version"],
            "n_features": fschema["n_features"],
            "window_size": fschema["window_size"],
            "lookback": fschema["lookback"],
            "rd_lag_bars": fschema["rd_lag_bars"],
            "schema_hash": fschema["schema_hash"],
            "dtype": fschema["dtype"],
            "groups": groups,
        },
    }
    _write_json("labeling.json", payload)


def _export_ml() -> None:
    split = _read_json(ROOT / "manifests" / "split-manifest.json")
    journal = _read_json(ROOT / "reports" / "test-access-log.json")
    mc = _read_json(ROOT / "reports" / "model-comparison.json")
    ab = _read_json(ROOT / "reports" / "ablation.json")

    journal_notes = [
        (
            "Первая финальная оценка ранней модели без лага rd_value "
            "(macro-F1 0.5090 — верхняя граница)."
        ),
        (
            "Пересборка отчёта той же модели без изменений для добавления среза "
            "«вне universe» (94 монеты)."
        ),
        (
            "После обнаружения опережения rd_value на train: оценка финальной модели "
            "с лагом 5 баров (0.4057)."
        ),
        (
            "Отчётный прогон по просьбе заказчика: сравнение shipped (0.4057) и "
            "no_rd (0.3406) на тех же строках + границы RD."
        ),
    ]
    journal_entries = []
    for idx, entry in enumerate(journal["entries"]):
        journal_entries.append(
            {
                "index": idx + 1,
                "accessed_at": entry["accessed_at"],
                "model": entry["model"],
                "code_version": entry["code_version"][:12],
                "compared": entry.get("compared", []),
                "note": journal_notes[idx] if idx < len(journal_notes) else "",
            }
        )

    zoo_rows = []
    for r in mc["rows"]:
        mr = r.get("minus_reference")
        zoo_rows.append(
            {
                "name": r["name"],
                "kind": r["kind"],
                "macro_f1": _clean_float(r["macro_f1"], 4),
                "ci_low": _clean_float(r["ci_low"], 4),
                "ci_high": _clean_float(r["ci_high"], 4),
                "diff": _clean_float(mr["point"], 4) if mr else None,
                "diff_low": _clean_float(mr["low"], 4) if mr else None,
                "diff_high": _clean_float(mr["high"], 4) if mr else None,
                "verdict": mr.get("verdict") if mr else "reference",
                "false_per_1000": _clean_float(r["false_per_1000"], 2),
                "latency_p95_ms": _clean_float(r["latency_p95_ms"], 3),
                "train_seconds": _clean_float(r["train_seconds"], 1),
                "runtime_dep_mb": _clean_float(r["runtime_dependency_mb"], 1),
                "model_bytes": r.get("model_bytes"),
                "trees": r.get("best_iteration"),
                "safe_serialization": r["safe_serialization"],
                "deterministic": r["deterministic"],
                "ece": _clean_float(r["ece"], 4),
            }
        )

    ablation_rows = []
    for r in ab["rows"]:
        ablation_rows.append(
            {
                "name": r["name"],
                "macro_f1": _clean_float(r["macro_f1"], 4),
                "ci_low": _clean_float(r["ci_low"], 4),
                "ci_high": _clean_float(r["ci_high"], 4),
                "delta_vs_ref": _clean_float(r["delta_vs_reference"], 4),
                "minus_rule": _clean_float(r["minus_rule_based"], 4),
                "minus_rule_low": _clean_float(r["minus_rule_based_low"], 4),
                "minus_rule_high": _clean_float(r["minus_rule_based_high"], 4),
                "false_per_1000": _clean_float(r["false_per_1000"], 2),
                "missed_share": _clean_float(r["missed_share"] * 100, 1),
                "features": r["n_features"],
                "note": r["note"],
            }
        )

    payload = {
        "split": {
            "frozen_at": split.get("frozen_at", "2026-12-13T12:14:04.565Z"),
            "purge_bars": split["purge"]["bars"],
            "embargo_bars": split["embargo"]["bars"],
            "universe_symbols": split["universe_symbols"],
            "parts": [
                {
                    "name": "train",
                    "period": "2026-10-01 .. 2026-10-15",
                    "days": 15,
                    "examples": 3100169,
                    "color": "#58a6ff",
                },
                {
                    "name": "gap (16 окт)",
                    "period": "2026-10-16",
                    "days": 1,
                    "examples": 0,
                    "color": "#30363d",
                },
                {
                    "name": "val",
                    "period": "2026-10-17 .. 2026-10-21",
                    "days": 5,
                    "examples": 1003383,
                    "color": "#d29922",
                },
                {
                    "name": "test (holdout)",
                    "period": "2026-10-22 .. 2026-10-27",
                    "days": 6,
                    "examples": 1184955,
                    "color": "#3fb950",
                },
            ],
        },
        "journal": journal_entries,
        "model_zoo": zoo_rows,
        "ablation": ablation_rows,
    }
    _write_json("ml.json", payload)


def _export_results(ev: dict[str, Any]) -> None:
    ea = _read_json(ROOT / "reports" / "error-analysis.json")
    models = ev["models"]
    by_name = {row["name"]: row for row in ev["comparison"]}
    comp_nord = ev["compared"][0]

    order = [
        ("majority", "majority (всегда NEUTRAL)"),
        ("rule_rd", "rd rule (правило на RD, лаг 5)"),
        ("rule_based", "rule-based (зеркало разметчика)"),
        ("stratified", "stratified random"),
        ("model_raw", "LightGBM (сырой argmax)"),
        ("model", "LightGBM (полная голова)"),
    ]
    predictors = []
    for key, label in order:
        row = by_name[key]
        predictors.append(
            {
                "key": key,
                "label": label,
                "macro_f1": _clean_float(row["macro_f1"], 4),
                "ci_low": _clean_float(row["ci_low"], 4),
                "ci_high": _clean_float(row["ci_high"], 4),
                "balanced_acc": _clean_float(row["balanced_accuracy"], 4),
                "mcc": _clean_float(row["mcc"], 4),
                "log_loss": _clean_float(row.get("log_loss"), 4),
                "false_per_1000": _clean_float(row["false_per_1000"], 2),
                "delay_median": _clean_float(row.get("delay_median"), 1),
                "missed_pct": _clean_float(
                    None if row.get("missed_share") is None else row["missed_share"] * 100, 1
                ),
            }
        )
    # Вставляем no_rd сразу перед model_raw для полноты сравнения
    predictors.insert(
        4,
        {
            "key": "no_rd",
            "label": "LightGBM без RD (no_rd)",
            "macro_f1": _clean_float(comp_nord["macro_f1"], 4),
            "ci_low": _clean_float(comp_nord["ci"]["low"], 4),
            "ci_high": _clean_float(comp_nord["ci"]["high"], 4),
            "balanced_acc": _clean_float(comp_nord["classification"]["balanced_accuracy"], 4),
            "mcc": _clean_float(comp_nord["classification"]["mcc"], 4),
            "log_loss": _clean_float(comp_nord["classification"].get("log_loss"), 4),
            "false_per_1000": _clean_float(comp_nord["false_per_1000"], 2),
            "delay_median": None,
            "missed_pct": None,
        },
    )

    m_cls = models["model"]["classification"]
    per_class = []
    for cname in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD"):
        c = m_cls["per_class"][cname]
        per_class.append(
            {
                "name": cname,
                "precision": _clean_float(c["precision"], 4),
                "recall": _clean_float(c["recall"], 4),
                "f1": _clean_float(c["f1"], 4),
                "support": int(c["support"]),
            }
        )

    def _merge_period(period_key: str) -> list[dict[str, Any]]:
        p = ev["periods"][period_key]
        by_label: dict[str, dict[str, Any]] = {}
        for pred_name in ("majority", "rule_based", "model"):
            if pred_name not in p:
                continue
            for seg in p[pred_name]["segments"]:
                lbl = seg["label"]
                row = by_label.setdefault(lbl, {"segment": lbl, "rows": int(seg["size"])})
                row[pred_name] = _clean_float(seg["value"], 4)
        return list(by_label.values())

    rd_b_shipped = {
        s["label"]: {"value": _clean_float(s["value"], 4), "rows": int(s["size"])}
        for s in comp_nord["rd_boundary"]["model"]["segments"]
    }
    rd_b_nord = {
        s["label"]: _clean_float(s["value"], 4)
        for s in comp_nord["rd_boundary"]["no_rd"]["segments"]
    }
    rd_boundary = [
        {
            "segment": lbl,
            "rows": rd_b_shipped[lbl]["rows"],
            "model": rd_b_shipped[lbl]["value"],
            "no_rd": rd_b_nord[lbl],
        }
        for lbl in ("inside", "other_4h", "midnight")
    ]

    reliability = [
        {
            "bin": f"{b['lower']:.1f}–{b['upper']:.1f}",
            "rows": int(b["count"]),
            "confidence": _clean_float(b["mean_confidence"], 4),
            "accuracy": _clean_float(b["accuracy"], 4),
        }
        for b in models["model"]["reliability"]["bins"]
        if b["count"] > 0
    ]

    boundary_errors = [
        {
            "key": row["key"],
            "share_pct": round(row["share"] * 100, 1),
            "error_rate_pct": round(row["error_rate"] * 100, 1),
            "error_share_pct": round(row["error_share"] * 100, 1),
            "miss_pct": round(row["miss"] * 100, 1),
            "false_alarm_pct": round(row["false_alarm"] * 100, 1),
        }
        for row in ea["val"]["tables"]["boundary"]
        if row["key"] != "no change in run"
    ]

    out_u = ev["outside_universe"]
    payload = {
        "predictors": predictors,
        "confusion": m_cls["confusion"],
        "confusion_norm": [
            [round(float(x), 3) for x in row] for row in m_cls["confusion_normalized"]
        ],
        "per_class": per_class,
        "by_day": _merge_period("day"),
        "by_liquidity": _merge_period("liquidity"),
        "by_sigma": _merge_period("sigma"),
        "rd_boundary": rd_boundary,
        "reliability": reliability,
        "ece": _clean_float(models["model"]["reliability"]["ece"], 4),
        "abstention_pct": round(float(models["model"]["abstention_share"]) * 100, 1),
        "outside_universe": {
            "symbols": int(out_u["symbols"]),
            "rows": int(out_u["rows"]),
            "model_f1": _clean_float(out_u["scores"]["model"]["macro_f1"], 4),
            "model_ci_low": _clean_float(out_u["scores"]["model"]["ci_low"], 4),
            "model_ci_high": _clean_float(out_u["scores"]["model"]["ci_high"], 4),
            "rule_f1": _clean_float(out_u["scores"]["rule_based"]["macro_f1"], 4),
            "diff_point": _clean_float(out_u["model_minus_rule_based"]["point"], 4),
        },
        "error_summary": {
            "neutral_vs_event_pct": round(
                ea["test"]["error_types"]["model"]["neutral_share"] * 100, 1
            ),
            "wrong_sign_pct": round(
                ea["test"]["error_types"]["model"]["wrong_sign_share"] * 100, 1
            ),
            "hit_pct": round(ea["test"]["error_types"]["model"]["hit"] * 100, 1),
            "miss_pct": round(ea["test"]["error_types"]["model"]["miss"] * 100, 1),
            "false_alarm_pct": round(ea["test"]["error_types"]["model"]["false_alarm"] * 100, 1),
            "boundary_errors_val": boundary_errors,
        },
    }
    _write_json("results.json", payload)


def _export_test_candles() -> None:
    tp = pq.read_table(
        RUN_DIR / "test_predictions.parquet",
        filters=[("symbol", "in", list(TEST_SYMBOLS))],
    ).to_pandas()

    # Непрерывный 360-минутный блок из test за 26 окт (06:00..12:00 UTC) + 64 бара прогрева
    start_ms = int(pd.Timestamp("2026-10-26T05:00:00Z").value // 1_000_000)
    end_ms = int(pd.Timestamp("2026-10-26T12:00:00Z").value // 1_000_000)

    symbols_out: dict[str, Any] = {}
    for sym in TEST_SYMBOLS:
        cl_path = ROOT / "data" / "interim" / "clean" / "v1" / f"{sym}.parquet"
        if not cl_path.exists():
            continue
        cl = pq.read_table(
            cl_path,
            columns=["timestamp", "rd_value", "open", "high", "low", "close", "volume"],
        ).to_pandas()
        cl["ts_ms"] = cl["timestamp"].astype("datetime64[ms, UTC]").astype("int64")
        cl = cl[(cl["ts_ms"] >= start_ms) & (cl["ts_ms"] < end_ms)].sort_values("ts_ms")
        # Гарантируем строгую минутную непрерывность
        if len(cl) < MIN_CONTIGUOUS_BARS:
            continue
        diffs = np.diff(cl["ts_ms"].to_numpy())
        if not np.all(diffs == MINUTE_MS):
            # Берём самый длинный непрерывный отрезок внутри окна
            breaks = np.flatnonzero(diffs != MINUTE_MS) + 1
            runs = np.split(np.arange(len(cl)), breaks)
            best = max(runs, key=len)
            cl = cl.iloc[best]

        sub_tp = tp[tp["symbol"] == sym].set_index("timestamp_ms")
        bars = []
        for r in cl.itertuples():
            ts = int(r.ts_ms)
            pred_row = sub_tp.loc[ts] if ts in sub_tp.index else None
            if isinstance(pred_row, pd.DataFrame):
                pred_row = pred_row.iloc[0]
            bars.append(
                {
                    "ts": ts,
                    "time": ts // 1000,
                    "rd": round(float(r.rd_value), 6),
                    "open": round(float(r.open), 6),
                    "high": round(float(r.high), 6),
                    "low": round(float(r.low), 6),
                    "close": round(float(r.close), 6),
                    "volume": round(float(r.volume), 4),
                    "label": None if pred_row is None else int(pred_row["label"]),
                    "pred": None if pred_row is None else int(pred_row["model"]),
                    "p_sell": None if pred_row is None else round(float(pred_row["p_sell"]), 4),
                    "p_neutral": None
                    if pred_row is None
                    else round(float(pred_row["p_neutral"]), 4),
                    "p_buy": None if pred_row is None else round(float(pred_row["p_buy"]), 4),
                }
            )
        symbols_out[sym] = {
            "symbol": sym,
            "count": len(bars),
            "bars": bars,
        }

    _write_json(
        "test_candles.json",
        {
            "period": "2026-10-26 UTC (test)",
            "symbols": list(symbols_out.keys()),
            "data": symbols_out,
        },
    )


def _export_paper_trading() -> None:
    """Копирует нужные для web срезы отчёта paper trading; числа здесь не пересчитываются."""
    rep = _read_json(ROOT / "reports" / "paper-trading.json")
    cfg = rep["config"]
    parts: dict[str, Any] = {}
    for name, part in rep["parts"].items():
        eq = part["equity"]
        parts[name] = {
            "window": part["window"],
            "days": part["days"],
            "symbols": part["symbols"],
            "bars": part["bars"],
            "prediction_rows": part["prediction_rows"],
            "step_min": eq["step_min"],
            "ts_ms": eq["ts_ms"],
            "curves": eq["curves"],
            "results": part["results"],
            "paired": part["paired"],
            "rule_based": part["rule_based"],
            "per_symbol_bps": {
                delay: {
                    strat: {sym: by_sym[sym] for sym in TEST_SYMBOLS if sym in by_sym}
                    for strat, by_sym in strategies.items()
                }
                for delay, strategies in part["per_symbol_bps"].items()
            },
        }
    _write_json(
        "paper.json",
        {
            "disclaimer": rep["disclaimer"],
            "config": {
                "cost_grid_bps": cfg["cost_grid_bps"],
                "entry_delay_bars": cfg["entry_delay_bars"],
                "fee_bps": cfg["fee_bps"],
                "slippage_bps": cfg["slippage_bps"],
                "alpha": cfg["alpha"],
            },
            "config_sha256": rep["config_sha256"],
            "parts": parts,
        },
    )


def _export_fixtures() -> None:
    fw = ROOT / "fixtures" / "windows"
    # Читаем реальные фикстуры как text/JSON для кнопок сценариев экрана 6
    scenarios: dict[str, Any] = {}
    for name in ("warmup", "stale", "gap_bounds", "unclosed_bar", "wrong_shape"):
        scenarios[name] = _read_json(fw / f"{name}.json")
    # Фикстура с NaN — нестандартный JSON с голым NaN, передаём сырой строкой
    nan_raw = (fw / "nan.json").read_text(encoding="utf-8")
    # Пример неверной версии контракта из contracts/examples/error_schema.json
    wrong_contract = _read_json(ROOT / "contracts" / "examples" / "error_schema.json")["input"]
    _write_json(
        "fixtures.json",
        {
            "scenarios": scenarios,
            "nan_raw": nan_raw,
            "wrong_contract": wrong_contract,
        },
    )


def main() -> None:
    ev = _read_json(RUN_DIR / "evaluation.json")
    _export_overview(ev)
    _export_audit()
    _export_labeling()
    _export_ml()
    _export_results(ev)
    _export_test_candles()
    _export_paper_trading()
    _export_fixtures()


if __name__ == "__main__":
    main()
