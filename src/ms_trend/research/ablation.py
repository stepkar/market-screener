"""Ablation модели направления на 1m по val: ``ms-trend research ablation``.

Каждый вариант берёт task-конфиг и подменяет в нём отдельные поля. Модель обучается заново через
``run_train`` и оценивается на val через ``run_evaluation``: тот же сплит, разметка, бейзлайны,
калибровка и подбор постобработки, что и у базовой модели. Часть test при этом не читается.

* Вариант с изменённым набором признаков собирает свою матрицу признаков (только символы universe)
  в ``<work>/<name>/features`` и удаляет её после завершения, если не указано сохранять.
* Завершённый вариант пишет ``<work>/<name>/result.json`` с ключом по хэшу всех входных данных,
  поэтому прерванный прогон продолжается с места остановки, а при изменении входов пересчитывается.
* Итоговая сводка (``rows`` + ``note``) — таблица, которую ``evaluate --final --ablation`` вставляет
  в отчёт; в ней собраны все завершённые варианты в порядке :func:`default_variants`.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import yaml

from ms_trend.core.config import (
    FeatureSetConfig,
    TaskConfig,
    config_hash,
    load_config,
    load_symbols_file,
)
from ms_trend.core.errors import ConfigError
from ms_trend.data.derived_manifest import sha256_file
from ms_trend.evaluate import EvaluateRequest, run_evaluation
from ms_trend.features.store import DEFAULT_CHUNK_SIZE, build_feature_dataset
from ms_trend.features.window import GROUP_ORDER, feature_names
from ms_trend.reports import rd_reading, render_ablation
from ms_trend.train import TrainRequest, run_train

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from ms_trend.workflow import DataPaths

ABLATION_VERSION: Final = 1
REFERENCE: Final = "reference"
RD_LAGS: Final = (0, 1, 2, 5)
RESULT_NAME: Final = "result.json"
ETA_PRIOR_S: Final = 240.0
"""Секунд на вариант для оценки ETA до первого завершённого прогона (реальные данные, M-CPU)."""
_RD: Final = "rd_value"
_TIME: Final = "time"


@dataclass(frozen=True)
class Variant:
    """Поля task-конфига, переопределяемые вариантом.

    ``features`` переопределяет ключи набора признаков. ``params`` объединяется с параметрами
    модели или заменяет их полностью, если ``model_kind`` меняет тип модели.
    """

    name: str
    note: str
    features: dict[str, Any] = field(default_factory=dict)
    model_kind: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    calibration: str = "temperature"


@dataclass(frozen=True)
class AblationRequest:
    """Входные параметры :func:`run_ablation`; ``paths`` относятся к базовому конфигу."""

    config: Path
    split_config: Path
    labeler_config: Path
    paths: DataPaths
    work_dir: Path
    out_json: Path
    out_md: Path
    n_boot: int = 100
    only: tuple[str, ...] = ()
    keep_features: bool = False
    chunk_size: int = DEFAULT_CHUNK_SIZE


def _ordered(groups: Sequence[str]) -> list[str]:
    return [g for g in GROUP_ORDER if g in set(groups)]


def default_variants(base: TaskConfig) -> tuple[Variant, ...]:
    """База, лаг и удаление rd, время суток, исключение по группе, модель и калибровка."""
    groups = base.features.groups
    lag = base.features.rd_lag_bars
    out = [Variant(REFERENCE, "task config as committed")]
    out += [
        Variant(f"rd_lag_{k}", f"rd block {k} bars in the past", features={"rd_lag_bars": k})
        for k in RD_LAGS
        if k != lag
    ]
    if _RD in groups:
        without = [g for g in groups if g != _RD]
        out.append(
            Variant(
                "no_rd",
                "without the rd_value group (it also holds minutes since midnight)",
                features={"groups": _ordered(without), "rd_lag_bars": 0},
            )
        )
        if _TIME not in groups:
            out.append(
                Variant(
                    "no_rd_time",
                    "without rd_value, with the time-of-day group",
                    features={
                        "groups": _ordered([*without, _TIME]),
                        "include_time": True,
                        "rd_lag_bars": 0,
                    },
                )
            )
    if _TIME not in groups:
        out.append(
            Variant(
                "time",
                "plus the time-of-day group",
                features={"groups": _ordered([*groups, _TIME]), "include_time": True},
            )
        )
    out += [
        Variant(
            f"minus_{g}",
            f"without the {g} group",
            features={"groups": _ordered([x for x in groups if x != g])},
        )
        for g in groups
        if g not in {_RD, _TIME} and len(groups) > 1
    ]
    seed = base.model.params.get("seed", 0)
    if base.model.kind != "logreg":
        out.append(
            Variant(
                "logreg",
                "logistic regression on the same features",
                model_kind="logreg",
                params={"seed": seed},
            )
        )
    if base.model.kind == "lightgbm":
        out.append(
            Variant(
                "lgbm_2000",
                "up to 2000 trees (early stopping on val)",
                params={"n_estimators": 2000},
            )
        )
    out.append(
        Variant("isotonic", "isotonic calibration instead of temperature", calibration="isotonic")
    )
    return tuple(out)


def variant_task(base: TaskConfig, variant: Variant) -> TaskConfig:
    """Базовый конфиг с правками ``variant``; изменённый набор признаков получает свою версию."""
    data = base.model_dump(mode="json")
    features = {**data["features"], **variant.features}
    if features != data["features"]:
        probe = FeatureSetConfig.model_validate(features)
        features["version"] = f"{base.features.version}-abl-{config_hash(probe)[:10]}"
    model = dict(data["model"])
    if variant.model_kind is not None:
        model["kind"] = variant.model_kind
        model["params"] = dict(variant.params)
    else:
        model["params"] = {**model["params"], **variant.params}
    try:
        return TaskConfig.model_validate({**data, "features": features, "model": model})
    except ValueError as exc:
        msg = f"variant {variant.name}: {exc}"
        raise ConfigError(msg) from exc


def select(variants: Sequence[Variant], only: Sequence[str]) -> list[Variant]:
    """Варианты из ``only`` (все, если пусто) в порядке по умолчанию."""
    known = {v.name for v in variants}
    unknown = sorted(set(only) - known)
    if unknown:
        msg = f"unknown ablation variants {unknown}; known: {sorted(known)}"
        raise ConfigError(msg)
    return [v for v in variants if not only or v.name in only]


def _key(request: AblationRequest, task: TaskConfig, variant: Variant) -> str:
    paths = request.paths
    inputs = {
        "clean_manifest": paths.clean_manifest,
        "labels_manifest": paths.labels_manifest,
        "features_manifest": paths.features_manifest,
        "universe": paths.universe,
        "split_manifest": paths.split_manifest,
        "split_config": request.split_config,
        "labeler_config": request.labeler_config,
    }
    payload = {
        "version": ABLATION_VERSION,
        "task": config_hash(task),
        "calibration": variant.calibration,
        "n_boot": request.n_boot,
        "inputs": {
            name: sha256_file(p) if p is not None and p.is_file() else None
            for name, p in inputs.items()
        },
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_result(path: Path, key: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    row = doc.get("row")
    return row if doc.get("key") == key and isinstance(row, dict) else None


def _row(
    variant: Variant, task: TaskConfig, report: dict[str, Any], metrics: dict[str, Any]
) -> dict[str, Any]:
    comp = {r["name"]: r for r in report["comparison"]}
    model, raw, rule = comp["model"], comp["model_raw"], comp["rule_based"]
    diff = report["significance"]["model_minus_rule_based"]
    post = metrics.get("head_fit", {}).get("postprocess", {})
    return {
        "name": variant.name,
        "note": variant.note,
        "macro_f1": model["macro_f1"],
        "ci_low": model["ci_low"],
        "ci_high": model["ci_high"],
        "false_per_1000": model["false_per_1000"],
        "missed_share": model["missed_share"],
        "abstention_share": model["abstention_share"],
        "raw_macro_f1": raw["macro_f1"],
        "raw_false_per_1000": raw["false_per_1000"],
        "rule_based_macro_f1": rule["macro_f1"],
        "minus_rule_based": diff["point"],
        "minus_rule_based_low": diff["low"],
        "minus_rule_based_high": diff["high"],
        "verdict": diff["verdict"],
        "best_iteration": metrics.get("best_iteration"),
        "constraint_met": post.get("constraint_met"),
        "postprocess": post.get("params"),
        "rows_scored": report["data"]["rows_scored"],
        "n_features": len(feature_names(task.features)),
        "features": {
            "version": task.features.version,
            "groups": list(task.features.groups),
            "rd_lag_bars": task.features.rd_lag_bars,
            "include_time": task.features.include_time,
        },
        "model_kind": task.model.kind,
        "calibration": variant.calibration,
        "model": report["model"]["version"],
    }


def _run_variant(  # noqa: PLR0913, PLR0917  # явный контекст одного варианта
    request: AblationRequest,
    base: TaskConfig,
    variant: Variant,
    symbols: Sequence[str] | None,
    log: Callable[[str], None],
    tag: str,
) -> dict[str, Any]:
    task = variant_task(base, variant)
    vdir = request.work_dir / variant.name
    key = _key(request, task, variant)
    result_path = vdir / RESULT_NAME
    done = _read_result(result_path, key)
    if done is not None:
        log(f"{tag} {variant.name}: done before, macro-F1 {done['macro_f1']:.4f} (skipped)")
        return done
    started = time.monotonic()
    vdir.mkdir(parents=True, exist_ok=True)
    config = vdir / "task.yaml"
    config.write_text(
        yaml.safe_dump(task.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    paths, built = request.paths, None
    if task.features != base.features:
        built = vdir / "features"
        manifest = vdir / "features-manifest.json"
        log(f"{tag} {variant.name}: features {task.features.version}")
        build_feature_dataset(
            request.paths.clean_dir,
            out_root=built,
            manifest_out=manifest,
            schema_out=vdir / "feature-schema.json",
            config=task.features,
            clean_manifest=request.paths.clean_manifest,
            symbols=symbols,
            chunk_size=request.chunk_size,
        )
        log(f"{tag} {variant.name}: features done in {time.monotonic() - started:.0f} s")
        paths = dataclasses.replace(paths, features_root=built, features_manifest=manifest)
    try:
        log(f"{tag} {variant.name}: train")
        stage = time.monotonic()
        trained = run_train(
            TrainRequest(
                config=config,
                paths=paths,
                artifacts_dir=request.work_dir / "artifacts",
                runs_dir=request.work_dir / "runs",
                split_config=request.split_config,
                labeler_config=request.labeler_config,
                require_frozen=True,
                calibration=variant.calibration,
            )
        )
        log(
            f"{tag} {variant.name}: train done in {time.monotonic() - stage:.0f} s "
            f"(trees {trained.metrics.get('best_iteration')})"
        )
        log(f"{tag} {variant.name}: evaluate on val")
        stage = time.monotonic()
        evaluated = run_evaluation(
            EvaluateRequest(
                config=config,
                paths=paths,
                artifacts_dir=request.work_dir / "artifacts",
                runs_dir=request.work_dir / "runs",
                reports_dir=vdir / "reports",
                model=trained.version,
                part="val",
                split_config=request.split_config,
                labeler_config=request.labeler_config,
                require_frozen=True,
                n_boot=request.n_boot,
            )
        )
    finally:
        if built is not None and not request.keep_features:
            shutil.rmtree(built, ignore_errors=True)
    log(f"{tag} {variant.name}: evaluate done in {time.monotonic() - stage:.0f} s")
    row = _row(variant, task, evaluated.report, dict(trained.metrics))
    row["seconds"] = round(time.monotonic() - started, 1)
    result_path.write_text(
        json.dumps({"key": key, "row": row}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    log(
        f"{tag} {variant.name}: macro-F1 {row['macro_f1']:.4f} "
        f"(model - rule_based {row['minus_rule_based']:+.4f}) in {row['seconds']:.0f} s"
    )
    return row


def summarize(
    variants: Sequence[Variant], rows: dict[str, dict[str, Any]], n_boot: int
) -> dict[str, Any]:
    """Строки завершённых вариантов в порядке по умолчанию, дельты к reference и примечание."""
    ordered = [dict(rows[v.name]) for v in variants if v.name in rows]
    ref = rows.get(REFERENCE)
    for row in ordered:
        row["delta_vs_reference"] = None if ref is None else row["macro_f1"] - ref["macro_f1"]
    note = (
        "DEVELOPMENT numbers on val (the part used for early stopping, calibration and "
        "thresholds). Every variant is retrained from scratch with the same split, labels, "
        f"baselines and post-processing search; CI: panel bootstrap, {n_boot} resamples of "
        "60-minute calendar blocks. Variants whose rd lag changes the usable window positions "
        "are scored on slightly different rows (`rows_scored`). " + rd_reading(ordered)
    )
    return {
        "ablation_version": ABLATION_VERSION,
        "part": "val",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "reference": REFERENCE,
        "rows": ordered,
        "note": note,
    }


def _duration(seconds: float) -> str:
    minutes, sec = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{sec:02d}"


def run_ablation(request: AblationRequest, log: Callable[[str], None]) -> dict[str, Any]:
    """Прогнать выбранные варианты (пропуская готовые) и записать сводку в JSON и Markdown."""
    base = load_config(request.config, TaskConfig)
    variants = default_variants(base)
    chosen = select(variants, request.only)
    symbols = None if request.paths.universe is None else load_symbols_file(request.paths.universe)
    rows: dict[str, dict[str, Any]] = {}
    started = time.monotonic()
    spent: list[float] = []

    def stamped(line: str) -> None:
        clock = dt.datetime.now().astimezone().strftime("%H:%M:%S")
        log(f"{clock} +{_duration(time.monotonic() - started)} {line}")

    for i, variant in enumerate(chosen, start=1):
        tick = time.monotonic()
        row = _run_variant(request, base, variant, symbols, stamped, f"[{i}/{len(chosen)}]")
        rows[variant.name] = row
        if "seconds" in row and time.monotonic() - tick > 1.0:
            spent.append(time.monotonic() - tick)
        left = len(chosen) - i
        if left:
            per = sum(spent) / len(spent) if spent else ETA_PRIOR_S
            stamped(f"{i}/{len(chosen)} done, {left} left, ETA ~{_duration(per * left)}")
    for variant in variants:
        if variant.name not in rows:
            done = _read_result(
                request.work_dir / variant.name / RESULT_NAME,
                _key(request, variant_task(base, variant), variant),
            )
            if done is not None:
                rows[variant.name] = done
    summary = summarize(variants, rows, request.n_boot)
    request.out_json.parent.mkdir(parents=True, exist_ok=True)
    request.out_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    request.out_md.parent.mkdir(parents=True, exist_ok=True)
    request.out_md.write_text(
        "# Ablation: direction_state / 1m (val)\n\n"
        f"_Generated by `ms-trend research ablation` at {summary['generated_at']}._\n\n"
        + render_ablation(summary),
        encoding="utf-8",
        newline="\n",
    )
    return summary
