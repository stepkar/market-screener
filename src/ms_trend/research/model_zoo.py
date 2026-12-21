"""Model zoo на val: ``ms-trend research model-zoo``. Меняется только алгоритм, остальное едино.

Каждый кандидат обучается на train, останавливается по val, калибруется и настраивается на
непересекающихся кусках val и оценивается на val через ОДИН путь (``train_direction`` ->
``fit_head`` -> ``DirectionHead.predict_matrix`` -> ``evaluate_direction``): тот же сплит, метки,
universe, признаки (``window_v1`` v2, rd lag 5), ``train_stride``, балансировка весов классов,
калибровка, подбор постобработки и bootstrap, что и у закоммиченной LightGBM-модели. Метки и
признаки test не загружаются никогда: читаются только строки train+val и val, а журнал доступа к
test сверяется с исходным дайджестом (изменение вызывает ошибку). Единственное место, где
открываются чистые бары за пределами val — замер latency: каждый символ обрезается по ``val_end``
до построения окон, и проверяется, что метки конца окон лежат в [train_end, val_end).

* **Равный бюджет подбора.** Каждый алгоритм получает сетку до ``GRID_SIZE`` конфигов
  (``learner_grid``; документируется в отчёте). Первый конфиг LightGBM — закоммиченный. Для
  алгоритма выбирается конфиг с лучшим val macro-F1 среди тех, чья постобработка уложилась в лимит
  ложных переключений (если не уложился ни один — с минимумом ложных переключений). Выбор идёт по
  val, который также используется для ранней остановки и настройки головы, поэтому все числа здесь
  — девелоперские и одинаково оптимистичны для всех алгоритмов.
* **Строки таблицы.** По одной строке на алгоритм (выбранный конфиг), ``lightgbm_committed``
  (конфиг 0, контрольная строка: файл модели должен совпадать с активным артефактом LightGBM, если
  он установлен) и два признаковых варианта LightGBM на закоммиченном конфиге: ``lightgbm_no_rd``
  (без группы rd, как в ablation) и ``lightgbm_rd_mask_4h`` (маскирование шага rd на каждой
  4-часовой границе UTC — новая версия признаков).
* **Финальный этап.** Выбранный конфиг переобучается ещё раз для таблицы: повторное обучение даёт
  проверку детерминизма (хэш модели совпадает с поисковым прогоном), wall time, latency через
  ``DirectionHead.predict_windows``, размер модели и предсказания для парного блочного bootstrap CI
  против LightGBM (общие строки, календарные блоки).
* **Кэши.** ``<work>/search/<learner>_<i>/result.json`` (один конфиг) и
  ``<work>/final/<task hash>/`` (``final.json`` и ``pred.npz``) привязаны к хэшу всех зависимостей,
  так что прерванный прогон возобновляется, а при изменении входов пересчитывается. Матрицы
  признаков для вариантов собираются в ``<work>/features-<hash>`` и затем удаляются.
* **Shippable** означает детерминизм, неисполняемый формат модели и загрузчик в
  ``models/artifact.py``. Модели scikit-learn такого формата не имеют: только исследования.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd

from ms_trend.core.config import (
    TaskConfig,
    config_hash,
    load_config,
    load_symbols_file,
)
from ms_trend.core.errors import ConfigError, LeakageError
from ms_trend.data.clean import read_clean
from ms_trend.data.derived_manifest import sha256_file
from ms_trend.data.sampling import build_sample_index
from ms_trend.evaluate import macro_f1
from ms_trend.evaluation.access_log import read_access_log
from ms_trend.evaluation.bootstrap import (
    PANEL_BLOCK_MINUTES,
    panel_bootstrap_ci,
    panel_paired_difference_ci,
)
from ms_trend.evaluation.direction_metrics import evaluate_direction
from ms_trend.features.store import DEFAULT_CHUNK_SIZE, build_feature_dataset
from ms_trend.models.direction_head import DirectionHead
from ms_trend.models.postprocess import contiguous_groups
from ms_trend.models.training import DirectionModel, train_direction
from ms_trend.models.tuning import fit_head
from ms_trend.research.ablation import Variant, variant_task
from ms_trend.workflow import DataPaths, Prepared, load_matrix, load_task, prepare, restrict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from pydantic import JsonValue

    from ms_trend.data.splits import SplitResult
    from ms_trend.models.dataset import DirectionMatrix

ZOO_VERSION: Final = 1
GRID_SIZE: Final = 8
REFERENCE_ROW: Final = "lightgbm"
COMMITTED_ROW: Final = "lightgbm_committed"
SEED: Final = 20_261_210
N_LATENCY_SYMBOLS: Final = 4
N_LATENCY_WINDOWS: Final = 120
N_LATENCY_WARMUP: Final = 10
LOADER_PROBE_ROWS: Final = 256
ETA_PRIOR_S: Final = 300.0
_MB: Final = 1024 * 1024
_CLASS_NAMES: Final = ("SELL_HOLD", "NEUTRAL", "BUY_HOLD")
_ES_ROUNDS_DEFAULT: Final = 50
_N_TREES: Final = 2000
_VERSIONED_LIBRARIES: Final = ("lightgbm", "xgboost", "catboost", "scikit-learn")


@dataclass(frozen=True)
class Learner:
    """Семейство моделей-кандидатов: тип модели, сетка и требования к поставке в прод."""

    name: str
    kind: str
    note: str
    library: str | None
    """Дистрибутив, который пришлось бы добавить в runtime-образ (``None``: свой numpy)."""
    shippable: bool
    safe_format: str
    """``yes`` (текст/JSON, проверка до парсинга), ``binary (not pre-checkable)`` или ``no``."""


SAFE_YES: Final = "yes"
SAFE_BINARY: Final = "binary (not pre-checkable)"
SAFE_NO: Final = "no"

LEARNERS: Final = (
    Learner(
        "lightgbm",
        "lightgbm",
        "reference learner (committed model family)",
        "lightgbm",
        True,
        SAFE_YES,
    ),
    Learner("xgboost", "xgboost", "hist trees, multi:softprob", "xgboost", True, SAFE_YES),
    Learner(
        "catboost", "catboost", "CPU MultiClass, symmetric trees", "catboost", True, SAFE_BINARY
    ),
    Learner(
        "hgb",
        "hgb",
        "scikit-learn HistGradientBoosting; no safe format",
        "scikit-learn",
        False,
        SAFE_NO,
    ),
    Learner(
        "extra_trees",
        "extra_trees",
        "scikit-learn ExtraTrees; no safe format",
        None,
        False,
        SAFE_NO,
    ),
    Learner(
        "logreg",
        "logreg",
        "multinomial logistic regression (numpy inference)",
        None,
        True,
        SAFE_YES,
    ),
)
LEARNER_NAMES: Final = tuple(learner.name for learner in LEARNERS)
VARIANT_NAMES: Final = ("lightgbm_no_rd", "lightgbm_rd_mask_4h")
ROW_NAMES: Final = (*LEARNER_NAMES, COMMITTED_ROW, *VARIANT_NAMES)


def _grid(
    prefix: dict[str, JsonValue], extras: Sequence[dict[str, JsonValue]]
) -> list[dict[str, JsonValue]]:
    return [{**prefix, **extra} for extra in extras]


def zoo_variants(base: TaskConfig) -> tuple[Variant, ...]:
    """Признаковые варианты LightGBM для таблицы (закоммиченный конфиг, другие признаки)."""
    kept = [g for g in base.features.groups if g != "rd_value"]
    return (
        Variant(
            VARIANT_NAMES[0],
            "LightGBM, committed config, without the rd_value group",
            features={"groups": kept, "rd_lag_bars": 0},
        ),
        Variant(
            VARIANT_NAMES[1],
            "LightGBM, committed config, rd step masked at every 4 h UTC boundary",
            features={"rd_mask_hours": 4},
        ),
    )


def learner_grid(
    learner: str, base: TaskConfig, *, size: int = GRID_SIZE
) -> tuple[dict[str, JsonValue], ...]:
    """``size`` (не больше ``GRID_SIZE``) конфигов на выбор алгоритма, начиная с первого.

    Общие параметры имеют единые имена для всех алгоритмов: ``seed`` и ``num_threads`` берутся из
    закоммиченного конфига, ``n_estimators`` — 2000 деревьев с ``early_stopping_rounds`` из
    закоммиченного конфига (для scikit-learn: 500 и 200 деревьев без ранней остановки; для
    логистической регрессии — без них). Между конфигами меняются только гиперпараметры алгоритма.
    """
    if base.model.kind != "lightgbm":
        msg = f"the model zoo needs a LightGBM base config, got {base.model.kind!r}"
        raise ConfigError(msg)
    common: dict[str, JsonValue] = {
        "seed": base.model.params["seed"],
        "num_threads": base.model.params["num_threads"],
    }
    rounds = base.model.params.get("early_stopping_rounds", _ES_ROUNDS_DEFAULT)
    boosted: dict[str, JsonValue] = {
        **common,
        "n_estimators": _N_TREES,
        "early_stopping_rounds": rounds,
        "learning_rate": 0.05,
    }
    grids: dict[str, list[dict[str, JsonValue]]] = {
        "lightgbm": [
            {},
            {"num_leaves": 15},
            {"num_leaves": 63},
            {"min_data_in_leaf": 200},
            {"min_data_in_leaf": 1000},
            {"feature_fraction": 0.7},
            {"lambda_l2": 10.0},
            {"num_leaves": 15, "min_data_in_leaf": 500, "lambda_l2": 10.0},
        ],
        "xgboost": _grid(
            boosted,
            [
                {"max_depth": 6},
                {"max_depth": 4},
                {"max_depth": 8},
                {"max_depth": 6, "min_child_weight": 50.0},
                {"max_depth": 6, "colsample_bytree": 0.7},
                {"max_depth": 6, "reg_lambda": 10.0},
                {"max_depth": 4, "min_child_weight": 100.0, "reg_lambda": 10.0},
                {"max_depth": 6, "gamma": 0.1},
            ],
        ),
        "catboost": _grid(
            boosted,
            [
                {"depth": 6, "l2_leaf_reg": 3.0},
                {"depth": 4, "l2_leaf_reg": 3.0},
                {"depth": 8, "l2_leaf_reg": 3.0},
                {"depth": 6, "l2_leaf_reg": 10.0},
                {"depth": 6, "l2_leaf_reg": 30.0},
                {"depth": 6, "l2_leaf_reg": 3.0, "rsm": 0.7},
                {"depth": 4, "l2_leaf_reg": 10.0},
                {"depth": 6, "l2_leaf_reg": 3.0, "border_count": 64},
            ],
        ),
        "hgb": _grid(
            {**common, "n_estimators": 500, "learning_rate": 0.1},
            [
                {"max_leaf_nodes": 31, "min_samples_leaf": 20},
                {"max_leaf_nodes": 15, "min_samples_leaf": 20},
                {"max_leaf_nodes": 63, "min_samples_leaf": 20},
                {"max_leaf_nodes": 31, "min_samples_leaf": 200},
                {"max_leaf_nodes": 31, "min_samples_leaf": 1000},
                {"max_leaf_nodes": 31, "min_samples_leaf": 200, "l2_regularization": 10.0},
                {"max_leaf_nodes": 15, "min_samples_leaf": 500, "l2_regularization": 10.0},
                {"max_leaf_nodes": 31, "min_samples_leaf": 200, "learning_rate": 0.05},
            ],
        ),
        "extra_trees": _grid(
            {**common, "n_estimators": 200},
            [
                {"min_samples_leaf": 50, "max_features": "sqrt"},
                {"min_samples_leaf": 20, "max_features": "sqrt"},
                {"min_samples_leaf": 200, "max_features": "sqrt"},
                {"min_samples_leaf": 500, "max_features": "sqrt"},
                {"min_samples_leaf": 50, "max_features": 0.5},
                {"min_samples_leaf": 200, "max_features": 0.5},
                {"min_samples_leaf": 50, "max_depth": 16, "max_features": "sqrt"},
                {"min_samples_leaf": 200, "max_depth": 24, "max_features": 0.5},
            ],
        ),
        "logreg": [
            {"seed": common["seed"], "C": c, "max_iter": 300}
            for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
        ],
    }
    if learner not in grids:
        msg = f"unknown learner {learner!r}; known: {list(LEARNER_NAMES)}"
        raise ConfigError(msg)
    if not 1 <= size <= GRID_SIZE:
        msg = f"the grid size must be in [1, {GRID_SIZE}], got {size}"
        raise ConfigError(msg)
    chosen = grids[learner][:size]
    if learner == "lightgbm":
        return tuple({**base.model.params, **extra} for extra in chosen)
    return tuple(chosen)


@dataclass(frozen=True)
class ModelZooRequest:
    """Входные параметры :func:`run_model_zoo`; ``paths`` относятся к базовому конфигу."""

    config: Path
    split_config: Path
    labeler_config: Path
    paths: DataPaths
    work_dir: Path
    out_json: Path
    out_md: Path
    access_log: Path
    n_boot: int = 200
    only: tuple[str, ...] = ()
    grid_size: int = GRID_SIZE
    ablation_json: Path | None = None
    keep_features: bool = False
    chunk_size: int = DEFAULT_CHUNK_SIZE


# ------------------------------------------------------------------ вспомогательные функции


def _write_json(path: Path, document: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path, key: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    return document if document.get("key") == key else None


def _duration(seconds: float) -> str:
    minutes, sec = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{sec:02d}"


def select(only: Sequence[str]) -> list[str]:
    """Имена строк из ``only`` (все, если пусто) в порядке таблицы; неизвестное имя — ошибка."""
    unknown = sorted(set(only) - set(ROW_NAMES))
    if unknown:
        msg = f"unknown model-zoo rows {unknown}; known: {list(ROW_NAMES)}"
        raise ConfigError(msg)
    return [name for name in ROW_NAMES if not only or name in only]


def _inputs(request: ModelZooRequest) -> dict[str, str | None]:
    paths = request.paths
    named = {
        "clean_manifest": paths.clean_manifest,
        "labels_manifest": paths.labels_manifest,
        "features_manifest": paths.features_manifest,
        "universe": paths.universe,
        "split_manifest": paths.split_manifest,
        "split_config": request.split_config,
        "labeler_config": request.labeler_config,
    }
    return {
        name: sha256_file(p) if p is not None and p.is_file() else None for name, p in named.items()
    }


def _library_versions() -> dict[str, str | None]:
    """Установленные версии ML-библиотек: новая сборка может изменить обученные деревья."""
    out: dict[str, str | None] = {}
    for dist in _VERSIONED_LIBRARIES:
        try:
            out[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[dist] = None
    return out


def _key(request: ModelZooRequest, task: TaskConfig, *extra: object) -> str:
    payload = {
        "version": ZOO_VERSION,
        "task": config_hash(task),
        "inputs": _inputs(request),
        "libraries": _library_versions(),
        "extra": list(extra),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _task_with(base: TaskConfig, kind: str, params: dict[str, JsonValue]) -> TaskConfig:
    """``base`` с другим алгоритмом (``params`` полностью заменяют параметры модели)."""
    return variant_task(base, Variant(f"zoo-{kind}", kind, model_kind=kind, params=params))


# ------------------------------------------------------------------ рабочее пространство


@dataclass(frozen=True, eq=False)
class _Workspace:
    """Строки признаков train+val и val для одного набора признаков и сплит по ним."""

    task: TaskConfig
    prepared: Prepared
    matrix: DirectionMatrix
    cut: SplitResult
    val: DirectionMatrix
    horizon: int
    train_end_ms: int
    val_end_ms: int
    paths: DataPaths


@contextlib.contextmanager
def _workspace(
    request: ModelZooRequest,
    base: TaskConfig,
    task: TaskConfig,
    symbols: Sequence[str] | None,
    log: Callable[[str], None],
) -> Iterator[_Workspace]:
    """Матрицы признаков для набора ``task``; отличный от базового собирается и затем удаляется."""
    paths, built = request.paths, None
    if task.features != base.features:
        tag = config_hash(task.features)[:12]
        built = request.work_dir / f"features-{tag}"
        manifest = built.with_suffix(".manifest.json")
        schema = built.with_suffix(".schema.json")
        log(f"features {task.features.version}: build")
        build_feature_dataset(
            paths.clean_dir,
            out_root=built,
            manifest_out=manifest,
            schema_out=schema,
            config=task.features,
            clean_manifest=paths.clean_manifest,
            symbols=symbols,
            chunk_size=request.chunk_size,
        )
        paths = dataclasses.replace(paths, features_root=built, features_manifest=manifest)
    try:
        _, split_cfg, labeler = load_task(
            request.config,
            split_config=request.split_config,
            labeler_config=request.labeler_config,
        )
        prepared = prepare(task, split_cfg, labeler, paths, require_frozen=True)
        rows, cut = restrict(prepared, ("train", "val"))
        matrix = load_matrix(prepared, rows)
        val_rows, _ = restrict(prepared, ("val",))
        yield _Workspace(
            task=task,
            prepared=prepared,
            matrix=matrix,
            cut=cut,
            val=load_matrix(prepared, val_rows),
            horizon=labeler.horizon,
            train_end_ms=prepared.split.boundaries.train_end_ms,
            val_end_ms=prepared.split.boundaries.val_end_ms,
            paths=paths,
        )
    finally:
        if built is not None and not request.keep_features:
            shutil.rmtree(built, ignore_errors=True)
            for leftover in (
                built.with_suffix(".manifest.json"),
                built.with_suffix(".schema.json"),
            ):
                leftover.unlink(missing_ok=True)


# ------------------------------------------------------------------ обучение и скоринг


@dataclass(frozen=True, eq=False)
class _Fitted:
    model: DirectionModel
    head: DirectionHead
    model_sha256: str
    train_seconds: float
    best_iteration: int | None
    head_docs: dict[str, Any]
    constraint_met: bool | None
    postprocess: dict[str, Any] | None


def _fit(ws: _Workspace, task: TaskConfig) -> _Fitted:
    started = time.monotonic()
    trained = train_direction(ws.matrix, ws.cut, task.model)
    seconds = time.monotonic() - started
    smoothing = task.postprocess.smoothing
    fit = fit_head(
        ws.matrix,
        ws.cut,
        trained.model,
        task.features,
        horizon=ws.horizon,
        method="prior_shift",
        smoothing="ema" if smoothing == "none" else smoothing,
    )
    head = DirectionHead(trained.model, fit.calibrator, fit.postprocessor, task.features)
    post = fit.report["postprocess"]
    if not isinstance(post, dict):
        msg = "fit_head returned a report without its postprocess section"
        raise ConfigError(msg)
    chosen_params = post.get("params")
    best = trained.metrics.get("best_iteration")
    return _Fitted(
        model=trained.model,
        head=head,
        model_sha256=trained.model_sha256,
        train_seconds=seconds,
        best_iteration=int(best) if isinstance(best, int) else None,
        head_docs={
            "calibration": fit.calibrator.to_json(),
            "postprocess": fit.postprocessor.to_json(),
        },
        constraint_met=bool(post["constraint_met"]),
        postprocess=dict(chosen_params) if isinstance(chosen_params, dict) else None,
    )


@dataclass(frozen=True, eq=False)
class _Scored:
    y: np.ndarray[Any, Any]
    labels: np.ndarray[Any, Any]
    symbols: np.ndarray[Any, Any]
    ts: np.ndarray[Any, Any]
    report: dict[str, Any]
    proba: np.ndarray[Any, Any]


def _score(ws: _Workspace, head: DirectionHead) -> _Scored:
    symbols_all = np.asarray(ws.val.keys["symbol"].astype(str).to_numpy())
    pred = head.predict_matrix(ws.val.X, symbols_all, ws.val.timestamps)
    ev = pred.rows
    y = ws.val.labels[ev]
    symbols, ts = symbols_all[ev], ws.val.timestamps[ev]
    out = pred.output
    proba = np.asarray(out.reported()[0], dtype=np.float64)
    report = evaluate_direction(
        y,
        np.asarray(out.labels, dtype=np.int8),
        proba=proba,
        abstained=np.asarray(out.abstained, dtype=bool),
        groups=contiguous_groups(symbols, ts),
        horizon=ws.horizon,
    ).to_dict()
    delay = report.get("delay")
    if isinstance(delay, dict):  # списки по каждому началу содержат сотни тысяч чисел
        for entry in [*delay.get("per_class", {}).values(), delay.get("overall", {})]:
            if isinstance(entry, dict):
                entry.pop("delays", None)
    return _Scored(y, np.asarray(out.labels, dtype=np.int8), symbols, ts, report, proba)


def _config_row(
    index: int, params: dict[str, JsonValue], fitted: _Fitted, s: _Scored
) -> dict[str, Any]:
    cls = s.report["classification"]
    return {
        "config": index,
        "params": params,
        "macro_f1": cls["macro_f1"],
        "false_per_1000": s.report["false_switches"]["false_per_1000_bars"],
        "constraint_met": fitted.constraint_met,
        "best_iteration": fitted.best_iteration,
        "train_seconds": round(fitted.train_seconds, 1),
        "rows_scored": int(s.y.size),
        "model_sha256": fitted.model_sha256,
        "head": fitted.head_docs,
    }


def choose(rows: Sequence[dict[str, Any]]) -> int:
    """Индекс лучшего конфига в ``rows``: максимум macro-F1 среди уложившихся в лимит.

    При равенстве побеждает более ранний конфиг. Если ни один не уложился в лимит ложных
    переключений, выбирается минимум ложных переключений на 1000 баров (как в ``tuning._select``).
    """
    if not rows:
        msg = "no configs to choose from"
        raise ConfigError(msg)
    met = [i for i, r in enumerate(rows) if r["constraint_met"]]
    if met:
        return max(met, key=lambda i: (rows[i]["macro_f1"], -i))
    return min(range(len(rows)), key=lambda i: (rows[i]["false_per_1000"], i))


# ------------------------------------------------------------------ финальный этап


def _installed_mb(distribution: str | None) -> float | None:
    if distribution is None:
        return None
    try:
        files = importlib.metadata.files(distribution) or []
    except importlib.metadata.PackageNotFoundError:
        return None
    total = 0
    for item in files:
        path = Path(item.locate())
        if path.is_file():
            total += path.stat().st_size
    return round(total / _MB, 1)


def _latency_p95_ms(ws: _Workspace, head: DirectionHead) -> float:
    """p95 вызова ``predict_windows`` по одному реальному val-окну (один процесс, прогрет)."""
    symbols = sorted({str(s) for s in ws.val.keys["symbol"].unique()})[:N_LATENCY_SYMBOLS]
    clean = read_clean(ws.paths.clean_dir, manifest=ws.paths.clean_manifest, symbols=symbols)
    # отсекаем тестовый период до построения окон: оставляем только бары строго до val_end
    val_end = pd.Timestamp(ws.val_end_ms, unit="ms", tz="UTC")
    clean = {s: f[f["timestamp"] < val_end] for s, f in clean.items()}
    for symbol, frame in clean.items():
        if not frame.empty and frame["timestamp"].max() >= val_end:
            msg = f"latency timing kept a bar at or after val_end ({val_end}) for {symbol}"
            raise LeakageError(msg)
    index = build_sample_index(clean)
    windows: list[np.ndarray[Any, Any]] = []
    stamps: list[np.ndarray[Any, Any]] = []
    per_symbol = max(1, (N_LATENCY_WINDOWS + N_LATENCY_WARMUP) // len(symbols))
    for symbol in symbols:
        sample = index.symbols[symbol]
        usable = np.flatnonzero(
            (sample.timestamps >= ws.train_end_ms) & (sample.timestamps < ws.val_end_ms)
        )
        if usable.size == 0:
            continue
        pick = usable[np.linspace(0, usable.size - 1, min(per_symbol, usable.size)).astype(int)]
        windows.append(sample.gather(pick))
        stamps.append(sample.timestamps[pick])
    if not windows:
        msg = "no val windows to time"
        raise ConfigError(msg)
    batch, ends = np.concatenate(windows), np.concatenate(stamps)
    if ends.min() < ws.train_end_ms or ends.max() >= ws.val_end_ms:
        msg = (
            f"latency windows leave the val period [{ws.train_end_ms}, {ws.val_end_ms}): "
            f"{int(ends.min())}..{int(ends.max())}"
        )
        raise LeakageError(msg)
    times: list[float] = []
    for i in range(batch.shape[0]):
        started = time.perf_counter()
        head.predict_windows(batch[i : i + 1], ends[i : i + 1])
        times.append((time.perf_counter() - started) * 1000.0)
    return float(np.percentile(times[min(N_LATENCY_WARMUP, len(times) - 1) :], 95))


def _loader_ok(model: DirectionModel, x: np.ndarray[Any, Any]) -> bool | None:
    """Совпадают ли прогнозы после сериализации и загрузки байтов модели (``None``: нет байтов)."""
    to_bytes = getattr(model, "to_bytes", None)
    if to_bytes is None:
        return None
    loader = getattr(type(model), "from_bytes", None)
    if loader is None:
        return None
    clone = loader(to_bytes(), model.feature_names_)
    rows = np.ascontiguousarray(x[:LOADER_PROBE_ROWS])
    return bool(np.array_equal(clone.predict_proba(rows), model.predict_proba(rows)))


def _final(  # noqa: PLR0913, PLR0917  # один этап, явные входы
    request: ModelZooRequest,
    ws: _Workspace,
    task: TaskConfig,
    learner: Learner,
    head_hash: str | None,
    log: Callable[[str], None],
) -> dict[str, Any]:
    """Переобучить модель ``task``, оценить на val и записать ``final.json`` и ``pred.npz``."""
    digest = config_hash(task)[:16]
    key = _key(request, task, request.n_boot, head_hash)
    directory = _final_dir(request, task, head_hash)
    done = _read_json(directory / "final.json", key)
    if done is not None and (directory / "pred.npz").is_file():
        log(f"final {learner.name} {digest}: done before (skipped)")
        cached: dict[str, Any] = done["row"]
        return cached
    log(f"final {learner.name} {digest}: train")
    fitted = _fit(ws, task)
    if head_hash is None:
        again = train_direction(ws.matrix, ws.cut, task.model)
        deterministic = again.model_sha256 == fitted.model_sha256
    else:
        deterministic = fitted.model_sha256 == head_hash
    scored = _score(ws, fitted.head)
    ci = panel_bootstrap_ci(
        macro_f1,
        [scored.y, scored.labels],
        timestamps_ms=scored.ts,
        block_minutes=PANEL_BLOCK_MINUTES,
        n_boot=request.n_boot,
        seed=SEED,
    ).to_dict()
    report = scored.report
    cls, delay = report["classification"], report["delay"]["overall"]
    durations = report["durations_pred"]["overall"]
    reliability = report["reliability"]
    to_bytes = getattr(fitted.model, "to_bytes", None)
    row: dict[str, Any] = {
        "kind": task.model.kind,
        "task_hash": digest,
        "final_dir": directory.name,
        "features": task.features.version,
        "n_features": ws.val.X.shape[1],
        "params": dict(task.model.params),
        "macro_f1": cls["macro_f1"],
        "ci_low": ci["low"],
        "ci_high": ci["high"],
        "per_class_f1": {name: cls["per_class"][name]["f1"] for name in _CLASS_NAMES},
        "false_per_1000": report["false_switches"]["false_per_1000_bars"],
        "state_duration_median_min": durations["median_minutes"],
        "onset_delay_median": delay["median"],
        "missed_share": delay["missed_share"],
        "ece": None if reliability is None else reliability["ece"],
        "log_loss": cls["log_loss"],
        "train_seconds": round(fitted.train_seconds, 1),
        "latency_p95_ms": round(_latency_p95_ms(ws, fitted.head), 3),
        "model_bytes": None if to_bytes is None else len(to_bytes()),
        "runtime_dependency_mb": _installed_mb(learner.library) if learner.shippable else None,
        "deterministic": deterministic,
        "model_sha256": fitted.model_sha256,
        "safe_serialization": learner.safe_format,
        "loader_ok": _loader_ok(fitted.model, ws.val.X),
        "best_iteration": fitted.best_iteration,
        "constraint_met": fitted.constraint_met,
        "postprocess": fitted.postprocess,
        "rows_scored": int(scored.y.size),
        "calibration": fitted.head_docs["calibration"],
    }
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / "pred.npz",
        symbol=scored.symbols.astype(str),
        ts=scored.ts,
        y=scored.y,
        pred=scored.labels,
    )
    _write_json(directory / "final.json", {"key": key, "row": row})
    log(
        f"final {learner.name} {digest}: macro-F1 {row['macro_f1']:.4f} "
        f"(deterministic {deterministic}, latency p95 {row['latency_p95_ms']} ms)"
    )
    return row


# ------------------------------------------------------------------ этап поиска


def _search(  # noqa: PLR0913, PLR0917  # один этап, явные входы
    request: ModelZooRequest,
    ws: _Workspace,
    learner: Learner,
    base: TaskConfig,
    log: Callable[[str], None],
    tag: str,
) -> tuple[int, list[dict[str, Any]], list[dict[str, JsonValue]]]:
    grid = learner_grid(learner.name, base, size=request.grid_size)
    rows: list[dict[str, Any]] = []
    for i, params in enumerate(grid):
        task = _task_with(base, learner.kind, params)
        path = request.work_dir / "search" / f"{learner.name}_{i}" / "result.json"
        key = _key(request, task, "search")
        done = _read_json(path, key)
        if done is not None:
            rows.append(done["row"])
            log(
                f"{tag} {learner.name} cfg {i}: done before, macro-F1 {done['row']['macro_f1']:.4f}"
            )
            continue
        log(f"{tag} {learner.name} cfg {i}/{len(grid) - 1}: train")
        fitted = _fit(ws, task)
        scored = _score(ws, fitted.head)
        row = _config_row(i, params, fitted, scored)
        _write_json(path, {"key": key, "row": row})
        rows.append(row)
        log(
            f"{tag} {learner.name} cfg {i}: macro-F1 {row['macro_f1']:.4f}, "
            f"false/1000 {row['false_per_1000']:.2f}, cap met {row['constraint_met']}, "
            f"{row['train_seconds']:.0f} s"
        )
    return choose(rows), rows, list(grid)


# ------------------------------------------------------------------ сводка


def _num(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _verdict(low: float | None, high: float | None, against: str) -> str:
    if low is None or high is None:
        return "undefined"
    if low > 0:
        return f"better than {against}"
    if high < 0:
        return f"worse than {against}"
    return f"not distinguishable from {against}"


def _paired(
    request: ModelZooRequest, row: dict[str, Any], other: dict[str, Any], against: str
) -> dict[str, Any]:
    """Разница macro-F1 ``row`` минус ``other`` с парным панельным bootstrap CI по общим строкам."""
    a = np.load(request.work_dir / "final" / row["final_dir"] / "pred.npz")
    b = np.load(request.work_dir / "final" / other["final_dir"] / "pred.npz")
    left = pd.DataFrame({"symbol": a["symbol"], "ts": a["ts"], "y": a["y"], "a": a["pred"]})
    right = pd.DataFrame({"symbol": b["symbol"], "ts": b["ts"], "b": b["pred"]})
    both = left.merge(right, on=["symbol", "ts"], how="inner")
    if both.empty:
        return {"point": None, "low": None, "high": None, "verdict": "undefined", "rows": 0}
    ci = panel_paired_difference_ci(
        macro_f1,
        both["y"].to_numpy(np.int8),
        both["a"].to_numpy(np.int8),
        both["b"].to_numpy(np.int8),
        timestamps_ms=both["ts"].to_numpy(np.int64),
        block_minutes=PANEL_BLOCK_MINUTES,
        n_boot=request.n_boot,
        seed=SEED,
    ).to_dict()
    return {
        "point": ci["point"],
        "low": ci["low"],
        "high": ci["high"],
        "verdict": _verdict(_num(ci["low"]), _num(ci["high"]), against),
        "rows": len(both),
    }


def _shipped_model() -> dict[str, str] | None:
    """Активный файл LightGBM ``direction_state/1m``, если реестр и файл модели на месте."""
    root = Path(os.environ.get("MS_ARTIFACTS_DIR", "artifacts"))
    registry = root / "registry.json"
    if not registry.is_file():
        return None
    try:
        document = json.loads(registry.read_text(encoding="utf-8"))
        version = document.get("active", {}).get("direction_state/1m")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(version, str) or not version:
        return None
    model = root / "direction_state" / "1m" / version / "model.lgb.txt"
    if not model.is_file():
        return None
    return {"version": version, "sha256": sha256_file(model)}


def _ablation_reference_f1(path: Path | None) -> float | None:
    """Macro-F1 строки ``reference`` из ablation или ``None``, если файл недоступен."""
    if path is None or not path.is_file():
        return None
    try:
        rows = json.loads(path.read_text(encoding="utf-8")).get("rows", [])
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    reference = next(
        (row for row in rows if isinstance(row, dict) and row.get("name") == "reference"),
        None,
    )
    value = None if reference is None else reference.get("macro_f1")
    return float(value) if isinstance(value, int | float) else None


def _reproduction(request: ModelZooRequest, committed: dict[str, Any] | None) -> dict[str, Any]:
    """Сверка закоммиченной строки с активным артефактом; ablation reference — только контекст.

    ``reference`` в ``reports/ablation.json`` — конфиг, закоммиченный на момент сборки того файла
    (rd lag 0). Поставляемая модель — активный артефакт. Одинаковый пайплайн даёт те же байты
    ``model.lgb.txt``. Если артефакта нет, в качестве запасной сверки берётся macro-F1 из ablation.
    """
    if committed is None:
        return {"checked": False, "reason": "no committed row"}
    shipped = _shipped_model()
    ablation = _ablation_reference_f1(request.ablation_json)
    zoo_hash = committed.get("model_sha256")
    if shipped is None and ablation is None:
        return {"checked": False, "reason": "no active artifact and no ablation.json"}
    if shipped is not None and not isinstance(zoo_hash, str):
        return {"checked": False, "reason": "committed row has no model hash"}
    out: dict[str, Any] = {
        "checked": True,
        "zoo_macro_f1": committed["macro_f1"],
        "zoo_model_sha256": zoo_hash if isinstance(zoo_hash, str) else None,
        "best_iteration": committed.get("best_iteration"),
    }
    if ablation is not None:
        out["ablation_reference_macro_f1"] = ablation
        out["ablation_difference"] = committed["macro_f1"] - ablation
    if shipped is not None and isinstance(zoo_hash, str):
        out["shipped_model"] = shipped["version"]
        out["shipped_model_sha256"] = shipped["sha256"]
        out["reproduced"] = zoo_hash == shipped["sha256"]
        return out
    if ablation is None:
        return {"checked": False, "reason": "no active artifact and no ablation.json"}
    delta = committed["macro_f1"] - ablation
    out["difference"] = delta
    out["reproduced"] = abs(delta) < 1e-6  # noqa: PLR2004
    return out


def summarize(
    request: ModelZooRequest,
    rows: dict[str, dict[str, Any]],
    searches: dict[str, dict[str, Any]],
    *,
    access_digest: str | None,
) -> dict[str, Any]:
    """Строки в порядке таблицы с парными разницами, таблицы конфигов и метаданные."""
    reference = rows.get(REFERENCE_ROW)
    committed = rows.get(COMMITTED_ROW)
    ordered: list[dict[str, Any]] = []
    for name in ROW_NAMES:
        if name not in rows:
            continue
        row = dict(rows[name])
        row["name"] = name
        against = committed if name in VARIANT_NAMES else reference
        against_name = COMMITTED_ROW if name in VARIANT_NAMES else REFERENCE_ROW
        row["paired_against"] = against_name
        row["minus_reference"] = (
            None
            if against is None or name == against_name
            else _paired(request, row, against, against_name)
        )
        row["search"] = searches.get(name)
        ordered.append(row)
    return {
        "zoo_version": ZOO_VERSION,
        "part": "val",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "reference": REFERENCE_ROW,
        "n_boot": request.n_boot,
        "grid_size": request.grid_size,
        "test_access_log_entries": _access_entries(request.access_log),
        "test_access_log_sha256": access_digest,
        "reproduction": _reproduction(request, committed),
        "rows": ordered,
    }


def _capped(config: dict[str, Any]) -> str:
    """``yes``, если алгоритм упёрся в бюджет деревьев (больше деревьев ещё может помочь)."""
    trees, budget = config["best_iteration"], config["params"].get("n_estimators")
    if trees is None or not isinstance(budget, int):
        return "-"
    return "**yes**" if trees == budget else "no"


def _access_entries(path: Path) -> int:
    return len(read_access_log(path)) if path.is_file() else 0


def _f(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _yes(value: bool | None) -> str:
    return "n/a" if value is None else "yes" if value else "no"


def _sanity_lines(repro: dict[str, Any]) -> list[str]:
    """Sanity-проверка: сначала активный артефакт, ablation reference — только для контекста."""
    if not repro.get("checked"):
        return [f"Not checked: {repro['reason']}."]
    lines: list[str] = []
    if repro.get("shipped_model"):
        trees = repro.get("best_iteration")
        tree_text = "-" if trees is None else str(trees)
        lines.append(
            f"`lightgbm_committed` macro-F1 {_f(repro['zoo_macro_f1'], 6)} ({tree_text} trees), "
            f"model sha256 `{repro['zoo_model_sha256']}` against active artifact "
            f"`{repro['shipped_model']}` file sha256 `{repro['shipped_model_sha256']}` "
            f"(reproduced: {_yes(repro['reproduced'])})."
        )
    if "ablation_reference_macro_f1" in repro:
        note = (
            f"Ablation `reference` macro-F1 {_f(repro['ablation_reference_macro_f1'], 6)} "
            f"(difference {repro['ablation_difference']:+.6f}). That row is the config that was "
            "committed when the ablation file was built; it is not this sanity check."
        )
        if repro.get("shipped_model"):
            lines.append(note)
        else:
            lines.append(
                f"`lightgbm_committed` macro-F1 {_f(repro['zoo_macro_f1'], 6)} against the "
                f"ablation reference {_f(repro['ablation_reference_macro_f1'], 6)} (difference "
                f"{repro['difference']:+.6f}; reproduced: {_yes(repro['reproduced'])})."
            )
    return lines


def render_model_comparison(summary: dict[str, Any]) -> str:
    """Markdown-текст для ``reports/model-comparison.md`` (все данные берутся из ``summary``)."""
    rows: list[dict[str, Any]] = summary["rows"]
    lines = [
        "DEVELOPMENT numbers on val: the part that early-stops every learner and tunes its "
        "calibration and post-processing, and that chose each learner's config. They are equally "
        "optimistic for every row; they are not test results and the test part was not read "
        f"(access journal: {summary['test_access_log_entries']} entries, sha256 "
        f"`{(summary['test_access_log_sha256'] or 'none')[:12]}`, unchanged). Same split, "
        "labels, universe, features (`window_v1` v2, rd lag 5), stride, class weights, "
        f"calibration and post-processing search for every learner; CI: panel bootstrap, "
        f"{summary['n_boot']} resamples of {PANEL_BLOCK_MINUTES}-minute calendar blocks.",
        "",
        "| row | val macro-F1 | 95% CI | minus reference [95% CI] | SELL / NEUTRAL / BUY F1 "
        "| false sw./1000 | state median, min | onset delay median, min | ECE | train s "
        "| latency p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        diff = r["minus_reference"]
        delta = (
            "-"
            if diff is None
            else f"{_f(diff['point'])} [{_f(diff['low'])}, {_f(diff['high'])}] {diff['verdict']}"
        )
        f1 = r["per_class_f1"]
        lines.append(
            f"| {r['name']} | {_f(r['macro_f1'])} | [{_f(r['ci_low'])}, {_f(r['ci_high'])}] "
            f"| {delta} | {_f(f1['SELL_HOLD'], 3)} / {_f(f1['NEUTRAL'], 3)} / "
            f"{_f(f1['BUY_HOLD'], 3)} | {_f(r['false_per_1000'], 2)} "
            f"| {_f(r['state_duration_median_min'], 1)} | {_f(r['onset_delay_median'], 1)} "
            f"| {_f(r['ece'])} | {r['train_seconds']:.0f} | {_f(r['latency_p95_ms'], 3)} |"
        )
    lines += [
        "",
        "| row | learner / features | model bytes | runtime dependency, MB | deterministic "
        "| safe format | loader round trip | trees | cap met |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        size = "-" if r["model_bytes"] is None else f"{r['model_bytes']:,}"
        lines.append(
            f"| {r['name']} | {r['kind']} / {r['features']} | {size} "
            f"| {_f(r['runtime_dependency_mb'], 1)} | {_yes(r['deterministic'])} "
            f"| {r['safe_serialization']} | {_yes(r['loader_ok'])} "
            f"| {r['best_iteration'] if r['best_iteration'] is not None else '-'} "
            f"| {_yes(r['constraint_met'])} |"
        )
    repro = summary["reproduction"]
    lines += ["", "## Sanity: the committed LightGBM row", ""]
    lines.extend(_sanity_lines(repro))
    lines += [
        "",
        "## Reading",
        "",
        "* Shippable = deterministic, a non-executable model format and a loader in "
        "`models/artifact.py`. XGBoost is stored as JSON (its own loader aborts or hangs on a "
        "malformed binary, so the text is parsed and checked first). CatBoost is stored as "
        "`cbm`, a binary that cannot be pre-checked here: a hostile file is a risk to accept "
        "knowingly; its `cbm` bytes also carry a random GUID and the finish time, so its "
        "model hash is the hash of the trees alone. HistGradientBoosting and ExtraTrees have no "
        "safe format: research only, never shipped.",
        "* `deterministic`: the model hash of the retraining for this table equals the hash of "
        "the search run (two trainings, separate calls); for `lightgbm_committed` and the "
        "variants two trainings are compared. scikit-learn learners are hashed by their "
        "predictions on a fixed random matrix.",
        "* `minus reference`: macro-F1 difference on the rows both models score, paired block "
        "bootstrap. The reference is `lightgbm`; the variants are held against "
        "`lightgbm_committed` (same config, other features). A CI above 0 means better, below 0 "
        "worse.",
        "* The runtime dependency is the installed size of the library a serving image would "
        "have to add (`-`: nothing new: LightGBM-free numpy inference or not shippable).",
        "* `capped` (search grids): the learner kept its whole tree budget (`trees` equals "
        "`n_estimators`), so the budget, not early stopping, ended the fit and the row may be "
        "under-fitted. ExtraTrees has no early stopping: always capped.",
        "* Latency: one window through `DirectionHead.predict_windows` (features, model, "
        "calibration, post-processing), 120 real val windows, one process, warm.",
    ]
    for r in rows:
        search = r.get("search")
        if not search:
            continue
        lines += ["", f"## Search grid: {r['name']}", ""]
        lines += [
            "| cfg | params | val macro-F1 | false sw./1000 | cap met | trees | capped "
            "| train s | chosen |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in search["configs"]:
            params = {
                k: v
                for k, v in c["params"].items()
                if k not in {"seed", "num_threads", "n_estimators", "early_stopping_rounds"}
            }
            trees = "-" if c["best_iteration"] is None else str(c["best_iteration"])
            chosen = "**yes**" if c["config"] == search["chosen"] else ""
            capped = _capped(c)
            lines.append(
                f"| {c['config']} | `{json.dumps(params, sort_keys=True)}` | {_f(c['macro_f1'])} "
                f"| {_f(c['false_per_1000'], 2)} | {_yes(c['constraint_met'])} | {trees} "
                f"| {capped} | {c['train_seconds']:.0f} | {chosen} |"
            )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ оркестрация


def _access_digest(path: Path) -> str | None:
    """sha256 файла журнала доступа к test (``None``, если журнала нет)."""
    return sha256_file(path) if path.is_file() else None


def _check_no_test_access(request: ModelZooRequest, before: str | None) -> None:
    after = _access_digest(request.access_log)
    if after != before:
        msg = f"the test access journal changed during the model zoo ({before} -> {after})"
        raise LeakageError(msg)


def _final_dir(request: ModelZooRequest, task: TaskConfig, head_hash: str | None) -> Path:
    key = _key(request, task, request.n_boot, head_hash)
    return request.work_dir / "final" / f"{config_hash(task)[:16]}-{key[:8]}"


def _cached_final(
    request: ModelZooRequest, task: TaskConfig, head_hash: str | None
) -> dict[str, Any] | None:
    directory = _final_dir(request, task, head_hash)
    done = _read_json(directory / "final.json", _key(request, task, request.n_boot, head_hash))
    return done["row"] if done is not None and (directory / "pred.npz").is_file() else None


def _cached_search(
    request: ModelZooRequest, learner: Learner, base: TaskConfig
) -> tuple[int, list[dict[str, Any]], list[dict[str, JsonValue]]] | None:
    """Завершённый поиск для ``learner``, если в кэше есть все конфиги его сетки."""
    grid = learner_grid(learner.name, base, size=request.grid_size)
    rows: list[dict[str, Any]] = []
    for i, params in enumerate(grid):
        task = _task_with(base, learner.kind, params)
        done = _read_json(
            request.work_dir / "search" / f"{learner.name}_{i}" / "result.json",
            _key(request, task, "search"),
        )
        if done is None:
            return None
        rows.append(done["row"])
    return choose(rows), rows, list(grid)


def rows_to_run(only: Sequence[str]) -> list[str]:
    """``select(only)`` плюс строки, нужные для парного сравнения: ``lightgbm`` и committed."""
    chosen = set(select(only))
    if chosen & (set(LEARNER_NAMES) - {REFERENCE_ROW}):
        chosen.add(REFERENCE_ROW)
    if chosen & set(VARIANT_NAMES):
        chosen.add(COMMITTED_ROW)
    return [name for name in ROW_NAMES if name in chosen]


def run_model_zoo(request: ModelZooRequest, log: Callable[[str], None]) -> dict[str, Any]:
    """Прогнать выбранные строки (пропуская готовые этапы) и записать JSON и Markdown-таблицу."""
    base = load_config(request.config, TaskConfig)
    chosen = rows_to_run(request.only)
    symbols = None if request.paths.universe is None else load_symbols_file(request.paths.universe)
    journal_before = _access_digest(request.access_log)
    started = time.monotonic()

    def stamped(line: str) -> None:
        clock = dt.datetime.now().astimezone().strftime("%H:%M:%S")
        log(f"{clock} +{_duration(time.monotonic() - started)} {line}")

    learners = {learner.name: learner for learner in LEARNERS}
    rows: dict[str, dict[str, Any]] = {}
    searches: dict[str, dict[str, Any]] = {}
    base_ws: list[_Workspace] = []

    def finish(
        stack: contextlib.ExitStack,
        task: TaskConfig,
        learner: Learner,
        head_hash: str | None,
        features_of: TaskConfig,
    ) -> dict[str, Any]:
        """Финальная строка для ``task``: из кэша либо через рабочее пространство его признаков."""
        found = _cached_final(request, task, head_hash)
        if found is not None:
            stamped(f"final {learner.name} {config_hash(task)[:16]}: done before (skipped)")
            return found
        if features_of == base:
            if not base_ws:
                stamped("loading the base feature rows")
                base_ws.append(
                    stack.enter_context(_workspace(request, base, base, symbols, stamped))
                )
            return _final(request, base_ws[0], task, learner, head_hash, stamped)
        ws = stack.enter_context(_workspace(request, base, features_of, symbols, stamped))
        return _final(request, ws, task, learner, head_hash, stamped)

    with contextlib.ExitStack() as stack:
        wanted = [n for n in chosen if n in learners]
        for i, name in enumerate(wanted, start=1):
            learner, tag = learners[name], f"[{i}/{len(wanted)}]"
            found = _cached_search(request, learner, base)
            if found is None:
                if not base_ws:
                    stamped("loading the base feature rows")
                    base_ws.append(
                        stack.enter_context(_workspace(request, base, base, symbols, stamped))
                    )
                found = _search(request, base_ws[0], learner, base, stamped, tag)
            idx, configs, grid = found
            task = _task_with(base, learner.kind, grid[idx])
            stamped(
                f"{tag} {name}: config {idx} chosen (val macro-F1 {configs[idx]['macro_f1']:.4f})"
            )
            rows[name] = finish(stack, task, learner, configs[idx]["model_sha256"], base)
            searches[name] = {"chosen": idx, "configs": configs}
        lightgbm = learners["lightgbm"]
        if COMMITTED_ROW in chosen:
            committed = _task_with(base, "lightgbm", dict(base.model.params))
            rows[COMMITTED_ROW] = finish(stack, committed, lightgbm, None, base)
        for variant in zoo_variants(base):
            if variant.name in chosen:
                task = variant_task(base, variant)
                stamped(f"{variant.name}: {variant.note}")
                rows[variant.name] = finish(stack, task, lightgbm, None, task)
    _check_no_test_access(request, journal_before)
    summary = summarize(request, rows, searches, access_digest=journal_before)
    _write_json(request.out_json, summary)
    request.out_md.parent.mkdir(parents=True, exist_ok=True)
    request.out_md.write_text(
        "# Model comparison: direction_state / 1m (val)\n\n"
        f"_Generated by `ms-trend research model-zoo` at {summary['generated_at']}._\n\n"
        + render_model_comparison(summary),
        encoding="utf-8",
        newline="\n",
    )
    return summary
