"""``ms-trend train | evaluate | infer | reproduce``: тонкие CLI-команды пайплайна части 1.

Вся логика вынесена в ``train.py``, ``evaluate.py``, ``infer.py`` и ``reproduce.py``; этот модуль
лишь преобразует опции в объекты запросов, а ошибки — в код выхода 1. Команды регистрируются в
``cli.py``.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Final

import typer

from ms_trend.core.config import ServiceSettings
from ms_trend.core.errors import ConfigError, MarketScreenerError
from ms_trend.evaluate import CompareModel, EvaluateRequest, evaluate_final, run_evaluation
from ms_trend.evaluation.access_log import DEFAULT_LOG_PATH, final_evaluation
from ms_trend.infer import InferRequest, run_infer
from ms_trend.reproduce import run_reproduce_part1
from ms_trend.train import TrainRequest, run_train
from ms_trend.workflow import DataPaths, load_task

DEFAULT_CONFIG = Path("configs/models/direction_1m.yaml")
_CLEAN_DIR = Path("data/interim/clean/v1")
_LABELS_ROOT = Path("data/labels")
_FEATURES_ROOT = Path("data/features")
_MANIFESTS = Path("manifests")

ConfigOption = Annotated[Path, typer.Option(help="Task config (features, model, postprocess).")]
SplitConfigOption = Annotated[
    Path | None, typer.Option(help="Split YAML replacing the split of the task config.")
]
LabelerConfigOption = Annotated[
    Path | None, typer.Option(help="Labeler YAML replacing the labeler of the task config.")
]
CleanDirOption = Annotated[Path, typer.Option(help="clean-v1 parquet directory.")]
CleanManifestOption = Annotated[
    Path | None,
    typer.Option(help="clean-v1 manifest (default <manifests-dir>/derived/clean-v1.json)."),
]
ManifestsOption = Annotated[
    Path, typer.Option(help="Manifests directory (derived/, universe, split, dataset).")
]
LabelsRootOption = Annotated[Path, typer.Option(help="Labels root (…/direction_state/1m/<ver>).")]
FeaturesRootOption = Annotated[Path, typer.Option(help="Feature matrix root (…/1m/<ver>).")]
UniverseOption = Annotated[
    Path | None, typer.Option(help="Universe manifest (default <manifests-dir>/universe-v1.json).")
]
NoUniverseOption = Annotated[bool, typer.Option("--no-universe", help="Use every symbol.")]
SplitManifestOption = Annotated[
    Path | None,
    typer.Option(help="Frozen split manifest (default <manifests-dir>/split-manifest.json)."),
]
RequireFrozenOption = Annotated[
    bool, typer.Option("--require-frozen", help="Fail unless the split manifest exists.")
]
ArtifactsOption = Annotated[
    Path | None, typer.Option("--artifacts-dir", help="Artifacts (default MS_ARTIFACTS_DIR).")
]
RunsOption = Annotated[Path, typer.Option(help="Run log directory.")]


def _fail(exc: Exception) -> typer.Exit:
    typer.echo(str(exc), err=True)
    return typer.Exit(code=1)


def _existing(explicit: Path | None, default: Path) -> Path | None:
    """``explicit``, если задан; иначе ``default``, если файл существует; иначе ``None``."""
    if explicit is not None:
        return explicit
    return default if default.is_file() else None


def _paths(  # noqa: PLR0913  # по одному значению на CLI-опцию
    config: Path,
    split_config: Path | None,
    labeler_config: Path | None,
    *,
    clean_dir: Path,
    clean_manifest: Path | None,
    labels_root: Path,
    features_root: Path,
    universe: Path | None,
    no_universe: bool,
    split_manifest: Path | None,
    manifests_dir: Path,
) -> DataPaths:
    task, _, labeler = load_task(config, split_config=split_config, labeler_config=labeler_config)
    clean_manifest_path = clean_manifest
    derived = manifests_dir / "derived"
    if clean_manifest_path is None:
        clean_manifest_path = _existing(None, derived / "clean-v1.json")
    if clean_manifest_path is None:
        typer.echo("warning: no clean manifest given or found, clean data not verified", err=True)
    labels_manifest = _existing(
        None, derived / f"labels-direction_state-1m-{labeler.label_version}.json"
    )
    features_manifest = _existing(None, derived / f"features-1m-{task.features.version}.json")
    return DataPaths(
        clean_dir=clean_dir,
        clean_manifest=clean_manifest_path,
        labels_dir=labels_root / "direction_state" / "1m" / labeler.label_version,
        labels_manifest=labels_manifest,
        features_root=features_root,
        features_manifest=features_manifest,
        universe=None if no_universe else _existing(universe, manifests_dir / "universe-v1.json"),
        split_manifest=split_manifest or manifests_dir / "split-manifest.json",
    )


def _artifacts(value: Path | None) -> Path:
    return ServiceSettings().artifacts_dir if value is None else value


_TAKEN_NAMES: Final = frozenset(
    {"model", "model_raw", "label", "symbol", "timestamp_ms", "p_sell", "p_neutral", "p_buy"}
    | {"rd_boundary"}
)


def _compare_models(values: list[str] | None) -> tuple[CompareModel, ...]:
    """Разобрать опции ``--compare NAME=MODEL:CONFIG``; имена должны быть уникальными и новыми."""
    out: list[CompareModel] = []
    for value in values or []:
        name, _, rest = value.partition("=")
        model, _, config = rest.partition(":")
        if not (name and model and config) or name in _TAKEN_NAMES | {c.name for c in out}:
            msg = f"--compare expects NAME=MODEL:CONFIG with a new NAME, got {value!r}"
            raise ConfigError(msg)
        out.append(CompareModel(name=name, model=model, config=Path(config)))
    return tuple(out)


def train_command(  # noqa: PLR0913, PLR0917  # по одной CLI-опции на параметр
    config: ConfigOption = DEFAULT_CONFIG,
    split_config: SplitConfigOption = None,
    labeler_config: LabelerConfigOption = None,
    clean_dir: CleanDirOption = _CLEAN_DIR,
    clean_manifest: CleanManifestOption = None,
    labels_root: LabelsRootOption = _LABELS_ROOT,
    features_root: FeaturesRootOption = _FEATURES_ROOT,
    universe: UniverseOption = None,
    no_universe: NoUniverseOption = False,
    split_manifest: SplitManifestOption = None,
    manifests_dir: ManifestsOption = _MANIFESTS,
    require_frozen: RequireFrozenOption = False,
    artifacts_dir: ArtifactsOption = None,
    runs_dir: RunsOption = Path("runs"),
    dataset_manifest: Annotated[
        Path | None,
        typer.Option(help="Dataset manifest (default <manifests-dir>/dataset-manifest.json)."),
    ] = None,
    created_at: Annotated[
        dt.datetime | None, typer.Option(help="Artifact creation time (UTC); default now.")
    ] = None,
    calibration: Annotated[
        str,
        typer.Option(
            help="prior_shift (temperature decision, prior-shifted reported probabilities) | "
            "temperature | isotonic | identity."
        ),
    ] = "prior_shift",
) -> None:
    """Обучить модель направления и бейзлайны на train/val; записать артефакты и журнал запуска."""
    try:
        paths = _paths(
            config,
            split_config,
            labeler_config,
            clean_dir=clean_dir,
            clean_manifest=clean_manifest,
            labels_root=labels_root,
            features_root=features_root,
            universe=universe,
            no_universe=no_universe,
            split_manifest=split_manifest,
            manifests_dir=manifests_dir,
        )
        stamp = created_at
        if stamp is not None:
            stamp = (stamp.replace(tzinfo=dt.UTC) if stamp.tzinfo is None else stamp).astimezone(
                dt.UTC
            )
        outcome = run_train(
            TrainRequest(
                config=config,
                paths=paths,
                artifacts_dir=_artifacts(artifacts_dir),
                runs_dir=runs_dir,
                split_config=split_config,
                labeler_config=labeler_config,
                require_frozen=require_frozen,
                created_at=stamp,
                dataset_manifest=_existing(
                    dataset_manifest, manifests_dir / "dataset-manifest.json"
                ),
                calibration=calibration,
            )
        )
    except (MarketScreenerError, ValueError, OSError) as exc:
        raise _fail(exc) from exc
    typer.echo(
        f"OK {outcome.version} ({'reused' if outcome.reused else 'written'}) "
        f"model_sha256 {outcome.model_sha256[:12]} baselines {outcome.baselines} "
        f"run {outcome.run_id}"
    )
    if outcome.constraint_met is False:
        typer.echo(
            "FAILURE: the post-processing could not meet its false-switch cap on val", err=True
        )


def evaluate_command(  # noqa: PLR0913, PLR0917  # по одной CLI-опции на параметр
    final: Annotated[
        bool, typer.Option("--final", help="Evaluate on the frozen test period and journal it.")
    ] = False,
    model: Annotated[str, typer.Option(help="Version, 'active' or artifact path.")] = "",
    config: ConfigOption = DEFAULT_CONFIG,
    split_config: SplitConfigOption = None,
    labeler_config: LabelerConfigOption = None,
    clean_dir: CleanDirOption = _CLEAN_DIR,
    clean_manifest: CleanManifestOption = None,
    labels_root: LabelsRootOption = _LABELS_ROOT,
    features_root: FeaturesRootOption = _FEATURES_ROOT,
    universe: UniverseOption = None,
    no_universe: NoUniverseOption = False,
    split_manifest: SplitManifestOption = None,
    manifests_dir: ManifestsOption = _MANIFESTS,
    require_frozen: RequireFrozenOption = False,
    artifacts_dir: ArtifactsOption = None,
    runs_dir: RunsOption = Path("runs"),
    reports_dir: Annotated[Path, typer.Option(help="Reports directory.")] = Path("reports"),
    log: Annotated[Path, typer.Option(help="Test access journal.")] = DEFAULT_LOG_PATH,
    n_boot: Annotated[int, typer.Option(min=1, help="Bootstrap resamples.")] = 300,
    ablation: Annotated[
        Path | None, typer.Option(help="Ablation table (JSON) to include in the report.")
    ] = None,
    compare: Annotated[
        list[str] | None,
        typer.Option(
            help="NAME=MODEL:CONFIG, repeatable: another model (version or path) with its task "
            "config, scored on the same rows; with --final it shares the one journal entry."
        ),
    ] = None,
) -> None:
    """Оценить модель против бейзлайнов: на val или, с ``--final``, на замороженном test."""
    if not model:
        typer.echo("--model is required", err=True)
        raise typer.Exit(code=1)
    try:
        compared = _compare_models(compare)
        paths = _paths(
            config,
            split_config,
            labeler_config,
            clean_dir=clean_dir,
            clean_manifest=clean_manifest,
            labels_root=labels_root,
            features_root=features_root,
            universe=universe,
            no_universe=no_universe,
            split_manifest=split_manifest,
            manifests_dir=manifests_dir,
        )
        request = EvaluateRequest(
            config=config,
            paths=paths,
            artifacts_dir=_artifacts(artifacts_dir),
            runs_dir=runs_dir,
            reports_dir=reports_dir,
            model=model,
            part="test" if final else "val",
            final=final,
            split_config=split_config,
            labeler_config=labeler_config,
            require_frozen=require_frozen,
            n_boot=n_boot,
            ablation=ablation,
            compare=compared,
        )
        if final:
            outcome = final_evaluation(
                lambda manifest: evaluate_final(manifest, request),
                manifest_path=paths.split_manifest or manifests_dir / "split-manifest.json",
                log_path=log,
                model=model,
                split_config=split_config,
                compared=tuple(f"{c.name}={c.model}" for c in compared),
            )
        else:
            outcome = run_evaluation(request)
    except (MarketScreenerError, ValueError, OSError) as exc:
        raise _fail(exc) from exc
    rows = {row["name"]: row["macro_f1"] for row in outcome.report["comparison"]}
    scores = ", ".join(f"{name} {value:.4f}" for name, value in rows.items())
    where = ", ".join(str(p) for p in outcome.written)
    journal = f" journaled in {log}" if final else ""
    typer.echo(
        f"OK {'final' if final else 'val'} evaluation of {model}{journal}: macro-F1 {scores}"
    )
    for c in outcome.report.get("compared", []):
        diff = c["model_minus_compared"]
        typer.echo(
            f"compared {c['name']} {c['version']} on {c['rows']} common rows: macro-F1 "
            f"{c['macro_f1']:.4f} (model {c['model_macro_f1_same_rows']:.4f}); model - "
            f"{c['name']} {diff['point']:+.4f} [{diff['low']:+.4f}, {diff['high']:+.4f}] "
            f"({diff['verdict']})"
        )
    typer.echo(f"run {outcome.run_id}; wrote {where}")


def infer_command(
    window: Annotated[Path, typer.Option(help="DS window envelope JSON.")],
    artifacts_dir: ArtifactsOption = None,
    symbols: Annotated[
        str | None, typer.Option(help="Allowed symbols, comma-separated (default: the file's).")
    ] = None,
    now: Annotated[
        dt.datetime | None, typer.Option(help="Clock for the staleness check (UTC); default now.")
    ] = None,
    max_staleness_s: Annotated[float, typer.Option(min=1.0, help="Staleness limit.")] = 900.0,
) -> None:
    """Вывести ms-result.v1 для каждого элемента файла окна, используя активную модель."""
    stamp = now
    if stamp is not None and stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=dt.UTC)
    try:
        results = run_infer(
            InferRequest(
                window=window,
                artifacts_dir=_artifacts(artifacts_dir),
                symbols=tuple(s.strip() for s in symbols.split(",") if s.strip())
                if symbols
                else None,
                now=stamp,
                max_staleness_s=max_staleness_s,
            )
        )
    except (MarketScreenerError, ValueError, OSError) as exc:
        raise _fail(exc) from exc
    for result in results:
        typer.echo(result.model_dump_json())


reproduce_app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="Rebuild a part end to end."
)


@reproduce_app.command("part1")
def reproduce_part1(
    raw_dir: Annotated[Path, typer.Option(help="Raw CSV directory.")] = Path("data/raw"),
    workdir: Annotated[
        Path | None,
        typer.Option(
            help="Output root (default: repository root; build/reproduce-part1 with --fixtures)."
        ),
    ] = None,
    fixtures: Annotated[
        bool, typer.Option("--fixtures", help="Run on fixtures/raw in a scratch workdir.")
    ] = False,
) -> None:
    """data -> labels -> features -> проверка сплита -> train -> evaluate -> activate -> infer."""
    try:
        steps = run_reproduce_part1(raw_dir=raw_dir, workdir=workdir, fixtures=fixtures)
    except (MarketScreenerError, ValueError, OSError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"OK reproduce part1: {steps} steps")
