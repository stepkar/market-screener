"""``ms-trend research`` commands (train-only analyses; never reads the test period)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from ms_trend.core.config import (
    DirectionStateLabelerConfig,
    ServiceSettings,
    SplitConfig,
    TaskConfig,
    load_config,
    load_symbols_file,
)
from ms_trend.core.errors import ConfigError, DataValidationError, MarketScreenerError
from ms_trend.data.clean import read_clean
from ms_trend.data.splits import to_ms
from ms_trend.evaluation.access_log import DEFAULT_LOG_PATH, read_access_log
from ms_trend.research.ablation import AblationRequest, default_variants, run_ablation
from ms_trend.research.error_analysis import (
    ErrorAnalysisRequest,
    default_evaluation_json,
    run_error_analysis,
)
from ms_trend.research.label_sensitivity import SensitivityGrid, run_label_sensitivity
from ms_trend.research.model_zoo import (
    GRID_SIZE,
    ROW_NAMES,
    ModelZooRequest,
    run_model_zoo,
)
from ms_trend.research.paper_trade import (
    DEFAULT_LIVE_PAPER_JSON,
    PaperTradeRequest,
    run_paper_trade,
    run_recorded_paper_trade,
)
from ms_trend.workflow import DataPaths

research_app = typer.Typer(no_args_is_help=True, add_completion=False, help="Train-only research.")


@research_app.command("label-sensitivity")
def label_sensitivity(  # noqa: PLR0913, PLR0917
    clean_dir: Annotated[Path, typer.Option(help="clean-v1 directory.")] = Path(
        "data/interim/clean/v1"
    ),
    universe: Annotated[Path, typer.Option(help="Universe manifest.")] = Path(
        "manifests/universe-v1.json"
    ),
    labeler_config: Annotated[Path, typer.Option(help="Base labeler config (alpha, W, ...).")] = (
        Path("configs/labels/direction_state/1m.yaml")
    ),
    split_config: Annotated[Path, typer.Option(help="Split config (train_end).")] = Path(
        "configs/split.yaml"
    ),
    interim_dir: Annotated[Path, typer.Option(help="Where grid.csv is written.")] = Path(
        "data/interim/research/label_sensitivity"
    ),
    report: Annotated[Path, typer.Option(help="Markdown report.")] = Path(
        "reports/label-sensitivity.md"
    ),
    access_log: Annotated[Path, typer.Option(help="Test access journal.")] = DEFAULT_LOG_PATH,
) -> None:
    """Grid H x k x rho x m on train and universe only; writes the table and the report."""
    try:
        base = load_config(labeler_config, DirectionStateLabelerConfig)
        split = load_config(split_config, SplitConfig)
        if split.train_end is None:
            raise ConfigError("split config needs an absolute train_end")
        symbols = load_symbols_file(universe)
        clean = read_clean(clean_dir, symbols=symbols)
        entries = len(read_access_log(access_log)) if access_log.is_file() else 0
        table, candidates = run_label_sensitivity(
            clean,
            base,
            grid=SensitivityGrid(),
            train_end_ms=to_ms(split.train_end),
            interim_dir=interim_dir,
            report_path=report,
            access_log_entries=entries,
        )
    except (DataValidationError, ConfigError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"OK {len(table)} grid points, {len(candidates)} candidates -> {report}")


def _optional(path: Path) -> Path | None:
    return path if path.is_file() else None


@research_app.command("ablation")
def ablation(  # noqa: PLR0913, PLR0917  # one CLI option per parameter
    config: Annotated[Path, typer.Option(help="Base task config.")] = Path(
        "configs/models/direction_1m.yaml"
    ),
    split_config: Annotated[Path, typer.Option(help="Split config of the frozen split.")] = Path(
        "configs/split.yaml"
    ),
    labeler_config: Annotated[Path, typer.Option(help="Labeler config.")] = Path(
        "configs/labels/direction_state/1m.yaml"
    ),
    clean_dir: Annotated[Path, typer.Option(help="clean-v1 directory.")] = Path(
        "data/interim/clean/v1"
    ),
    labels_root: Annotated[Path, typer.Option(help="Labels root.")] = Path("data/labels"),
    features_root: Annotated[Path, typer.Option(help="Base feature matrix root.")] = Path(
        "data/features"
    ),
    manifests_dir: Annotated[Path, typer.Option(help="Manifests directory.")] = Path("manifests"),
    work_dir: Annotated[
        Path, typer.Option(help="Per-variant configs, features, artifacts and results.")
    ] = Path("data/interim/research/ablation"),
    out: Annotated[Path, typer.Option(help="Summary JSON (for `evaluate --ablation`).")] = Path(
        "reports/ablation.json"
    ),
    report: Annotated[Path, typer.Option(help="Markdown table.")] = Path("reports/ablation.md"),
    n_boot: Annotated[int, typer.Option(min=1, help="Bootstrap resamples per variant.")] = 100,
    only: Annotated[
        list[str] | None, typer.Option(help="Run only this variant (repeatable).")
    ] = None,
    keep_features: Annotated[
        bool, typer.Option("--keep-features", help="Keep the per-variant feature matrices.")
    ] = False,
    list_variants: Annotated[
        bool, typer.Option("--list", help="Print the variants and exit.")
    ] = False,
) -> None:
    """Retrain the model per variant (rd lag/removal, groups, model, calibration); val only."""
    try:
        task = load_config(config, TaskConfig)
        if list_variants:
            for variant in default_variants(task):
                typer.echo(f"{variant.name}: {variant.note}")
            return
        labeler = load_config(labeler_config, DirectionStateLabelerConfig)
        derived = manifests_dir / "derived"
        paths = DataPaths(
            clean_dir=clean_dir,
            clean_manifest=_optional(derived / "clean-v1.json"),
            labels_dir=labels_root / "direction_state" / "1m" / labeler.label_version,
            labels_manifest=_optional(
                derived / f"labels-direction_state-1m-{labeler.label_version}.json"
            ),
            features_root=features_root,
            features_manifest=_optional(derived / f"features-1m-{task.features.version}.json"),
            universe=_optional(manifests_dir / "universe-v1.json"),
            split_manifest=manifests_dir / "split-manifest.json",
        )
        summary = run_ablation(
            AblationRequest(
                config=config,
                split_config=split_config,
                labeler_config=labeler_config,
                paths=paths,
                work_dir=work_dir,
                out_json=out,
                out_md=report,
                n_boot=n_boot,
                only=tuple(only or ()),
                keep_features=keep_features,
            ),
            log=typer.echo,
        )
    except (MarketScreenerError, ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"OK {len(summary['rows'])} variants -> {out}, {report}")


@research_app.command("model-zoo")
def model_zoo(  # noqa: PLR0913, PLR0917  # one CLI option per parameter
    config: Annotated[Path, typer.Option(help="Base task config (LightGBM).")] = Path(
        "configs/models/direction_1m.yaml"
    ),
    split_config: Annotated[Path, typer.Option(help="Split config of the frozen split.")] = Path(
        "configs/split.yaml"
    ),
    labeler_config: Annotated[Path, typer.Option(help="Labeler config.")] = Path(
        "configs/labels/direction_state/1m.yaml"
    ),
    clean_dir: Annotated[Path, typer.Option(help="clean-v1 directory.")] = Path(
        "data/interim/clean/v1"
    ),
    labels_root: Annotated[Path, typer.Option(help="Labels root.")] = Path("data/labels"),
    features_root: Annotated[Path, typer.Option(help="Base feature matrix root.")] = Path(
        "data/features"
    ),
    manifests_dir: Annotated[Path, typer.Option(help="Manifests directory.")] = Path("manifests"),
    work_dir: Annotated[
        Path, typer.Option(help="Search and final caches, variant features.")
    ] = Path("data/interim/research/model-zoo"),
    out: Annotated[Path, typer.Option(help="Summary JSON.")] = Path(
        "reports/model-comparison.json"
    ),
    report: Annotated[Path, typer.Option(help="Markdown table.")] = Path(
        "reports/model-comparison.md"
    ),
    ablation: Annotated[Path, typer.Option(help="Ablation summary (sanity check).")] = Path(
        "reports/ablation.json"
    ),
    access_log: Annotated[Path, typer.Option(help="Test access journal (counted only).")] = (
        DEFAULT_LOG_PATH
    ),
    n_boot: Annotated[int, typer.Option(min=1, help="Bootstrap resamples per row.")] = 200,
    grid_size: Annotated[
        int, typer.Option(min=1, max=GRID_SIZE, help="Configs per learner (the tuning budget).")
    ] = GRID_SIZE,
    only: Annotated[list[str] | None, typer.Option(help="Run only this row (repeatable).")] = None,
    keep_features: Annotated[
        bool, typer.Option("--keep-features", help="Keep the variant feature matrices.")
    ] = False,
    list_rows: Annotated[bool, typer.Option("--list", help="Print the rows and exit.")] = False,
) -> None:
    """Compare learners on val under one pipeline (equal tuning budget); never reads test."""
    if list_rows:
        for name in ROW_NAMES:
            typer.echo(name)
        return
    try:
        task = load_config(config, TaskConfig)
        labeler = load_config(labeler_config, DirectionStateLabelerConfig)
        derived = manifests_dir / "derived"
        paths = DataPaths(
            clean_dir=clean_dir,
            clean_manifest=_optional(derived / "clean-v1.json"),
            labels_dir=labels_root / "direction_state" / "1m" / labeler.label_version,
            labels_manifest=_optional(
                derived / f"labels-direction_state-1m-{labeler.label_version}.json"
            ),
            features_root=features_root,
            features_manifest=_optional(derived / f"features-1m-{task.features.version}.json"),
            universe=_optional(manifests_dir / "universe-v1.json"),
            split_manifest=manifests_dir / "split-manifest.json",
        )
        summary = run_model_zoo(
            ModelZooRequest(
                config=config,
                split_config=split_config,
                labeler_config=labeler_config,
                paths=paths,
                work_dir=work_dir,
                out_json=out,
                out_md=report,
                access_log=access_log,
                n_boot=n_boot,
                only=tuple(only or ()),
                grid_size=grid_size,
                ablation_json=_optional(ablation),
                keep_features=keep_features,
            ),
            log=typer.echo,
        )
    except (MarketScreenerError, ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"OK {len(summary['rows'])} rows -> {out}, {report}")


@research_app.command("error-analysis")
def error_analysis(  # noqa: PLR0913, PLR0917  # one CLI option per parameter
    config: Annotated[Path, typer.Option(help="Task config of the model.")] = Path(
        "configs/models/direction_1m.yaml"
    ),
    split_config: Annotated[Path, typer.Option(help="Split config of the frozen split.")] = Path(
        "configs/split.yaml"
    ),
    labeler_config: Annotated[Path, typer.Option(help="Labeler config.")] = Path(
        "configs/labels/direction_state/1m.yaml"
    ),
    clean_dir: Annotated[Path, typer.Option(help="clean-v1 directory.")] = Path(
        "data/interim/clean/v1"
    ),
    labels_root: Annotated[Path, typer.Option(help="Labels root.")] = Path("data/labels"),
    features_root: Annotated[Path, typer.Option(help="Feature matrix root.")] = Path(
        "data/features"
    ),
    manifests_dir: Annotated[Path, typer.Option(help="Manifests directory.")] = Path("manifests"),
    artifacts_dir: Annotated[
        Path | None, typer.Option(help="Artifacts (default MS_ARTIFACTS_DIR).")
    ] = None,
    model: Annotated[str, typer.Option(help="Model version, path or `active`.")] = "active",
    evaluation: Annotated[
        Path | None,
        typer.Option(help="evaluation.json of the final run (default: newest in --runs-dir)."),
    ] = None,
    runs_dir: Annotated[Path, typer.Option(help="Run logs.")] = Path("runs"),
    ablation: Annotated[Path, typer.Option(help="Ablation summary JSON.")] = Path(
        "reports/ablation.json"
    ),
    access_log: Annotated[Path, typer.Option(help="Test access journal (counted only).")] = (
        DEFAULT_LOG_PATH
    ),
    figures_dir: Annotated[Path, typer.Option(help="PNG directory.")] = Path(
        "reports/figures/error-analysis"
    ),
    out: Annotated[Path, typer.Option(help="Markdown report.")] = Path("reports/error-analysis.md"),
    out_json: Annotated[Path, typer.Option(help="Analysis JSON (source of the text).")] = Path(
        "reports/error-analysis.json"
    ),
) -> None:
    """Error analysis: test from the saved final report, val rescored; tables, PNGs, text."""
    try:
        task = load_config(config, TaskConfig)
        labeler = load_config(labeler_config, DirectionStateLabelerConfig)
        derived = manifests_dir / "derived"
        paths = DataPaths(
            clean_dir=clean_dir,
            clean_manifest=_optional(derived / "clean-v1.json"),
            labels_dir=labels_root / "direction_state" / "1m" / labeler.label_version,
            labels_manifest=_optional(
                derived / f"labels-direction_state-1m-{labeler.label_version}.json"
            ),
            features_root=features_root,
            features_manifest=_optional(derived / f"features-1m-{task.features.version}.json"),
            universe=_optional(manifests_dir / "universe-v1.json"),
            split_manifest=manifests_dir / "split-manifest.json",
        )
        analysis = run_error_analysis(
            ErrorAnalysisRequest(
                config=config,
                paths=paths,
                artifacts_dir=artifacts_dir or ServiceSettings().artifacts_dir,
                model=model,
                evaluation_json=evaluation or default_evaluation_json(runs_dir),
                out_json=out_json,
                out_md=out,
                figures_dir=figures_dir,
                split_config=split_config,
                labeler_config=labeler_config,
                ablation_json=ablation,
                access_log=access_log,
            )
        )
    except (MarketScreenerError, ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"OK val {analysis['val']['rows_scored']} rows, {len(analysis['figure_links'])} figures "
        f"-> {out}, {out_json}"
    )


@research_app.command("paper-trade")
def paper_trade(  # noqa: PLR0913, PLR0917  # one CLI option per parameter
    part: Annotated[str, typer.Option(help="Part to replay: val or test (as in the config).")] = (
        "val"
    ),
    config: Annotated[Path, typer.Option(help="Frozen paper trading rules.")] = Path(
        "configs/paper_trade.yaml"
    ),
    predictions: Annotated[
        Path | None, typer.Option(help="Saved predictions parquet (default: the config's).")
    ] = None,
    clean_dir: Annotated[Path, typer.Option(help="clean-v1 directory.")] = Path(
        "data/interim/clean/v1"
    ),
    out: Annotated[
        Path | None, typer.Option(help="Markdown report (default reports/paper-trading.md).")
    ] = None,
    out_json: Annotated[
        Path | None,
        typer.Option(
            help="Report JSON (default reports/paper-trading.json; with --recorded "
            "state/live-paper-trading.json, git-ignored: the data is the customer's)."
        ),
    ] = None,
    figures_dir: Annotated[Path, typer.Option(help="PNG directory.")] = Path(
        "reports/figures/paper-trading"
    ),
    rule_based: Annotated[bool, typer.Option(help="Also replay the rule-based baseline.")] = True,
    recorded: Annotated[
        Path | None,
        typer.Option(
            help="Online paper trading from API recordings (file or directory of "
            "api-*.jsonl.gz) instead of saved predictions; needs the active model artifact."
        ),
    ] = None,
) -> None:
    """Paper trading: offline replay of saved predictions, or online from API recordings."""
    if recorded is not None:
        _paper_trade_recorded(recorded, out_json or DEFAULT_LIVE_PAPER_JSON)
        return
    out = out or Path("reports/paper-trading.md")
    out_json = out_json or Path("reports/paper-trading.json")
    try:
        report = run_paper_trade(
            PaperTradeRequest(
                config=config,
                part=part,
                clean_dir=clean_dir,
                out_json=out_json,
                out_md=out,
                figures_dir=figures_dir,
                predictions=predictions,
                rule_based=rule_based,
            )
        )
    except (MarketScreenerError, ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"OK {part}: {report['parts'][part]['bars']} bars -> {out}, {out_json}")


def _paper_trade_recorded(recorded: Path, out_json: Path) -> None:
    try:
        report = run_recorded_paper_trade(recorded, out_json)
    except (MarketScreenerError, ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    portfolio = report["paper"]["portfolio"]
    typer.echo(
        f"OK recorded: {report['envelopes']} envelopes, "
        f"{report['paper']['pending_signals']} pending signals, "
        f"net {portfolio['total_bps']} bps -> {out_json}"
    )
