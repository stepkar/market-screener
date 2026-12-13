"""``ms-trend research`` commands (train-only analyses; never reads the test period)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from ms_trend.core.config import (
    DirectionStateLabelerConfig,
    SplitConfig,
    load_config,
    load_symbols_file,
)
from ms_trend.core.errors import ConfigError, DataValidationError
from ms_trend.data.clean import read_clean
from ms_trend.data.splits import to_ms
from ms_trend.evaluation.access_log import DEFAULT_LOG_PATH, read_access_log
from ms_trend.research.label_sensitivity import SensitivityGrid, run_label_sensitivity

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
