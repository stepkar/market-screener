"""Команды ``ms-trend labels``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import typer

from ms_trend.core.config import DirectionStateLabelerConfig, load_config
from ms_trend.core.errors import ConfigError, DataValidationError
from ms_trend.labels.store import build_direction_dataset

labels_app = typer.Typer(no_args_is_help=True, add_completion=False, help="Label generators.")

_DEFAULT_CLEAN_DIR = Path("data/interim/clean/v1")
_DEFAULT_CLEAN_MANIFEST = Path("manifests/derived/clean-v1.json")
_DEFAULT_OUT = Path("data/labels")
_DEFAULT_MANIFEST_DIR = Path("manifests/derived")
_DEFAULT_DEFINITION = Path("manifests/label-definition.json")


def _load_config(task: str, tf: str, path: Path | None) -> DirectionStateLabelerConfig:
    if path is not None:
        return load_config(path, DirectionStateLabelerConfig)
    default = Path("configs/labels") / task / f"{tf}.yaml"
    if default.is_file():
        return load_config(default, DirectionStateLabelerConfig)
    typer.echo(f"warning: {default} not found, using the built-in defaults", err=True)
    return DirectionStateLabelerConfig(kind="direction_state")


@labels_app.command("build")
def labels_build(  # noqa: PLR0913, PLR0917  # по одной CLI-опции на параметр
    task: Annotated[
        Literal["direction_state"], typer.Option(help="Label task.")
    ] = "direction_state",
    tf: Annotated[Literal["1m"], typer.Option(help="Timeframe.")] = "1m",
    config: Annotated[
        Path | None,
        typer.Option(help="Labeler YAML (default configs/labels/<task>/<tf>.yaml)."),
    ] = None,
    clean_dir: Annotated[
        Path, typer.Option(help="clean-v1 parquet directory.")
    ] = _DEFAULT_CLEAN_DIR,
    clean_manifest: Annotated[
        Path | None,
        typer.Option(help=f"clean-v1 manifest to verify (default dir: {_DEFAULT_CLEAN_MANIFEST})."),
    ] = None,
    out: Annotated[Path, typer.Option(help="Labels root directory.")] = _DEFAULT_OUT,
    manifest_out: Annotated[
        Path | None,
        typer.Option(
            help="Derived manifest path (default manifests/derived/labels-<task>-<tf>-<ver>.json)."
        ),
    ] = None,
    definition_out: Annotated[
        Path, typer.Option(help="Label definition JSON.")
    ] = _DEFAULT_DEFINITION,
) -> None:
    """Построить метки состояния направления из clean-v1 (читает close, segment_id, stale_run)."""
    clean_manifest_path = clean_manifest
    if clean_manifest_path is None and clean_dir == _DEFAULT_CLEAN_DIR:
        if _DEFAULT_CLEAN_MANIFEST.is_file():
            clean_manifest_path = _DEFAULT_CLEAN_MANIFEST
        else:
            typer.echo(
                f"warning: manifest {_DEFAULT_CLEAN_MANIFEST} not found, clean data not verified",
                err=True,
            )
    elif clean_manifest_path is None:
        typer.echo("warning: no --clean-manifest given, clean data not verified", err=True)
    try:
        cfg = _load_config(task, tf, config)
        manifest_path = (
            manifest_out
            if manifest_out is not None
            else _DEFAULT_MANIFEST_DIR / f"labels-{task}-{tf}-{cfg.label_version}.json"
        )
        built = build_direction_dataset(
            clean_dir,
            out_root=out,
            manifest_out=manifest_path,
            definition_out=definition_out,
            config=cfg,
            clean_manifest=clean_manifest_path,
        )
    except (DataValidationError, ConfigError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    stats = built.stats
    shares = ", ".join(f"{name} {share:.1%}" for name, share in stats.class_share.items())
    state = "written" if built.manifest_written else "unchanged"
    typer.echo(
        f"OK {built.manifest.details['symbols']} symbols {stats.rows} rows, "
        f"{stats.defined} labelled ({shares}), "
        f"{stats.switches_per_1000_bars:.1f} switches/1000 bars -> {built.out_dir}, "
        f"manifest {manifest_path} ({state}), definition {definition_out}"
    )
