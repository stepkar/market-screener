"""``ms-trend features`` commands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import typer

from ms_trend.core.config import FeatureSetConfig, load_config
from ms_trend.core.errors import ConfigError, DataValidationError
from ms_trend.features.schema import build_feature_schema, write_feature_schema
from ms_trend.features.store import DEFAULT_CHUNK_SIZE, build_feature_dataset
from ms_trend.features.window import check_config

features_app = typer.Typer(no_args_is_help=True, add_completion=False, help="Window features.")

_DEFAULT_CONFIG = Path("configs/features/window_v1_rdlag5.yaml")
_DEFAULT_CLEAN_DIR = Path("data/interim/clean/v1")
_DEFAULT_CLEAN_MANIFEST = Path("manifests/derived/clean-v1.json")
_DEFAULT_OUT = Path("data/features")
_DEFAULT_MANIFEST_DIR = Path("manifests/derived")
_DEFAULT_SCHEMA = Path("manifests/feature-schema.json")


def _load_config(path: Path) -> FeatureSetConfig:
    cfg = load_config(path, FeatureSetConfig)
    try:
        check_config(cfg)
    except ValueError as exc:
        msg = f"invalid feature config {path}: {exc}"
        raise ConfigError(msg) from exc
    return cfg


@features_app.command("build")
def features_build(  # noqa: PLR0913, PLR0917  # one CLI option per parameter
    tf: Annotated[Literal["1m"], typer.Option(help="Timeframe.")] = "1m",
    config: Annotated[Path, typer.Option(help="Feature set YAML.")] = _DEFAULT_CONFIG,
    clean_dir: Annotated[
        Path, typer.Option(help="clean-v1 parquet directory.")
    ] = _DEFAULT_CLEAN_DIR,
    clean_manifest: Annotated[
        Path | None,
        typer.Option(help=f"clean-v1 manifest to verify (default dir: {_DEFAULT_CLEAN_MANIFEST})."),
    ] = None,
    out: Annotated[Path, typer.Option(help="Feature matrix root directory.")] = _DEFAULT_OUT,
    manifest_out: Annotated[
        Path | None,
        typer.Option(
            help="Derived manifest path (default manifests/derived/features-<tf>-<ver>.json)."
        ),
    ] = None,
    schema_out: Annotated[Path, typer.Option(help="Feature schema JSON.")] = _DEFAULT_SCHEMA,
    symbol: Annotated[
        list[str] | None, typer.Option(help="Restrict to this symbol (repeatable).")
    ] = None,
    chunk_size: Annotated[
        int, typer.Option(min=1, help="Windows gathered per chunk.")
    ] = DEFAULT_CHUNK_SIZE,
) -> None:
    """Build the offline feature matrix from clean-v1 (the same builder the service calls)."""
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
        cfg = _load_config(config)
        manifest_path = (
            manifest_out
            if manifest_out is not None
            else _DEFAULT_MANIFEST_DIR / f"features-{tf}-{cfg.version}.json"
        )
        built = build_feature_dataset(
            clean_dir,
            out_root=out,
            manifest_out=manifest_path,
            schema_out=schema_out,
            config=cfg,
            clean_manifest=clean_manifest_path,
            symbols=symbol,
            chunk_size=chunk_size,
        )
    except (DataValidationError, ConfigError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    state = "written" if built.manifest_written else "unchanged"
    typer.echo(
        f"OK {built.manifest.details['symbols']} symbols {built.windows} windows x "
        f"{built.schema['n_features']} features -> {built.out_dir}, "
        f"manifest {manifest_path} ({state}), schema {schema_out} "
        f"({'written' if built.schema_written else 'unchanged'}, "
        f"hash {built.schema['schema_hash'][:12]})"
    )


@features_app.command("schema")
def features_schema(
    config: Annotated[Path, typer.Option(help="Feature set YAML.")] = _DEFAULT_CONFIG,
    out: Annotated[Path, typer.Option(help="Feature schema JSON.")] = _DEFAULT_SCHEMA,
) -> None:
    """Write the feature schema generated from the code (needs no data)."""
    try:
        schema = build_feature_schema(_load_config(config))
        written = write_feature_schema(schema, out)
    except (ConfigError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"OK {schema['n_features']} features, hash {schema['schema_hash'][:12]} -> {out} "
        f"({'written' if written else 'unchanged'})"
    )
