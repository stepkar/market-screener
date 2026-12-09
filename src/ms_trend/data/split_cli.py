"""``ms-trend split`` commands."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated

import typer

from ms_trend.core.config import (
    DirectionStateLabelerConfig,
    SplitConfig,
    config_hash,
    load_config,
    load_symbols_file,
)
from ms_trend.core.errors import DataValidationError, MarketScreenerError
from ms_trend.core.vcs import git_sha
from ms_trend.data.derived_manifest import read_derived_manifest
from ms_trend.data.split_manifest import (
    DEFAULT_MANIFEST_PATH,
    build_split_manifest,
    check_manifest,
    freeze_manifest,
    input_digests,
)
from ms_trend.data.splits import build_split, prepare_examples

split_app = typer.Typer(no_args_is_help=True, add_completion=False, help="Split freeze.")

_DEFAULT_CONFIG = Path("configs/split.yaml")
_DEFAULT_LABELER = Path("configs/labels/direction_state/1m.yaml")
_DEFAULT_CLEAN_DIR = Path("data/interim/clean/v1")
_DEFAULT_CLEAN_MANIFEST = Path("manifests/derived/clean-v1.json")
_DEFAULT_LABELS_ROOT = Path("data/labels/direction_state/1m")
_DEFAULT_LABELS_MANIFEST_DIR = Path("manifests/derived")
_DEFAULT_UNIVERSE = Path("manifests/universe-v1.json")


def _check_labels_match(manifest_path: Path, labeler: DirectionStateLabelerConfig) -> None:
    recorded = read_derived_manifest(manifest_path)
    if recorded.version != labeler.label_version or recorded.params.get(
        "params_hash"
    ) != config_hash(labeler):
        msg = f"labels in {manifest_path} were built with other labeler parameters than the config"
        raise DataValidationError(msg)


@split_app.command("freeze")
def split_freeze(  # noqa: PLR0912, PLR0913, PLR0917  # one CLI option per parameter
    config: Annotated[Path, typer.Option(help="Split YAML.")] = _DEFAULT_CONFIG,
    labeler_config: Annotated[Path, typer.Option(help="Labeler YAML.")] = _DEFAULT_LABELER,
    clean_dir: Annotated[
        Path, typer.Option(help="clean-v1 parquet directory.")
    ] = _DEFAULT_CLEAN_DIR,
    clean_manifest: Annotated[
        Path | None,
        typer.Option(help=f"clean-v1 manifest to verify (default dir: {_DEFAULT_CLEAN_MANIFEST})."),
    ] = None,
    labels_dir: Annotated[
        Path | None, typer.Option(help="Labels directory (default data/labels/.../<version>).")
    ] = None,
    labels_manifest: Annotated[
        Path | None,
        typer.Option(help="Labels derived manifest (default manifests/derived/labels-...json)."),
    ] = None,
    universe: Annotated[
        Path | None,
        typer.Option(help=f"Universe manifest (default {_DEFAULT_UNIVERSE} when it exists)."),
    ] = None,
    no_universe: Annotated[
        bool, typer.Option("--no-universe", help="Use every symbol of clean.")
    ] = False,
    out: Annotated[Path, typer.Option(help="Split manifest path.")] = DEFAULT_MANIFEST_PATH,
    force: Annotated[
        bool, typer.Option("--force", help="Freeze again although a different split is frozen.")
    ] = False,
    check: Annotated[
        bool,
        typer.Option(
            "--check", help="Write nothing; exit 1 unless --out holds exactly this split."
        ),
    ] = False,
) -> None:
    """Compute the calendar split with purge, embargo and folds, and freeze it as a manifest."""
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
    universe_path = universe
    if universe_path is None and not no_universe and _DEFAULT_UNIVERSE.is_file():
        universe_path = _DEFAULT_UNIVERSE
    if no_universe:
        universe_path = None
    if universe_path is None:
        typer.echo("warning: no universe: the split covers every symbol of clean", err=True)
    try:
        split_cfg = load_config(config, SplitConfig)
        labeler = load_config(labeler_config, DirectionStateLabelerConfig)
        labels_path = (
            labels_dir if labels_dir is not None else _DEFAULT_LABELS_ROOT / labeler.label_version
        )
        labels_manifest_path = labels_manifest
        if labels_manifest_path is None:
            default = (
                _DEFAULT_LABELS_MANIFEST_DIR
                / f"labels-direction_state-1m-{labeler.label_version}.json"
            )
            if default.is_file():
                labels_manifest_path = default
            else:
                typer.echo(f"warning: {default} not found, labels not verified", err=True)
        if labels_manifest_path is not None:
            _check_labels_match(labels_manifest_path, labeler)
        symbols = None if universe_path is None else load_symbols_file(universe_path)
        examples = prepare_examples(
            clean_dir,
            labels_path,
            clean_manifest=clean_manifest_path,
            labels_manifest=labels_manifest_path,
            symbols=symbols,
        )
        split = build_split(examples.frame, split_cfg, labeler_purge_bars=labeler.purge_bars)
        manifest = build_split_manifest(
            examples,
            split,
            split_cfg,
            labeler,
            frozen_at=dt.datetime.now(dt.UTC),
            code_version=git_sha(),
            inputs=input_digests(
                clean_manifest=clean_manifest_path,
                labels_manifest=labels_manifest_path,
                universe=universe_path,
            ),
            universe_symbols=None if symbols is None else len(symbols),
        )
        if check:
            check_manifest(manifest, out)
            typer.echo(f"OK {out} matches the split rebuilt from the current data")
            return
        outcome = freeze_manifest(manifest, out, force=force)
    except (MarketScreenerError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    sizes = ", ".join(f"{n} {p.counts.examples}" for n, p in manifest.parts.items())
    typer.echo(
        f"OK {outcome} {out}: {sizes}; {len(manifest.folds)} folds ({manifest.fold_unit}); "
        f"purge {manifest.purge.bars} bars, embargo {manifest.embargo.bars} bars"
    )
