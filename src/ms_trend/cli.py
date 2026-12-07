"""Command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

import ms_trend
from ms_trend.service.contract import export_json_schemas

app = typer.Typer(no_args_is_help=True, add_completion=False)
contracts_app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="JSON Schema contracts."
)
app.add_typer(contracts_app, name="contracts")

_DEFAULT_CONTRACTS_DIR = Path("contracts")


@app.callback()
def _root() -> None:
    """ms-trend command group."""


@app.command()
def version() -> None:
    """Print the installed package version."""
    typer.echo(ms_trend.__version__)


@contracts_app.command("export")
def contracts_export(
    out: Annotated[Path, typer.Option(help="Output directory.")] = _DEFAULT_CONTRACTS_DIR,
) -> None:
    """Write the JSON Schema files of the service contracts."""
    out.mkdir(parents=True, exist_ok=True)
    for name, text in export_json_schemas().items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
        typer.echo(f"wrote {out / name}")


@contracts_app.command("check")
def contracts_check(
    directory: Annotated[
        Path, typer.Option("--dir", help="Directory with exported schemas.")
    ] = _DEFAULT_CONTRACTS_DIR,
) -> None:
    """Exit 1 when exported schema files are missing or differ from the models."""
    drifted: list[str] = []
    for name, text in export_json_schemas().items():
        path = directory / name
        if not path.is_file() or path.read_bytes() != text.encode("utf-8"):
            drifted.append(name)
    if drifted:
        typer.echo(f"drifted or missing: {', '.join(drifted)}; run `make contracts`", err=True)
        raise typer.Exit(code=1)
    typer.echo("contracts up to date")
