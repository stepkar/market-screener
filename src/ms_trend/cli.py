"""Command-line interface."""

from __future__ import annotations

import typer

import ms_trend

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def _root() -> None:
    """ms-trend command group."""


@app.command()
def version() -> None:
    """Print the installed package version."""
    typer.echo(ms_trend.__version__)
