"""Shared pytest fixtures."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import pytest

from ms_trend.models.artifact import SUMS_NAME, sha256_hex
from ms_trend.models.dummy import make_dummy_artifact

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

T0 = dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC)


def _make_artifact(
    root: Path, day: int = 7, probs: tuple[float, float, float] = (0.25, 0.5, 0.25)
) -> Path:
    return make_dummy_artifact(root, probs=probs, created_at=T0.replace(day=day))


def _rewrite_sums(path: Path) -> None:
    names = sorted(p.name for p in path.iterdir() if p.name != SUMS_NAME)
    lines = "".join(f"{sha256_hex((path / n).read_bytes())}  {n}\n" for n in names)
    (path / SUMS_NAME).write_text(lines, encoding="utf-8", newline="")


@pytest.fixture
def make_artifact() -> Callable[..., Path]:
    """Factory ``(root, day=7, probs=...) -> artifact dir``; other day/probs => other version."""
    return _make_artifact


@pytest.fixture
def rewrite_sums() -> Callable[[Path], None]:
    """Recompute SHA256SUMS so it matches the current file contents."""
    return _rewrite_sums


@pytest.fixture
def artifacts_dir(tmp_path: Path) -> Path:
    return tmp_path / "artifacts"
