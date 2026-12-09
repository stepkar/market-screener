"""Evaluate models: ``python -m ms_trend.evaluate ...``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ms_trend.data.split_manifest import SplitManifest


def evaluate_final(manifest: SplitManifest, model: str) -> None:
    """Evaluate ``model`` on the frozen test period (``ms-trend evaluate --final``)."""
    raise NotImplementedError("S3.4")


def main() -> int:
    """Evaluate entry point."""
    raise NotImplementedError("S3.4")


if __name__ == "__main__":
    raise SystemExit(main())
