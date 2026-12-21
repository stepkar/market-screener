"""Генерация ``fixtures/windows`` и ``fixtures/streams``."""

from __future__ import annotations

import argparse
from pathlib import Path

from ms_trend.data.window_fixtures import generate_window_fixtures


def main(argv: list[str] | None = None) -> None:
    """Точка входа CLI: ``--raw`` (CSV) и ``--out`` (директория вывода)."""
    parser = argparse.ArgumentParser(description="Generate DS window and stream fixtures.")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    generate_window_fixtures(args.raw, args.out)


if __name__ == "__main__":
    main()
