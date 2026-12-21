"""Охранный тест: никаких небезопасных форматов (де)сериализации в ``src/``."""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[3] / "src"
FORBIDDEN = re.compile(
    r"\b(?:pickle|cPickle|joblib|dill|cloudpickle|marshal|shelve)\b"
    r"|torch\.load|allow_pickle\s*=\s*True"
)


def test_src_exists() -> None:
    assert any(SRC.rglob("*.py"))


def test_no_pickle_like_usage_in_src() -> None:
    offenders = [
        f"{path.relative_to(SRC)}:{number}: {line.strip()}"
        for path in sorted(SRC.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if FORBIDDEN.search(line)
    ]
    assert offenders == []
