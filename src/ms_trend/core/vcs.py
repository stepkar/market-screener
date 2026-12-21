"""Хелперы для работы с системой контроля версий."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Final

_GIT_SHA_RE: Final = re.compile(r"^[0-9a-f]{40}$")
_GIT_TIMEOUT_S: Final = 5.0


def git_sha() -> str:
    """Вернуть SHA коммита git HEAD для дерева исходников или ``"unknown"``."""
    try:
        proc = subprocess.run(  # фиксированный argv, без пользовательского ввода
            ["git", "rev-parse", "HEAD"],  # noqa: S607  # запуск git из PATH намеренный
            capture_output=True,
            text=True,
            check=False,
            timeout=_GIT_TIMEOUT_S,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and _GIT_SHA_RE.fullmatch(sha) else "unknown"
