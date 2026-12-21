"""Тесты хелпера git_sha."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from ms_trend.core import vcs
from ms_trend.models import dummy

if TYPE_CHECKING:
    import pytest


def test_git_sha_failure_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_os(*_a: object, **_k: object) -> None:
        raise OSError("no git")

    monkeypatch.setattr(subprocess, "run", raise_os)
    assert vcs.git_sha() == "unknown"

    class Proc:
        returncode = 0
        stdout = "not-a-sha\n"

    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: Proc())
    assert vcs.git_sha() == "unknown"
    Proc.stdout = "b" * 40 + "\n"
    assert vcs.git_sha() == "b" * 40
    assert dummy._git_sha() == "b" * 40
    Proc.returncode = 1
    assert vcs.git_sha() == "unknown"


def test_git_sha_real_is_sha_or_unknown() -> None:
    sha = vcs.git_sha()
    assert sha == "unknown" or len(sha) == 40
