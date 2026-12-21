"""``MS_ALLOWED_SYMBOLS_FILE``: файл юниверса (JSON или текст) заполняет ``allowed_symbols``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from ms_trend.core.config import ServiceSettings, load_symbols_file

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ServiceSettings.model_fields:
        monkeypatch.delenv(f"MS_{name.upper()}", raising=False)


def test_text_file_with_comments_and_commas(tmp_path: Path) -> None:
    path = tmp_path / "u.txt"
    path.write_text("ASTR, 1000PEPE  # liquid\n\n0G\n", encoding="utf-8")
    assert load_symbols_file(path) == ("ASTR", "1000PEPE", "0G")


@pytest.mark.parametrize(
    "payload",
    [
        ["ASTR", "1000PEPE"],
        {"symbols": ["ASTR", "1000PEPE"]},
        {"universe": [{"symbol": "ASTR"}, {"symbol": "1000PEPE"}]},
    ],
)
def test_json_shapes(tmp_path: Path, payload: object) -> None:
    path = tmp_path / "u.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_symbols_file(path) == ("ASTR", "1000PEPE")


@pytest.mark.parametrize("text", ["{}", "[1]", '{"symbols": []}', "not json", '{"symbols": [""]}'])
def test_bad_json_is_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "u.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="symbols file"):
        load_symbols_file(path)


def test_empty_text_and_missing_file(tmp_path: Path) -> None:
    empty = tmp_path / "e.txt"
    empty.write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no symbols"):
        load_symbols_file(empty)
    with pytest.raises(ValueError, match="cannot read"):
        load_symbols_file(tmp_path / "missing.txt")


def test_env_file_fills_symbols(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "u.txt"
    path.write_text("ASTR\n1000PEPE\n", encoding="utf-8")
    monkeypatch.setenv("MS_ALLOWED_SYMBOLS_FILE", str(path))
    assert ServiceSettings().allowed_symbols == ("ASTR", "1000PEPE")


def test_explicit_symbols_override_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "u.txt"
    path.write_text("ASTR\n", encoding="utf-8")
    monkeypatch.setenv("MS_ALLOWED_SYMBOLS_FILE", str(path))
    monkeypatch.setenv("MS_ALLOWED_SYMBOLS", "BTCUSDT")
    assert ServiceSettings().allowed_symbols == ("BTCUSDT",)


def test_empty_env_file_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MS_ALLOWED_SYMBOLS_FILE", "")
    settings = ServiceSettings()
    assert settings.allowed_symbols == ()
    assert settings.allowed_symbols_file is None


def test_missing_file_fails_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MS_ALLOWED_SYMBOLS_FILE", str(tmp_path / "nope.json"))
    with pytest.raises(ValidationError):
        ServiceSettings()
