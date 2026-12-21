"""Документы части 1: README, карточка модели и черновик сдачи согласованы с репозиторием."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest

from ms_trend.reports import regenerate_model_card, render_model_card

if TYPE_CHECKING:
    from .conftest import Part1

ROOT: Final = Path(__file__).resolve().parents[3]
README: Final = ROOT / "README.md"
CARD: Final = ROOT / "reports/model-card.md"
SUBMISSION: Final = ROOT / "docs/submission-part1.md"
DOCS: Final = (README, CARD, SUBMISSION)
NOT_IN_GIT: Final = ("artifacts/", "deployment/.env")

_CODE: Final = re.compile(r"`([^`\n]+)`")
_LINK: Final = re.compile(r"\]\(([^)\s]+)\)")
_NUMBER: Final = re.compile(r"(?<![\w.])\d+(?:\.\d+)+|(?<![\w.])\d{4,}(?![\w.])")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _looks_like_path(token: str) -> bool:
    return " " not in token and "<" not in token and "/" in token and not token.startswith("-")


def _is_data(token: str) -> bool:
    """Данные заказчика и плейсхолдеры намеренно не хранятся в git."""
    return token.strip("/").startswith("data") or "*" in token or "YYYY" in token


def test_table_paths_exist() -> None:
    text = _text(README)
    section = text.split("## Пункт ТЗ", 1)[1].split("\n## ", 1)[0]  # noqa: RUF001
    paths = [
        token
        for line in section.splitlines()
        if line.startswith("|")
        for token in _CODE.findall(line.split("|")[2])
    ]
    assert len(paths) >= 20
    missing = [p for p in paths if not (ROOT / p).exists()]
    assert not missing


@pytest.mark.parametrize("doc", list(DOCS), ids=lambda p: p.name)
def test_links_and_cited_paths_exist(doc: Path) -> None:
    text = _text(doc)
    missing = []
    for target in _LINK.findall(text):
        if target.startswith(("http://", "https://", "#")):
            continue
        if not (doc.parent / target.split("#", 1)[0]).exists():
            missing.append(target)
    for token in _CODE.findall(text):
        if _looks_like_path(token) and not token.startswith(NOT_IN_GIT) and not _is_data(token):
            candidate = ROOT / token
            if not candidate.exists() and not (doc.parent / token).exists():
                missing.append(token)
    assert not missing


def _makefile_targets() -> set[str]:
    return set(re.findall(r"^([a-z0-9-]+):", _text(ROOT / "Makefile"), re.MULTILINE))


@pytest.mark.parametrize("doc", list(DOCS), ids=lambda p: p.name)
def test_make_targets_exist(doc: Path) -> None:
    used = set(re.findall(r"\bmake ([a-z][a-z0-9-]*)", _text(doc)))
    assert used - _makefile_targets() == set()


def test_readme_lists_every_part1_target() -> None:
    used = set(re.findall(r"\bmake ([a-z][a-z0-9-]*)", _text(README)))
    for target in ("reproduce-part1", "check", "e2e", "model-card", "data-verify-shipped"):
        assert target in used


def _claims(doc: Path) -> set[str]:
    text = _text(doc)
    if doc == README:
        text = re.sub(r"## Требования.*?(?=\n## )", "", text, flags=re.DOTALL)
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = _CODE.sub("", text)
    text = _LINK.sub("]", text)
    found = set(_NUMBER.findall(text))
    return {n for n in found if not (n.isdigit() and 1990 <= int(n) <= 2100)}


@pytest.mark.parametrize("doc", list(DOCS), ids=lambda p: p.name)
def test_numbers_come_from_committed_reports(doc: Path) -> None:
    corpus = "\n".join(_text(p) for p in sorted((ROOT / "reports").glob("*.md")) if p != doc)
    unknown = sorted(n for n in _claims(doc) if n not in corpus)
    assert unknown == []


def test_regenerating_the_card_does_not_touch_journal_or_runs(part1: Part1, tmp_path: Path) -> None:
    run = sorted((part1.work / "runs").glob("evaluate-final-*/evaluation.json"))[0]
    journal = part1.work / "reports/test-access-log.json"

    def snapshot() -> dict[str, bytes]:
        return {
            str(p.relative_to(part1.work)): p.read_bytes()
            for p in sorted(part1.work.rglob("*"))
            if p.is_file() and ("runs" in p.parts or p == journal)
        }

    before = snapshot()
    entries = len(json.loads(journal.read_text(encoding="utf-8"))["entries"])
    out = tmp_path / "out/model-card.md"
    text = regenerate_model_card(run, out)
    assert out.read_text(encoding="utf-8") == text
    assert text == render_model_card(json.loads(run.read_text(encoding="utf-8")))
    assert snapshot() == before
    assert len(json.loads(journal.read_text(encoding="utf-8"))["entries"]) == entries


def test_committed_card_is_the_regenerated_one() -> None:
    saved = sorted((ROOT / "runs").glob("evaluate-final-*/evaluation.json"))
    if not saved:
        pytest.skip("no saved final evaluation in this checkout (runs/ is not in git)")
    document = json.loads(saved[-1].read_text(encoding="utf-8"))
    assert _text(CARD) == render_model_card(document)


def test_rd_limitation_in_readme_and_card() -> None:
    readme = _text(README).lower()
    assert "rd_value" in readme
    assert "лаг" in readme

    card = _text(CARD).lower()
    assert "not a trading recommendation" in card
    assert "rd_value" in card
    assert "without a lag" in card or "unlagged" in card
    assert "organisers" in card


def test_rendered_card_always_states_the_risk(part1: Part1) -> None:
    run = sorted((part1.work / "runs").glob("evaluate-final-*/evaluation.json"))[0]
    text = render_model_card(json.loads(run.read_text(encoding="utf-8"))).lower()
    assert "not a trading recommendation" in text
    assert "main risk: when `rd_value` becomes available" in text
    assert "5 bars late" in text
    assert "evaluation-rd-lag0.md" in text
    assert "error-analysis.md" in text
