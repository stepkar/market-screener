"""Generated reports: every section of architecture 9.4, failures shown as failures."""

from __future__ import annotations

import copy
import json
import re
from typing import TYPE_CHECKING, Any

from ms_trend.reports import render_evaluation, render_model_card

if TYPE_CHECKING:
    from .conftest import Part1

SECTIONS = (
    "1. Data and periods",
    "2. Labels",
    "3. Split and exclusions",
    "4. Models against baselines",
    "5. Confusion matrices",
    "6. Durations, switches, delay",
    "7. By period",
    "8. Confidence",
    "9. Ablation",
    "10. Reading of the result and limitations",
)


def _first(part1: Part1) -> dict[str, Any]:
    path = sorted((part1.work / "runs").glob("evaluate-final-*/evaluation.json"))[0]
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def test_written_report_has_every_section(part1: Part1) -> None:
    text = (part1.work / "reports/evaluation.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", text, re.MULTILINE)
    assert headings == list(SECTIONS)


def test_model_card_is_written_and_ascii(part1: Part1) -> None:
    text = (part1.work / "reports/model-card.md").read_text(encoding="utf-8")
    for heading in ("## Purpose", "## Model", "## Evaluation", "## Limitations", "## Reproduce"):
        assert heading in text
    assert part1.version in text


def test_report_is_a_pure_function_of_the_run_document(part1: Part1) -> None:
    doc = _first(part1)
    assert render_evaluation(doc) == render_evaluation(copy.deepcopy(doc))
    assert render_model_card(doc) == render_model_card(copy.deepcopy(doc))


def test_unmet_false_switch_cap_is_shown_as_failure(part1: Part1) -> None:
    doc = _first(part1)
    doc["model"]["head_fit"].setdefault("postprocess", {})["constraint_met"] = False
    assert "FAILURE" in render_evaluation(doc)
    doc["model"]["head_fit"]["postprocess"]["constraint_met"] = True
    assert "FAILURE" not in render_evaluation(doc)


def test_model_not_better_than_rules_is_a_negative_result(part1: Part1) -> None:
    doc = _first(part1)
    diff = doc["significance"]["model_minus_rule_based"]
    diff["verdict"] = "not distinguishable from zero"
    assert "Negative result" in render_evaluation(doc)
    diff["verdict"] = "better (CI above 0)"
    assert "Negative result" not in render_evaluation(doc)


def test_missing_ablation_is_said_so(part1: Part1) -> None:
    doc = _first(part1)
    doc["ablation"] = None
    text = render_evaluation(doc)
    assert "## 9. Ablation" in text
    section = text.split("## 9. Ablation", 1)[1].split("## 10.", 1)[0]
    assert section.strip()
