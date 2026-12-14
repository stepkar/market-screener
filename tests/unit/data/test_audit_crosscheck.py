"""S1.3: independent cross-check script and the analyst text of reports/data-audit.md."""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType  # noqa: TC003

import numpy as np
import pytest

from ms_trend.data.audit import audit_json, run_audit
from ms_trend.data.audit_report import SECTION_IDS, render_report

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "notebooks" / "audit_crosscheck.py"
REPORT = ROOT / "reports" / "data-audit.md"
FIXTURES = ROOT / "fixtures" / "raw"
LEAK = "signal_barrier"

SOURCES = (
    "audit.json",
    "BRIEF §2",
    "независимый пересчёт",
    "manifests/universe-v1.json",
    "manifests/split-manifest.json",
)
# Figures of the BRIEF §2 table that the text quotes and the script does not carry.
BRIEF_EXTRA = (559, 9525, 1253, 17.5, 11.7, 39.7, 3940, 2090, 110, 26, 15, 11)
BLOCK_RE = re.compile(
    r"<!-- ANALYST:begin (?P<id>[a-z0-9_]+) -->\n(?P<body>.*?)\n<!-- ANALYST:end (?P=id) -->", re.S
)
TAG_RE = re.compile(r"\[src: ([^\]]+)\]")
NUMBER_RE = re.compile(r"\d{1,3}(?: \d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
STRIP_RES = (
    re.compile(r"\[src: [^\]]+\]"),
    re.compile(r"`[^`]*`"),
    re.compile(r"\d{4}-\d{2}-\d{2}"),
    re.compile(r"\d{2}:\d{2}(?:[-\u2013]\d{2}:\d{2})?"),
    re.compile(r"разд\.\s*\d+(?:,\s*\d+)*"),
    re.compile(r"раздел\s+\d+(?:\.\d+)?"),
    re.compile(r"BRIEF §\d"),
    re.compile(r"\w_\{[^}]*\}"),
)


@pytest.fixture(scope="module")
def crosscheck() -> ModuleType:
    spec = importlib.util.spec_from_file_location("audit_crosscheck", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["audit_crosscheck"] = module
    spec.loader.exec_module(module)
    return module


def _tree_digest(directory: Path) -> dict[str, str]:
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def _fixture_run(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "sample_minutes.csv").write_bytes((FIXTURES / "sample_minutes.csv").read_bytes())
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(audit_json(run_audit(raw)), encoding="utf-8")
    return raw, audit_path


def _blocks(text: str) -> dict[str, str]:
    return {m.group("id"): m.group("body") for m in BLOCK_RE.finditer(text)}


def _numbers(text: str) -> list[str]:
    for pattern in STRIP_RES:
        text = pattern.sub(" ", text)
    return NUMBER_RE.findall(text)


def _value(token: str) -> float:
    return float(token.replace(" ", ""))


def _digits(token: str) -> int:
    return sum(c.isdigit() for c in token)


def _pool(crosscheck: ModuleType, report: str) -> np.ndarray:
    outside = BLOCK_RE.sub(" ", report)
    values = [float(t) for t in re.findall(r"\d+(?:\.\d+)?", outside)]
    for ref in crosscheck.BRIEF_REF.values():
        values.append(float(ref))
    values.extend(float(x) for x in BRIEF_EXTRA)
    return np.abs(np.array(values))


def _supported(token: str, pool: np.ndarray) -> bool:
    value = _value(token)
    decimals = len(token.split(".")[1]) if "." in token else 0
    for candidate in (value, value / 100):
        shift = decimals + (2 if candidate != value else 0)
        if np.any(np.round(pool, shift) == round(candidate, shift)):
            return True
    return False


# ---------------------------------------------------------------- the script


def test_script_does_not_import_audit_code() -> None:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        assert not any(n.split(".")[0] == "ms_trend" for n in names), names


def test_script_only_reads_raw(crosscheck: ModuleType, tmp_path: Path) -> None:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    writers = {"write_text", "write_bytes", "to_csv", "to_parquet", "to_json"}
    called = {
        n.func.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    }
    assert not called & writers
    raw, audit_path = _fixture_run(tmp_path)
    before = _tree_digest(raw)
    fixtures_before = _tree_digest(FIXTURES)
    assert crosscheck.main(["--raw-dir", str(raw), "--audit-json", str(audit_path)]) == 0
    assert _tree_digest(raw) == before
    assert _tree_digest(FIXTURES) == fixtures_before


def test_matches_audit_json_on_fixtures(
    crosscheck: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, audit_path = _fixture_run(tmp_path)
    assert crosscheck.main(["--raw-dir", str(raw), "--audit-json", str(audit_path)]) == 0
    out = capsys.readouterr().out
    assert "| metric | audit.json | independent | delta |" in out
    assert out.strip().endswith("mismatching rows (audit.json vs independent): 0")
    rows = [line for line in out.splitlines() if line.startswith("| ") and "---" not in line]
    assert any(line.startswith("| gaps (step > 1 min) | 6 | 6 | 0 |") for line in rows)
    assert any(
        line.startswith("| duplicate rows (extra + conflicting) | 9 | 9 | 0 |") for line in rows
    )


def test_detects_a_tampered_audit_json(
    crosscheck: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, audit_path = _fixture_run(tmp_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    first = next(iter(audit["symbols"].values()))
    first["gaps"]["count"] += 1
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    assert crosscheck.main(["--raw-dir", str(raw), "--audit-json", str(audit_path)]) == 1
    assert "mismatching rows (audit.json vs independent): 0" not in capsys.readouterr().out


# ---------------------------------------------------------------- the report


def test_regeneration_keeps_filled_analyst_blocks_bit_for_bit(tmp_path: Path) -> None:
    raw, _ = _fixture_run(tmp_path)
    audit = run_audit(
        raw, created_at=dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC), code_version="test"
    )
    committed = REPORT.read_text(encoding="utf-8")
    kept = _blocks(committed)
    assert list(kept) == list(SECTION_IDS)
    assert all(body.strip() and "_TODO analyst_" not in body for body in kept.values())
    again = render_report(audit, previous=committed)
    assert _blocks(again) == kept
    assert render_report(audit, previous=again) == again


def test_every_number_in_analyst_text_has_a_source(crosscheck: ModuleType) -> None:
    report = REPORT.read_text(encoding="utf-8")
    pool = _pool(crosscheck, report)
    problems: list[str] = []
    for block_id, body in _blocks(report).items():
        for line in body.splitlines():
            tags = TAG_RE.findall(line)
            numbers = _numbers(line)
            if not numbers:
                continue
            if not tags:
                problems.append(f"{block_id}: no source tag: {line}")
                continue
            unknown = [t for t in tags if t not in SOURCES]
            if unknown:
                problems.append(f"{block_id}: unknown source {unknown}: {line}")
            if "независимый пересчёт" in tags:
                continue
            problems.extend(
                f"{block_id}: {token} not found in tables/BRIEF: {line}"
                for token in numbers
                if _digits(token) >= 3 and not _supported(token, pool)
            )
    assert not problems, "\n".join(problems)


def test_leak_column_name_only_in_leakage_section() -> None:
    report = REPORT.read_text(encoding="utf-8")
    start, end = report.index("## 11. "), report.index("## 12. ")
    assert LEAK in report[start:end]
    assert LEAK not in report[:start]
    assert LEAK not in report[end:]


def test_text_covers_required_topics() -> None:
    blocks = _blocks(REPORT.read_text(encoding="utf-8"))
    joined = "\n".join(blocks.values())
    for needle in (
        "2026-10-01",
        "2026-10-27",
        "243 инструмента",
        "1 минута",
        "2026-10-16",
        "28\u201331 октября",
        "BLAST",
        "PUFFER",
        "QNT",
        "SPORTFUN",
        "STG",
        "00:00 UTC",
        "reports/ablation.md",
        "reports/error-analysis.md",
        "Ограничения",
    ):
        assert needle in joined, needle
    assert re.search(r"Опережение `rd_value`", blocks["rd_value"])
    assert "universe" in blocks["coverage"].lower()
