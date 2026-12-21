"""Отчёт аудита: разделы, блоки аналитика, изоляция имени колонки утечки, графики."""

from __future__ import annotations

import builtins
import datetime as dt
import re
from pathlib import Path
from typing import Any

import pytest

import ms_trend.data.audit_report as module
from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import RAW_COLUMNS
from ms_trend.data.audit import AuditConfig, DataAudit, run_audit, run_audit_with_frame
from ms_trend.data.audit_report import make_figures, render_report, write_report

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
HEADER = ",".join(RAW_COLUMNS)
FIXED: dict[str, Any] = {
    "created_at": dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC),
    "code_version": "test",
}
LEAK = "signal_barrier"


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "sample_minutes.csv").write_bytes(SAMPLE.read_bytes())
    return directory


@pytest.fixture
def audit(raw_dir: Path) -> DataAudit:
    return run_audit(raw_dir, **FIXED)


def _section(text: str, number: int) -> str:
    start = text.index(f"## {number}. ")
    nxt = text.find(f"## {number + 1}. ")
    return text[start : nxt if nxt != -1 else len(text)]


def test_all_sections_and_analyst_blocks(audit: DataAudit) -> None:
    text = render_report(audit)
    headings = re.findall(r"^## (\d+)\. (.+)$", text, flags=re.MULTILINE)
    assert [int(n) for n, _ in headings] == list(range(1, 13))
    titles = [t for _, t in headings]
    assert (titles[0], titles[10], titles[11]) == (
        "Data composition",
        f"Leakage audit (`{LEAK}`)",
        "Conclusions for labeling",
    )
    for section_id in module.SECTION_IDS:
        block = (
            f"<!-- ANALYST:begin {section_id} -->\n_TODO analyst_\n"
            f"<!-- ANALYST:end {section_id} -->"
        )
        assert text.count(block) == 1
    assert text.count("**Policy:**") == 12
    assert text.endswith("\n")
    assert not text.endswith("\n\n")
    assert "| BTCUSDT |" in text


def test_leak_column_name_only_in_leakage_section(audit: DataAudit) -> None:
    text = render_report(audit)
    start, end = text.index("## 11. "), text.index("## 12. ")
    assert LEAK in text[start:end]
    assert LEAK not in text[:start]
    assert LEAK not in text[end:]
    assert "raw-only (see section 11)" in _section(text, 2)


def test_leak_name_masked_in_schema_messages_and_names(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    ts = 1_767_225_600_000
    lines = [f"{ts + i * 60000},AAA,1,1,1,1,1,1,{'' if i == 1 else 0}" for i in range(4)]
    (directory / f"{LEAK}_file.csv").write_text(
        "\n".join([HEADER, *lines]) + "\n", encoding="utf-8"
    )
    audit = run_audit(directory, **FIXED)
    assert any(LEAK in m for m in audit.schema_audit.messages)
    text = render_report(audit)
    assert LEAK not in text[: text.index("## 11. ")]
    assert LEAK not in text[text.index("## 12. ") :]
    assert "raw-only column" in _section(text, 2)


def test_deterministic_and_pure(audit: DataAudit) -> None:
    assert render_report(audit) == render_report(audit)
    assert render_report(audit, figures={}) == render_report(audit, figures={})


def test_analyst_text_preserved_on_regeneration(audit: DataAudit) -> None:
    first = render_report(audit)
    edited = first.replace(
        "<!-- ANALYST:begin gaps -->\n_TODO analyst_",
        "<!-- ANALYST:begin gaps -->\nGaps are exchange maintenance.\n\n- point `a | b`",
    ).replace(
        "<!-- ANALYST:begin leakage -->\n_TODO analyst_",
        f"<!-- ANALYST:begin leakage -->\nNote on {LEAK}.",
    )
    assert edited != first
    again = render_report(audit, previous=edited)
    assert again == edited
    assert "Gaps are exchange maintenance.\n\n- point `a | b`" in again
    assert again.count("_TODO analyst_") == 10
    # неизвестные и битые блоки в предыдущем тексте игнорируются
    junk = (
        "<!-- ANALYST:begin nonsense -->\nx\n<!-- ANALYST:end nonsense -->\n"
        "<!-- ANALYST:begin gaps -->"
    )
    assert render_report(audit, previous=junk) == first
    assert render_report(audit, previous="") == first


def test_report_tables_reflect_numbers(audit: DataAudit) -> None:
    text = render_report(audit)
    assert "| BTCUSDT | 6928 | 6925 |" in _section(text, 1)
    gaps = _section(text, 5)
    assert "| 2026-01-05T01:56:00.000Z" in gaps  # самый длинный гэп ETHUSDT
    assert "top 6 of 6" in gaps
    assert "non_positive_price" in _section(text, 7)
    assert "Common period: 2026-01-01T00:00:00.000Z .. 2026-01-05T20:39:00.000Z" in _section(
        text, 10
    )
    assert "**HIGH**" in _section(text, 11)
    assert "counts as disagreement" in _section(text, 11)
    assert "Rows without a parseable timestamp are not checked" in _section(text, 7)
    assert "Leakage risk of the raw-only column: HIGH" in _section(text, 12)


def test_top_n_limits_tables(raw_dir: Path) -> None:
    audit = run_audit(raw_dir, config=AuditConfig(top_n=2), **FIXED)
    gaps = _section(render_report(audit), 5)
    assert "top 2 of 6" in gaps
    assert gaps.count("| ETHUSDT | 2026-01-05") + gaps.count("| BTCUSDT | 2026-01-04") == 2


def test_figures_notes(audit: DataAudit) -> None:
    assert "Figures: not generated" in render_report(audit, figures=None)
    assert "install extra `train`" in render_report(audit, figures={})
    linked = render_report(audit, figures={"gap_durations": "figs/gap_durations.png"})
    assert "![Gap durations](figs/gap_durations.png)" in _section(linked, 5)
    assert "install extra" not in linked
    assert "Figures:" not in linked


def test_empty_audit_renders(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "a.csv").write_text(HEADER + "\n", encoding="utf-8")
    audit = run_audit(directory, **FIXED)
    text = render_report(audit)
    assert len(re.findall(r"^## \d+\. ", text, flags=re.MULTILINE)) == 12
    assert "Common period: **empty**" in text
    assert "_none_" in text


def test_absent_leak_column_renders(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    directory.mkdir()
    header = ",".join(c for c in RAW_COLUMNS if c != LEAK)
    ts = 1_767_225_600_000
    lines = [f"{ts + i * 60000},AAA,1,{i},{i},{i},{i},1" for i in range(5)]
    (directory / "a.csv").write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    text = render_report(run_audit(directory, **FIXED))
    leak = _section(text, 11)
    assert "ABSENT" in leak
    assert "Column present: False" in leak
    assert "Value counts" not in leak


def test_pipes_in_cells_are_escaped() -> None:
    assert module._cell("a|b\nc") == "a\\|b c"
    assert module._cell(None) == "—"
    assert module._cell(0.123456789) == "0.123457"
    assert module._table(["a"], []) == ["_none_", ""]


def test_write_report_preserves_analyst_and_is_atomic(
    audit: DataAudit, raw_dir: Path, tmp_path: Path
) -> None:
    out = tmp_path / "reports" / "data-audit.md"
    write_report(audit, out, raw_dir=raw_dir)
    first = out.read_text(encoding="utf-8")
    assert first == render_report(audit)
    out.write_text(
        first.replace(
            "<!-- ANALYST:begin ohlc -->\n_TODO analyst_", "<!-- ANALYST:begin ohlc -->\nKept."
        ),
        encoding="utf-8",
    )
    write_report(audit, out, raw_dir=raw_dir, figures={})
    second = out.read_text(encoding="utf-8")
    assert "<!-- ANALYST:begin ohlc -->\nKept.\n<!-- ANALYST:end ohlc -->" in second
    assert [p.name for p in out.parent.iterdir()] == ["data-audit.md"]
    with pytest.raises(DataValidationError, match="raw data directory"):
        write_report(audit, raw_dir / "report.md", raw_dir=raw_dir)


def test_make_figures_writes_pngs(raw_dir: Path, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    audit, frame = run_audit_with_frame(raw_dir, **FIXED)
    reports = tmp_path / "reports"
    out = reports / "figures" / "data-audit"
    links = make_figures(audit, frame, out, report_dir=reports)
    assert set(links) == set(module.FIGURE_NAMES)
    for name, link in links.items():
        assert link == f"figures/data-audit/{name}.png"
        assert (reports / link).read_bytes().startswith(b"\x89PNG")
    assert make_figures(audit, frame, out)["rd_value"] == "rd_value.png"
    text = render_report(audit, figures=links)
    assert "![Daily coverage](figures/data-audit/coverage_daily.png)" in _section(text, 10)
    assert "![rd_value distribution]" in _section(text, 9)
    assert "![Grid log-returns]" in _section(text, 8)


def test_make_figures_on_empty_dataset(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    directory = tmp_path / "raw"
    directory.mkdir()
    (directory / "a.csv").write_text(HEADER + "\n", encoding="utf-8")
    audit, frame = run_audit_with_frame(directory, **FIXED)
    links = make_figures(audit, frame, tmp_path / "figs")
    assert set(links) == set(module.FIGURE_NAMES)


def test_make_figures_without_matplotlib(
    raw_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = builtins.__import__

    def deny(name: str, *args: object, **kwargs: object) -> object:
        if name.split(".", maxsplit=1)[0] == "matplotlib":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    audit, frame = run_audit_with_frame(raw_dir, **FIXED)
    monkeypatch.setattr(builtins, "__import__", deny)
    assert make_figures(audit, frame, tmp_path / "figs") == {}
    assert not (tmp_path / "figs").exists()
