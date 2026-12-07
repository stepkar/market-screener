"""Tests for ``ms-trend models`` commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.models.registry import Registry

if TYPE_CHECKING:
    from collections.abc import Callable

runner = CliRunner()
KEY = "direction_state/1m"


def _invoke(artifacts_dir: Path, *args: str) -> tuple[int, str, str]:
    result = runner.invoke(app, ["models", *args, "--artifacts-dir", str(artifacts_dir)])
    return result.exit_code, result.stdout, result.stderr


def test_make_dummy_then_verify(artifacts_dir: Path) -> None:
    code, out, _ = _invoke(artifacts_dir, "make-dummy", "--created-at", "2026-12-07T12:00:00")
    assert code == 0
    path = out.strip()
    assert path.startswith(str(artifacts_dir))
    result = runner.invoke(app, ["models", "verify", path])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"OK {path.rsplit('/', 1)[-1]}"
    assert "-20261207-" in path


def test_make_dummy_activate_list_rollback(artifacts_dir: Path) -> None:
    _, out_a, _ = _invoke(artifacts_dir, "make-dummy", "--created-at", "2026-12-01T00:00:00Z")
    code, out_b, _ = _invoke(
        artifacts_dir, "make-dummy", "--created-at", "2026-12-02T00:00:00+00:00", "--activate"
    )
    assert code == 0
    va, vb = (o.strip().rsplit("/", 1)[-1] for o in (out_a, out_b))
    assert Registry(artifacts_dir).active(KEY) == vb

    code, out, _ = _invoke(artifacts_dir, "activate", KEY, va)
    assert (code, out.strip()) == (0, f"active {KEY}: {va}")
    code, out, _ = _invoke(artifacts_dir, "list")
    assert code == 0
    assert out.splitlines() == [f"* {KEY} {va}", f"  {KEY} {vb}"]
    code, out, _ = _invoke(artifacts_dir, "list", KEY)
    assert len(out.splitlines()) == 2
    code, out, _ = _invoke(artifacts_dir, "rollback", KEY)
    assert (code, out.strip()) == (0, f"active {KEY}: {vb}")


def test_rollback_without_history_exits_1(artifacts_dir: Path) -> None:
    code, _, err = _invoke(artifacts_dir, "rollback", KEY)
    assert code == 1
    assert "nothing to roll back" in err


def test_activate_errors_exit_1(artifacts_dir: Path) -> None:
    code, _, err = _invoke(artifacts_dir, "activate", "bad-key", "ds-1m-20261207-00000000")
    assert code == 1
    assert "invalid registry key" in err
    code, _, err = _invoke(artifacts_dir, "list", "bad-key")
    assert code == 1
    assert "invalid registry key" in err


def test_verify_failure_prints_reason(artifacts_dir: Path) -> None:
    _, out, _ = _invoke(artifacts_dir, "make-dummy")
    path = Path(out.strip())
    (path / "metrics.json").write_text("{}\n\n", encoding="utf-8")
    result = runner.invoke(app, ["models", "verify", str(path)])
    assert result.exit_code == 1
    assert result.stderr.startswith("FAIL MODEL_UNAVAILABLE: metrics.json: sha256 mismatch")
    assert result.stdout == ""


def test_verify_incompatible_contract(
    artifacts_dir: Path, rewrite_sums: Callable[[Path], None]
) -> None:
    _, out, _ = _invoke(artifacts_dir, "make-dummy")
    path = Path(out.strip())
    manifest = path / "model-manifest.json"
    text = manifest.read_text().replace("ms-result.v1", "ms-result.v0")
    manifest.write_text(text, encoding="utf-8")
    rewrite_sums(path)
    assert json.loads(text)["compat"]["result_contract_version"] == "ms-result.v0"
    result = runner.invoke(app, ["models", "verify", str(path)])
    assert result.exit_code == 1
    assert result.stderr.startswith("FAIL MODEL_INCOMPATIBLE:")


@pytest.mark.parametrize("probs", ["0.5,0.5", "a,b,c", "0.5,0.5,0.5"])
def test_make_dummy_bad_probs(artifacts_dir: Path, probs: str) -> None:
    code, _, err = _invoke(artifacts_dir, "make-dummy", "--probs", probs)
    assert code == 1
    assert "probs" in err


def test_make_dummy_custom_probs(artifacts_dir: Path) -> None:
    code, _, _ = _invoke(artifacts_dir, "make-dummy", "--probs", "0.1,0.1,0.8")
    assert code == 0


def test_artifacts_dir_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MS_ARTIFACTS_DIR", str(tmp_path / "envdir"))
    result = runner.invoke(app, ["models", "make-dummy"])
    assert result.exit_code == 0
    assert result.stdout.startswith(str(tmp_path / "envdir"))


def test_oserror_gives_clean_message(artifacts_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(*_a: object, **_k: object) -> None:
        raise PermissionError("denied")

    with monkeypatch.context() as ctx:
        ctx.setattr("pathlib.Path.mkdir", denied)
        result = runner.invoke(app, ["models", "make-dummy", "--artifacts-dir", str(artifacts_dir)])
    assert result.exit_code == 1
    assert "denied" in result.stderr
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_verify_dot(artifacts_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, out, _ = _invoke(artifacts_dir, "make-dummy")
    monkeypatch.chdir(out.strip())
    result = runner.invoke(app, ["models", "verify", "."])
    assert result.exit_code == 0
    assert result.stdout.startswith("OK ds-1m-")
