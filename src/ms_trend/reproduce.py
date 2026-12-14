"""``make reproduce-part1``: rebuild part 1 from raw minutes to a served model (architecture §13).

Chain: dataset manifest -> verify against the customer's SHA-256 list (real data) -> audit ->
clean -> universe (real data) -> labels -> features -> split freeze / ``--check`` -> train ->
evaluate (val) -> activate -> infer on ``fixtures/windows/ready.json`` -> in-process e2e
(``serve --source fixture``). Every step is a ``ms-trend`` command run in this process; each
leaves its outputs untouched when run again on unchanged inputs (derived manifests ignore
creation times, ``train`` reuses a version it would write twice). The first failing step stops the
run with its message.

* Real data (``--workdir .``, the default): outputs in the usual places. The split must already be
  frozen and committed (``split freeze --check``); this command never freezes it.
* ``--fixtures``: copies ``fixtures/raw/sample_minutes.csv`` into the scratch ``--workdir``, freezes
  the fixture split there, and also runs ``evaluate --final`` against a journal in the workdir.
  A workdir left from other configs fails on its frozen split; ``make reproduce-part1 FIXTURES=1``
  removes it first.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Final

import click
import typer

from ms_trend.core.errors import MarketScreenerError
from ms_trend.workflow import load_task

if TYPE_CHECKING:
    from collections.abc import Iterator

CONFIG: Final = Path("configs/models/direction_1m.yaml")
LABELER: Final = Path("configs/labels/direction_state/1m.yaml")
FEATURES: Final = Path("configs/features/window_v1_rdlag5.yaml")
SPLIT_REAL: Final = Path("configs/split.yaml")
SPLIT_FIXTURES: Final = Path("configs/split.fixtures.yaml")
FIXTURE_CSV: Final = Path("fixtures/raw/sample_minutes.csv")
READY_WINDOW: Final = Path("fixtures/windows/ready.json")
CONTOUR: Final = Path("fixtures/streams/contour.jsonl")
SHIPPED_SUMS: Final = Path("data/marketscreener-2026-10-v1/manifests/2026-10-sha256sums.txt")
NOW_OF_READY: Final = "2026-01-01T03:29:00Z"
FIXTURE_CREATED_AT: Final = "2026-12-10T00:00:00Z"
DEFAULT_FIXTURE_WORKDIR: Final = Path("build/reproduce-part1")
_VERSION_RE: Final = re.compile(r"^OK (ds-1m-\d{8}-[0-9a-f]{8}) ", re.MULTILINE)
_EXPECTED_OK_RESULTS: Final = 3


class StepFailedError(MarketScreenerError):
    """A reproduce step exited non-zero."""


def run_cli(args: list[str]) -> tuple[int, str]:
    """Run ``ms-trend <args>`` in this process; return ``(exit code, stdout)``."""
    from ms_trend.cli import app  # noqa: PLC0415  # cli imports this module's package

    buffer = io.StringIO()
    code = 0
    command = typer.main.get_command(app)
    with contextlib.redirect_stdout(buffer):
        try:
            command.main(args=args, prog_name="ms-trend", standalone_mode=False)
        except click.exceptions.Exit as exc:
            code = int(exc.exit_code)
        except click.ClickException as exc:
            click.echo(exc.format_message(), err=True)
            code = exc.exit_code
    return code, buffer.getvalue()


@contextlib.contextmanager
def _environment(values: dict[str, str]) -> Iterator[None]:
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


class _Runner:
    """Runs and counts steps; stops at the first failure."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, args: list[str]) -> str:
        self.count += 1
        typer.echo(f"[{self.count}] ms-trend {' '.join(args)}")
        code, out = run_cli(args)
        if out:
            typer.echo(out.rstrip())
        if code != 0:
            msg = f"step {self.count} failed (exit {code}): ms-trend {' '.join(args[:2])}"
            raise StepFailedError(msg)
        return out


def run_reproduce_part1(*, raw_dir: Path, workdir: Path | None, fixtures: bool) -> int:  # noqa: PLR0915
    """Run the chain; return the number of steps. See the module docstring."""
    work = workdir if workdir is not None else (DEFAULT_FIXTURE_WORKDIR if fixtures else Path())
    if fixtures and work == Path():
        msg = "--fixtures needs a scratch --workdir, not the repository root"
        raise StepFailedError(msg)
    split_cfg = SPLIT_FIXTURES if fixtures else SPLIT_REAL
    task, _, labeler = load_task(CONFIG, split_config=split_cfg, labeler_config=LABELER)
    manifests = work / "manifests"
    derived = manifests / "derived"
    clean_dir = work / "data/interim/clean/v1"
    clean_manifest = derived / "clean-v1.json"
    labels_manifest = derived / f"labels-direction_state-1m-{labeler.label_version}.json"
    features_manifest = derived / f"features-1m-{task.features.version}.json"
    dataset_manifest = manifests / "dataset-manifest.json"
    split_manifest = manifests / "split-manifest.json"
    universe = manifests / "universe-v1.json"
    artifacts, runs, reports = work / "artifacts", work / "runs", work / "reports"
    allow = ["--allow-schema-diff"] if fixtures else []
    raw = raw_dir
    if fixtures:
        raw = work / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(FIXTURE_CSV, raw / FIXTURE_CSV.name)
        (reports / "test-access-log.json").unlink(missing_ok=True)  # scratch journal: one entry
    universe_args = ["--no-universe"] if fixtures else ["--universe", str(universe)]
    shared = [
        "--config",
        str(CONFIG),
        "--split-config",
        str(split_cfg),
        "--labeler-config",
        str(LABELER),
        "--clean-dir",
        str(clean_dir),
        "--clean-manifest",
        str(clean_manifest),
        "--labels-root",
        str(work / "data/labels"),
        "--features-root",
        str(work / "data/features"),
        "--manifests-dir",
        str(manifests),
        *universe_args,
        "--artifacts-dir",
        str(artifacts),
        "--runs-dir",
        str(runs),
    ]

    step = _Runner()
    step(["data", "manifest", "--raw-dir", str(raw), "--out", str(dataset_manifest), *allow])
    if not fixtures and SHIPPED_SUMS.is_file():
        step(["data", "verify-shipped", "--raw-dir", str(raw), "--sums", str(SHIPPED_SUMS)])
    step(
        [
            *["data", "audit", "--raw-dir", str(raw), "--manifest", str(dataset_manifest)],
            *["--out-json", str(work / "data/interim/audit.json")],
            *["--report", str(work / "data/interim/data-audit-reproduced.md"), "--no-figures"],
            *allow,
        ]
    )
    step(
        [
            *["data", "clean", "--raw-dir", str(raw), "--manifest", str(dataset_manifest)],
            *["--out-dir", str(clean_dir), "--derived-manifest", str(clean_manifest), *allow],
        ]
    )
    if not fixtures:
        step(
            [
                *["data", "universe", "--clean-dir", str(clean_dir)],
                *["--clean-manifest", str(clean_manifest), "--split-config", str(split_cfg)],
                *["--out", str(universe)],
            ]
        )
    step(
        [
            *["labels", "build", "--task", "direction_state", "--tf", "1m"],
            *["--config", str(LABELER), "--clean-dir", str(clean_dir)],
            *["--clean-manifest", str(clean_manifest), "--out", str(work / "data/labels")],
            *["--manifest-out", str(labels_manifest)],
            *["--definition-out", str(manifests / "label-definition.json")],
        ]
    )
    step(
        [
            *["features", "build", "--tf", "1m", "--config", str(FEATURES)],
            *["--clean-dir", str(clean_dir), "--clean-manifest", str(clean_manifest)],
            *["--out", str(work / "data/features"), "--manifest-out", str(features_manifest)],
            *["--schema-out", str(manifests / "feature-schema.json")],
        ]
    )
    labels_dir = work / "data/labels" / "direction_state" / "1m" / labeler.label_version
    freeze = [
        *["split", "freeze", "--config", str(split_cfg), "--labeler-config", str(LABELER)],
        *["--clean-dir", str(clean_dir), "--clean-manifest", str(clean_manifest)],
        *["--labels-dir", str(labels_dir), "--labels-manifest", str(labels_manifest)],
        *universe_args,
        *["--out", str(split_manifest)],
    ]
    if fixtures:
        step(freeze)
    step([*freeze, "--check"])

    stamp = ["--created-at", FIXTURE_CREATED_AT] if fixtures else []
    out = step(
        [
            *["train", *shared, "--require-frozen"],
            *["--dataset-manifest", str(dataset_manifest)],
            *stamp,
        ]
    )
    found = _VERSION_RE.search(out)
    if found is None:
        msg = "train printed no model version"
        raise StepFailedError(msg)
    version = found.group(1)
    step(
        ["evaluate", "--model", version, *shared, "--require-frozen", "--reports-dir", str(reports)]
    )
    if fixtures:
        step(
            [
                *["evaluate", "--final", "--model", version, *shared],
                *["--reports-dir", str(reports), "--log", str(reports / "test-access-log.json")],
            ]
        )
    step(["models", "activate", "direction_state/1m", version, "--artifacts-dir", str(artifacts)])
    printed = step(
        [
            *["infer", "--window", str(READY_WINDOW), "--artifacts-dir", str(artifacts)],
            *["--now", NOW_OF_READY],
        ]
    )
    results = [json.loads(line) for line in printed.splitlines() if line.startswith("{")]
    if len(results) != 1 or results[0].get("status") != "OK":
        msg = f"infer on {READY_WINDOW} did not give one OK result"
        raise StepFailedError(msg)

    state = work / "state"
    shutil.rmtree(state, ignore_errors=True)
    environment = {
        "MS_ARTIFACTS_DIR": str(artifacts),
        "MS_STATE_DB": str(state / "ms.sqlite"),
        "MS_ALLOWED_SYMBOLS": "BTCUSDT,ETHUSDT",
        "MS_MODE": "dry_run",
    }
    with _environment(environment):
        step(["serve", "--source", "fixture", "--stream", str(CONTOUR), "--once"])
    lines = (state / "dry_run_results.jsonl").read_text(encoding="utf-8").splitlines()
    ok = sum(1 for line in lines if json.loads(line).get("status") == "OK")
    if ok != _EXPECTED_OK_RESULTS:
        msg = f"e2e contour gave {ok} OK results, expected {_EXPECTED_OK_RESULTS}"
        raise StepFailedError(msg)
    return step.count
