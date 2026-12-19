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
* Real data with another ``--workdir`` (clean-room, ``make docker-train``): every output goes under
  the workdir; the committed ``manifests/`` are only read. The frozen split is copied in (never
  over an existing file), and at the end the rebuilt manifests and model are compared with the
  committed ones and ``manifests/reproduce-reference.json`` into ``<workdir>/reproduce-check.json``;
  a difference fails the run after the file is written.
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
from typing import TYPE_CHECKING, Any, Final

import click
import typer

from ms_trend.core.errors import MarketScreenerError
from ms_trend.data.derived_manifest import sha256_file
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
NOW_OF_READY: Final = "2026-01-01T01:23:00Z"
FIXTURE_CREATED_AT: Final = "2026-12-10T00:00:00Z"
DEFAULT_FIXTURE_WORKDIR: Final = Path("build/reproduce-part1")
COMMITTED_MANIFESTS: Final = Path("manifests")
REFERENCE_FILE: Final = "reproduce-reference.json"
CHECK_FILE: Final = "reproduce-check.json"
# fields that legitimately change on a rebuild: times, commit, upstream manifest digests (they hash
# files that carry times) and the class shares added to the committed label definition by hand
_VOLATILE_KEYS: Final = frozenset(
    {
        "created_at",
        "code_version",
        "frozen_at",
        "supersedes",
        "inputs",
        "clean_manifest_sha256",
        "class_distribution",
    }
)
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


def seed_frozen_split(target: Path, committed: Path) -> None:
    """Copy the committed frozen split to ``target`` unless a file is already there."""
    if target.exists():
        return
    if not committed.is_file():
        msg = f"split is not frozen: {committed} not found"
        raise StepFailedError(msg)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(committed, target)


def _stable(value: object) -> object:
    if isinstance(value, dict):
        return {k: _stable(v) for k, v in value.items() if k not in _VOLATILE_KEYS}
    if isinstance(value, list):
        return [_stable(v) for v in value]
    return value


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _field(document: object, name: str) -> object:
    return document.get(name) if isinstance(document, dict) else None


def compare_with_committed(
    work: Path, version: str, names: list[tuple[str, bool]], committed: Path
) -> dict[str, Any]:
    """Rebuilt manifests and model against the committed ones; ``"pass"`` holds the verdict.

    ``names``: ``(path under manifests/, gating)``. A gating manifest must equal the committed
    one with ``_VOLATILE_KEYS`` removed; the others are reported only (float outputs such as the
    feature matrix may differ in the last bit across CPU architectures). The model is held
    against ``reproduce-reference.json``: val macro-F1 within its tolerance gates, the model file
    hash is reported (LightGBM float accumulation differs across architectures).
    """
    items: list[dict[str, object]] = []
    for name, gating in names:
        rebuilt, frozen = _read_json(work / "manifests" / name), _read_json(committed / name)
        if rebuilt is None or frozen is None:
            status = "missing"
        else:
            status = "same" if _stable(rebuilt) == _stable(frozen) else "differs"
        items.append({"name": name, "status": status, "gating": gating})
    schema = _field(_read_json(work / "manifests/feature-schema.json"), "schema_hash")
    frozen_schema = _field(_read_json(committed / "feature-schema.json"), "schema_hash")
    items.append(
        {
            "name": "feature-schema.json schema_hash",
            "status": "same" if schema is not None and schema == frozen_schema else "differs",
            "gating": True,
        }
    )
    model_dir = work / "artifacts/direction_state/1m" / version
    metrics = _read_json(model_dir / "metrics.json")
    model_file = model_dir / "model.lgb.txt"
    val_f1 = _field(_field(metrics, "val"), "macro_f1")
    model: dict[str, object] = {
        "version": version,
        "model_sha256": sha256_file(model_file) if model_file.is_file() else None,
        "best_iteration": _field(metrics, "best_iteration"),
        "val_macro_f1": val_f1,
    }
    reference = _read_json(committed / REFERENCE_FILE)
    model_ok = True
    if isinstance(reference, dict):
        ref_f1, tol = reference.get("val_macro_f1"), reference.get("val_macro_f1_tolerance")
        model_ok = (
            isinstance(val_f1, float)
            and isinstance(ref_f1, float)
            and isinstance(tol, float)
            and abs(val_f1 - ref_f1) <= tol
        )
        model |= {
            "reference": reference,
            "same_model_file": model["model_sha256"] == reference.get("model_sha256"),
            "val_macro_f1_within_tolerance": model_ok,
        }
    else:
        model["reference"] = None
    passed = model_ok and all(i["status"] == "same" for i in items if i["gating"])
    return {"pass": passed, "items": items, "model": model}


def _write_check(work: Path, report: dict[str, Any]) -> None:
    path = work / CHECK_FILE
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"reproduce check: {'PASS' if report['pass'] else 'FAIL'} ({path})")
    for item in report["items"]:
        typer.echo(f"  {item['status']:<8} {item['name']}{'' if item['gating'] else ' (info)'}")
    model = report["model"]
    typer.echo(
        f"  model {model['version']} val macro-F1 {model['val_macro_f1']} "
        f"trees {model['best_iteration']} sha256 {str(model['model_sha256'])[:12]}"
    )
    if not report["pass"]:
        msg = f"the rebuilt outputs differ from the committed ones: see {path}"
        raise StepFailedError(msg)


def run_reproduce_part1(*, raw_dir: Path, workdir: Path | None, fixtures: bool) -> int:  # noqa: PLR0915
    """Run the chain; return the number of steps. See the module docstring."""
    work = workdir if workdir is not None else (DEFAULT_FIXTURE_WORKDIR if fixtures else Path())
    if fixtures and work == Path():
        msg = "--fixtures needs a scratch --workdir, not the repository root"
        raise StepFailedError(msg)
    isolated = not fixtures and work.resolve() != Path.cwd().resolve()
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
    if isolated:
        seed_frozen_split(split_manifest, COMMITTED_MANIFESTS / "split-manifest.json")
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
    if isolated:
        names = [
            ("dataset-manifest.json", True),
            ("derived/clean-v1.json", True),
            ("universe-v1.json", True),
            (labels_manifest.relative_to(manifests).as_posix(), True),
            ("label-definition.json", True),
            (features_manifest.relative_to(manifests).as_posix(), False),
            ("feature-schema.json", False),
        ]
        _write_check(work, compare_with_committed(work, version, names, COMMITTED_MANIFESTS))
    return step.count
