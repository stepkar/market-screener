"""Train the direction model: ``ms-trend train`` (architecture §8, §13).

The run reads only the train and val parts: the feature rows of the test part are never loaded
(``workflow.restrict``), so nothing of test can reach the trees, the calibrator or the thresholds.
Order of work:

1. examples, split (checked against the frozen manifest) and the train+val feature rows;
2. the three baselines (majority and stratified from the TRAIN labels, rule-based from the
   labeler config) written as artifacts first, so the model artifact can name them;
3. ``train_direction`` (train, early stopping on val), ``fit_head`` (calibrator and thresholds on
   disjoint pieces of val);
4. the model artifact and one ``runs/<run_id>/`` record.

The same inputs give the same ``model_sha256`` and the same metrics document. A repeated run on
the same day with the same content finds the version it would write already on disk and reuses
it (versions are immutable); ``created_at`` only enters the version string.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ms_trend.core.config import config_hash
from ms_trend.core.errors import ArtifactExistsError
from ms_trend.core.vcs import git_sha
from ms_trend.data.derived_manifest import read_derived_manifest, sha256_file
from ms_trend.features.schema import build_feature_schema
from ms_trend.labels.definition import build_direction_definition
from ms_trend.models.artifact import DataInfo, Period, Periods
from ms_trend.models.baselines import (
    MajorityBaseline,
    RuleBasedDirection,
    StratifiedRandomBaseline,
    make_baseline_artifact,
)
from ms_trend.models.export import write_direction_artifact
from ms_trend.models.training import train_direction
from ms_trend.models.tuning import fit_head
from ms_trend.runlog import write_run
from ms_trend.workflow import DataPaths, Prepared, load_matrix, load_task, prepare, restrict

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

    from ms_trend.models.dataset import DirectionMatrix

BASELINE_KEYS = ("majority", "stratified", "rule_based")


@dataclass(frozen=True)
class TrainRequest:
    """Everything ``run_train`` needs; paths of the chain plus where outputs go."""

    config: Path
    paths: DataPaths
    artifacts_dir: Path
    runs_dir: Path
    split_config: Path | None = None
    labeler_config: Path | None = None
    require_frozen: bool = False
    created_at: dt.datetime | None = None
    dataset_manifest: Path | None = None
    calibration: str = "prior_shift"


@dataclass(frozen=True, eq=False)
class TrainOutcome:
    """What a training run produced."""

    version: str
    path: Path
    model_sha256: str
    baselines: dict[str, str]
    run_id: str
    run_dir: Path
    metrics: dict[str, JsonValue]
    reused: bool

    @property
    def constraint_met(self) -> bool | None:
        """Whether the post-processing met its false-switch cap on val (``None``: unknown)."""
        head = self.metrics.get("head_fit")
        post = head.get("postprocess") if isinstance(head, dict) else None
        met = post.get("constraint_met") if isinstance(post, dict) else None
        return met if isinstance(met, bool) else None


def _utc_ms(ms: int) -> dt.datetime:
    return dt.datetime.fromtimestamp(ms / 1000, dt.UTC)


def _periods(prepared: Prepared) -> Periods:
    cut = prepared.split.boundaries
    return Periods(
        train=Period(start=_utc_ms(cut.data_start_ms), end=_utc_ms(cut.train_end_ms)),
        val=Period(start=_utc_ms(cut.train_end_ms), end=_utc_ms(cut.val_end_ms)),
        test=Period(start=_utc_ms(cut.val_end_ms), end=_utc_ms(cut.data_end_ms)),
    )


def _manifest_ids(paths: DataPaths) -> list[str]:
    ids: list[str] = []
    for path in (paths.clean_manifest, paths.labels_manifest, paths.features_manifest):
        if path is not None and path.is_file():
            manifest = read_derived_manifest(path)
            ids.append(f"{manifest.name}-{manifest.version}")
    return ids


def _digests(request: TrainRequest) -> dict[str, str | None]:
    paths = request.paths
    named = {
        "dataset_manifest": request.dataset_manifest,
        "clean_manifest": paths.clean_manifest,
        "labels_manifest": paths.labels_manifest,
        "features_manifest": paths.features_manifest,
        "universe": paths.universe,
        "split_manifest": paths.split_manifest,
    }
    return {
        name: sha256_file(path) if path is not None and path.is_file() else None
        for name, path in named.items()
    }


def _write_baselines(  # noqa: PLR0913  # explicit lineage inputs
    prepared: Prepared,
    matrix: DirectionMatrix,
    train_mask: np.ndarray[Any, Any],
    artifacts_dir: Path,
    *,
    created_at: dt.datetime,
    seed: int,
    definition: dict[str, Any],
) -> dict[str, str]:
    """Baseline artifacts; majority and stratified see the train labels only."""
    y = matrix.labels[train_mask]
    x = matrix.X[train_mask]
    models: dict[str, MajorityBaseline | StratifiedRandomBaseline | RuleBasedDirection] = {
        "majority": MajorityBaseline().fit(x, y),
        "stratified": StratifiedRandomBaseline(seed).fit(x, y),
        "rule_based": RuleBasedDirection.from_labeler_config(prepared.labeler),
    }
    versions: dict[str, str] = {}
    for name, model in models.items():
        try:
            path = make_baseline_artifact(
                artifacts_dir, model, created_at=created_at, label_definition=definition
            )
        except ArtifactExistsError as exc:
            path = exc.path
        versions[name] = path.name
    return versions


def run_train(request: TrainRequest) -> TrainOutcome:
    """Train the model of ``request.config`` and write its artifact, baselines and run record."""
    task, split_cfg, labeler = load_task(
        request.config, split_config=request.split_config, labeler_config=request.labeler_config
    )
    prepared = prepare(
        task, split_cfg, labeler, request.paths, require_frozen=request.require_frozen
    )
    rows, cut = restrict(prepared, ("train", "val"))
    matrix = load_matrix(prepared, rows)
    created_at = request.created_at or dt.datetime.now(dt.UTC).replace(microsecond=0)
    code_version = git_sha()
    definition = build_direction_definition(labeler, code_version=code_version).model_dump(
        mode="json"
    )

    seed = task.model.params.get("seed", 0)
    baselines = _write_baselines(
        prepared,
        matrix,
        np.asarray(cut.parts["train"].mask, dtype=bool),
        request.artifacts_dir,
        created_at=created_at,
        seed=int(seed) if isinstance(seed, int) else 0,
        definition=definition,
    )

    trained = train_direction(matrix, cut, task.model)
    smoothing = task.postprocess.smoothing
    fit = fit_head(
        matrix,
        cut,
        trained.model,
        task.features,
        horizon=labeler.horizon,
        method=request.calibration,
        smoothing="ema" if smoothing == "none" else smoothing,
    )
    metrics: dict[str, JsonValue] = {
        **trained.metrics,
        "head_fit": fit.report,
        "baselines": dict(baselines),
        "split": {
            "train": int(cut.parts["train"].mask.sum()),
            "val": int(cut.parts["val"].mask.sum()),
        },
    }
    digests = _digests(request)
    data_info = DataInfo(
        dataset_manifest_sha256=digests["dataset_manifest"],
        derived_manifest_ids=_manifest_ids(request.paths),
        periods=_periods(prepared),
    )
    reused = False
    try:
        path = write_direction_artifact(
            request.artifacts_dir,
            trained.model,
            feature_schema=build_feature_schema(task.features),
            label_definition=definition,
            created_at=created_at,
            data_info=data_info,
            metrics=metrics,
            code_version=code_version,
            calibration=fit.calibrator.to_json(),
            postprocess=fit.postprocessor.to_json(),
        )
    except ArtifactExistsError as exc:
        path, reused = exc.path, True
    run_id, run_dir = write_run(
        request.runs_dir,
        kind="train",
        document={
            "config": {
                "task": config_hash(task),
                "split": config_hash(split_cfg),
                "labeler": config_hash(labeler),
                "model": config_hash(task.model),
            },
            "inputs": digests,
            "outputs": {
                "model": path.name,
                "model_sha256": trained.model_sha256,
                "artifact_dir": str(path),
                "baselines": dict(baselines),
            },
            "metrics": metrics,
        },
        now=created_at,
    )
    return TrainOutcome(
        version=path.name,
        path=path,
        model_sha256=trained.model_sha256,
        baselines=baselines,
        run_id=run_id,
        run_dir=run_dir,
        metrics=metrics,
        reused=reused,
    )
