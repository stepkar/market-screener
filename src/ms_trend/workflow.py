"""Inputs shared by ``train`` and ``evaluate``: examples, the split, the feature matrix.

Both commands rebuild the split from the same inputs (``build_split`` is deterministic) and, when
a frozen ``split-manifest.json`` exists, hold the rebuilt split against it: the split config hash
and the example counts of every part must be the ones frozen. Feature rows are loaded only for the
parts a command may read (``train`` + ``val`` for training; ``val`` or ``test`` for evaluation),
so the other parts never reach memory.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from ms_trend.core.config import (
    DirectionStateLabelerConfig,
    SplitConfig,
    TaskConfig,
    config_hash,
    load_config,
    load_symbols_file,
)
from ms_trend.core.errors import ConfigError, DataValidationError
from ms_trend.data.derived_manifest import read_derived_manifest, verify_outputs
from ms_trend.data.split_manifest import read_split_manifest, verify_split_config
from ms_trend.data.splits import (
    ExampleSet,
    Selection,
    SplitError,
    SplitResult,
    build_split,
    prepare_examples,
)
from ms_trend.features.schema import build_feature_schema
from ms_trend.features.store import features_dir
from ms_trend.models.dataset import DirectionMatrix, load_feature_matrix

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt

    from ms_trend.data.split_manifest import SplitManifest

PARTS: Final = ("train", "val", "test")


@dataclass(frozen=True)
class DataPaths:
    """Where the derived datasets of the chain live."""

    clean_dir: Path
    clean_manifest: Path | None
    labels_dir: Path
    labels_manifest: Path | None
    features_root: Path
    features_manifest: Path | None
    universe: Path | None
    split_manifest: Path | None


@dataclass(frozen=True, eq=False)
class Prepared:
    """Task config, labeler, examples and the split rebuilt from them."""

    task: TaskConfig
    labeler: DirectionStateLabelerConfig
    split_config: SplitConfig
    examples: ExampleSet
    split: SplitResult
    paths: DataPaths
    frozen: SplitManifest | None


def load_task(
    config: Path, *, split_config: Path | None, labeler_config: Path | None
) -> tuple[TaskConfig, SplitConfig, DirectionStateLabelerConfig]:
    """The task config with its split and labeler replaced by separate files when given."""
    task = load_config(config, TaskConfig)
    split = task.split if split_config is None else load_config(split_config, SplitConfig)
    labeler = (
        task.labeler
        if labeler_config is None
        else load_config(labeler_config, DirectionStateLabelerConfig)
    )
    if not isinstance(labeler, DirectionStateLabelerConfig):
        msg = f"{config}: only the direction_state labeler is supported here"
        raise ConfigError(msg)
    return task, split, labeler


def prepare(  # explicit inputs
    task: TaskConfig,
    split_config: SplitConfig,
    labeler: DirectionStateLabelerConfig,
    paths: DataPaths,
    *,
    require_frozen: bool,
) -> Prepared:
    """Examples (universe only, when given) and the split; checked against the frozen manifest."""
    symbols = None if paths.universe is None else load_symbols_file(paths.universe)
    if paths.labels_manifest is not None:
        recorded = read_derived_manifest(paths.labels_manifest)
        if recorded.version != labeler.label_version or recorded.params.get(
            "params_hash"
        ) != config_hash(labeler):
            msg = f"labels in {paths.labels_manifest} were built with other labeler parameters"
            raise DataValidationError(msg)
    examples = prepare_examples(
        paths.clean_dir,
        paths.labels_dir,
        clean_manifest=paths.clean_manifest,
        labels_manifest=paths.labels_manifest,
        symbols=symbols,
    )
    split = build_split(examples.frame, split_config, labeler_purge_bars=labeler.purge_bars)
    frozen = _check_frozen(paths.split_manifest, split_config, split, require_frozen=require_frozen)
    return Prepared(task, labeler, split_config, examples, split, paths, frozen)


def _check_frozen(
    path: Path | None, config: SplitConfig, split: SplitResult, *, require_frozen: bool
) -> SplitManifest | None:
    if path is None or not path.is_file():
        if require_frozen:
            msg = f"split not frozen: {path} does not exist (run `ms-trend split freeze`)"
            raise SplitError(msg)
        return None
    manifest = read_split_manifest(path)
    verify_split_config(manifest, config)
    cut, frozen_cut = split.boundaries, manifest.boundaries
    if cut.train_end_ms != frozen_cut.train_end.ms or cut.val_end_ms != frozen_cut.test_start.ms:
        msg = "the rebuilt split boundaries differ from the frozen split manifest"
        raise SplitError(msg)
    for name in PARTS:
        frozen = manifest.parts[name].counts.examples
        now = int(np.count_nonzero(split.parts[name].mask))
        if frozen != now:
            msg = (
                f"the {name} part has {now} examples, the frozen split {frozen}: "
                "the data or the labels changed after the freeze"
            )
            raise SplitError(msg)
    return manifest


def restrict(
    prepared: Prepared, parts: tuple[str, ...]
) -> tuple[npt.NDArray[np.intp], SplitResult]:
    """Row positions of the examples in ``parts`` and the split cut down to those rows.

    The cut split has the original three part masks over the kept rows only (other parts are all
    ``False``) and no folds. Rows keep their (symbol, timestamp) order.
    """
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        msg = f"unknown split parts {unknown}"
        raise ConfigError(msg)
    keep = np.zeros(len(prepared.examples.frame), dtype=bool)
    for name in parts:
        keep |= np.asarray(prepared.split.parts[name].mask, dtype=bool)
    rows = np.flatnonzero(keep)
    cut: dict[str, Selection] = {}
    for name in PARTS:
        full = prepared.split.parts[name]
        mask = (
            np.asarray(full.mask, dtype=bool)[rows]
            if name in parts
            else np.zeros(rows.size, dtype=bool)
        )
        cut[name] = Selection(mask=mask, purged=full.purged, embargoed=full.embargoed)
    return rows, dataclasses.replace(prepared.split, parts=cut, folds=())


def load_matrix(prepared: Prepared, rows: npt.NDArray[np.intp]) -> DirectionMatrix:
    """Features of the example ``rows``; the stored feature set is checked against its manifest."""
    cfg = prepared.task.features
    manifest_path = prepared.paths.features_manifest
    if manifest_path is not None:
        manifest = read_derived_manifest(manifest_path)
        verify_outputs(manifest, features_dir(prepared.paths.features_root, cfg))
        recorded = manifest.params.get("schema_hash")
        expected = build_feature_schema(cfg)["schema_hash"]
        if recorded != expected:
            msg = (
                f"features in {manifest_path} were built with another feature schema "
                f"({str(recorded)[:12]}) than the config gives ({str(expected)[:12]})"
            )
            raise DataValidationError(msg)
    frame = prepared.examples.frame.iloc[rows].reset_index(drop=True)
    return load_feature_matrix(prepared.paths.features_root, frame, cfg)
