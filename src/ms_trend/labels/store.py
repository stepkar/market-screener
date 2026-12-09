"""Storage of direction-state labels: ``data/labels/<task>/<tf>/<label_version>/<SYMBOL>.parquet``
plus a derived manifest (inputs and outputs by SHA-256) and the label definition (Arch. §4.4, §5).
"""

from __future__ import annotations

import datetime as dt
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from ms_trend.core.config import DirectionStateLabelerConfig, config_hash
from ms_trend.core.errors import DataValidationError
from ms_trend.core.vcs import git_sha
from ms_trend.data.clean import BARS_ROLE, read_clean, symbol_filename
from ms_trend.data.derived_manifest import (
    DerivedInput,
    DerivedManifest,
    DerivedOutput,
    read_derived_manifest,
    sha256_file,
    write_derived_manifest,
)
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.labels.definition import (
    LabelDefinition,
    build_direction_definition,
    write_label_definition,
)
from ms_trend.labels.direction_state import (
    UNDEFINED_REASONS,
    build_direction_labels_by_symbol,
)
from ms_trend.labels.stats import LabelStats, direction_label_stats

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd

TASK: Final = "direction_state"
TIMEFRAME: Final = "1m"
LABELS_ROLE: Final = "labels"
_PARQUET_COMPRESSION: Final = "zstd"
_DIR_MODE: Final = 0o755


def manifest_name(task: str = TASK, timeframe: str = TIMEFRAME) -> str:
    """Name of the derived manifest of a label set (``labels-<task>-<tf>``)."""
    return f"labels-{task}-{timeframe}"


def labels_dir(root: Path, cfg: DirectionStateLabelerConfig, timeframe: str = TIMEFRAME) -> Path:
    """``<root>/direction_state/<tf>/<label_version>``."""
    return root / TASK / timeframe / cfg.label_version


@dataclass(frozen=True, eq=False)
class LabelBuild:
    """Outcome of :func:`build_direction_dataset`."""

    manifest: DerivedManifest
    definition: LabelDefinition
    stats: LabelStats
    out_dir: Path
    manifest_path: Path
    manifest_written: bool
    definition_written: bool
    labels: Mapping[str, pd.DataFrame]


def _clean_files(clean_dir: Path, manifest: Path | None) -> list[Path]:
    if manifest is None:
        return sorted(clean_dir.glob("*.parquet"))
    recorded = read_derived_manifest(manifest)
    return [clean_dir / o.path for o in recorded.outputs if o.role == BARS_ROLE]


def _publish(staged: Path, final: Path) -> None:
    """Replace ``final`` by ``staged``; only an earlier label directory may be replaced."""
    backup = final.with_name(f"{final.name}.old")
    if final.exists():
        for entry in final.iterdir():
            if not (entry.is_file() and entry.name.endswith(".parquet")):
                msg = f"refusing to replace {final}: it holds {entry.name}, not a label dataset"
                raise DataValidationError(msg)
        shutil.rmtree(backup, ignore_errors=True)
        final.replace(backup)
    final.parent.mkdir(parents=True, exist_ok=True)
    try:
        staged.replace(final)
    except BaseException:
        if backup.exists() and not final.exists():
            backup.replace(final)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def _utc_iso(moment: dt.datetime) -> str:
    stamp = moment.replace(tzinfo=dt.UTC) if moment.tzinfo is None else moment.astimezone(dt.UTC)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}Z"


def build_direction_dataset(  # noqa: PLR0913
    clean_dir: Path,
    *,
    out_root: Path,
    manifest_out: Path,
    definition_out: Path,
    config: DirectionStateLabelerConfig,
    clean_manifest: Path | None = None,
    created_at: dt.datetime | None = None,
    code_version: str | None = None,
) -> LabelBuild:
    """Label every symbol of ``clean-v1`` and store labels, derived manifest and definition.

    ``clean_manifest`` makes ``read_clean`` verify the clean files by SHA-256 first. The parquet
    directory is staged and swapped in; ``clean_dir`` is only read.
    """
    if clean_manifest is not None and not clean_manifest.is_file():
        raise DataValidationError(f"clean manifest not found: {clean_manifest}")
    if not clean_dir.is_dir():
        raise DataValidationError(f"clean directory not found: {clean_dir}")
    inputs_files = _clean_files(clean_dir, clean_manifest)
    clean = read_clean(clean_dir, manifest=clean_manifest)
    if not clean:
        raise DataValidationError(f"no clean symbols in {clean_dir}")
    labels = build_direction_labels_by_symbol(clean, config)
    stats = direction_label_stats(labels)
    version = code_version if code_version is not None else git_sha()

    out_dir = labels_dir(out_root, config)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=f".{out_dir.name}."))
    try:
        staged.chmod(_DIR_MODE)
        outputs: list[DerivedOutput] = []
        for symbol, frame in labels.items():
            path = staged / symbol_filename(symbol)
            frame.to_parquet(path, engine="pyarrow", compression=_PARQUET_COMPRESSION, index=False)
            outputs.append(
                DerivedOutput(
                    path=path.name, role=LABELS_ROLE, sha256=sha256_file(path), rows=len(frame)
                )
            )
        _publish(staged, out_dir)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise

    stamp = created_at if created_at is not None else dt.datetime.now(dt.UTC)
    manifest = DerivedManifest(
        manifest_version=1,
        name=manifest_name(),
        version=config.label_version,
        inputs=[
            DerivedInput(name=p.name, sha256=sha256_file(p), size_bytes=p.stat().st_size)
            for p in inputs_files
        ],
        params={
            **config.model_dump(mode="json"),
            "params_hash": config_hash(config),
            "timeframe": TIMEFRAME,
            "minute_ms": MINUTE_MS,
            "label_available_offset_ms": (config.horizon + config.min_duration) * MINUTE_MS,
            "columns_used": ["timestamp", "symbol", "segment_id", "stale_run", "close"],
            "signal_barrier_used": False,
            "parquet_compression": _PARQUET_COMPRESSION,
        },
        code_version=version,
        outputs=outputs,
        excluded={reason.value: stats.undefined[reason.value] for reason in UNDEFINED_REASONS},
        created_at=_utc_iso(stamp),
        details={
            "clean_manifest_verified": clean_manifest is not None,
            "symbols": len(labels),
            "stats": stats.model_dump(mode="json"),
        },
    )
    definition = build_direction_definition(
        config,
        excluded_counts=manifest.excluded,
        class_distribution={"all": stats.class_counts},
        code_version=version,
    )
    return LabelBuild(
        manifest=manifest,
        definition=definition,
        stats=stats,
        out_dir=out_dir,
        manifest_path=manifest_out,
        manifest_written=write_derived_manifest(manifest, manifest_out),
        definition_written=write_label_definition(definition, definition_out),
        labels=labels,
    )
