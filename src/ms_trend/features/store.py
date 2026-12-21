"""Оффлайн-матрица фич: ``data/features/1m/<version>/<SYMBOL>.parquet`` + производный манифест.

По одному файлу на символ с ключами ``(symbol, timestamp)`` (``timestamp`` — время открытия
последней строки окна, ``datetime64[ms, UTC]``, как у меток) и одним float32-столбцом на фичу
в порядке схемы. Строки в точности соответствуют валидным окнам сэмплера
(``data/sampling.py``); окна собираются и превращаются в фичи чанками, чтобы тензор
``(N, 64, 6)`` никогда не материализовался целиком.

В билдер попадают только ``timestamp`` и шесть ``DS_COLUMNS`` (плюс ``segment_id`` /
``stale_run`` для сэмплера). ``outlier``, столбцы меток и сырой ``signal_barrier`` не читаются.
"""

from __future__ import annotations

import datetime as dt
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd

from ms_trend.core.bars import validate_market_bars
from ms_trend.core.config import FeatureSetConfig, config_hash
from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import DS_COLUMNS, LOOKBACK_STEPS
from ms_trend.core.vcs import git_sha
from ms_trend.data.clean import BARS_ROLE, EXTRA_COLUMNS, normalize_symbol, symbol_filename
from ms_trend.data.derived_manifest import (
    DerivedInput,
    DerivedManifest,
    DerivedOutput,
    read_derived_manifest,
    sha256_file,
    verify_outputs,
    write_derived_manifest,
)
from ms_trend.data.sampling import MINUTE_MS, SampleExclusion, SymbolWindows, sample_symbol
from ms_trend.features.schema import build_feature_schema, write_feature_schema
from ms_trend.features.window import (
    BUILDER_VERSION,
    build_window_features,
    default_config,
    feature_names,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

TIMEFRAME: Final = "1m"
FEATURES_ROLE: Final = "features"
DEFAULT_CHUNK_SIZE: Final = 100_000
_PARQUET_COMPRESSION: Final = "zstd"
_DIR_MODE: Final = 0o755
_KEY_COLUMNS: Final = ("symbol", "timestamp")


def manifest_name(timeframe: str = TIMEFRAME) -> str:
    """Имя производного манифеста матрицы фич (``features-<tf>``)."""
    return f"features-{timeframe}"


def features_dir(root: Path, config: FeatureSetConfig, timeframe: str = TIMEFRAME) -> Path:
    """Путь ``<root>/<tf>/<version>``."""
    return root / timeframe / config.version


@dataclass(frozen=True, eq=False)
class FeatureBuild:
    """Результат :func:`build_feature_dataset`."""

    manifest: DerivedManifest
    schema: dict[str, Any]
    out_dir: Path
    manifest_path: Path
    schema_path: Path
    manifest_written: bool
    schema_written: bool
    windows: int


def feature_chunks(
    windows: SymbolWindows, config: FeatureSetConfig, chunk_size: int = DEFAULT_CHUNK_SIZE
) -> Iterator[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    """Отдавать ``(конечные timestamps (n,), фичи (n, F) float32)`` по чанкам валидных окон."""
    if chunk_size < 1:
        msg = "chunk_size must be >= 1"
        raise ValueError(msg)
    for start in range(0, len(windows), chunk_size):
        which = np.arange(start, min(start + chunk_size, len(windows)))
        yield (
            windows.timestamps[which],
            build_window_features(windows.gather(which), windows.timestamps[which], config),
        )


def _symbol_frame(
    windows: SymbolWindows, config: FeatureSetConfig, chunk_size: int
) -> pd.DataFrame:
    """Ключи и фичи одного символа, посчитанные по чанкам."""
    stamps: list[np.ndarray[Any, Any]] = []
    matrices: list[np.ndarray[Any, Any]] = []
    for ts_ms, matrix in feature_chunks(windows, config, chunk_size):
        stamps.append(ts_ms)
        matrices.append(matrix)
    ts = np.concatenate(stamps)
    frame = pd.DataFrame(np.concatenate(matrices), columns=list(feature_names(config)))
    frame.insert(
        0, "timestamp", pd.DatetimeIndex(pd.to_datetime(ts, unit="ms", utc=True)).as_unit("ms")
    )
    frame.insert(0, "symbol", pd.Series([windows.symbol] * len(ts), dtype="string"))
    return frame


def read_features(path: Path) -> pd.DataFrame:
    """Файл фич одного символа: ``symbol``, ``timestamp`` и float32-столбцы фич."""
    return pd.read_parquet(path, engine="pyarrow")


def _clean_files(clean_dir: Path, manifest: Path | None) -> list[Path]:
    if manifest is None:
        return sorted(clean_dir.glob("*.parquet"))
    recorded = read_derived_manifest(manifest)
    verify_outputs(recorded, clean_dir)
    return [clean_dir / o.path for o in recorded.outputs if o.role == BARS_ROLE]


def _publish(staged: Path, final: Path) -> None:
    """Заменить ``final`` на ``staged``; заменять можно только старый каталог фич."""
    backup = final.with_name(f"{final.name}.old")
    if backup.exists() and not final.exists():  # прошлый запуск упал между двумя переименованиями
        backup.replace(final)
    if final.exists():
        for entry in final.iterdir():
            if not (entry.is_file() and entry.name.endswith(".parquet")):
                msg = f"refusing to replace {final}: it holds {entry.name}, not a feature matrix"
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


@dataclass
class _Staged:
    outputs: list[DerivedOutput]
    inputs: list[DerivedInput]
    excluded: dict[str, int]
    without_windows: list[str]
    windows: int


def _check_restricted(out_dir: Path, wanted: Collection[str] | None) -> None:
    """Ограниченная сборка переписывает каталог целиком и не должна удалять чужие символы."""
    if wanted is None or not out_dir.is_dir():
        return
    keep = {symbol_filename(s) for s in wanted}
    others = sorted(p.name for p in out_dir.glob("*.parquet") if p.name not in keep)
    if others:
        msg = (
            f"refusing a restricted build into {out_dir}: it would delete the matrix of "
            f"{len(others)} other symbols (use another --out or a new feature version)"
        )
        raise DataValidationError(msg)


def _stage_symbols(
    files: list[Path],
    staged: Path,
    wanted: Collection[str] | None,
    config: FeatureSetConfig,
    chunk_size: int,
) -> _Staged:
    """Посчитать фичи из clean-файлов по одному символу в каталог ``staged``."""
    result = _Staged([], [], dict.fromkeys((r.value for r in SampleExclusion), 0), [], 0)
    seen: set[str] = set()
    for source in files:
        frame = pd.read_parquet(source, engine="pyarrow")
        validate_market_bars(frame, allow_extra=EXTRA_COLUMNS)
        symbol = str(frame["symbol"].iloc[0])
        if wanted is not None and symbol not in wanted:
            continue
        if symbol in seen:
            raise DataValidationError(f"symbol {symbol} occurs in more than one clean file")
        seen.add(symbol)
        result.inputs.append(
            DerivedInput(
                name=source.name, sha256=sha256_file(source), size_bytes=source.stat().st_size
            )
        )
        windows = sample_symbol(symbol, frame, LOOKBACK_STEPS)
        for reason, count in windows.exclusions.items():
            result.excluded[reason] += count
        if not len(windows):
            result.without_windows.append(symbol)
            continue
        path = staged / symbol_filename(symbol)
        matrix = _symbol_frame(windows, config, chunk_size)
        matrix.to_parquet(path, engine="pyarrow", compression=_PARQUET_COMPRESSION, index=False)
        result.windows += len(matrix)
        result.outputs.append(
            DerivedOutput(
                path=path.name, role=FEATURES_ROLE, sha256=sha256_file(path), rows=len(matrix)
            )
        )
    return result


def build_feature_dataset(  # noqa: PLR0913
    clean_dir: Path,
    *,
    out_root: Path,
    manifest_out: Path,
    schema_out: Path,
    config: FeatureSetConfig | None = None,
    clean_manifest: Path | None = None,
    symbols: Collection[str] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    created_at: dt.datetime | None = None,
    code_version: str | None = None,
) -> FeatureBuild:
    """Посчитать фичи для каждого валидного окна ``clean-v1`` и сохранить матрицу, манифест, схему.

    С ``clean_manifest`` исходные clean-файлы сперва проверяются по SHA-256. Символы читаются
    и пишутся по одному; каталог Parquet готовится во временной директории и подменяется;
    ``clean_dir`` открывается только на чтение. ``symbols`` ограничивает сборку подмножеством.
    """
    cfg = config or default_config()
    if chunk_size < 1:
        msg = "chunk_size must be >= 1"
        raise ValueError(msg)
    if clean_manifest is not None and not clean_manifest.is_file():
        raise DataValidationError(f"clean manifest not found: {clean_manifest}")
    if not clean_dir.is_dir():
        raise DataValidationError(f"clean directory not found: {clean_dir}")
    wanted = None if symbols is None else {normalize_symbol(s) for s in symbols}
    files = _clean_files(clean_dir, clean_manifest)
    if not files:
        raise DataValidationError(f"no clean symbols in {clean_dir}")
    schema = build_feature_schema(cfg)
    version = code_version if code_version is not None else git_sha()

    out_dir = features_dir(out_root, cfg)
    _check_restricted(out_dir, wanted)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=f".{out_dir.name}."))
    try:
        staged.chmod(_DIR_MODE)
        built = _stage_symbols(files, staged, wanted, cfg, chunk_size)
        if not built.outputs:
            raise DataValidationError(f"no valid windows to featurise in {clean_dir}")
        _publish(staged, out_dir)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    outputs, inputs, excluded = built.outputs, built.inputs, built.excluded
    without_windows, total_windows = built.without_windows, built.windows

    stamp = created_at if created_at is not None else dt.datetime.now(dt.UTC)
    manifest = DerivedManifest(
        manifest_version=1,
        name=manifest_name(),
        version=cfg.version,
        inputs=inputs,
        params={
            **cfg.model_dump(mode="json"),
            "params_hash": config_hash(cfg),
            "schema_hash": schema["schema_hash"],
            "builder_version": BUILDER_VERSION,
            "timeframe": TIMEFRAME,
            "window_size": LOOKBACK_STEPS,
            "minute_ms": MINUTE_MS,
            "columns_used": list(DS_COLUMNS),
            "sampler_columns": ["timestamp", "segment_id", "stale_run"],
            "signal_barrier_used": False,
            "outlier_used": False,
            "label_columns_used": False,
            "key_columns": list(_KEY_COLUMNS),
            "parquet_compression": _PARQUET_COMPRESSION,
        },
        code_version=version,
        outputs=outputs,
        excluded=excluded,
        created_at=_utc_iso(stamp),
        details={
            "clean_manifest_verified": clean_manifest is not None,
            "symbols": len(outputs),
            "symbols_without_windows": sorted(without_windows),
            "windows": total_windows,
            "n_features": schema["n_features"],
            "restricted_to_symbols": None if wanted is None else sorted(wanted),
        },
    )
    return FeatureBuild(
        manifest=manifest,
        schema=schema,
        out_dir=out_dir,
        manifest_path=manifest_out,
        schema_path=schema_out,
        manifest_written=write_derived_manifest(manifest, manifest_out),
        schema_written=write_feature_schema(schema, schema_out),
        windows=total_windows,
    )
