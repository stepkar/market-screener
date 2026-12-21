"""Офлайн-матрица признаков на фикстурах: ключи, манифест, чанки, отравление, защита."""

from __future__ import annotations

import csv
import datetime as dt
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.config import DirectionStateLabelerConfig
from ms_trend.core.errors import DataValidationError, MarketScreenerError
from ms_trend.core.types import DS_COLUMNS, FORBIDDEN_MODEL_INPUTS
from ms_trend.data.clean import build_clean, read_clean
from ms_trend.data.derived_manifest import read_derived_manifest, sha256_file, verify_outputs
from ms_trend.data.sampling import SymbolWindows, build_sample_index
from ms_trend.features import store
from ms_trend.features.schema import read_feature_schema
from ms_trend.features.store import (
    FEATURES_ROLE,
    FeatureBuild,
    build_feature_dataset,
    feature_chunks,
    features_dir,
    manifest_name,
    read_features,
)
from ms_trend.features.window import (
    build_window_features,
    default_config,
    feature_names,
)
from ms_trend.labels.direction_state import build_direction_labels_by_symbol

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
STAMP = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.UTC)
FIXED: dict[str, Any] = {"created_at": STAMP, "code_version": "test"}
CFG = default_config()
NAMES = feature_names(CFG)


def _raw_dir(tmp_path_factory: pytest.TempPathFactory, name: str) -> Path:
    directory = tmp_path_factory.mktemp(name) / "raw"
    directory.mkdir()
    return directory


def _clean(raw: Path, tmp_path_factory: pytest.TempPathFactory, name: str) -> Path:
    out = tmp_path_factory.mktemp(name)
    build_clean(
        raw,
        out_dir=out / "v1",
        manifest_out=out / "clean-v1.json",
        allow_schema_diff=True,
        created_at=STAMP,
        code_version="test",
    )
    return out


def _features(clean_root: Path, tmp_path: Path, **overrides: Any) -> FeatureBuild:
    options: dict[str, Any] = {
        "out_root": tmp_path / "features",
        "manifest_out": tmp_path / "features.json",
        "schema_out": tmp_path / "feature-schema.json",
        "clean_manifest": clean_root / "clean-v1.json",
        **FIXED,
        **overrides,
    }
    return build_feature_dataset(clean_root / "v1", **options)


@pytest.fixture(scope="module")
def clean_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    raw = _raw_dir(tmp_path_factory, "sample")
    (raw / "sample_minutes.csv").write_bytes(SAMPLE.read_bytes())
    return _clean(raw, tmp_path_factory, "clean")


@pytest.fixture(scope="module")
def built(clean_root: Path, tmp_path_factory: pytest.TempPathFactory) -> FeatureBuild:
    return _features(clean_root, tmp_path_factory.mktemp("features-out"))


def shas(build: FeatureBuild) -> dict[str, str]:
    return {o.path: o.sha256 for o in build.manifest.outputs}


def _frames(build: FeatureBuild) -> dict[str, pd.DataFrame]:
    return {p.stem: read_features(p) for p in sorted(build.out_dir.glob("*.parquet"))}


# ------------------------------------------------------------------ содержимое


def test_files_hold_exactly_the_sampler_windows(built: FeatureBuild, clean_root: Path) -> None:
    clean = read_clean(clean_root / "v1", manifest=clean_root / "clean-v1.json")
    index = build_sample_index(clean)
    frames = _frames(built)
    assert sorted(frames) == sorted(clean)
    assert built.windows == len(index) == sum(len(f) for f in frames.values())
    for symbol, frame in frames.items():
        sw = index.symbols[symbol]
        assert list(frame.columns) == ["symbol", "timestamp", *NAMES]
        assert str(frame["timestamp"].dtype) == "datetime64[ms, UTC]"
        assert (frame["symbol"] == symbol).all()
        stamps = frame["timestamp"].dt.as_unit("ms").astype("int64").to_numpy()
        assert np.array_equal(stamps, sw.timestamps)
        assert frame["timestamp"].is_monotonic_increasing
        assert frame["timestamp"].is_unique
        assert all(str(frame[name].dtype) == "float32" for name in NAMES)
        assert np.isfinite(frame[list(NAMES)].to_numpy()).all()
    assert built.manifest.excluded == index.exclusions()
    assert built.manifest.excluded["segment_break"] > 0  # в фикстурах есть реальные разрывы


def test_matrix_equals_the_builder_on_the_full_gather(
    built: FeatureBuild, clean_root: Path
) -> None:
    clean = read_clean(clean_root / "v1", manifest=clean_root / "clean-v1.json")
    index = build_sample_index(clean)
    for symbol, frame in _frames(built).items():
        sw = index.symbols[symbol]
        direct = build_window_features(sw.gather(), sw.timestamps, CFG)
        assert np.array_equal(frame[list(NAMES)].to_numpy(), direct), symbol


def test_features_join_labels_on_symbol_and_timestamp(
    built: FeatureBuild, clean_root: Path
) -> None:
    clean = read_clean(clean_root / "v1", manifest=clean_root / "clean-v1.json")
    labels = build_direction_labels_by_symbol(
        clean, DirectionStateLabelerConfig(kind="direction_state")
    )
    for symbol, frame in _frames(built).items():
        joined = frame[["symbol", "timestamp"]].merge(
            labels[symbol][["symbol", "timestamp", "label"]], on=["symbol", "timestamp"], how="left"
        )
        assert len(joined) == len(frame)  # ключи уникальны с обеих сторон
        assert joined["label"].notna().any()
        assert joined["timestamp"].equals(frame["timestamp"])


def test_no_label_flag_or_forbidden_column_in_the_matrix(built: FeatureBuild) -> None:
    for frame in _frames(built).values():
        bad = set(FORBIDDEN_MODEL_INPUTS) | {"label", "outlier", "event_ts", "label_available_ts"}
        assert not bad & set(frame.columns)
        assert not any("label" in c or "outlier" in c for c in frame.columns)


# ------------------------------------------------------------------ чанки и память


@pytest.mark.parametrize("chunk_size", [1, 7, 500])
def test_chunked_features_equal_one_shot_features(clean_root: Path, chunk_size: int) -> None:
    index = build_sample_index(read_clean(clean_root / "v1", manifest=clean_root / "clean-v1.json"))
    sw = index.symbols["BTCUSDT"]
    chunks = list(feature_chunks(sw, CFG, chunk_size))
    assert len(chunks) == -(-len(sw) // chunk_size)
    assert np.array_equal(np.concatenate([t for t, _ in chunks]), sw.timestamps)
    assert np.array_equal(
        np.vstack([m for _, m in chunks]), build_window_features(sw.gather(), sw.timestamps, CFG)
    )
    with pytest.raises(ValueError, match="chunk_size"):
        list(feature_chunks(sw, CFG, 0))


def test_matrix_is_built_in_chunks_never_whole(
    clean_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[int] = []
    original = SymbolWindows.gather

    def spy(self: SymbolWindows, which: Any = None) -> Any:
        asked.append(len(self) if which is None else len(which))
        return original(self, which)

    monkeypatch.setattr(SymbolWindows, "gather", spy)
    shapes: list[tuple[int, ...]] = []
    real = build_window_features

    def record(windows: Any, ts: Any, config: Any = None) -> Any:
        shapes.append(windows.shape)
        return real(windows, ts, config)

    monkeypatch.setattr(store, "build_window_features", record)
    build = _features(clean_root, tmp_path, chunk_size=300)
    assert asked
    assert max(asked) <= 300
    assert len(asked) > len(build.manifest.outputs)  # несколько чанков на тикер
    assert all(shape[1:] == (64, len(DS_COLUMNS)) for shape in shapes)
    assert sum(shape[0] for shape in shapes) == build.windows


def test_chunk_size_does_not_change_the_files(
    built: FeatureBuild, clean_root: Path, tmp_path: Path
) -> None:
    assert shas(_features(clean_root, tmp_path, chunk_size=64)) == shas(built)
    with pytest.raises(ValueError, match="chunk_size"):
        _features(clean_root, tmp_path, chunk_size=0)


# ------------------------------------------------------------------ манифест и детерминизм


def test_manifest_describes_inputs_outputs_and_schema(
    built: FeatureBuild, clean_root: Path
) -> None:
    manifest = built.manifest
    assert manifest.name == manifest_name() == "features-1m"
    assert manifest.version == "v1"
    assert built.out_dir == features_dir(built.out_dir.parents[1], CFG)
    verify_outputs(manifest, built.out_dir)
    assert {o.role for o in manifest.outputs} == {FEATURES_ROLE}
    assert [o.path for o in manifest.outputs] == sorted(o.path for o in manifest.outputs)
    clean_files = {
        o.path: o.sha256 for o in read_derived_manifest(clean_root / "clean-v1.json").outputs
    }
    assert {i.name: i.sha256 for i in manifest.inputs} == {
        k: v for k, v in clean_files.items() if k.endswith(".parquet") and "/" not in k
    }
    params = manifest.params
    assert params["signal_barrier_used"] is False
    assert params["outlier_used"] is False
    assert params["label_columns_used"] is False
    assert params["columns_used"] == list(DS_COLUMNS)
    assert params["key_columns"] == ["symbol", "timestamp"]
    schema = read_feature_schema(built.schema_path)
    assert params["schema_hash"] == schema["schema_hash"] == built.schema["schema_hash"]
    assert manifest.details["n_features"] == len(NAMES)
    assert manifest.details["windows"] == built.windows
    assert manifest.details["clean_manifest_verified"] is True
    assert sum(o.rows for o in manifest.outputs) == built.windows


def test_repeated_run_is_idempotent_and_byte_identical(
    built: FeatureBuild, clean_root: Path, tmp_path: Path
) -> None:
    first = _features(clean_root, tmp_path)
    second = _features(clean_root, tmp_path)
    assert first.manifest_written is True
    assert first.schema_written is True
    assert second.manifest_written is False
    assert second.schema_written is False
    assert shas(second) == shas(first) == shas(built)
    assert [p.name for p in sorted(second.out_dir.iterdir())] == sorted(shas(second))
    leftovers = [p.name for p in second.out_dir.parent.iterdir() if p.name != second.out_dir.name]
    assert leftovers == []  # временные и резервные каталоги убраны


def test_changed_parameters_change_the_files_and_the_schema_hash(
    built: FeatureBuild, clean_root: Path, tmp_path: Path
) -> None:
    other_cfg = CFG.model_copy(update={"rd_lag_bars": 2, "version": "v2"})
    other = _features(clean_root, tmp_path, config=other_cfg)
    assert other.out_dir.name == "v2"
    assert shas(other) != shas(built)
    assert other.schema["schema_hash"] != built.schema["schema_hash"]
    assert other.manifest.params["rd_lag_bars"] == 2


def test_symbols_can_be_restricted(clean_root: Path, tmp_path: Path) -> None:
    build = _features(clean_root, tmp_path, symbols=["btcusdt"])
    assert [o.path for o in build.manifest.outputs] == ["BTCUSDT.parquet"]
    assert [i.name for i in build.manifest.inputs] == ["BTCUSDT.parquet"]
    assert build.manifest.details["restricted_to_symbols"] == ["BTCUSDT"]
    with pytest.raises(DataValidationError, match="no valid windows"):
        _features(clean_root, tmp_path / "none", symbols=["NOPE"])


# ------------------------------------------------------------------ отравление


def _poisoned_raw(tmp_path_factory: pytest.TempPathFactory, mode: str) -> Path:
    directory = _raw_dir(tmp_path_factory, f"raw-{mode}")
    with SAMPLE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    column = header.index("signal_barrier")
    rng = random.Random(11)  # noqa: S311
    values = [r[column] for r in body]
    if mode == "shuffle":
        rng.shuffle(values)
    elif mode == "flip":
        values = ["0" if v == "1" else "1" for v in values]
    elif mode == "noise":
        values = [str(rng.random()) for _ in values]
    if mode == "absent":
        header = [h for h in header if h != "signal_barrier"]
        body = [r[:column] + r[column + 1 :] for r in body]
    else:
        for r, v in zip(body, values, strict=True):
            r[column] = v
    with (directory / "sample_minutes.csv").open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows([header, *body])
    return directory


@pytest.mark.parametrize("mode", ["shuffle", "flip", "noise", "absent"])
def test_signal_barrier_poison_features_are_bit_identical(
    mode: str,
    built: FeatureBuild,
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
) -> None:
    poisoned_clean = _clean(_poisoned_raw(tmp_path_factory, mode), tmp_path_factory, f"c-{mode}")
    poisoned = _features(poisoned_clean, tmp_path)
    assert shas(poisoned) == shas(built)  # parquet с признаками совпадает побайтово
    assert poisoned.manifest.excluded == built.manifest.excluded
    assert poisoned.manifest.inputs == built.manifest.inputs  # даже clean-v1 побитово тот же
    assert poisoned.schema == built.schema
    for symbol, frame in _frames(built).items():
        pd.testing.assert_frame_equal(_frames(poisoned)[symbol], frame)


def test_the_outlier_flag_is_not_a_feature_input(
    built: FeatureBuild, clean_root: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "clean" / "v1"
    copy.mkdir(parents=True)
    for path in (clean_root / "v1").glob("*.parquet"):
        frame = pd.read_parquet(path)
        frame["outlier"] = ~frame["outlier"]  # все флаги инвертированы
        frame.to_parquet(copy / path.name, index=False)
    build = build_feature_dataset(
        copy,
        out_root=tmp_path / "features",
        manifest_out=tmp_path / "f.json",
        schema_out=tmp_path / "s.json",
        **FIXED,
    )
    for symbol, frame in _frames(built).items():
        pd.testing.assert_frame_equal(_frames(build)[symbol], frame)


def test_a_forbidden_column_in_clean_is_refused_before_featurising(
    clean_root: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "clean" / "v1"
    copy.mkdir(parents=True)
    path = next((clean_root / "v1").glob("*.parquet"))
    frame = pd.read_parquet(path)
    frame["signal_barrier"] = 1
    frame.to_parquet(copy / path.name, index=False)
    with pytest.raises(MarketScreenerError):
        build_feature_dataset(
            copy,
            out_root=tmp_path / "features",
            manifest_out=tmp_path / "f.json",
            schema_out=tmp_path / "s.json",
            **FIXED,
        )
    assert not (tmp_path / "features" / "1m" / "v1").exists()


# ------------------------------------------------------------------ безопасность


def test_missing_inputs_are_errors(clean_root: Path, tmp_path: Path) -> None:
    common: dict[str, Any] = {
        "out_root": tmp_path / "features",
        "manifest_out": tmp_path / "m.json",
        "schema_out": tmp_path / "s.json",
    }
    with pytest.raises(DataValidationError, match="clean directory not found"):
        build_feature_dataset(tmp_path / "nope", **common)
    with pytest.raises(DataValidationError, match="clean manifest not found"):
        build_feature_dataset(clean_root / "v1", clean_manifest=tmp_path / "nope.json", **common)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DataValidationError, match="no clean symbols"):
        build_feature_dataset(empty, **common)


def test_a_changed_clean_file_is_detected_by_the_manifest(clean_root: Path, tmp_path: Path) -> None:
    copy = tmp_path / "clean"
    (copy / "v1" / "_meta").mkdir(parents=True)
    for path in (clean_root / "v1").rglob("*.parquet"):
        (copy / "v1" / path.relative_to(clean_root / "v1")).write_bytes(path.read_bytes())
    (copy / "clean-v1.json").write_bytes((clean_root / "clean-v1.json").read_bytes())
    victim = copy / "v1" / "BTCUSDT.parquet"
    victim.write_bytes(victim.read_bytes() + b"x")
    with pytest.raises(DataValidationError, match="differs from its manifest"):
        _features(copy, tmp_path)
    assert not (tmp_path / "features" / "1m" / "v1").exists()


def test_a_foreign_directory_is_never_replaced(clean_root: Path, tmp_path: Path) -> None:
    target = features_dir(tmp_path / "features", CFG)
    target.mkdir(parents=True)
    (target / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(DataValidationError, match="refusing to replace"):
        _features(clean_root, tmp_path)
    assert (target / "notes.txt").read_text(encoding="utf-8") == "mine"
    assert [p.name for p in target.parent.iterdir()] == ["v1"]  # staging удалён


def test_a_failed_build_leaves_the_previous_matrix_intact(
    clean_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _features(clean_root, tmp_path)
    before = {p.name: sha256_file(p) for p in first.out_dir.iterdir()}

    def boom(*_: Any, **__: Any) -> Any:
        msg = "boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(store, "build_window_features", boom)
    with pytest.raises(RuntimeError, match="boom"):
        _features(clean_root, tmp_path)
    assert {p.name: sha256_file(p) for p in first.out_dir.iterdir()} == before
    assert [p.name for p in first.out_dir.parent.iterdir()] == ["v1"]


def test_a_restricted_build_never_deletes_other_symbols(
    built: FeatureBuild, clean_root: Path, tmp_path: Path
) -> None:
    full = _features(clean_root, tmp_path)
    before = shas(full)
    with pytest.raises(DataValidationError, match="restricted build"):
        _features(clean_root, tmp_path, symbols=["BTCUSDT"])
    assert {p.name: sha256_file(p) for p in full.out_dir.iterdir()} == before
    only = _features(clean_root, tmp_path / "only", symbols=["BTCUSDT"])
    again = _features(clean_root, tmp_path / "only", symbols=["BTCUSDT"])  # тот же набор — ок
    assert shas(again) == shas(only) == {"BTCUSDT.parquet": before["BTCUSDT.parquet"]}
    wider = _features(clean_root, tmp_path / "only")  # полная сборка может заменить усечённую
    assert shas(wider) == shas(built)


def test_a_backup_left_by_a_crashed_swap_is_restored(clean_root: Path, tmp_path: Path) -> None:
    first = _features(clean_root, tmp_path)
    backup = first.out_dir.with_name(f"{first.out_dir.name}.old")
    first.out_dir.replace(backup)  # имитация падения между двумя переименованиями
    other = _features(clean_root, tmp_path, config=CFG.model_copy(update={"version": "v2"}))
    assert other.out_dir.exists()
    again = _features(clean_root, tmp_path)
    assert shas(again) == shas(first)
    assert not backup.exists()


def test_two_clean_files_of_one_symbol_are_refused(clean_root: Path, tmp_path: Path) -> None:
    copy = tmp_path / "clean" / "v1"
    copy.mkdir(parents=True)
    for path in (clean_root / "v1").glob("*.parquet"):
        (copy / path.name).write_bytes(path.read_bytes())
    (copy / "BTCUSDT-again.parquet").write_bytes((copy / "BTCUSDT.parquet").read_bytes())
    with pytest.raises(DataValidationError, match="more than one clean file"):
        build_feature_dataset(
            copy,
            out_root=tmp_path / "features",
            manifest_out=tmp_path / "f.json",
            schema_out=tmp_path / "s.json",
            **FIXED,
        )
    assert not (tmp_path / "features" / "1m" / "v1").exists()
