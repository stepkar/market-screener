"""Датасет меток на фикстурах: классы, манифест, детерминизм, отравление, защита."""

from __future__ import annotations

import csv
import datetime as dt
import random
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ms_trend.core.config import DirectionStateLabelerConfig
from ms_trend.core.errors import DataValidationError
from ms_trend.data.clean import BARS_ROLE, build_clean, read_clean
from ms_trend.data.derived_manifest import (
    read_derived_manifest,
    sha256_file,
    verify_outputs,
)
from ms_trend.labels.direction_state import LABEL_COLUMNS, UNDEFINED_REASONS
from ms_trend.labels.store import (
    LABELS_ROLE,
    LabelBuild,
    build_direction_dataset,
    labels_dir,
    manifest_name,
)

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
STAMP = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.UTC)
FIXED: dict[str, Any] = {"created_at": STAMP, "code_version": "test"}
CFG = DirectionStateLabelerConfig(kind="direction_state")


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


def _labels(clean_root: Path, tmp_path: Path, cfg: DirectionStateLabelerConfig = CFG) -> LabelBuild:
    return build_direction_dataset(
        clean_root / "v1",
        out_root=tmp_path / "labels",
        manifest_out=tmp_path / "labels.json",
        definition_out=tmp_path / "definition.json",
        config=cfg,
        clean_manifest=clean_root / "clean-v1.json",
        **FIXED,
    )


@pytest.fixture(scope="module")
def clean_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    raw = _raw_dir(tmp_path_factory, "sample")
    (raw / "sample_minutes.csv").write_bytes(SAMPLE.read_bytes())
    return _clean(raw, tmp_path_factory, "clean")


@pytest.fixture(scope="module")
def built(clean_root: Path, tmp_path_factory: pytest.TempPathFactory) -> LabelBuild:
    return _labels(clean_root, tmp_path_factory.mktemp("labels-out"))


def shas(build: LabelBuild) -> dict[str, str]:
    return {o.path: o.sha256 for o in build.manifest.outputs}


# ------------------------------------------------------------------ содержимое на фикстурах


def test_all_three_classes_occur_on_the_fixtures(built: LabelBuild) -> None:
    counts = built.stats.class_counts
    assert all(counts[name] > 0 for name in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD")), counts
    for symbol, frame in built.labels.items():
        values = set(frame["label"].dropna())
        assert values == {-1, 0, 1}, (symbol, values)


def test_every_undefined_bar_has_a_reason_and_counts_match(built: LabelBuild) -> None:
    total_na = 0
    for frame in built.labels.values():
        assert frame["label"].isna().equals(frame["reason"].notna())
        total_na += int(frame["label"].isna().sum())
        assert set(frame["reason"].dropna()) <= {r.value for r in UNDEFINED_REASONS}
    assert sum(built.manifest.excluded.values()) == total_na
    assert built.stats.rows == built.stats.defined + total_na
    assert set(built.manifest.excluded) == {r.value for r in UNDEFINED_REASONS}
    assert built.manifest.excluded["vol_warmup"] > 0
    assert built.manifest.excluded["tail_no_future"] > 0
    assert built.manifest.excluded["gap_in_horizon"] > 0  # в фикстурах есть реальные разрывы


def test_labels_are_row_aligned_with_clean(built: LabelBuild, clean_root: Path) -> None:
    clean = read_clean(clean_root / "v1", manifest=clean_root / "clean-v1.json")
    assert list(built.labels) == sorted(clean)
    for symbol, frame in built.labels.items():
        assert list(frame.columns) == list(LABEL_COLUMNS)
        assert frame["timestamp"].equals(clean[symbol]["timestamp"])
        assert frame["segment_id"].equals(clean[symbol]["segment_id"])
        # каждая метка остаётся в своём сегменте: доступность строго после события
        assert (frame["label_available_ts"] > frame["event_ts"]).all()


def test_parquet_roundtrip_keeps_dtypes(built: LabelBuild) -> None:
    path = built.out_dir / "BTCUSDT.parquet"
    stored = pd.read_parquet(path)
    pd.testing.assert_frame_equal(stored, built.labels["BTCUSDT"])
    assert str(stored["label"].dtype) == "Int8"


# ------------------------------------------------------------------ манифест и раскладка


def test_layout_and_manifest(built: LabelBuild, clean_root: Path, tmp_path: Path) -> None:
    assert built.out_dir.relative_to(built.out_dir.parents[3]).as_posix() == (
        "labels/direction_state/1m/v1"
    )
    assert built.out_dir == labels_dir(built.out_dir.parents[2], CFG)
    manifest = read_derived_manifest(built.manifest_path)
    assert manifest == built.manifest
    assert manifest.name == manifest_name() == "labels-direction_state-1m"
    assert manifest.version == "v1"
    assert manifest.params["signal_barrier_used"] is False
    assert manifest.params["label_available_offset_ms"] == 13 * 60_000
    assert manifest.params["horizon"] == 10
    assert manifest.details["clean_manifest_verified"] is True
    assert {o.role for o in manifest.outputs} == {LABELS_ROLE}
    verify_outputs(manifest, built.out_dir)
    clean = read_derived_manifest(clean_root / "clean-v1.json")
    clean_bars = {o.path: o.sha256 for o in clean.outputs if o.role == BARS_ROLE}
    assert {i.name: i.sha256 for i in manifest.inputs} == clean_bars
    assert [o.rows for o in manifest.outputs] == [len(f) for f in built.labels.values()]


def test_definition_file_matches_the_run(built: LabelBuild, tmp_path: Path) -> None:
    definition = built.definition
    assert definition.excluded_counts == built.manifest.excluded
    assert definition.class_distribution == {"all": built.stats.class_counts}
    assert definition.signal_barrier_used is False


# ------------------------------------------------------------------ детерминизм


def test_two_runs_give_identical_parquet_hashes_and_untouched_manifest(
    built: LabelBuild, clean_root: Path, tmp_path: Path
) -> None:
    again = _labels(clean_root, tmp_path)
    assert shas(again) == shas(built)
    assert again.manifest.excluded == built.manifest.excluded
    assert again.manifest_written is True
    rerun = build_direction_dataset(
        clean_root / "v1",
        out_root=tmp_path / "labels",
        manifest_out=tmp_path / "labels.json",
        definition_out=tmp_path / "definition.json",
        config=CFG,
        clean_manifest=clean_root / "clean-v1.json",
        created_at=STAMP + dt.timedelta(days=1),
        code_version="other",
    )
    assert shas(rerun) == shas(built)
    assert rerun.manifest_written is False
    assert rerun.definition_written is False
    for path, digest in shas(rerun).items():
        assert sha256_file(rerun.out_dir / path) == digest


def test_parameter_change_changes_labels_and_replaces_the_directory(
    clean_root: Path, tmp_path: Path
) -> None:
    first = _labels(clean_root, tmp_path)
    other = _labels(clean_root, tmp_path, CFG.model_copy(update={"horizon": 5}))
    assert shas(other) != shas(first)
    assert sorted(p.name for p in other.out_dir.iterdir()) == sorted(shas(other))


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
def test_signal_barrier_poison_labels_are_bit_identical(
    mode: str,
    built: LabelBuild,
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
) -> None:
    poisoned_clean = _clean(_poisoned_raw(tmp_path_factory, mode), tmp_path_factory, f"c-{mode}")
    poisoned = _labels(poisoned_clean, tmp_path)
    assert shas(poisoned) == shas(built)  # parquet с метками совпадает побайтово
    assert poisoned.manifest.excluded == built.manifest.excluded
    assert poisoned.stats == built.stats
    for symbol, frame in built.labels.items():
        pd.testing.assert_frame_equal(poisoned.labels[symbol], frame)
    assert poisoned.manifest.inputs == built.manifest.inputs  # даже clean-v1 побитово тот же


# ------------------------------------------------------------------ безопасность


def test_missing_inputs_are_errors(clean_root: Path, tmp_path: Path) -> None:
    common: dict[str, Any] = {
        "out_root": tmp_path / "labels",
        "manifest_out": tmp_path / "m.json",
        "definition_out": tmp_path / "d.json",
        "config": CFG,
    }
    with pytest.raises(DataValidationError, match="clean directory not found"):
        build_direction_dataset(tmp_path / "nope", **common)
    with pytest.raises(DataValidationError, match="clean manifest not found"):
        build_direction_dataset(clean_root / "v1", clean_manifest=tmp_path / "nope.json", **common)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DataValidationError, match="no clean symbols"):
        build_direction_dataset(empty, **common)


def test_a_changed_clean_file_is_detected_by_the_manifest(clean_root: Path, tmp_path: Path) -> None:
    copy = tmp_path / "clean"
    (copy / "v1" / "_meta").mkdir(parents=True)
    for path in (clean_root / "v1").rglob("*.parquet"):
        target = copy / "v1" / path.relative_to(clean_root / "v1")
        target.write_bytes(path.read_bytes())
    (copy / "clean-v1.json").write_bytes((clean_root / "clean-v1.json").read_bytes())
    victim = copy / "v1" / "BTCUSDT.parquet"
    victim.write_bytes(victim.read_bytes() + b"x")
    with pytest.raises(DataValidationError, match="differs from its manifest"):
        _labels(copy, tmp_path)


def test_foreign_files_in_the_label_directory_are_not_replaced(
    clean_root: Path, tmp_path: Path
) -> None:
    target = labels_dir(tmp_path / "labels", CFG)
    target.mkdir(parents=True)
    (target / "notes.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(DataValidationError, match="refusing to replace"):
        _labels(clean_root, tmp_path)
    assert (target / "notes.txt").read_text(encoding="utf-8") == "keep"
    assert not [
        p for p in (tmp_path / "labels" / "direction_state" / "1m").iterdir() if p != target
    ]


def test_failed_swap_restores_the_previous_label_directory(
    clean_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _labels(clean_root, tmp_path)
    before = shas(first)
    real_replace = Path.replace

    def failing(self: Path, target: Any) -> Path:
        if self.name.startswith(f".{first.out_dir.name}."):
            raise OSError("disk full")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", failing)
    with pytest.raises(OSError, match="disk full"):
        _labels(clean_root, tmp_path, CFG)
    monkeypatch.undo()
    assert {p.name: sha256_file(p) for p in first.out_dir.glob("*.parquet")} == before
    assert not list(first.out_dir.parent.glob(".*"))  # staging и backup удалены
