"""Очистка clean-v1: политики, учёт строк, подмножество raw, детерминизм, poison-тесты, IO."""

from __future__ import annotations

import csv
import datetime as dt
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import ms_trend.data.clean as module
from ms_trend.core.bars import validate_market_bars
from ms_trend.core.errors import DataValidationError, LeakageError
from ms_trend.core.types import MARKET_BARS_COLUMNS, RAW_COLUMNS
from ms_trend.data.audit import AuditConfig, run_audit
from ms_trend.data.clean import (
    EXCLUDED_PATH,
    EXTRA_COLUMNS,
    CleanConfig,
    CriticalSchemaError,
    ExclusionReason,
    build_clean,
    clean_bars,
    normalize_symbol,
    read_clean,
    symbol_filename,
)
from ms_trend.data.dataset_manifest import (
    RawDataChangedError,
    build_manifest,
    write_manifest,
)
from ms_trend.data.derived_manifest import read_derived_manifest, sha256_file
from ms_trend.data.raw import load_raw

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
DEFECTS = ROOT / "fixtures" / "raw" / "defects.json"
HEADER = ",".join(RAW_COLUMNS)
T0 = 1_767_225_600_000
MIN = 60_000
STAMP = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)
FIXED: dict[str, Any] = {"created_at": STAMP, "code_version": "test"}
R = ExclusionReason


# ------------------------------------------------------------------ хелперы


def line(  # noqa: PLR0913
    i: int,
    symbol: str = "AAA",
    *,
    rd: float | str | None = None,
    base: float | None = None,
    high: float | str | None = None,
    low: float | str | None = None,
    open_: float | str | None = None,
    close: float | str | None = None,
    volume: float | str | None = None,
    sb: int | str = 0,
    offset: int = 0,
) -> str:
    """CSV-строка для минуты ``i``; по умолчанию значения уникальны для каждой минуты."""
    b = 100.0 + i * 0.01 if base is None else base
    values = [
        i * 0.001 if rd is None else rd,
        b if open_ is None else open_,
        b + 0.1 if high is None else high,
        b - 0.1 if low is None else low,
        b + 0.005 if close is None else close,
        1.0 + i if volume is None else volume,
    ]
    return ",".join([str(T0 + i * MIN + offset), symbol, *map(str, values), str(sb)])


def make_raw(
    tmp_path: Path, lines: list[str], *, header: str = HEADER, name: str = "a.csv"
) -> Path:
    directory = tmp_path / "raw"
    directory.mkdir(exist_ok=True)
    (directory / name).write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    return directory


def clean_of(
    tmp_path: Path, lines: list[str], *, config: CleanConfig | None = None
) -> module.CleanedData:
    return clean_bars(load_raw(make_raw(tmp_path, lines)).frame, config)


def flagged(cleaned: module.CleanedData, symbol: str, column: str) -> list[int]:
    bars = cleaned.bars[symbol]
    stamps = bars.loc[bars[column], "timestamp"]
    return [(int(t.value) // 1_000_000 - T0) // MIN for t in stamps]


def kept_minutes(cleaned: module.CleanedData, symbol: str) -> list[int]:
    stamps = cleaned.bars[symbol]["timestamp"]
    return [(int(t.value) // 1_000_000 - T0) // MIN for t in stamps]


def reasons(cleaned: module.CleanedData) -> list[str]:
    return [str(r) for r in cleaned.excluded["reason"]]


@pytest.fixture(scope="module")
def sample_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("sample") / "raw"
    directory.mkdir()
    (directory / "sample_minutes.csv").write_bytes(SAMPLE.read_bytes())
    return directory


@pytest.fixture(scope="module")
def sample_build(sample_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> module.CleanBuild:
    out = tmp_path_factory.mktemp("clean")
    return build_clean(sample_dir, out_dir=out / "v1", manifest_out=out / "clean-v1.json", **FIXED)


def sha_map(build: module.CleanBuild) -> dict[str, str]:
    return {o.path: o.sha256 for o in build.manifest.outputs}


# ------------------------------------------------------------------ фикстуры и каталог дефектов


def test_exclusions_match_defect_catalog(sample_build: module.CleanBuild) -> None:
    defects = json.loads(DEFECTS.read_text(encoding="utf-8"))["defects"]
    expected: dict[tuple[str, str], int] = {}

    def add(symbol: str, reason: ExclusionReason, n: int = 1) -> None:
        expected[(symbol, reason.value)] = expected.get((symbol, reason.value), 0) + n

    subtype = {
        "non_positive_price": R.OHLC_NON_POSITIVE_PRICE,
        "high_below_max_oc": R.OHLC_HIGH_BELOW_MAX_OC,
        "low_above_min_oc": R.OHLC_LOW_ABOVE_MIN_OC,
    }
    for d in defects:
        kind, symbol = d["kind"], d["symbol"]
        if kind == "misaligned_timestamp":
            add(symbol, R.MISALIGNED_TIMESTAMP)
        elif kind == "full_duplicate":
            add(symbol, R.FULL_DUPLICATE_EXTRA)
        elif kind == "conflicting_duplicate":
            add(symbol, R.CONFLICTING_DUPLICATE, 2)
        elif kind == "ohlc_violation":
            add(symbol, subtype[d["details"]["subtype"]])
    actual = {
        (name, reason): n
        for name, stats in sample_build.cleaned.stats.items()
        for reason, n in stats.excluded.items()
    }
    assert actual == expected


def test_catalog_stale_runs_flagged_and_gaps_split_segments(
    sample_build: module.CleanBuild,
) -> None:
    defects = json.loads(DEFECTS.read_text(encoding="utf-8"))["defects"]
    for name, bars in sample_build.cleaned.bars.items():
        stale = [
            d["details"]["length"]
            for d in defects
            if d["kind"] == "stale_run" and d["symbol"] == name
        ]
        stats = sample_build.cleaned.stats[name]
        assert stats.stale_runs == len(stale)
        assert stats.stale_rows == sum(stale)
        assert int(bars["stale_run"].sum()) == sum(stale)
        gaps = [d for d in defects if d["kind"] == "gap" and d["symbol"] == name]
        steps = np.diff(bars["timestamp"].astype("int64").to_numpy())
        assert stats.segments == 1 + int((steps != MIN).sum())
        assert stats.segments >= len(gaps) + 1
        assert bars["segment_id"].tolist() == sorted(bars["segment_id"].tolist())
        assert stats.zero_volume_rows == 1  # нулевой объём остаётся, не исключается
        assert stats.outlier_rows == 0


def test_every_raw_row_is_kept_or_has_one_reason(sample_build: module.CleanBuild) -> None:
    cleaned = sample_build.cleaned
    raw = load_raw([SAMPLE]).frame
    assert cleaned.raw_rows == len(raw)
    kept = sum(len(b) for b in cleaned.bars.values())
    assert kept + len(cleaned.excluded) == len(raw)
    assert cleaned.excluded["row"].is_unique
    assert set(reasons(cleaned)) <= {r.value for r in ExclusionReason}
    for stats in cleaned.stats.values():
        assert stats.raw_rows == stats.kept_rows + sum(stats.excluded.values())
    assert sample_build.manifest.excluded == dict(sorted(sample_build.manifest.excluded.items()))
    assert sum(sample_build.manifest.excluded.values()) == len(cleaned.excluded)


def test_clean_rows_are_raw_rows_never_invented(sample_build: module.CleanBuild) -> None:
    raw = load_raw([SAMPLE]).frame
    for name, bars in sample_build.cleaned.bars.items():
        raw_part = raw[raw["symbol"] == name]
        assert set(bars["timestamp"]) <= set(raw_part["timestamp"])
        merged = bars.merge(
            raw_part.drop_duplicates(subset=["timestamp", *MARKET_BARS_COLUMNS[2:]]),
            on=["timestamp", *MARKET_BARS_COLUMNS[1:]],
            how="left",
            indicator=True,
        )
        assert (merged["_merge"] == "both").all()  # каждая сохранённая строка в точности есть в raw


def test_excluded_table_points_at_raw_lines(sample_build: module.CleanBuild) -> None:
    path = sample_build.out_dir / EXCLUDED_PATH
    table = pd.read_parquet(path)
    assert list(table.columns) == ["row", "file", "file_row", "symbol", "timestamp", "reason"]
    with SAMPLE.open(encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.reader(handle))[1:]
    for rec in table.to_dict("records"):
        raw = raw_rows[int(rec["file_row"])]
        assert rec["file"] == "sample_minutes.csv"
        assert rec["row"] == rec["file_row"]  # один файл
        assert raw[1] == rec["symbol"]
        if pd.notna(rec["timestamp"]):
            assert int(raw[0]) == round(rec["timestamp"].timestamp() * 1000)


def test_output_schema_and_validator(sample_build: module.CleanBuild) -> None:
    frames = read_clean(sample_build.out_dir)
    assert sorted(frames) == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    for frame in frames.values():
        assert list(frame.columns) == [*MARKET_BARS_COLUMNS, *EXTRA_COLUMNS]
        assert "signal_barrier" not in frame.columns
        validate_market_bars(frame, allow_extra=EXTRA_COLUMNS)
        assert frame["segment_id"].dtype == np.int32
        assert frame["stale_run"].dtype == bool
        assert frame["outlier"].dtype == bool
    leaky = next(iter(frames.values())).assign(signal_barrier=0)
    with pytest.raises(LeakageError):
        validate_market_bars(leaky, allow_extra=EXTRA_COLUMNS)


def test_manifest_contents(sample_build: module.CleanBuild) -> None:
    manifest = sample_build.manifest
    assert (manifest.name, manifest.version, manifest.code_version) == ("clean", "v1", "test")
    assert manifest.created_at == "2026-12-08T12:00:00.000Z"
    assert [i.name for i in manifest.inputs] == ["sample_minutes.csv"]
    assert manifest.params["stale_min_run"] == 10
    assert manifest.params["outlier_k"] == 10.0
    assert manifest.params["symbol_policy"] == "strip+upper"
    roles = {o.path: o.role for o in manifest.outputs}
    assert roles[EXCLUDED_PATH] == "excluded"
    assert sum(r == "bars" for r in roles.values()) == 3
    assert manifest.details["raw_rows"] == 20777
    assert manifest.details["kept_rows"] == sum(
        o.rows for o in manifest.outputs if o.role == "bars"
    )
    assert manifest.details["dataset_manifest_verified"] is False
    on_disk = read_derived_manifest(sample_build.manifest_path)
    assert on_disk == manifest


# ------------------------------------------------------------------ детерминизм и poison-тесты


def test_rerun_gives_same_output_sha_and_leaves_manifest(
    sample_dir: Path, sample_build: module.CleanBuild, tmp_path: Path
) -> None:
    again = build_clean(
        sample_dir,
        out_dir=sample_build.out_dir,
        manifest_out=sample_build.manifest_path,
        created_at=STAMP + dt.timedelta(days=1),
        code_version="other",
    )
    assert sha_map(again) == sha_map(sample_build)
    assert again.manifest_written is False
    assert (
        read_derived_manifest(sample_build.manifest_path).created_at == "2026-12-08T12:00:00.000Z"
    )
    elsewhere = build_clean(
        sample_dir, out_dir=tmp_path / "x" / "v1", manifest_out=tmp_path / "x.json", **FIXED
    )
    assert sha_map(elsewhere) == sha_map(sample_build)


def _poisoned(tmp_path: Path, mode: str) -> Path:
    directory = tmp_path / f"raw-{mode}"
    directory.mkdir()
    with SAMPLE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    column = header.index("signal_barrier")
    rng = random.Random(7)  # noqa: S311
    values = [r[column] for r in body]
    if mode == "shuffle":
        rng.shuffle(values)
    elif mode == "noise":
        values = [str(rng.random()) for _ in values]
    elif mode == "garbage":
        values = ["x" if rng.random() < 0.5 else "" for _ in values]
    elif mode == "flip":
        values = ["0" if v == "1" else "1" for v in values]
    if mode == "absent":
        header = [h for h in header if h != "signal_barrier"]
        body = [r[:column] + r[column + 1 :] for r in body]
    else:
        for r, v in zip(body, values, strict=True):
            r[column] = v
    with (directory / "sample_minutes.csv").open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows([header, *body])
    return directory


@pytest.mark.parametrize("mode", ["shuffle", "noise", "garbage", "flip", "absent"])
def test_signal_barrier_poison(mode: str, sample_build: module.CleanBuild, tmp_path: Path) -> None:
    directory = _poisoned(tmp_path, mode)
    poisoned = build_clean(
        directory,
        out_dir=tmp_path / "out",
        manifest_out=tmp_path / "m.json",
        allow_schema_diff=True,
        **FIXED,
    )
    assert sha_map(poisoned) == sha_map(sample_build)  # побайтово тот же parquet с excluded
    assert poisoned.manifest.excluded == sample_build.manifest.excluded
    assert poisoned.manifest.details["symbols"] == sample_build.manifest.details["symbols"]
    assert poisoned.manifest.inputs != sample_build.manifest.inputs  # отличаются только inputs
    original = sample_build.cleaned
    for name, bars in poisoned.cleaned.bars.items():
        pd.testing.assert_frame_equal(bars, original.bars[name])
    pd.testing.assert_frame_equal(poisoned.cleaned.excluded, original.excluded)


def test_clean_bars_reads_only_market_bars_columns(tmp_path: Path) -> None:
    frame = load_raw(make_raw(tmp_path, [line(i) for i in range(5)])).frame
    base = clean_bars(frame)
    extra = frame.assign(signal_barrier=[9.0, np.nan, 1.0, 2.0, 3.0], rating=1, other="x")
    again = clean_bars(extra)
    pd.testing.assert_frame_equal(again.bars["AAA"], base.bars["AAA"])
    assert "signal_barrier" not in again.bars["AAA"].columns
    assert "rating" not in again.bars["AAA"].columns


# ------------------------------------------------------------------ политики исключений


def test_empty_symbol_missing_and_misaligned_timestamps(tmp_path: Path) -> None:
    lines = [
        line(0),
        line(1, symbol="  "),
        line(2, symbol=""),
        line(3, offset=1),
        line(4, offset=59_999),
        line(5),
    ]
    lines.append(",AAA,1,1,1,1,1,1,0")  # пустой timestamp -> NaT
    cleaned = clean_of(tmp_path, lines)
    assert reasons(cleaned) == [
        R.EMPTY_SYMBOL.value,
        R.EMPTY_SYMBOL.value,
        R.MISALIGNED_TIMESTAMP.value,
        R.MISALIGNED_TIMESTAMP.value,
        R.MISSING_TIMESTAMP.value,
    ]
    assert cleaned.empty_symbol_rows == 2
    assert kept_minutes(cleaned, "AAA") == [0, 5]
    assert cleaned.stats["AAA"].raw_rows == 5  # строки без символа не относятся к символу
    assert cleaned.excluded["row"].tolist() == [1, 2, 3, 4, 6]
    assert pd.isna(cleaned.excluded["timestamp"].iloc[-1])


def test_empty_symbol_wins_over_other_defects(tmp_path: Path) -> None:
    cleaned = clean_of(tmp_path, [line(0, symbol="", offset=5), line(1)])
    assert reasons(cleaned) == [R.EMPTY_SYMBOL.value]


def test_symbol_normalisation_merges_variants_and_records_map(tmp_path: Path) -> None:
    lines = [line(0, "btc"), line(1, "BTC "), line(2, " Btc"), line(3, "BTC"), line(3, "btc")]
    cleaned = clean_of(tmp_path, lines)
    assert list(cleaned.bars) == ["BTC"]
    assert kept_minutes(cleaned, "BTC") == [0, 1, 2, 3]
    assert reasons(cleaned) == [R.FULL_DUPLICATE_EXTRA.value]  # дубль между вариантами имени
    assert cleaned.symbol_map == {" Btc": "BTC", "BTC ": "BTC", "btc": "BTC"}


def test_full_duplicates_keep_first_copy(tmp_path: Path) -> None:
    lines = [line(0), line(1, sb=0), line(1, sb=1), line(1, sb=7), line(2)]
    cleaned = clean_of(tmp_path, lines)
    assert reasons(cleaned) == [R.FULL_DUPLICATE_EXTRA.value] * 2
    assert cleaned.excluded["row"].tolist() == [2, 3]  # первая копия (строка 1) остаётся
    assert kept_minutes(cleaned, "AAA") == [0, 1, 2]


def test_conflicting_duplicates_drop_all_copies_and_split_segment(tmp_path: Path) -> None:
    lines = [line(0), line(1), line(2), line(2, close=105.0), line(2, close=106.0), line(3)]
    cleaned = clean_of(tmp_path, lines)
    assert reasons(cleaned) == [R.CONFLICTING_DUPLICATE.value] * 3
    assert kept_minutes(cleaned, "AAA") == [0, 1, 3]
    assert cleaned.bars["AAA"]["segment_id"].tolist() == [0, 0, 1]


def test_conflict_judged_on_values_not_on_raw_only_column(tmp_path: Path) -> None:
    same_values = [line(1, sb=0), line(1, sb=1)]
    cleaned = clean_of(tmp_path, [line(0), *same_values])
    assert reasons(cleaned) == [R.FULL_DUPLICATE_EXTRA.value]
    differ = clean_of(tmp_path, [line(0), line(1, volume=3.0), line(1, volume=4.0)])
    assert reasons(differ) == [R.CONFLICTING_DUPLICATE.value] * 2


def test_duplicates_with_nan_compare_equal(tmp_path: Path) -> None:
    cleaned = clean_of(tmp_path, [line(0), line(1, rd="nan"), line(1, rd="nan")])
    assert reasons(cleaned) == [R.NON_FINITE_RD_VALUE.value, R.FULL_DUPLICATE_EXTRA.value]


def test_non_finite_values(tmp_path: Path) -> None:
    lines = [
        line(0),
        line(1, rd="nan"),
        line(2, rd="inf"),
        line(3, close="nan"),
        line(4, volume="inf"),
        line(5, open_="-inf"),
        line(6, rd="nan", close="nan"),
        line(7, rd=""),
        line(8),
    ]
    cleaned = clean_of(tmp_path, lines)
    assert reasons(cleaned) == [
        R.NON_FINITE_RD_VALUE.value,
        R.NON_FINITE_RD_VALUE.value,
        R.NON_FINITE_OHLCV.value,
        R.NON_FINITE_OHLCV.value,
        R.NON_FINITE_OHLCV.value,
        R.NON_FINITE_OHLCV.value,  # цена приоритетнее rd_value
        R.NON_FINITE_RD_VALUE.value,
    ]
    assert kept_minutes(cleaned, "AAA") == [0, 8]


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"open_": 0.0}, R.OHLC_NON_POSITIVE_PRICE),
        ({"low": -1.0}, R.OHLC_NON_POSITIVE_PRICE),
        ({"base": 100.0, "high": 100.0, "close": 100.5}, R.OHLC_HIGH_BELOW_MAX_OC),
        ({"base": 100.0, "low": 100.2}, R.OHLC_LOW_ABOVE_MIN_OC),
        ({"volume": -0.5}, R.NEGATIVE_VOLUME),
        ({"high": 99.0, "low": 99.5, "base": 99.7}, R.OHLC_HIGH_BELOW_MAX_OC),
    ],
)
def test_ohlc_violations(tmp_path: Path, kwargs: dict[str, Any], reason: ExclusionReason) -> None:
    cleaned = clean_of(tmp_path, [line(0), line(1, **kwargs), line(2)])
    assert reasons(cleaned) == [reason.value]
    assert kept_minutes(cleaned, "AAA") == [0, 2]


def test_zero_volume_is_kept(tmp_path: Path) -> None:
    cleaned = clean_of(tmp_path, [line(0), line(1, volume=0.0)])
    assert reasons(cleaned) == []
    assert cleaned.stats["AAA"].zero_volume_rows == 1


def test_identical_ohlc_violating_duplicates_get_two_reasons(tmp_path: Path) -> None:
    cleaned = clean_of(tmp_path, [line(0), line(1, open_=0.0), line(1, open_=0.0)])
    assert reasons(cleaned) == [R.OHLC_NON_POSITIVE_PRICE.value, R.FULL_DUPLICATE_EXTRA.value]


def test_conflict_beats_ohlc_reason(tmp_path: Path) -> None:
    cleaned = clean_of(tmp_path, [line(0), line(1, open_=0.0), line(1)])
    assert reasons(cleaned) == [R.CONFLICTING_DUPLICATE.value] * 2


def test_unsorted_input_is_sorted_and_input_untouched(tmp_path: Path) -> None:
    lines = [line(3, "ZZZ"), line(1, "AAA"), line(2, "AAA"), line(0, "ZZZ"), line(0, "AAA")]
    frame = load_raw(make_raw(tmp_path, lines)).frame
    snapshot = frame.copy(deep=True)
    cleaned = clean_bars(frame)
    pd.testing.assert_frame_equal(frame, snapshot)
    assert list(cleaned.bars) == ["AAA", "ZZZ"]
    assert kept_minutes(cleaned, "AAA") == [0, 1, 2]
    assert kept_minutes(cleaned, "ZZZ") == [0, 3]
    assert cleaned.bars["ZZZ"]["segment_id"].tolist() == [0, 1]


# ------------------------------------------------------------------ сегменты и флаги


def test_segments_restart_per_symbol_and_split_on_gaps(tmp_path: Path) -> None:
    lines = [line(i, "AAA") for i in (0, 1, 2, 10, 11, 30)]
    lines += [line(i, "BBB") for i in (5, 6, 7)]
    cleaned = clean_of(tmp_path, lines)
    assert cleaned.bars["AAA"]["segment_id"].tolist() == [0, 0, 0, 1, 1, 2]
    assert cleaned.bars["BBB"]["segment_id"].tolist() == [0, 0, 0]
    assert cleaned.stats["AAA"].segments == 3
    assert cleaned.stats["BBB"].segments == 1


@pytest.mark.parametrize(("length", "is_stale"), [(9, False), (10, True), (11, True)])
def test_stale_run_threshold(tmp_path: Path, length: int, is_stale: bool) -> None:
    lines = [line(0), line(1)]
    lines += [line(2 + k, base=50.0, rd=0.5, volume=1.0) for k in range(length)]
    lines += [line(2 + length), line(3 + length)]
    cleaned = clean_of(tmp_path, lines)
    expected = list(range(2, 2 + length)) if is_stale else []
    assert flagged(cleaned, "AAA", "stale_run") == expected
    assert cleaned.stats["AAA"].stale_runs == int(is_stale)


def test_stale_run_requires_all_value_columns_identical(tmp_path: Path) -> None:
    same_ohlcv = [line(i, base=50.0, volume=1.0, rd=i * 0.001) for i in range(12)]
    assert flagged(clean_of(tmp_path, same_ohlcv), "AAA", "stale_run") == []
    same_all = [line(i, base=50.0, volume=1.0, rd=0.5) for i in range(12)]
    assert flagged(clean_of(tmp_path, same_all), "AAA", "stale_run") == list(range(12))


def test_gap_breaks_a_stale_run(tmp_path: Path) -> None:
    lines = [line(i, base=50.0, rd=0.5, volume=1.0) for i in (*range(0, 6), *range(7, 13))]
    cleaned = clean_of(tmp_path, lines)
    assert flagged(cleaned, "AAA", "stale_run") == []  # 6 + 6 минут, 10 подряд нет
    assert cleaned.bars["AAA"]["segment_id"].tolist() == [0] * 6 + [1] * 6


def test_stale_run_does_not_cross_symbols(tmp_path: Path) -> None:
    lines = [line(i, "AAA", base=50.0, rd=0.5, volume=1.0) for i in range(6)]
    lines += [line(i, "BBB", base=50.0, rd=0.5, volume=1.0) for i in range(6, 12)]
    cleaned = clean_of(tmp_path, lines)
    assert flagged(cleaned, "AAA", "stale_run") == []
    assert flagged(cleaned, "BBB", "stale_run") == []


def test_stale_min_run_is_configurable(tmp_path: Path) -> None:
    lines = [line(i, base=50.0, rd=0.5, volume=1.0) for i in range(4)] + [line(4), line(5)]
    cleaned = clean_of(tmp_path, lines, config=CleanConfig(stale_min_run=3))
    assert flagged(cleaned, "AAA", "stale_run") == [0, 1, 2, 3]


def _walk(n: int, jump_at: int | None = None, jump: float = 0.5) -> list[str]:
    rng = random.Random(3)  # noqa: S311
    price, rows = 100.0, []
    for i in range(n):
        price *= 1 + rng.uniform(-0.0004, 0.0004)
        if i == jump_at:
            price *= 1 + jump
        rows.append(line(i, base=price))
    return rows


def test_outlier_flag_marks_the_row_ending_the_jump(tmp_path: Path) -> None:
    cleaned = clean_of(tmp_path, _walk(200, jump_at=100))
    assert flagged(cleaned, "AAA", "outlier") == [100]
    assert cleaned.stats["AAA"].outlier_rows == 1


def test_outlier_flag_matches_audit_and_respects_k(tmp_path: Path) -> None:
    directory = make_raw(tmp_path, _walk(300, jump_at=150, jump=0.02))
    audit = run_audit(directory, **FIXED)
    cleaned = clean_bars(load_raw(directory).frame)
    expected = [(item.timestamp_ms - T0) // MIN for item in audit.symbols["AAA"].outliers.items]
    assert expected == [150]
    assert flagged(cleaned, "AAA", "outlier") == expected
    strict = clean_bars(load_raw(directory).frame, CleanConfig(outlier_k=1.0))
    assert len(flagged(strict, "AAA", "outlier")) > 1


def test_outlier_returns_do_not_span_gaps(tmp_path: Path) -> None:
    rows = _walk(200, jump_at=101)
    del rows[100]  # скачок теперь через гэп, не 1-минутная доходность
    cleaned = clean_of(tmp_path, rows)
    assert flagged(cleaned, "AAA", "outlier") == []
    assert cleaned.stats["AAA"].segments == 2


def test_stale_and_outlier_agree_with_audit_on_samples(
    sample_dir: Path, sample_build: module.CleanBuild
) -> None:
    audit = run_audit(sample_dir, config=AuditConfig(), **FIXED)
    for name, bars in sample_build.cleaned.bars.items():
        runs = audit.symbols[name].stale_runs
        assert int(bars["stale_run"].sum()) == runs.rows_in_runs
        stamps = bars.loc[bars["stale_run"], "timestamp"]
        starts = {int(t.value) // 1_000_000 for t in stamps}
        assert {i.timestamp_ms for i in runs.items} <= starts


def test_config_defaults_follow_audit_and_validate() -> None:
    assert CleanConfig().stale_min_run == AuditConfig().stale_min_run
    assert CleanConfig().outlier_k == AuditConfig().outlier_k
    with pytest.raises(ValidationError):
        CleanConfig(stale_min_run=2)
    with pytest.raises(ValidationError):
        CleanConfig(outlier_k=0)


def test_clean_bars_rejects_bad_frames() -> None:
    with pytest.raises(DataValidationError, match="lacks required column"):
        clean_bars(pd.DataFrame({"timestamp": [1]}))
    bad = pd.DataFrame({c: [1.0] for c in MARKET_BARS_COLUMNS})
    bad["symbol"] = "A"
    with pytest.raises(DataValidationError, match="tz-aware datetime"):
        clean_bars(bad)


def test_all_rows_excluded_gives_empty_result(tmp_path: Path) -> None:
    cleaned = clean_of(tmp_path, [line(0, offset=1), line(1, symbol="")])
    assert cleaned.bars == {}
    assert cleaned.stats == {}
    assert len(cleaned.excluded) == 2


def test_all_nat_timestamps(tmp_path: Path) -> None:
    lines = [",AAA,1,1,1,1,1,1,0", ",AAA,1,1,1,1,1,1,0"]
    cleaned = clean_of(tmp_path, lines)
    assert reasons(cleaned) == [R.MISSING_TIMESTAMP.value] * 2


# ------------------------------------------------------------------ build_clean


def test_build_refuses_empty_result(tmp_path: Path) -> None:
    directory = make_raw(tmp_path, [line(0, offset=1)])
    with pytest.raises(DataValidationError, match="no usable rows"):
        build_clean(directory, out_dir=tmp_path / "o", manifest_out=tmp_path / "m.json")
    assert not (tmp_path / "o").exists()


def test_build_refuses_critical_schema_unless_allowed(tmp_path: Path) -> None:
    header = HEADER.replace("close,", "")
    lines = [",".join(line(i).split(",")[:6] + line(i).split(",")[7:]) for i in range(3)]
    directory = make_raw(tmp_path, lines, header=header)
    with pytest.raises(CriticalSchemaError) as info:
        build_clean(directory, out_dir=tmp_path / "o", manifest_out=tmp_path / "m.json")
    assert any("close" in m for m in info.value.messages)
    with pytest.raises(DataValidationError, match="lacks required column"):
        build_clean(
            directory,
            out_dir=tmp_path / "o",
            manifest_out=tmp_path / "m.json",
            allow_schema_diff=True,
        )


def test_build_never_writes_into_raw(tmp_path: Path) -> None:
    directory = make_raw(tmp_path, [line(i) for i in range(3)])
    with pytest.raises(DataValidationError, match="raw data directory"):
        build_clean(directory, out_dir=directory / "clean", manifest_out=tmp_path / "m.json")
    with pytest.raises(DataValidationError, match="raw data directory"):
        build_clean(directory, out_dir=tmp_path / "o", manifest_out=directory / "m.json")
    assert sorted(p.name for p in directory.iterdir()) == ["a.csv"]


def test_build_verifies_dataset_manifest(tmp_path: Path) -> None:
    directory = make_raw(tmp_path, [line(i) for i in range(12)])
    manifest = tmp_path / "dataset.json"
    write_manifest(build_manifest(directory, **FIXED), manifest, raw_dir=directory)
    built = build_clean(
        directory,
        out_dir=tmp_path / "o",
        manifest_out=tmp_path / "m.json",
        dataset_manifest=manifest,
    )
    assert built.manifest.details["dataset_manifest_verified"] is True
    with (directory / "a.csv").open("a", encoding="utf-8") as handle:
        handle.write(line(99) + "\n")
    with pytest.raises(RawDataChangedError):
        build_clean(
            directory,
            out_dir=tmp_path / "o2",
            manifest_out=tmp_path / "m2.json",
            dataset_manifest=manifest,
        )
    with pytest.raises(DataValidationError, match="dataset manifest not found"):
        build_clean(
            directory,
            out_dir=tmp_path / "o3",
            manifest_out=tmp_path / "m3.json",
            dataset_manifest=tmp_path / "missing.json",
        )


def test_build_detects_raw_change_while_cleaning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = make_raw(tmp_path, [line(i) for i in range(3)])
    real = load_raw

    def changing(paths: Any) -> Any:
        result = real(paths)
        with (directory / "a.csv").open("a", encoding="utf-8") as handle:
            handle.write(line(50) + "\n")
        return result

    monkeypatch.setattr(module, "load_raw", changing)
    with pytest.raises(DataValidationError, match="changed while cleaning"):
        build_clean(directory, out_dir=tmp_path / "o", manifest_out=tmp_path / "m.json")


def test_rebuild_removes_files_of_vanished_symbols(tmp_path: Path) -> None:
    out, manifest = tmp_path / "o", tmp_path / "m.json"
    directory = make_raw(tmp_path, [line(i, "AAA") for i in range(3)] + [line(0, "BBB")])
    build_clean(directory, out_dir=out, manifest_out=manifest)
    assert sorted(p.name for p in out.glob("*.parquet")) == ["AAA.parquet", "BBB.parquet"]
    (directory / "a.csv").write_text(HEADER + "\n" + line(0, "AAA") + "\n", encoding="utf-8")
    build_clean(directory, out_dir=out, manifest_out=manifest)
    assert sorted(p.name for p in out.glob("*.parquet")) == ["AAA.parquet"]
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


def test_build_refuses_to_replace_a_foreign_directory(tmp_path: Path) -> None:
    out = tmp_path / "precious"
    out.mkdir()
    (out / "notes.txt").write_text("keep me", encoding="utf-8")
    directory = make_raw(tmp_path, [line(i) for i in range(3)])
    with pytest.raises(DataValidationError, match="not a clean dataset"):
        build_clean(directory, out_dir=out, manifest_out=tmp_path / "m.json")
    assert (out / "notes.txt").read_text(encoding="utf-8") == "keep me"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


def test_failed_build_keeps_previous_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, manifest = tmp_path / "o", tmp_path / "m.json"
    directory = make_raw(tmp_path, [line(i) for i in range(3)])
    first = build_clean(directory, out_dir=out, manifest_out=manifest)

    def boom(frame: pd.DataFrame, path: Path) -> None:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(module, "_write_parquet", boom)
    with pytest.raises(OSError, match="disk full"):
        build_clean(directory, out_dir=out, manifest_out=manifest)
    assert sha_map(first) == {o.path: sha256_file(out / o.path) for o in first.manifest.outputs}
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


# ------------------------------------------------------------------ read_clean и имена файлов


def test_read_clean_verifies_manifest(sample_build: module.CleanBuild, tmp_path: Path) -> None:
    frames = read_clean(
        sample_build.out_dir, manifest=sample_build.manifest_path, symbols=["btcusdt ", "SOLUSDT"]
    )
    assert sorted(frames) == ["BTCUSDT", "SOLUSDT"]
    copy = tmp_path / "copy"
    copy.mkdir()
    for path in sample_build.out_dir.rglob("*.parquet"):
        target = copy / path.relative_to(sample_build.out_dir)
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(path.read_bytes())
    assert sorted(read_clean(copy)) == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    (copy / "BTCUSDT.parquet").write_bytes(b"tampered")
    with pytest.raises(DataValidationError, match=r"changed: BTCUSDT\.parquet"):
        read_clean(copy, manifest=sample_build.manifest_path)


@pytest.mark.parametrize(
    ("symbol", "name"),
    [
        ("BTCUSDT", "BTCUSDT.parquet"),
        ("BTC/USDT", "BTC%2FUSDT.parquet"),
        ("..", "%2E%2E.parquet"),
        (".", "%2E.parquet"),
        ("A B", "A%20B.parquet"),
        ("A.B", "A.B.parquet"),
    ],
)
def test_symbol_filename(symbol: str, name: str) -> None:
    assert symbol_filename(symbol) == name


@pytest.mark.parametrize("symbol", ["1000PEPE", "0G", "ASTR", "1INCH"])
def test_normalize_symbol_never_strips_numeric_prefixes(symbol: str) -> None:
    assert normalize_symbol(symbol) == symbol
    assert normalize_symbol(f" {symbol.lower()} ") == symbol
