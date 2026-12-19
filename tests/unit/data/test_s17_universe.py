"""S1.7: train-only universe, split configs, CLI ``data universe``."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.core.config import ServiceSettings, SplitConfig, load_config, load_symbols_file
from ms_trend.core.errors import DataValidationError
from ms_trend.core.types import RAW_COLUMNS
from ms_trend.data.clean import build_clean
from ms_trend.data.universe import (
    REASON_FEW_DAYS,
    REASON_ILLIQUID,
    REASON_NO_TRAIN_ROWS,
    select_universe,
    universe_json,
)

ROOT = Path(__file__).resolve().parents[3]
DAY = 86_400_000
BASE = int(dt.datetime(2026, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
START = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
TRAIN_END = dt.datetime(2026, 1, 16, tzinfo=dt.UTC)
TEST_START = dt.datetime(2026, 1, 20, tzinfo=dt.UTC)
runner = CliRunner()


def bars(days: list[int], *, rows_per_day: int = 10, zero: int = 0) -> pd.DataFrame:
    """``rows_per_day`` minutes at the start of every listed day (0-based); ``zero`` zero-volume."""
    ts = np.array([BASE + d * DAY + i * 60_000 for d in days for i in range(rows_per_day)])
    volume = np.ones(ts.size)
    zero_idx = np.arange(ts.size) % rows_per_day < zero
    volume[zero_idx] = 0.0
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ts, unit="ms", utc=True).as_unit("ms"),
            "volume": volume,
        }
    )


def test_criteria_boundaries_are_inclusive() -> None:
    clean = {
        "OK12": bars(list(range(12)), zero=3),  # 12 days, zero share exactly 0.3
        "FEW11": bars(list(range(11))),
        "ILLIQ": bars(list(range(15)), zero=4),  # 0.4
        "BOTH": bars(list(range(5)), zero=9),
        "AFTER": bars([16, 17, 18]),  # nothing before train_end
    }
    uni = select_universe(clean, START, TRAIN_END, test_start=TEST_START)
    assert uni.symbols == ["OK12"]
    reasons = {n: m.reasons for n, m in uni.instruments.items()}
    assert reasons["OK12"] == []
    assert reasons["FEW11"] == [REASON_FEW_DAYS]
    assert reasons["ILLIQ"] == [REASON_ILLIQUID]
    assert reasons["BOTH"] == [REASON_FEW_DAYS, REASON_ILLIQUID]
    assert reasons["AFTER"] == [REASON_NO_TRAIN_ROWS]
    ok = uni.instruments["OK12"]
    assert (ok.train_rows, ok.train_days, ok.zero_volume_share) == (120, 12, 0.3)
    assert uni.counts == {
        "instruments": 5,
        "included": 1,
        "excluded": 4,
        "included_with_test_rows": 0,
    }


def test_train_end_is_exclusive_and_train_start_inclusive() -> None:
    clean = {"A": bars([*range(11), 14, 15])}  # day 14 (01-15) is the last train day
    inside = select_universe(clean, START, TRAIN_END, min_days=12)
    assert inside.instruments["A"].train_days == 12  # days 0..10 and 14; day 15 is not train
    shifted = select_universe(clean, START + dt.timedelta(days=1), TRAIN_END, min_days=12)
    assert shifted.instruments["A"].train_days == 11  # day 0 is before train_start


def test_changing_data_after_train_end_does_not_change_universe() -> None:
    train_days = list(range(14))
    clean = {
        "KEEP": pd.concat([bars(train_days), bars([18, 19])], ignore_index=True),
        "DROP": pd.concat([bars(train_days, zero=5), bars([18, 19])], ignore_index=True),
        "SHORT": bars([1, 2, 3, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]),
    }
    base = select_universe(clean, START, TRAIN_END, test_start=TEST_START)
    mutated = {
        # the future turns every bar illiquid / becomes perfect / becomes long
        "KEEP": pd.concat([bars(train_days), bars([18, 19], zero=10)], ignore_index=True),
        "DROP": pd.concat([bars(train_days, zero=5), bars(list(range(15, 40)))], ignore_index=True),
        "SHORT": bars([1, 2, 3, *range(15, 40)]),
        # a brand-new instrument listed after train never enters
        "NEW": bars(list(range(15, 30))),
    }
    other = select_universe(mutated, START, TRAIN_END, test_start=TEST_START)
    assert other.symbols == base.symbols == ["KEEP"]
    for name in clean:
        a, b = base.instruments[name], other.instruments[name]
        assert a.model_copy(update={"test_rows": None}) == b.model_copy(update={"test_rows": None})
    assert other.instruments["NEW"].reasons == [REASON_NO_TRAIN_ROWS]
    assert other.instruments["NEW"].test_rows is not None  # informative only


def test_test_rows_are_informative_not_a_criterion() -> None:
    clean = {"GONE": bars(list(range(14))), "LIVE": bars([*range(14), 21])}
    uni = select_universe(clean, START, TRAIN_END, test_start=TEST_START)
    assert uni.symbols == ["GONE", "LIVE"]
    assert uni.instruments["GONE"].test_rows == 0
    assert uni.instruments["LIVE"].test_rows == 10
    assert uni.counts["included_with_test_rows"] == 1


def test_validation_and_json() -> None:
    clean = {"A": bars(list(range(14)))}
    naive = dt.datetime(2026, 1, 1)
    with pytest.raises(DataValidationError):
        select_universe(clean, naive, TRAIN_END)
    with pytest.raises(DataValidationError):
        select_universe(clean, TRAIN_END, START)
    with pytest.raises(DataValidationError):
        select_universe(clean, START, TRAIN_END, test_start=START)
    text = universe_json(select_universe(clean, START, TRAIN_END, test_start=TEST_START))
    assert text == universe_json(select_universe(clean, START, TRAIN_END, test_start=TEST_START))
    data = json.loads(text)
    assert data["symbols"] == ["A"]
    assert data["period"]["train_end"] == "2026-01-16T00:00:00.000Z"
    assert text.endswith("}\n")


def test_universe_file_is_a_service_symbols_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean = {"B": bars(list(range(14))), "A": bars(list(range(14))), "C": bars([1])}
    path = tmp_path / "universe-v1.json"
    path.write_text(universe_json(select_universe(clean, START, TRAIN_END)), encoding="utf-8")
    assert load_symbols_file(path) == ("A", "B")
    monkeypatch.setenv("MS_ALLOWED_SYMBOLS_FILE", str(path))
    assert ServiceSettings().allowed_symbols == ("A", "B")


# ------------------------------------------------------------------ split configs


def test_split_yaml_v3_dates_and_fixtures_variant() -> None:
    v3 = load_config(ROOT / "configs" / "split.yaml", SplitConfig)
    assert v3.train_end == dt.datetime(2026, 10, 16, tzinfo=dt.UTC)
    assert v3.val_end == dt.datetime(2026, 10, 22, tzinfo=dt.UTC)
    fx = load_config(ROOT / "configs" / "split.fixtures.yaml", SplitConfig)
    assert (fx.train_end, fx.val_end) == (None, None)
    assert (fx.train_frac, fx.val_frac, fx.test_frac) == (0.60, 0.15, 0.25)


# ------------------------------------------------------------------ CLI


def _raw(tmp_path: Path, spec: dict[str, list[int]]) -> Path:
    directory = tmp_path / "raw"
    directory.mkdir()
    lines = [",".join(RAW_COLUMNS)]
    for symbol, days in spec.items():
        for d in days:
            for i in range(5):
                ts = BASE + d * DAY + i * 60_000
                price = 100.0 + d + i * 0.01
                lines.append(
                    f"{ts},{symbol},{i * 0.1},{price},{price + 0.1},{price - 0.1},"
                    f"{price + 0.05},{0 if i == 0 else 1},1"
                )
    (directory / "all.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def test_cli_universe_from_clean_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    raw = _raw(
        tmp_path,
        {"AAA": list(range(14)), "BBB": list(range(5)), "CCC": [*range(13), 19, 25]},
    )
    out = tmp_path / "clean"
    build_clean(raw, out_dir=out / "v1", manifest_out=out / "clean-v1.json")
    split = tmp_path / "split.yaml"
    split.write_text(
        "train_end: 2026-01-16T00:00:00Z\nval_end: 2026-01-20T00:00:00Z\n", encoding="utf-8"
    )
    target = tmp_path / "manifests" / "universe-v1.json"
    args = [
        "data",
        "universe",
        "--clean-dir",
        str(out / "v1"),
        "--clean-manifest",
        str(out / "clean-v1.json"),
        "--split-config",
        str(split),
        "--out",
        str(target),
        "--max-zero-volume-share",
        "0.5",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "OK universe 2 of 3 instruments (1 with test rows)" in result.output
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["symbols"] == ["AAA", "CCC"]
    assert data["period"] == {
        "train_start": "2026-01-01T00:00:00.000Z",
        "train_end": "2026-01-16T00:00:00.000Z",
        "test_start": "2026-01-20T00:00:00.000Z",
    }
    assert data["instruments"]["CCC"]["test_rows"] == 10
    assert data["instruments"]["BBB"]["reasons"] == [REASON_FEW_DAYS]
    first = target.read_bytes()
    assert runner.invoke(app, args).exit_code == 0
    assert target.read_bytes() == first


def test_cli_universe_requires_absolute_split(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "data",
            "universe",
            "--split-config",
            str(ROOT / "configs" / "split.fixtures.yaml"),
            "--clean-dir",
            str(tmp_path),
            "--clean-manifest",
            str(tmp_path / "none.json"),
        ],
    )
    assert result.exit_code == 1
