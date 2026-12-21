"""Тесты детерминированного генератора синтетических сырых данных."""

from __future__ import annotations

import dataclasses
import itertools
import json
import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.core.types import RAW_COLUMNS
from ms_trend.data import synthetic as syn
from ms_trend.data.synthetic import (
    DefectKind,
    SyntheticConfig,
    SyntheticDataset,
    generate,
    render_defect_table,
    write_fixtures,
)

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "fixtures"
RAW_DIR = FIXTURES / "raw"
DRIFT_HINT = "run `make fixtures-raw`"
MINUTE = 60_000
FILES = (syn.SAMPLE_FILE, syn.DEFECTS_FILE, syn.REGIMES_FILE)
runner = CliRunner()

type Detected = set[tuple[str, int, str, tuple[tuple[str, int | str], ...]]]


@cache
def _default() -> SyntheticDataset:
    return generate()


def _items(details: dict[str, int | str]) -> tuple[tuple[str, int | str], ...]:
    return tuple(sorted(details.items()))


# ---------------------------------------------------------------- детерминизм


def test_generate_twice_equal() -> None:
    a, b = generate(), generate()
    pd.testing.assert_frame_equal(a.frame, b.frame)
    pd.testing.assert_frame_equal(a.regimes, b.regimes)
    assert a.defects == b.defects


def test_write_fixtures_byte_identical(tmp_path: Path) -> None:
    paths_a = write_fixtures(_default(), tmp_path / "a")
    paths_b = write_fixtures(generate(), tmp_path / "b")
    assert [p.name for p in paths_a] == list(FILES)
    for pa, pb in zip(paths_a, paths_b, strict=True):
        assert pa.read_bytes() == pb.read_bytes()
        assert b"\r" not in pa.read_bytes()


def test_write_fixtures_byte_identical_across_processes(tmp_path: Path) -> None:
    script = (
        "import sys; from pathlib import Path; "
        "from ms_trend.data.synthetic import generate, write_fixtures; "
        "write_fixtures(generate(), Path(sys.argv[1]))"
    )
    write_fixtures(_default(), tmp_path / "ref")
    for hash_seed in ("1", "12345"):
        out = tmp_path / f"proc{hash_seed}"
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        subprocess.run(  # noqa: S603
            [sys.executable, "-c", script, str(out)], check=True, env=env, cwd=ROOT
        )
        for name in FILES:
            assert (out / name).read_bytes() == (tmp_path / "ref" / name).read_bytes()


def test_different_seed_changes_csv(tmp_path: Path) -> None:
    other = generate(SyntheticConfig(seed=7))
    write_fixtures(other, tmp_path)
    base = write_fixtures(_default(), tmp_path / "base")[0]
    assert (tmp_path / syn.SAMPLE_FILE).read_bytes() != base.read_bytes()


def test_fixtures_not_drifted(tmp_path: Path) -> None:
    write_fixtures(_default(), tmp_path)
    for name in FILES:
        committed = (RAW_DIR / name).read_bytes()
        assert committed == (tmp_path / name).read_bytes(), f"{name} drifted; {DRIFT_HINT}"
    readme = (FIXTURES / "README.md").read_text(encoding="utf-8")
    table = render_defect_table(_default().defects)
    assert syn.extract_defect_block(readme) == table, f"README table drifted; {DRIFT_HINT}"


# ------------------------------------------------- каталог vs файл (независимо)


def _load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / syn.SAMPLE_FILE)


def _detect(raw: pd.DataFrame, stale_len: int) -> dict[DefectKind, Detected]:
    found: dict[DefectKind, Detected] = {kind: set() for kind in DefectKind}
    value_cols = ["rd_value", "open", "high", "low", "close", "volume"]
    for symbol, grp in raw.groupby("symbol", sort=True):
        sym = str(symbol)
        grp = grp.reset_index(drop=True)  # noqa: PLW2901

        # невыровненные метки времени
        off = grp["timestamp"] % MINUTE
        for ts, offset in zip(grp["timestamp"][off != 0], off[off != 0], strict=True):
            found[DefectKind.MISALIGNED_TIMESTAMP].add(
                (sym, int(ts), "", (("offset_ms", int(offset)),))
            )

        # дубликаты
        for _, rows in grp.groupby("timestamp"):
            if len(rows) < 2:
                continue
            same = len(rows.drop_duplicates()) == 1
            kind = DefectKind.FULL_DUPLICATE if same else DefectKind.CONFLICTING_DUPLICATE
            found[kind].add((sym, int(rows["timestamp"].iloc[0]), "", ()))

        # гэпы на выровненных минутах без дублей
        aligned = np.sort(grp.loc[off == 0, "timestamp"].unique())
        steps = np.diff(aligned)
        for idx in np.flatnonzero(steps > MINUTE):
            found[DefectKind.GAP].add(
                (
                    sym,
                    int(aligned[idx] + MINUTE),
                    "",
                    (("missing_minutes", int(steps[idx] // MINUTE - 1)),),
                )
            )

        # зависшие серии
        vals = grp[value_cols]
        change = (vals != vals.shift(1)).any(axis=1).cumsum()
        for _, run in grp.groupby(change):
            if len(run) >= stale_len:
                found[DefectKind.STALE_RUN].add(
                    (sym, int(run["timestamp"].iloc[0]), "", (("length", len(run)),))
                )

        # правила OHLC
        body_hi = grp[["open", "close"]].max(axis=1)
        body_lo = grp[["open", "close"]].min(axis=1)
        for i in range(len(grp)):
            row = grp.iloc[i]
            broken = {
                "non_positive_price": min(row["open"], row["high"], row["low"], row["close"]) <= 0,
                "high_below_max_oc": row["high"] < body_hi.iloc[i],
                "low_above_min_oc": row["low"] > body_lo.iloc[i],
            }
            subtypes = [name for name, hit in broken.items() if hit]
            assert len(subtypes) <= 1, (sym, int(row["timestamp"]), subtypes)
            if subtypes:
                found[DefectKind.OHLC_VIOLATION].add(
                    (sym, int(row["timestamp"]), "", (("subtype", subtypes[0]),))
                )

        # нулевой объём
        for ts in grp.loc[grp["volume"] == 0, "timestamp"].to_numpy(dtype=np.int64):
            found[DefectKind.ZERO_VOLUME].add((sym, int(ts), "", ()))
    return found


def _catalog(defects: tuple[syn.Defect, ...]) -> dict[DefectKind, Detected]:
    cat: dict[DefectKind, Detected] = {kind: set() for kind in DefectKind}
    for d in defects:
        cat[d.kind].add((d.symbol, d.timestamp_ms, "", _items(dict(d.details))))
    return cat


def test_committed_catalog_matches_independent_detector() -> None:
    payload = json.loads((RAW_DIR / syn.DEFECTS_FILE).read_text(encoding="utf-8"))
    default = SyntheticConfig()
    assert payload["config"] == json.loads(json.dumps(dataclasses.asdict(default)))
    stale_len = default.stale_run_length
    catalog: dict[DefectKind, Detected] = {kind: set() for kind in DefectKind}
    for entry in payload["defects"]:
        catalog[DefectKind(entry["kind"])].add(
            (entry["symbol"], entry["timestamp_ms"], "", _items(entry["details"]))
        )
    detected = _detect(_load_raw(), stale_len)
    for kind in DefectKind:
        assert detected[kind] == catalog[kind], kind.value


def test_generated_catalog_matches_independent_detector(tmp_path: Path) -> None:
    other = SyntheticConfig(seed=99, n_minutes=3000)
    dataset = generate(other)
    path = write_fixtures(dataset, tmp_path)[0]
    detected = _detect(pd.read_csv(path), other.stale_run_length)
    assert detected == _catalog(dataset.defects)


def test_every_symbol_has_every_kind_and_zones_disjoint() -> None:
    dataset = _default()
    cfg = dataset.config
    for symbol in cfg.symbols:
        mine = [d for d in dataset.defects if d.symbol == symbol]
        assert {d.kind for d in mine} == set(DefectKind)
        spans: list[tuple[int, int]] = []
        for d in mine:
            extent = 0
            if d.kind is DefectKind.GAP:
                extent = int(d.details["missing_minutes"]) * MINUTE
            elif d.kind is DefectKind.STALE_RUN:
                extent = (int(d.details["length"]) - 1) * MINUTE
            spans.append((d.timestamp_ms, d.timestamp_ms + extent))
        spans.sort()
        end = cfg.start_ts_ms + (cfg.n_minutes - 1) * MINUTE
        assert spans[0][0] - cfg.start_ts_ms >= 50 * MINUTE
        assert end - spans[-1][1] >= 50 * MINUTE
        for (_, prev_end), (nxt_start, _) in itertools.pairwise(spans):
            assert nxt_start - prev_end >= 50 * MINUTE
    assert len({d.timestamp_ms for d in dataset.defects if d.symbol == "BTCUSDT"}) == 10
    positions = {
        s: tuple(d.timestamp_ms for d in dataset.defects if d.symbol == s) for s in cfg.symbols
    }
    assert len(set(positions.values())) == len(cfg.symbols)


def test_defect_ordering_and_row_order() -> None:
    dataset = _default()
    keys = [(d.symbol, d.timestamp_ms, d.kind.value) for d in dataset.defects]
    assert keys == sorted(keys)
    frame = dataset.frame
    assert list(frame.columns) == list(RAW_COLUMNS)
    order = frame[["timestamp", "symbol"]].reset_index(drop=True)
    assert order.equals(order.sort_values(["timestamp", "symbol"], kind="stable"))


# --------------------------------------------------------------------- схема


def test_schema_and_dtypes() -> None:
    raw = _load_raw()
    assert tuple(raw.columns) == RAW_COLUMNS
    assert raw["timestamp"].dtype == np.int64
    assert raw["signal_barrier"].dtype == np.int64
    assert set(raw["signal_barrier"].unique()) <= {-1, 0, 1}
    assert len(raw) > 3 * 6900
    frame = _default().frame
    assert frame["timestamp"].dtype == np.int64
    assert frame["signal_barrier"].dtype == np.int64


# --------------------------------------------------------- утечки / причинность


def _forward_past(close: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    fwd = np.full(len(close), np.nan)
    past = np.full(len(close), np.nan)
    fwd[:-horizon] = np.log(close[horizon:] / close[:-horizon])
    past[horizon:] = np.log(close[horizon:] / close[:-horizon])
    return fwd, past


def test_signal_barrier_is_leaky_by_construction() -> None:
    cfg = SyntheticConfig()
    fwd_hits = past_hits = total = 0
    for index in range(len(cfg.symbols)):
        frame = syn._clean_series(cfg, index).frame
        close = frame["close"].to_numpy()
        signal = frame["signal_barrier"].to_numpy()
        fwd, past = _forward_past(close, cfg.barrier_horizon)
        usable = (signal != 0) & np.isfinite(fwd) & np.isfinite(past) & (past != 0)
        fwd_hits += int((np.sign(fwd[usable]) == signal[usable]).sum())
        past_hits += int((np.sign(past[usable]) == signal[usable]).sum())
        total += int(usable.sum())
        assert (signal[-cfg.barrier_horizon :] == 0).all()
    assert total > 1000
    # Совпадение с будущим ~1.0 по построению (метка зависит от будущей доходности).
    assert fwd_hits / total >= 0.9
    # Совпадение с прошлым выше 0.5 лишь из-за инерции режимов (дрейф 0.1 sigma): прошлые H минут
    # часто в том же режиме, что следующие H. Замер 0.614; порог 0.65 оставляет небольшой запас.
    assert past_hits / total <= 0.65


def test_signal_barrier_values_follow_threshold() -> None:
    close = np.array([100.0, 100.0, 101.0, 99.0, 100.0])
    out = syn._signal_barrier(close, 1, 0.005)
    assert out.tolist() == [0, 1, -1, 1, 0]


def test_rd_value_is_causal_and_correlated(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SyntheticConfig()
    captured: dict[str, np.ndarray] = {}
    real = syn._rd_value

    def spy(close: np.ndarray, noise: np.ndarray, sigma: float, alpha: float) -> np.ndarray:
        captured["close"], captured["noise"] = close.copy(), noise.copy()
        return real(close, noise, sigma, alpha)

    monkeypatch.setattr(syn, "_rd_value", spy)
    frame = syn._clean_series(cfg, 0).frame
    close, noise = captured["close"], captured["noise"]
    # проверка связки: rd_value в ряду считается ровно по этим close
    np.testing.assert_array_equal(close, frame["close"].to_numpy())
    sigma, alpha = cfg.sigmas[0], cfg.rd_ema_alpha
    base = real(close, noise, sigma, alpha)
    np.testing.assert_array_equal(base, frame["rd_value"].to_numpy())

    cut = 4000
    perturbed = close.copy()
    perturbed[cut:] *= np.linspace(1.1, 1.5, len(close) - cut)  # множитель != 1 в каждой точке
    changed = real(perturbed, noise, sigma, alpha)
    np.testing.assert_array_equal(base[:cut], changed[:cut])
    assert changed[cut - 1] == base[cut - 1]
    assert changed[cut] != base[cut]  # подглядывание на шаг сломало бы строку выше
    assert not np.array_equal(base[cut:], changed[cut:])

    past = np.log(close[10:] / close[:-10])
    corr = float(np.corrcoef(frame["rd_value"].to_numpy()[10:], past)[0, 1])
    assert corr > 0.3


# -------------------------------------------------------------------- режимы


def test_regimes_have_expected_drift_sign() -> None:
    cfg = SyntheticConfig()
    for index in range(len(cfg.symbols)):
        series = syn._clean_series(cfg, index)
        close = series.frame["close"].to_numpy()
        ret = np.diff(np.log(close), prepend=np.log(close[0]))
        by_regime: dict[syn.Regime, list[float]] = {r: [] for r in syn.Regime}
        for start, end, regime in series.segments:
            by_regime[regime].append(float(ret[start : end + 1].mean()))
        assert np.mean(by_regime[syn.Regime.UP]) > 0
        assert np.mean(by_regime[syn.Regime.DOWN]) < 0
        assert abs(np.mean(by_regime[syn.Regime.FLAT])) < np.mean(by_regime[syn.Regime.UP])
        regimes = [r for _, _, r in series.segments]
        assert all(a != b for a, b in itertools.pairwise(regimes))
        assert series.segments[0][0] == 0
        assert series.segments[-1][1] == cfg.n_minutes - 1


def test_regimes_csv_matches_segments() -> None:
    regimes = pd.read_csv(RAW_DIR / syn.REGIMES_FILE)
    assert list(regimes.columns) == ["symbol", "start_ts_ms", "end_ts_ms", "regime"]
    assert set(regimes["regime"]) == {"UP", "DOWN", "FLAT"}
    for _, grp in regimes.groupby("symbol"):
        assert (grp["start_ts_ms"].iloc[1:].to_numpy() == grp["end_ts_ms"].iloc[:-1] + MINUTE).all()


# ------------------------------------------------------------ проверка чистой серии


def test_clean_series_has_no_defects() -> None:
    frame = syn._clean_series(SyntheticConfig(), 2).frame
    syn._validate_clean(frame)  # не бросает исключение
    assert (frame["volume"] > 0).all()


def _set(column: str, value: float) -> Callable[[pd.DataFrame], None]:
    def mutate(frame: pd.DataFrame) -> None:
        frame[column] = value

    return mutate


def _break_ohlc(frame: pd.DataFrame) -> None:
    frame["high"] = frame["low"] - 1


def _shift_ts(frame: pd.DataFrame) -> None:
    frame["timestamp"] = frame["timestamp"] + 1


def _repeat_rows(frame: pd.DataFrame) -> None:
    cols = ["rd_value", "open", "high", "low", "close", "volume"]
    for i in range(11, 15):
        frame.loc[i, cols] = frame.loc[10, cols]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_set("volume", 0.0), "non-positive volume"),
        (_set("low", 0.0), "non-positive price"),
        (_break_ohlc, "OHLC violation"),
        (_shift_ts, "misaligned timestamp"),
        (_set("timestamp", 0), "duplicate timestamp"),
        (_repeat_rows, "run of >= 3"),
    ],
)
def test_validate_clean_detects_each_problem(
    mutate: Callable[[pd.DataFrame], None], message: str
) -> None:
    frame = syn._clean_series(SyntheticConfig(n_minutes=2000), 0).frame.copy()
    mutate(frame)
    with pytest.raises(ValueError, match=message):
        syn._validate_clean(frame)


# -------------------------------------------------------------- конфиг и прочее


@pytest.mark.parametrize(
    "kwargs",
    [
        {"symbols": ()},
        {
            "symbols": ("A", "A"),
            "base_prices": (1.0, 1.0),
            "price_decimals": (2, 2),
            "sigmas": (0.001, 0.001),
            "base_volumes": (1.0, 1.0),
        },
        {"base_prices": (1.0,)},
        {"base_prices": (60000.0, -1.0, 150.0)},
        {"price_decimals": (2, -1, 4)},
        {"start_ts_ms": 1},
        {"start_ts_ms": -60000},
        {"segment_min_minutes": 0},
        {"segment_min_minutes": 500, "segment_max_minutes": 100},
        {"drift_sigma_mult": -0.1},
        {"rd_noise": -1.0},
        {"rd_ema_alpha": 0.0},
        {"rd_ema_alpha": 1.5},
        {"barrier_horizon": 0},
        {"barrier_threshold": 0.0},
        {"stale_run_length": 2},
        {"n_minutes": 100},
        {"n_minutes": 7000, "barrier_horizon": 7000},
    ],
)
def test_config_validation_errors(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"\w"):
        SyntheticConfig(**kwargs)  # type: ignore[arg-type]


def test_config_minimum_size_is_enough() -> None:
    n = syn._min_minutes(20)
    dataset = generate(SyntheticConfig(n_minutes=n, barrier_horizon=5))
    assert len(dataset.defects) == 10 * 3
    assert dataclasses.asdict(dataset.config)["n_minutes"] == n


def test_ohlc_guard_rejects_non_positive_high() -> None:
    frame = pd.DataFrame({"open": [0.01], "close": [0.01], "high": [0.01], "low": [0.01]})
    with pytest.raises(ValueError, match="positive price"):
        syn._inject_ohlc(frame, 0, syn._Slot.HIGH_BELOW_MAX_OC, 0.01, 2)


def test_iso_and_table_rendering() -> None:
    assert syn._iso_utc(1767225600000) == "2026-01-01T00:00:00.000Z"
    assert syn._iso_utc(1767225600123) == "2026-01-01T00:00:00.123Z"
    defect = syn.Defect(DefectKind.ZERO_VOLUME, "X", 1767225600000, {})
    gap = syn.Defect(DefectKind.GAP, "X", 1767225660000, {"missing_minutes": 7})
    table = render_defect_table([defect, gap])
    lines = table.split("\n")
    assert lines[0].startswith("| kind |")
    assert lines[2].endswith("| - |")
    assert lines[3].endswith("| missing_minutes=7 |")
    assert not table.endswith("\n")


def test_replace_defect_block() -> None:
    text = f"head\n{syn.DEFECTS_BEGIN}\nold\n{syn.DEFECTS_END}\ntail\n"
    new = syn.replace_defect_block(text, "TABLE\\1")
    assert new == f"head\n{syn.DEFECTS_BEGIN}\nTABLE\\1\n{syn.DEFECTS_END}\ntail\n"
    assert syn.extract_defect_block(new) == "TABLE\\1"
    with pytest.raises(ValueError, match="markers"):
        syn.replace_defect_block("no markers", "x")
    with pytest.raises(ValueError, match="markers"):
        syn.extract_defect_block("no markers")


def test_json_catalog_format(tmp_path: Path) -> None:
    write_fixtures(_default(), tmp_path)
    text = (tmp_path / syn.DEFECTS_FILE).read_text(encoding="utf-8")
    payload = json.loads(text)
    assert payload["generator"] == "ms_trend.data.synthetic"
    assert payload["seed"] == _default().config.seed
    assert text == json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert len(payload["defects"]) == len(_default().defects)


# ------------------------------------------------------------------------ CLI


def test_cli_make_raw_writes_files(tmp_path: Path) -> None:
    out = tmp_path / "raw"
    result = runner.invoke(app, ["fixtures", "make-raw", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert {p.name for p in out.iterdir()} == set(FILES)
    for name in FILES:
        assert (out / name).read_bytes() == (RAW_DIR / name).read_bytes()


def test_cli_make_raw_skips_readme_without_markers(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("unrelated\n", encoding="utf-8")
    result = runner.invoke(app, ["fixtures", "make-raw", "--out", str(tmp_path / "raw")])
    assert result.exit_code == 0, result.output
    assert readme.read_text(encoding="utf-8") == "unrelated\n"


def test_cli_make_raw_seed_and_readme_update(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"x\n{syn.DEFECTS_BEGIN}\nold\n{syn.DEFECTS_END}\ny\n", encoding="utf-8")
    out = tmp_path / "raw"
    result = runner.invoke(app, ["fixtures", "make-raw", "--out", str(out), "--seed", "5"])
    assert result.exit_code == 0, result.output
    expected = generate(SyntheticConfig(seed=5))
    text = readme.read_text(encoding="utf-8")
    assert syn.extract_defect_block(text) == render_defect_table(expected.defects)
    assert text.startswith("x\n")
    assert text.endswith("\ny\n")
