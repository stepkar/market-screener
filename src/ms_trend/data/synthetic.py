"""Детерминированные синтетические сырые минутные данные в CSV-формате заказчика.

Генератор создаёт сырой датасет с известными рыночными режимами, намеренно внесёнными дефектами
данных и точным машиночитаемым каталогом дефектов.

``signal_barrier`` сделан с утечкой НАМЕРЕННО: он вычисляется по будущему close
(``close[t + H]`` относительно ``close[t]``). Нужен исключительно для того, чтобы poison-тест и
аудит утечек имели что обнаруживать. Его нельзя использовать как признак, таргет, прокси-метку,
вес примера или фильтр строк.

``rd_value`` каузален: зависит только от цен закрытия вплоть до текущей строки включительно и
независимого шума.

Обе колонки вычисляются на ЧИСТОЙ минутной сетке до удаления gap и вставки лишних строк:
``H`` отсчитывается в минутах чистой сетки (``close[t + H]`` — цена закрытия на ``H`` минут
вперёд по сетке, что после удаления gap может не совпадать с ``H`` строками в файле).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd

from ms_trend.core.types import RAW_COLUMNS, RAW_ONLY_COLUMNS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import ArrayLike, NDArray

MINUTE_MS: Final = 60_000
SAMPLE_FILE: Final = "sample_minutes.csv"
DEFECTS_FILE: Final = "defects.json"
REGIMES_FILE: Final = "regimes.csv"
DEFECTS_BEGIN: Final = "<!-- defects:begin -->"
DEFECTS_END: Final = "<!-- defects:end -->"

_ZONE_MARGIN: Final = 50
_ZONE_COUNT: Final = 10
_MIN_STALE_RUN: Final = 3
_GAP_SHORT: Final = (5, 10)
_GAP_LONG: Final = (30, 120)
_MAX_GAP_EXTENT: Final = _GAP_LONG[1]
_RD_GAIN: Final = 5.0
_RD_DECIMALS: Final = 6
_VOLUME_DECIMALS: Final = 4
_MIN_VOLUME: Final = 10.0**-_VOLUME_DECIMALS
_PRICE_COLUMNS: Final = ("open", "high", "low", "close")
_BLOCK_RE: Final = re.compile(
    re.escape(DEFECTS_BEGIN) + r".*?" + re.escape(DEFECTS_END),
    flags=re.DOTALL,
)


class Regime(StrEnum):
    """Истинный рыночный режим сегмента."""

    UP = "UP"
    DOWN = "DOWN"
    FLAT = "FLAT"


_REGIME_SIGN: Final = {Regime.UP: 1.0, Regime.DOWN: -1.0, Regime.FLAT: 0.0}


class DefectKind(StrEnum):
    """Тип внесённого дефекта данных."""

    GAP = "gap"
    FULL_DUPLICATE = "full_duplicate"
    CONFLICTING_DUPLICATE = "conflicting_duplicate"
    STALE_RUN = "stale_run"
    OHLC_VIOLATION = "ohlc_violation"
    MISALIGNED_TIMESTAMP = "misaligned_timestamp"
    ZERO_VOLUME = "zero_volume"


class _Slot(StrEnum):
    """Слот размещения дефекта в зоне; каждый символ получает каждый слот ровно раз."""

    GAP_SHORT = "gap_short"
    GAP_LONG = "gap_long"
    FULL_DUPLICATE = "full_duplicate"
    CONFLICTING_DUPLICATE = "conflicting_duplicate"
    STALE_RUN = "stale_run"
    HIGH_BELOW_MAX_OC = "high_below_max_oc"
    LOW_ABOVE_MIN_OC = "low_above_min_oc"
    NON_POSITIVE_PRICE = "non_positive_price"
    MISALIGNED_TIMESTAMP = "misaligned_timestamp"
    ZERO_VOLUME = "zero_volume"


_SLOTS: Final = tuple(_Slot)


@dataclass(frozen=True, slots=True)
class SyntheticConfig:
    """Параметры синтетического генератора."""

    seed: int = 20260101
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    base_prices: tuple[float, ...] = (60000.0, 3000.0, 150.0)
    price_decimals: tuple[int, ...] = (2, 2, 4)
    sigmas: tuple[float, ...] = (0.0005, 0.0007, 0.001)
    base_volumes: tuple[float, ...] = (5.0, 50.0, 500.0)
    n_minutes: int = 7000
    start_ts_ms: int = 1767225600000
    segment_min_minutes: int = 120
    segment_max_minutes: int = 720
    drift_sigma_mult: float = 0.1
    rd_noise: float = 0.5
    rd_ema_alpha: float = 0.1
    barrier_horizon: int = 30
    barrier_threshold: float = 0.004
    stale_run_length: int = 20

    def __post_init__(self) -> None:
        self._validate_per_symbol()
        self._validate_scalars()
        needed = _min_minutes(self.stale_run_length)
        if self.n_minutes < needed:
            raise ValueError(f"n_minutes must be >= {needed} to fit all defect zones")
        if self.barrier_horizon >= self.n_minutes:
            raise ValueError("barrier_horizon must be < n_minutes")

    def _validate_per_symbol(self) -> None:
        if not self.symbols:
            raise ValueError("symbols must not be empty")
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols must be unique")
        count = len(self.symbols)
        per_symbol = (
            self.base_prices,
            self.price_decimals,
            self.sigmas,
            self.base_volumes,
        )
        if any(len(values) != count for values in per_symbol):
            raise ValueError("per-symbol parameter lengths must match symbols")
        if any(v <= 0 for v in (*self.base_prices, *self.sigmas, *self.base_volumes)):
            raise ValueError("base_prices, sigmas and base_volumes must be positive")
        if any(d < 0 for d in self.price_decimals):
            raise ValueError("price_decimals must be non-negative")

    def _validate_scalars(self) -> None:
        if self.start_ts_ms < 0 or self.start_ts_ms % MINUTE_MS != 0:
            raise ValueError("start_ts_ms must be a non-negative multiple of one minute")
        if not 1 <= self.segment_min_minutes <= self.segment_max_minutes:
            raise ValueError("segment length range must satisfy 1 <= min <= max")
        if self.drift_sigma_mult < 0 or self.rd_noise < 0:
            raise ValueError("drift_sigma_mult and rd_noise must be non-negative")
        if not 0 < self.rd_ema_alpha <= 1:
            raise ValueError("rd_ema_alpha must be in (0, 1]")
        if self.barrier_horizon < 1 or self.barrier_threshold <= 0:
            raise ValueError("barrier_horizon and barrier_threshold must be positive")
        if self.stale_run_length < _MIN_STALE_RUN:
            raise ValueError(f"stale_run_length must be >= {_MIN_STALE_RUN}")


@dataclass(frozen=True, slots=True)
class Defect:
    """Один внесённый дефект с точными координатами."""

    kind: DefectKind
    symbol: str
    timestamp_ms: int
    details: Mapping[str, int | str]


@dataclass(frozen=True, slots=True)
class SyntheticDataset:
    """Сгенерированный сырой фрейм вместе с эталонными данными."""

    frame: pd.DataFrame
    defects: tuple[Defect, ...]
    regimes: pd.DataFrame
    config: SyntheticConfig


@dataclass(frozen=True, slots=True)
class _CleanSeries:
    frame: pd.DataFrame
    segments: tuple[tuple[int, int, Regime], ...]


def _min_minutes(stale_run_length: int) -> int:
    extent = max(_MAX_GAP_EXTENT, stale_run_length)
    return _ZONE_COUNT * extent + (_ZONE_COUNT + 1) * _ZONE_MARGIN


def _quantize(values: ArrayLike, decimals: int) -> NDArray[np.float64]:
    """Округлить до ``decimals`` знаков, чтобы числа совпадали со своей текстовой записью."""
    arr = np.asarray(values, dtype=np.float64)
    return np.array([float(f"{v:.{decimals}f}") + 0.0 for v in arr], dtype=np.float64)


def _draw_segments(
    rng: np.random.Generator, config: SyntheticConfig
) -> tuple[tuple[int, int, Regime], ...]:
    """Кусочные режимы в виде включительных ``(start_idx, end_idx, regime)``; соседи различны."""
    regimes = tuple(Regime)
    segments: list[tuple[int, int, Regime]] = []
    start = 0
    previous: Regime | None = None
    while start < config.n_minutes:
        length = int(rng.integers(config.segment_min_minutes, config.segment_max_minutes + 1))
        options = [r for r in regimes if r != previous]
        regime = options[int(rng.integers(0, len(options)))]
        end = min(start + length, config.n_minutes) - 1
        segments.append((start, end, regime))
        previous = regime
        start = end + 1
    return tuple(segments)


def _rd_value(
    close: NDArray[np.float64], noise: NDArray[np.float64], sigma: float, alpha: float
) -> NDArray[np.float64]:
    """Каузальный rd_value: EMA лог-доходностей вплоть до текущей строки плюс шум."""
    ret = np.zeros(len(close), dtype=np.float64)
    ret[1:] = np.log(close[1:] / close[:-1])
    ema = pd.Series(ret).ewm(alpha=alpha, adjust=False).mean().to_numpy(dtype=np.float64)
    return _quantize(ema / sigma * _RD_GAIN + noise, _RD_DECIMALS)


def _signal_barrier(
    close: NDArray[np.float64], horizon: int, threshold: float
) -> NDArray[np.int64]:
    """Намеренно подтекающая метка по будущей доходности; последние ``horizon`` строк — 0."""
    out = np.zeros(len(close), dtype=np.int64)
    fwd = np.log(close[horizon:] / close[:-horizon])
    out[:-horizon] = np.where(fwd > threshold, 1, np.where(fwd < -threshold, -1, 0))
    return out


def _clean_series(config: SyntheticConfig, index: int) -> _CleanSeries:
    symbol = config.symbols[index]
    decimals = config.price_decimals[index]
    sigma = config.sigmas[index]
    n = config.n_minutes
    tick = 10.0**-decimals
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, index]))

    segments = _draw_segments(rng, config)
    drift = np.zeros(n, dtype=np.float64)
    trending = np.zeros(n, dtype=bool)
    for start, end, regime in segments:
        drift[start : end + 1] = _REGIME_SIGN[regime] * config.drift_sigma_mult * sigma
        trending[start : end + 1] = regime is not Regime.FLAT

    log_ret = drift + sigma * rng.standard_normal(n)
    open_noise = rng.standard_normal(n)
    high_exc = np.abs(rng.standard_normal(n))
    low_exc = np.abs(rng.standard_normal(n))
    volume_noise = rng.standard_normal(n)
    rd_noise = config.rd_noise * rng.standard_normal(n)

    base = config.base_prices[index]
    close = _quantize(np.maximum(base * np.exp(np.cumsum(log_ret)), tick), decimals)
    open_raw = np.empty(n, dtype=np.float64)
    open_raw[0] = base
    open_raw[1:] = close[:-1] * np.exp(0.2 * sigma * open_noise[1:])
    open_ = _quantize(np.maximum(open_raw, tick), decimals)
    body_hi = np.maximum(open_, close)
    body_lo = np.minimum(open_, close)
    high = np.maximum(_quantize(body_hi * np.exp(0.5 * sigma * high_exc), decimals), body_hi)
    low_raw = np.maximum(body_lo * np.exp(-0.5 * sigma * low_exc), tick)
    low = np.minimum(_quantize(low_raw, decimals), body_lo)

    volume = np.maximum(
        _quantize(
            config.base_volumes[index] * np.exp(0.5 * volume_noise) * np.where(trending, 1.3, 1.0),
            _VOLUME_DECIMALS,
        ),
        _MIN_VOLUME,
    )
    rd_value = _rd_value(close, rd_noise, sigma, config.rd_ema_alpha)
    barrier = _signal_barrier(close, config.barrier_horizon, config.barrier_threshold)

    frame = pd.DataFrame(
        {
            "timestamp": config.start_ts_ms + MINUTE_MS * np.arange(n, dtype=np.int64),
            "symbol": symbol,
            "rd_value": rd_value,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "signal_barrier": barrier,
        }
    )[list(RAW_COLUMNS)]
    _validate_clean(frame)
    return _CleanSeries(frame=frame, segments=segments)


def _validate_clean(frame: pd.DataFrame) -> None:
    """Упасть с ошибкой, если чистая серия уже содержит какой-либо дефект."""
    prices = frame[list(_PRICE_COLUMNS)]
    problems: list[str] = []
    if not bool((prices > 0).all().all()):
        problems.append("non-positive price")
    if not bool((frame["volume"] > 0).all()):
        problems.append("non-positive volume")
    if not bool(
        (frame["high"] >= frame[["open", "close"]].max(axis=1)).all()
        and (frame["low"] <= frame[["open", "close"]].min(axis=1)).all()
    ):
        problems.append("OHLC violation")
    if bool((frame["timestamp"] % MINUTE_MS != 0).any()):
        problems.append("misaligned timestamp")
    if bool(frame["timestamp"].duplicated().any()):
        problems.append("duplicate timestamp")
    values = frame[["rd_value", "open", "high", "low", "close", "volume"]]
    same_prev = (values == values.shift(1)).all(axis=1)
    if bool((same_prev & same_prev.shift(1, fill_value=False)).any()):
        problems.append("run of >= 3 identical rows")
    if problems:
        raise ValueError(f"clean series is not clean: {', '.join(problems)}")


def _zone_bounds(n: int) -> list[tuple[int, int]]:
    """Непересекающиеся полуинтервалы зон с отступами ``_ZONE_MARGIN`` между ними и по краям."""
    width = (n - 2 * _ZONE_MARGIN - (_ZONE_COUNT - 1) * _ZONE_MARGIN) // _ZONE_COUNT
    return [
        (
            _ZONE_MARGIN + k * (width + _ZONE_MARGIN),
            _ZONE_MARGIN + k * (width + _ZONE_MARGIN) + width,
        )
        for k in range(_ZONE_COUNT)
    ]


def _slot_extent(slot: _Slot, config: SyntheticConfig, rng: np.random.Generator) -> int:
    """Число подряд идущих строк, которое слот занимает в своей зоне."""
    if slot is _Slot.GAP_SHORT:
        return int(rng.integers(_GAP_SHORT[0], _GAP_SHORT[1] + 1))
    if slot is _Slot.GAP_LONG:
        return int(rng.integers(_GAP_LONG[0], _GAP_LONG[1] + 1))
    if slot is _Slot.STALE_RUN:
        return config.stale_run_length
    return 1


def _apply_slot(
    frame: pd.DataFrame,
    slot: _Slot,
    i: int,
    decimals: int,
    rng: np.random.Generator,
) -> tuple[Defect, dict[str, float | int | str] | None]:
    """Внести дефект в строку ``i``; вернуть его и доп. строку для вставки (или None)."""
    tick = 10.0**-decimals
    row = {col: frame.iloc[i][col] for col in RAW_COLUMNS}
    ts_ms = int(row["timestamp"])
    if slot in (_Slot.FULL_DUPLICATE, _Slot.CONFLICTING_DUPLICATE):
        if slot is _Slot.CONFLICTING_DUPLICATE:
            new_close = float(_quantize([float(row["close"]) + tick], decimals)[0])
            row["close"] = new_close
            row["high"] = max(float(row["high"]), new_close)
        return _defect(DefectKind(slot.value), ts_ms), row
    if slot is _Slot.MISALIGNED_TIMESTAMP:
        offset = int(rng.integers(1, MINUTE_MS))
        row["timestamp"] = ts_ms + offset
        halved = float(_quantize([0.5 * float(row["volume"])], _VOLUME_DECIMALS)[0])
        row["volume"] = max(halved, _MIN_VOLUME)
        return _defect(DefectKind.MISALIGNED_TIMESTAMP, ts_ms + offset, offset_ms=offset), row
    if slot is _Slot.ZERO_VOLUME:
        frame.loc[i, "volume"] = 0.0
        return _defect(DefectKind.ZERO_VOLUME, ts_ms), None
    _inject_ohlc(frame, i, slot, tick, decimals)
    return _defect(DefectKind.OHLC_VIOLATION, ts_ms, subtype=slot.value), None


def _stale_run(frame: pd.DataFrame, i: int, length: int) -> Defect:
    """Перезаписать строки ``i+1 .. i+length-1`` значениями строки ``i``."""
    for col in ("rd_value", "open", "high", "low", "close", "volume"):
        values = frame[col].to_numpy(dtype=np.float64, copy=True)
        values[i + 1 : i + length] = values[i]
        frame[col] = values
    return _defect(DefectKind.STALE_RUN, int(frame.iloc[i]["timestamp"]), length=length)


def _defect(kind: DefectKind, ts_ms: int, **details: int | str) -> Defect:
    return Defect(kind=kind, symbol="", timestamp_ms=ts_ms, details=details)


def _inject(
    clean: pd.DataFrame,
    config: SyntheticConfig,
    index: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, list[Defect]]:
    """Внести по одному дефекту на слот в непересекающиеся зоны; вернуть фрейм и каталог."""
    symbol = config.symbols[index]
    decimals = config.price_decimals[index]
    frame = clean.copy()
    deleted = np.zeros(len(frame), dtype=bool)
    inserted: list[dict[str, float | int | str]] = []
    defects: list[Defect] = []

    slots = [_SLOTS[int(k)] for k in rng.permutation(len(_SLOTS))]
    for (zone_start, zone_end), slot in zip(_zone_bounds(config.n_minutes), slots, strict=True):
        extent = _slot_extent(slot, config, rng)
        i = zone_start + int(rng.integers(0, zone_end - zone_start - extent + 1))
        extra: dict[str, float | int | str] | None = None
        if slot in (_Slot.GAP_SHORT, _Slot.GAP_LONG):
            defect = _defect(
                DefectKind.GAP, int(frame.iloc[i]["timestamp"]), missing_minutes=extent
            )
            deleted[i : i + extent] = True
        elif slot is _Slot.STALE_RUN:
            defect = _stale_run(frame, i, extent)
        else:
            defect, extra = _apply_slot(frame, slot, i, decimals, rng)
        defects.append(dataclasses.replace(defect, symbol=symbol))
        if extra is not None:
            inserted.append(extra)

    frame["_ord"] = 0
    kept = frame.loc[~deleted]
    if inserted:
        extra_rows = pd.DataFrame(inserted)
        extra_rows["_ord"] = 1
        kept = pd.concat([kept, extra_rows], ignore_index=True)
    kept = kept.sort_values(["timestamp", "_ord"], kind="stable").drop(columns="_ord")
    out = kept.astype(clean.dtypes.to_dict()).reset_index(drop=True)
    return out[list(RAW_COLUMNS)], defects


def _inject_ohlc(frame: pd.DataFrame, i: int, slot: _Slot, tick: float, decimals: int) -> None:
    """Нарушить ровно одно правило OHLC; остальные колонки подгоняются, чтобы второе не сломать."""
    row = frame.iloc[i]
    body_hi = max(float(row["open"]), float(row["close"]))
    body_lo = min(float(row["open"]), float(row["close"]))
    if slot is _Slot.HIGH_BELOW_MAX_OC:
        value = float(_quantize([body_hi - tick], decimals)[0])
        if value <= 0:
            raise ValueError("cannot build high_below_max_oc with a positive price")
        frame.loc[i, "high"] = value
        frame.loc[i, "low"] = min(float(row["low"]), value)
    elif slot is _Slot.LOW_ABOVE_MIN_OC:
        value = float(_quantize([body_lo + tick], decimals)[0])
        frame.loc[i, "low"] = value
        frame.loc[i, "high"] = max(float(row["high"]), value)
    else:
        frame.loc[i, "low"] = 0.0


def generate(config: SyntheticConfig | None = None) -> SyntheticDataset:
    """Детерминированно собрать полный синтетический сырой датасет по ``config``."""
    cfg = SyntheticConfig() if config is None else config
    frames: list[pd.DataFrame] = []
    defects: list[Defect] = []
    regime_rows: list[dict[str, int | str]] = []
    for index, symbol in enumerate(cfg.symbols):
        clean = _clean_series(cfg, index)
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, index, 1]))
        injected, found = _inject(clean.frame, cfg, index, rng)
        frames.append(injected)
        defects.extend(found)
        ts = clean.frame["timestamp"].to_numpy(dtype=np.int64)
        regime_rows.extend(
            {
                "symbol": symbol,
                "start_ts_ms": int(ts[start]),
                "end_ts_ms": int(ts[end]),
                "regime": regime.value,
            }
            for start, end, regime in clean.segments
        )
    # Фреймы склеиваются в порядке конфига; стабильная сортировка держит дубликаты рядом.
    frame = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["timestamp", "symbol"], kind="stable")
        .reset_index(drop=True)
    )
    regimes = (
        pd.DataFrame(regime_rows)
        .sort_values(["symbol", "start_ts_ms"], kind="stable")
        .reset_index(drop=True)
    )
    ordered = tuple(sorted(defects, key=lambda d: (d.symbol, d.timestamp_ms, d.kind.value)))
    return SyntheticDataset(frame=frame, defects=ordered, regimes=regimes, config=cfg)


def _format_frame(dataset: SyntheticDataset) -> pd.DataFrame:
    """Текстовое представление сырого фрейма с фиксированным форматом (детерминированный CSV)."""
    cfg = dataset.config
    frame = dataset.frame
    decimals_by_symbol = dict(zip(cfg.symbols, cfg.price_decimals, strict=True))
    row_decimals = [decimals_by_symbol[s] for s in frame["symbol"]]
    out = pd.DataFrame(index=frame.index)
    for col in RAW_COLUMNS:
        values = frame[col].tolist()
        if col == "symbol":
            out[col] = values
        elif col == "timestamp" or col in RAW_ONLY_COLUMNS:
            out[col] = [f"{int(v)}" for v in values]
        elif col == "rd_value":
            out[col] = [f"{v + 0.0:.{_RD_DECIMALS}f}" for v in values]
        elif col == "volume":
            out[col] = [f"{v + 0.0:.{_VOLUME_DECIMALS}f}" for v in values]
        else:
            out[col] = [f"{v + 0.0:.{d}f}" for v, d in zip(values, row_decimals, strict=True)]
    return out


def _json_text(payload: Mapping[str, object]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def write_fixtures(dataset: SyntheticDataset, out_dir: Path) -> list[Path]:
    """Записать сырой CSV, каталог дефектов и таблицу истинных режимов."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / SAMPLE_FILE
    defects_path = out_dir / DEFECTS_FILE
    regimes_path = out_dir / REGIMES_FILE

    csv_text = _format_frame(dataset).to_csv(index=False, lineterminator="\n")
    csv_path.write_bytes(csv_text.encode("utf-8"))

    catalog = {
        "generator": "ms_trend.data.synthetic",
        "seed": dataset.config.seed,
        "config": dataclasses.asdict(dataset.config),
        "defects": [
            {
                "kind": d.kind.value,
                "symbol": d.symbol,
                "timestamp_ms": d.timestamp_ms,
                "details": dict(d.details),
            }
            for d in dataset.defects
        ],
    }
    defects_path.write_bytes(_json_text(catalog).encode("utf-8"))

    regimes_text = dataset.regimes.to_csv(index=False, lineterminator="\n")
    regimes_path.write_bytes(regimes_text.encode("utf-8"))
    return [csv_path, defects_path, regimes_path]


def _iso_utc(ts_ms: int) -> str:
    moment = dt.datetime.fromtimestamp(ts_ms // 1000, tz=dt.UTC)
    return f"{moment:%Y-%m-%dT%H:%M:%S}.{ts_ms % 1000:03d}Z"


def render_defect_table(defects: Sequence[Defect]) -> str:
    """Markdown-таблица каталога дефектов (без завершающего перевода строки)."""
    lines = [
        "| kind | symbol | timestamp_ms | iso_utc | details |",
        "|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {d.kind.value} | {d.symbol} | {d.timestamp_ms} | {_iso_utc(d.timestamp_ms)} | "
        f"{', '.join(f'{k}={v}' for k, v in sorted(d.details.items())) or '-'} |"
        for d in defects
    )
    return "\n".join(lines)


def extract_defect_block(text: str) -> str:
    """Вернуть таблицу между маркерами README (без самих маркеров и крайних переводов строк)."""
    match = _BLOCK_RE.search(text)
    if match is None:
        raise ValueError("defect markers not found")
    return match.group(0)[len(DEFECTS_BEGIN) : -len(DEFECTS_END)].strip("\n")


def replace_defect_block(text: str, table: str) -> str:
    """Заменить в ``text`` только блок между маркерами на ``table``."""
    if _BLOCK_RE.search(text) is None:
        raise ValueError("defect markers not found")
    block = f"{DEFECTS_BEGIN}\n{table}\n{DEFECTS_END}"
    return _BLOCK_RE.sub(lambda _: block, text, count=1)
