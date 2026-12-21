"""Календарный сплит, purge, embargo и walk-forward фолды.

Единый календарь для всех символов. Границы задаются в абсолютных UTC миллисекундах (``train_end``,
``val_end``) из ``configs/split.yaml`` либо, для фикстур, как доли временного диапазона примеров.
Части — полуинтервалы: train ``[data start, train_end)``, val ``[train_end, val_end)``, test
``[val_end, inf)``.

*Пример* — пара ``(symbol, timestamp)``: окно сэмплера, заканчивающееся в ``timestamp``, с
определённой меткой. Для любого интервала ``[S, E)``, кроме самого первого:

* **Embargo.** Отбрасываются примеры, чей ``timestamp`` попадает в первые ``embargo_bars``
  календарных минут интервала: ``[S, S + embargo_bars * 60 s)``. Измеряется во времени от
  календарного начала ``S``, а не в строках символа: если у инструмента там gap, он потеряет
  меньше строк, но не больше. Первый интервал сплита (train, train фолда) не имеет embargo.
* **Purge** (для каждого интервала с правым концом ``E``). Отбрасываются примеры с
  ``label_available_ts + margin > E``. Неравенство строгое: пример с ``label_available_ts == E``
  остаётся. ``label_available_ts`` — это close последнего бара, который читает разметчик, что
  совпадает с open бара, начинающегося в ``E``; такая метка использует только бары, открывшиеся до
  ``E``, и не заглядывает в следующий интервал. На миллисекунду позже — уже заглядывала бы. При
  ``label_available_ts = ts + (H + m) * 60 s`` отбрасываются последние ``H + m - 1`` календарных
  баров перед ``E`` (``DirectionStateLabelerConfig.purge_bars``). При нестрогом ``>=`` отпал бы
  ещё один бар, но с embargo на практике разницы нет. ``margin`` равен
  ``(SplitConfig.purge_bars - labeler purge_bars) * 60 s``, если конфиг требует больший purge,
  иначе 0.

Walk-forward: ``n_folds`` расширяющихся фолдов внутри ``[data start, val_end)``. UTC-дни, в
которые есть примеры, делятся на ``n_folds + 1`` равных блоков по ``days // (n_folds + 1)`` дней
(остаток добавляется к первому, только обучающему блоку); фолд ``k`` валидируется на блоке
``k + 1`` и обучается на всём, что было раньше. Если дней меньше ``n_folds + 1`` (фикстуры),
выполняется откат к ``n_folds + 1`` равным отрезкам времени (``fold_unit == "time"``). Фолды
подчиняются тем же правилам embargo и purge и заканчиваются не позже ``val_end``, то есть никогда
не затрагивают test.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import pandas as pd

from ms_trend.core.errors import ConfigError, DataValidationError, LeakageError, MarketScreenerError
from ms_trend.data.clean import read_clean, symbol_filename
from ms_trend.data.derived_manifest import read_derived_manifest, verify_outputs
from ms_trend.data.sampling import MINUTE_MS, build_sample_index

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from pathlib import Path

    from ms_trend.core.config import SplitConfig
    from ms_trend.data.sampling import SampleIndex

DAY_MS: Final = 86_400_000
LABELS_ROLE: Final = "labels"
EXAMPLE_COLUMNS: Final = ("symbol", "timestamp", "label", "label_available_ts")
_FRAC_EPS: Final = 1e-9  # точная десятичная доля не должна округляться вниз на минуту раньше
_EPOCH: Final = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)

Array = np.ndarray[Any, Any]


class SplitError(MarketScreenerError):
    """Сплит нельзя построить или он нарушает одно из своих правил."""


def to_ms(moment: dt.datetime) -> int:
    """Epoch milliseconds для tz-aware datetime (точная целочисленная арифметика)."""
    if moment.tzinfo is None:
        raise SplitError(f"naive datetime {moment}: boundaries must be timezone-aware UTC")
    return (moment - _EPOCH) // dt.timedelta(milliseconds=1)


# ------------------------------------------------------------------ примеры


@dataclass(frozen=True, eq=False)
class ExampleSet:
    """Примеры ``(symbol, timestamp ms, label, label_available_ts ms)`` и счётчики отбрасывания."""

    frame: pd.DataFrame
    sampled: int
    label_undefined: int


def _ms(column: pd.Series) -> Array:
    if pd.api.types.is_datetime64_any_dtype(column):
        return np.asarray(pd.DatetimeIndex(column).as_unit("ms").asi8, dtype=np.int64)
    return np.asarray(column.to_numpy(), dtype=np.int64)


def build_examples(
    index: SampleIndex,
    labels: Mapping[str, pd.DataFrame],
    *,
    symbols: Collection[str] | None = None,
) -> ExampleSet:
    """Окна сэмплера ∩ определённые метки ∩ ``symbols`` (``None`` = все символы сэмплера).

    ``labels[symbol]`` — результат ``build_direction_labels``; его ``timestamp`` обязан покрывать
    каждый таймстемп сэмплера для данного символа. Строки отсортированы по символу и времени.
    """
    names = sorted(index.symbols if symbols is None else set(symbols))
    missing = [s for s in names if s not in index.symbols or s not in labels]
    if missing:
        raise DataValidationError(f"no clean bars or labels for symbols: {missing[:10]}")
    codes: list[Array] = []
    parts: dict[str, list[Array]] = {"timestamp": [], "label": [], "label_available_ts": []}
    sampled = undefined = 0
    for code, symbol in enumerate(names):
        windows = index.symbols[symbol]
        if windows.timestamps.size == 0:
            continue
        frame = labels[symbol]
        label_ts = _ms(frame["timestamp"])
        pos = np.searchsorted(label_ts, windows.timestamps)
        pos_c = np.minimum(pos, max(label_ts.size - 1, 0))
        if label_ts.size == 0 or (label_ts[pos_c] != windows.timestamps).any():
            raise DataValidationError(f"{symbol}: labels do not cover every sampler timestamp")
        defined = frame["label"].notna().to_numpy()[pos]
        sampled += int(windows.timestamps.size)
        undefined += int((~defined).sum())
        row = pos[defined]
        count = int(defined.sum())
        codes.append(np.full(count, code, dtype=np.int32))
        parts["timestamp"].append(windows.timestamps[defined])
        parts["label"].append(frame["label"].fillna(0).to_numpy(dtype="int8")[row])
        parts["label_available_ts"].append(_ms(frame["label_available_ts"])[row])
    empty = {"timestamp": np.int64, "label": np.int8, "label_available_ts": np.int64}
    columns = {
        key: np.concatenate(values) if values else np.empty(0, dtype=empty[key])
        for key, values in parts.items()
    }
    symbol_col = pd.Categorical.from_codes(
        np.concatenate(codes) if codes else np.empty(0, dtype=np.int32), categories=pd.Index(names)
    )
    frame = pd.DataFrame({"symbol": symbol_col, **columns})
    return ExampleSet(frame=frame, sampled=sampled, label_undefined=undefined)


def read_label_frames(
    labels_dir: Path, *, manifest: Path | None = None, symbols: Collection[str] | None = None
) -> dict[str, pd.DataFrame]:
    """Загрузить Parquet-файлы разметки; с ``manifest`` сначала проверяется SHA-256 каждого."""
    if not labels_dir.is_dir():
        raise DataValidationError(f"labels directory not found: {labels_dir}")
    if manifest is not None:
        verify_outputs(read_derived_manifest(manifest), labels_dir)
    if symbols is None:
        paths = sorted(labels_dir.glob("*.parquet"))
    else:
        paths = [labels_dir / symbol_filename(s) for s in sorted(set(symbols))]
        absent = [p.name for p in paths if not p.is_file()]
        if absent:
            raise DataValidationError(f"missing label files in {labels_dir}: {absent[:10]}")
    frames = {}
    for path in paths:
        frame = pd.read_parquet(path)
        if frame.empty:
            raise DataValidationError(f"empty label file {path}")
        frames[str(frame["symbol"].iloc[0])] = frame
    return frames


def prepare_examples(
    clean_dir: Path,
    labels_dir: Path,
    *,
    clean_manifest: Path | None = None,
    labels_manifest: Path | None = None,
    symbols: Collection[str] | None = None,
) -> ExampleSet:
    """clean-v1 → сэмплер → ``build_examples`` с сохранённой разметкой (опционально по юниверсу)."""
    wanted = None if symbols is None else sorted(symbols)
    clean = read_clean(clean_dir, manifest=clean_manifest, symbols=wanted)
    labels = read_label_frames(labels_dir, manifest=labels_manifest, symbols=clean)
    return build_examples(build_sample_index(clean), labels, symbols=symbols)


# ------------------------------------------------------------------ границы


@dataclass(frozen=True)
class Boundaries:
    """Календарные границы, общие для всех символов (UTC epoch ms)."""

    mode: Literal["dates", "fractions"]
    data_start_ms: int
    data_end_ms: int  # таймстемп последнего примера + 1 минута
    train_end_ms: int
    val_end_ms: int  # = начало test


def resolve_boundaries(cfg: SplitConfig, ts_min: int, ts_max: int) -> Boundaries:
    """Абсолютные границы из ``cfg`` (даты или доли от ``[ts_min, ts_max + 1 мин)``)."""
    data_end = ts_max + MINUTE_MS
    if cfg.train_end is not None and cfg.val_end is not None:
        mode: Literal["dates", "fractions"] = "dates"
        train_end, val_end = to_ms(cfg.train_end), to_ms(cfg.val_end)
        if train_end % MINUTE_MS or val_end % MINUTE_MS:
            raise SplitError("train_end and val_end must be whole minutes")
    else:
        mode = "fractions"
        minutes = (data_end - ts_min) // MINUTE_MS
        train_end = ts_min + math.floor(cfg.train_frac * minutes + _FRAC_EPS) * MINUTE_MS
        val_end = (
            ts_min + math.floor((cfg.train_frac + cfg.val_frac) * minutes + _FRAC_EPS) * MINUTE_MS
        )
    if val_end >= data_end:
        raise SplitError(
            f"val_end {val_end} is not before the end of the data: test would be empty"
        )
    if not ts_min < train_end < val_end:
        raise SplitError(
            f"boundaries leave train empty or unordered: data starts {ts_min}, "
            f"train_end {train_end}, val_end {val_end}"
        )
    return Boundaries(mode, ts_min, data_end, train_end, val_end)


@dataclass(frozen=True)
class Fold:
    """Walk-forward фолд: train ``[data start, val_start)``, val ``[val_start, val_end)``."""

    index: int
    val_start_ms: int
    val_end_ms: int


def make_folds(
    timestamps: Array, *, n_folds: int, val_end_ms: int
) -> tuple[tuple[Fold, ...], Literal["day", "time"]]:
    """Расширяющиеся фолды по примерам до ``val_end_ms`` (подробнее см. докстринг модуля)."""
    pool = timestamps[timestamps < val_end_ms]
    if pool.size == 0:
        raise SplitError("no examples before val_end: cannot build folds")
    days = np.unique(pool // DAY_MS)
    unit: Literal["day", "time"]
    if days.size >= n_folds + 1:
        unit = "day"
        block = days.size // (n_folds + 1)
        first = days.size - n_folds * block
        starts = [int(days[first + k * block]) * DAY_MS for k in range(n_folds)]
    else:
        unit = "time"
        t0 = int(pool.min())
        chunk = (val_end_ms - t0) // (n_folds + 1) // MINUTE_MS * MINUTE_MS
        if chunk < MINUTE_MS:
            raise SplitError(f"train+val too short for {n_folds} folds")
        starts = [t0 + (k + 1) * chunk for k in range(n_folds)]
    ends = [*starts[1:], val_end_ms]
    return tuple(Fold(k, s, e) for k, (s, e) in enumerate(zip(starts, ends, strict=True))), unit


# ------------------------------------------------------------------ отбор


@dataclass(frozen=True, eq=False)
class Selection:
    """Примеры одного интервала после purge и embargo и число отброшенных каждым правилом."""

    mask: Array
    purged: int
    embargoed: int


def select_interval(  # noqa: PLR0913
    timestamps: Array,
    available: Array,
    *,
    start: int | None,
    end: int | None,
    embargo_ms: int,
    purge_margin_ms: int = 0,
) -> Selection:
    """Примеры из ``[start, end)``; ``None`` — открытая граница (без embargo / purge на ней).

    Сначала purge (``available + margin > end``, строго), затем embargo (``ts < start + embargo``).
    """
    inside = np.ones(timestamps.shape, dtype=bool)
    if start is not None:
        inside &= timestamps >= start
    purged = np.zeros(timestamps.shape, dtype=bool)
    if end is not None:
        inside &= timestamps < end
        purged = inside & (available + purge_margin_ms > end)
    embargoed = np.zeros(timestamps.shape, dtype=bool)
    if start is not None:
        embargoed = inside & ~purged & (timestamps < start + embargo_ms)
    return Selection(
        mask=inside & ~purged & ~embargoed,
        purged=int(purged.sum()),
        embargoed=int(embargoed.sum()),
    )


@dataclass(frozen=True, eq=False)
class FoldSplit:
    """Маски одного фолда поверх таблицы примеров."""

    fold: Fold
    train: Selection
    val: Selection


@dataclass(frozen=True, eq=False)
class SplitResult:
    """Границы и выборки по частям и фолдам поверх таблицы примеров."""

    boundaries: Boundaries
    parts: Mapping[str, Selection]  # train, val, test
    folds: tuple[FoldSplit, ...]
    fold_unit: Literal["day", "time"]
    embargo_ms: int
    purge_margin_ms: int
    purge_bars: int  # эффективный: календарные бары до конца интервала с неизвестной меткой


def _columns(frame: pd.DataFrame) -> tuple[Array, Array]:
    missing = [c for c in EXAMPLE_COLUMNS if c not in frame.columns]
    if missing:
        raise SplitError(f"examples lack columns {missing}")
    return (
        np.asarray(frame["timestamp"].to_numpy(), dtype=np.int64),
        np.asarray(frame["label_available_ts"].to_numpy(), dtype=np.int64),
    )


def build_split(frame: pd.DataFrame, cfg: SplitConfig, *, labeler_purge_bars: int) -> SplitResult:
    """Разбить ``frame`` (см. ``build_examples``) на train / val / test и walk-forward фолды."""
    ts, avail = _columns(frame)
    if ts.size == 0:
        raise SplitError("no examples to split")
    if cfg.purge_bars is not None and cfg.purge_bars < labeler_purge_bars:
        raise ConfigError(
            f"split purge_bars {cfg.purge_bars} is below the labeler's {labeler_purge_bars}"
        )
    purge_bars = labeler_purge_bars if cfg.purge_bars is None else cfg.purge_bars
    margin = (purge_bars - labeler_purge_bars) * MINUTE_MS
    embargo = cfg.embargo_bars * MINUTE_MS
    bounds = resolve_boundaries(cfg, int(ts.min()), int(ts.max()))

    def select(start: int | None, end: int | None) -> Selection:
        return select_interval(
            ts, avail, start=start, end=end, embargo_ms=embargo, purge_margin_ms=margin
        )

    parts = {
        "train": select(None, bounds.train_end_ms),
        "val": select(bounds.train_end_ms, bounds.val_end_ms),
        "test": select(bounds.val_end_ms, None),
    }
    folds, unit = make_folds(ts, n_folds=cfg.n_folds, val_end_ms=bounds.val_end_ms)
    fold_splits = tuple(
        FoldSplit(f, select(None, f.val_start_ms), select(f.val_start_ms, f.val_end_ms))
        for f in folds
    )
    result = SplitResult(bounds, parts, fold_splits, unit, embargo, margin, purge_bars)
    verify_split(frame, result)
    return result


def verify_split(frame: pd.DataFrame, split: SplitResult) -> None:
    """Перепроверить правила по сырым колонкам; ``LeakageError`` на первом нарушении."""
    ts, avail = _columns(frame)
    cut, margin, emb = split.boundaries, split.purge_margin_ms, split.embargo_ms

    def check(name: str, mask: Array, start: int | None, end: int | None) -> None:
        t, a = ts[mask], avail[mask]
        if start is not None and t.size and t.min() < start + emb:
            raise LeakageError(f"{name}: example inside the embargo after {start}")
        if end is not None and t.size and (t.max() >= end or a.max() + margin > end):
            raise LeakageError(f"{name}: example or its label reaches past {end}")

    check("train", split.parts["train"].mask, None, cut.train_end_ms)
    check("val", split.parts["val"].mask, cut.train_end_ms, cut.val_end_ms)
    check("test", split.parts["test"].mask, cut.val_end_ms, None)
    test = split.parts["test"].mask
    for fs in split.folds:
        name = f"fold {fs.fold.index}"
        check(f"{name} train", fs.train.mask, None, fs.fold.val_start_ms)
        check(f"{name} val", fs.val.mask, fs.fold.val_start_ms, fs.fold.val_end_ms)
        used = fs.train.mask | fs.val.mask
        if (used & test).any():
            raise LeakageError(f"{name} shares examples with test")
        if used.any() and avail[used].max() + margin > cut.val_end_ms:
            raise LeakageError(f"{name}: a label becomes available after test starts")
        if (fs.train.mask & fs.val.mask).any():
            raise LeakageError(f"{name}: train and val overlap")
