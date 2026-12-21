"""``manifests/split-manifest.json``: замороженный сплит.

Коммитится ДО первого запуска обучения на реальных данных — дата коммита служит подтверждением.
Манифест хранит абсолютные границы (мс и ISO), правила purge и embargo, walk-forward фолды,
число примеров по частям, классам и символам, хеши конфигов и входных манифестов, ``frozen_at``
и ``code_version``. Повторная заморозка с другими параметрами запрещена без ``force``;
идентичная заморозка ничего не меняет (исходный ``frozen_at`` сохраняется).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from ms_trend.core.config import config_hash
from ms_trend.data.dataset_manifest import iso_utc_ms
from ms_trend.data.derived_manifest import sha256_file
from ms_trend.data.splits import SplitError, to_ms
from ms_trend.labels.direction_state import CLASS_NAMES

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping

    import pandas as pd

    from ms_trend.core.config import DirectionStateLabelerConfig, SplitConfig
    from ms_trend.data.splits import ExampleSet, Selection, SplitResult

MANIFEST_VERSION: Final = 1
DEFAULT_MANIFEST_PATH: Final = Path("manifests/split-manifest.json")
_MANIFEST_MODE: Final = 0o644
PURGE_RULE: Final = "label_available_ts + margin > interval_end  (strict: == end is kept)"
EMBARGO_RULE: Final = "timestamp in [interval_start, interval_start + embargo_bars minutes)"


class SplitNotFrozenError(SplitError):
    """Нет (валидного) манифеста сплита: сплит не заморожен."""


class SplitAlreadyFrozenError(SplitError):
    """Уже заморожен другой сплит; ``--force`` перезамораживает его."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Instant(_Frozen):
    """Момент времени в epoch ms и ISO-8601 UTC."""

    ms: int
    iso: str


class Interval(_Frozen):
    """Полуинтервал ``[start, end)``; ``None`` — открытая граница."""

    start: Instant | None
    end: Instant | None


class Counts(_Frozen):
    """Примеры после purge/embargo, число отброшенных каждым правилом и баланс классов."""

    examples: int
    purged: int
    embargoed: int
    classes: dict[str, int]


class PartCounts(Counts):
    """``Counts`` плюс распределение примеров по символам."""

    symbols: dict[str, int]


class PartInfo(_Frozen):
    """Одна часть сплита (train / val / test)."""

    interval: Interval
    embargo_until: Instant | None
    counts: PartCounts


class FoldPart(_Frozen):
    """Train- или val-сторона фолда."""

    interval: Interval
    embargo_until: Instant | None
    counts: Counts


class FoldInfo(_Frozen):
    """Один walk-forward фолд."""

    index: int
    train: FoldPart
    val: FoldPart


class BoundariesInfo(_Frozen):
    """Календарные границы, общие для всех символов."""

    mode: Literal["dates", "fractions"]
    data_start: Instant
    data_end: Instant
    train_end: Instant
    val_end: Instant
    test_start: Instant


class PurgeInfo(_Frozen):
    """Правило purge и его размер."""

    rule: str
    bars: int
    labeler_bars: int
    margin_ms: int


class EmbargoInfo(_Frozen):
    """Правило embargo и его размер."""

    rule: str
    bars: int
    ms: int


class SplitManifest(_Frozen):
    """Замороженный сплит, версия 1."""

    manifest_version: Literal[1]
    task: str
    timeframe: str
    frozen_at: str
    code_version: str
    boundaries: BoundariesInfo
    purge: PurgeInfo
    embargo: EmbargoInfo
    parts: dict[str, PartInfo]
    folds: list[FoldInfo]
    fold_unit: Literal["day", "time"]
    n_folds: int
    examples: dict[str, int]
    configs: dict[str, str]
    inputs: dict[str, str | None]
    universe_symbols: int | None
    supersedes: dict[str, str] | None = None


def _instant(ms: int) -> Instant:
    return Instant(ms=ms, iso=iso_utc_ms(ms))


def _interval(start: int | None, end: int | None) -> Interval:
    return Interval(
        start=None if start is None else _instant(start),
        end=None if end is None else _instant(end),
    )


def _classes(labels: np.ndarray[Any, Any]) -> dict[str, int]:
    if labels.size and (labels.min() < min(CLASS_NAMES) or labels.max() > max(CLASS_NAMES)):
        raise SplitError(f"labels outside the classes {sorted(CLASS_NAMES)}")
    counts = np.bincount(labels.astype(np.int64) + 1, minlength=len(CLASS_NAMES))
    return {CLASS_NAMES[code]: int(counts[code + 1]) for code in sorted(CLASS_NAMES)}


def _counts(frame: pd.DataFrame, selection: Selection) -> Counts:
    labels = frame["label"].to_numpy()[selection.mask]
    return Counts(
        examples=int(selection.mask.sum()),
        purged=selection.purged,
        embargoed=selection.embargoed,
        classes=_classes(labels),
    )


def _by_symbol(frame: pd.DataFrame, selection: Selection) -> dict[str, int]:
    symbols = frame["symbol"].astype("category")
    names = symbols.cat.categories
    counts = np.bincount(symbols.cat.codes.to_numpy()[selection.mask], minlength=len(names))
    return {str(name): int(n) for name, n in zip(names, counts, strict=True) if n}


def _embargo_until(start: int | None, embargo_ms: int) -> Instant | None:
    return None if start is None else _instant(start + embargo_ms)


def build_split_manifest(  # noqa: PLR0913
    examples: ExampleSet,
    split: SplitResult,
    cfg: SplitConfig,
    labeler: DirectionStateLabelerConfig,
    *,
    frozen_at: dt.datetime,
    code_version: str,
    inputs: Mapping[str, str | None],
    universe_symbols: int | None = None,
) -> SplitManifest:
    """Описать ``split`` (построенный из ``examples``) в виде манифеста; все части непустые."""
    frame, cut, emb = examples.frame, split.boundaries, split.embargo_ms
    ranges = {
        "train": (None, cut.train_end_ms),
        "val": (cut.train_end_ms, cut.val_end_ms),
        "test": (cut.val_end_ms, None),
    }
    parts = {}
    for name, (start, end) in ranges.items():
        selection = split.parts[name]
        base = _counts(frame, selection)
        if base.examples == 0:
            raise SplitError(f"{name} has no examples after purge and embargo")
        parts[name] = PartInfo(
            interval=_interval(start, end),
            embargo_until=_embargo_until(start, emb),
            counts=PartCounts(**base.model_dump(), symbols=_by_symbol(frame, selection)),
        )
    folds = []
    for fs in split.folds:
        sides = {}
        for side, selection, start, end in (
            ("train", fs.train, None, fs.fold.val_start_ms),
            ("val", fs.val, fs.fold.val_start_ms, fs.fold.val_end_ms),
        ):
            counts = _counts(frame, selection)
            if counts.examples == 0:
                raise SplitError(f"fold {fs.fold.index} {side} has no examples")
            sides[side] = FoldPart(
                interval=_interval(start, end),
                embargo_until=_embargo_until(start, emb),
                counts=counts,
            )
        folds.append(FoldInfo(index=fs.fold.index, **sides))
    return SplitManifest(
        manifest_version=MANIFEST_VERSION,
        task="direction_state",
        timeframe="1m",
        frozen_at=iso_utc_ms(to_ms(frozen_at)),
        code_version=code_version,
        boundaries=BoundariesInfo(
            mode=cut.mode,
            data_start=_instant(cut.data_start_ms),
            data_end=_instant(cut.data_end_ms),
            train_end=_instant(cut.train_end_ms),
            val_end=_instant(cut.val_end_ms),
            test_start=_instant(cut.val_end_ms),
        ),
        purge=PurgeInfo(
            rule=PURGE_RULE,
            bars=split.purge_bars,
            labeler_bars=labeler.purge_bars,
            margin_ms=split.purge_margin_ms,
        ),
        embargo=EmbargoInfo(rule=EMBARGO_RULE, bars=cfg.embargo_bars, ms=emb),
        parts=parts,
        folds=folds,
        fold_unit=split.fold_unit,
        n_folds=cfg.n_folds,
        examples={
            "sampled": examples.sampled,
            "label_undefined": examples.label_undefined,
            "defined": len(frame),
            "in_split": int(sum(p.counts.examples for p in parts.values())),
        },
        configs={"split": config_hash(cfg), "labeler": config_hash(labeler)},
        inputs=dict(inputs),
        universe_symbols=universe_symbols,
    )


def input_digests(**paths: Path | None) -> dict[str, str | None]:
    """SHA-256 каждого переданного входного файла (``None``, если путь не задан)."""
    return {name: None if p is None else sha256_file(p) for name, p in sorted(paths.items())}


def split_manifest_json(manifest: SplitManifest) -> str:
    """Каноничный JSON: отсортированные ключи, отступ 2 пробела, перевод строки в конце."""
    data = manifest.model_dump(mode="json")
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def read_split_manifest(path: Path) -> SplitManifest:
    """Загрузить замороженный сплит; ``SplitNotFrozenError``, если файла нет или он битый."""
    if not path.is_file():
        msg = f"split is not frozen: {path} not found (run `ms-trend split freeze`)"
        raise SplitNotFrozenError(msg)
    try:
        return SplitManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError) as exc:
        raise SplitNotFrozenError(f"cannot read split manifest {path}: {exc}") from exc


def _fingerprint(manifest: SplitManifest) -> str:
    stable = manifest.model_copy(update={"frozen_at": "", "code_version": "", "supersedes": None})
    return split_manifest_json(stable)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        Path(tmp_name).chmod(_MANIFEST_MODE)
        Path(tmp_name).replace(path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def freeze_manifest(
    manifest: SplitManifest, path: Path, *, force: bool = False
) -> Literal["written", "unchanged", "replaced"]:
    """Записать ``manifest``; запрещает замену другого замороженного сплита без ``force``.

    Идентичный сплит (те же границы, правила, фолды, счётчики, конфиги и входы; без учёта
    ``frozen_at`` и ``code_version``) оставляет файл нетронутым. Принудительная замена сохраняет
    данные заменённого сплита в ``supersedes`` (в том числе поверх нечитаемого файла). Инструмент
    однопользовательский: файловая блокировка не используется.
    """
    if not path.exists():
        _atomic_write(path, split_manifest_json(manifest))
        return "written"
    try:
        existing: SplitManifest | None = read_split_manifest(path)
    except SplitNotFrozenError:
        if not force:
            raise
        existing = None  # нечитаемый файл: заменить можно только с --force
    if existing is not None:
        if _fingerprint(existing) == _fingerprint(manifest):
            return "unchanged"
        if not force:
            raise SplitAlreadyFrozenError(
                f"{path} already holds a different frozen split (frozen {existing.frozen_at}); "
                "pass --force to freeze again with other parameters"
            )
    previous = {
        "frozen_at": "unreadable" if existing is None else existing.frozen_at,
        "code_version": "unknown" if existing is None else existing.code_version,
        "sha256": sha256_file(path),
    }
    _atomic_write(path, split_manifest_json(manifest.model_copy(update={"supersedes": previous})))
    return "replaced"


def check_manifest(manifest: SplitManifest, path: Path) -> None:
    """``SplitNotFrozenError`` / ``SplitError``, если в ``path`` лежит не этот сплит.

    Сравнивает всё, кроме ``frozen_at``, ``code_version``, ``supersedes`` и ``inputs``: хеши
    входов относятся к производным манифестам, содержащим время создания, поэтому пересборка на
    тех же данных изменит их, тогда как сам сплит (границы, правила, фолды, счётчики, хеши
    конфигов) остаётся прежним. Ничего не записывает.
    """
    existing = read_split_manifest(path)
    ignored: dict[str, Any] = {
        "frozen_at": "",
        "code_version": "",
        "supersedes": None,
        "inputs": {},
    }
    frozen = existing.model_copy(update=ignored).model_dump(mode="json")
    rebuilt = manifest.model_copy(update=ignored).model_dump(mode="json")
    differing = sorted(key for key in frozen if frozen[key] != rebuilt.get(key))
    if differing:
        raise SplitError(
            f"the split rebuilt from the current data differs from the frozen {path} in: "
            f"{', '.join(differing)}"
        )


def verify_split_config(manifest: SplitManifest, cfg: SplitConfig) -> None:
    """Бросить ``SplitError``, если ``cfg`` отличается от конфига, с которым заморожен сплит."""
    if config_hash(cfg) != manifest.configs["split"]:
        raise SplitError("split config changed after the freeze: it no longer matches the manifest")
