"""``manifests/label-definition.json``: контракт разметки для каждой задачи.

Файл хранит ``{"definition_version": 1, "tasks": {"<task>/<tf>": {...}}}``; запись одной
задачи не затрагивает остальные. Внутри только детерминированные данные (кроме
``code_version``), поэтому повторный запуск на тех же входах не меняет файл.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from ms_trend.core.config import DirectionStateLabelerConfig, config_hash
from ms_trend.core.errors import DataValidationError
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.labels.direction_state import CLASS_NAMES, UNDEFINED_REASONS

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFINITION_VERSION: Final = 1
_FILE_MODE: Final = 0o644
DIRECTION_FORMULA: Final = (
    "p_j = ln(C[t+j]/C[t]), j=1..H; r_t = p_H; "
    "sigma_t = std_ddof0 of the W_vol 1-bar log-returns i=t-W_vol+1..t (W_vol+1 closes); "
    "delta_t = max(k*sigma_t*sqrt(H), delta_min_bps/1e4); "
    "BUY_HOLD: r_t >= delta_t and #{p_j>0}/H >= rho and min_j p_j >= -alpha*delta_t; "
    "SELL_HOLD: r_t <= -delta_t and #{p_j<0}/H >= rho and max_j p_j <= alpha*delta_t; "
    "else NEUTRAL. Duration filter: BUY/SELL series shorter than m become NEUTRAL; "
    "<NA> breaks a series, a short series next to <NA> or a segment edge is "
    "<NA>/duration_censored. Everything inside one (symbol, segment_id)."
)
EVENT_TS_RULE: Final = "event_ts = timestamp = open time of bar t (bar closes at ts + 60000 ms)"
AVAILABLE_TS_RULE: Final = (
    "label_available_ts = timestamp + (H + m) * 60000 ms = close of bar t+H+m-1"
)


class LabelDefinition(BaseModel):
    """Контракт разметки для одной задачи и таймфрейма."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task: str
    timeframe: str
    label_version: str
    classes: dict[str, str]
    params: dict[str, Any]
    params_hash: str
    formula: str
    horizon_bars: int
    availability_lag_bars: int
    label_available_offset_ms: int
    purge_bars: int
    event_ts_rule: str
    label_available_ts_rule: str
    undefined_reasons: list[str]
    excluded_counts: dict[str, int]
    class_distribution: dict[str, dict[str, int]]
    signal_barrier_used: Literal[False] = False
    code_version: str


def build_direction_definition(
    cfg: DirectionStateLabelerConfig,
    *,
    timeframe: str = "1m",
    excluded_counts: Mapping[str, int] | None = None,
    class_distribution: Mapping[str, Mapping[str, int]] | None = None,
    code_version: str,
) -> LabelDefinition:
    """Описание меток состояния направления; счётчики по периодам берутся из статистики меток."""
    return LabelDefinition(
        task="direction_state",
        timeframe=timeframe,
        label_version=cfg.label_version,
        classes={str(code): name for code, name in sorted(CLASS_NAMES.items())},
        params=cfg.model_dump(mode="json"),
        params_hash=config_hash(cfg),
        formula=DIRECTION_FORMULA,
        horizon_bars=cfg.horizon,
        availability_lag_bars=cfg.availability_lag_bars,
        label_available_offset_ms=(cfg.horizon + cfg.min_duration) * MINUTE_MS,
        purge_bars=cfg.purge_bars,
        event_ts_rule=EVENT_TS_RULE,
        label_available_ts_rule=AVAILABLE_TS_RULE,
        undefined_reasons=[r.value for r in UNDEFINED_REASONS],
        excluded_counts=dict(excluded_counts or {}),
        class_distribution={k: dict(v) for k, v in (class_distribution or {}).items()},
        code_version=code_version,
    )


def _task_key(definition: LabelDefinition) -> str:
    return f"{definition.task}/{definition.timeframe}"


def _read_tasks(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        tasks = data["tasks"]
        if data["definition_version"] != DEFINITION_VERSION or not isinstance(tasks, dict):
            raise ValueError("unsupported layout")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataValidationError(f"cannot read label definition {path}: {exc}") from exc
    return dict(tasks)


def _comparable(task: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in task.items() if k != "code_version"}


def _validated(key: str, task: Any) -> LabelDefinition:  # noqa: ANN401
    try:
        return LabelDefinition.model_validate(task)
    except ValidationError as exc:
        raise DataValidationError(f"invalid label definition for {key}: {exc}") from exc


def read_label_definition(path: Path, task: str, timeframe: str) -> LabelDefinition:
    """Загрузить описание разметки для ``task``/``timeframe``."""
    key = f"{task}/{timeframe}"
    tasks = _read_tasks(path)
    if key not in tasks:
        raise DataValidationError(f"{path} has no definition for {key}")
    return _validated(key, tasks[key])


def write_label_definition(definition: LabelDefinition, path: Path) -> bool:
    """Вмержить ``definition`` в ``path``; вернуть False, если содержимое не изменилось."""
    tasks = _read_tasks(path)
    key = _task_key(definition)
    new = definition.model_dump(mode="json")
    if key in tasks and _comparable(tasks[key]) == _comparable(new):
        return False
    tasks[key] = new
    text = (
        json.dumps(
            {"definition_version": DEFINITION_VERSION, "tasks": tasks},
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        Path(tmp_name).chmod(_FILE_MODE)
        Path(tmp_name).replace(path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return True
