"""JSON-безопасная сериализация для всех датаклассов результатов оценки."""

from __future__ import annotations

import dataclasses
import math
from enum import Enum
from typing import Any

import numpy as np


def to_jsonable(obj: object) -> Any:  # noqa: ANN401, PLR0911
    """Преобразовать вложенные результаты в JSON-совместимый вид; NaN/inf -> ``None``."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {_key(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, Enum):
        return obj.name
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _key(key: object) -> str:
    if isinstance(key, Enum):
        return key.name
    return str(key)


class Result:
    """Миксин, добавляющий frozen-датаклассам результатов метод ``to_dict``."""

    def to_dict(self) -> dict[str, object]:
        """Вернуть словарь для ``json.dumps`` (без NaN, ключи классов — по имени)."""
        out = to_jsonable(self)
        assert isinstance(out, dict)  # noqa: S101
        return out
