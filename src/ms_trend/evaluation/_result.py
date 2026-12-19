"""JSON-safe serialisation shared by all evaluation result dataclasses."""

from __future__ import annotations

import dataclasses
import math
from enum import Enum
from typing import Any

import numpy as np


def to_jsonable(obj: object) -> Any:  # noqa: ANN401, PLR0911
    """Convert nested results to JSON-able objects; NaN/inf become ``None``."""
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
    """Mixin giving frozen result dataclasses a ``to_dict`` method."""

    def to_dict(self) -> dict[str, object]:
        """Return a ``json.dumps``-able dict (no NaN, class keys by name)."""
        out = to_jsonable(self)
        assert isinstance(out, dict)  # noqa: S101
        return out
