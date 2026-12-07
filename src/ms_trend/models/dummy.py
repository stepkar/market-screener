"""Constant-probability direction model used for plumbing, tests and the demo artifact."""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self

import numpy as np

from ms_trend.core.errors import ArtifactError
from ms_trend.core.types import DirectionState, Task, Timeframe, class_names
from ms_trend.models.artifact import (
    CALIBRATOR_NAME,
    FEATURE_SCHEMA_NAME,
    LABEL_DEFINITION_NAME,
    METRICS_NAME,
    MODEL_FILES,
    POSTPROCESS_NAME,
    write_artifact,
)
from ms_trend.service.contract import DS_ENVELOPE_VERSION, MS_RESULT_VERSION

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

DUMMY_FORMAT: Final = "dummy-json"
DUMMY_MODEL_FILE: Final = MODEL_FILES[DUMMY_FORMAT]
DEFAULT_PROBS: Final[tuple[float, float, float]] = (0.25, 0.5, 0.25)
_SUM_TOL: Final = 1e-6
_GIT_SHA_RE: Final = re.compile(r"^[0-9a-f]{40}$")
_GIT_TIMEOUT_S: Final = 5.0
_DEFAULT_FEATURE_SCHEMA: Final[Mapping[str, object]] = {"version": "dummy-0", "features": []}
_DEFAULT_POSTPROCESS: Final[Mapping[str, object]] = {
    "smoothing": "none",
    "k": 1,
    "tau_conf": 0.0,
    "n_confirm": 1,
}


class DummyDirectionModel:
    """Predicts the same class probabilities for every row; classes ``(-1, 0, 1)``."""

    def __init__(self, probs: tuple[float, float, float] = DEFAULT_PROBS) -> None:
        values = tuple(float(p) for p in probs)
        if len(values) != len(DirectionState):
            msg = "probs must have exactly 3 entries"
            raise ValueError(msg)
        if not all(math.isfinite(p) and p >= 0.0 for p in values):
            msg = "probs must be finite and non-negative"
            raise ValueError(msg)
        if abs(sum(values) - 1.0) > _SUM_TOL:
            msg = "probs must sum to 1"
            raise ValueError(msg)
        self._probs: tuple[float, float, float] = (values[0], values[1], values[2])

    @property
    def probs(self) -> tuple[float, float, float]:
        """Constant probabilities in the order of ``classes_``."""
        return self._probs

    @property
    def task(self) -> Task:
        """Task this model serves."""
        return Task.DIRECTION_STATE

    @property
    def classes_(self) -> tuple[int, ...]:
        """Class codes, in the column order of ``predict_proba``."""
        return tuple(int(c) for c in sorted(DirectionState))

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803  # sklearn convention
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """No-op; returns self."""
        return self

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:  # noqa: N803  # sklearn convention
        """Constant rows of shape ``(len(X), 3)``."""
        return np.tile(np.asarray(self._probs, dtype=np.float32), (len(X), 1))

    def to_bytes(self) -> bytes:
        """Canonical JSON encoding of the model."""
        text = json.dumps(
            {"format": DUMMY_FORMAT, "probs": list(self._probs)}, sort_keys=True, indent=2
        )
        return f"{text}\n".encode()

    def save(self, path: Path) -> None:
        """Write ``model.dummy.json`` into the directory ``path`` (created if missing)."""
        path.mkdir(parents=True, exist_ok=True)
        (path / DUMMY_MODEL_FILE).write_bytes(self.to_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> Self:
        """Parse the JSON encoding produced by ``to_bytes``; JSON only."""
        try:
            raw: object = json.loads(data.decode("utf-8"))
        except ValueError as exc:
            msg = f"{DUMMY_MODEL_FILE}: invalid JSON: {exc}"
            raise ArtifactError(msg) from exc
        if not isinstance(raw, dict) or raw.get("format") != DUMMY_FORMAT:
            msg = f"{DUMMY_MODEL_FILE}: unexpected format"
            raise ArtifactError(msg)
        probs = raw.get("probs")
        if not isinstance(probs, list) or len(probs) != len(DirectionState):
            msg = f"{DUMMY_MODEL_FILE}: probs must be a list of 3 numbers"
            raise ArtifactError(msg)
        try:
            return cls((float(probs[0]), float(probs[1]), float(probs[2])))
        except (TypeError, ValueError) as exc:
            msg = f"{DUMMY_MODEL_FILE}: invalid probs: {exc}"
            raise ArtifactError(msg) from exc

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read ``model.dummy.json`` from the directory ``path``; JSON only."""
        try:
            data = (path / DUMMY_MODEL_FILE).read_bytes()
        except OSError as exc:
            msg = f"cannot read {DUMMY_MODEL_FILE} in {path}: {exc}"
            raise ArtifactError(msg) from exc
        return cls.from_bytes(data)


def _git_sha() -> str:
    try:
        proc = subprocess.run(  # fixed argv, no user input
            ["git", "rev-parse", "HEAD"],  # noqa: S607  # git from PATH is intended
            capture_output=True,
            text=True,
            check=False,
            timeout=_GIT_TIMEOUT_S,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and _GIT_SHA_RE.fullmatch(sha) else "unknown"


def _json_bytes(obj: object) -> bytes:
    return f"{json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False)}\n".encode()


def make_dummy_artifact(
    artifacts_dir: Path,
    *,
    probs: tuple[float, float, float] = DEFAULT_PROBS,
    created_at: dt.datetime | None = None,
    feature_schema: Mapping[str, object] | None = None,
) -> Path:
    """Write a dummy ``direction_state/1m`` artifact and return its directory.

    Same inputs and ``created_at`` produce byte-identical files and the same version.
    """
    model = DummyDirectionModel(probs)
    stamp = created_at or dt.datetime.now(dt.UTC).replace(microsecond=0)
    schema = dict(_DEFAULT_FEATURE_SCHEMA if feature_schema is None else feature_schema)
    schema_version = str(schema.get("version", "dummy-0"))
    label_definition = {"version": "dummy-0"}
    calibration = {"method": "identity"}
    names = class_names(DirectionState)
    payload = {
        DUMMY_MODEL_FILE: model.to_bytes(),
        CALIBRATOR_NAME: _json_bytes(calibration),
        POSTPROCESS_NAME: _json_bytes(_DEFAULT_POSTPROCESS),
        FEATURE_SCHEMA_NAME: _json_bytes(schema),
        LABEL_DEFINITION_NAME: _json_bytes(label_definition),
        METRICS_NAME: _json_bytes({}),
    }
    manifest_fields: dict[str, object] = {
        "model_name": "dummy-direction",
        "task": Task.DIRECTION_STATE,
        "timeframe": Timeframe.M1,
        "created_at": stamp,
        "code_version": _git_sha(),
        "training_env": {
            "python": platform.python_version(),
            "lightgbm": None,
            "platform": platform.platform(),
        },
        "data": {
            "dataset_manifest_sha256": None,
            "derived_manifest_ids": [],
            "periods": {"train": None, "val": None, "test": None},
        },
        "feature_schema": {"version": schema_version},
        "label_definition": label_definition,
        "classes": {str(int(c)): c.name for c in sorted(DirectionState)},
        "output_mapping": {name: name for name in names},
        "params": {"probs": list(model.probs)},
        "calibration": calibration,
        "postprocess": dict(_DEFAULT_POSTPROCESS),
        "metrics_summary": {},
        "compat": {
            "result_contract_version": MS_RESULT_VERSION,
            "ds_contract_version": DS_ENVELOPE_VERSION,
        },
        "model_format": DUMMY_FORMAT,
    }
    return write_artifact(artifacts_dir, manifest_fields=manifest_fields, payload=payload)
