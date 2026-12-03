"""Configuration schemas and YAML loader."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self, cast

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    JsonValue,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from ms_trend.core.errors import ConfigError
from ms_trend.core.types import Device, Profile, Task, Timeframe

if TYPE_CHECKING:
    from collections.abc import Mapping

_EXTENDS_KEY = "extends"


class FrozenModel(BaseModel):
    """Base class for config models: immutable, no unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class PathsConfig(FrozenModel):
    """Filesystem locations."""

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")
    cache_dir: Path = Path("data/cache")
    mlruns_dir: Path = Path("mlruns")


class ComputeConfig(FrozenModel):
    """Thread and device budget."""

    total_threads: Annotated[int, Field(ge=1, le=256)] = 16
    parallel_folds: Annotated[int, Field(ge=1)] = 4
    threads_per_model: Annotated[int, Field(ge=1)] = 4
    device: Device = Device.AUTO

    @model_validator(mode="after")
    def _within_thread_budget(self) -> Self:
        if self.parallel_folds * self.threads_per_model > self.total_threads:
            msg = "parallel_folds * threads_per_model must not exceed total_threads"
            raise ValueError(msg)
        return self


class BaseConfig(FrozenModel):
    """Global settings shared by all tasks."""

    seed: Annotated[int, Field(ge=0)] = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)


class SplitConfig(FrozenModel):
    """Walk-forward split parameters; purge is derived from the labeler lookahead."""

    holdout_fraction: Annotated[float, Field(gt=0.0, lt=0.5)] = 0.2
    n_folds: Annotated[int, Field(ge=2, le=50)] = 8
    embargo: Annotated[int, Field(ge=0)] = 0
    min_train_fraction: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.3


class ForwardReturnLabelerConfig(FrozenModel):
    """Direction labels from the volatility-scaled forward return."""

    kind: Literal["forward_return"] = "forward_return"
    horizon: PositiveInt
    vol_window: Annotated[int, Field(ge=2)]
    k: PositiveFloat

    @property
    def lookahead(self) -> int:
        """Bars of future data needed per label."""
        return self.horizon


class TripleBarrierLabelerConfig(FrozenModel):
    """Direction labels from the triple-barrier method."""

    kind: Literal["triple_barrier"] = "triple_barrier"
    horizon: PositiveInt
    vol_window: Annotated[int, Field(ge=2)]
    k_up: PositiveFloat
    k_down: PositiveFloat

    @property
    def lookahead(self) -> int:
        """Bars of future data needed per label."""
        return self.horizon


class TrendSlopeLabelerConfig(FrozenModel):
    """Direction labels from regression slope t-statistic."""

    kind: Literal["trend_slope"] = "trend_slope"
    window: Annotated[int, Field(ge=3)]
    t_stat_threshold: PositiveFloat
    centered: bool = False

    @property
    def lookahead(self) -> int:
        """Bars of future data needed per label."""
        return self.window // 2 if self.centered else self.window


class ZigZagLabelerConfig(FrozenModel):
    """Reversal labels from an ATR-based zigzag."""

    kind: Literal["zigzag"] = "zigzag"
    atr_window: Annotated[int, Field(ge=2)]
    k_atr: PositiveFloat
    tolerance: Annotated[int, Field(ge=0)]
    max_lookahead: PositiveInt = 500

    @property
    def lookahead(self) -> int:
        """Bars of future data needed per label."""
        return self.max_lookahead


LabelerConfig = Annotated[
    ForwardReturnLabelerConfig
    | TripleBarrierLabelerConfig
    | TrendSlopeLabelerConfig
    | ZigZagLabelerConfig,
    Field(discriminator="kind"),
]


class FeatureBlockConfig(FrozenModel):
    """One feature block and its parameters."""

    name: Annotated[str, Field(min_length=1)]
    params: dict[str, JsonValue] = Field(default_factory=dict)


class ModelSpec(FrozenModel):
    """Model description; composites and ensembles nest via ``children``."""

    kind: Annotated[str, Field(min_length=1)]
    name: str | None = None
    params: dict[str, JsonValue] = Field(default_factory=dict)
    children: tuple[ModelSpec, ...] = ()

    @model_validator(mode="after")
    def _unique_child_names(self) -> Self:
        names = [c.name for c in self.children if c.name is not None]
        if len(set(names)) != len(names):
            msg = "child model names must be unique"
            raise ValueError(msg)
        return self


class TaskConfig(FrozenModel):
    """Full description of one (task, timeframe) training setup."""

    task: Task
    timeframe: Timeframe
    labeler: LabelerConfig
    features: Annotated[tuple[FeatureBlockConfig, ...], Field(min_length=1)]
    model: ModelSpec
    split: SplitConfig = Field(default_factory=SplitConfig)
    max_ladder_level: Annotated[int, Field(ge=0, le=5)] = 5

    @field_validator("features")
    @classmethod
    def _unique_feature_names(
        cls, value: tuple[FeatureBlockConfig, ...]
    ) -> tuple[FeatureBlockConfig, ...]:
        names = [f.name for f in value]
        if len(set(names)) != len(names):
            msg = "feature block names must be unique"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _labeler_matches_task(self) -> Self:
        is_zigzag = isinstance(self.labeler, ZigZagLabelerConfig)
        if self.task is Task.REVERSAL and not is_zigzag:
            msg = "reversal task requires a zigzag labeler"
            raise ValueError(msg)
        if self.task is Task.DIRECTION and is_zigzag:
            msg = "direction task must not use a zigzag labeler"
            raise ValueError(msg)
        return self

    @property
    def purge(self) -> int:
        """Bars to purge between train and validation (labeler lookahead)."""
        return self.labeler.lookahead


class SignalConfig(FrozenModel):
    """Signal fusion thresholds and multi-timeframe weights."""

    tau_rev: Annotated[float, Field(gt=0.0, lt=1.0)]
    tau_strong: Annotated[float, Field(gt=0.0, lt=1.0)]
    tau_weak: Annotated[float, Field(gt=0.0, lt=1.0)]
    mtf_weights: dict[Timeframe, float] = Field(default_factory=dict)

    @field_validator("mtf_weights")
    @classmethod
    def _positive_weights(cls, value: dict[Timeframe, float]) -> dict[Timeframe, float]:
        if any(w <= 0 for w in value.values()):
            msg = "mtf_weights values must be > 0"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _weak_below_strong(self) -> Self:
        if self.tau_weak >= self.tau_strong:
            msg = "tau_weak must be < tau_strong"
            raise ValueError(msg)
        return self


class ServiceSettings(BaseSettings):
    """Runtime service settings read from ``MS_*`` environment variables."""

    model_config = SettingsConfigDict(env_prefix="MS_", frozen=True, extra="ignore")

    profile: Profile = Profile.LITE
    artifacts_dir: Path = Path("artifacts")
    publisher_url: HttpUrl | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    host: str = "0.0.0.0"  # noqa: S104  # service runs in a container and must bind all interfaces
    port: Annotated[int, Field(ge=1, le=65535)] = 8000


def load_yaml(path: Path) -> dict[str, JsonValue]:
    """Read a YAML file whose top level is a mapping."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        msg = f"cannot read config file {path}: {exc}"
        raise ConfigError(msg) from exc
    try:
        raw: object = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        msg = f"invalid YAML in {path}: {exc}"
        raise ConfigError(msg) from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not all(isinstance(k, str) for k in raw):
        msg = f"top level of {path} must be a mapping with string keys"
        raise ConfigError(msg)
    return cast("dict[str, JsonValue]", raw)


def deep_merge(
    base: Mapping[str, JsonValue], override: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Merge ``override`` over ``base``: mappings merge recursively, everything else is replaced."""
    merged: dict[str, JsonValue] = {k: copy.deepcopy(v) for k, v in base.items()}
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_resolved(path: Path, chain: tuple[Path, ...]) -> dict[str, JsonValue]:
    resolved = path.resolve()
    if resolved in chain:
        cycle = " -> ".join(str(p) for p in (*chain, resolved))
        msg = f"circular 'extends' detected: {cycle}"
        raise ConfigError(msg)
    data = load_yaml(path)
    parent_ref = data.pop(_EXTENDS_KEY, None)
    if parent_ref is None:
        return data
    if not isinstance(parent_ref, str):
        msg = f"'extends' in {path} must be a string path"
        raise ConfigError(msg)
    parent = _load_resolved(path.parent / parent_ref, (*chain, resolved))
    return deep_merge(parent, data)


def load_config[M: BaseModel](path: Path, schema: type[M]) -> M:
    """Load a YAML config (following ``extends``) and validate it against ``schema``."""
    data = _load_resolved(path, ())
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        msg = f"invalid config {path}: {exc}"
        raise ConfigError(msg) from exc


def config_hash(model: BaseModel) -> str:
    """Stable sha256 hex digest of a config model."""
    payload = json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
