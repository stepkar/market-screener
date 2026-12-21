"""Модели конфигурации и загрузчик YAML."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, Self, cast
from urllib.parse import parse_qsl, urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from ms_trend.core.errors import ConfigError
from ms_trend.core.types import ALL_SYMBOLS, LOOKBACK_STEPS, RunMode, Task, Timeframe

if TYPE_CHECKING:
    from collections.abc import Mapping

_EXTENDS_KEY = "extends"
_FRAC_TOL = 1e-9
_MAX_SMOOTHING_K = 17
_FEATURE_GROUPS: Final = frozenset(
    {"returns", "volatility", "trend", "position", "candle", "volume", "rd_value", "time"}
)


class FrozenModel(BaseModel):
    """Базовый класс для моделей конфигов: неизменяемый, без лишних ключей."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class PathsConfig(FrozenModel):
    """Пути в файловой системе."""

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")
    cache_dir: Path = Path("data/cache")


class ComputeConfig(FrozenModel):
    """Бюджет потоков."""

    total_threads: Annotated[int, Field(ge=1, le=256)] = 16
    parallel_folds: Annotated[int, Field(ge=1)] = 4
    threads_per_model: Annotated[int, Field(ge=1)] = 4

    @model_validator(mode="after")
    def _within_thread_budget(self) -> Self:
        if self.parallel_folds * self.threads_per_model > self.total_threads:
            msg = "parallel_folds * threads_per_model must not exceed total_threads"
            raise ValueError(msg)
        return self


class BaseConfig(FrozenModel):
    """Глобальные настройки, общие для всех задач."""

    seed: Annotated[int, Field(ge=0)] = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)


class DirectionStateLabelerConfig(FrozenModel):
    """Параметры разметки устойчивого состояния направления."""

    kind: Literal["direction_state"]
    horizon: Annotated[int, Field(ge=1)] = 10
    vol_window: Annotated[int, Field(ge=2)] = 60
    k: Annotated[float, Field(gt=0.0)] = 0.5
    delta_min_bps: Annotated[float, Field(ge=0.0)] = 5.0
    rho: Annotated[float, Field(gt=0.0, le=1.0)] = 0.7
    alpha: Annotated[float, Field(ge=0.0)] = 0.5
    min_duration: Annotated[int, Field(ge=1)] = 3
    label_version: str = "v1"

    @property
    def availability_lag_bars(self) -> int:
        """Число баров после бара метки до момента, когда метка становится известна."""
        return self.horizon + self.min_duration - 1

    @property
    def purge_bars(self) -> int:
        """Число баров для purge между train и валидацией."""
        return self.availability_lag_bars


class TurnLabelerConfig(FrozenModel):
    """Параметры разметки событий разворота."""

    kind: Literal["turn_detection"]
    k_before: Annotated[int, Field(ge=1)] = 3
    k_after: Annotated[int, Field(ge=1)] = 3
    min_gap: Annotated[int, Field(ge=1)] = 4
    significance_k: Annotated[float, Field(gt=0.0)] = 0.65
    base: Literal["atr", "range_mean", "ret_std"] = "atr"
    base_window: Annotated[int, Field(ge=2)] = 14
    price_basis: Literal["close", "hl"] = "close"
    detection_window: Annotated[int, Field(ge=0)] = 3
    label_version: str = "v1"

    @property
    def availability_lag_bars(self) -> int:
        """Число баров после бара метки до момента, когда метка становится известна."""
        return self.k_after

    @property
    def purge_bars(self) -> int:
        """Число баров для purge между train и валидацией."""
        return self.detection_window + self.k_after


LabelerConfig = Annotated[
    DirectionStateLabelerConfig | TurnLabelerConfig,
    Field(discriminator="kind"),
]


class FeatureSetConfig(FrozenModel):
    """Описание набора оконных фич."""

    name: str = "window_v1"
    version: str = "v1"
    window_length: Annotated[int, Field(ge=2, le=LOOKBACK_STEPS)] = 48
    groups: Annotated[tuple[str, ...], Field(min_length=1)]
    rd_lag_bars: Annotated[int, Field(ge=0)] = 0
    include_time: bool = False
    rd_mask_hours: Literal[24, 4] = 24
    """Шаг rd маскируется на свечах, чьё время открытия кратно этому числу часов (UTC).

    24 — только обнуление в 00:00 UTC; 4 — дополнительно маскирует границы 04/08/12/16/20 UTC,
    где по данным заказчика бывают скачки rd. Входит в схему фич только при значении != 24.
    """

    @field_validator("groups")
    @classmethod
    def _valid_groups(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            msg = "feature groups must be unique"
            raise ValueError(msg)
        unknown = sorted(set(value) - _FEATURE_GROUPS)
        if unknown:
            msg = f"unknown feature groups: {', '.join(unknown)}"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.include_time != ("time" in self.groups):
            msg = "include_time must be true exactly when the 'time' group is present"
            raise ValueError(msg)
        if self.rd_lag_bars > self.window_length - 1:
            msg = "rd_lag_bars must be <= window_length - 1"
            raise ValueError(msg)
        return self


class SplitConfig(FrozenModel):
    """Параметры walk-forward сплита: доли или абсолютные границы по времени."""

    train_frac: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.60
    val_frac: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.15
    test_frac: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.25
    train_end: dt.datetime | None = None
    val_end: dt.datetime | None = None
    purge_bars: Annotated[int, Field(ge=0)] | None = None
    embargo_bars: Annotated[int, Field(ge=0)] = 64
    n_folds: Annotated[int, Field(ge=2)] = 5
    fold_scheme: Literal["expanding"] = "expanding"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.train_end is None) != (self.val_end is None):
            msg = "train_end and val_end must be set together"
            raise ValueError(msg)
        if self.train_end is None or self.val_end is None:
            total = self.train_frac + self.val_frac + self.test_frac
            if abs(total - 1.0) > _FRAC_TOL:
                msg = "train_frac + val_frac + test_frac must equal 1"
                raise ValueError(msg)
            return self
        for name, value in (("train_end", self.train_end), ("val_end", self.val_end)):
            offset = value.utcoffset()
            if value.tzinfo is None or offset is None or offset != dt.timedelta(0):
                msg = f"{name} must be timezone-aware UTC"
                raise ValueError(msg)
        if self.train_end >= self.val_end:
            msg = "train_end must be earlier than val_end"
            raise ValueError(msg)
        return self


class PostprocessConfig(FrozenModel):
    """Сглаживание и подтверждение сырых предсказаний."""

    smoothing: Literal["none", "mean", "ema"] = "ema"
    k: Annotated[int, Field(ge=1, le=_MAX_SMOOTHING_K)] = 5
    tau_conf: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    n_confirm: Annotated[int, Field(ge=1)] = 1

    @model_validator(mode="after")
    def _confirm_within_k(self) -> Self:
        if self.n_confirm > self.k:
            msg = "n_confirm must be <= k"
            raise ValueError(msg)
        return self


class ModelSpec(FrozenModel):
    """Описание модели."""

    kind: Annotated[str, Field(min_length=1)]
    name: str | None = None
    params: dict[str, JsonValue] = Field(default_factory=dict)
    train_stride: Annotated[int, Field(ge=1)] = 1
    """Оставлять каждую ``train_stride``-ю минуту (по абсолютной сетке минут) только в train."""


class TaskConfig(FrozenModel):
    """Полное описание конфигурации обучения для одной пары (task, timeframe)."""

    task: Task
    timeframe: Timeframe
    labeler: LabelerConfig
    features: FeatureSetConfig
    model: ModelSpec
    split: SplitConfig
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.task is Task.DECISION:
            msg = "decision task has no TaskConfig"
            raise ValueError(msg)
        if self.task.value != self.labeler.kind:
            msg = f"labeler kind {self.labeler.kind!r} does not match task {self.task.value!r}"
            raise ValueError(msg)
        override = self.split.purge_bars
        if override is not None and override < self.labeler.purge_bars:
            msg = "split.purge_bars must be >= the labeler purge_bars"
            raise ValueError(msg)
        if self.split.embargo_bars < self.features.window_length:
            msg = "split.embargo_bars must be >= features.window_length"
            raise ValueError(msg)
        max_k = LOOKBACK_STEPS - self.features.window_length + 1
        if self.postprocess.k > max_k:
            msg = f"postprocess.k must be <= LOOKBACK_STEPS - features.window_length + 1 ({max_k})"
            raise ValueError(msg)
        return self

    @property
    def purge_bars(self) -> int:
        """Число баров для purge между train и валидацией."""
        override = self.split.purge_bars
        return self.labeler.purge_bars if override is None else override


class DecisionConfig(FrozenModel):
    """Пороги слоя принятия решений."""

    tau_direction: Annotated[float, Field(ge=0.0, le=1.0)] = 0.6
    tau_turn: Annotated[float, Field(ge=0.0, le=1.0)] = 0.6
    tau_higher_tf: Annotated[float, Field(ge=0.0, le=1.0)] = 0.6
    no_counter_turn_bars: Annotated[int, Field(ge=0)] = 5
    horizon_bars: Annotated[int, Field(ge=1)] = 30
    barrier_k: Annotated[float, Field(gt=0.0)] = 1.0
    stale_grace_s: Annotated[float, Field(ge=0.0)] = 60
    higher_timeframes: tuple[Timeframe, ...] = ()

    @field_validator("higher_timeframes")
    @classmethod
    def _unique_timeframes(cls, value: tuple[Timeframe, ...]) -> tuple[Timeframe, ...]:
        if len(set(value)) != len(value):
            msg = "higher_timeframes must be unique"
            raise ValueError(msg)
        return value


class PaperTradePart(FrozenModel):
    """Один прогоняемый период paper-трейдинга: UTC-окно ``[start, end)`` и его предсказания."""

    start: dt.datetime
    end: dt.datetime
    predictions: Path

    @model_validator(mode="after")
    def _window(self) -> Self:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            msg = "start and end must be timezone-aware UTC"
            raise ValueError(msg)
        if self.start >= self.end:
            msg = "start must be earlier than end"
            raise ValueError(msg)
        return self


class PaperTradeConfig(FrozenModel):
    """Замороженные правила офлайн-эмуляции paper-трейдинга (``configs/paper_trade.yaml``)."""

    fee_bps: Annotated[float, Field(ge=0.0)] = 5.5
    slippage_bps: Annotated[float, Field(ge=0.0)] = 2.0
    cost_grid_bps: tuple[Annotated[float, Field(ge=0.0)], ...] = (0.0, 2.0, 5.5, 7.5, 15.0)
    entry_delay_bars: tuple[Annotated[int, Field(ge=0)], ...] = (0, 5)
    equity_step_min: Annotated[int, Field(ge=1)] = 5
    n_boot: Annotated[int, Field(ge=1)] = 2000
    alpha: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.05
    seed: int = 42
    include_rule_based: bool = True
    labeler_config: Path = Path("configs/labels/direction_state/1m.yaml")
    parts: dict[str, PaperTradePart]

    @property
    def default_cost_bps(self) -> float:
        """Суммарные издержки на сторону для основных строк: комиссия плюс проскальзывание."""
        return self.fee_bps + self.slippage_bps

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.default_cost_bps not in self.cost_grid_bps:
            msg = "fee_bps + slippage_bps must be one of cost_grid_bps"
            raise ValueError(msg)
        if not self.entry_delay_bars or len(set(self.entry_delay_bars)) != len(
            self.entry_delay_bars
        ):
            msg = "entry_delay_bars must be non-empty and unique (the first one is the main row)"
            raise ValueError(msg)
        if len(set(self.cost_grid_bps)) != len(self.cost_grid_bps):
            msg = "cost_grid_bps must be unique"
            raise ValueError(msg)
        if not self.parts:
            msg = "parts must not be empty"
            raise ValueError(msg)
        return self


def load_symbols_file(path: Path) -> tuple[str, ...]:
    """Прочитать список тикеров из файла юниверса.

    ``.json``: список имён либо объект, у которого поле ``symbols`` (или ``universe``) содержит
    список строк или объектов с ключом ``symbol``. Для прочих расширений — текст с разделителями
    (запятые или переводы строк), ``#`` начинает комментарий. Порядок сохраняется; пустой список
    считается ошибкой.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        msg = f"cannot read symbols file {path}: {exc}"
        raise ValueError(msg) from exc
    if path.suffix.lower() == ".json":
        try:
            raw: object = json.loads(text)
        except ValueError as exc:
            msg = f"invalid JSON in symbols file {path}: {exc}"
            raise ValueError(msg) from exc
        items: object = raw
        if isinstance(raw, dict):
            items = raw.get("symbols", raw.get("universe"))
        names = _json_symbol_names(items, path)
    else:
        lines = (line.split("#", 1)[0] for line in text.splitlines())
        names = tuple(p.strip() for line in lines for p in line.split(",") if p.strip())
    if not names:
        msg = f"symbols file {path} has no symbols"
        raise ValueError(msg)
    return names


def _json_symbol_names(items: object, path: Path) -> tuple[str, ...]:
    if not isinstance(items, list):
        msg = f"symbols file {path}: expected a list or an object with 'symbols'"
        raise ValueError(msg)  # контракт на уровне значения
    names: list[str] = []
    for item in items:
        name = item.get("symbol") if isinstance(item, dict) else item
        if not isinstance(name, str) or not name.strip():
            msg = f"symbols file {path}: every entry must be a non-empty string"
            raise ValueError(msg)
        names.append(name.strip())
    return tuple(names)


def _split_csv(value: object) -> object:
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return value


_SECRET_PARAM_WORDS: Final = (
    "token",
    "key",
    "secret",
    "password",
    "auth",
    "apikey",
    "api_key",
    "signature",
)


class ServiceSettings(BaseSettings):
    """Рантайм-настройки сервиса из переменных окружения ``MS_*``."""

    model_config = SettingsConfigDict(
        env_prefix="MS_", frozen=True, extra="forbid", hide_input_in_errors=True
    )

    mode: RunMode = RunMode.DRY_RUN
    artifacts_dir: Path = Path("artifacts")
    state_db: Path = Path("state/ms.sqlite")
    enabled_tasks: Annotated[tuple[str, ...], NoDecode] = ("direction_state:1m",)
    allowed_symbols: Annotated[tuple[str, ...], NoDecode] = ()
    allowed_symbols_file: Path | None = None
    max_staleness_s: Annotated[float, Field(gt=0.0)] = 900.0
    clock_skew_s: Annotated[float, Field(ge=0.0)] = 0.0
    source: Literal["fixture", "api"] = "fixture"
    source_url: str | None = None
    source_token: SecretStr | None = None
    source_auth: Literal["bearer", "header", "basic", "none"] = "bearer"
    source_auth_header: Annotated[str, Field(pattern=r"^[A-Za-z0-9-]{1,64}$")] = "X-API-Key"
    source_user: str | None = None
    source_password: SecretStr | None = None
    source_ready_only: bool = True
    source_params: str = ""
    source_poll_s: Annotated[float, Field(gt=0.0)] = 30.0
    source_timeout_s: Annotated[float, Field(gt=0.0)] = 20.0
    source_record_dir: Path | None = Path("state/api-raw")
    source_max_bytes: Annotated[int, Field(gt=0)] = 32 * 1024 * 1024
    status_port: Annotated[int, Field(ge=1, le=65535)] | None = None
    status_host: str = "127.0.0.1"
    status_kind: Literal["api", "mock"] = "api"
    publisher: Literal["file", "http", "null"] = "file"
    publisher_url: str | None = None
    publisher_token: SecretStr | None = None
    output_format: Literal["ms-result.v1", "mifi-signal.v0"] = "ms-result.v1"
    retry_max_attempts: Annotated[int, Field(ge=1)] = 5
    retry_max_elapsed_s: Annotated[float, Field(gt=0.0)] = 30.0
    latency_budget_ms: Annotated[float, Field(gt=0.0)] = 100.0
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "text"] = "json"
    host: str = "0.0.0.0"  # noqa: S104  # сервис работает в контейнере и слушает все интерфейсы
    port: Annotated[int, Field(ge=1, le=65535)] = 8000

    @model_validator(mode="before")
    @classmethod
    def _symbols_from_file(cls, data: object) -> object:
        """``allowed_symbols_file`` заполняет ``allowed_symbols``, если он не задан явно."""
        if not isinstance(data, dict):
            return data
        file = data.get("allowed_symbols_file")
        if file is None or (isinstance(file, str) and not file.strip()):
            return {**data, "allowed_symbols_file": None}
        explicit = _split_csv(data.get("allowed_symbols"))
        if explicit:
            return data
        return {**data, "allowed_symbols": load_symbols_file(Path(str(file)))}

    @field_validator("enabled_tasks", "allowed_symbols", mode="before")
    @classmethod
    def _parse_csv(cls, value: object) -> object:
        return _split_csv(value)

    @field_validator(
        "source_url",
        "publisher_url",
        "source_token",
        "publisher_token",
        "source_user",
        "source_password",
        "source_record_dir",
        "status_port",
        mode="before",
    )
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("source_params")
    @classmethod
    def _no_secret_params(cls, value: str) -> str:
        for key, _ in parse_qsl(value, keep_blank_values=True):
            lowered = key.lower()
            if any(word in lowered for word in _SECRET_PARAM_WORDS):
                msg = "source_params must not carry credentials; use MS_SOURCE_AUTH and *_TOKEN"
                raise ValueError(msg)
        return value

    @field_validator("source_url", "publisher_url")
    @classmethod
    def _no_userinfo(cls, value: str | None) -> str | None:
        if value is not None:
            parts = urlsplit(value)
            if parts.username is not None or parts.password is not None or "@" in parts.netloc:
                msg = "URL must not contain credentials (user:pass@); use the *_TOKEN setting"
                raise ValueError(msg)
        return value

    @field_validator("enabled_tasks")
    @classmethod
    def _valid_task_pairs(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            msg = "enabled_tasks must not be empty"
            raise ValueError(msg)
        pairs = [_parse_task_pair(item) for item in value]
        if len(set(pairs)) != len(pairs):
            msg = "enabled_tasks must not contain duplicate (task, timeframe) pairs"
            raise ValueError(msg)
        return value

    @field_validator("allowed_symbols")
    @classmethod
    def _unique_symbols(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            msg = "allowed_symbols must not contain duplicates"
            raise ValueError(msg)
        if ALL_SYMBOLS in value and len(value) > 1:
            msg = f"allowed_symbols wildcard {ALL_SYMBOLS!r} must be the only entry"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _required_urls(self) -> Self:
        if self.publisher == "http" and not self.publisher_url:
            msg = "publisher_url is required when publisher is 'http'"
            raise ValueError(msg)
        if self.source == "api" and not self.source_url:
            msg = "source_url is required when source is 'api'"
            raise ValueError(msg)
        if self.source == "api":
            self.check_source_auth()
        return self

    def check_source_auth(self) -> None:
        """Бросить ``ValueError``, если не хватает учётных данных для режима ``source_auth``."""
        if self.source_auth == "basic" and not (self.source_user and self.source_password):
            msg = "source_user and source_password are required when source_auth is 'basic'"
            raise ValueError(msg)
        if self.source_auth in ("bearer", "header") and self.source_token is None:
            msg = f"source_token is required when source_auth is {self.source_auth!r}"
            raise ValueError(msg)

    def enabled_task_pairs(self) -> tuple[tuple[Task, Timeframe], ...]:
        """Включённые пары ``(task, timeframe)``."""
        return tuple(_parse_task_pair(item) for item in self.enabled_tasks)


def _parse_task_pair(item: str) -> tuple[Task, Timeframe]:
    task_part, sep, tf_part = item.partition(":")
    if not sep:
        msg = f"enabled task {item!r} must look like '<task>:<timeframe>'"
        raise ValueError(msg)
    try:
        return Task(task_part), Timeframe(tf_part)
    except ValueError as exc:
        msg = f"invalid enabled task {item!r}: {exc}"
        raise ValueError(msg) from exc


def load_yaml(path: Path) -> dict[str, JsonValue]:
    """Прочитать YAML-файл, верхний уровень которого — словарь."""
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
    """Слить ``override`` поверх ``base``: словари сливаются рекурсивно, остальное заменяется."""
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
    """Загрузить YAML-конфиг (с учётом ``extends``) и провалидировать по ``schema``."""
    data = _load_resolved(path, ())
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        msg = f"invalid config {path}: {exc}"
        raise ConfigError(msg) from exc


def config_hash(model: BaseModel) -> str:
    """Стабильный sha256-хеш модели конфига в hex."""
    payload = json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


CONFIG_SCHEMAS: Final[Mapping[str, type[BaseModel]]] = {
    "base.yaml": BaseConfig,
    "labels/direction_state/*.yaml": DirectionStateLabelerConfig,
    "labels/turn/*.yaml": TurnLabelerConfig,
    "features/*.yaml": FeatureSetConfig,
    "split.yaml": SplitConfig,
    "split.fixtures.yaml": SplitConfig,
    "postprocess/*.yaml": PostprocessConfig,
    "models/*.yaml": TaskConfig,
    "decision.yaml": DecisionConfig,
    "paper_trade.yaml": PaperTradeConfig,
}
"""Glob-паттерн (относительно ``configs/``) -> схема каждого YAML в репозитории."""
