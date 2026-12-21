"""Тесты для core.config."""

from __future__ import annotations

import copy
import datetime as dt
import fnmatch
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, JsonValue, ValidationError

from ms_trend.core.config import (
    CONFIG_SCHEMAS,
    BaseConfig,
    ComputeConfig,
    DecisionConfig,
    DirectionStateLabelerConfig,
    FeatureSetConfig,
    ModelSpec,
    PathsConfig,
    PostprocessConfig,
    ServiceSettings,
    SplitConfig,
    TaskConfig,
    TurnLabelerConfig,
    config_hash,
    deep_merge,
    load_config,
    load_yaml,
)
from ms_trend.core.errors import ConfigError
from ms_trend.core.types import RunMode, Task, Timeframe

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS = REPO_ROOT / "configs"

DIRECTION: dict[str, Any] = {"kind": "direction_state"}
TURN: dict[str, Any] = {"kind": "turn_detection"}
GROUPS = ["returns", "volatility", "trend", "position", "candle", "volume", "rd_value"]


def task_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "task": "direction_state",
        "timeframe": "1m",
        "labeler": dict(DIRECTION),
        "features": {"groups": list(GROUPS)},
        "model": {"kind": "lightgbm"},
        "split": {},
    }
    data.update(overrides)
    return data


# --- Простые модели конфига ------------------------------------------------------------------


def test_base_config_defaults() -> None:
    cfg = BaseConfig()
    assert cfg.seed == 42
    assert cfg.paths == PathsConfig()
    assert cfg.paths.cache_dir == Path("data/cache")
    assert not hasattr(cfg.paths, "mlruns_dir")
    assert not hasattr(cfg.compute, "device")
    assert cfg.compute.total_threads == 16


def test_config_models_are_frozen_and_forbid_extra() -> None:
    cfg = BaseConfig()
    with pytest.raises(ValidationError):
        cfg.seed = 1  # type: ignore[misc]  # замороженная модель
    with pytest.raises(ValidationError):
        BaseConfig.model_validate({"unknown": 1})
    with pytest.raises(ValidationError):
        BaseConfig.model_validate({"compute": {"device": "cpu"}})


def test_compute_thread_budget() -> None:
    ComputeConfig(total_threads=16, parallel_folds=4, threads_per_model=4)
    with pytest.raises(ValidationError, match="must not exceed"):
        ComputeConfig(total_threads=8, parallel_folds=4, threads_per_model=4)


@pytest.mark.parametrize("total", [0, 257])
def test_compute_total_threads_range(total: int) -> None:
    with pytest.raises(ValidationError):
        ComputeConfig(total_threads=total)


def test_base_seed_non_negative() -> None:
    with pytest.raises(ValidationError):
        BaseConfig(seed=-1)


# --- Разметчики ------------------------------------------------------------------------------


def test_direction_labeler_defaults_and_formulas() -> None:
    cfg = DirectionStateLabelerConfig.model_validate(DIRECTION)
    assert (cfg.horizon, cfg.vol_window, cfg.k, cfg.delta_min_bps) == (10, 60, 0.5, 5.0)
    assert (cfg.rho, cfg.alpha, cfg.min_duration, cfg.label_version) == (0.7, 0.5, 3, "v1")
    assert cfg.availability_lag_bars == 12
    assert cfg.purge_bars == 12
    custom = DirectionStateLabelerConfig(kind="direction_state", horizon=20, min_duration=1)
    assert custom.availability_lag_bars == 20


def test_turn_labeler_defaults_and_formulas() -> None:
    cfg = TurnLabelerConfig.model_validate(TURN)
    assert (cfg.k_before, cfg.k_after, cfg.min_gap, cfg.significance_k) == (3, 3, 4, 0.65)
    assert (cfg.base, cfg.base_window, cfg.price_basis) == ("atr", 14, "close")
    assert (cfg.detection_window, cfg.label_version) == (3, "v1")
    assert cfg.availability_lag_bars == 3
    assert cfg.purge_bars == 6
    custom = TurnLabelerConfig(kind="turn_detection", k_after=5, detection_window=0)
    assert (custom.availability_lag_bars, custom.purge_bars) == (5, 5)


@pytest.mark.parametrize(
    "bad",
    [
        {"horizon": 0},
        {"vol_window": 1},
        {"k": 0},
        {"delta_min_bps": -0.1},
        {"rho": 0},
        {"rho": 1.01},
        {"alpha": -1},
        {"min_duration": 0},
        {"extra": 1},
    ],
)
def test_direction_labeler_bounds(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        DirectionStateLabelerConfig.model_validate({**DIRECTION, **bad})


@pytest.mark.parametrize(
    "bad",
    [
        {"k_before": 0},
        {"k_after": 0},
        {"min_gap": 0},
        {"significance_k": 0},
        {"base": "other"},
        {"base_window": 1},
        {"price_basis": "open"},
        {"detection_window": -1},
        {"extra": 1},
    ],
)
def test_turn_labeler_bounds(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TurnLabelerConfig.model_validate({**TURN, **bad})


def test_rho_upper_bound_inclusive() -> None:
    assert DirectionStateLabelerConfig(kind="direction_state", rho=1.0).rho == 1.0


def test_discriminator_selects_labeler() -> None:
    d = TaskConfig.model_validate(task_dict())
    assert type(d.labeler) is DirectionStateLabelerConfig
    t = TaskConfig.model_validate(task_dict(task="turn_detection", labeler=TURN))
    assert type(t.labeler) is TurnLabelerConfig
    with pytest.raises(ValidationError):
        TaskConfig.model_validate(task_dict(labeler={"kind": "magic"}))


# --- FeatureSetConfig ------------------------------------------------------------------------


def test_feature_set_defaults() -> None:
    cfg = FeatureSetConfig(groups=("rd_value",))
    assert (cfg.name, cfg.version, cfg.window_length) == ("window_v1", "v1", 48)
    assert (cfg.rd_lag_bars, cfg.include_time) == (0, False)


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"window_length": 1}, None),
        ({"window_length": 65}, None),
        ({"groups": []}, None),
        ({"groups": ["rd_value", "rd_value"]}, "unique"),
        ({"groups": ["rd_value", "nope"]}, "unknown"),
        ({"groups": ["rd_value", "time"]}, "include_time"),
        ({"groups": ["rd_value"], "include_time": True}, "include_time"),
        ({"rd_lag_bars": -1}, None),
        ({"window_length": 10, "rd_lag_bars": 10}, "rd_lag_bars"),
    ],
)
def test_feature_set_invalid(bad: dict[str, Any], match: str | None) -> None:
    data: dict[str, Any] = {"groups": ["rd_value"], **bad}
    with pytest.raises(ValidationError, match=match):
        FeatureSetConfig.model_validate(data)


def test_feature_set_valid_edges() -> None:
    assert FeatureSetConfig(groups=("rd_value",), window_length=2).window_length == 2
    assert FeatureSetConfig(groups=("rd_value",), window_length=64).window_length == 64
    cfg = FeatureSetConfig(groups=("rd_value", "time"), include_time=True, rd_lag_bars=47)
    assert cfg.include_time
    assert cfg.rd_lag_bars == 47


# --- SplitConfig -----------------------------------------------------------------------------

T1 = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
T2 = dt.datetime(2024, 6, 1, tzinfo=dt.UTC)


def test_split_defaults() -> None:
    split = SplitConfig()
    assert (split.train_frac, split.val_frac, split.test_frac) == (0.60, 0.15, 0.25)
    assert (split.train_end, split.val_end, split.purge_bars) == (None, None, None)
    assert (split.embargo_bars, split.n_folds, split.fold_scheme) == (64, 5, "expanding")


@pytest.mark.parametrize(
    "bad",
    [
        {"train_frac": 0.0},
        {"train_frac": 1.0},
        {"val_frac": 0.0},
        {"test_frac": 1.0},
        {"train_frac": 0.5},
        {"purge_bars": -1},
        {"embargo_bars": -1},
        {"n_folds": 1},
        {"fold_scheme": "rolling"},
        {"train_end": T1},
        {"val_end": T2},
        {"train_end": T2, "val_end": T1},
        {"train_end": T1, "val_end": T1},
        {"train_end": dt.datetime(2024, 1, 1), "val_end": T2},  # намеренно без tzinfo
        {
            "train_end": dt.datetime(2024, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=3))),
            "val_end": T2,
        },
    ],
)
def test_split_invalid(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SplitConfig.model_validate(bad)


def test_split_absolute_boundaries_ignore_fractions_sum() -> None:
    split = SplitConfig(train_end=T1, val_end=T2, train_frac=0.5)
    assert (split.train_end, split.val_end) == (T1, T2)


# --- PostprocessConfig -----------------------------------------------------------------------


def test_postprocess_defaults_and_bounds() -> None:
    cfg = PostprocessConfig()
    assert (cfg.smoothing, cfg.k, cfg.tau_conf, cfg.n_confirm) == ("ema", 5, 0.0, 1)
    assert PostprocessConfig(k=17, n_confirm=17).k == 17
    for bad in (
        {"smoothing": "median"},
        {"k": 0},
        {"k": 18},
        {"tau_conf": -0.1},
        {"tau_conf": 1.1},
        {"n_confirm": 0},
        {"k": 3, "n_confirm": 4},
    ):
        with pytest.raises(ValidationError):
            PostprocessConfig.model_validate(bad)


# --- ModelSpec / TaskConfig ------------------------------------------------------------------


def test_model_spec() -> None:
    spec = ModelSpec.model_validate(
        {"kind": "lightgbm", "params": {"a": [1, 2], "b": {"c": None}, "d": "s", "e": True}}
    )
    assert spec.name is None
    assert spec.params["a"] == [1, 2]
    assert ModelSpec(kind="x").params == {}
    with pytest.raises(ValidationError):
        ModelSpec.model_validate({"kind": ""})
    with pytest.raises(ValidationError):
        ModelSpec.model_validate({"kind": "x", "children": []})


def test_task_config_valid() -> None:
    cfg = TaskConfig.model_validate(task_dict())
    assert cfg.timeframe is Timeframe.M1
    assert cfg.purge_bars == 12
    assert cfg.postprocess == PostprocessConfig()
    turn = TaskConfig.model_validate(task_dict(task="turn_detection", labeler=TURN))
    assert turn.purge_bars == 6


def test_task_config_purge_override() -> None:
    ok = TaskConfig.model_validate(task_dict(split={"purge_bars": 12}))
    assert ok.purge_bars == 12
    bigger = TaskConfig.model_validate(task_dict(split={"purge_bars": 30}))
    assert bigger.purge_bars == 30
    with pytest.raises(ValidationError, match="purge_bars"):
        TaskConfig.model_validate(task_dict(split={"purge_bars": 11}))


def test_task_config_postprocess_k_cap_depends_on_window_length() -> None:
    def build(window: int, k: int) -> TaskConfig:
        feats = {"groups": ["rd_value"], "window_length": window}
        return TaskConfig.model_validate(
            task_dict(features=feats, postprocess={"k": k, "n_confirm": 1})
        )

    assert build(48, 17).postprocess.k == 17
    with pytest.raises(ValidationError, match=r"postprocess\.k"):
        build(48, 18)
    assert build(60, 5).postprocess.k == 5
    with pytest.raises(ValidationError, match=r"postprocess\.k"):
        build(60, 6)
    assert build(2, 17).postprocess.k == 17


def test_task_config_rejections() -> None:
    with pytest.raises(ValidationError, match="does not match"):
        TaskConfig.model_validate(task_dict(task="turn_detection"))
    with pytest.raises(ValidationError, match="does not match"):
        TaskConfig.model_validate(task_dict(labeler=TURN))
    with pytest.raises(ValidationError, match="decision"):
        TaskConfig.model_validate(task_dict(task="decision"))
    with pytest.raises(ValidationError, match="embargo_bars"):
        TaskConfig.model_validate(task_dict(split={"embargo_bars": 47}))
    assert TaskConfig.model_validate(task_dict(split={"embargo_bars": 48})).split.embargo_bars == 48


# --- DecisionConfig --------------------------------------------------------------------------


def test_decision_config_defaults_and_bounds() -> None:
    cfg = DecisionConfig()
    assert (cfg.tau_direction, cfg.tau_turn, cfg.tau_higher_tf) == (0.6, 0.6, 0.6)
    assert (cfg.no_counter_turn_bars, cfg.horizon_bars, cfg.barrier_k) == (5, 30, 1.0)
    assert (cfg.stale_grace_s, cfg.higher_timeframes) == (60, ())
    assert DecisionConfig(higher_timeframes=("5m", "1h")).higher_timeframes == (  # type: ignore[arg-type]
        Timeframe.M5,
        Timeframe.H1,
    )
    for bad in (
        {"tau_direction": -0.1},
        {"tau_turn": 1.1},
        {"tau_higher_tf": 2},
        {"no_counter_turn_bars": -1},
        {"horizon_bars": 0},
        {"barrier_k": 0},
        {"stale_grace_s": -1},
        {"higher_timeframes": ["7m"]},
        {"higher_timeframes": ["5m", "5m"]},
    ):
        with pytest.raises(ValidationError):
            DecisionConfig.model_validate(bad)


# --- ServiceSettings -------------------------------------------------------------------------

_ENV_KEYS = [name.upper() for name in ServiceSettings.model_fields]


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for key in _ENV_KEYS:
        monkeypatch.delenv(f"MS_{key}", raising=False)
    return monkeypatch


def test_service_settings_defaults(clean_env: pytest.MonkeyPatch) -> None:
    s = ServiceSettings()
    assert s.mode is RunMode.DRY_RUN
    assert (s.artifacts_dir, s.state_db) == (Path("artifacts"), Path("state/ms.sqlite"))
    assert s.enabled_tasks == ("direction_state:1m",)
    assert s.allowed_symbols == ()
    assert s.max_staleness_s == 900.0
    assert s.clock_skew_s == 0.0
    assert (s.source, s.source_url, s.source_token) == ("fixture", None, None)
    assert (s.publisher, s.publisher_url, s.publisher_token) == ("file", None, None)
    assert s.output_format == "ms-result.v1"
    assert (s.retry_max_attempts, s.retry_max_elapsed_s) == (5, 30.0)
    assert (s.latency_budget_ms, s.log_level, s.log_format) == (100.0, "INFO", "json")
    assert (s.host, s.port) == ("0.0.0.0", 8000)  # noqa: S104
    assert s.enabled_task_pairs() == ((Task.DIRECTION_STATE, Timeframe.M1),)


def test_service_settings_wildcard_symbols(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("MS_ALLOWED_SYMBOLS", "*")
    clean_env.setenv("MS_CLOCK_SKEW_S", "2.5")
    s = ServiceSettings()
    assert s.allowed_symbols == ("*",)
    assert s.clock_skew_s == 2.5


def test_service_settings_from_env(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("MS_MODE", "shadow")
    clean_env.setenv("MS_ENABLED_TASKS", "direction_state:1m, turn_detection:5m,,")
    clean_env.setenv("MS_ALLOWED_SYMBOLS", "BTCUSDT, ETHUSDT")
    clean_env.setenv("MS_PUBLISHER", "http")
    clean_env.setenv("MS_PUBLISHER_URL", "http://consumer:8080/results")
    clean_env.setenv("MS_PUBLISHER_TOKEN", "s3cret-pub")
    clean_env.setenv("MS_SOURCE", "api")
    clean_env.setenv("MS_SOURCE_URL", "http://api")
    clean_env.setenv("MS_SOURCE_TOKEN", "s3cret-src")
    clean_env.setenv("MS_PORT", "9000")
    clean_env.setenv("UNRELATED", "ignored")
    s = ServiceSettings()
    assert s.mode is RunMode.SHADOW
    assert s.enabled_task_pairs() == (
        (Task.DIRECTION_STATE, Timeframe.M1),
        (Task.TURN_DETECTION, Timeframe.M5),
    )
    assert s.allowed_symbols == ("BTCUSDT", "ETHUSDT")
    assert s.port == 9000
    assert s.publisher_token is not None
    assert s.publisher_token.get_secret_value() == "s3cret-pub"
    assert "s3cret" not in repr(s)
    assert "s3cret" not in str(s.model_dump())
    assert "s3cret" not in s.model_dump_json()


def test_service_settings_init_accepts_sequences(clean_env: pytest.MonkeyPatch) -> None:
    s = ServiceSettings(allowed_symbols=("A", "B"), enabled_tasks=("decision:1m",))
    assert s.allowed_symbols == ("A", "B")
    assert s.enabled_task_pairs() == ((Task.DECISION, Timeframe.M1),)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("MS_PORT", "70000"),
        ("MS_PORT", "0"),
        ("MS_MODE", "production"),
        ("MS_MAX_STALENESS_S", "0"),
        ("MS_CLOCK_SKEW_S", "-1"),
        ("MS_RETRY_MAX_ATTEMPTS", "0"),
        ("MS_RETRY_MAX_ELAPSED_S", "0"),
        ("MS_LATENCY_BUDGET_MS", "0"),
        ("MS_LOG_FORMAT", "xml"),
        ("MS_SOURCE", "kafka"),
        ("MS_PUBLISHER", "smtp"),
        ("MS_ENABLED_TASKS", "direction_state"),
        ("MS_ENABLED_TASKS", "nope:1m"),
        ("MS_ENABLED_TASKS", "direction_state:7m"),
        ("MS_PUBLISHER", "http"),
        ("MS_SOURCE", "api"),
    ],
)
def test_service_settings_invalid(clean_env: pytest.MonkeyPatch, key: str, value: str) -> None:
    clean_env.setenv(key, value)
    with pytest.raises(ValidationError):
        ServiceSettings()


def test_service_settings_forbids_extra_init(clean_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        ServiceSettings(profile="lite")  # type: ignore[call-arg]


def test_service_example_env_matches_fields(clean_env: pytest.MonkeyPatch) -> None:
    pairs = [
        line.split("=", 1)
        for line in (CONFIGS / "service.example.env").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    keys = {k for k, _ in pairs}
    assert keys == {f"MS_{name.upper()}" for name in ServiceSettings.model_fields}
    assert len(keys) == len(pairs)
    for key, value in pairs:
        clean_env.setenv(key, value)
    s = ServiceSettings()
    assert (s.source_url, s.source_token) == (None, None)
    assert (s.publisher_url, s.publisher_token) == (None, None)
    assert s.enabled_task_pairs() == (
        (Task.DIRECTION_STATE, Timeframe.M1),
        (Task.TURN_DETECTION, Timeframe.M1),
    )


def test_source_settings_defaults_and_env(clean_env: pytest.MonkeyPatch) -> None:
    s = ServiceSettings()
    assert (s.source_auth, s.source_auth_header, s.source_ready_only) == (
        "bearer",
        "X-API-Key",
        True,
    )
    assert (s.source_poll_s, s.source_timeout_s, s.source_params) == (30.0, 20.0, "")
    assert (s.source_record_dir, s.source_max_bytes) == (Path("state/api-raw"), 32 * 1024 * 1024)
    assert (s.source_user, s.source_password) == (None, None)
    clean_env.setenv("MS_SOURCE", "api")
    clean_env.setenv("MS_SOURCE_URL", "http://api/windows")
    clean_env.setenv("MS_SOURCE_AUTH", "basic")
    clean_env.setenv("MS_SOURCE_USER", "u")
    clean_env.setenv("MS_SOURCE_PASSWORD", "pw-secret")
    clean_env.setenv("MS_SOURCE_RECORD_DIR", "")
    clean_env.setenv("MS_SOURCE_READY_ONLY", "false")
    clean_env.setenv("MS_SOURCE_PARAMS", "timeframe=1m")
    api = ServiceSettings()
    assert api.source_record_dir is None
    assert api.source_ready_only is False
    assert api.source_password is not None
    assert "pw-secret" not in repr(api)
    assert "pw-secret" not in str(api.source_password)


@pytest.mark.parametrize(
    "params",
    [
        "token=abc",
        "API_KEY=1",
        "x=1&Signature=z",
        "apikey=q",
        "client_secret=s",
        "password=p",
        "Auth=1",
    ],
)
def test_source_params_reject_secret_like_keys(clean_env: pytest.MonkeyPatch, params: str) -> None:
    clean_env.setenv("MS_SOURCE_PARAMS", params)
    with pytest.raises(ValidationError):
        ServiceSettings()


def test_source_params_allow_plain_filters(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("MS_SOURCE_PARAMS", "timeframe=1m&symbols=ASTR,ZEC")
    assert ServiceSettings().source_params == "timeframe=1m&symbols=ASTR,ZEC"


@pytest.mark.parametrize(
    ("auth", "env"),
    [
        ("bearer", {}),
        ("header", {}),
        ("basic", {"MS_SOURCE_USER": "u"}),
        ("basic", {"MS_SOURCE_PASSWORD": "p"}),
    ],
)
def test_source_auth_requires_its_credentials(
    clean_env: pytest.MonkeyPatch, auth: str, env: dict[str, str]
) -> None:
    clean_env.setenv("MS_SOURCE", "api")
    clean_env.setenv("MS_SOURCE_URL", "http://api/windows")
    clean_env.setenv("MS_SOURCE_AUTH", auth)
    for key, value in env.items():
        clean_env.setenv(key, value)
    with pytest.raises(ValidationError):
        ServiceSettings()


def test_source_auth_none_needs_no_credentials_and_fixture_ignores_auth(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MS_SOURCE", "api")
    clean_env.setenv("MS_SOURCE_URL", "http://api/windows")
    clean_env.setenv("MS_SOURCE_AUTH", "none")
    assert ServiceSettings().source_auth == "none"
    clean_env.setenv("MS_SOURCE", "fixture")
    clean_env.setenv("MS_SOURCE_AUTH", "bearer")
    assert ServiceSettings().source == "fixture"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("MS_SOURCE_AUTH", "oauth"),
        ("MS_SOURCE_AUTH_HEADER", "bad header"),
        ("MS_SOURCE_AUTH_HEADER", ""),
        ("MS_SOURCE_POLL_S", "0"),
        ("MS_SOURCE_TIMEOUT_S", "-1"),
        ("MS_SOURCE_MAX_BYTES", "0"),
    ],
)
def test_source_settings_invalid(clean_env: pytest.MonkeyPatch, key: str, value: str) -> None:
    clean_env.setenv(key, value)
    with pytest.raises(ValidationError):
        ServiceSettings()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("MS_ENABLED_TASKS", ""),
        ("MS_ENABLED_TASKS", " , "),
        ("MS_ENABLED_TASKS", "direction_state:1m,direction_state:1m"),
        ("MS_ALLOWED_SYMBOLS", "BTCUSDT,BTCUSDT"),
        ("MS_ALLOWED_SYMBOLS", "*,BTCUSDT"),
        ("MS_SOURCE_URL", "http://user:pass@host/x"),
        ("MS_PUBLISHER_URL", "http://user@host/x"),
        ("MS_PUBLISHER_URL", "http://:pw@host/x"),
    ],
)
def test_service_settings_rejects_bad_collections_and_urls(
    clean_env: pytest.MonkeyPatch, key: str, value: str
) -> None:
    clean_env.setenv(key, value)
    with pytest.raises(ValidationError):
        ServiceSettings()


def test_service_settings_userinfo_error_does_not_leak_secret(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MS_SOURCE_URL", "http://user:hunter2@host/x")
    with pytest.raises(ValidationError, match="credentials") as info:
        ServiceSettings()
    assert "hunter2" not in str(info.value)


def test_service_settings_empty_strings_become_none(clean_env: pytest.MonkeyPatch) -> None:
    for key in ("SOURCE_URL", "PUBLISHER_URL", "SOURCE_TOKEN", "PUBLISHER_TOKEN"):
        clean_env.setenv(f"MS_{key}", "  ")
    s = ServiceSettings()
    assert (s.source_url, s.publisher_url, s.source_token, s.publisher_token) == (None,) * 4
    clean_env.setenv("MS_PUBLISHER", "http")
    with pytest.raises(ValidationError, match="publisher_url"):
        ServiceSettings()


# --- load_yaml / deep_merge ------------------------------------------------------------------


def test_load_yaml_ok(tmp_path: Path) -> None:
    path = tmp_path / "a.yaml"
    path.write_text("a: 1\nb: [1, 2]\n")
    assert load_yaml(path) == {"a": 1, "b": [1, 2]}


def test_load_yaml_empty_file_is_empty_mapping(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("")
    assert load_yaml(path) == {}


def test_load_yaml_missing(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"missing\.yaml"):
        load_yaml(tmp_path / "missing.yaml")


@pytest.mark.parametrize("text", ["- 1\n- 2\n", "just a string\n", "1: a\n"])
def test_load_yaml_not_a_mapping(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match="mapping"):
        load_yaml(path)


def test_load_yaml_syntax_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("a: [1, 2\n")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_yaml(path)


def test_deep_merge_semantics() -> None:
    base: dict[str, JsonValue] = {
        "a": 1,
        "nested": {"x": 1, "y": {"z": 1}, "lst": [1, 2]},
        "lst": [1, 2, 3],
        "scalar_vs_map": 5,
    }
    override: dict[str, JsonValue] = {
        "a": None,
        "nested": {"y": {"w": 2}, "lst": [9]},
        "lst": [4],
        "scalar_vs_map": {"k": 1},
        "new": "v",
    }
    assert deep_merge(base, override) == {
        "a": None,
        "nested": {"x": 1, "y": {"z": 1, "w": 2}, "lst": [9]},
        "lst": [4],
        "scalar_vs_map": {"k": 1},
        "new": "v",
    }


def test_deep_merge_does_not_mutate_or_alias() -> None:
    base: dict[str, JsonValue] = {"n": {"x": [1]}}
    override: dict[str, JsonValue] = {"m": {"y": [2]}}
    base_copy = copy.deepcopy(base)
    override_copy = copy.deepcopy(override)
    merged = deep_merge(base, override)
    assert base == base_copy
    assert override == override_copy
    n = merged["n"]
    m = merged["m"]
    assert isinstance(n, dict)
    assert isinstance(m, dict)
    x = n["x"]
    assert isinstance(x, list)
    x.append(99)
    m["y"] = 0
    assert base == base_copy
    assert override == override_copy


def test_deep_merge_empty() -> None:
    data: dict[str, JsonValue] = {"a": {"b": 1}}
    assert deep_merge(data, {}) == data
    assert deep_merge({}, data) == data


# --- load_config / extends -------------------------------------------------------------------


def test_load_config_simple(tmp_path: Path) -> None:
    path = tmp_path / "base.yaml"
    path.write_text("seed: 7\ncompute:\n  threads_per_model: 2\n")
    cfg = load_config(path, BaseConfig)
    assert cfg.seed == 7
    assert cfg.compute.threads_per_model == 2


def test_load_config_extends_chain(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "root.yaml").write_text(
        "seed: 1\ncompute:\n  total_threads: 32\n  parallel_folds: 2\n"
    )
    (tmp_path / "sub" / "mid.yaml").write_text(
        "extends: ../root.yaml\nseed: 2\ncompute:\n  threads_per_model: 8\n"
    )
    (tmp_path / "sub" / "leaf.yaml").write_text(
        "extends: mid.yaml\ncompute:\n  parallel_folds: 3\n"
    )
    cfg = load_config(tmp_path / "sub" / "leaf.yaml", BaseConfig)
    assert cfg.seed == 2
    assert cfg.compute == ComputeConfig(total_threads=32, parallel_folds=3, threads_per_model=8)


def test_load_config_extends_dropped(tmp_path: Path) -> None:
    (tmp_path / "p.yaml").write_text("seed: 1\n")
    (tmp_path / "c.yaml").write_text("extends: p.yaml\n")
    assert load_config(tmp_path / "c.yaml", BaseConfig).seed == 1


def test_extends_cycle_detected(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ConfigError, match="circular"):
        load_config(tmp_path / "a.yaml", BaseConfig)


def test_extends_self_cycle(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ConfigError, match="circular"):
        load_config(tmp_path / "a.yaml", BaseConfig)


def test_extends_must_be_string(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: [b.yaml]\n")
    with pytest.raises(ConfigError, match="extends"):
        load_config(tmp_path / "a.yaml", BaseConfig)


def test_extends_missing_parent(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: nope.yaml\n")
    with pytest.raises(ConfigError, match=r"nope\.yaml"):
        load_config(tmp_path / "a.yaml", BaseConfig)


def test_validation_error_wrapped(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("seed: -5\n")
    with pytest.raises(ConfigError, match=r"bad\.yaml") as info:
        load_config(path, BaseConfig)
    assert isinstance(info.value.__cause__, ValidationError)


# --- config_hash -----------------------------------------------------------------------------


def test_config_hash_stable_and_sensitive() -> None:
    a = BaseConfig()
    assert config_hash(a) == config_hash(BaseConfig())
    assert len(config_hash(a)) == 64
    assert config_hash(a) != config_hash(BaseConfig(seed=1))


def test_config_hash_order_independent() -> None:
    a = ModelSpec(kind="x", params={"a": 1, "b": {"c": 2, "d": 3}})
    b = ModelSpec(kind="x", params={"b": {"d": 3, "c": 2}, "a": 1})
    assert config_hash(a) == config_hash(b)


# --- YAML-файлы репозитория ------------------------------------------------------------------


def _all_yaml() -> list[Path]:
    files = sorted(CONFIGS.rglob("*.yaml"))
    assert files
    return files


def _patterns_for(path: Path) -> list[str]:
    rel = path.relative_to(CONFIGS).as_posix()
    return [
        p for p in CONFIG_SCHEMAS if fnmatch.fnmatchcase(rel, p) and p.count("/") == rel.count("/")
    ]


@pytest.mark.parametrize("path", _all_yaml(), ids=lambda p: p.relative_to(CONFIGS).as_posix())
def test_every_repo_yaml_matches_exactly_one_schema_and_validates(path: Path) -> None:
    patterns = _patterns_for(path)
    assert len(patterns) == 1, f"{path} must match exactly one CONFIG_SCHEMAS pattern"
    schema: type[BaseModel] = CONFIG_SCHEMAS[patterns[0]]
    load_config(path, schema)


def test_every_schema_pattern_matches_a_file() -> None:
    rels = [p.relative_to(CONFIGS).as_posix() for p in _all_yaml()]
    for pattern in CONFIG_SCHEMAS:
        matched = [
            r
            for r in rels
            if fnmatch.fnmatchcase(r, pattern) and pattern.count("/") == r.count("/")
        ]
        assert matched, f"pattern {pattern!r} matches no file"


def test_repo_yaml_specifics() -> None:
    base = load_config(CONFIGS / "base.yaml", BaseConfig)
    assert base.seed == 42
    assert base.compute.total_threads == 16
    assert (base.compute.parallel_folds, base.compute.threads_per_model) == (4, 4)
    assert str(base.paths.data_dir) == "data"
    decision = load_config(CONFIGS / "decision.yaml", DecisionConfig)
    assert (decision.tau_direction, decision.tau_turn, decision.tau_higher_tf) == (0.6, 0.6, 0.6)
    assert (decision.no_counter_turn_bars, decision.horizon_bars) == (5, 30)
    assert (decision.barrier_k, decision.stale_grace_s, decision.higher_timeframes) == (1.0, 60, ())
    split = load_config(CONFIGS / "split.fixtures.yaml", SplitConfig)
    assert (split.train_frac, split.val_frac, split.test_frac) == (0.60, 0.15, 0.25)
    assert (split.embargo_bars, split.n_folds, split.fold_scheme) == (64, 5, "expanding")
    assert (split.train_end, split.val_end, split.purge_bars) == (None, None, None)
    v3 = load_config(CONFIGS / "split.yaml", SplitConfig)
    assert v3.train_end == dt.datetime(2026, 10, 16, tzinfo=dt.UTC)
    assert v3.val_end == dt.datetime(2026, 10, 22, tzinfo=dt.UTC)
    assert (v3.embargo_bars, v3.n_folds, v3.fold_scheme) == (64, 5, "expanding")
    post = load_config(CONFIGS / "postprocess/direction_1m.yaml", PostprocessConfig)
    assert (post.smoothing, post.k, post.tau_conf, post.n_confirm) == ("ema", 5, 0.0, 1)
    feats = load_config(CONFIGS / "features/window_v1.yaml", FeatureSetConfig)
    assert (feats.name, feats.version, feats.window_length) == ("window_v1", "v1", 48)
    assert feats.groups == (
        "returns",
        "volatility",
        "trend",
        "position",
        "candle",
        "volume",
        "rd_value",
    )
    assert (feats.rd_lag_bars, feats.include_time) == (0, False)

    dlab = load_config(CONFIGS / "labels/direction_state/1m.yaml", DirectionStateLabelerConfig)
    assert (dlab.horizon, dlab.vol_window, dlab.k, dlab.delta_min_bps) == (15, 60, 0.5, 5.0)
    assert (dlab.rho, dlab.alpha, dlab.min_duration, dlab.label_version) == (0.6, 0.5, 3, "v2")
    tlab = load_config(CONFIGS / "labels/turn/1m.yaml", TurnLabelerConfig)
    assert (tlab.k_before, tlab.k_after, tlab.min_gap, tlab.significance_k) == (3, 3, 4, 0.65)
    assert (tlab.base, tlab.base_window, tlab.price_basis) == ("atr", 14, "close")
    assert (tlab.detection_window, tlab.label_version) == (3, "v1")

    direction = load_config(CONFIGS / "models/direction_1m.yaml", TaskConfig)
    turn = load_config(CONFIGS / "models/turn_1m.yaml", TaskConfig)
    assert (direction.task, turn.task) == (Task.DIRECTION_STATE, Task.TURN_DETECTION)
    assert (direction.timeframe, turn.timeframe) == (Timeframe.M1, Timeframe.M1)
    assert direction.model.kind == turn.model.kind == "lightgbm"
    assert direction.model.params["seed"] == 42
    assert direction.labeler == dlab
    assert turn.labeler == tlab
    assert turn.features == feats
    assert direction.features == feats.model_copy(update={"version": "v2", "rd_lag_bars": 5})
    assert direction.split == turn.split == split
    assert direction.postprocess == turn.postprocess == post


def test_removed_config_dirs_absent() -> None:
    for name in ("direction", "reversal", "signal.yaml"):
        assert not (CONFIGS / name).exists()
