"""Tests for core.config."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue, ValidationError

from ms_trend.core.config import (
    BaseConfig,
    ComputeConfig,
    FeatureBlockConfig,
    ForwardReturnLabelerConfig,
    ModelSpec,
    PathsConfig,
    ServiceSettings,
    SignalConfig,
    SplitConfig,
    TaskConfig,
    TrendSlopeLabelerConfig,
    TripleBarrierLabelerConfig,
    ZigZagLabelerConfig,
    config_hash,
    deep_merge,
    load_config,
    load_yaml,
)
from ms_trend.core.errors import ConfigError
from ms_trend.core.types import Device, Profile, Task, Timeframe

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS = REPO_ROOT / "configs"

FORWARD: dict[str, Any] = {"kind": "forward_return", "horizon": 15, "vol_window": 60, "k": 0.5}
ZIGZAG: dict[str, Any] = {"kind": "zigzag", "atr_window": 14, "k_atr": 3.0, "tolerance": 5}
FEATURES: list[dict[str, Any]] = [{"name": "returns", "params": {"lags": [1, 3]}}]


def task_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "task": "direction",
        "timeframe": "1m",
        "labeler": dict(FORWARD),
        "features": copy.deepcopy(FEATURES),
        "model": {"kind": "lightgbm"},
    }
    data.update(overrides)
    return data


# --- Simple config models --------------------------------------------------------------------


def test_base_config_defaults() -> None:
    cfg = BaseConfig()
    assert cfg.seed == 42
    assert cfg.paths == PathsConfig()
    assert cfg.paths.cache_dir == Path("data/cache")
    assert cfg.compute.device is Device.AUTO
    assert cfg.compute.total_threads == 16


def test_config_models_are_frozen_and_forbid_extra() -> None:
    cfg = BaseConfig()
    with pytest.raises(ValidationError):
        cfg.seed = 1  # type: ignore[misc]  # frozen model
    with pytest.raises(ValidationError):
        BaseConfig.model_validate({"unknown": 1})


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


@pytest.mark.parametrize(
    "bad",
    [
        {"holdout_fraction": 0.0},
        {"holdout_fraction": 0.5},
        {"n_folds": 1},
        {"n_folds": 51},
        {"embargo": -1},
        {"min_train_fraction": 1.0},
    ],
)
def test_split_config_bounds(bad: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        SplitConfig.model_validate(bad)


def test_split_config_defaults() -> None:
    split = SplitConfig()
    assert (split.holdout_fraction, split.n_folds, split.embargo) == (0.2, 8, 0)
    assert split.min_train_fraction == 0.3


# --- Labelers --------------------------------------------------------------------------------


def test_labeler_lookahead() -> None:
    assert ForwardReturnLabelerConfig(horizon=15, vol_window=60, k=0.5).lookahead == 15
    assert TripleBarrierLabelerConfig(horizon=20, vol_window=60, k_up=1, k_down=1).lookahead == 20
    assert TrendSlopeLabelerConfig(window=30, t_stat_threshold=2.0).lookahead == 30
    assert TrendSlopeLabelerConfig(window=31, t_stat_threshold=2.0, centered=True).lookahead == 15
    assert ZigZagLabelerConfig(atr_window=14, k_atr=3, tolerance=0).lookahead == 500
    assert (
        ZigZagLabelerConfig(atr_window=14, k_atr=3, tolerance=0, max_lookahead=80).lookahead == 80
    )


@pytest.mark.parametrize(
    ("raw", "cls"),
    [
        (FORWARD, ForwardReturnLabelerConfig),
        (
            {"kind": "triple_barrier", "horizon": 10, "vol_window": 20, "k_up": 1.0, "k_down": 1.0},
            TripleBarrierLabelerConfig,
        ),
        ({"kind": "trend_slope", "window": 20, "t_stat_threshold": 2.0}, TrendSlopeLabelerConfig),
        (ZIGZAG, ZigZagLabelerConfig),
    ],
)
def test_discriminator_selects_labeler(raw: dict[str, Any], cls: type) -> None:
    task = Task.REVERSAL if cls is ZigZagLabelerConfig else Task.DIRECTION
    cfg = TaskConfig.model_validate(task_dict(task=task.value, labeler=raw))
    assert type(cfg.labeler) is cls


def test_unknown_labeler_kind() -> None:
    with pytest.raises(ValidationError):
        TaskConfig.model_validate(task_dict(labeler={"kind": "magic"}))


@pytest.mark.parametrize(
    "bad",
    [
        {**FORWARD, "horizon": 0},
        {**FORWARD, "vol_window": 1},
        {**FORWARD, "k": 0},
        {**FORWARD, "extra": 1},
    ],
)
def test_labeler_field_bounds(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TaskConfig.model_validate(task_dict(labeler=bad))


# --- TaskConfig ------------------------------------------------------------------------------


def test_task_config_valid() -> None:
    cfg = TaskConfig.model_validate(task_dict())
    assert cfg.purge == 15
    assert cfg.timeframe is Timeframe.M1
    assert cfg.max_ladder_level == 5
    assert cfg.split == SplitConfig()


def test_task_labeler_mismatch() -> None:
    with pytest.raises(ValidationError, match="zigzag"):
        TaskConfig.model_validate(task_dict(task="reversal"))
    with pytest.raises(ValidationError, match="must not use a zigzag"):
        TaskConfig.model_validate(task_dict(task="direction", labeler=ZIGZAG))
    assert TaskConfig.model_validate(task_dict(task="reversal", labeler=ZIGZAG)).purge == 500


def test_task_features_rules() -> None:
    with pytest.raises(ValidationError):
        TaskConfig.model_validate(task_dict(features=[]))
    with pytest.raises(ValidationError, match="unique"):
        TaskConfig.model_validate(task_dict(features=[{"name": "a"}, {"name": "a"}]))
    with pytest.raises(ValidationError):
        TaskConfig.model_validate(task_dict(features=[{"name": ""}]))


@pytest.mark.parametrize("level", [-1, 6])
def test_task_ladder_level_range(level: int) -> None:
    with pytest.raises(ValidationError):
        TaskConfig.model_validate(task_dict(max_ladder_level=level))


def test_feature_block_params_json_values() -> None:
    block = FeatureBlockConfig.model_validate(
        {"name": "x", "params": {"a": [1, 2], "b": {"c": None}, "d": "s", "e": 1.5, "f": True}}
    )
    assert block.params["a"] == [1, 2]
    with pytest.raises(ValidationError):
        FeatureBlockConfig.model_validate({"name": "x", "params": {"a": object()}})


# --- ModelSpec -------------------------------------------------------------------------------


def test_model_spec_recursive() -> None:
    spec = ModelSpec.model_validate(
        {
            "kind": "ensemble",
            "children": [
                {"kind": "lightgbm", "name": "a", "params": {"n": 1}},
                {
                    "kind": "ensemble",
                    "name": "b",
                    "children": [{"kind": "catboost", "name": "a"}],
                },
                {"kind": "xgboost"},
                {"kind": "xgboost"},
            ],
        }
    )
    assert len(spec.children) == 4
    assert spec.children[1].children[0].kind == "catboost"
    assert spec.name is None
    assert isinstance(spec.children, tuple)


def test_model_spec_duplicate_child_names() -> None:
    with pytest.raises(ValidationError, match="unique"):
        ModelSpec.model_validate(
            {"kind": "e", "children": [{"kind": "a", "name": "x"}, {"kind": "b", "name": "x"}]}
        )


def test_model_spec_kind_required() -> None:
    with pytest.raises(ValidationError):
        ModelSpec.model_validate({"kind": ""})


# --- SignalConfig ----------------------------------------------------------------------------


def test_signal_config_valid() -> None:
    cfg = SignalConfig.model_validate(
        {"tau_rev": 0.6, "tau_strong": 0.65, "tau_weak": 0.45, "mtf_weights": {"1m": 1.0, "1h": 2}}
    )
    assert cfg.mtf_weights == {Timeframe.M1: 1.0, Timeframe.H1: 2.0}
    assert SignalConfig(tau_rev=0.5, tau_strong=0.6, tau_weak=0.4).mtf_weights == {}


@pytest.mark.parametrize(
    "bad",
    [
        {"tau_weak": 0.65},
        {"tau_weak": 0.9},
        {"tau_rev": 0.0},
        {"tau_strong": 1.0},
        {"mtf_weights": {"1m": 0.0}},
        {"mtf_weights": {"7m": 1.0}},
    ],
)
def test_signal_config_invalid(bad: dict[str, Any]) -> None:
    data = {"tau_rev": 0.6, "tau_strong": 0.65, "tau_weak": 0.45, **bad}
    with pytest.raises(ValidationError):
        SignalConfig.model_validate(data)


# --- ServiceSettings -------------------------------------------------------------------------


def test_service_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("PROFILE", "PORT", "HOST", "LOG_LEVEL", "PUBLISHER_URL", "ARTIFACTS_DIR"):
        monkeypatch.delenv(f"MS_{key}", raising=False)
    settings = ServiceSettings()
    assert settings.profile is Profile.LITE
    assert settings.publisher_url is None
    assert settings.port == 8000
    assert settings.log_level == "INFO"
    assert settings.artifacts_dir == Path("artifacts")


def test_service_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MS_PROFILE", "full")
    monkeypatch.setenv("MS_PORT", "9000")
    monkeypatch.setenv("MS_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("MS_PUBLISHER_URL", "http://consumer:8080/signals")
    monkeypatch.setenv("MS_ARTIFACTS_DIR", "/tmp/arts")  # noqa: S108
    monkeypatch.setenv("UNRELATED", "ignored")
    settings = ServiceSettings()
    assert settings.profile is Profile.FULL
    assert settings.port == 9000
    assert settings.log_level == "DEBUG"
    assert str(settings.publisher_url) == "http://consumer:8080/signals"
    assert settings.artifacts_dir == Path("/tmp/arts")  # noqa: S108


def test_service_settings_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MS_PORT", "70000")
    with pytest.raises(ValidationError):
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
    path.write_text("seed: 7\ncompute:\n  device: cpu\n")
    cfg = load_config(path, BaseConfig)
    assert cfg.seed == 7
    assert cfg.compute.device is Device.CPU


def test_load_config_extends_chain(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "root.yaml").write_text(
        "seed: 1\ncompute:\n  total_threads: 32\n  parallel_folds: 2\n"
    )
    (tmp_path / "sub" / "mid.yaml").write_text(
        "extends: ../root.yaml\nseed: 2\ncompute:\n  threads_per_model: 8\n"
    )
    (tmp_path / "sub" / "leaf.yaml").write_text(
        "extends: mid.yaml\ncompute:\n  device: mps\n  parallel_folds: 3\n"
    )
    cfg = load_config(tmp_path / "sub" / "leaf.yaml", BaseConfig)
    assert cfg.seed == 2
    assert cfg.compute == ComputeConfig(
        total_threads=32, parallel_folds=3, threads_per_model=8, device=Device.MPS
    )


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
    a = FeatureBlockConfig(name="x", params={"a": 1, "b": {"c": 2, "d": 3}})
    b = FeatureBlockConfig(name="x", params={"b": {"d": 3, "c": 2}, "a": 1})
    assert config_hash(a) == config_hash(b)


# --- Repo YAML files -------------------------------------------------------------------------


def test_repo_base_and_signal_yaml() -> None:
    base = load_config(CONFIGS / "base.yaml", BaseConfig)
    assert base == BaseConfig()
    signal = load_config(CONFIGS / "signal.yaml", SignalConfig)
    assert signal.mtf_weights[Timeframe.H1] == 2.0


def _task_yaml_files() -> list[Path]:
    files = [
        p
        for sub in ("direction", "reversal")
        for p in sorted((CONFIGS / sub).glob("*.yaml"))
        if not p.name.startswith("_")
    ]
    assert files
    return files


@pytest.mark.parametrize("path", _task_yaml_files(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_repo_task_yaml_files_load(path: Path) -> None:
    cfg = load_config(path, TaskConfig)
    assert cfg.task.value == path.parent.name
    assert cfg.timeframe.value == path.stem


@pytest.mark.parametrize("sub", ["direction", "reversal"])
def test_repo_defaults_alone_are_not_valid(sub: str) -> None:
    with pytest.raises(ConfigError):
        load_config(CONFIGS / sub / "_defaults.yaml", TaskConfig)
