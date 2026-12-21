"""``rd_mask_hours``: маска шага rd на каждой 4-часовой границе UTC, а не только в полночь."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
from pydantic import ValidationError

from ms_trend.core.config import FeatureSetConfig
from ms_trend.features.schema import build_feature_schema
from ms_trend.features.window import GROUP_ORDER, STEP_MS, build_window_features, feature_names
from ms_trend.service.pipeline import _feature_config

DAY = 86_400_000
HOUR = 3_600_000
GROUPS = tuple(g for g in GROUP_ORDER if g != "time")
RD_STEP_FEATURES = ("rd_diff_1_z", "rd_diff_5_z", "rd_diff_10_z", "rd_slope_z", "rd_ret_corr")


def _config(hours: Literal[24, 4] = 24, lag: int = 5) -> FeatureSetConfig:
    return FeatureSetConfig(groups=GROUPS, rd_lag_bars=lag, rd_mask_hours=hours, version="t")


def _windows(rows: int = 64, seed: int = 3) -> Any:
    rng = np.random.default_rng(seed)
    close = (
        100.0 + np.cumsum(rng.integers(-30, 31, size=(1, rows)).astype(np.float64), axis=1) * 0.01
    )
    open_ = np.concatenate([close[:, :1], close[:, :-1]], axis=1)
    high = np.maximum(open_, close) + 0.05
    low = np.minimum(open_, close) - 0.05
    volume = rng.integers(1, 60, size=(1, rows)).astype(np.float64)
    rd = np.cumsum(rng.integers(-5, 6, size=(1, rows)).astype(np.float64), axis=1) * 0.01
    return np.stack([rd, open_, high, low, close, volume], axis=-1)


def _with_jump(windows: Any, first_row: int, jump: float) -> Any:
    shifted = windows.copy()
    shifted[:, first_row:, 0] += jump
    return shifted


def _column(values: Any, config: FeatureSetConfig, name: str) -> float:
    return float(values[0, feature_names(config).index(name)])


def _end_after(boundary_ms: int, minutes: int) -> int:
    return boundary_ms + minutes * STEP_MS


def test_default_is_midnight_only_and_leaves_the_schema_untouched() -> None:
    assert FeatureSetConfig(groups=GROUPS).rd_mask_hours == 24
    schema = build_feature_schema(_config(24))
    assert "rd_boundary_mask" not in schema
    other = build_feature_schema(_config(4))
    assert other["rd_boundary_mask"]["period_hours"] == 4
    assert other["schema_hash"] != schema["schema_hash"]
    assert other["features"] == schema["features"]  # те же столбцы, другая математика


def test_only_24_and_4_hours_are_accepted() -> None:
    with pytest.raises(ValidationError):
        FeatureSetConfig(groups=GROUPS, rd_mask_hours=6)  # type: ignore[arg-type]


@pytest.mark.parametrize("boundary_hour", [4, 8, 12, 16, 20])
def test_a_jump_at_a_4h_boundary_is_invisible_to_the_step_features(boundary_hour: int) -> None:
    cfg4, cfg24 = _config(4), _config(24)
    # окно заканчивается через 30 минут после границы
    end = _end_after(20_800 * DAY + boundary_hour * HOUR, 30)
    base = _windows()
    first_after = 63 - 30  # строка окна, время открытия которой совпадает с границей
    jumped = _with_jump(base, first_after, 5.0)
    ts = np.array([end], dtype=np.int64)
    for name in RD_STEP_FEATURES:
        masked_base = _column(build_window_features(base, ts, cfg4), cfg4, name)
        masked_jump = _column(build_window_features(jumped, ts, cfg4), cfg4, name)
        assert masked_jump == masked_base, name
    unmasked = [
        _column(build_window_features(jumped, ts, cfg24), cfg24, n)
        != _column(build_window_features(base, ts, cfg24), cfg24, n)
        for n in RD_STEP_FEATURES
    ]
    assert any(unmasked)  # с маской только по полуночи тот же скачок протекает в признаки


def test_midnight_is_masked_by_both_settings() -> None:
    end = _end_after(20_800 * DAY, 30)
    base = _windows()
    jumped = _with_jump(base, 63 - 30, 5.0)
    ts = np.array([end], dtype=np.int64)
    for hours in (24, 4):
        cfg = _config(hours)
        for name in RD_STEP_FEATURES:
            assert _column(build_window_features(jumped, ts, cfg), cfg, name) == _column(
                build_window_features(base, ts, cfg), cfg, name
            )


def test_a_jump_between_boundaries_is_never_masked() -> None:
    cfg = _config(4)
    end = _end_after(20_800 * DAY + 6 * HOUR, 0)  # 06:00, внутри окна границ нет
    base = _windows()
    jumped = _with_jump(base, 40, 5.0)
    ts = np.array([end], dtype=np.int64)
    assert _column(build_window_features(jumped, ts, cfg), cfg, "rd_diff_10_z") != _column(
        build_window_features(base, ts, cfg), cfg, "rd_diff_10_z"
    ) or _column(build_window_features(jumped, ts, cfg), cfg, "rd_slope_z") != _column(
        build_window_features(base, ts, cfg), cfg, "rd_slope_z"
    )


def test_features_away_from_boundaries_are_identical_for_both_masks() -> None:
    end = _end_after(20_800 * DAY + 6 * HOUR, 0)
    ts = np.array([end], dtype=np.int64)
    base = _windows()
    a = build_window_features(base, ts, _config(4))
    b = build_window_features(base, ts, _config(24))
    assert np.array_equal(a, b)


def test_the_service_rebuilds_the_config_from_the_stored_schema() -> None:
    for hours in (24, 4):
        cfg = _config(hours)
        rebuilt = _feature_config(build_feature_schema(cfg))
        assert rebuilt == cfg
        assert (
            build_feature_schema(rebuilt)["schema_hash"] == build_feature_schema(cfg)["schema_hash"]
        )
