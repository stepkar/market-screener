"""Паритет офлайн/онлайн: полный онлайн-путь побитово совпадает с офлайн-строкой (float32)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from ms_trend.core.config import FeatureSetConfig
from ms_trend.core.types import DS_COLUMNS
from ms_trend.data.clean import build_clean
from ms_trend.data.sampling import sample_symbol
from ms_trend.features.store import build_feature_dataset, feature_chunks, read_features
from ms_trend.features.window import (
    GROUP_ORDER,
    build_window_features,
    default_config,
    feature_names,
)
from ms_trend.service.clock import FixedClock, ms_to_datetime
from ms_trend.service.validator import WindowValidator

if TYPE_CHECKING:
    from collections.abc import Callable

Array = np.ndarray[Any, Any]
ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "fixtures" / "raw" / "sample_minutes.csv"
L = 64
MINUTE = 60_000
DAY = 86_400_000


def online_features(
    frame: pd.DataFrame, end_row: int, config: FeatureSetConfig | None = None
) -> Array:
    """JSON-конверт -> WindowValidator -> ValidatedWindow.array -> построитель (батч из 1)."""
    cfg = config or default_config()
    symbol = str(frame["symbol"].iloc[0])
    first = end_row - (L - 1)
    end_ts = int(frame["timestamp"].iloc[end_row])
    generated = ms_to_datetime(end_ts + MINUTE).isoformat().replace("+00:00", "Z")
    assert dt.datetime.fromisoformat(generated).tzinfo is not None
    envelope = {
        "contractVersion": "model-window-64x6-v1",
        "timeframe": "1m",
        "lookbackSteps": L,
        "featureColumns": list(DS_COLUMNS),
        "generatedAt": generated,
        "items": [
            {
                "symbol": symbol,
                "state": "READY",
                "reason": None,
                "pointsCollected": L,
                "expectedPoints": L,
                "windowStartTimestamp": int(frame["timestamp"].iloc[first]),
                "windowEndTimestamp": end_ts,
                "features": frame.iloc[first : end_row + 1][list(DS_COLUMNS)].to_numpy().tolist(),
            }
        ],
    }
    validator = WindowValidator(
        allowed_symbols=[symbol],
        max_staleness_s=900,
        clock=FixedClock(ms_to_datetime(end_ts + MINUTE)),
    )
    verdict = validator.validate_envelope(json.dumps(envelope)).verdicts[0]
    assert verdict.ok, verdict.detail
    assert verdict.window is not None
    window = verdict.window
    ts = np.array([window.meta.window_end_ts_ms], dtype=np.int64)
    batch = build_window_features(window.as_batch(), ts, cfg)
    contiguous = build_window_features(np.ascontiguousarray(window.array[None]), ts, cfg)
    assert np.array_equal(batch, contiguous)
    assert batch.dtype == np.float32
    row: Array = batch[0]
    return row


CONFIGS = {
    "default": default_config(),
    "rd_lag_2": default_config().model_copy(update={"rd_lag_bars": 2}),
    "with_time": FeatureSetConfig(groups=GROUP_ORDER, include_time=True),
    "short_window": FeatureSetConfig(groups=GROUP_ORDER[:-1], window_length=20),
}


@pytest.mark.parametrize("name", CONFIGS)
def test_online_path_equals_the_offline_rows(
    make_series: Callable[..., pd.DataFrame], name: str
) -> None:
    cfg = CONFIGS[name]
    rows = 1800
    frame = make_series(11, rows, flat=(300, 420), zero_volume=(700, 800))
    sw = sample_symbol("AAA", frame)
    midnight = np.flatnonzero(frame["timestamp"].to_numpy() % DAY == 0)
    assert list(midnight) == [150, 1590]
    crossing = [e for m in midnight for e in range(int(m), int(m) + 64, 3)]
    flat = list(range(363, 420, 9))  # окна целиком внутри плоского участка
    no_volume = list(range(763, 800, 9))
    random_ends = np.random.default_rng(0).integers(L - 1, rows, 25).tolist()
    ends = sorted(set(crossing + flat + no_volume + random_ends))

    volume = frame["volume"].to_numpy()
    close = frame["close"].to_numpy()
    assert any((volume[e - 63 : e + 1] == 0).all() for e in no_volume)
    assert any((np.diff(close[e - 63 : e + 1]) == 0).all() for e in flat)
    assert any(
        frame["timestamp"].iloc[e - 63] // DAY != frame["timestamp"].iloc[e] // DAY
        for e in crossing
    )

    for chunk_size in (1, 7, 100_000):
        offline = np.vstack([m for _, m in feature_chunks(sw, cfg, chunk_size)])
        assert offline.dtype == np.float32
        for end in ends:
            online = online_features(frame, end, cfg)
            assert np.array_equal(online, offline[end - (L - 1)]), (name, end, chunk_size)
            assert online.tobytes() == offline[end - (L - 1)].tobytes()


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Кортеж (каталог clean-v1, каталог признаков), собранный из фикстурных минуток."""
    root = tmp_path_factory.mktemp("parity")
    raw = root / "raw"
    raw.mkdir()
    (raw / "sample_minutes.csv").write_bytes(SAMPLE.read_bytes())
    build_clean(
        raw,
        out_dir=root / "clean" / "v1",
        manifest_out=root / "clean-v1.json",
        allow_schema_diff=True,
    )
    built = build_feature_dataset(
        root / "clean" / "v1",
        out_root=root / "features",
        manifest_out=root / "features.json",
        schema_out=root / "schema.json",
        clean_manifest=root / "clean-v1.json",
    )
    return root / "clean" / "v1", built.out_dir


@pytest.mark.parametrize("symbol", ["BTCUSDT", "ETHUSDT", "SOLUSDT"])
def test_stored_matrix_rows_equal_the_online_path(stored: tuple[Path, Path], symbol: str) -> None:
    clean_dir, feature_dir = stored
    clean = pd.read_parquet(clean_dir / f"{symbol}.parquet")
    clean["timestamp"] = clean["timestamp"].dt.as_unit("ms").astype("int64")
    matrix = read_features(feature_dir / f"{symbol}.parquet")
    names = list(feature_names())
    positions = {int(ts): i for i, ts in enumerate(clean["timestamp"])}
    stamps = matrix["timestamp"].dt.as_unit("ms").astype("int64").to_numpy()
    assert len(matrix) > 1000
    picks = np.random.default_rng(1).choice(len(matrix), size=60, replace=False)
    midnight = [i for i in range(len(matrix)) if int(stamps[i]) % DAY < 30 * MINUTE][:20]
    for pick in sorted({*picks.tolist(), *midnight}):
        end_row = positions[int(stamps[pick])]
        online = online_features(clean, end_row)
        stored_row = matrix[names].to_numpy()[pick]
        assert np.array_equal(online, stored_row), (symbol, int(stamps[pick]))
