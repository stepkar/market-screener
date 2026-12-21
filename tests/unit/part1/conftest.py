"""Единый полный прогон цепочки части 1 на фикстурах, общий для тестов part1.

Команда ``reproduce part1 --fixtures`` запускается во временном каталоге сессии: манифест
датасета, аудит, очистка, разметка, признаки, заморозка и проверка сплита, обучение, оценка на
val и финальном test, активация, инференс и внутрипроцессный e2e. Тесты только читают результаты
и не должны их менять; всё новое пишется в собственный ``tmp_path``.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from ms_trend.core.config import DirectionStateLabelerConfig, TaskConfig, load_config
from ms_trend.evaluate import EvaluateRequest
from ms_trend.models.artifact import load_artifact
from ms_trend.models.registry import Registry
from ms_trend.reproduce import run_reproduce_part1
from ms_trend.train import TrainRequest
from ms_trend.workflow import DataPaths

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "models" / "direction_1m.yaml"
SPLIT_CONFIG = ROOT / "configs" / "split.fixtures.yaml"
LABELER = ROOT / "configs" / "labels" / "direction_state" / "1m.yaml"
LABEL_VERSION = load_config(LABELER, DirectionStateLabelerConfig).label_version
FEATURES_VERSION = load_config(CONFIG, TaskConfig).features.version
READY = ROOT / "fixtures" / "windows" / "ready.json"
NOW_OF_READY = "2026-01-01T01:23:00Z"


@contextmanager
def in_repo() -> Iterator[None]:
    """Цепочка использует пути к конфигам относительно корня репозитория."""
    old = Path.cwd()
    os.chdir(ROOT)
    try:
        yield
    finally:
        os.chdir(old)


def other_split_config(tmp: Path) -> Path:
    """Валидный конфиг сплита, хеш которого отличается от фикстурного."""
    text = SPLIT_CONFIG.read_text(encoding="utf-8")
    other = tmp / "split.other.yaml"
    other.write_text(
        text.replace("train_frac: 0.60", "train_frac: 0.50").replace(
            "val_frac: 0.15", "val_frac: 0.25"
        ),
        encoding="utf-8",
    )
    assert other.read_text(encoding="utf-8") != text
    return other


@dataclass(frozen=True)
class Part1:
    """Артефакты и параметры прогона на фикстурах."""

    work: Path
    steps: int
    version: str

    def paths(self, *, verified: bool = True, work: Path | None = None) -> DataPaths:
        """Пути к данным прогона; ``verified=False`` отключает манифесты меток и признаков."""
        base = work or self.work
        manifests = self.work / "manifests"
        derived = manifests / "derived"
        return DataPaths(
            clean_dir=base / "data/interim/clean/v1",
            clean_manifest=derived / "clean-v1.json",
            labels_dir=base / "data/labels/direction_state/1m" / LABEL_VERSION,
            labels_manifest=(
                derived / f"labels-direction_state-1m-{LABEL_VERSION}.json" if verified else None
            ),
            features_root=base / "data/features",
            features_manifest=(
                derived / f"features-1m-{FEATURES_VERSION}.json" if verified else None
            ),
            universe=None,
            split_manifest=manifests / "split-manifest.json",
        )

    def train_request(self, tmp: Path, **over: object) -> TrainRequest:
        fields: dict[str, object] = {
            "config": CONFIG,
            "paths": self.paths(),
            "artifacts_dir": tmp / "artifacts",
            "runs_dir": tmp / "runs",
            "split_config": SPLIT_CONFIG,
            "labeler_config": LABELER,
            "require_frozen": True,
        }
        fields.update(over)
        return TrainRequest(**fields)  # type: ignore[arg-type]

    def eval_request(self, tmp: Path, **over: object) -> EvaluateRequest:
        fields: dict[str, object] = {
            "config": CONFIG,
            "paths": self.paths(),
            "artifacts_dir": self.work / "artifacts",
            "runs_dir": tmp / "runs",
            "reports_dir": tmp / "reports",
            "model": self.version,
            "split_config": SPLIT_CONFIG,
            "labeler_config": LABELER,
            "require_frozen": True,
            "n_boot": 20,
        }
        fields.update(over)
        return EvaluateRequest(**fields)  # type: ignore[arg-type]

    def cli_args(self, *, model: str | None = None) -> list[str]:
        """Общие CLI-опции путей для команд, указывающие на этот прогон."""
        return [
            *["--model", model or self.version],
            *["--config", str(CONFIG), "--split-config", str(SPLIT_CONFIG)],
            *["--labeler-config", str(LABELER)],
            *["--clean-dir", str(self.work / "data/interim/clean/v1")],
            *["--clean-manifest", str(self.work / "manifests/derived/clean-v1.json")],
            *["--labels-root", str(self.work / "data/labels")],
            *["--features-root", str(self.work / "data/features")],
            *["--manifests-dir", str(self.work / "manifests"), "--no-universe"],
            *["--artifacts-dir", str(self.work / "artifacts")],
        ]


def baseline_model(part1: Part1, name: str) -> Any:
    """Обученный бейзлайн ``name``, записанный в запуске модели."""
    root = part1.work / "artifacts/direction_state/1m"
    named = load_artifact(root / part1.version).manifest.metrics_summary["baselines"]
    assert isinstance(named, dict)
    return load_artifact(root / str(named[name])).model


@pytest.fixture(scope="session")
def part1(tmp_path_factory: pytest.TempPathFactory) -> Part1:
    work = tmp_path_factory.mktemp("part1")
    with in_repo():
        steps = run_reproduce_part1(raw_dir=Path(), workdir=work, fixtures=True)
    version = Registry(work / "artifacts").active("direction_state/1m")
    assert version is not None
    return Part1(work=work, steps=steps, version=version)
