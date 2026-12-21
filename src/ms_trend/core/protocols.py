"""Структурные интерфейсы (Protocol) между слоями проекта."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Self, runtime_checkable

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping
    from pathlib import Path

    import numpy as np
    import numpy.typing as npt
    import pandas as pd
    from pydantic import JsonValue

    from ms_trend.core.domain import DecisionResult, ModelResult
    from ms_trend.core.types import Symbol, Task


@runtime_checkable
class WindowFeatureBuilder(Protocol):
    """Строит фичи из сырых окон ``(L, 6)``; единый код для обучения и инференса."""

    @property
    def name(self) -> str:
        """Имя набора фич."""
        ...

    @property
    def version(self) -> str:
        """Версия набора фич."""
        ...

    @property
    def window_length(self) -> int:
        """Число баров ``L`` в окне."""
        ...

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Имена выходных фич в порядке колонок."""
        ...

    def build(self, windows: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
        """Преобразовать окна формы ``(..., L, 6)`` в матрицу фич ``(..., F)``."""
        ...

    def schema(self) -> Mapping[str, object]:
        """Описание схемы фич."""
        ...

    def schema_hash(self) -> str:
        """Стабильный хеш схемы фич."""
        ...


@runtime_checkable
class Labeler(Protocol):
    """Построитель таргета; может заглядывать в будущее."""

    @property
    def task(self) -> Task:
        """Задача, для которой строится разметка."""
        ...

    @property
    def availability_lag_bars(self) -> int:
        """Сколько баров после бара метки проходит до того, как метка станет известна."""
        ...

    def label(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Колонки: ``label``, ``event_ts``, ``label_available_ts``, ``undefined_reason`` и др."""
        ...


@runtime_checkable
class Model(Protocol):
    """Отдельная модель для одной задачи."""

    @property
    def task(self) -> Task:
        """Задача, которую решает модель."""
        ...

    @property
    def classes_(self) -> tuple[int, ...]:
        """Коды классов в порядке колонок ``predict_proba``."""
        ...

    def fit(
        self,
        X: npt.NDArray[np.float32],  # noqa: N803  # соглашение sklearn
        y: npt.NDArray[np.int8],
        *,
        eval_set: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Обучить модель и вернуть ``self``."""
        ...

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:  # noqa: N803  # соглашение sklearn
        """Вероятности классов формы ``(len(X), len(classes_))``."""
        ...

    def save(self, path: Path) -> None:
        """Сохранить модель в ``path``."""
        ...

    @classmethod
    def load(cls, path: Path) -> Self:
        """Загрузить модель из ``path``."""
        ...


@runtime_checkable
class Tracker(Protocol):
    """Приёмник для трекинга экспериментов."""

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Прикрепить теги к текущему запуску."""
        ...

    def log_params(self, params: Mapping[str, JsonValue]) -> None:
        """Залогировать параметры запуска."""
        ...

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Залогировать метрики, опционально на заданном шаге."""
        ...

    def log_artifact(self, path: Path) -> None:
        """Загрузить файл как артефакт."""
        ...


@runtime_checkable
class Publisher(Protocol):
    """Исходящий приёмник результатов."""

    async def publish(self, result: ModelResult | DecisionResult) -> None:
        """Опубликовать один результат; при ошибке бросить ``PublishError``."""
        ...

    async def aclose(self) -> None:
        """Освободить ресурсы."""
        ...


@runtime_checkable
class HistoryProvider(Protocol):
    """Источник исторических минутных баров."""

    def fetch(self, symbol: Symbol, start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
        """MarketBars для ``symbol`` за интервал от ``start`` до ``end``."""
        ...


@runtime_checkable
class Clock(Protocol):
    """Внедряемый источник времени."""

    def now(self) -> dt.datetime:
        """Текущее время в UTC (timezone-aware)."""
        ...
