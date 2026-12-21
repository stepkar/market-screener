"""Иерархия исключений проекта."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from ms_trend.core.types import Task, Timeframe


class MarketScreenerError(Exception):
    """Базовый класс для всех исключений проекта."""


class ConfigError(MarketScreenerError):
    """Некорректная или нечитаемая конфигурация."""


class DataValidationError(MarketScreenerError):
    """Входные данные нарушают контракт."""


class InsufficientHistoryError(MarketScreenerError):
    """Недостаточно баров для расчёта фич или предсказаний."""

    def __init__(self, required: int, available: int) -> None:
        self.required = required
        self.available = available
        super().__init__(f"insufficient history: required {required} bars, available {available}")


class ContractError(MarketScreenerError):
    """Сообщение или артефакт нарушает версионированный контракт."""


class LeakageError(MarketScreenerError):
    """Обнаружена утечка из будущего."""


class ArtifactError(MarketScreenerError):
    """Ошибка артефакта модели."""


class ArtifactExistsError(ArtifactError):
    """Каталог версии с таким же хешем содержимого уже существует (версии неизменяемы)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"artifact already exists: {path}")


class ModelIncompatibleError(ArtifactError):
    """Артефакт модели несовместим с текущим кодом или схемой фич."""


class ModelNotFoundError(ArtifactError):
    """Не найден артефакт модели для запрошенной задачи и таймфрейма."""

    def __init__(self, task: Task, timeframe: Timeframe) -> None:
        self.task = task
        self.timeframe = timeframe
        super().__init__(f"model not found: task={task.value} timeframe={timeframe.value}")


class PublishError(MarketScreenerError):
    """Не удалось опубликовать сигнал."""
