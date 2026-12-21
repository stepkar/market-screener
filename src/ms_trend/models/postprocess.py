"""Stateless-постпроцессинг откалиброванных вероятностей направления.

На вход ``Postprocessor.apply`` подаётся ОДИН массив ``(n, k, 3)``: для каждого из ``n`` окон
откалиброванные вероятности ``k`` последних позиций окна (индекс 0 — самая ранняя, ``k-1`` —
конец окна). Выход — чистая функция этого массива и четырёх параметров (``smoothing``, ``k``,
``tau_conf``, ``n_confirm``); здесь нет истории, внутреннего состояния и зависимости от батча:
строка ``i`` выхода равна выходу для одной строки ``i``.

Шаги, все каузальные внутри ``k`` позиций:

1. **Сглаживание** ряда ``s_t`` по позициям ``0..t``: ``none`` (``s_t = p_t``), ``mean`` (текущее
   среднее по ``p_0..p_t``) или ``ema`` (``s_0 = p_0``, далее ``s_t = a*p_t + (1-a)*s_(t-1)`` при
   ``a = 2/(k+1)``). Решение принимается по ``s_(k-1)`` — сглаженным вероятностям на конце окна;
   строки перенормируются так, чтобы сумма равнялась 1.
2. **Порог уверенности**: при ``max s_(k-1) < tau_conf`` выдаётся ``NEUTRAL`` с ``abstained=True``
   (причина ``low_confidence``); при ``tau_conf = 0`` воздержания нет.
3. **Гистерезис**: ``BUY_HOLD`` / ``SELL_HOLD`` выдаётся только если сглаженный argmax равен этому
   классу на каждой из последних ``n_confirm`` позиций; иначе ``NEUTRAL`` (без воздержания,
   причина ``unconfirmed``). Stateless-функция не может «удерживать предыдущее состояние», поэтому
   неподтверждённое переключение откатывается в ``NEUTRAL``.

``confidence`` — сглаженная вероятность ВЫДАННОГО класса. ``raw_labels`` — argmax до шагов 2 и 3.
Равенство вероятностей классов разрешается в пользу меньшего кода (``np.argmax``).

В офлайн-матрице на каждый конец окна приходится одна строка, поэтому ``k`` позиций строки — это
строки того же символа за ``k-1`` предыдущих минут (``position_index``). Если какой-то из них нет
(первые ``k-1`` строк после пропуска или начала сегмента, либо строка без метки), строка получает
``complete=False`` и не имеет офлайн-выхода постпроцессинга; в онлайне фичи всех позиций считаются
напрямую из 64-барного окна (``direction_head.py``), поэтому там всегда доступны все ``k`` позиций.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
from pydantic import ValidationError

from ms_trend.core.config import PostprocessConfig
from ms_trend.core.errors import ArtifactError, DataValidationError
from ms_trend.data.sampling import MINUTE_MS
from ms_trend.models.calibration import CLASS_CODES

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt
    from pydantic import JsonValue

_NEUTRAL: Final = CLASS_CODES.index(0)
_N_CLASSES: Final = len(CLASS_CODES)
_PROBA_NDIM: Final = 3
REASON_LOW_CONFIDENCE: Final = "low_confidence"
REASON_UNCONFIRMED: Final = "unconfirmed"


@dataclass(frozen=True, eq=False)
class PostprocessOutput:
    """Пооконный результат постпроцессинга (массивы длины ``n``).

    ``proba`` — сглаженное распределение на конце окна, по которому принято решение; ``last_proba``
    — откалиброванное, но не сглаженное распределение на конце окна; ``model_proba`` —
    неоткалиброванный выход модели на конце окна. ``served_proba`` / ``served_confidence`` — то,
    что отдаёт сервис: результат ``calibrator.output(proba)`` и его значение на выбранном классе
    (совпадают с ``proba`` / ``confidence``, если калибратор не ``prior_shift``). Последние три
    поля заполняет ``DirectionHead`` (из ``Postprocessor.apply`` они равны ``None``).
    """

    labels: npt.NDArray[np.int8]
    raw_labels: npt.NDArray[np.int8]
    proba: npt.NDArray[np.float64]
    last_proba: npt.NDArray[np.float64]
    confidence: npt.NDArray[np.float64]
    abstained: npt.NDArray[np.bool_]
    unconfirmed: npt.NDArray[np.bool_]
    model_proba: npt.NDArray[np.float64] | None = None
    served_proba: npt.NDArray[np.float64] | None = None
    served_confidence: npt.NDArray[np.float64] | None = None

    def reported(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Отдаваемые наружу ``(вероятности, уверенность)``: ``served_*``, если заполнены."""
        if self.served_proba is None or self.served_confidence is None:
            return self.proba, self.confidence
        return self.served_proba, self.served_confidence

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def reasons(self) -> list[str | None]:
        """Причина для каждого окна: ``low_confidence`` / ``unconfirmed`` / ``None``."""
        return [
            REASON_LOW_CONFIDENCE if a else REASON_UNCONFIRMED if u else None
            for a, u in zip(self.abstained.tolist(), self.unconfirmed.tolist(), strict=True)
        ]


@dataclass(frozen=True)
class Postprocessor:
    """Четыре параметра постпроцессинга и чистая функция, которую они задают."""

    smoothing: str
    k: int
    tau_conf: float
    n_confirm: int

    def __post_init__(self) -> None:
        try:
            PostprocessConfig.model_validate(
                {
                    "smoothing": self.smoothing,
                    "k": self.k,
                    "tau_conf": self.tau_conf,
                    "n_confirm": self.n_confirm,
                },
                strict=True,
            )
        except ValidationError as exc:
            msg = f"invalid post-processing parameters: {exc.errors()[0]['msg']}"
            raise DataValidationError(msg) from exc

    @classmethod
    def from_config(cls, config: PostprocessConfig) -> Postprocessor:
        return cls(config.smoothing, config.k, config.tau_conf, config.n_confirm)

    @classmethod
    def from_json(cls, document: Mapping[str, Any]) -> Postprocessor:
        """Строгое чтение ``postprocess.json``: ровно четыре ключа, точные типы и диапазоны."""
        keys = {"smoothing", "k", "tau_conf", "n_confirm"}
        if not isinstance(document, dict) or set(document) != keys:
            msg = f"postprocess.json must be an object with exactly the keys {sorted(keys)}"
            raise ArtifactError(msg)
        tau = document["tau_conf"]
        if isinstance(tau, int) and not isinstance(tau, bool):
            tau = float(tau)
        try:
            return cls(
                smoothing=document["smoothing"],
                k=document["k"],
                tau_conf=tau,
                n_confirm=document["n_confirm"],
            )
        except DataValidationError as exc:
            msg = f"postprocess.json: {exc}"
            raise ArtifactError(msg) from exc

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "smoothing": self.smoothing,
            "k": self.k,
            "tau_conf": float(self.tau_conf),
            "n_confirm": self.n_confirm,
        }

    def _smoothed(self, p: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if self.smoothing == "none":
            return p
        out = np.empty_like(p)
        if self.smoothing == "mean":
            total = np.zeros_like(p[:, 0])
            for t in range(self.k):
                total = total + p[:, t]
                out[:, t] = total / float(t + 1)
            return out
        alpha = 2.0 / (self.k + 1.0)
        state = p[:, 0]
        out[:, 0] = state
        for t in range(1, self.k):
            state = alpha * p[:, t] + (1.0 - alpha) * state
            out[:, t] = state
        return out

    def apply(self, proba: object) -> PostprocessOutput:
        """Выполнить постпроцессинг откалиброванных вероятностей ``(n, k, 3)``; см. докстринг."""
        p = np.asarray(proba, dtype=np.float64)
        if p.ndim != _PROBA_NDIM or p.shape[1] != self.k or p.shape[2] != _N_CLASSES:
            msg = f"expected probabilities of shape (n, {self.k}, {_N_CLASSES}), got {p.shape}"
            raise DataValidationError(msg)
        if not np.isfinite(p).all() or (p < 0.0).any():
            msg = "probabilities must be finite and non-negative"
            raise DataValidationError(msg)
        if not ((p[..., 0] + p[..., 1] + p[..., 2]) > 0.0).all():
            msg = "every probability row must have a positive sum"
            raise DataValidationError(msg)
        smooth = self._smoothed(p)
        last = smooth[:, -1]
        last = last / (last[:, 0] + last[:, 1] + last[:, 2])[:, None]
        end = p[:, -1]
        end = end / (end[:, 0] + end[:, 1] + end[:, 2])[:, None]
        top = np.argmax(last, axis=1)
        rows = np.arange(p.shape[0])
        abstained = last[rows, top] < self.tau_conf
        held = (np.argmax(smooth[:, self.k - self.n_confirm :], axis=2) == top[:, None]).all(axis=1)
        unconfirmed = ~abstained & (top != _NEUTRAL) & ~held
        chosen = np.where(abstained | unconfirmed, _NEUTRAL, top)
        codes = np.asarray(CLASS_CODES, dtype=np.int8)
        return PostprocessOutput(
            labels=codes[chosen],
            raw_labels=codes[top],
            proba=last,
            last_proba=end,
            confidence=last[rows, chosen],
            abstained=abstained,
            unconfirmed=unconfirmed,
        )


def position_index(
    symbols: Sequence[object] | npt.NDArray[np.object_] | pd.Series,
    timestamps_ms: npt.NDArray[np.int64],
    k: int,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.bool_]]:
    """Для каждой строки найти индексы её ``k`` позиций окна: ``(index (n, k), complete (n,))``.

    Столбец ``j`` (0 — самая ранняя, ``k-1`` — сама строка) содержит индекс строки того же символа
    на ``k-1-j`` минут раньше, либо ``-1``, если такой строки нет. Последовательные минуты одного
    символа образуют один сегмент (разрыв — граница сегмента), поэтому у полной строки все позиции
    лежат внутри её сегмента. ``complete`` равно ``True``, если в строке нет ``-1``. Порядок строк
    произвольный; дублирующийся ключ ``(symbol, minute)`` вызывает ``DataValidationError``.
    """
    if k < 1:
        msg = "k must be >= 1"
        raise DataValidationError(msg)
    stamps = np.asarray(timestamps_ms, dtype=np.int64)
    if stamps.ndim != 1 or (stamps % MINUTE_MS != 0).any() or (stamps < 0).any():
        msg = "timestamps must be non-negative whole minutes in epoch milliseconds"
        raise DataValidationError(msg)
    codes, _ = pd.factorize(pd.Series(symbols).astype(str))
    if codes.shape != stamps.shape:
        msg = "symbols and timestamps differ in length"
        raise DataValidationError(msg)
    minutes = stamps // MINUTE_MS
    span = int(minutes.max(initial=0)) + k + 2
    key = codes.astype(np.int64) * span + minutes
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    if (np.diff(sorted_key) == 0).any():
        msg = "duplicate (symbol, timestamp) keys"
        raise DataValidationError(msg)
    index = np.full((stamps.size, k), -1, dtype=np.intp)
    for j in range(k):
        want = key - (k - 1 - j)
        pos = np.searchsorted(sorted_key, want)
        pos_in = np.minimum(pos, max(sorted_key.size - 1, 0))
        hit = (pos < sorted_key.size) & (sorted_key[pos_in] == want)
        index[:, j] = np.where(hit, order[pos_in], -1)
    return index, np.asarray((index >= 0).all(axis=1), dtype=np.bool_)


def contiguous_groups(
    symbols: Sequence[object] | npt.NDArray[np.object_] | pd.Series,
    timestamps_ms: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """Идентификаторы непрерывных серий для строк в переданном порядке: новый id при смене символа
    или шаге, отличном от ровно одной минуты. Передавать как ``groups`` в
    ``evaluation.direction_metrics`` (переключения и задержки не пересекают границы серий)."""
    stamps = np.asarray(timestamps_ms, dtype=np.int64)
    names = np.asarray(pd.Series(symbols).astype(str).to_numpy())
    if names.shape != stamps.shape:
        msg = "symbols and timestamps differ in length"
        raise DataValidationError(msg)
    if stamps.size == 0:
        return np.zeros(0, dtype=np.int64)
    new = np.concatenate(([False], (names[1:] != names[:-1]) | (np.diff(stamps) != MINUTE_MS)))
    return np.asarray(np.cumsum(new), dtype=np.int64)
