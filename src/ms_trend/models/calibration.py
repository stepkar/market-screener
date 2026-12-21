"""Калибровка вероятностей для моделей направления: temperature scaling и isotonic, только JSON.

Калибратор переводит вероятности модели ``(n, 3)`` (столбцы в порядке ``CLASSES``) в
откалиброванные вероятности той же формы. Поддерживаются следующие методы:

* ``identity`` — вход как float64 без изменений. Вариант по умолчанию для артефакта без калибровки.
* ``temperature`` (по умолчанию) — ``softmax(log(p) / T)``. Единственный параметр ``T`` подбирается
  детерминированным поиском золотого сечения по выпуклому log-loss; ``T = 1`` входит в кандидаты,
  так что log-loss на выборке подгонки не хуже ``identity``. Положительное ``T`` монотонно
  преобразует логарифмы вероятностей: порядок классов и argmax сохраняются (при равенстве float
  побеждает меньший код класса, как и везде).
* ``isotonic`` — по одной монотонной кривой на класс (равномощные бины, pool-adjacent-violators,
  линейная интерполяция между узлами), затем перенормировка строк. Кривые для классов разные,
  поэтому argmax МОЖЕТ измениться; долю изменений даёт ``CalibrationReport.argmax_changed_share``.
* ``prior_shift`` — два преобразования. ``apply`` — это temperature scaling выше: на нём
  принимается решение постпроцессинга, чтобы классы оставались настроены под macro-F1. ``output``
  переводит сглаженное распределение после постпроцессинга в вероятности, отдаваемые сервисом:
  ``softmax(log(p) / T_out + b)`` со смещением по классам (``b`` для NEUTRAL равно 0). Смещение
  возвращает априорные доли классов от обучения с весами классов обратно к реальным долям меток,
  поэтому отдаваемые вероятности соответствуют частотам, а решение BUY/SELL может иметь вероятность
  ниже, чем у NEUTRAL. ``fit_output_map`` находит ``(T_out, b)`` минимизацией выпуклого log-loss.

Все остальные методы отдают наружу само распределение решения (``output`` — тождественное).

Сохраняются только числа: ``to_json`` отдаёт обычные float с точным round-trip через ``json``, а
``load_calibrator`` строго проверяет ключи, типы и диапазоны. Все операции поэлементные или
выполняют суммирование по трём классам в фиксированном порядке, поэтому результат для строки не
зависит от остальных строк батча.

Калибровать нужно на строках, по которым модель не делала раннюю остановку. Для LightGBM val уже
выбирал число деревьев, поэтому вызывающий код (``models/tuning.py``) обучает калибратор на
отдельном срезе val; этот модуль работает только с переданными данными и не знает о разбиении.

Веса классов: модель, обученная со сбалансированными весами классов, завышает вероятности редких
классов на естественном распределении val. Температура не умеет сдвигать априоры классов, поэтому
на такой модели log-loss может почти не меняться; ``CalibrationReport.note`` сообщает об этом, если
средняя предсказанная доля класса сильно расходится с долей меток.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from ms_trend.core.errors import ArtifactError, DataValidationError
from ms_trend.core.types import DirectionState

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt
    from pydantic import JsonValue

Method = Literal["identity", "temperature", "isotonic", "prior_shift"]
METHODS: Final[tuple[str, ...]] = ("identity", "temperature", "isotonic")
"""Методы, которые обучает ``fit_calibrator``; ``prior_shift`` собирает ``models/tuning.py``."""
HEAD_METHODS: Final[tuple[str, ...]] = (*METHODS, "prior_shift")
MAX_OUTPUT_BIAS: Final = 20.0
CLASS_CODES: Final[tuple[int, ...]] = tuple(int(c) for c in sorted(DirectionState))
N_CLASSES: Final = len(CLASS_CODES)
PROB_FLOOR: Final = 1e-12
MIN_TEMPERATURE: Final = 0.05
MAX_TEMPERATURE: Final = 20.0
MIN_FIT_ROWS: Final = 50
DEFAULT_BINS: Final = 100
_SEARCH_ITERATIONS: Final = 120
_GOLDEN: Final = (math.sqrt(5.0) - 1.0) / 2.0
_PRIOR_SHIFT_NOTE: Final = 0.05
MIN_GAIN: Final = 1e-9
"""Минимальный выигрыш по log-loss, считающийся улучшением (ниже него оставляется identity)."""
_IDENTITY_KEYS: Final = frozenset({"method"})
_TEMPERATURE_KEYS: Final = frozenset({"method", "temperature"})
_ISOTONIC_KEYS: Final = frozenset({"method", "classes", "x", "y"})
_PRIOR_SHIFT_KEYS: Final = frozenset({"method", "temperature", "output_temperature", "output_bias"})


def _as_proba(proba: object) -> npt.NDArray[np.float64]:
    array = np.asarray(proba, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != N_CLASSES:  # noqa: PLR2004
        msg = f"probabilities must have shape (n, {N_CLASSES}), got {array.shape}"
        raise DataValidationError(msg)
    if not np.isfinite(array).all() or (array < 0.0).any():
        msg = "probabilities must be finite and non-negative"
        raise DataValidationError(msg)
    if array.shape[0] and not (_row_sum(array) > 0.0).all():
        msg = "every probability row must have a positive sum"
        raise DataValidationError(msg)
    return array


def _row_sum(a: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Сумма по трём столбцам классов в фиксированном порядке (не зависит от размера батча)."""
    return a[:, 0] + a[:, 1] + a[:, 2]


def _normalised(a: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return a / _row_sum(a)[:, None]


def _softmax(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    shifted = z - np.max(z, axis=1, keepdims=True)
    return _normalised(np.exp(shifted))


def log_loss_of(proba: npt.NDArray[np.float64], y: npt.NDArray[np.int8]) -> float:
    """Средний отрицательный логарифм правдоподобия меток ``y`` по нормированным ``proba``."""
    p = _normalised(np.clip(_as_proba(proba), PROB_FLOOR, 1.0))
    index = np.asarray(y, dtype=np.int64) - CLASS_CODES[0]
    if (
        index.shape != (p.shape[0],)
        or index.min(initial=0) < 0
        or index.max(initial=0) >= N_CLASSES
    ):
        msg = f"labels must be {p.shape[0]} codes in {CLASS_CODES}"
        raise DataValidationError(msg)
    return float(-np.log(p[np.arange(p.shape[0]), index]).mean())


class Calibrator(ABC):
    """Обученное преобразование вероятностей; ``apply`` — чистая функция от входа."""

    method: Method

    @abstractmethod
    def apply(self, proba: object) -> npt.NDArray[np.float64]:
        """Откалиброванные float64-вероятности формы ``(n, 3)``.

        Для ``temperature`` и ``isotonic`` суммы по строкам равны 1; ``identity`` возвращает вход
        как есть (выход float32-модели суммируется в 1 лишь с точностью ~1e-7).
        """

    @abstractmethod
    def to_json(self) -> dict[str, JsonValue]:
        """Представление калибратора для ``calibrator.json``."""

    def output(self, proba: object) -> npt.NDArray[np.float64]:
        """Отдаваемые наружу вероятности для распределения ``(n, 3)`` после постпроцессинга."""
        return _as_proba(proba)


def _check_temperature(t: object, name: str) -> None:
    if isinstance(t, bool) or not isinstance(t, float) or not math.isfinite(t):
        msg = f"{name} must be a finite float, got {t!r}"
        raise DataValidationError(msg)
    if not MIN_TEMPERATURE <= t <= MAX_TEMPERATURE:
        msg = f"{name} must be in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}], got {t!r}"
        raise DataValidationError(msg)


@dataclass(frozen=True)
class IdentityCalibrator(Calibrator):
    """Без калибровки: вероятности как float64 без изменений (и без перенормировки)."""

    method: Method = "identity"

    def apply(self, proba: object) -> npt.NDArray[np.float64]:
        return _as_proba(proba)

    def to_json(self) -> dict[str, JsonValue]:
        return {"method": "identity"}


@dataclass(frozen=True)
class TemperatureCalibrator(Calibrator):
    """``softmax(log(max(p, floor)) / T)``; ``T > 1`` сглаживает, ``T < 1`` заостряет."""

    temperature: float
    method: Method = "temperature"

    def __post_init__(self) -> None:
        _check_temperature(self.temperature, "temperature")

    def apply(self, proba: object) -> npt.NDArray[np.float64]:
        logits = np.log(np.clip(_as_proba(proba), PROB_FLOOR, 1.0))
        return _softmax(logits / self.temperature)

    def to_json(self) -> dict[str, JsonValue]:
        return {"method": "temperature", "temperature": self.temperature}


@dataclass(frozen=True)
class PriorShiftCalibrator(Calibrator):
    """Temperature scaling для решения и ``softmax(log(p) / T_out + b)`` на выход сервиса."""

    temperature: float
    output_temperature: float
    output_bias: tuple[float, float, float]
    method: Method = "prior_shift"

    def __post_init__(self) -> None:
        _check_temperature(self.temperature, "temperature")
        _check_temperature(self.output_temperature, "output_temperature")
        bias = self.output_bias
        if (
            not isinstance(bias, tuple)
            or len(bias) != N_CLASSES
            or not all(isinstance(b, float) and math.isfinite(b) for b in bias)
        ):
            msg = f"output_bias must be {N_CLASSES} finite floats, got {bias!r}"
            raise DataValidationError(msg)
        if bias[CLASS_CODES.index(0)] != 0.0 or max(abs(b) for b in bias) > MAX_OUTPUT_BIAS:
            msg = f"output_bias must be 0 for NEUTRAL and within ±{MAX_OUTPUT_BIAS}, got {bias!r}"
            raise DataValidationError(msg)

    def apply(self, proba: object) -> npt.NDArray[np.float64]:
        logits = np.log(np.clip(_as_proba(proba), PROB_FLOOR, 1.0))
        return _softmax(logits / self.temperature)

    def output(self, proba: object) -> npt.NDArray[np.float64]:
        logits = np.log(np.clip(_as_proba(proba), PROB_FLOOR, 1.0))
        bias = np.asarray(self.output_bias, dtype=np.float64)
        return _softmax(logits / self.output_temperature + bias[None, :])

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "method": "prior_shift",
            "temperature": self.temperature,
            "output_temperature": self.output_temperature,
            "output_bias": list(self.output_bias),
        }


@dataclass(frozen=True)
class IsotonicCalibrator(Calibrator):
    """Монотонные кривые по классам ``x[c] -> y[c]`` (линейно между узлами), с нормировкой строк."""

    x: tuple[tuple[float, ...], ...]
    y: tuple[tuple[float, ...], ...]
    method: Method = "isotonic"

    def __post_init__(self) -> None:
        if len(self.x) != N_CLASSES or len(self.y) != N_CLASSES:
            msg = f"isotonic calibrator needs {N_CLASSES} curves"
            raise DataValidationError(msg)
        for xs, ys in zip(self.x, self.y, strict=True):
            if not xs or len(xs) != len(ys):
                msg = "each isotonic curve needs equally many x and y knots (at least one)"
                raise DataValidationError(msg)
            a, b = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                msg = "isotonic knots must be finite"
                raise DataValidationError(msg)
            if (np.diff(a) <= 0.0).any() or a[0] < 0.0 or a[-1] > 1.0:
                msg = "isotonic x knots must be strictly increasing inside [0, 1]"
                raise DataValidationError(msg)
            if (np.diff(b) < 0.0).any() or b[0] < 0.0 or b[-1] > 1.0:
                msg = "isotonic y knots must be non-decreasing inside [0, 1]"
                raise DataValidationError(msg)

    def apply(self, proba: object) -> npt.NDArray[np.float64]:
        p = _as_proba(proba)
        out = np.empty_like(p)
        for c in range(N_CLASSES):
            out[:, c] = np.interp(p[:, c], self.x[c], self.y[c])
        return _normalised(np.clip(out, PROB_FLOOR, 1.0))

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "method": "isotonic",
            "classes": list(CLASS_CODES),
            "x": [list(xs) for xs in self.x],
            "y": [list(ys) for ys in self.y],
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Что сделала подгонка на своей выборке (``log_loss_*``) и дала ли она выигрыш."""

    method: str
    n: int
    log_loss_before: float
    log_loss_after: float
    improved: bool
    argmax_changed_share: float
    mean_proba: tuple[float, ...]
    label_share: tuple[float, ...]
    note: str

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "method": self.method,
            "n": self.n,
            "log_loss_before": self.log_loss_before,
            "log_loss_after": self.log_loss_after,
            "improved": self.improved,
            "argmax_changed_share": self.argmax_changed_share,
            "mean_proba": list(self.mean_proba),
            "label_share": list(self.label_share),
            "note": self.note,
        }


def _nll_of_beta(
    logits: npt.NDArray[np.float64], index: npt.NDArray[np.int64], beta: float
) -> float:
    z = logits * beta
    top = z.max(axis=1, keepdims=True)
    lse = top[:, 0] + np.log(np.exp(z - top).sum(axis=1))
    return float((lse - z[np.arange(z.shape[0]), index]).mean())


def _fit_temperature(proba: npt.NDArray[np.float64], index: npt.NDArray[np.int64]) -> float:
    """Минимум выпуклого log-loss по ``beta = 1 / T`` методом золотого сечения; без выигрыша — 1."""
    logits = np.log(np.clip(proba, PROB_FLOOR, 1.0))
    lo, hi = 1.0 / MAX_TEMPERATURE, 1.0 / MIN_TEMPERATURE
    a, b = lo, hi
    c = b - _GOLDEN * (b - a)
    d = a + _GOLDEN * (b - a)
    fc, fd = _nll_of_beta(logits, index, c), _nll_of_beta(logits, index, d)
    for _ in range(_SEARCH_ITERATIONS):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN * (b - a)
            fc = _nll_of_beta(logits, index, c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN * (b - a)
            fd = _nll_of_beta(logits, index, d)
    beta = (a + b) / 2.0
    if _nll_of_beta(logits, index, beta) < _nll_of_beta(logits, index, 1.0) - MIN_GAIN:
        return float(min(max(1.0 / beta, MIN_TEMPERATURE), MAX_TEMPERATURE))
    return 1.0


def _pool_adjacent_violators(
    values: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Неубывающая МНК-аппроксимация (pool adjacent violators), по значению на каждый вход."""
    level: list[float] = []
    weight: list[float] = []
    count: list[int] = []
    for value, w in zip(values.tolist(), weights.tolist(), strict=True):
        level.append(value)
        weight.append(w)
        count.append(1)
        while len(level) > 1 and level[-2] > level[-1]:
            total = weight[-2] + weight[-1]
            level[-2] = (level[-2] * weight[-2] + level[-1] * weight[-1]) / total
            weight[-2] = total
            count[-2] += count[-1]
            del level[-1], weight[-1], count[-1]
    return np.repeat(np.asarray(level, dtype=np.float64), count)


def _isotonic_curve(
    p: npt.NDArray[np.float64], hit: npt.NDArray[np.float64], n_bins: int
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    order = np.argsort(p, kind="stable")
    xs_parts, ys_parts, w_parts = [], [], []
    for chunk in np.array_split(order, min(n_bins, order.size)):
        xs_parts.append(float(p[chunk].mean()))
        ys_parts.append(float(hit[chunk].mean()))
        w_parts.append(float(chunk.size))
    xs = np.asarray(xs_parts)
    ys = np.asarray(ys_parts)
    ws = np.asarray(w_parts)
    unique, inverse = np.unique(xs, return_inverse=True)
    if unique.size != xs.size:
        weight = np.bincount(inverse, weights=ws)
        ys = np.bincount(inverse, weights=ys * ws) / weight
        xs, ws = unique, weight
    fitted = _pool_adjacent_violators(ys, ws)
    return tuple(float(v) for v in xs), tuple(float(min(max(v, 0.0), 1.0)) for v in fitted)


def _fit_isotonic(
    proba: npt.NDArray[np.float64], index: npt.NDArray[np.int64], n_bins: int
) -> IsotonicCalibrator:
    xs, ys = [], []
    for c in range(N_CLASSES):
        x, y = _isotonic_curve(proba[:, c], (index == c).astype(np.float64), n_bins)
        xs.append(x)
        ys.append(y)
    return IsotonicCalibrator(x=tuple(xs), y=tuple(ys))


def _note(
    method: str,
    before: float,
    after: float,
    mean: npt.NDArray[np.float64],
    share: npt.NDArray[np.float64],
) -> str:
    if after < before - MIN_GAIN:
        return ""
    shift = float(np.abs(mean - share).max())
    reason = (
        "the model already is calibrated on these rows"
        if shift < _PRIOR_SHIFT_NOTE
        else (
            "the mean predicted class shares differ from the label shares by up to "
            f"{shift:.3f} (class-weighted training moves the priors); {method} scaling cannot "
            "change class priors"
        )
    )
    return f"log-loss not improved ({before:.6f} -> {after:.6f}): {reason}"


def fit_calibrator(
    proba: object,
    y: object,
    method: str = "temperature",
    *,
    n_bins: int = DEFAULT_BINS,
) -> tuple[Calibrator, CalibrationReport]:
    """Обучить калибратор метода ``method`` по ``proba`` (``(n, 3)``) и меткам ``y`` (коды классов).

    Подгонка детерминирована. Для ``identity`` возвращается identity-калибратор с отчётом. Если
    обученный калибратор не снижает log-loss на этих строках, он заменяется на ``identity``
    (калибратор не должен ухудшать собственную выборку подгонки), а ``CalibrationReport.note``
    поясняет причину.
    """
    if method not in METHODS:
        msg = f"unknown calibration method {method!r}; supported: {list(METHODS)}"
        raise DataValidationError(msg)
    p = _as_proba(proba)
    labels = np.asarray(y)
    if labels.ndim != 1 or labels.shape[0] != p.shape[0] or labels.dtype.kind not in "iu":
        msg = f"y must be {p.shape[0]} integer codes, got shape {labels.shape} of {labels.dtype}"
        raise DataValidationError(msg)
    if not np.isin(labels, CLASS_CODES).all():
        msg = f"labels must be in {CLASS_CODES}"
        raise DataValidationError(msg)
    if p.shape[0] < MIN_FIT_ROWS:
        msg = f"calibration needs at least {MIN_FIT_ROWS} rows, got {p.shape[0]}"
        raise DataValidationError(msg)
    if n_bins < 2:  # noqa: PLR2004
        msg = "n_bins must be >= 2"
        raise DataValidationError(msg)
    index = labels.astype(np.int64) - CLASS_CODES[0]
    p = _normalised(p)
    fitted: Calibrator
    if method == "identity":
        fitted = IdentityCalibrator()
    elif method == "temperature":
        fitted = TemperatureCalibrator(_fit_temperature(p, index))
    else:
        fitted = _fit_isotonic(p, index, n_bins)
    before = log_loss_of(p, labels)
    after = log_loss_of(fitted.apply(p), labels)
    mean = p.mean(axis=0)
    share = np.bincount(index, minlength=N_CLASSES) / index.size
    note = _note(method, before, after, mean, share) if method != "identity" else ""
    improved = after < before - MIN_GAIN
    if method != "identity" and not improved:
        fitted, after = IdentityCalibrator(), before
    changed = float((np.argmax(fitted.apply(p), axis=1) != np.argmax(p, axis=1)).mean())
    report = CalibrationReport(
        method=fitted.method,
        n=int(p.shape[0]),
        log_loss_before=before,
        log_loss_after=after,
        improved=improved,
        argmax_changed_share=changed,
        mean_proba=tuple(float(v) for v in mean),
        label_share=tuple(float(v) for v in share),
        note=note,
    )
    return fitted, report


@dataclass(frozen=True)
class OutputMapReport:
    """Отчёт о подгонке преобразования отдаваемых вероятностей на своей выборке."""

    n: int
    output_temperature: float
    output_bias: tuple[float, float, float]
    log_loss_before: float
    log_loss_after: float
    improved: bool
    mean_before: tuple[float, ...]
    mean_after: tuple[float, ...]
    label_share: tuple[float, ...]

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "n": self.n,
            "output_temperature": self.output_temperature,
            "output_bias": list(self.output_bias),
            "log_loss_before": self.log_loss_before,
            "log_loss_after": self.log_loss_after,
            "improved": self.improved,
            "mean_before": list(self.mean_before),
            "mean_after": list(self.mean_after),
            "label_share": list(self.label_share),
        }


def _output_nll(
    theta: npt.NDArray[np.float64],
    logits: npt.NDArray[np.float64],
    onehot: npt.NDArray[np.float64],
    free: npt.NDArray[np.intp],
) -> tuple[float, npt.NDArray[np.float64]]:
    bias = np.zeros(N_CLASSES)
    bias[free] = theta[1:]
    z = logits * theta[0] + bias
    top = z.max(axis=1, keepdims=True)
    e = np.exp(z - top)
    total = e.sum(axis=1, keepdims=True)
    nll = float((top[:, 0] + np.log(total[:, 0]) - (z * onehot).sum(axis=1)).mean())
    resid = (e / total - onehot) / z.shape[0]
    grad = np.concatenate(([float((resid * logits).sum())], resid.sum(axis=0)[free]))
    return nll, grad


def fit_output_map(
    proba: object, y: object
) -> tuple[float, tuple[float, float, float], OutputMapReport]:
    """Найти ``(T_out, bias, report)`` для ``softmax(log(p) / T_out + bias)`` по ``proba`` и ``y``.

    Log-loss выпуклый по ``(1 / T_out, bias)``; запуск L-BFGS-B из ``(1, 0)`` детерминирован.
    Если подгонка не снижает log-loss на этих строках, возвращается тождественное преобразование
    (``T_out = 1``, ``bias = 0``).
    """
    from scipy.optimize import minimize  # noqa: PLC0415  # тяжёлый scipy нужен только при обучении

    p = _normalised(_as_proba(proba))
    labels = np.asarray(y)
    if labels.ndim != 1 or labels.shape[0] != p.shape[0] or labels.dtype.kind not in "iu":
        msg = f"y must be {p.shape[0]} integer codes, got shape {labels.shape} of {labels.dtype}"
        raise DataValidationError(msg)
    if not np.isin(labels, CLASS_CODES).all():
        msg = f"labels must be in {CLASS_CODES}"
        raise DataValidationError(msg)
    if p.shape[0] < MIN_FIT_ROWS:
        msg = f"the output map needs at least {MIN_FIT_ROWS} rows, got {p.shape[0]}"
        raise DataValidationError(msg)
    index = labels.astype(np.int64) - CLASS_CODES[0]
    onehot = np.eye(N_CLASSES)[index]
    logits = np.log(np.clip(p, PROB_FLOOR, 1.0))
    free = np.asarray([c for c in range(N_CLASSES) if CLASS_CODES[c] != 0], dtype=np.intp)
    bounds = [(1.0 / MAX_TEMPERATURE, 1.0 / MIN_TEMPERATURE)] + [
        (-MAX_OUTPUT_BIAS, MAX_OUTPUT_BIAS)
    ] * free.size
    result = minimize(
        _output_nll,
        np.concatenate(([1.0], np.zeros(free.size))),
        args=(logits, onehot, free),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    before = log_loss_of(p, labels)
    t_out = float(min(max(1.0 / float(result.x[0]), MIN_TEMPERATURE), MAX_TEMPERATURE))
    bias_full = np.zeros(N_CLASSES)
    bias_full[free] = result.x[1:]
    bias = (float(bias_full[0]), float(bias_full[1]), float(bias_full[2]))
    fitted = PriorShiftCalibrator(1.0, t_out, bias)
    after = log_loss_of(fitted.output(p), labels)
    improved = after < before - MIN_GAIN
    if not improved:
        t_out, bias, after = 1.0, (0.0, 0.0, 0.0), before
        fitted = PriorShiftCalibrator(1.0, t_out, bias)
    report = OutputMapReport(
        n=int(p.shape[0]),
        output_temperature=t_out,
        output_bias=bias,
        log_loss_before=before,
        log_loss_after=after,
        improved=improved,
        mean_before=tuple(float(v) for v in p.mean(axis=0)),
        mean_after=tuple(float(v) for v in fitted.output(p).mean(axis=0)),
        label_share=tuple(float(v) for v in np.bincount(index, minlength=N_CLASSES) / index.size),
    )
    return t_out, bias, report


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"calibrator {name} must be a number, got {value!r}"
        raise ArtifactError(msg)
    number = float(value)
    if not math.isfinite(number):
        msg = f"calibrator {name} must be finite"
        raise ArtifactError(msg)
    return number


def _curves(value: object, name: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, list) or len(value) != N_CLASSES:
        msg = f"calibrator {name} must hold {N_CLASSES} lists of numbers"
        raise ArtifactError(msg)
    curves = []
    for curve in value:
        if not isinstance(curve, list) or not curve:
            msg = f"calibrator {name} must hold {N_CLASSES} non-empty lists of numbers"
            raise ArtifactError(msg)
        curves.append(tuple(_number(v, name) for v in curve))
    return tuple(curves)


def load_calibrator(document: Mapping[str, object]) -> Calibrator:
    """Восстановить калибратор из ``calibrator.json``; любое отклонение — ``ArtifactError``."""
    if not isinstance(document, dict):
        msg = "calibrator.json must be a JSON object"
        raise ArtifactError(msg)
    method = document.get("method")
    keys = set(document)
    try:
        if method == "identity" and keys == _IDENTITY_KEYS:
            return IdentityCalibrator()
        if method == "temperature" and keys == _TEMPERATURE_KEYS:
            return TemperatureCalibrator(_number(document["temperature"], "temperature"))
        if method == "isotonic" and keys == _ISOTONIC_KEYS:
            if document["classes"] != list(CLASS_CODES):
                msg = f"calibrator classes must be {list(CLASS_CODES)}"
                raise ArtifactError(msg)
            return IsotonicCalibrator(x=_curves(document["x"], "x"), y=_curves(document["y"], "y"))
        if method == "prior_shift" and keys == _PRIOR_SHIFT_KEYS:
            bias = document["output_bias"]
            if not isinstance(bias, list) or len(bias) != N_CLASSES:
                msg = f"calibrator output_bias must be a list of {N_CLASSES} numbers"
                raise ArtifactError(msg)
            b0, b1, b2 = (_number(v, "output_bias") for v in bias)
            return PriorShiftCalibrator(
                temperature=_number(document["temperature"], "temperature"),
                output_temperature=_number(document["output_temperature"], "output_temperature"),
                output_bias=(b0, b1, b2),
            )
    except DataValidationError as exc:
        msg = f"calibrator.json: {exc}"
        raise ArtifactError(msg) from exc
    msg = f"calibrator.json: unknown method {method!r} or unexpected keys {sorted(keys)}"
    raise ArtifactError(msg)
