"""Потокобезопасные метрики Prometheus для сервиса инференса.

Формат экспозиции формируется вручную (без клиентской библиотеки). Значения меток
санитизируются и экранируются. Бакеты гистограмм накопительные, включая ``+Inf``.
"""

from __future__ import annotations

import math
import threading
from typing import Final

_BUCKET_BOUNDS: Final = (5, 10, 25, 50, 100, 250, 500)
STAGES: Final = ("validate", "features", "predict", "postprocess", "other", "publish")
_STAGE_BOUNDS: Final = (0.1, 0.5, 1, 2, 5, 10, 25, 50, 100)
_STAGE_LATENCY: Final = "ms_stage_latency_ms"
_WINDOWS: Final = "ms_windows_total"
_DUPLICATES: Final = "ms_duplicates_total"
_PUBLISHED: Final = "ms_published_total"
_FAULTS: Final = "ms_service_faults_total"
_LATENCY: Final = "ms_window_latency_ms"
_BUDGET: Final = "ms_latency_budget_exceeded_total"
_MODELS: Final = "ms_models_loaded"
_PUBLISH_ERRORS: Final = "ms_publish_errors_total"
_OUTBOX: Final = "ms_outbox_pending"
_OUTBOX_DEAD: Final = "ms_outbox_dead"


def sanitize_label(value: str) -> str:
    """Значение метки Prometheus: экранировать кавычки, слэши и переносы; убрать спецсимволы."""
    chars: list[str] = []
    for char in value:
        if char == "\\":
            chars.append("\\\\")
        elif char == "\n":
            chars.append("\\n")
        elif char == '"':
            chars.append('\\"')
        elif char.isprintable():
            chars.append(char)
        else:
            chars.append("_")
    return "".join(chars)


def _format_float(value: float) -> str:
    if not math.isfinite(value):
        return "0"
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


class ServiceMetrics:
    """Счётчики и гистограмма задержек под одной блокировкой."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._windows: dict[tuple[str, str], int] = {}
        self._duplicates = 0
        self._published = 0
        self._publish_errors = 0
        self._exceeded = 0
        self._latency_sum = 0.0
        self._latency_count = 0
        self._buckets = dict.fromkeys(_BUCKET_BOUNDS, 0)
        self._inf = 0
        self._stages = {stage: _StageHistogram() for stage in STAGES}

    def observe_stage(self, stage: str, latency_ms: float) -> None:
        """Записать время одного этапа пайплайна (из :data:`STAGES`) в миллисекундах."""
        if stage not in self._stages:
            msg = f"unknown stage {stage!r}"
            raise ValueError(msg)
        value = math.inf if not math.isfinite(latency_ms) else max(0.0, latency_ms)
        with self._lock:
            self._stages[stage].observe(value)

    def inc_window(self, status: str, reason: str) -> None:
        """Учесть исход обработки одного окна (или элемента)."""
        key = (sanitize_label(status), sanitize_label(reason))
        with self._lock:
            self._windows[key] = self._windows.get(key, 0) + 1

    def inc_duplicate(self) -> None:
        """Учесть один дубликат."""
        with self._lock:
            self._duplicates += 1

    def inc_published(self) -> None:
        """Учесть один результат, помеченный к публикации."""
        with self._lock:
            self._published += 1

    def inc_publish_error(self) -> None:
        """Учесть неуспешную серию попыток публикации (результат остаётся в outbox)."""
        with self._lock:
            self._publish_errors += 1

    def inc_budget_exceeded(self) -> None:
        """Учесть окно, превысившее бюджет задержки."""
        with self._lock:
            self._exceeded += 1

    def observe_latency(self, latency_ms: float) -> None:
        """Записать задержку обработки одного окна в миллисекундах."""
        if not math.isfinite(latency_ms):
            value = math.inf
        elif latency_ms < 0:
            value = 0.0
        else:
            value = latency_ms
        with self._lock:
            self._latency_count += 1
            if math.isfinite(value):
                self._latency_sum += value
            for bound in _BUCKET_BOUNDS:
                if value <= bound:
                    self._buckets[bound] += 1
            self._inf += 1

    def render(
        self,
        *,
        service_faults: int,
        models_loaded: int,
        outbox_pending: int = 0,
        outbox_dead: int = 0,
    ) -> str:
        """Текстовая экспозиция Prometheus с завершающим переводом строки."""
        with self._lock:
            windows = dict(self._windows)
            duplicates = self._duplicates
            published = self._published
            publish_errors = self._publish_errors
            exceeded = self._exceeded
            latency_sum = self._latency_sum
            latency_count = self._latency_count
            buckets = dict(self._buckets)
            inf = self._inf
            stages = {stage: hist.copy() for stage, hist in self._stages.items()}
        lines: list[str] = []
        _labeled_counter(lines, _WINDOWS, "Windows by status and reason", windows)
        _counter(lines, _DUPLICATES, "Duplicate windows", duplicates)
        _counter(lines, _PUBLISHED, "Results marked for publish", published)
        _counter(lines, _FAULTS, "Service-side faults", service_faults)
        _histogram(lines, latency_sum, latency_count, buckets, inf)
        _counter(lines, _BUDGET, "Windows over the latency budget", exceeded)
        _stage_histograms(lines, stages)
        _gauge(lines, _MODELS, "Active models loaded", models_loaded)
        _counter(lines, _PUBLISH_ERRORS, "Failed result publications", publish_errors)
        _gauge(lines, _OUTBOX, "Results waiting in the outbox", outbox_pending)
        _gauge(lines, _OUTBOX_DEAD, "Results the receiver rejected for good", outbox_dead)
        return "\n".join(lines) + "\n"


class _StageHistogram:
    """Накопительная гистограмма одного этапа; вызывающий держит блокировку метрик."""

    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0
        self.buckets = dict.fromkeys(_STAGE_BOUNDS, 0)

    def observe(self, value: float) -> None:
        self.count += 1
        if math.isfinite(value):
            self.total += value
        for bound in _STAGE_BOUNDS:
            if value <= bound:
                self.buckets[bound] += 1

    def copy(self) -> _StageHistogram:
        other = _StageHistogram()
        other.total, other.count, other.buckets = self.total, self.count, dict(self.buckets)
        return other


def _stage_histograms(lines: list[str], stages: dict[str, _StageHistogram]) -> None:
    lines.append(f"# HELP {_STAGE_LATENCY} Pipeline stage latency in milliseconds")
    lines.append(f"# TYPE {_STAGE_LATENCY} histogram")
    for stage in STAGES:
        hist = stages[stage]
        for bound in _STAGE_BOUNDS:
            lines.append(
                f'{_STAGE_LATENCY}_bucket{{stage="{stage}",le="{bound}"}} {hist.buckets[bound]}'
            )
        lines.append(f'{_STAGE_LATENCY}_bucket{{stage="{stage}",le="+Inf"}} {hist.count}')
        lines.append(f'{_STAGE_LATENCY}_sum{{stage="{stage}"}} {_format_float(hist.total)}')
        lines.append(f'{_STAGE_LATENCY}_count{{stage="{stage}"}} {hist.count}')


def _counter(lines: list[str], name: str, help_text: str, value: int) -> None:
    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} counter")
    lines.append(f"{name} {value}")


def _gauge(lines: list[str], name: str, help_text: str, value: int) -> None:
    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} gauge")
    lines.append(f"{name} {value}")


def _labeled_counter(
    lines: list[str], name: str, help_text: str, samples: dict[tuple[str, str], int]
) -> None:
    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} counter")
    for status, reason in sorted(samples):
        value = samples[(status, reason)]
        lines.append(f'{name}{{status="{status}",reason="{reason}"}} {value}')


def _histogram(
    lines: list[str],
    latency_sum: float,
    latency_count: int,
    buckets: dict[int, int],
    inf: int,
) -> None:
    lines.append(f"# HELP {_LATENCY} Window processing latency in milliseconds")
    lines.append(f"# TYPE {_LATENCY} histogram")
    for bound in _BUCKET_BOUNDS:
        lines.append(f'{_LATENCY}_bucket{{le="{bound}"}} {buckets[bound]}')
    lines.append(f'{_LATENCY}_bucket{{le="+Inf"}} {inf}')
    lines.append(f"{_LATENCY}_sum {_format_float(latency_sum)}")
    lines.append(f"{_LATENCY}_count {latency_count}")
