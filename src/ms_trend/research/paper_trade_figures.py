"""PNG-графики paper trading, строятся только по JSON-отчёту (matplotlib, Agg).

Фиксированный стиль, без метки времени и тега Software в PNG: одинаковый отчёт даёт побайтово
одинаковые файлы при той же версии matplotlib.
"""
# ruff: noqa: ANN401  # pyplot и figures без типов (у matplotlib нет стабов)

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, cast

from ms_trend.core.errors import ConfigError

if TYPE_CHECKING:
    from pathlib import Path

_STYLE: Final[dict[str, Any]] = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
    "savefig.dpi": 110,
}
_COLORS: Final = {
    "model": "#1f6fb4",
    "model_raw": "#7fb3d9",
    "no_rd": "#2b8a3e",
    "rule_based": "#c8473d",
    "buy_and_hold": "#8a8a8a",
    "flat": "#000000",
    "oracle_label": "#c9b037",
}
_ORDER: Final = tuple(_COLORS)
_ORACLE_LABEL: Final = "oracle (upper bound, uses the future)"
_MS_PER_DAY: Final = 86_400_000


def _label(name: str) -> str:
    return _ORACLE_LABEL if name == "oracle_label" else name


def _equity(plt: Any, part: dict[str, Any], default: str, delays: list[str]) -> Any:
    eq = part["equity"]
    t0 = eq["ts_ms"][0] if eq["ts_ms"] else 0
    x = [(t - t0) / _MS_PER_DAY for t in eq["ts_ms"]]
    fig, axes = plt.subplots(1, len(delays), figsize=(6.5 * len(delays), 4.2), squeeze=False)
    for ax, delay in zip(axes[0], delays, strict=True):
        curves = eq["curves"][delay]
        for name in _ORDER:
            if name not in curves:
                continue
            ax.plot(
                x,
                curves[name][default],
                color=_COLORS[name],
                lw=1.6 if name == "model" else 1.0,
                ls="--" if name == "oracle_label" else "-",
                label=_label(name),
            )
        ax.set_title(f"entry delay {delay} bars, {default} bps per side")
        ax.set_xlabel("days from the first bar")
        ax.set_ylabel("cumulative PnL, bps (equal-weight portfolio)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def _costs(plt: Any, part: dict[str, Any], default: str, delays: list[str]) -> Any:
    res = part["results"][delays[0]]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name in _ORDER:
        if name not in res:
            continue
        costs = list(res[name])
        ax.plot(
            [float(c) for c in costs],
            [res[name][c]["total_bps"] for c in costs],
            marker="o",
            ms=3,
            color=_COLORS[name],
            ls="--" if name == "oracle_label" else "-",
            label=_label(name),
        )
    ax.axvline(float(default), color="#999999", lw=0.8, ls=":")
    ax.set_title(f"entry delay {delays[0]} bars")
    ax.set_xlabel("cost per side, bps")
    ax.set_ylabel("total PnL, bps")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def _days(plt: Any, part: dict[str, Any], default: str, delays: list[str]) -> Any:
    res = part["results"][delays[0]]
    names = [n for n in _ORDER if n in res]
    days = part["days"]
    width = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    for i, name in enumerate(names):
        ax.bar(
            [j + i * width for j in range(len(days))],
            [res[name][default]["per_day_bps"][d] for d in days],
            width,
            color=_COLORS[name],
            label=_label(name),
        )
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(days))], days, rotation=30)
    ax.axhline(0.0, color="#000000", lw=0.6)
    ax.set_title(f"entry delay {delays[0]} bars, {default} bps per side")
    ax.set_ylabel("portfolio PnL of the day, bps")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


def write_figures(report: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Отрисовать ``{equity,costs,days}_<part>.png`` для каждой части отчёта."""
    try:
        import matplotlib  # noqa: PLC0415  # опциональная группа `train`, ленивый импорт

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError as exc:
        msg = "figures need matplotlib: install the extra `train` (uv sync --extra train)"
        raise ConfigError(msg) from exc
    cfg = report["config"]
    default = f"{cfg['fee_bps'] + cfg['slippage_bps']:g}"
    delays = [str(d) for d in cfg["entry_delay_bars"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for part_name, part in report["parts"].items():
        for key, draw in (("equity", _equity), ("costs", _costs), ("days", _days)):
            with plt.rc_context(cast("Any", _STYLE)):
                fig = draw(plt, part, default, delays)
                path = out_dir / f"{key}_{part_name}.png"
                fig.savefig(path, format="png", metadata={"Software": None})
                plt.close(fig)
            written[f"{key}_{part_name}"] = path
    return written
