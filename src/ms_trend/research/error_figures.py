"""PNG-графики анализа ошибок, строятся только по словарю анализа (matplotlib, Agg).

Стиль зафиксирован, а PNG не содержит метку времени и тег Software, поэтому одинаковый анализ даёт
побайтово одинаковые файлы при той же версии matplotlib.
"""
# ruff: noqa: ANN401  # pyplot и figures без типов (у matplotlib нет стабов)

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, cast

from ms_trend.core.errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

FIGURE_FILES: Final = {
    "confusion": "confusion.png",
    "boundary": "errors_by_boundary.png",
    "regimes": "macro_f1_by_regime.png",
    "days": "macro_f1_by_day.png",
    "hours": "errors_by_hour.png",
    "reliability": "reliability.png",
    "baselines": "baselines.png",
    "ablation_rd": "ablation_rd.png",
}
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
    "rule_based": "#c8473d",
    "majority": "#8a8a8a",
    "model_raw": "#7fb3d9",
    "stratified": "#c9b037",
    "val": "#2b8a3e",
    "miss": "#c8473d",
    "false_alarm": "#e0a030",
    "wrong_sign": "#6a3d9a",
}
_LABELS: Final = {
    "model": "model (head)",
    "rule_based": "rule-based",
    "majority": "majority",
    "model_raw": "model, raw argmax",
    "stratified": "stratified",
}
_CLASSES: Final = ("SELL", "NEUTRAL", "BUY")
_REGIME_ORDER: Final = ("low", "mid", "high")
_DARK_CELL: Final = 0.55


def _num(value: Any) -> float:
    return float("nan") if value is None else float(value)


def _confusion(plt: Any, analysis: dict[str, Any]) -> Any:
    test, val = analysis["test"], analysis["val"]
    panels = [
        ("test: rule-based", test["confusion"]["rule_based"]),
        ("test: model, raw argmax", test["confusion"]["model_raw"]),
        ("test: model (head)", test["confusion"]["model"]),
        ("val: model (head)", val["confusion"]["model"]),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 3.9))
    for ax, (title, cm) in zip(axes, panels, strict=True):
        norm = [[c / max(sum(row), 1) for c in row] for row in cm]
        ax.imshow(norm, vmin=0.0, vmax=1.0, cmap="Blues")
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{norm[i][j]:.2f}\n{cm[i][j]}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if norm[i][j] > _DARK_CELL else "black",
                )
        ax.set_xticks(range(3), _CLASSES)
        ax.set_yticks(range(3), _CLASSES)
        ax.set_xlabel("predicted")
        ax.set_title(title)
    axes[0].set_ylabel("true (row-normalised, count)")
    fig.tight_layout()
    return fig


def _boundary(plt: Any, analysis: dict[str, Any]) -> Any:
    rows = [r for r in analysis["val"]["tables"]["boundary"] if r["n"] > 0]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    width = 0.27
    for i, (key, label) in enumerate(
        (
            ("miss", "miss (event -> NEUTRAL)"),
            ("false_alarm", "false alarm (NEUTRAL -> event)"),
            ("wrong_sign", "wrong sign (BUY <-> SELL)"),
        )
    ):
        xs = [j + (i - 1) * width for j in range(len(rows))]
        ax.bar(xs, [_num(r[key]) for r in rows], width, label=label, color=_COLORS[key])
    ax.set_xticks(
        range(len(rows)), [f"{r['key']}\n{100 * r['share']:.1f}% rows" for r in rows], fontsize=8
    )
    ax.set_ylabel("rate")
    ax.set_title(
        "val: error types by distance (bars) to the nearest true state change\n"
        "miss and wrong sign: share of true events; false alarm: share of true NEUTRAL",
        fontsize=9,
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def _regimes(plt: Any, analysis: dict[str, Any]) -> Any:
    test, val = analysis["test"]["periods"], analysis["val"]["tables"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, level, title in (
        (axes[0], "sigma", "volatility regime (train sigma terciles)"),
        (axes[1], "liquidity", "liquidity tercile (train traded value)"),
    ):
        keys = [k for k in _REGIME_ORDER if any(s["key"] == k for s in test[level]["model"])]
        width = 0.2
        series = [
            ("test model", [_pick(test[level]["model"], k) for k in keys], _COLORS["model"]),
            (
                "test rule-based",
                [_pick(test[level]["rule_based"], k) for k in keys],
                _COLORS["rule_based"],
            ),
            (
                "test majority",
                [_pick(test[level]["majority"], k) for k in keys],
                _COLORS["majority"],
            ),
            ("val model", [_pick(val[level], k) for k in keys], _COLORS["val"]),
        ]
        for i, (label, values, color) in enumerate(series):
            ax.bar(
                [j + (i - 1.5) * width for j in range(len(keys))],
                values,
                width,
                label=label,
                color=color,
            )
        ax.set_xticks(range(len(keys)), keys)
        ax.set_ylim(0, 0.65)
        ax.set_title(title)
        ax.set_ylabel("macro-F1")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def _pick(rows: list[dict[str, Any]], key: str) -> float:
    for row in rows:
        if row["key"] == key:
            return _num(row["macro_f1"])
    return float("nan")


def _days(plt: Any, analysis: dict[str, Any]) -> Any:
    test, val = analysis["test"]["periods"]["day"], analysis["val"]["tables"]["day"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, title, series in (
        (
            axes[0],
            "test (journaled run)",
            [(n, test[n], _COLORS[n]) for n in ("model", "rule_based", "majority")],
        ),
        (
            axes[1],
            "val (development)",
            [
                (
                    "model",
                    [{"key": r["key"], "macro_f1": r["macro_f1"]} for r in val],
                    _COLORS["val"],
                ),
                (
                    "rule_based",
                    [{"key": r["key"], "macro_f1": r["rule_macro_f1"]} for r in val],
                    _COLORS["rule_based"],
                ),
            ],
        ),
    ):
        for name, rows, color in series:
            ax.plot(
                [r["key"][5:] for r in rows],
                [_num(r["macro_f1"]) for r in rows],
                marker="o",
                label=_LABELS[name],
                color=color,
            )
        ax.set_title(title)
        ax.set_xlabel("UTC day (MM-DD)")
        ax.tick_params(axis="x", labelrotation=45)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("macro-F1")
    axes[0].set_ylim(0.2, 0.6)
    fig.tight_layout()
    return fig


def _hours(plt: Any, analysis: dict[str, Any]) -> Any:
    rows = analysis["val"]["tables"]["hour"]
    hours = [int(r["key"]) for r in rows]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    twin = ax.twinx()
    twin.bar(
        hours,
        [_num(r["prevalence"]) for r in rows],
        color="#dddddd",
        zorder=0,
        label="true event share (right)",
    )
    twin.set_ylabel("share of true BUY/SELL rows")
    twin.grid(False)
    ax.set_zorder(twin.get_zorder() + 1)
    ax.patch.set_visible(False)
    for key, label in (
        ("miss", "miss rate"),
        ("false_alarm", "false alarm rate"),
        ("wrong_sign", "wrong sign rate"),
    ):
        ax.plot(
            hours, [_num(r[key]) for r in rows], marker="o", ms=3, label=label, color=_COLORS[key]
        )
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("UTC hour")
    ax.set_ylabel("error rate")
    ax.set_title("val: error types by UTC hour")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    return fig


def _reliability(plt: Any, analysis: dict[str, Any]) -> Any:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", label="perfect calibration")
    for name, rel, color in (
        ("test", analysis["test"]["reliability"], _COLORS["model"]),
        ("val", analysis["val"]["reliability"], _COLORS["val"]),
    ):
        bins = [b for b in rel["bins"] if b["count"]]
        ax.plot(
            [b["mean_confidence"] for b in bins],
            [b["accuracy"] for b in bins],
            marker="o",
            color=color,
            label=f"{name} (ECE {rel['ece']:.3f})",
        )
    ax.set_xlabel("mean confidence of the predicted class")
    ax.set_ylabel("accuracy of that class")
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0.3, 1.0)
    ax.set_title("reliability of the head probabilities")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def _baselines(plt: Any, analysis: dict[str, Any]) -> Any:
    comp, val = analysis["test"]["comparison"], analysis["val"]["macro_f1"]
    names = [n for n in ("majority", "stratified", "rule_based", "model_raw", "model") if n in comp]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    values = [comp[n]["macro_f1"] for n in names]
    errors = [
        [comp[n]["macro_f1"] - comp[n]["ci_low"] for n in names],
        [comp[n]["ci_high"] - comp[n]["macro_f1"] for n in names],
    ]
    ax.bar(
        range(len(names)),
        values,
        yerr=errors,
        capsize=4,
        color=[_COLORS[n] for n in names],
        label="test, 95% CI (panel bootstrap)",
    )
    ax.scatter(
        range(len(names)),
        [val[n] for n in names],
        marker="D",
        color="black",
        zorder=3,
        label="val (development)",
    )
    for i, v in enumerate(values):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(names)), [_LABELS[n] for n in names], fontsize=8)
    ax.set_ylabel("macro-F1")
    ax.set_title("model against baselines")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def _ablation_rd(plt: Any, analysis: dict[str, Any]) -> Any:
    rows = {r["name"]: r for r in analysis["ablation"]["rows"]}
    names = [
        n
        for n in ("reference", "rd_lag_1", "rd_lag_2", "rd_lag_5", "no_rd", "no_rd_time")
        if n in rows
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    gain = [rows[n]["minus_rule_based"] for n in names]
    errors = [
        [rows[n]["minus_rule_based"] - rows[n]["minus_rule_based_low"] for n in names],
        [rows[n]["minus_rule_based_high"] - rows[n]["minus_rule_based"] for n in names],
    ]
    ax.bar(range(len(names)), gain, yerr=errors, capsize=4, color=_COLORS["model"])
    for i, n in enumerate(names):
        kept = rows[n]["kept"]
        label = f"{gain[i]:.3f}" + ("" if kept is None else f"\n{100 * kept:.0f}%")
        ax.text(i, gain[i] + errors[1][i] + 0.004, label, ha="center", fontsize=8)
    ax.set_xticks(range(len(names)), names, fontsize=8, rotation=15)
    ax.set_ylabel("macro-F1 gain over rule-based (val)")
    ax.set_title("ablation of rd_value: gain over rule-based, share of the reference kept")
    ax.set_ylim(0, max(gain) * 1.25)
    fig.tight_layout()
    return fig


_DRAWERS: Final[dict[str, Callable[[Any, dict[str, Any]], Any]]] = {
    "confusion": _confusion,
    "boundary": _boundary,
    "regimes": _regimes,
    "days": _days,
    "hours": _hours,
    "reliability": _reliability,
    "baselines": _baselines,
    "ablation_rd": _ablation_rd,
}


def write_figures(analysis: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Отрисовать все графики, для которых есть данные; вернуть ``{name: path}``."""
    try:
        import matplotlib  # noqa: PLC0415  # опциональная группа `train`, ленивый импорт

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError as exc:
        msg = "figures need matplotlib: install the extra `train` (uv sync --extra train)"
        raise ConfigError(msg) from exc
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, draw in _DRAWERS.items():
        if name == "ablation_rd" and not _has_rd(analysis):
            continue
        with plt.rc_context(cast("Any", _STYLE)):
            fig = draw(plt, analysis)
            path = out_dir / FIGURE_FILES[name]
            fig.savefig(path, format="png", metadata={"Software": None})
            plt.close(fig)
        written[name] = path
    return written


def _has_rd(analysis: dict[str, Any]) -> bool:
    ablation = analysis.get("ablation")
    if not ablation:
        return False
    names = {r["name"] for r in ablation["rows"]}
    return "reference" in names and bool(names & {"rd_lag_1", "rd_lag_2", "rd_lag_5", "no_rd"})
