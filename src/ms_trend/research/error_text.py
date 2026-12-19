"""Markdown text of the error analysis, generated from the analysis dict (no number is typed here).

Tables are ``T1..T9``, figures ``F1..F8``. Every conclusion is built with :func:`_bullet`, which
appends its table/figure references, so a conclusion without a reference cannot be written.
"""
# ruff: noqa: RUF001

from __future__ import annotations

import datetime as dt
import itertools
from typing import Any, Final

from ms_trend.research.error_analysis import NO_CHANGE_KEY

_PRED_LABELS: Final = {
    "majority": "majority",
    "stratified": "stratified random",
    "rule_based": "rule-based",
    "model_raw": "model, raw argmax",
    "model": "model, full head",
}
_FIGURES: Final = (
    ("F1", "confusion", "Confusion matrices (row-normalised): test and val"),
    ("F2", "boundary", "val: error types by distance to the nearest true state change"),
    ("F3", "regimes", "Macro-F1 by volatility regime and liquidity tercile"),
    ("F4", "days", "Macro-F1 by UTC day"),
    ("F5", "hours", "val: error types by UTC hour"),
    ("F6", "reliability", "Reliability of the head probabilities"),
    ("F7", "baselines", "Model against baselines"),
    ("F8", "ablation_rd", "Ablation of rd_value: gain over rule-based"),
)
_REGIMES: Final = ("low", "mid", "high")
_TEST_ACCESS_CEILING: Final = 2
"""Journaled test accesses the plan allows."""
_SAME_SPREAD: Final = 0.005
_HOUR_ALARM_FACTOR: Final = 1.25


# ------------------------------------------------------------------ formatting


def _f(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _p(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100.0 * x:.{digits}f}%"


def _s(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:+.{digits}f}"


def _pp(x: float | None) -> str:
    return "n/a" if x is None else f"{100.0 * x:+.1f} п.п."


def _ci(low: float | None, high: float | None, digits: int = 3) -> str:
    return f"[{_f(low, digits)}, {_f(high, digits)}]"


def _day(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d %H:%M")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _bullet(text: str, *refs: str) -> str:
    return f"- {text} ({', '.join(refs)})."


def _row(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    return next((r for r in rows if r["key"] == key), None)


def _vals(rows: list[dict[str, Any]], field: str) -> list[float]:
    return [r[field] for r in rows if r.get(field) is not None]


def _spread(rows: list[dict[str, Any]], field: str = "macro_f1") -> float | None:
    values = _vals(rows, field)
    return max(values) - min(values) if values else None


def _by_key(rows: list[dict[str, Any]], field: str, keys: tuple[str, ...]) -> str:
    parts = []
    for key in keys:
        row = _row(rows, key)
        if row is not None:
            parts.append(f"{key} {_f(row[field])}")
    return ", ".join(parts)


# ------------------------------------------------------------------ sections


def _header(a: dict[str, Any]) -> list[str]:
    src = a["test"]["source"]
    return [
        "# Анализ ошибок и объяснение результатов (direction_state / 1m)",
        "",
        f"_Сгенерировано `ms-trend research error-analysis` из `reports/error-analysis.json`. "
        f"Модель `{a['model']}`. Числа test — из сохранённого `{src['path']}` "
        f"(sha256 `{src['sha256'][:12]}`, прогон `{src['run_id']}`); числа val — повторный прогон "
        "той же модели. Цифры подставляет код, руками они не правятся._",
        "",
    ]


def _sources(a: dict[str, Any]) -> list[str]:
    test, val = a["test"], a["val"]
    src = test["source"]
    rows = []
    for name, part, n, scored, symbols, first, last, counts, status in (
        (
            "test",
            "journaled final run",
            src["rows_in_part"],
            src["rows_scored"],
            src["symbols"],
            src["first_ts_ms"],
            src["last_ts_ms"],
            src["class_counts"],
            "сохранённый evaluation.json; файлы test не читались",
        ),
        (
            "val",
            "development",
            val["rows_in_part"],
            val["rows_scored"],
            val["symbols"],
            val["first_ts_ms"],
            val["last_ts_ms"],
            val["class_counts"],
            "повторный прогон; голова подобрана на val, цифры оптимистичны",
        ),
    ):
        total = sum(counts.values())
        shares = " / ".join(_p(counts[c] / total) for c in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD"))
        rows.append(
            [
                f"{name} ({part})",
                f"{_day(first)} .. {_day(last)} UTC",
                f"{n}",
                f"{scored}",
                f"{symbols}",
                shares,
                status,
            ]
        )
    sums = val["cut_row_sums"]
    checks = ", ".join(f"{k} {v}" for k, v in sorted(sums.items()))
    entries = a["journal_entries"]
    journal = (
        "журнал `reports/test-access-log.json` не найден"
        if entries is None
        else (
            f"журнал `reports/test-access-log.json`, записей: {entries} "
            f"(потолок плана — {_TEST_ACCESS_CEILING})"
        )
    )
    return [
        "## Источники и правила чтения",
        "",
        "**T1.** Части данных, строки и статус чисел.",
        "",
        _table(
            [
                "часть",
                "период",
                "строк в части",
                "оценено строк",
                "символов",
                "SELL / NEUTRAL / BUY",
                "источник",
            ],
            rows,
        ),
        "",
        _bullet(
            f"Test: {journal}. Этот отчёт test не открывает: все новые разрезы (ошибки по режимам, "
            "часам и расстоянию до границы) построены на val",
            "T1",
        ),
        _bullet(
            "Val-прогон берёт те же строки, что и `evaluate` (символы universe, строки со всеми "
            f"позициями постобработки): {val['rows_scored']} строк. Проверка при генерации — "
            f"разрезы суммируются в это число ({checks})",
            "T1",
        ),
        "",
    ]


def _figure(a: dict[str, Any], tag: str) -> list[str]:
    links = a.get("figure_links", {})
    for fig_tag, name, caption in _FIGURES:
        if fig_tag == tag and name in links:
            return [f"**{tag}.** {caption}.", "", f"![{tag}]({links[name]})", ""]
    return []


def _error_types(a: dict[str, Any]) -> list[str]:
    test, val = a["test"]["error_types"], a["val"]["error_types"]
    rows = []
    for part, types in (("test", test), ("val", val)):
        for name in ("rule_based", "model_raw", "model"):
            t = types[name]
            rows.append(
                [
                    part,
                    _PRED_LABELS[name],
                    _p(t["hit"]),
                    _p(t["miss"]),
                    _p(t["wrong_sign"]),
                    _p(t["false_alarm"]),
                    _p(t["neutral_share"]),
                    f"{_p(t['predicted_event_share'])} (true {_p(t['prevalence'])})",
                    _p(t["event_precision"]),
                ]
            )
    tm, vm, tr, tw = test["model"], val["model"], test["rule_based"], test["model_raw"]
    return [
        "## 1. Анализ ошибок",
        "",
        "### 1.1 Что путает модель",
        "",
        "**T2.** Типы ошибок. `event` = BUY_HOLD или SELL_HOLD. hit / miss / wrong sign — доли "
        "истинных event-строк (точно угадан / ушёл в NEUTRAL / противоположный знак), "
        "false alarm — доля истинных NEUTRAL-строк, предсказанных как event; «NEUTRAL↔event» — "
        "доля всех ошибок, которая приходится на miss и false alarm.",
        "",
        _table(
            [
                "часть",
                "предиктор",
                "hit",
                "miss (→NEUTRAL)",
                "wrong sign",
                "false alarm",
                "NEUTRAL↔event, доля ошибок",
                "предсказано event",
                "precision event",
            ],
            rows,
        ),
        "",
        *_figure(a, "F1"),
        _bullet(
            f"Test, полная голова: {_p(tm['hit'])} истинных BUY/SELL угаданы точно, "
            f"{_p(tm['miss'])} ушли в NEUTRAL, {_p(tm['wrong_sign'])} получили противоположный "
            f"знак; {_p(tm['false_alarm'])} строк NEUTRAL ложно получили BUY/SELL",
            "T2",
            "F1",
        ),
        _bullet(
            f"Путаница NEUTRAL↔BUY/SELL — {_p(tm['neutral_share'])} всех ошибок модели на test, "
            f"смена знака — {_p(tm['wrong_sign_share'])}: модель редко путает направление, "
            "основная ошибка — наличие самого движения"
            if (tm["neutral_share"] or 0) > (tm["wrong_sign_share"] or 0)
            else f"Путаница NEUTRAL↔BUY/SELL — {_p(tm['neutral_share'])} ошибок на test, "
            f"смена знака — {_p(tm['wrong_sign_share'])}",
            "T2",
        ),
        _bullet(
            f"Против rule-based (test): hit {_p(tr['hit'])} → {_p(tm['hit'])}, "
            f"false alarm {_p(tr['false_alarm'])} → {_p(tm['false_alarm'])}, "
            f"miss {_p(tr['miss'])} → {_p(tm['miss'])}",
            "T2",
            "F1",
        ),
        _bullet(
            f"Голова против сырого argmax (test): hit {_p(tw['hit'])} → {_p(tm['hit'])}, "
            f"false alarm {_p(tw['false_alarm'])} → {_p(tm['false_alarm'])}, "
            f"miss {_p(tw['miss'])} → {_p(tm['miss'])}: сглаживание, порог уверенности и "
            "подтверждение меняют баланс между ложными тревогами и пропусками",
            "T2",
        ),
        _bullet(
            f"Val даёт ту же картину: hit {_p(vm['hit'])}, miss {_p(vm['miss'])}, wrong sign "
            f"{_p(vm['wrong_sign'])}, false alarm {_p(vm['false_alarm'])}; на val голова "
            "подобрана, поэтому его цифры не заменяют test",
            "T2",
        ),
        "",
    ]


def _boundary(a: dict[str, Any]) -> list[str]:
    rows_in = a["val"]["tables"]["boundary"]
    horizon = a["horizon"]
    table = [
        [
            r["key"],
            _p(r["share"]),
            _p(r["prevalence"]),
            _p(r["error_rate"]),
            _p(r["error_share"]),
            _p(r["miss"]),
            _p(r["false_alarm"]),
            _p(r["wrong_sign"]),
        ]
        for r in rows_in
    ]
    near = [r for r in rows_in if r["key"].startswith(("after ", "before "))]
    share_near = sum(r["share"] for r in near)
    close = [r for r in near if r["key"].endswith("0-2")]
    share_close = sum(r["share"] for r in close)
    err_close = sum(r["error_share"] or 0.0 for r in close)
    rates = ", ".join(
        f"{r['key']} {_p(r['error_rate'])}" for r in rows_in if r["key"] != NO_CHANGE_KEY
    )
    after = [r for r in near if r["key"].startswith("after ")]
    before = [r for r in near if r["key"].startswith("before ")]
    concentrated = err_close > share_close
    return [
        f"### 1.2 Где ошибки: расстояние до смены истинного состояния (val, H = {horizon})",
        "",
        f"**T3.** val: строки по расстоянию (в барах) до ближайшей истинной смены состояния в том "
        "же непрерывном куске; `after` — строка за сменой, `before` — перед ней, "
        f"`far` — дальше {horizon} баров, `no change in run` — в куске нет смен. error share — "
        "доля всех ошибок модели на val.",
        "",
        _table(
            [
                "расстояние",
                "строк",
                "event среди истинных",
                "error rate",
                "доля ошибок",
                "miss",
                "false alarm",
                "wrong sign",
            ],
            table,
        ),
        "",
        *_figure(a, "F2"),
        _bullet(
            f"Строки в пределах 2 баров от смены состояния — {_p(share_close)} val, а ошибок на "
            f"них {_p(err_close)}: ошибки "
            + ("сконцентрированы у границ" if concentrated else "не сконцентрированы у границ")
            + f". Error rate по расстоянию: {rates}",
            "T3",
            "F2",
        ),
        _bullet(
            f"В пределах {horizon} баров от какой-нибудь смены лежит {_p(share_near)} строк val: "
            "истинные состояния короткие, почти любая строка близка к границе, поэтому грубая "
            "доля «рядом с границей» ошибки не разделяет — различаются расстояния 0-2, 3-7 и далее",
            "T3",
        ),
        _bullet(
            "Miss rate за сменой (after) по расстоянию: "
            + ", ".join(f"{r['key'][6:]} — {_p(r['miss'])}" for r in after)
            + "; false alarm перед сменой (before): "
            + ", ".join(f"{r['key'][7:]} — {_p(r['false_alarm'])}" for r in before),
            "T3",
            "F2",
        ),
        _bullet(
            f"Метки смотрят вперёд на H = {horizon} баров, а окно модели — только назад: начало "
            "состояния модель видит с задержкой, конец — не видит. Ошибки у границ — следствие "
            "постановки, а не только слабости модели; потолок точности каузальной модели у границ "
            "ниже 1",
            "T3",
        ),
        "",
    ]


def _regime_rows(a: dict[str, Any], level: str) -> list[list[str]]:
    test, val = a["test"]["periods"][level], a["val"]["tables"][level]
    out = []
    for key in _REGIMES:
        tm, tr, tj = (_row(test[n], key) for n in ("model", "rule_based", "majority"))
        v = _row(val, key)
        if tm is None or tr is None or tj is None or v is None:
            continue
        out.append(
            [
                level,
                key,
                f"{tm['n']}",
                _f(tm["macro_f1"]),
                _f(tr["macro_f1"]),
                _f(tj["macro_f1"]),
                f"{v['n']}",
                _f(v["macro_f1"]),
                _f(v["rule_macro_f1"]),
                _p(v["miss"]),
                _p(v["false_alarm"]),
                f"{_p(v['predicted_event_share'])} (true {_p(v['prevalence'])})",
            ]
        )
    return out


def _vs_days(spread: float | None, day_spread: float | None) -> str:
    if spread is None or day_spread is None:
        return "не сравнивается с суточным"
    if abs(spread - day_spread) <= _SAME_SPREAD:
        return "сопоставим с суточным"
    return "больше суточного" if spread > day_spread else "меньше суточного"


def _regimes(a: dict[str, Any]) -> list[str]:
    periods = a["test"]["periods"]
    val = a["val"]["tables"]
    sigma_t, liq_t = periods["sigma"]["model"], periods["liquidity"]["model"]
    day_t = periods["day"]["model"]
    sp_sigma, sp_liq, sp_day = _spread(sigma_t), _spread(liq_t), _spread(day_t)
    low, high = _row(val["sigma"], "low"), _row(val["sigma"], "high")
    bullets = [
        _bullet(
            f"Test, macro-F1 модели по режимам σ: {_by_key(sigma_t, 'macro_f1', _REGIMES)}; "
            f"размах {_f(sp_sigma)}; по суткам размах {_f(sp_day)}: разброс по режиму "
            + _vs_days(sp_sigma, sp_day),
            "T4",
            "F3",
            "T5",
        ),
        _bullet(
            f"Test, по ликвидности: {_by_key(liq_t, 'macro_f1', _REGIMES)}; размах {_f(sp_liq)}",
            "T4",
            "F3",
        ),
    ]
    if low is not None and high is not None:
        bullets.append(
            _bullet(
                f"Val, режим σ low → high: miss {_p(low['miss'])} → {_p(high['miss'])}, "
                f"false alarm {_p(low['false_alarm'])} → {_p(high['false_alarm'])}, "
                f"доля предсказанных event {_p(low['predicted_event_share'])} → "
                f"{_p(high['predicted_event_share'])} при истинной "
                f"{_p(low['prevalence'])} → {_p(high['prevalence'])} (недопредсказание "
                f"{_pp(low['prevalence'] - low['predicted_event_share'])} → "
                f"{_pp(high['prevalence'] - high['predicted_event_share'])})",
                "T4",
            )
        )
    return [
        "### 1.3 По режимам волатильности и ликвидности",
        "",
        "**T4.** Macro-F1 по режимам σ (терцили σ по train, окно W) и уровням ликвидности "
        "(терцили средней оборотной стоимости по train). Test — из сохранённого отчёта "
        "(только macro-F1 и число строк); ошибки по типам — val.",
        "",
        _table(
            [
                "разрез",
                "уровень",
                "test строк",
                "test модель",
                "test rule-based",
                "test majority",
                "val строк",
                "val модель",
                "val rule-based",
                "val miss",
                "val false alarm",
                "val предсказано event",
            ],
            _regime_rows(a, "sigma") + _regime_rows(a, "liquidity"),
        ),
        "",
        *_figure(a, "F3"),
        *bullets,
        "",
    ]


def _days(a: dict[str, Any]) -> list[str]:
    test = a["test"]["periods"]["day"]
    val = a["val"]["tables"]["day"]
    rows = []
    for r in test["model"]:
        tr, tj = _row(test["rule_based"], r["key"]), _row(test["majority"], r["key"])
        rows.append(
            [
                "test",
                r["key"],
                f"{r['n']}",
                _f(r["macro_f1"]),
                _f(tr["macro_f1"] if tr else None),
                _f(tj["macro_f1"] if tj else None),
                "",
                "",
            ]
        )
    for r in val:
        rows.append(
            [
                "val",
                r["key"],
                f"{r['n']}",
                _f(r["macro_f1"]),
                _f(r["rule_macro_f1"]),
                "",
                _p(r["miss"]),
                _p(r["false_alarm"]),
            ]
        )
    t_model = [r for r in test["model"] if r["macro_f1"] is not None]
    t_rule = {r["key"]: r["macro_f1"] for r in test["rule_based"]}
    gaps = [r["macro_f1"] - t_rule[r["key"]] for r in t_model if t_rule.get(r["key"]) is not None]
    lo = min(t_model, key=lambda r: r["macro_f1"])
    hi = max(t_model, key=lambda r: r["macro_f1"])
    v_gaps = [r["macro_f1"] - r["rule_macro_f1"] for r in val]
    return [
        "### 1.4 По суткам",
        "",
        "**T5.** Macro-F1 по суткам UTC. Недельный разрез плана заменён суточным: test покрывает "
        f"{len(test['model'])} суток, val — {len(val)}, недели не набираются.",
        "",
        _table(
            [
                "часть",
                "сутки",
                "строк",
                "модель",
                "rule-based",
                "majority",
                "val miss",
                "val false alarm",
            ],
            rows,
        ),
        "",
        *_figure(a, "F4"),
        _bullet(
            f"Test: macro-F1 модели по {len(t_model)} суткам от {_f(lo['macro_f1'])} "
            f"({lo['key']}) до {_f(hi['macro_f1'])} ({hi['key']}), размах {_f(_spread(t_model))}; "
            f"разница с rule-based по суткам {_s(min(gaps))} … {_s(max(gaps))}"
            + (": модель впереди в каждые сутки" if min(gaps) > 0 else ": есть сутки без выигрыша"),
            "T5",
            "F4",
        ),
        _bullet(
            f"Val: разница с rule-based по {len(val)} суткам {_s(min(v_gaps))} … {_s(max(v_gaps))}",
            "T5",
        ),
        "",
    ]


def _hours(a: dict[str, Any]) -> list[str]:
    rows_in = a["val"]["tables"]["hour"]
    table = [
        [
            r["key"],
            _p(r["share"]),
            _p(r["prevalence"]),
            _f(r["macro_f1"]),
            _p(r["miss"]),
            _p(r["false_alarm"]),
            _p(r["wrong_sign"]),
        ]
        for r in rows_in
    ]
    ranked_fa = sorted(rows_in, key=lambda r: -(r["false_alarm"] or 0.0))[:3]
    ranked_miss = sorted(rows_in, key=lambda r: -(r["miss"] or 0.0))[:3]
    lo = min(rows_in, key=lambda r: r["macro_f1"])
    hi = max(rows_in, key=lambda r: r["macro_f1"])
    overall = a["val"]["error_types"]["model"]["false_alarm"] or 0.0
    alarm = [r for r in rows_in if (r["false_alarm"] or 0.0) >= _HOUR_ALARM_FACTOR * overall]
    alarm_text = ""
    if alarm:
        names = ", ".join(f"{r['key']} ({_p(r['false_alarm'])})" for r in alarm)
        alarm_text = (
            f"Часы, где false alarm не меньше {_HOUR_ALARM_FACTOR:.2f} от общего "
            f"{_p(overall)}: {names}"
        )
        if all(int(r["key"]) % 4 == 0 for r in alarm):
            alarm_text += (
                "; все они кратны 4 и совпадают по времени с границами 4-часовых свечей UTC "
                "(причина не проверялась)"
            )
    return [
        "### 1.5 По часам суток UTC (val)",
        "",
        "**T6.** val: ошибки по часу суток UTC. Для test этот разрез не строился: журнал доступа "
        "исчерпан.",
        "",
        _table(
            [
                "час",
                "строк",
                "event среди истинных",
                "macro-F1",
                "miss",
                "false alarm",
                "wrong sign",
            ],
            table,
        ),
        "",
        *_figure(a, "F5"),
        _bullet(
            f"Macro-F1 по часам от {_f(lo['macro_f1'])} (час {lo['key']}) до {_f(hi['macro_f1'])} "
            f"(час {hi['key']}), размах {_f(_spread(rows_in))}",
            "T6",
            "F5",
        ),
        _bullet(
            "Больше всего false alarm в часы "
            + ", ".join(f"{r['key']} ({_p(r['false_alarm'])})" for r in ranked_fa)
            + "; больше всего miss в часы "
            + ", ".join(f"{r['key']} ({_p(r['miss'])})" for r in ranked_miss),
            "T6",
            "F5",
        ),
        *([_bullet(alarm_text, "T6", "F5")] if alarm_text else []),
        _bullet(
            "Профиль построен на нескольких сутках без доверительных интервалов — он описывает "
            "val, но не повод подбирать пороги по часам (это была бы подгонка под val)",
            "T6",
        ),
        "",
    ]


def _reliability(a: dict[str, Any]) -> list[str]:
    tr, vr = a["test"]["reliability"], a["val"]["reliability"]
    vbins = {round(b["lower"], 6): b for b in vr["bins"]}
    rows = []
    for b in tr["bins"]:
        v = vbins.get(round(b["lower"], 6), {"count": 0, "mean_confidence": None, "accuracy": None})
        if not b["count"] and not v["count"]:
            continue
        rows.append(
            [
                f"{b['lower']:.1f}-{b['upper']:.1f}",
                f"{b['count']}",
                _f(b["mean_confidence"], 4),
                _f(b["accuracy"], 4),
                f"{v['count']}",
                _f(v["mean_confidence"], 4),
                _f(v["accuracy"], 4),
            ]
        )
    seen = [b for b in tr["bins"] if b["count"]]
    drops = [
        f"{b['lower']:.1f}-{b['upper']:.1f}"
        for prev, b in itertools.pairwise(seen)
        if b["accuracy"] < prev["accuracy"]
    ]
    ab_t = a["test"]["comparison"]["model"]["abstention_share"]
    ab_v = a["val"]["abstention_share"]
    return [
        "### 1.6 Уверенность и калибровка",
        "",
        "**T7.** Reliability: уверенность предсказанного класса (максимум сглаженных "
        "вероятностей) и доля случаев, где этот argmax совпал с меткой.",
        "",
        _table(
            [
                "бин",
                "test строк",
                "test уверенность",
                "test точность",
                "val строк",
                "val уверенность",
                "val точность",
            ],
            rows,
        ),
        "",
        *_figure(a, "F6"),
        _bullet(
            f"ECE сглаженных вероятностей: test {_f(tr['ece'])}, val {_f(vr['ece'])}; доля "
            f"воздержаний (уверенность ниже порога): test {_p(ab_t)}, val {_p(ab_v)}",
            "T7",
            "F6",
        ),
        _bullet(
            "Точность на test "
            + (
                "не растёт монотонно с уверенностью: падает при переходе в бины " + ", ".join(drops)
                if drops
                else "растёт с уверенностью во всех непустых бинах"
            )
            + ": вероятности — это score для порога, не частоты классов",
            "T7",
            "F6",
        ),
        "",
    ]


def _baselines(a: dict[str, Any]) -> list[str]:
    comp, vm = a["test"]["comparison"], a["val"]["macro_f1"]
    rows = []
    for name in ("majority", "stratified", "rule_based", "model_raw", "model"):
        c = comp.get(name)
        if c is None:
            continue
        rows.append(
            [
                _PRED_LABELS[name],
                f"{_f(c['macro_f1'], 4)} {_ci(c['ci_low'], c['ci_high'], 4)}",
                _f(vm[name], 4),
                _f(c["false_per_1000"], 1),
                _p(c["missed_share"]),
                _f(c["delay_median"], 1),
            ]
        )
    sig = a["test"]["significance"]
    rule, major = sig["model_minus_rule_based"], sig["model_minus_majority"]
    out_u = a["test"]["outside_universe"]
    bullets = [
        _bullet(
            f"Test: модель − rule-based {_s(rule['point'], 4)} {_ci(rule['low'], rule['high'], 4)} "
            f"({rule['verdict']}); модель − majority {_s(major['point'], 4)} "
            f"{_ci(major['low'], major['high'], 4)} ({major['verdict']})",
            "T8",
            "F7",
        ),
        _bullet(
            f"Val даёт macro-F1 модели {_f(vm['model'], 4)} против "
            f"{_f(comp['model']['macro_f1'], 4)} на test "
            f"(разница {_s(vm['model'] - comp['model']['macro_f1'], 4)}); у rule-based "
            f"{_f(vm['rule_based'], 4)} против {_f(comp['rule_based']['macro_f1'], 4)}",
            "T8",
        ),
    ]
    if out_u is not None:
        sc, diff = out_u["scores"], out_u["model_minus_rule_based"]
        bullets.append(
            _bullet(
                f"Вне universe ({out_u['symbols']} символов, {out_u['rows']} строк test; модель их "
                f"не видела): macro-F1 {_f(sc['model']['macro_f1'], 4)}, разница с rule-based "
                f"{_s(diff['point'], 4)} {_ci(diff['low'], diff['high'], 4)}",
                "T8",
            )
        )
    return [
        "### 1.7 Прогресс над бейзлайнами",
        "",
        "**T8.** Test (журналированный прогон): macro-F1 с 95% CI (панельный bootstrap), ложные "
        "переключения на 1000 баров, доля пропущенных начал и медианная задержка (мин); val — "
        "macro-F1 того же предиктора.",
        "",
        _table(
            [
                "предиктор",
                "test macro-F1 [95% CI]",
                "val macro-F1",
                "test ложных перекл./1000",
                "test пропущено начал",
                "test задержка, мин",
            ],
            rows,
        ),
        "",
        *_figure(a, "F7"),
        *bullets,
        "",
    ]


# ------------------------------------------------------------------ explanation


def _ablation_table(ab: dict[str, Any]) -> list[str]:
    rows = [
        [
            r["name"],
            f"{_f(r['macro_f1'], 4)} {_ci(r['ci_low'], r['ci_high'], 4)}",
            _s(r["delta_vs_reference"], 4),
            f"{_s(r['minus_rule_based'], 4)} "
            f"{_ci(r['minus_rule_based_low'], r['minus_rule_based_high'], 4)}",
            _p(r["kept"], 0),
            f"{r['n_features']}",
        ]
        for r in ab["rows"]
    ]
    return [
        "**T9.** Ablation на val (`reports/ablation.json`): каждый вариант обучен заново, база "
        "(`reference`) — конфиг до выбора (500 деревьев); строка `lgbm_2000` — финальная "
        "конфигурация. «Доля» — какая часть выигрыша reference над rule-based сохранилась.",
        "",
        _table(
            [
                "вариант",
                "macro-F1 [95% CI]",
                "Δ к reference",
                "модель − rule-based [95% CI]",
                "доля выигрыша",
                "признаков",
            ],
            rows,
        ),
        "",
    ]


def _explanation(a: dict[str, Any]) -> list[str]:
    comp, test = a["test"]["comparison"], a["test"]
    tm, tr = test["error_types"]["model"], test["error_types"]["rule_based"]
    out = [
        "## 2. Объяснение результатов и ограничения",
        "",
        "### 2.1 Почему модель лучше бейзлайнов",
        "",
        _bullet(
            f"Majority отвечает NEUTRAL всегда и получает {_f(comp['majority']['macro_f1'])}: "
            "macro-F1 считает три класса поровну, и F1 по двум пропущенным классам равен нулю",
            "T8",
        ),
        _bullet(
            f"Rule-based — каузальное зеркало разметчика на прошлых барах — находит "
            f"{_p(tr['hit'])} BUY/SELL строк против {_p(tm['hit'])} у модели; его macro-F1 "
            f"{_f(comp['rule_based']['macro_f1'])} против {_f(comp['model']['macro_f1'])}",
            "T2",
            "T8",
        ),
        _bullet(
            f"Постобработка (калибровка, сглаживание, порог, подтверждение) снижает ложные "
            f"переключения с {_f(comp['model_raw']['false_per_1000'], 1)} до "
            f"{_f(comp['model']['false_per_1000'], 1)} на 1000 баров и поднимает macro-F1 с "
            f"{_f(comp['model_raw']['macro_f1'])} до {_f(comp['model']['macro_f1'])}; цена — "
            f"пропущенные начала {_p(comp['model_raw']['missed_share'])} → "
            f"{_p(comp['model']['missed_share'])}",
            "T8",
        ),
    ]
    ab = a["ablation"]
    if ab is None:
        out.append(
            _bullet("Ablation не найден: разделы про rd и группы признаков не построены", "T1")
        )
        return [*out, ""]
    rows = {r["name"]: r for r in ab["rows"]}
    minus = [r for r in ab["rows"] if r["name"].startswith("minus_")]
    if minus:
        worst = min(minus, key=lambda r: r["delta_vs_reference"])
        out.append(
            _bullet(
                f"Выбрасывание любой одной группы признаков (кроме rd) стоит не больше "
                f"{_f(-worst['delta_vs_reference'], 4)} macro-F1 (наибольшая потеря — "
                f"`{worst['name']}`): прирост не держится на одной из них",
                "T9",
            )
        )
    for name, text in (
        ("logreg", "логистическая регрессия на тех же признаках"),
        ("isotonic", "изотоническая калибровка вместо температурной"),
    ):
        if name in rows:
            r = rows[name]
            out.append(
                _bullet(
                    f"Замена модели/калибровки — {text}: macro-F1 {_f(r['macro_f1'], 4)} "
                    f"({_s(r['delta_vs_reference'], 4)} к reference)",
                    "T9",
                )
            )
    return [*out, ""]


def _rd(a: dict[str, Any]) -> list[str]:
    ab = a["ablation"]
    if ab is None:
        return []
    rows = {r["name"]: r for r in ab["rows"]}
    ref = rows.get("reference")
    names = [n for n in ("rd_lag_1", "rd_lag_2", "rd_lag_5", "no_rd") if n in rows]
    if ref is None or not names:
        return []
    kept = ", ".join(f"{n} {_p(rows[n]['kept'], 0)}" for n in names)
    gains = "; ".join(
        f"{n} {_s(rows[n]['minus_rule_based'], 4)} "
        f"{_ci(rows[n]['minus_rule_based_low'], rows[n]['minus_rule_based_high'], 4)}"
        for n in names
    )
    out = [
        "### 2.2 rd_value: на чём держится выигрыш",
        "",
        *_ablation_table(ab),
        *_figure(a, "F8"),
        _bullet(
            f"Выигрыш reference над rule-based на val {_s(ref['minus_rule_based'], 4)} "
            f"{_ci(ref['minus_rule_based_low'], ref['minus_rule_based_high'], 4)}; доля, "
            f"которая остаётся при сдвиге или удалении rd: {kept}",
            "T9",
            "F8",
        ),
        _bullet(f"Выигрыш модели над rule-based по вариантам: {gains}", "T9", "F8"),
    ]
    if "no_rd_time" in rows:
        r = rows["no_rd_time"]
        out.append(
            _bullet(
                "Без rd, но с временем суток (`no_rd_time`): выигрыш "
                f"{_s(r['minus_rule_based'], 4)} "
                f"{_ci(r['minus_rule_based_low'], r['minus_rule_based_high'], 4)}"
                + (
                    ": интервал включает 0, без rd выигрыш над rule-based не доказан"
                    if r["minus_rule_based_low"] <= 0 <= r["minus_rule_based_high"]
                    else ""
                ),
                "T9",
            )
        )
    lgbm = rows.get("lgbm_2000")
    if lgbm is not None:
        out.append(
            _bullet(
                f"Финальная конфигурация (`lgbm_2000`) даёт на val {_f(lgbm['macro_f1'], 4)} "
                f"против {_f(ref['macro_f1'], 4)} у reference: доли считаются от reference и "
                "приведены для порядка величины",
                "T9",
            )
        )
    out += [
        _bullet(
            "Абляция сама не отличает утечку от честного быстрого сигнала: сдвиг любого "
            "признака-момента на 1–5 баров теряет часть информации просто из-за устаревания. "
            "Вывод «выигрыш держится на rd без лага» — факт, вывод «rd содержит будущее» — "
            "гипотеза. Решает момент публикации rd_value относительно закрытия бара: "
            "он организатором не подтверждён (вопрос подготовлен). Если rd доступен только с "
            "задержкой k баров, честная оценка модели — строка `rd_lag_k` (или `no_rd`) этой "
            "таблицы, а не test-цифра",
            "T9",
            "F8",
        ),
        "",
    ]
    return out


def _limitations(a: dict[str, Any]) -> list[str]:
    test, val = a["test"], a["val"]
    entries = a["journal_entries"]
    days = len(test["periods"]["day"]["model"])
    val_days = len(val["tables"]["day"])
    comp = test["comparison"]["model"]
    rel = test["reliability"]["ece"]
    spent = (
        "журнал test не найден"
        if entries is None
        else (
            f"журнал доступа к test содержит записей: {entries} из {_TEST_ACCESS_CEILING} "
            "допустимых планом; модели в записях: "
            + ", ".join(f"`{m}`" for m in a["journal_models"])
        )
    )
    out = [
        "### 2.3 Ограничения",
        "",
        _bullet(
            f"Test больше читать нельзя: {spent}. Любая правка модели, порогов или признаков по "
            "test-цифрам — подгонка под test; новые разрезы построены на val и не сравниваются с "
            "test как равные",
            "T1",
        ),
        _bullet(
            f"Val оптимистичен: ранняя остановка, калибровка и пороги головы подобраны на нём; "
            f"macro-F1 модели {_f(val['macro_f1']['model'], 4)} на val против "
            f"{_f(comp['macro_f1'], 4)} на test",
            "T8",
        ),
        _bullet(
            f"Один рыночный период: test — {days} суток, val — {val_days} суток октября 2026. "
            "Доверительные интервалы (блоки 60 минут, все символы вместе) покрывают выборку "
            "внутри периода, а не смену рыночного режима; недельная сезонность не оценивалась",
            "T5",
        ),
        _bullet(
            "Разрезы по режимам, суткам и часам — описательные, без доверительных интервалов: "
            "малые различия между сегментами нельзя считать значимыми",
            "T4",
            "T5",
            "T6",
        ),
        _bullet(
            "Метки зависят от будущего (H баров): часть ошибок у смен состояния неустранима для "
            "каузальной модели, а доля пропущенных начал "
            f"({_p(comp['missed_share'])} на test) — цена подавления ложных переключений",
            "T3",
            "T8",
        ),
        _bullet(
            f"Вероятности модели плохо калиброваны (ECE {_f(rel)} на test): веса классов при "
            "обучении сдвигают средние вероятности к равномерным; считать их частотами нельзя",
            "T7",
            "F6",
        ),
    ]
    if a["ablation"] is not None:
        out.append(
            _bullet(
                "Прирост над rule-based в основном держится на rd_value без лага (см. 2.2): "
                "момент его доступности не подтверждён; если rd приходит позже бара, test-цифра "
                "завышена, а честная оценка — соответствующая строка ablation",
                "T9",
                "F8",
            )
        )
    out += [
        _bullet(
            "Оценена только задача direction-state на 1m; старшие таймфреймы, turn-detection и "
            "decision — отдельные части",
            "T1",
        ),
        "",
    ]
    return out


def render_error_analysis(analysis: dict[str, Any]) -> str:
    """The full Markdown report."""
    parts = [
        *_header(analysis),
        *_sources(analysis),
        *_error_types(analysis),
        *_boundary(analysis),
        *_regimes(analysis),
        *_days(analysis),
        *_hours(analysis),
        *_reliability(analysis),
        *_baselines(analysis),
        *_explanation(analysis),
        *_rd(analysis),
        *_limitations(analysis),
    ]
    return "\n".join(parts).rstrip("\n") + "\n"
