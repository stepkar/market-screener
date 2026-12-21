import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BookOpen, Cpu, ShieldCheck } from "lucide-react";
import type { MlData } from "../types/data";

interface Props {
  data: MlData;
}

const AB_ORDER = [
  "reference",
  "rd_lag_1",
  "rd_lag_2",
  "rd_lag_5",
  "no_rd",
  "minus_trend",
  "minus_returns",
  "minus_position",
  "minus_volatility",
  "minus_candle",
  "minus_volume",
  "isotonic",
];

export function ValidationScreen({ data }: Props) {
  const totalDays = data.split.parts.reduce((s, p) => s + p.days, 0);
  const abRows = AB_ORDER.map((name) => data.ablation.find((a) => a.name === name)).filter(
    Boolean
  ) as MlData["ablation"];

  return (
    <div className="stack">
      <div className="screen-header">
        <div>
          <h1 className="screen-title">Валидация, Model Zoo и Ablation</h1>
          <p className="screen-subtitle">
            Строгое временное разбиение с защитой границ (purge {data.split.purge_bars} баров, embargo{" "}
            {data.split.embargo_bars} бара), журнал обращений к holdout test и выбор LightGBM среди 6 семейств на val.
          </p>
        </div>
        <span className="badge badge-buy">
          <ShieldCheck size={13} /> Split frozen: {data.split.frozen_at.slice(0, 10)}
        </span>
      </div>

      {/* Календарная шкала разбиения */}
      <div className="card">
        <div className="card-title">
          <span>Временное разбиение (27 календарных дней, {data.split.universe_symbols} монет universe)</span>
          <div className="btn-row">
            <span className="badge badge-warn">purge = {data.split.purge_bars} баров</span>
            <span className="badge badge-accent">embargo = {data.split.embargo_bars} бара</span>
          </div>
        </div>
        <div className="split-bar mt-sm">
          {data.split.parts.map((part) => (
            <div
              key={part.name}
              className="split-seg"
              style={{
                width: `${(part.days / totalDays) * 100}%`,
                background: part.color,
                color: part.name.startsWith("gap") ? "#e6edf3" : "#0b0f14",
              }}
              title={`${part.name}: ${part.period}`}
            >
              {part.name} ({part.days}д)
            </div>
          ))}
        </div>
        <div className="grid grid-4 mt-md">
          {data.split.parts.map((p) => (
            <div key={p.name} className="stat-mini">
              <div className="stat-mini-label">{p.name}</div>
              <div className="stat-mini-val" style={{ fontSize: 15 }}>
                {p.examples > 0 ? p.examples.toLocaleString("ru-RU") : "пропуск архива"}
              </div>
              <div className="muted mono" style={{ fontSize: 11 }}>{p.period}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Журнал обращений к test */}
      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <BookOpen size={15} className="text-amber" />
            Журнал обращений к holdout test (reports/test-access-log.json)
          </span>
          <span className="badge badge-warn">{data.journal.length} записи, полная прозрачность</span>
        </div>
        <p className="card-desc">
          Каждый запуск <span className="mono">evaluate --part test</span> фиксируется с датой, версией модели и коммитом.
          Откат с лага 0 (0.5090) на лаг 5 (0.4057) и причина повторного запуска задокументированы честно.
        </p>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Дата (UTC)</th>
                <th>Модель</th>
                <th>Код</th>
                <th>Пояснение</th>
              </tr>
            </thead>
            <tbody>
              {data.journal.map((j) => (
                <tr key={j.index}>
                  <td className="mono">{j.index}</td>
                  <td className="mono muted">{j.accessed_at.replace("T", " ").slice(0, 19)}</td>
                  <td className="mono text-accent">{j.model}</td>
                  <td className="mono muted">{j.code_version}</td>
                  <td>{j.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Таблица Model Zoo */}
      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Cpu size={15} className="text-green" />
            Сравнение 6 семейств моделей на val (reports/model-comparison.json)
          </span>
          <span className="badge badge-buy">Победитель: LightGBM</span>
        </div>
        <p className="card-desc">
          4 бустинга (LightGBM, XGBoost, CatBoost, HGB) дают статистически неотличимый macro-F1 (~0.400 на val).
          LightGBM выбран по инженерным критериям: p95 инференса 0.61 мс, вес модели 1.5 МБ, зависимости ~17 МБ (против 155–201 МБ у XGBoost/CatBoost), безопасная текстовая сериализация и детерминизм.
        </p>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Вариант</th>
                <th className="num">macro-F1 (val)</th>
                <th className="num">95% CI</th>
                <th className="num">Δ vs LGBM</th>
                <th className="num">ложных/1000</th>
                <th className="num">p95 мс</th>
                <th className="num">зависим. МБ</th>
                <th className="num">обучение, с</th>
                <th>Вердикт</th>
              </tr>
            </thead>
            <tbody>
              {data.model_zoo.map((r) => {
                const isWinner = r.name === "lightgbm" || r.name === "lightgbm_committed";
                return (
                  <tr key={r.name} className={isWinner ? "row-highlight" : ""}>
                    <td className="mono">
                      {r.name}
                      {r.name === "lightgbm_committed" && (
                        <span className="badge badge-buy" style={{ marginLeft: 6 }}>shipped</span>
                      )}
                    </td>
                    <td className="num"><strong>{r.macro_f1.toFixed(4)}</strong></td>
                    <td className="num muted">[{r.ci_low.toFixed(4)}, {r.ci_high.toFixed(4)}]</td>
                    <td className="num">
                      {r.diff === null ? "ref" : (r.diff >= 0 ? "+" : "") + r.diff.toFixed(4)}
                    </td>
                    <td className="num">{r.false_per_1000.toFixed(1)}</td>
                    <td className="num">{r.latency_p95_ms !== null ? r.latency_p95_ms.toFixed(2) : "—"}</td>
                    <td className="num">{r.runtime_dep_mb !== null ? r.runtime_dep_mb.toFixed(1) : "—"}</td>
                    <td className="num">{r.train_seconds !== null ? r.train_seconds.toFixed(1) : "—"}</td>
                    <td className="muted" style={{ fontSize: 11.5 }}>{r.verdict}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* График ablation-исследования */}
      <div className="card">
        <div className="card-title">
          <span>Ablation-исследование на val: вклад лага RD и групп признаков</span>
          <span className="badge badge-accent">reports/ablation.json</span>
        </div>
        <p className="card-desc">
          Плавная ступенька при увеличении лага <span className="mono">rd_value</span>: лаг 0 (0.4963) → лаг 1 (0.4644) → лаг 2 (0.4328) → лаг 5 (0.3991) → без RD (0.3442). Даже полностью без RD модель обыгрывает rule-based.
        </p>
        <div style={{ width: "100%", height: 270 }}>
          <ResponsiveContainer>
            <BarChart data={abRows} margin={{ top: 10, right: 16, left: 0, bottom: 28 }}>
              <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
              <XAxis
                dataKey="name"
                stroke="#8b949e"
                fontSize={11}
                angle={-22}
                textAnchor="end"
                interval={0}
              />
              <YAxis domain={[0.3, 0.52]} stroke="#8b949e" fontSize={11} />
              <Tooltip
                contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }}
              />
              <ReferenceLine
                y={0.3991}
                stroke="#3fb950"
                strokeDasharray="4 4"
                label={{ value: "shipped lag 5 (0.3991)", fill: "#3fb950", fontSize: 11, position: "insideTopRight" }}
              />
              <Bar dataKey="macro_f1" name="val macro-F1" radius={[4, 4, 0, 0]}>
                {abRows.map((entry) => {
                  let fill = "#58a6ff";
                  if (entry.name === "rd_lag_5") fill = "#3fb950";
                  else if (entry.name === "reference" || entry.name === "rd_lag_1" || entry.name === "rd_lag_2")
                    fill = "#d29922";
                  else if (entry.name === "no_rd" || entry.name === "isotonic") fill = "#f85149";
                  return <Cell key={entry.name} fill={fill} />;
                })}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
