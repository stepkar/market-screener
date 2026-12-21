import { useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award, Target } from "lucide-react";
import { CandleChart } from "../components/CandleChart";
import type { ResultsData, TestCandlesData } from "../types/data";

interface Props {
  data: ResultsData;
  testCandles: TestCandlesData;
}

type SliceTab = "day" | "liquidity" | "rd_boundary" | "calibration" | "errors";

const CM_LABELS = ["SELL_HOLD", "NEUTRAL", "BUY_HOLD"];

export function ResultsScreen({ data, testCandles }: Props) {
  const [sliceTab, setSliceTab] = useState<SliceTab>("day");
  const [symbol, setSymbol] = useState<string>(testCandles.symbols[0] ?? "ARB");

  const symData = testCandles.data[symbol];
  const scoredBars = useMemo(() => {
    if (!symData) return [];
    // Показываем последние 300 баров (все оценённые минуты test после 64-барного прогрева)
    return symData.bars.slice(-300);
  }, [symData]);

  const chartCandles = useMemo(
    () =>
      scoredBars.map((b) => ({
        time: b.time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
        volume: b.volume,
      })),
    [scoredBars]
  );

  const trueStates = useMemo(() => scoredBars.map((b) => b.label), [scoredBars]);
  const predStates = useMemo(() => scoredBars.map((b) => b.pred), [scoredBars]);

  const probSeries = useMemo(
    () =>
      scoredBars
        .filter((_, i) => i % 2 === 0)
        .map((b) => ({
          t: new Date(b.ts).toISOString().slice(11, 16),
          p_buy: b.p_buy ?? 0,
          p_sell: b.p_sell ?? 0,
          p_neutral: b.p_neutral ?? 0,
        })),
    [scoredBars]
  );

  const sliceMatch = useMemo(() => {
    let total = 0;
    let same = 0;
    for (const b of scoredBars) {
      if (b.label !== null && b.pred !== null) {
        total++;
        if (b.label === b.pred) same++;
      }
    }
    return total > 0 ? ((same / total) * 100).toFixed(1) : "—";
  }, [scoredBars]);

  return (
    <div className="stack">
      <div className="screen-header">
        <div>
          <h1 className="screen-title">Результаты на отложенном test и разбор ошибок</h1>
          <p className="screen-subtitle">
            Финальная оценка на 6 днях test (22–27 окт 2026, 144 монеты universe, 1 183 647 строк) + независимая проверка на 94 монетах вне universe.
          </p>
        </div>
        <div className="badge badge-buy">
          <Award size={13} />
          Вне universe ({data.outside_universe.symbols} монет): {data.outside_universe.model_f1.toFixed(4)}
        </div>
      </div>

      {/* Сравнение предикторов: график и матрица */}
      <div className="grid grid-2">
        <div className="card">
          <div className="card-title">
            <span>Сравнение всех предикторов на test (macro-F1)</span>
            <span className="badge badge-buy">модель 0.4057</span>
          </div>
          <div style={{ width: "100%", height: 265 }}>
            <ResponsiveContainer>
              <BarChart
                data={data.predictors}
                layout="vertical"
                margin={{ top: 6, right: 24, left: 10, bottom: 6 }}
              >
                <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                <XAxis type="number" domain={[0.2, 0.45]} stroke="#8b949e" fontSize={11} />
                <YAxis
                  type="category"
                  dataKey="key"
                  width={92}
                  stroke="#8b949e"
                  fontSize={11}
                />
                <Tooltip
                  contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }}
                  formatter={(v: unknown) => [Number(v).toFixed(4), "macro-F1"]}
                />
                <ReferenceLine x={0.3272} stroke="#d29922" strokeDasharray="3 3" />
                <Bar dataKey="macro_f1" radius={[0, 4, 4, 0]}>
                  {data.predictors.map((p) => {
                    let fill = "#6e7681";
                    if (p.key === "model") fill = "#3fb950";
                    else if (p.key === "model_raw") fill = "#58a6ff";
                    else if (p.key === "no_rd") fill = "#a371f7";
                    else if (p.key === "rule_based") fill = "#d29922";
                    return <Cell key={p.key} fill={fill} />;
                  })}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Матрица ошибок и F1 по классам */}
        <div className="card">
          <div className="card-title">
            <span>Матрица ошибок (нормирована по строкам) и F1 по классам</span>
            <span className="badge badge-accent">ECE = {data.ece.toFixed(4)} · воздерж. {data.abstention_pct}%</span>
          </div>
          <div className="cm-grid mt-sm">
            <div className="muted mono" style={{ fontSize: 11 }}>Истина \ Предск.</div>
            {CM_LABELS.map((lbl) => (
              <div key={lbl} className="mono muted" style={{ textAlign: "center", fontSize: 11 }}>
                {lbl}
              </div>
            ))}
            {data.confusion_norm.map((row, i) => (
              <>
                <div key={`r-${i}`} className="mono muted" style={{ fontSize: 11 }}>
                  {CM_LABELS[i]}
                </div>
                {row.map((val, j) => {
                  const isDiag = i === j;
                  const alpha = Math.max(0.1, Math.min(0.65, val * 0.85));
                  const bg = isDiag
                    ? `rgba(63, 185, 80, ${alpha})`
                    : `rgba(248, 81, 73, ${alpha * 0.7})`;
                  return (
                    <div key={`c-${i}-${j}`} className="cm-cell" style={{ background: bg }}>
                      <div className="cm-pct">{(val * 100).toFixed(1)}%</div>
                      <div className="cm-cnt">{data.confusion[i][j].toLocaleString("ru-RU")}</div>
                    </div>
                  );
                })}
              </>
            ))}
          </div>
          <div className="grid grid-3 mt-md">
            {data.per_class.map((c) => (
              <div key={c.name} className="stat-mini">
                <div className="stat-mini-label">{c.name}</div>
                <div className="stat-mini-val" style={{ fontSize: 15 }}>
                  F1 {c.f1.toFixed(4)}
                </div>
                <div className="muted mono" style={{ fontSize: 11 }}>
                  P {c.precision.toFixed(3)} · R {c.recall.toFixed(3)}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Полная таблица метрик предикторов */}
      <div className="card">
        <div className="card-title">
          <span>Полная таблица метрик на test</span>
          <span className="muted" style={{ fontSize: 12 }}>
            Голова постобработки снизила ложные переключения с 232.9 до 86.34 на 1000 баров (−63%)
          </span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Предиктор</th>
                <th className="num">macro-F1</th>
                <th className="num">95% CI</th>
                <th className="num">bal. acc</th>
                <th className="num">MCC</th>
                <th className="num">log-loss</th>
                <th className="num">ложных/1000</th>
                <th className="num">задержка, м</th>
                <th className="num">пропуски, %</th>
              </tr>
            </thead>
            <tbody>
              {data.predictors.map((p) => (
                <tr key={p.key} className={p.key === "model" ? "row-highlight" : ""}>
                  <td>
                    <strong>{p.label}</strong>
                  </td>
                  <td className="num"><strong>{p.macro_f1.toFixed(4)}</strong></td>
                  <td className="num muted">[{p.ci_low.toFixed(4)}, {p.ci_high.toFixed(4)}]</td>
                  <td className="num">{p.balanced_acc.toFixed(4)}</td>
                  <td className="num">{p.mcc.toFixed(4)}</td>
                  <td className="num">{p.log_loss !== null ? p.log_loss.toFixed(4) : "—"}</td>
                  <td className="num">{p.false_per_1000.toFixed(2)}</td>
                  <td className="num">{p.delay_median !== null ? p.delay_median.toFixed(1) : "—"}</td>
                  <td className="num">{p.missed_pct !== null ? `${p.missed_pct.toFixed(1)}%` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Вкладки диагностических срезов */}
      <div className="card">
        <div className="card-title">
          <span>Срезы устойчивости и диагностика ошибок</span>
          <div className="btn-row">
            {(
              [
                ["day", "По дням"],
                ["liquidity", "По ликвидности"],
                ["rd_boundary", "Границы RD"],
                ["calibration", "Калибровка"],
                ["errors", "Дистанция до границы"],
              ] as [SliceTab, string][]
            ).map(([id, lbl]) => (
              <button
                key={id}
                className={`btn btn-sm ${sliceTab === id ? "btn-active" : ""}`}
                onClick={() => setSliceTab(id)}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        {sliceTab === "day" && (
          <div style={{ width: "100%", height: 250 }}>
            <ResponsiveContainer>
              <LineChart data={data.by_day} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                <XAxis dataKey="segment" stroke="#8b949e" fontSize={11} />
                <YAxis domain={[0.25, 0.46]} stroke="#8b949e" fontSize={11} />
                <Tooltip contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }} />
                <Legend />
                <Line type="monotone" dataKey="model" name="LightGBM (полная голова)" stroke="#3fb950" strokeWidth={2.4} />
                <Line type="monotone" dataKey="rule_based" name="rule-based" stroke="#d29922" strokeWidth={1.8} />
                <Line type="monotone" dataKey="majority" name="majority" stroke="#6e7681" strokeDasharray="4 4" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}

        {sliceTab === "liquidity" && (
          <div style={{ width: "100%", height: 250 }}>
            <ResponsiveContainer>
              <BarChart data={data.by_liquidity} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                <XAxis dataKey="segment" stroke="#8b949e" fontSize={11} />
                <YAxis domain={[0.2, 0.45]} stroke="#8b949e" fontSize={11} />
                <Tooltip contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }} />
                <Legend />
                <Bar dataKey="model" name="LightGBM" fill="#3fb950" radius={[4, 4, 0, 0]} />
                <Bar dataKey="rule_based" name="rule-based" fill="#d29922" radius={[4, 4, 0, 0]} />
                <Bar dataKey="majority" name="majority" fill="#6e7681" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {sliceTab === "rd_boundary" && (
          <div>
            <p className="card-desc">
              Сравнение <span className="mono">shipped (с RD, лаг 5)</span> и <span className="mono">no_rd</span> на одних и тех же строках test.
              В окне полуночного сброса (<span className="mono">midnight</span>) качество с RD проседает до 0.3583, но всё равно выше no_rd (0.3396).
            </p>
            <div style={{ width: "100%", height: 230 }}>
              <ResponsiveContainer>
                <BarChart data={data.rd_boundary} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                  <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                  <XAxis dataKey="segment" stroke="#8b949e" fontSize={11} />
                  <YAxis domain={[0.3, 0.44]} stroke="#8b949e" fontSize={11} />
                  <Tooltip contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }} />
                  <Legend />
                  <Bar dataKey="model" name="Модель с RD (лаг 5)" fill="#3fb950" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="no_rd" name="Контроль без RD (no_rd)" fill="#a371f7" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {sliceTab === "calibration" && (
          <div>
            <p className="card-desc">
              Диаграмма калибровки после температурного масштабирования: <span className="mono">ECE = {data.ece.toFixed(4)}</span>. Предсказанные вероятности почти идеально совпадают с фактической точностью.
            </p>
            <div style={{ width: "100%", height: 230 }}>
              <ResponsiveContainer>
                <LineChart data={data.reliability} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                  <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                  <XAxis dataKey="bin" stroke="#8b949e" fontSize={11} />
                  <YAxis domain={[0.3, 1.0]} stroke="#8b949e" fontSize={11} />
                  <Tooltip contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }} />
                  <Legend />
                  <Line type="monotone" dataKey="confidence" name="Средняя уверенность" stroke="#58a6ff" strokeDasharray="4 4" />
                  <Line type="monotone" dataKey="accuracy" name="Фактическая точность" stroke="#3fb950" strokeWidth={2.4} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {sliceTab === "errors" && (
          <div>
            <div className="grid grid-4 mt-sm">
              <div className="stat-mini">
                <div className="stat-mini-label">Ошибки NEUTRAL ↔ событие</div>
                <div className="stat-mini-val text-amber">{data.error_summary.neutral_vs_event_pct}%</div>
              </div>
              <div className="stat-mini">
                <div className="stat-mini-label">Перепутан знак (BUY↔SELL)</div>
                <div className="stat-mini-val text-green">{data.error_summary.wrong_sign_pct}%</div>
              </div>
              <div className="stat-mini">
                <div className="stat-mini-label">Попадания в события (Hit)</div>
                <div className="stat-mini-val">{data.error_summary.hit_pct}%</div>
              </div>
              <div className="stat-mini">
                <div className="stat-mini-label">Ложные тревоги (False alarm)</div>
                <div className="stat-mini-val">{data.error_summary.false_alarm_pct}%</div>
              </div>
            </div>
            <div style={{ width: "100%", height: 220, marginTop: 12 }}>
              <ResponsiveContainer>
                <BarChart data={data.error_summary.boundary_errors_val} margin={{ top: 8, right: 20, left: 0, bottom: 5 }}>
                  <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                  <XAxis dataKey="key" stroke="#8b949e" fontSize={11} />
                  <YAxis stroke="#8b949e" fontSize={11} unit="%" />
                  <Tooltip contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }} />
                  <Legend />
                  <Bar dataKey="error_rate_pct" name="Доля ошибок, %" fill="#f85149" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="miss_pct" name="Пропуски, %" fill="#d29922" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>

      {/* Интерактивные свечи test + полосы истина/модель + вероятности */}
      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Target size={15} className="text-green" />
            Свечи на test: истинная разметка vs предсказания модели ({testCandles.period})
          </span>
          <div className="btn-row">
            <span className="badge">совпадение на срезе: {sliceMatch}%</span>
            {testCandles.symbols.map((s) => (
              <button
                key={s}
                className={`btn btn-sm ${symbol === s ? "btn-primary" : ""}`}
                onClick={() => setSymbol(s)}
              >
                {s}
              </button>
            ))}
          </div>
        </div>
        <p className="card-desc">
          Фон свечей — истинный класс <span className="mono">label</span>; стрелки <span className="mono text-green">▲ BUY</span> /{" "}
          <span className="mono text-red">▼ SELL</span> — переключения предсказания модели. Под графиком — полосы истина/модель и калиброванные вероятности.
        </p>

        <CandleChart
          candles={chartCandles}
          zoneStates={trueStates}
          predStates={predStates}
          height={310}
        />

        <div className="strip-row">
          <span className="strip-label">Истина (y):</span>
          <div className="strip-track">
            {trueStates.map((v, idx) => (
              <div
                key={idx}
                className="strip-seg"
                style={{
                  background: v === 1 ? "#3fb950" : v === -1 ? "#f85149" : "rgba(110,118,129,0.22)",
                }}
              />
            ))}
          </div>
        </div>

        <div className="strip-row">
          <span className="strip-label">Модель (ŷ):</span>
          <div className="strip-track">
            {predStates.map((v, idx) => (
              <div
                key={idx}
                className="strip-seg"
                style={{
                  background: v === 1 ? "#3fb950" : v === -1 ? "#f85149" : "rgba(110,118,129,0.22)",
                }}
              />
            ))}
          </div>
        </div>

        <div style={{ width: "100%", height: 140, marginTop: 10 }}>
          <ResponsiveContainer>
            <AreaChart data={probSeries} margin={{ top: 6, right: 10, left: -18, bottom: 0 }}>
              <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
              <XAxis dataKey="t" stroke="#8b949e" fontSize={10} interval={24} />
              <YAxis domain={[0, 1]} stroke="#8b949e" fontSize={10} />
              <Tooltip contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 11.5 }} />
              <Area type="monotone" dataKey="p_buy" name="P(BUY_HOLD)" stroke="#3fb950" fill="rgba(63,185,80,0.25)" />
              <Area type="monotone" dataKey="p_sell" name="P(SELL_HOLD)" stroke="#f85149" fill="rgba(248,81,73,0.25)" />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
