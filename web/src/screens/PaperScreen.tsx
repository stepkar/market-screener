import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle } from "lucide-react";
import { CandleChart } from "../components/CandleChart";
import { bps, fixed, loc } from "../utils/format";
import type { PaperData, TestCandlesData } from "../types/data";

interface Props {
  data: PaperData | null;
  testCandles: TestCandlesData;
}

type PartId = "val" | "test";

interface StrategyView {
  key: string;
  label: string;
  color: string;
  dashed?: boolean;
}

const STRATEGIES: StrategyView[] = [
  { key: "model", label: "model (модель)", color: "#3fb950" },
  { key: "model_raw", label: "model_raw (без постобработки)", color: "#58a6ff" },
  { key: "no_rd", label: "no_rd (контроль без RD)", color: "#a371f7" },
  { key: "rule_based", label: "rule_based", color: "#d29922" },
  { key: "buy_and_hold", label: "buy_and_hold", color: "#c9d1d9" },
  { key: "flat", label: "flat (0)", color: "#6e7681" },
  { key: "oracle_label", label: "oracle: верхняя граница, использует будущее", color: "#f85149", dashed: true },
];

function costLabel(c: number, fee: number, slip: number): string {
  return c === fee + slip ? `${c} (fee ${fee} + slip ${slip})` : String(c);
}

export function PaperScreen({ data, testCandles }: Props) {
  if (data === null) {
    return (
      <div className="banner banner-warn">
        <span>
          Нет <span className="mono">/data/paper.json</span>. Выполните <span className="mono">make paper-trade</span> и{" "}
          <span className="mono">make web-data</span> в корне проекта.
        </span>
      </div>
    );
  }
  return <PaperView data={data} testCandles={testCandles} />;
}

function PaperView({ data, testCandles }: { data: PaperData; testCandles: TestCandlesData }) {
  const [part, setPart] = useState<PartId>("test");
  const [cost, setCost] = useState<string>(String(data.config.fee_bps + data.config.slippage_bps));
  const [delay, setDelay] = useState<string>("0");
  const [symbol, setSymbol] = useState<string>(testCandles.symbols[0] ?? "ARB");

  const p = data.parts[part];
  const results = p.results[delay];
  const paired = p.paired?.[delay];
  const primaryCost = String(data.config.fee_bps + data.config.slippage_bps);

  const chartData = useMemo(() => {
    const curves = p.curves[delay];
    return p.ts_ms.map((ts, i) => {
      const row: Record<string, number> = { ts };
      for (const s of STRATEGIES) {
        const series = curves?.[s.key]?.[cost];
        if (series && series[i] !== undefined) row[s.key] = series[i];
      }
      return row;
    });
  }, [p, delay, cost]);

  const visible = STRATEGIES.filter((s) => results?.[s.key]?.[cost] !== undefined);

  const symBars = testCandles.data[symbol]?.bars ?? [];
  const delayBars = Number(delay);
  const candles = useMemo(
    () =>
      symBars.map((b) => ({
        time: b.time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
        volume: b.volume,
      })),
    [symBars]
  );
  // Только для отображения: pos[t + 1 + d] = f(signal[t]); нет сигнала = flat. PnL здесь не вычисляется.
  const positions = useMemo(() => {
    return symBars.map((_, i) => {
      const src = i - 1 - delayBars;
      const pred = src >= 0 ? symBars[src].pred : null;
      return pred === null ? 0 : pred;
    });
  }, [symBars, delayBars]);
  const barRange =
    symBars.length > 0
      ? `${new Date(symBars[0].ts).toISOString().slice(11, 16)}–${new Date(symBars[symBars.length - 1].ts + 60_000).toISOString().slice(11, 16)}`
      : "нет данных";
  const symbolPnl = data.parts.test.per_symbol_bps[delay]?.model?.[symbol];

  return (
    <div className="stack">
      <div className="screen-header">
        <div>
          <h1 className="screen-title">Эмуляция торгов на сигналах модели</h1>
          <p className="screen-subtitle">
            Оффлайн-реплей сохранённых предсказаний (val {data.parts.val.days.length} дн., test {data.parts.test.days.length} дн.). Числа
            скопированы из reports/paper-trading.json, экспортёр ничего не пересчитывает.
          </p>
        </div>
        <span className="badge badge-warn">config {data.config_sha256.slice(0, 8)}</span>
      </div>

      <div className="banner banner-warn" role="alert">
        <AlertTriangle size={16} />
        <span>
          <strong>{data.disclaimer}</strong>
        </span>
      </div>

      <div className="card">
        <div className="btn-row" style={{ flexWrap: "wrap", gap: 16 }}>
          <div className="btn-row">
            <span className="muted mono" style={{ fontSize: 11 }}>часть</span>
            {(["val", "test"] as PartId[]).map((id) => (
              <button
                key={id}
                className={`btn btn-sm ${part === id ? "btn-active" : ""}`}
                onClick={() => setPart(id)}
              >
                {id} ({data.parts[id].window.start} … {data.parts[id].window.end})
              </button>
            ))}
          </div>
          <div className="btn-row">
            <span className="muted mono" style={{ fontSize: 11 }}>издержки, bps/сторона</span>
            {data.config.cost_grid_bps.map((c) => (
              <button
                key={c}
                className={`btn btn-sm ${cost === String(c) ? "btn-active" : ""}`}
                onClick={() => setCost(String(c))}
              >
                {costLabel(c, data.config.fee_bps, data.config.slippage_bps)}
              </button>
            ))}
          </div>
          <div className="btn-row">
            <span className="muted mono" style={{ fontSize: 11 }}>задержка входа, баров</span>
            {data.config.entry_delay_bars.map((d) => (
              <button
                key={d}
                className={`btn btn-sm ${delay === String(d) ? "btn-active" : ""}`}
                onClick={() => setDelay(String(d))}
              >
                {d}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span>
            Кумулятивный PnL портфеля, bps (равные веса, без реинвестирования) · {part} · {cost} bps/сторона · задержка {delay}
          </span>
          <span className="muted" style={{ fontSize: 12 }}>шаг {p.step_min} мин</span>
        </div>
        <div style={{ width: "100%", height: 360 }}>
          <ResponsiveContainer>
            <LineChart data={chartData} margin={{ top: 6, right: 24, left: 10, bottom: 6 }}>
              <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
              <XAxis
                dataKey="ts"
                type="number"
                domain={["dataMin", "dataMax"]}
                stroke="#8b949e"
                fontSize={11}
                tickFormatter={(v: number) => new Date(v).toISOString().slice(5, 10)}
              />
              <YAxis stroke="#8b949e" fontSize={11} />
              <Tooltip
                contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }}
                labelFormatter={(v) => new Date(Number(v)).toISOString().slice(0, 16).replace("T", " ")}
                formatter={(v: unknown) => `${bps(Number(v))} bps`}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              {visible.map((s) => (
                <Line
                  key={s.key}
                  type="monotone"
                  dataKey={s.key}
                  name={s.label}
                  stroke={s.color}
                  strokeDasharray={s.dashed ? "6 4" : undefined}
                  strokeWidth={s.key === "model" ? 2.4 : 1.4}
                  dot={false}
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span>Метрики · {part} · {cost} bps/сторона · задержка {delay}</span>
          <span className="muted" style={{ fontSize: 12 }}>oracle использует будущее и стратегией не является</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Стратегия</th>
                <th className="num">PnL всего, bps</th>
                <th className="num">в день, bps</th>
                <th className="num">hit rate, %</th>
                <th className="num">сделок</th>
                <th className="num">оборот / 1000 баров</th>
                <th className="num">экспозиция, %</th>
                <th className="num">макс. просадка, bps</th>
              </tr>
            </thead>
            <tbody>
              {visible.map((s) => {
                const m = results[s.key][cost];
                return (
                  <tr key={s.key} className={s.key === "model" ? "row-highlight" : undefined}>
                    <td style={{ color: s.color }}>{s.label}</td>
                    <td className="num">{bps(m.total_bps)}</td>
                    <td className="num">{bps(m.mean_per_day_bps)}</td>
                    <td className="num">{fixed(m.hit_rate_pct)}</td>
                    <td className="num">{loc(m.trades, 0)}</td>
                    <td className="num">{fixed(m.turnover_per_1000_bars)}</td>
                    <td className="num">{fixed(m.exposure_pct)}</td>
                    <td className="num">{loc(m.max_drawdown_bps)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {!p.rule_based.included && (
          <p className="muted mt-sm" style={{ fontSize: 12 }}>rule_based не включён: {p.rule_based.reason}</p>
        )}
      </div>

      {paired?.model_vs_flat && paired.model_vs_buy_and_hold && (
        <div className="card">
          <div className="card-title">
            <span>
              Разность model − baseline, {primaryCost} bps/сторона, задержка {delay}
            </span>
            {cost !== primaryCost && (
              <span className="badge badge-warn">доверительные интервалы посчитаны только при {primaryCost} bps</span>
            )}
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Сравнение</th>
                  <th className="num">разность всего, bps</th>
                  <th className="num">среднее в день, bps</th>
                  <th className="num">
                    {(1 - (paired.model_vs_flat.alpha ?? 0.05)) * 100}% CI среднего в день ({paired.model_vs_flat.block_minutes}-мин блоки)
                  </th>
                  <th className="num">CI по UTC-дням (n={paired.model_vs_flat.n_days}, приблиз.)</th>
                </tr>
              </thead>
              <tbody>
                {(
                  [
                    ["model − buy_and_hold", paired.model_vs_buy_and_hold],
                    ["model − flat", paired.model_vs_flat],
                  ] as const
                ).map(([name, c]) => (
                  <tr key={name}>
                    <td>{name}</td>
                    <td className="num">{bps(c.total_diff_bps)}</td>
                    <td className="num">{bps(c.mean_daily_diff_bps)}</td>
                    <td className="num">[{bps(c.ci_low_bps)}; {bps(c.ci_high_bps)}]</td>
                    <td className="num">[{bps(c.daily_ci_low_bps)}; {bps(c.daily_ci_high_bps)}]</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-title">
          <span>Позиции модели по символу · test, 26 окт 2026, {barRange} UTC · задержка {delay}</span>
          <div className="btn-row">
            <select className="select" value={symbol} onChange={(e) => setSymbol(e.target.value)}>
              {testCandles.symbols.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
            {symbolPnl !== undefined && (
              <span className="badge badge-accent">
                PnL за весь test: {bps(symbolPnl)} bps ({primaryCost})
              </span>
            )}
          </div>
        </div>
        <p className="muted" style={{ fontSize: 12, margin: "0 0 8px" }}>
          Фон: зелёный = long, красный = short, без фона = вне рынка. Позиция на баре t+1+задержка берётся из сигнала бара t; нет сигнала = flat.
          Стрелки = входы. Показ правила, не пересчёт PnL.
        </p>
        <CandleChart candles={candles} zoneStates={positions} predStates={positions} height={340} />
      </div>
    </div>
  );
}
