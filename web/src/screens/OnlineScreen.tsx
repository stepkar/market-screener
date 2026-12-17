import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle } from "lucide-react";
import { livePill } from "../hooks/useDashboardData";
import { bps, fixed } from "../utils/format";
import type { LiveBundle } from "../types/data";

interface Props {
  live: LiveBundle;
}

const AGE_LIMIT_MIN = 15;
const BIN_MIN = 1;
const BINS = 20;
const FEED_ROWS = 50;

const hhmmss = (ms: number | null | undefined) => (ms == null ? "—" : new Date(ms).toISOString().slice(11, 19));
const minutes = (ms: number | null | undefined) => (ms == null ? "—" : `${(ms / 60_000).toFixed(1)} мин`);

function labelBadge(label: string | null): string {
  if (label === "BUY_HOLD") return "badge badge-buy";
  if (label === "SELL_HOLD") return "badge badge-sell";
  return "badge badge-neutral";
}

export function OnlineScreen({ live }: Props) {
  const st = live.status;
  const paper = live.paper;
  const isMock = st?.source === "mock";
  const pill = livePill(live);

  const histogram = useMemo(() => {
    const counts = new Array<number>(BINS + 1).fill(0);
    let n = 0;
    for (const r of live.recent) {
      if (r.age_from_close_ms === null) continue;
      n += 1;
      const bin = Math.min(BINS, Math.max(0, Math.floor(r.age_from_close_ms / 60_000 / BIN_MIN)));
      counts[bin] += 1;
    }
    return {
      total: n,
      bins: counts.map((c, i) => ({ bin: i, label: i === BINS ? `${BINS}+` : String(i), n: c })),
    };
  }, [live.recent]);

  const equity = useMemo(() => {
    if (!paper) return [];
    const eq = paper.portfolio.equity;
    return eq.ts_ms.map((ts, i) => ({ ts, bps: eq.bps[i] }));
  }, [paper]);

  const positions = useMemo(
    () =>
      paper
        ? Object.entries(paper.positions).sort(([a], [b]) => a.localeCompare(b))
        : [],
    [paper]
  );
  const symbolPnl = useMemo(
    () =>
      paper
        ? Object.entries(paper.per_symbol)
            .sort(([, a], [, b]) => Math.abs(b.pnl_bps ?? 0) - Math.abs(a.pnl_bps ?? 0))
            .slice(0, 12)
        : [],
    [paper]
  );

  const pillClass =
    pill.kind === "ok" ? "ok" : pill.kind === "warn" ? "warn" : pill.kind === "err" ? "err" : "";

  return (
    <div className="stack">
      <div className="screen-header">
        <div>
          <h1 className="screen-title">Онлайн (API заказчика)</h1>
          <p className="screen-subtitle">
            Состояние воркера, качество входящих окон, лента сигналов и онлайн-эмуляция торгов. Данные: /live/status, /live/recent, /live/paper (обновление каждые 5 с).
          </p>
        </div>
        <span className={`pill ${pillClass}`}>
          <span className="dot" />
          API заказчика: {pill.text}
        </span>
      </div>

      {isMock && (
        <div className="banner banner-warn" role="alert">
          <AlertTriangle size={16} />
          <span>
            <strong>MOCK:</strong> это синтетический mock-API (профиль live-mock), а не данные заказчика. Нельзя показывать как результат на реальном API.
          </span>
        </div>
      )}

      {!live.reachable && (
        <div className="banner banner-warn">
          <span>
            Воркер недоступен на <span className="mono">/live/*</span> (прокси на 127.0.0.1:8100). Запустите{" "}
            <span className="mono">make live-mock</span> (или <span className="mono">make live</span>) и обновите экран.
          </span>
        </div>
      )}

      {st && (
        <>
          <div className="grid grid-2">
            <div className="card">
              <div className="card-title">
                <span>Подключение</span>
                <span className={`badge ${isMock ? "badge-warn" : "badge-accent"}`}>{isMock ? "MOCK" : st.source}</span>
              </div>
              <div className="grid grid-3">
                <Stat label="Хост API" value={st.api_host ?? "—"} />
                <Stat label="Последний опрос (UTC)" value={hhmmss(st.poll?.last_poll_ts_ms ?? null)} />
                <Stat label="HTTP статус" value={st.poll?.last_http_status?.toString() ?? "—"} />
                <Stat
                  label="Задержка ответа"
                  value={st.poll?.last_latency_ms != null ? `${st.poll.last_latency_ms} мс` : "—"}
                />
                <Stat
                  label="Опросов ok / сбой"
                  value={st.poll ? `${st.poll.polls_ok} / ${st.poll.polls_failed}` : "—"}
                />
                <Stat
                  label="Авторизация"
                  value={st.poll?.auth_ok == null ? "—" : st.poll.auth_ok ? "ok" : "ОТКЛОНЕНА"}
                />
              </div>
              <p className="muted mono mt-sm" style={{ fontSize: 11 }}>
                модель {st.model_version ?? "—"} · аптайм {Math.floor(st.uptime_s / 60)} мин · конвертов {st.envelopes}
                {Object.keys(st.envelopes_rejected).length > 0 &&
                  ` · отклонено ${JSON.stringify(st.envelopes_rejected)}`}
              </p>
            </div>

            <div className="card">
              <div className="card-title">
                <span>Качество данных</span>
                <span className="muted" style={{ fontSize: 12 }}>возраст = приём − конец окна − 60 с</span>
              </div>
              <div className="grid grid-3">
                <Stat label="Окон READY" value={String(st.items_by_state["READY"] ?? 0)} />
                <Stat label="Окон WARMUP" value={String(st.items_by_state["WARMUP"] ?? 0)} />
                <Stat
                  label="Старше 15 мин"
                  value={
                    st.age_from_close.share_over_15min === null
                      ? "—"
                      : `${fixed(st.age_from_close.share_over_15min * 100)}%`
                  }
                />
                <Stat label="Возраст, медиана" value={minutes(st.age_from_close.median_ms)} />
                <Stat label="Возраст, p95" value={minutes(st.age_from_close.p95_ms)} />
                <Stat label="Возраст, макс" value={minutes(st.age_from_close.max_ms)} />
              </div>
              <p className="muted mono mt-sm" style={{ fontSize: 11 }}>
                WARMUP по причинам: {Object.keys(st.warmup_reasons).length === 0 ? "—" : JSON.stringify(st.warmup_reasons)}
              </p>
              <p className="muted mono" style={{ fontSize: 11 }}>
                результаты: {Object.keys(st.results).length === 0 ? "—" : JSON.stringify(st.results)}
              </p>
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              <span>Возраст окон от закрытия бара, мин ({histogram.total} из последних {live.recent.length} результатов с известным возрастом)</span>
              <span className="badge badge-warn">лимит {AGE_LIMIT_MIN} мин</span>
            </div>
            <div style={{ width: "100%", height: 200 }}>
              <ResponsiveContainer>
                <BarChart data={histogram.bins} margin={{ top: 6, right: 24, left: 0, bottom: 6 }}>
                  <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                  <XAxis dataKey="label" stroke="#8b949e" fontSize={11} />
                  <YAxis allowDecimals={false} stroke="#8b949e" fontSize={11} />
                  <Tooltip
                    contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }}
                    formatter={(v: unknown) => [String(v), "окон"]}
                    labelFormatter={(l) => `${l} мин`}
                  />
                  <ReferenceLine x={String(AGE_LIMIT_MIN)} stroke="#f85149" strokeDasharray="4 3" label={{ value: "15 мин", fill: "#f85149", fontSize: 11 }} />
                  <Bar dataKey="n" fill="#58a6ff" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </>
      )}

      <div className="card">
        <div className="card-title">
          <span>Лента сигналов (последние {FEED_ROWS})</span>
          <span className="muted" style={{ fontSize: 12 }}>обновлено {live.checkedAt ?? "—"}</span>
        </div>
        <div className="table-wrap" style={{ maxHeight: 360, overflow: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Символ</th>
                <th>Конец окна (UTC)</th>
                <th className="num">Возраст</th>
                <th>Результат</th>
                <th className="num">P(sell / neutral / buy)</th>
              </tr>
            </thead>
            <tbody>
              {live.recent.length === 0 && (
                <tr>
                  <td colSpan={5} className="muted">нет данных</td>
                </tr>
              )}
              {live.recent.slice(0, FEED_ROWS).map((r, i) => (
                <tr key={`${r.symbol}-${r.window_end_ts}-${r.receive_ts}-${i}`}>
                  <td className="mono">{r.symbol}</td>
                  <td className="mono">{hhmmss(r.window_end_ts)}</td>
                  <td className="num">{minutes(r.age_from_close_ms)}</td>
                  <td>
                    {r.status === "OK" ? (
                      <span className={labelBadge(r.label)}>{r.label}</span>
                    ) : (
                      <span className="badge badge-warn">
                        NO_SIGNAL{r.reason ? ` · ${r.reason}` : r.status !== "NO_SIGNAL" && r.status !== "NONE" ? ` · ${r.status}` : ""}
                      </span>
                    )}
                  </td>
                  <td className="num mono">
                    {r.probabilities
                      ? ["SELL_HOLD", "NEUTRAL", "BUY_HOLD"]
                          .map((k) => fixed(r.probabilities?.[k], 2))
                          .join(" / ")
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {paper && (
        <div className="card">
          <div className="card-title">
            <span>Онлайн-эмуляция торгов {isMock || paper.source === "mock" ? "(MOCK)" : ""}</span>
            <span className="badge badge-accent">{paper.cost_bps_per_side ?? "n/a"} bps/сторона</span>
          </div>
          <div className="banner banner-warn" role="alert">
            <AlertTriangle size={16} />
            <span>{paper.disclaimer}</span>
          </div>
          <p className="muted mono mt-sm" style={{ fontSize: 11 }}>{paper.entry_rule}</p>
          <div className="grid grid-3 mt-sm">
            <Stat label="PnL портфеля, bps" value={bps(paper.portfolio.total_bps)} />
            <Stat label="gross / издержки, bps" value={`${bps(paper.portfolio.gross_bps)} / ${fixed(paper.portfolio.cost_bps)}`} />
            <Stat label="Сделок · экспозиция" value={`${paper.portfolio.trades ?? "n/a"} · ${fixed(paper.portfolio.exposure_pct)}%`} />
            <Stat label="Символов · баров учтено" value={`${paper.symbols ?? "n/a"} · ${paper.settled_bars ?? "n/a"}`} />
            <Stat label="Сигналов ждёт входа" value={String(paper.pending_signals ?? "n/a")} />
            <Stat label="Открытых позиций" value={String(positions.length)} />
          </div>
          <div style={{ width: "100%", height: 260 }} className="mt-md">
            <ResponsiveContainer>
              <LineChart data={equity} margin={{ top: 6, right: 24, left: 10, bottom: 6 }}>
                <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                <XAxis
                  dataKey="ts"
                  type="number"
                  domain={["dataMin", "dataMax"]}
                  stroke="#8b949e"
                  fontSize={11}
                  tickFormatter={(v: number) => hhmmss(v).slice(0, 5)}
                />
                <YAxis stroke="#8b949e" fontSize={11} />
                <Tooltip
                  contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }}
                  labelFormatter={(v) => new Date(Number(v)).toISOString().slice(0, 16).replace("T", " ")}
                  formatter={(v: unknown) => [`${bps(Number(v))} bps`, "PnL"]}
                />
                <Line type="monotone" dataKey="bps" stroke="#3fb950" strokeWidth={2} dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-2 mt-md">
            <div className="table-wrap" style={{ maxHeight: 260, overflow: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Открытая позиция</th>
                    <th>Сторона</th>
                    <th>Сигнал (конец окна, UTC)</th>
                  </tr>
                </thead>
                <tbody>
                  {positions.length === 0 && (
                    <tr>
                      <td colSpan={3} className="muted">нет открытых позиций</td>
                    </tr>
                  )}
                  {positions.map(([sym, p]) => (
                    <tr key={sym}>
                      <td className="mono">{sym}</td>
                      <td>
                        <span className={p.position > 0 ? "badge badge-buy" : "badge badge-sell"}>
                          {p.position > 0 ? "long" : "short"}
                        </span>
                      </td>
                      <td className="mono">{hhmmss(p.signal_window_end_ts)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="table-wrap" style={{ maxHeight: 260, overflow: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Символ (топ-12 по |PnL|)</th>
                    <th className="num">PnL, bps</th>
                    <th className="num">сделок</th>
                  </tr>
                </thead>
                <tbody>
                  {symbolPnl.map(([sym, v]) => (
                    <tr key={sym}>
                      <td className="mono">{sym}</td>
                      <td className="num">{bps(v.pnl_bps)}</td>
                      <td className="num">{v.trades ?? "n/a"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat-mini">
      <div className="stat-mini-label">{label}</div>
      <div className="stat-mini-val" style={{ fontSize: 15 }}>{value}</div>
    </div>
  );
}
