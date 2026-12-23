import {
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
import { AlertTriangle, Database } from "lucide-react";
import type { AuditData } from "../types/data";

interface Props {
  data: AuditData;
}

function heatColor(ratio: number): string {
  if (ratio <= 0) return "#161b22";
  if (ratio < 0.5) return "#7f1d1d";
  if (ratio < 0.9) return "#9a6700";
  if (ratio < 0.99) return "#196c2e";
  return "#2ea043";
}

export function DataScreen({ data }: Props) {
  const { cards } = data;
  const midnightLabel = data.rd_profile.find((p) => p.is_midnight)?.label;
  const rdFutureLead = data.rd_lead.filter((pt) => pt.lag > 0);

  return (
    <div className="stack">
      <div className="screen-header">
        <div>
          <h1 className="screen-title">Данные и аудит качества</h1>
          <p className="screen-subtitle">
            Сырой архив {cards.period} ({cards.days} дней, нет {cards.missing_days}). Проверены{" "}
            {cards.sha_verified} контрольных сумм SHA-256 до этапа очистки.
          </p>
        </div>
        <span className="badge badge-accent">
          <Database size={12} /> Universe v1: {cards.universe_symbols} из {cards.symbols} монет
        </span>
      </div>

      {/* Полоса KPI аудита */}
      <div className="grid grid-6">
        <div className="stat-mini">
          <div className="stat-mini-label">Файлов / монет</div>
          <div className="stat-mini-val">{cards.files.toLocaleString("ru-RU")} / {cards.symbols}</div>
          <div className="muted mono" style={{ fontSize: 11 }}>SHA-256 100% OK</div>
        </div>
        <div className="stat-mini">
          <div className="stat-mini-label">Минутных строк</div>
          <div className="stat-mini-val">8.18M</div>
          <div className="muted mono" style={{ fontSize: 11 }}>{cards.rows.toLocaleString("ru-RU")}</div>
        </div>
        <div className="stat-mini">
          <div className="stat-mini-label">Дубли / NaN / OHLC</div>
          <div className="stat-mini-val text-green">0 / 0 / 0</div>
          <div className="muted mono" style={{ fontSize: 11 }}>покрытие {cards.coverage_pct}%</div>
        </div>
        <div className="stat-mini">
          <div className="stat-mini-label">Разрывы (дыры)</div>
          <div className="stat-mini-val text-amber">{cards.gaps.toLocaleString("ru-RU")}</div>
          <div className="muted mono" style={{ fontSize: 11 }}>{cards.missing_minutes.toLocaleString("ru-RU")} мин → {cards.segments} сегм.</div>
        </div>
        <div className="stat-mini">
          <div className="stat-mini-label">Нулевой объём</div>
          <div className="stat-mini-val text-amber">{cards.zero_volume_pct}%</div>
          <div className="muted mono" style={{ fontSize: 11 }}>{cards.zero_volume_rows.toLocaleString("ru-RU")} строк</div>
        </div>
        <div className="stat-mini">
          <div className="stat-mini-label">Сбросы RD в 00:00</div>
          <div className="stat-mini-val text-red">{cards.midnight_resets.toLocaleString("ru-RU")}</div>
          <div className="muted mono" style={{ fontSize: 11 }}>скачок {cards.midnight_jump_median} vs {cards.intraday_step_median}</div>
        </div>
      </div>

      {/* Тепловая карта покрытия */}
      <div className="card">
        <div className="card-title">
          <span>Тепловая карта покрытия по дням (24 показательных монеты)</span>
          <div className="btn-row" style={{ fontSize: 11 }}>
            <span className="badge" style={{ background: "#2ea043", color: "#fff", border: "none" }}>≥99%</span>
            <span className="badge" style={{ background: "#9a6700", color: "#fff", border: "none" }}>50–90%</span>
            <span className="badge" style={{ background: "#7f1d1d", color: "#fff", border: "none" }}>&lt;50%</span>
            <span className="badge" style={{ background: "#161b22", color: "#8b949e" }}>0% (нет дня)</span>
          </div>
        </div>
        <p className="card-desc">
          Столбец <span className="mono text-amber">10-16</span> пуст у всех 243 монет — это естественная граница между train и val. Поздние листинги и делистинги отсеиваются критерием universe (≥12 дней в train, ≤30% нулевого объёма).
        </p>
        <div style={{ overflowX: "auto" }}>
          <div
            className="heatmap-grid"
            style={{
              gridTemplateColumns: `92px repeat(${data.days.length}, minmax(22px, 1fr))`,
              minWidth: 740,
            }}
          >
            <div className="muted">Монета</div>
            {data.days.map((d) => (
              <div
                key={d}
                style={{
                  textAlign: "center",
                  color: d === "2026-10-16" ? "#f85149" : "#8b949e",
                  fontWeight: d === "2026-10-16" ? 700 : 400,
                }}
              >
                {d.slice(8)}
              </div>
            ))}
            {data.heatmap.map((row) => (
              <>
                <div
                  key={`${row.symbol}-lbl`}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 4,
                    color: row.in_universe ? "#e6edf3" : "#8b949e",
                  }}
                >
                  <span>{row.symbol}</span>
                  {!row.in_universe && <span style={{ color: "#d29922", fontSize: 9 }}>out</span>}
                </div>
                {row.days.map((val, i) => (
                  <div
                    key={`${row.symbol}-${i}`}
                    className="heatmap-cell"
                    title={`${row.symbol} · ${data.days[i]}: ${(val * 100).toFixed(1)}% минут`}
                    style={{
                      background: heatColor(val),
                      border: data.days[i] === "2026-10-16" ? "1px solid rgba(248,81,73,0.45)" : undefined,
                    }}
                  />
                ))}
              </>
            ))}
          </div>
        </div>
      </div>

      {/* Гистограмма нулевого объёма + полуночный профиль RD */}
      <div className="grid grid-2">
        <div className="card">
          <div className="card-title">
            <span>Доля минут с нулевым объёмом (243 монеты)</span>
            <span className="badge badge-warn">порог universe ≤ 30%</span>
          </div>
          <p className="card-desc">
            146 ликвидных монет попали в рабочий universe; остальные 97 (в том числе 94 с test-данными) проверены отдельно как срез «вне universe».
          </p>
          <div style={{ width: "100%", height: 240 }}>
            <ResponsiveContainer>
              <BarChart data={data.zero_vol_hist} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                <XAxis dataKey="range" stroke="#8b949e" fontSize={11} />
                <YAxis stroke="#8b949e" fontSize={11} />
                <Tooltip
                  contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }}
                />
                <Bar dataKey="count" name="Монет" radius={[4, 4, 0, 0]}>
                  {data.zero_vol_hist.map((entry) => (
                    <Cell
                      key={entry.range}
                      fill={entry.bin_start < 30 ? "#3fb950" : "#d29922"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Сброс RD в 00:00 UTC — реальный профиль {data.rd_profile_symbol}</span>
            <span className="badge badge-sell">корр. с дневн. доходн. = {cards.rd_day_ret_corr}</span>
          </div>
          <p className="card-desc">
            В полночь UTC индикатор <span className="mono">rd_value</span> резко обнуляется и пересчитывается. Именно поэтому окно 64 мин пересекает разрыв, и мы тестируем качество на границах.
          </p>
          <div style={{ width: "100%", height: 240 }}>
            <ResponsiveContainer>
              <LineChart data={data.rd_profile} margin={{ top: 8, right: 12, left: -8, bottom: 4 }}>
                <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                <XAxis dataKey="label" stroke="#8b949e" fontSize={10} interval={70} />
                <YAxis stroke="#8b949e" fontSize={11} />
                <Tooltip
                  contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }}
                />
                {midnightLabel && (
                  <ReferenceLine
                    x={midnightLabel}
                    stroke="#f85149"
                    strokeDasharray="4 4"
                    label={{ value: "00:00 UTC", fill: "#f85149", fontSize: 11, position: "insideTopRight" }}
                  />
                )}
                <Line
                  type="monotone"
                  dataKey="rd"
                  name="rd_value"
                  stroke="#58a6ff"
                  dot={false}
                  strokeWidth={1.8}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Проверка опережения RD + исключение signal_barrier */}
      <div className="grid grid-2">
        <div className="card card-amber">
          <div className="card-title">
            <span>Главная находка аудита: опережение rd_value (лаг k)</span>
            <span className="badge badge-warn">выбран лаг k = 5 баров</span>
          </div>
          <p className="card-desc">
            Корреляция шага <span className="mono">Δrd_value[t]</span> с будущей доходностью{" "}
            <span className="mono">r[t+k]</span> на 1–5 мин вперёд (8.17M пар) против автокорреляции цены.
            У цены связь с будущим ≈ 0, а у <span className="mono">rd_value</span> —{" "}
            <span className="mono">+0.042 .. +0.072</span> (типично для сглаживания с пересчётом).
          </p>
          <div style={{ width: "100%", height: 220 }}>
            <ResponsiveContainer>
              <BarChart data={rdFutureLead} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid stroke="#263242" strokeDasharray="3 3" />
                <XAxis dataKey="lag_label" stroke="#8b949e" fontSize={11} />
                <YAxis stroke="#8b949e" fontSize={11} domain={[-0.05, 0.08]} />
                <Tooltip
                  contentStyle={{ background: "#121821", border: "1px solid #37475d", fontSize: 12 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <ReferenceLine y={0} stroke="#37475d" />
                <Bar dataKey="rd_corr" name="corr(Δrd[t], r[t+k])" fill="#f85149" radius={[4, 4, 0, 0]}>
                  {rdFutureLead.map((pt) => (
                    <Cell
                      key={pt.lag_label}
                      fill={pt.lag === 5 ? "#3fb950" : "#f85149"}
                    />
                  ))}
                </Bar>
                <Bar dataKey="ret_autocorr" name="autocorr цены r[t+k]" fill="#58a6ff" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
              <AlertTriangle size={15} className="text-red" />
              Защита от утечки: колонка signal_barrier исключена
            </span>
            <span className="badge badge-sell">RAW_ONLY_COLUMNS</span>
          </div>
          <p className="card-desc">
            В сыром архиве присутствует <span className="mono">signal_barrier</span> (и{" "}
            <span className="mono">rating</span>), которые на живом входе <span className="mono">64×6</span> не приходят.
            Проверка совпадения знака с будущей ценой показала:
          </p>
          <div className="grid grid-2 mt-sm">
            <div className="stat-mini">
              <div className="stat-mini-label">Совпадение с прошлыми 10 мин</div>
              <div className="stat-mini-val text-amber">{(data.signal_barrier.past_10m_agree * 100).toFixed(1)}%</div>
            </div>
            <div className="stat-mini">
              <div className="stat-mini-label">Совпадение с будущими 10 мин</div>
              <div className="stat-mini-val text-red">{(data.signal_barrier.future_10m_agree * 100).toFixed(1)}%</div>
            </div>
          </div>
          <div className="banner banner-warn mt-md">
            <span>
              {data.signal_barrier.policy} ({data.signal_barrier.risk}). Плюс{" "}
              <span className="mono">{cards.outliers_flagged.toLocaleString("ru-RU")}</span> выбросов (|r| &gt; 10%) и{" "}
              <span className="mono">{cards.flat_ohlc_runs.toLocaleString("ru-RU")}</span> плоских серий помечены флагами, не удалены.
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
