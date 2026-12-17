import { Activity, ArrowRight, CheckCircle2, ShieldAlert, Zap } from "lucide-react";
import type { OverviewData, ScreenId, ServiceStatus } from "../types/data";

interface Props {
  data: OverviewData;
  status: ServiceStatus;
  onNavigate: (id: ScreenId) => void;
}

const PIPELINE: { id: ScreenId; step: string; title: string; desc: string }[] = [
  { id: "data", step: "02", title: "Данные и аудит", desc: "5 698 файлов, 243 монеты, 8.18M строк, universe 146" },
  { id: "labeling", step: "03", title: "Разметка и 56 фич", desc: "H=15, k=0.5, ρ=0.6, m=3; 64×6 → 56 (RD лаг 5)" },
  { id: "validation", step: "04", title: "Валидация и Zoo", desc: "Split + purge 17 + embargo 64, 6 семейств, ablation" },
  { id: "results", step: "05", title: "Test holdout", desc: "macro-F1 0.4057, 94 монеты вне universe 0.4060" },
  { id: "live", step: "07", title: "FastAPI сервис", desc: "POST /v1/windows, p95 0.61 мс, все отказы" },
  { id: "contour", step: "09", title: "Контур доставки", desc: "Outbox + retry + mock-receiver (0 дублей)" },
  { id: "repro", step: "10", title: "Воспроизводимость", desc: "Docker clean-room 5м 57с, 2 558 тестов" },
];

export function OverviewScreen({ data, status, onNavigate }: Props) {
  const { kpis, reproducibility: repro } = data;

  return (
    <div className="stack">
      <div className="screen-header">
        <div>
          <h1 className="screen-title">Market Screener — направление рынка на 1m окне</h1>
          <p className="screen-subtitle">
            Классификация направления цены на ближайшие 15 минут (
            <span className="mono">SELL_HOLD / NEUTRAL / BUY_HOLD</span>) по 64-минутному окну OHLCV + RD
            с защитой от утечек и готовым Docker-контуром доставки.
          </p>
        </div>
        <div className="badge badge-warn">
          <ShieldAlert size={13} />
          Исследовательский инструмент — не торговая рекомендация
        </div>
      </div>

      {/* 4 Main KPI Cards */}
      <div className="grid grid-4">
        <div className="card card-green">
          <div className="kpi-label">Финальная модель (test)</div>
          <div className="kpi-value text-green">{kpis.model.macro_f1.toFixed(4)}</div>
          <div className="kpi-sub">
            95% CI [{kpis.model.ci_low.toFixed(4)}, {kpis.model.ci_high.toFixed(4)}]
          </div>
          <div className="mt-sm">
            <span className="badge badge-buy">
              +{kpis.diff_vs_rule.point.toFixed(4)} к rule-based
            </span>
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">Rule-based (зеркало разметчика)</div>
          <div className="kpi-value">{kpis.rule_based.macro_f1.toFixed(4)}</div>
          <div className="kpi-sub">
            95% CI [{kpis.rule_based.ci_low.toFixed(4)}, {kpis.rule_based.ci_high.toFixed(4)}]
          </div>
          <div className="mt-sm muted" style={{ fontSize: 12 }}>
            diff CI [{kpis.diff_vs_rule.low.toFixed(4)}, +{kpis.diff_vs_rule.high.toFixed(4)}]
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">Majority (всегда NEUTRAL)</div>
          <div className="kpi-value muted">{kpis.majority.macro_f1.toFixed(4)}</div>
          <div className="kpi-sub">
            95% CI [{kpis.majority.ci_low.toFixed(4)}, {kpis.majority.ci_high.toFixed(4)}]
          </div>
          <div className="mt-sm muted" style={{ fontSize: 12 }}>
            69.3% строк test — NEUTRAL
          </div>
        </div>

        <div className="card card-accent">
          <div className="kpi-label">Контроль без RD (no_rd)</div>
          <div className="kpi-value text-accent">{kpis.no_rd.macro_f1.toFixed(4)}</div>
          <div className="kpi-sub">
            95% CI [{kpis.no_rd.ci_low.toFixed(4)}, {kpis.no_rd.ci_high.toFixed(4)}]
          </div>
          <div className="mt-sm">
            <span className="badge badge-accent">
              вклад RD: +{kpis.no_rd.diff_point.toFixed(4)}
            </span>
          </div>
        </div>
      </div>

      {/* Clickable Pipeline */}
      <div className="card">
        <div className="card-title">
          <span>Сквозной пайплайн проекта</span>
          <span className="muted" style={{ fontSize: 12, fontWeight: 400 }}>
            Нажмите на любой этап для перехода к экрану
          </span>
        </div>
        <div className="pipeline-flow">
          {PIPELINE.map((item, idx) => (
            <div key={item.id} style={{ display: "flex", alignItems: "stretch", gap: 8, flex: "1 1 155px" }}>
              <button className="pipeline-step" onClick={() => onNavigate(item.id)}>
                <span className="pipeline-step-num">ЭКРАН {item.step}</span>
                <span className="pipeline-step-title">{item.title}</span>
                <span className="pipeline-step-desc">{item.desc}</span>
              </button>
              {idx < PIPELINE.length - 1 && (
                <div className="pipeline-arrow">
                  <ArrowRight size={15} />
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Live Service & Technical Spec */}
      <div className="grid grid-2">
        <div className="card">
          <div className="card-title">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
              <Activity size={15} className="text-accent" />
              Живой статус сервисов (localhost)
            </span>
            <span className="mono muted" style={{ fontSize: 11 }}>
              {status.checkedAt ? `обновлено ${status.checkedAt}` : "проверка..."}
            </span>
          </div>
          <div className="grid grid-2 mt-sm">
            <div className="stat-mini">
              <div className="stat-mini-label">GET /health (:8000)</div>
              <div className={`stat-mini-val ${status.apiOnline ? "text-green" : "text-red"}`}>
                {status.apiOnline ? "OK" : "OFFLINE"}
              </div>
              <div className="muted mono" style={{ fontSize: 11 }}>
                {status.apiVersion ? `v${status.apiVersion}` : "запустите make up"}
              </div>
            </div>
            <div className="stat-mini">
              <div className="stat-mini-label">GET /ready (:8000)</div>
              <div className={`stat-mini-val ${status.ready ? "text-green" : "text-amber"}`}>
                {status.apiOnline ? (status.ready ? "READY (200)" : "NOT READY") : "—"}
              </div>
              <div className="muted mono" style={{ fontSize: 11 }}>
                {status.activeModel ?? data.model_version}
              </div>
            </div>
            <div className="stat-mini">
              <div className="stat-mini-label">Mock Receiver (:9000)</div>
              <div className={`stat-mini-val ${status.rxOnline ? "text-green" : "muted"}`}>
                {status.rxOnline ? `${status.rxCount ?? 0} сообщ.` : "OFFLINE"}
              </div>
              <div className="muted mono" style={{ fontSize: 11 }}>
                {status.rxOnline ? `дублей: ${status.rxDuplicates ?? 0}` : "контур make up"}
              </div>
            </div>
            <div className="stat-mini">
              <div className="stat-mini-label">Задержка расчёта p95</div>
              <div className="stat-mini-val text-green">{repro.perf_p95_ms} мс</div>
              <div className="muted mono" style={{ fontSize: 11 }}>
                бюджет: &lt; {repro.perf_budget_ms} мс (p50: {repro.perf_p50_ms} мс)
              </div>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
              <Zap size={15} className="text-green" />
              Паспорт финальной сборки
            </span>
            <span className="badge badge-accent">{data.model_version}</span>
          </div>
          <div className="grid grid-3 mt-sm">
            <div className="stat-mini">
              <div className="stat-mini-label">Строк в test</div>
              <div className="stat-mini-val">{data.rows_scored.toLocaleString("ru-RU")}</div>
              <div className="muted mono" style={{ fontSize: 11 }}>{data.symbols_scored} монет</div>
            </div>
            <div className="stat-mini">
              <div className="stat-mini-label">Вход → признаки</div>
              <div className="stat-mini-val">64×6 → 56</div>
              <div className="muted mono" style={{ fontSize: 11 }}>rd_lag = 5 мин</div>
            </div>
            <div className="stat-mini">
              <div className="stat-mini-label">Защита сплита</div>
              <div className="stat-mini-val">P17 / E64</div>
              <div className="muted mono" style={{ fontSize: 11 }}>purge / embargo</div>
            </div>
          </div>
          <div className="banner banner-ok mt-md">
            <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 1 }} />
            <span>
              Все цифры на этом стенде выгружены напрямую из артефактов репозитория (<span className="mono">evaluation.json</span>,{" "}
              <span className="mono">audit.json</span>, <span className="mono">reports/*.json</span>). Живые экраны 6–7 общаются с реальным FastAPI на порту 8000.
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
