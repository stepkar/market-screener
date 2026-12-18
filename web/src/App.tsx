import { useEffect, useState } from "react";
import { livePill, useDashboardData, useLiveBundle, useServiceStatus } from "./hooks/useDashboardData";
import { OverviewScreen } from "./screens/OverviewScreen";
import { DataScreen } from "./screens/DataScreen";
import { LabelingScreen } from "./screens/LabelingScreen";
import { ValidationScreen } from "./screens/ValidationScreen";
import { ResultsScreen } from "./screens/ResultsScreen";
import { LiveServiceScreen } from "./screens/LiveServiceScreen";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { LaserPointer } from "./components/LaserPointer";
import { PaperScreen } from "./screens/PaperScreen";
import { OnlineScreen } from "./screens/OnlineScreen";
import { ContourScreen } from "./screens/ContourScreen";
import { ReproducibilityScreen } from "./screens/ReproducibilityScreen";
import type { ScreenId } from "./types/data";

const TABS: { id: ScreenId; num: string; label: string }[] = [
  { id: "overview", num: "1", label: "Обзор" },
  { id: "data", num: "2", label: "Данные" },
  { id: "labeling", num: "3", label: "Разметка" },
  { id: "validation", num: "4", label: "Валидация" },
  { id: "results", num: "5", label: "Результаты" },
  { id: "paper", num: "6", label: "Эмуляция торгов" },
  { id: "live", num: "7", label: "Живой сервис" },
  { id: "online", num: "8", label: "Онлайн (Live API)" },
  { id: "contour", num: "9", label: "Контур доставки" },
  { id: "repro", num: "10", label: "Воспроизводимость" },
];

export default function App() {
  const [screen, setScreen] = useState<ScreenId>("overview");
  const [laserOn, setLaserOn] = useState(false);
  const [lastValidPayload, setLastValidPayload] = useState<Record<string, unknown> | null>(null);
  const { data, error } = useDashboardData();
  const { status, refresh } = useServiceStatus(10_000);
  const live = useLiveBundle(5_000);
  const apiPill = livePill(live);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const idx = TABS.findIndex((t) => t.id === screen);
      if (e.key === "ArrowRight" && idx < TABS.length - 1) {
        setScreen(TABS[idx + 1].id);
      } else if (e.key === "ArrowLeft" && idx > 0) {
        setScreen(TABS[idx - 1].id);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [screen]);

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="top-bar">
          <div className="brand">
            <div className="brand-mark">MS</div>
            <div>
              <div className="brand-title">Market Screener · Стенд защиты</div>
              <div className="brand-sub">direction_state / 1m · {data?.overview.model_version ?? "ds-1m-20261214-b4f13d2e"}</div>
            </div>
          </div>

          <div className="status-pills">
            <span className={`pill ${status.apiOnline ? "ok" : "err"}`}>
              <span className="dot" />
              API :8000 {status.apiOnline ? "OK" : "OFF"}
            </span>
            <span className={`pill ${status.ready ? "ok" : status.apiOnline ? "warn" : ""}`}>
              <span className="dot" />
              /ready {status.ready ? "200" : status.apiOnline ? "503" : "—"}
            </span>
            <span className={`pill ${status.rxOnline ? "info" : ""}`}>
              <span className="dot" />
              RX :9000 {status.rxOnline ? `${status.rxCount ?? 0} (dup ${status.rxDuplicates ?? 0})` : "OFF"}
            </span>
            <span
              className={`pill ${apiPill.kind === "ok" || apiPill.kind === "warn" || apiPill.kind === "err" ? apiPill.kind : ""}`}
              title="/live/status воркера, прокси на :8100"
            >
              <span className="dot" />
              Live API: {apiPill.text}
            </span>
            <button
              type="button"
              className={`pill laser-toggle ${laserOn ? "active" : ""}`}
              onClick={() => setLaserOn((v) => !v)}
              title="Лазерная указка и обводка для защиты (горячая клавиша L)"
              aria-label={laserOn ? "Выключить лазер" : "Включить лазер"}
            >
              <span className="dot" />
              [L]
            </button>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Экраны стенда">
          {TABS.map((t) => (
            <button
              key={t.id}
              className={`nav-tab ${screen === t.id ? "active" : ""}`}
              onClick={() => setScreen(t.id)}
            >
              <span className="nav-num">{t.num}</span>
              <span>{t.label}</span>
            </button>
          ))}
          <span className="kbd-hint">← / → переключение</span>
        </nav>
      </header>

      <main className="main-content">
        {error && (
          <div className="banner banner-warn">
            <span>
              Ошибка загрузки данных стенда: <span className="mono">{error}</span>. Выполните{" "}
              <span className="mono">make web-data</span> в корне проекта.
            </span>
          </div>
        )}

        {!data && !error && (
          <div className="card">
            <span className="muted mono">Загрузка реальных данных из /data/*.json...</span>
          </div>
        )}

        <ErrorBoundary resetKey={screen}>
        {data && screen === "overview" && (
          <OverviewScreen data={data.overview} status={status} onNavigate={setScreen} />
        )}
        {data && screen === "data" && <DataScreen data={data.audit} />}
        {data && screen === "labeling" && <LabelingScreen data={data.labeling} />}
        {data && screen === "validation" && <ValidationScreen data={data.ml} />}
        {data && screen === "results" && (
          <ResultsScreen data={data.results} testCandles={data.testCandles} />
        )}
        {data && screen === "paper" && <PaperScreen data={data.paper} testCandles={data.testCandles} />}
        {screen === "online" && <OnlineScreen live={live} />}
        {data && screen === "live" && (
          <LiveServiceScreen
            testCandles={data.testCandles}
            fixtures={data.fixtures}
            status={status}
            lastValidPayload={lastValidPayload}
            onValidSent={setLastValidPayload}
            onRefreshStatus={refresh}
          />
        )}
        {data && screen === "contour" && (
          <ContourScreen
            status={status}
            lastValidPayload={lastValidPayload}
            testCandles={data.testCandles}
            onValidSent={setLastValidPayload}
            onRefreshStatus={refresh}
          />
        )}
        {data && screen === "repro" && <ReproducibilityScreen onNavigate={setScreen} />}
        </ErrorBoundary>
      </main>
      <LaserPointer active={laserOn} onToggle={() => setLaserOn((v) => !v)} resetKey={screen} />
    </div>
  );
}
