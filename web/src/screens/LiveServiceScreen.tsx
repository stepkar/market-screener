import { useMemo, useRef, useState } from "react";
import { AlertCircle, Clock, Play, Send, ShieldAlert } from "lucide-react";
import { CandleChart } from "../components/CandleChart";
import type {
  FixturesData,
  ServiceStatus,
  TestCandlesData,
  WindowsApiResponse,
} from "../types/data";

interface Props {
  testCandles: TestCandlesData;
  fixtures: FixturesData;
  status: ServiceStatus;
  lastValidPayload: Record<string, unknown> | null;
  onValidSent: (payload: Record<string, unknown>) => void;
  onRefreshStatus: () => void;
}

const FEATURE_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"];

function lastClosedMinuteMs(): number {
  return (Math.floor(Date.now() / 60_000) - 2) * 60_000;
}

function classBadge(label?: string | null) {
  if (label === "BUY_HOLD") return "badge badge-buy";
  if (label === "SELL_HOLD") return "badge badge-sell";
  return "badge badge-neutral";
}

export function LiveServiceScreen({
  testCandles,
  fixtures,
  status,
  lastValidPayload,
  onValidSent,
  onRefreshStatus,
}: Props) {
  const [symbol, setSymbol] = useState<string>(testCandles.symbols[0] ?? "ARB");
  const bars = testCandles.data[symbol]?.bars ?? [];
  const maxEnd = Math.max(63, bars.length - 1);
  const [endIdx, setEndIdx] = useState<number>(Math.min(180, maxEnd));

  const safeEnd = Math.min(Math.max(endIdx, 63), maxEnd);
  const windowBars = useMemo(() => bars.slice(safeEnd - 63, safeEnd + 1), [bars, safeEnd]);

  const miniCandles = useMemo(
    () =>
      windowBars.map((b) => ({
        time: b.time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
        volume: b.volume,
      })),
    [windowBars]
  );

  const [busy, setBusy] = useState(false);
  const [activeScenario, setActiveScenario] = useState<string>("Готово к отправке");
  const [httpCode, setHttpCode] = useState<number | null>(null);
  const [clientMs, setClientMs] = useState<number | null>(null);
  const [responseData, setResponseData] = useState<WindowsApiResponse | null>(null);
  const [rawResponse, setRawResponse] = useState<string | null>(null);
  const [rawRequest, setRawRequest] = useState<string | null>(null);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [showRaw, setShowRaw] = useState(false);

  // Сопоставляем каждой паре (символ, позиция слайдера) свою свежую закрытую минуту в [now-14m, now-2m],
  // чтобы сдвиг слайдера отправлял новый windowEndTimestamp, а повтор той же позиции давал DUPLICATE.
  const sliceSlotRef = useRef<Map<string, number>>(new Map());
  const usedBySymbolRef = useRef<Map<string, Set<number>>>(new Map());

  const allocateClosedMinuteMs = (sym: string, idx: number): number => {
    const now = Date.now();
    const baseClosed = lastClosedMinuteMs();
    const minFresh = now - 14 * 60_000;
    const key = `${sym}:${idx}`;
    const existing = sliceSlotRef.current.get(key);
    if (existing !== undefined && existing >= minFresh && existing <= baseClosed) {
      return existing;
    }

    let used = usedBySymbolRef.current.get(sym);
    if (!used) {
      used = new Set<number>();
      usedBySymbolRef.current.set(sym, used);
    }
    // Удаляем истёкшие слоты (старше 14 мин)
    for (const ts of Array.from(used)) {
      if (ts < minFresh) used.delete(ts);
    }

    for (let offsetMin = 0; offsetMin <= 12; offsetMin++) {
      const candidate = baseClosed - offsetMin * 60_000;
      if (candidate >= minFresh && !used.has(candidate)) {
        used.add(candidate);
        sliceSlotRef.current.set(key, candidate);
        return candidate;
      }
    }
    return baseClosed;
  };

  const buildWindowPayload = (shiftMode: "closed" | "unclosed" | "historical") => {
    let endTs: number;
    if (shiftMode === "closed") {
      endTs = allocateClosedMinuteMs(symbol, safeEnd);
    } else if (shiftMode === "unclosed") {
      endTs = Math.floor(Date.now() / 60_000) * 60_000;
    } else {
      endTs = windowBars[windowBars.length - 1].ts;
    }
    const startTs = endTs - 63 * 60_000;
    const nowIso = new Date().toISOString();

    return {
      contractVersion: "model-window-64x6-v1",
      timeframe: "1m",
      lookbackSteps: 64,
      featureColumns: FEATURE_COLUMNS,
      generatedAt: nowIso,
      items: [
        {
          symbol,
          state: "READY",
          reason: null,
          pointsCollected: 64,
          expectedPoints: 64,
          windowStartTimestamp: startTs,
          windowEndTimestamp: endTs,
          features: windowBars.map((b) => [b.rd, b.open, b.high, b.low, b.close, b.volume]),
        },
      ],
    };
  };

  const sendRaw = async (label: string, bodyText: string, rememberPayload?: Record<string, unknown>) => {
    setBusy(true);
    setActiveScenario(label);
    setFetchError(null);
    setRawRequest(bodyText.length > 4000 ? `${bodyText.slice(0, 4000)}\n... [усечено, всего ${bodyText.length} байт]` : bodyText);
    const t0 = performance.now();
    try {
      const res = await fetch("/api/v1/windows", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: bodyText,
      });
      const elapsed = performance.now() - t0;
      const text = await res.text();
      setHttpCode(res.status);
      setClientMs(Number(elapsed.toFixed(1)));
      setRawResponse(text);
      try {
        const parsed = JSON.parse(text) as WindowsApiResponse;
        setResponseData(parsed);
      } catch {
        setResponseData(null);
      }
      if (rememberPayload && res.ok) {
        onValidSent(rememberPayload);
      }
      onRefreshStatus();
    } catch (e) {
      setFetchError(
        e instanceof Error
          ? `Нет связи с FastAPI на :8000 (${e.message}). Запустите make up в корне проекта.`
          : "Сервис недоступен"
      );
      setResponseData(null);
      setHttpCode(null);
    } finally {
      setBusy(false);
    }
  };

  const sendLiveWindow = () => {
    const payload = buildWindowPayload("closed");
    sendRaw(`Живое окно ${symbol} (сдвиг к закрытой минуте)`, JSON.stringify(payload, null, 2), payload);
  };

  const sendDuplicate = () => {
    if (!lastValidPayload) {
      const payload = buildWindowPayload("closed");
      sendRaw("Первая отправка (нажмите ещё раз для ДУБЛЯ)", JSON.stringify(payload, null, 2), payload);
      return;
    }
    sendRaw("ДУБЛЬ — повтор последнего валидного окна", JSON.stringify(lastValidPayload, null, 2));
  };

  const sendFixture = (key: string, title: string, patchFreshTs = false) => {
    const base = structuredClone(fixtures.scenarios[key]) as Record<string, unknown>;
    if (patchFreshTs && Array.isArray(base.items) && base.items.length > 0) {
      const item = base.items[0] as Record<string, unknown>;
      const endTs = lastClosedMinuteMs();
      item.windowEndTimestamp = endTs;
      if (typeof item.windowStartTimestamp === "number") {
        item.windowStartTimestamp = endTs - 63 * 60_000;
      }
      base.generatedAt = new Date().toISOString();
    }
    sendRaw(title, JSON.stringify(base, null, 2));
  };

  const sendUnclosed = () => {
    const payload = buildWindowPayload("unclosed");
    sendRaw("UNCLOSED_BAR — текущая незакрытая минута", JSON.stringify(payload, null, 2));
  };

  const sendNan = () => {
    sendRaw("NON_FINITE — сырой фикстурный NaN", fixtures.nan_raw);
  };

  const sendWrongContract = () => {
    sendRaw(
      "SCHEMA_ERROR — чужой contractVersion",
      JSON.stringify(fixtures.wrong_contract, null, 2)
    );
  };

  const firstRes = responseData?.results?.[0];
  const firstMeta = responseData?.items?.[0];
  const lastBar = windowBars[windowBars.length - 1];

  return (
    <div className="stack">
      <div className="screen-header">
        <div>
          <h1 className="screen-title">Живой сервис FastAPI — POST /v1/windows</h1>
          <p className="screen-subtitle">
            Прямые HTTP-запросы к <span className="mono">model-service (:8000)</span>. Выбор реального окна 64×6 из test + все 8 сценариев защитных отказов.
          </p>
        </div>
        <span className="badge badge-warn">
          <Clock size={12} /> демо: метки времени сдвинуты к текущей закрытой минуте
        </span>
      </div>

      {!status.apiOnline && (
        <div className="banner banner-warn">
          <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          <span>
            Сервис FastAPI на <span className="mono">127.0.0.1:8000</span> сейчас не запущен. Поднимите контур командой{" "}
            <span className="mono">make up</span> в корне репозитория — индикатор в шапке станет зелёным, и все кнопки заработают в реальном времени.
          </span>
        </div>
      )}

      <div className="grid grid-2">
        {/* Слева: выбор окна и сценарии */}
        <div className="stack">
          <div className="card">
            <div className="card-title">
              <span>1. Выбор реального окна 64×6 (test 2026-10-26)</span>
              <span className="badge badge-accent">
                {symbol} · {lastBar ? new Date(lastBar.ts).toISOString().slice(11, 16) : "—"} UTC
              </span>
            </div>

            <div className="btn-row">
              {testCandles.symbols.map((s) => (
                <button
                  key={s}
                  className={`btn btn-sm ${symbol === s ? "btn-active" : ""}`}
                  onClick={() => setSymbol(s)}
                >
                  {s}
                </button>
              ))}
            </div>

            <div className="mt-md">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }} className="muted">
                <span>Срез окна (конечный бар #{safeEnd})</span>
                <span className="mono">
                  истина в test:{" "}
                  {lastBar?.label === 1 ? "BUY_HOLD" : lastBar?.label === -1 ? "SELL_HOLD" : "NEUTRAL"}
                </span>
              </div>
              <input
                type="range"
                min={63}
                max={maxEnd}
                value={safeEnd}
                onChange={(e) => setEndIdx(Number(e.target.value))}
                style={{ width: "100%", marginTop: 6 }}
              />
            </div>

            <div className="mt-sm">
              <CandleChart candles={miniCandles} height={210} highlightEndIndex={miniCandles.length - 1} />
            </div>

            <div className="btn-row mt-md">
              <button className="btn btn-primary" disabled={busy} onClick={sendLiveWindow}>
                <Send size={14} />
                Отправить POST /v1/windows
              </button>
              <button className="btn" disabled={busy} onClick={sendDuplicate}>
                <Play size={14} />
                ДУБЛЬ (повторить окно)
              </button>
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <ShieldAlert size={14} className="text-amber" />
                2. Сценарии защитных отказов (1 клик)
              </span>
              <span className="muted" style={{ fontSize: 11.5 }}>из fixtures/windows/*.json</span>
            </div>
            <p className="card-desc">
              Сервис никогда не падает с 500 и не молча скорит битые данные: возвращает явный{" "}
              <span className="mono">NO_SIGNAL</span> или <span className="mono">ERROR</span> с машиночитаемой причиной.
            </p>
            <div className="btn-row">
              <button className="btn btn-sm" disabled={busy} onClick={() => sendFixture("warmup", "WARMUP — прогрев окна", true)}>
                WARMUP
              </button>
              <button className="btn btn-sm" disabled={busy} onClick={() => sendFixture("stale", "STALE — устаревшее окно (>15 мин)", false)}>
                STALE
              </button>
              <button className="btn btn-sm" disabled={busy} onClick={() => sendFixture("gap_bounds", "GAP — разрыв границ окна", true)}>
                GAP
              </button>
              <button className="btn btn-sm" disabled={busy} onClick={sendUnclosed}>
                UNCLOSED_BAR
              </button>
              <button className="btn btn-sm btn-danger" disabled={busy} onClick={sendNan}>
                NaN (NON_FINITE)
              </button>
              <button className="btn btn-sm btn-danger" disabled={busy} onClick={() => sendFixture("wrong_shape", "WRONG_SHAPE — битая форма матрицы", true)}>
                WRONG_SHAPE
              </button>
              <button className="btn btn-sm btn-danger" disabled={busy} onClick={sendWrongContract}>
                Чужой контракт (SCHEMA_ERROR)
              </button>
            </div>
          </div>
        </div>

        {/* Справа: карточка ответа сервиса */}
        <div className="card stack">
          <div className="card-title" style={{ marginBottom: 0 }}>
            <span>Ответ сервиса</span>
            <div className="btn-row">
              {httpCode !== null && (
                <span className={`badge ${httpCode < 300 ? "badge-buy" : "badge-sell"}`}>
                  HTTP {httpCode}
                </span>
              )}
              {clientMs !== null && <span className="badge">{clientMs} мс (RTT)</span>}
            </div>
          </div>

          <div className="muted mono" style={{ fontSize: 12 }}>
            Сценарий: <strong style={{ color: "#e6edf3" }}>{activeScenario}</strong>
          </div>

          {fetchError && (
            <div className="banner banner-warn">
              <AlertCircle size={16} style={{ flexShrink: 0 }} />
              <span>{fetchError}</span>
            </div>
          )}

          {responseData && (
            <>
              <div className="grid grid-3">
                <div className="stat-mini">
                  <div className="stat-mini-label">Статус / Причина</div>
                  <div className="stat-mini-val" style={{ fontSize: 16 }}>
                    {firstRes ? firstRes.status : responseData.envelope_reason ?? "—"}
                  </div>
                  <div className="muted mono" style={{ fontSize: 11 }}>
                    {firstMeta?.duplicate
                      ? "DUPLICATE (идемпотентно)"
                      : firstRes?.reason ?? firstMeta?.reason ?? responseData.envelope_reason ?? "none"}
                  </div>
                </div>

                <div className="stat-mini">
                  <div className="stat-mini-label">Класс</div>
                  <div className="mt-sm">
                    {firstRes?.prediction ? (
                      <span className={classBadge(firstRes.prediction.label)}>
                        {firstRes.prediction.label}
                      </span>
                    ) : (
                      <span className="badge badge-warn">НЕТ СИГНАЛА</span>
                    )}
                  </div>
                  <div className="muted mono mt-sm" style={{ fontSize: 11 }}>
                    {firstRes?.prediction?.abstained ? "abstained: true" : "abstained: false"}
                  </div>
                </div>

                <div className="stat-mini">
                  <div className="stat-mini-label">Серверная задержка</div>
                  <div className="stat-mini-val text-green" style={{ fontSize: 16 }}>
                    {typeof firstRes?.latency_ms === "number" ? `${firstRes.latency_ms.toFixed(2)} мс` : "—"}
                  </div>
                  <div className="muted mono" style={{ fontSize: 11 }}>
                    {firstRes?.model_version ?? status.activeModel ?? "—"}
                  </div>
                </div>
              </div>

              {firstRes?.prediction?.probabilities && (
                <div className="stat-mini">
                  <div className="stat-mini-label">
                    Калиброванные вероятности (confidence:{" "}
                    {typeof firstRes.prediction.confidence === "number"
                      ? (firstRes.prediction.confidence * 100).toFixed(1) + "%"
                      : "—"}
                    )
                  </div>
                  <div className="stack mt-sm" style={{ gap: 8 }}>
                    {[
                      { k: "SELL_HOLD", color: "#f85149" },
                      { k: "NEUTRAL", color: "#8b949e" },
                      { k: "BUY_HOLD", color: "#3fb950" },
                    ].map(({ k, color }) => {
                      const p = firstRes.prediction?.probabilities?.[k] ?? 0;
                      return (
                        <div key={k} style={{ display: "flex", alignItems: "center", gap: 10 }}>
                          <span className="mono" style={{ width: 88, fontSize: 12 }}>{k}</span>
                          <div className="prob-bar-track">
                            <div
                              className="prob-bar-fill"
                              style={{ width: `${(p * 100).toFixed(1)}%`, background: color }}
                            />
                          </div>
                          <span className="mono" style={{ width: 52, textAlign: "right", fontSize: 12 }}>
                            {(p * 100).toFixed(1)}%
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {firstRes?.processing_id && (
                <div className="muted mono" style={{ fontSize: 11.5 }}>
                  processing_id: <span style={{ color: "#58a6ff" }}>{firstRes.processing_id}</span>
                </div>
              )}
            </>
          )}

          {!responseData && !fetchError && (
            <div className="banner banner-info">
              <span>
                Нажмите <strong>«Отправить POST /v1/windows»</strong> или любой из 7 сценариев отказов слева — здесь появятся живой ответ, вероятности и JSON.
              </span>
            </div>
          )}

          <div>
            <button className="btn btn-sm" onClick={() => setShowRaw((s) => !s)}>
              {showRaw ? "Скрыть сырой JSON" : "Показать сырой JSON запроса и ответа"}
            </button>
          </div>

          {showRaw && (
            <div className="stack">
              {rawResponse && (
                <div>
                  <div className="stat-mini-label">Ответ (JSON)</div>
                  <pre className="code-block mt-sm">
                    {(() => {
                      try {
                        return JSON.stringify(JSON.parse(rawResponse), null, 2);
                      } catch {
                        return rawResponse;
                      }
                    })()}
                  </pre>
                </div>
              )}
              {rawRequest && (
                <div>
                  <div className="stat-mini-label">Запрос (JSON)</div>
                  <pre className="code-block mt-sm">{rawRequest}</pre>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
