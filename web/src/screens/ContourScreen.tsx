import { useEffect, useState } from "react";
import { AlertCircle, Box, RefreshCw, Repeat } from "lucide-react";
import type { RxReceivedResponse, ServiceStatus, TestCandlesData } from "../types/data";

interface Props {
  status: ServiceStatus;
  lastValidPayload: Record<string, unknown> | null;
  testCandles: TestCandlesData;
  onValidSent: (payload: Record<string, unknown>) => void;
  onRefreshStatus: () => void;
}

export function ContourScreen({
  status,
  lastValidPayload,
  testCandles,
  onValidSent,
  onRefreshStatus,
}: Props) {
  const [rx, setRx] = useState<RxReceivedResponse | null>(null);
  const [rxErr, setRxErr] = useState<string | null>(null);
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null);
  const [replaying, setReplaying] = useState(false);
  const [replayMsg, setReplayMsg] = useState<string | null>(null);

  const loadReceived = async () => {
    try {
      const res = await fetch("/rx/received", { signal: AbortSignal.timeout(2500) });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = (await res.json()) as RxReceivedResponse;
      setRx(json);
      setRxErr(null);
    } catch (e) {
      setRxErr(e instanceof Error ? e.message : "mock-receiver недоступен");
      setRx(null);
    }
  };

  useEffect(() => {
    loadReceived();
    const id = window.setInterval(loadReceived, 5000);
    return () => window.clearInterval(id);
  }, []);

  const replayLastWindow = async () => {
    setReplaying(true);
    setReplayMsg(null);
    try {
      let payload = lastValidPayload;
      if (!payload) {
        // Собираем детерминированное свежее демо-окно по ARB и отправляем дважды
        const bars = testCandles.data["ARB"]?.bars?.slice(100, 164) ?? [];
        const endTs = (Math.floor(Date.now() / 60_000) - 2) * 60_000;
        payload = {
          contractVersion: "model-window-64x6-v1",
          timeframe: "1m",
          lookbackSteps: 64,
          featureColumns: ["rd_value", "open", "high", "low", "close", "volume"],
          generatedAt: new Date().toISOString(),
          items: [
            {
              symbol: "ARB",
              state: "READY",
              reason: null,
              pointsCollected: 64,
              expectedPoints: 64,
              windowStartTimestamp: endTs - 63 * 60_000,
              windowEndTimestamp: endTs,
              features: bars.map((b) => [b.rd, b.open, b.high, b.low, b.close, b.volume]),
            },
          ],
        };
        await fetch("/api/v1/windows", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        onValidSent(payload);
      }

      const res = await fetch("/api/v1/windows", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const j = await res.json();
      const dup = j?.items?.[0]?.duplicate;
      setReplayMsg(
        dup
          ? "Повтор принят идемпотентно: duplicate=true, в mock-receiver дубль не ушёл (duplicates=0)."
          : "Окно отправлено (повторите ещё раз, чтобы увидеть duplicate=true)."
      );
      await new Promise((r) => setTimeout(r, 400));
      await loadReceived();
      onRefreshStatus();
    } catch (e) {
      setReplayMsg(`Ошибка отправки: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setReplaying(false);
    }
  };

  return (
    <div className="stack">
      <div className="screen-header">
        <div>
          <h1 className="screen-title">Контур доставки, Outbox и Docker</h1>
          <p className="screen-subtitle">
            Локальный приёмник <span className="mono">mock-receiver (:9000)</span>, гарантия идемпотентности (0 дублей),
            3 профиля Docker Compose и живая лента доставленных сообщений.
          </p>
        </div>
        <div className="btn-row">
          <button className="btn btn-primary btn-sm" disabled={replaying || !status.apiOnline} onClick={replayLastWindow}>
            <Repeat size={13} />
            Повторить последнее окно
          </button>
          <button className="btn btn-sm" onClick={loadReceived}>
            <RefreshCw size={13} />
            Обновить ленту
          </button>
        </div>
      </div>

      {replayMsg && (
        <div className="banner banner-ok">
          <span>{replayMsg}</span>
        </div>
      )}

      {rxErr && (
        <div className="banner banner-warn">
          <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          <span>
            <span className="mono">mock-receiver</span> на <span className="mono">127.0.0.1:9000</span> не запущен ({rxErr}).
            Выполните <span className="mono">make up</span> и <span className="mono">make demo</span> в корне проекта — здесь мгновенно появятся 9 доставленных сообщений и 0 дублей.
          </span>
        </div>
      )}

      {/* Счётчики доставки */}
      <div className="grid grid-4">
        <div className="card card-green">
          <div className="kpi-label">Принято (count)</div>
          <div className="kpi-value text-green">{rx ? rx.count : "—"}</div>
          <div className="kpi-sub">GET :9000/received</div>
        </div>
        <div className="card">
          <div className="kpi-label">Дубли (duplicates)</div>
          <div className={`kpi-value ${rx && rx.duplicates === 0 ? "text-green" : "text-amber"}`}>
            {rx ? rx.duplicates : "—"}
          </div>
          <div className="kpi-sub">идемпотентность по ключу окна</div>
        </div>
        <div className="card">
          <div className="kpi-label">Конфликты (conflicts)</div>
          <div className="kpi-value">{rx ? rx.conflicts : "—"}</div>
          <div className="kpi-sub">разные payload на один ключ</div>
        </div>
        <div className="card">
          <div className="kpi-label">Отклонено (rejected)</div>
          <div className="kpi-value">{rx ? rx.rejected : "—"}</div>
          <div className="kpi-sub">битая схема приёмника</div>
        </div>
      </div>

      {/* Схема архитектуры контейнеров */}
      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Box size={15} className="text-accent" />
            Схема контура доставки и 3 профиля Docker Compose
          </span>
          <span className="badge badge-accent">docker compose --profile contour / train / live</span>
        </div>
        <div className="grid grid-3 mt-sm">
          <div className="stat-mini">
            <div className="badge badge-buy">Профиль 1: contour (локальный стенд)</div>
            <div className="mt-sm muted" style={{ fontSize: 12.5 }}>
              <span className="mono">model-service :8000</span> → SQLite <span className="mono">outbox</span> (retry с backoff) →{" "}
              <span className="mono">mock-receiver :9000</span>. Поднимается одной командой <span className="mono">make up</span>, проверяется <span className="mono">make demo</span> (9 сообщений, 0 дублей).
            </div>
          </div>
          <div className="stat-mini">
            <div className="badge badge-accent">Профиль 2: train (clean-room)</div>
            <div className="mt-sm muted" style={{ fontSize: 12.5 }}>
              Полностью оффлайн-переобучение в контейнере (<span className="mono">make docker-train</span>): аудит → очистка → разметка → сплит → обучение → тест → упаковка архива. 5 мин 57 с, пик 7.87 GiB.
            </div>
          </div>
          <div className="stat-mini">
            <div className="badge badge-purple">Профиль 3: live (подключение к стенду)</div>
            <div className="mt-sm muted" style={{ fontSize: 12.5 }}>
              <span className="mono">window-poller</span> → <span className="mono">model-service</span> → внешний webhook (<span className="mono">ms-result.v1</span> или legacy <span className="mono">mifi-signal.v0</span>). Конфигурируется только через <span className="mono">.env</span>.
            </div>
          </div>
        </div>
        <pre className="code-block mt-md">
{`# Поднять локальный контур и прогнать сквозную проверку доставки:
make up
make demo    # → шлёт фикстуры + повтор (проверка дедупликации) → ждёт count=9, duplicates=0`}
        </pre>
      </div>

      {/* Таблица живой ленты принятых сообщений */}
      <div className="card">
        <div className="card-title">
          <span>Живая лента mock-receiver (последние {rx?.items?.length ?? 0} сообщений)</span>
          <span className="muted" style={{ fontSize: 11.5 }}>нажмите на строку, чтобы развернуть JSON</span>
        </div>
        {rx && rx.items.length > 0 ? (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Монета</th>
                  <th>Статус</th>
                  <th>Причина / Класс</th>
                  <th>Схема</th>
                  <th>window_end_ts</th>
                </tr>
              </thead>
              <tbody>
                {[...rx.items].reverse().map((it, idx) => {
                  const isOpen = expandedIdx === idx;
                  return (
                    <>
                      <tr
                        key={idx}
                        style={{ cursor: "pointer" }}
                        onClick={() => setExpandedIdx(isOpen ? null : idx)}
                      >
                        <td className="mono muted">{rx.items.length - idx}</td>
                        <td className="mono"><strong>{it.symbol ?? "—"}</strong></td>
                        <td>
                          <span className={`badge ${it.status === "OK" ? "badge-buy" : "badge-warn"}`}>
                            {it.status ?? "—"}
                          </span>
                        </td>
                        <td className="mono">
                          {it.prediction?.label ?? it.reason ?? "—"}
                        </td>
                        <td className="mono muted">{it.schema_version ?? "ms-result.v1"}</td>
                        <td className="mono muted">
                          {typeof it.window_end_ts === "number"
                            ? new Date(it.window_end_ts).toISOString().slice(0, 19).replace("T", " ")
                            : "—"}
                        </td>
                      </tr>
                      {isOpen && (
                        <tr key={`exp-${idx}`}>
                          <td colSpan={6} style={{ background: "#090d12" }}>
                            <pre className="code-block" style={{ border: "none", maxHeight: 220 }}>
                              {JSON.stringify(it, null, 2)}
                            </pre>
                          </td>
                        </tr>
                      )}
                    </>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="muted" style={{ fontSize: 13 }}>
            Лента пока пуста. Отправьте окно на экране 6 или выполните <span className="mono">make demo</span>.
          </div>
        )}
      </div>
    </div>
  );
}
