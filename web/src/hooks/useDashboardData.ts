import { useEffect, useState } from "react";
import type {
  AuditData,
  FixturesData,
  LabelingData,
  LiveBundle,
  LivePaper,
  LivePillKind,
  LiveRecentItem,
  LiveStatus,
  MlData,
  OverviewData,
  PaperData,
  ResultsData,
  ServiceStatus,
  TestCandlesData,
} from "../types/data";

export interface DashboardBundle {
  overview: OverviewData;
  audit: AuditData;
  labeling: LabelingData;
  ml: MlData;
  results: ResultsData;
  testCandles: TestCandlesData;
  fixtures: FixturesData;
  /** Загружается отдельно: отсутствие paper.json не должно ломать остальные экраны */
  paper: PaperData | null;
}

export function useDashboardData() {
  const [data, setData] = useState<DashboardBundle | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function loadAll() {
      try {
        const names = [
          "overview.json",
          "audit.json",
          "labeling.json",
          "ml.json",
          "results.json",
          "test_candles.json",
          "fixtures.json",
        ];
        const responses = await Promise.all(
          names.map(async (file) => {
            const res = await fetch(`/data/${file}`);
            if (!res.ok) {
              throw new Error(`Не удалось загрузить /data/${file} (${res.status})`);
            }
            return res.json();
          })
        );
        let paper: PaperData | null = null;
        try {
          const pr = await fetch("/data/paper.json");
          if (pr.ok) paper = (await pr.json()) as PaperData;
        } catch {
          paper = null;
        }
        if (!cancelled) {
          setData({
            overview: responses[0],
            audit: responses[1],
            labeling: responses[2],
            ml: responses[3],
            results: responses[4],
            testCandles: responses[5],
            fixtures: responses[6],
            paper,
          });
        }
      } catch (e) {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : String(e));
        }
      }
    }
    loadAll();
    return () => {
      cancelled = true;
    };
  }, []);

  return { data, error };
}

export function useServiceStatus(pollMs = 10000) {
  const [status, setStatus] = useState<ServiceStatus>({
    apiOnline: false,
    ready: false,
    readyReasons: [],
    apiVersion: null,
    activeModel: null,
    schemaHash: null,
    rxOnline: false,
    rxCount: null,
    rxDuplicates: null,
    checkedAt: null,
  });

  const refresh = async () => {
    const next: ServiceStatus = {
      apiOnline: false,
      ready: false,
      readyReasons: [],
      apiVersion: null,
      activeModel: null,
      schemaHash: null,
      rxOnline: false,
      rxCount: null,
      rxDuplicates: null,
      checkedAt: new Date().toLocaleTimeString("ru-RU"),
    };

    try {
      const h = await fetch("/api/health", { signal: AbortSignal.timeout(2000) });
      if (h.ok) {
        const hj = await h.json();
        next.apiOnline = true;
        next.apiVersion = hj.version ?? null;
      }
    } catch {
      /* сервис недоступен */
    }

    if (next.apiOnline) {
      try {
        const r = await fetch("/api/ready", { signal: AbortSignal.timeout(2000) });
        const rj = await r.json();
        next.ready = r.ok && Boolean(rj.ready);
        next.readyReasons = Array.isArray(rj.reasons) ? rj.reasons : [];
      } catch {
        /* игнорируем */
      }
      try {
        const m = await fetch("/api/v1/models", { signal: AbortSignal.timeout(2000) });
        if (m.ok) {
          const mj = await m.json();
          const first = Array.isArray(mj) ? mj[0] : mj?.models?.[0];
          if (first) {
            next.activeModel = first.version ?? null;
            next.schemaHash = first.feature_schema_hash ?? null;
          }
        }
      } catch {
        /* игнорируем */
      }
    }

    try {
      const rx = await fetch("/rx/received", { signal: AbortSignal.timeout(2000) });
      if (rx.ok) {
        const rxj = await rx.json();
        next.rxOnline = true;
        next.rxCount = typeof rxj.count === "number" ? rxj.count : null;
        next.rxDuplicates = typeof rxj.duplicates === "number" ? rxj.duplicates : null;
      }
    } catch {
      /* сервис недоступен */
    }

    setStatus(next);
  };

  useEffect(() => {
    refresh();
    const id = window.setInterval(refresh, pollMs);
    return () => window.clearInterval(id);
  }, [pollMs]);

  return { status, refresh };
}

/**
 * Интервал опроса воркера клиентского API (по умолчанию MS_SOURCE_POLL_S = 30 с).
 * Ограничение: /live/status не отдаёт настроенный интервал, поэтому индикатор исходит из значения по умолчанию;
 * при запуске воркера с другим MS_SOURCE_POLL_S статус ok/warn может отображаться неточно.
 */
export const LIVE_POLL_S = 30;

const EMPTY_LIVE: LiveBundle = {
  reachable: false,
  status: null,
  recent: [],
  paper: null,
  loaded: false,
  checkedAt: null,
};

export function useLiveBundle(pollMs = 5000) {
  const [live, setLive] = useState<LiveBundle>(EMPTY_LIVE);

  useEffect(() => {
    let cancelled = false;
    async function getJson<T>(path: string): Promise<T | null> {
      try {
        const res = await fetch(path, { signal: AbortSignal.timeout(3000) });
        return res.ok ? ((await res.json()) as T) : null;
      } catch {
        return null;
      }
    }
    async function refresh() {
      const [status, recent, paper] = await Promise.all([
        getJson<LiveStatus>("/live/status"),
        getJson<LiveRecentItem[]>("/live/recent?limit=500"),
        getJson<LivePaper>("/live/paper"),
      ]);
      if (cancelled) return;
      setLive({
        reachable: status !== null,
        status,
        recent: Array.isArray(recent) ? recent : [],
        paper,
        loaded: true,
        checkedAt: new Date().toLocaleTimeString("ru-RU"),
      });
    }
    refresh();
    const id = window.setInterval(refresh, pollMs);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [pollMs]);

  return live;
}

/** Статус индикатора «Live API»: off/err/warn/ok, `mock` никогда не показывается как реальные данные. */
export function livePill(live: LiveBundle): { kind: LivePillKind; text: string } {
  const st = live.status;
  if (!live.loaded) return { kind: "off", text: "загрузка" };
  if (!live.reachable || st === null) return { kind: "err", text: "воркер выключен" };
  if (st.source === "mock") return { kind: "mock", text: "MOCK" };
  const poll = st.poll;
  if (poll === null) return { kind: "warn", text: "нет данных опроса" };
  if (poll.auth_ok === false) return { kind: "err", text: "авторизация отклонена" };
  const last = poll.last_poll_ts_ms;
  const status = poll.last_http_status;
  const fresh = last !== null && st.now_ms - last < 2 * LIVE_POLL_S * 1000;
  if (fresh && status !== null && status >= 200 && status < 300) return { kind: "ok", text: "OK" };
  if (status === null) return { kind: "warn", text: "опрос не удался" };
  if (status >= 200 && status < 300) return { kind: "warn", text: "опрос устарел" };
  return { kind: "warn", text: `HTTP ${status}` };
}
