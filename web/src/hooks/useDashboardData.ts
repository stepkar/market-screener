import { useEffect, useState } from "react";
import type {
  AuditData,
  FixturesData,
  LabelingData,
  MlData,
  OverviewData,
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
        if (!cancelled) {
          setData({
            overview: responses[0],
            audit: responses[1],
            labeling: responses[2],
            ml: responses[3],
            results: responses[4],
            testCandles: responses[5],
            fixtures: responses[6],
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
      /* offline */
    }

    if (next.apiOnline) {
      try {
        const r = await fetch("/api/ready", { signal: AbortSignal.timeout(2000) });
        const rj = await r.json();
        next.ready = r.ok && Boolean(rj.ready);
        next.readyReasons = Array.isArray(rj.reasons) ? rj.reasons : [];
      } catch {
        /* ignore */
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
        /* ignore */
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
      /* offline */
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
