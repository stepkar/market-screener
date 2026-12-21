import { useMemo, useState } from "react";
import { Layers, Sliders } from "lucide-react";
import { CandleChart } from "../components/CandleChart";
import type { LabelingData } from "../types/data";

interface Props {
  data: LabelingData;
}

const HORIZONS = [5, 10, 15];
const KS = [0.3, 0.5, 0.8];
const RHOS = [0.6, 0.7];
const MINS = [2, 3, 5];

export function LabelingScreen({ data }: Props) {
  const [horizon, setHorizon] = useState(data.selected.horizon);
  const [k, setK] = useState(data.selected.k);
  const [rho, setRho] = useState(data.selected.rho);
  const [minDur, setMinDur] = useState(data.selected.min_duration);
  const [openGroup, setOpenGroup] = useState<string>("rd");

  const key = `${horizon}_${k}_${rho}_${minDur}`;
  const gridPoint = useMemo(
    () =>
      data.grid.find(
        (g) =>
          g.horizon === horizon &&
          g.k === k &&
          g.rho === rho &&
          g.min_duration === minDur
      ) ?? data.grid[0],
    [data.grid, horizon, k, rho, minDur]
  );

  const labels = data.labels_by_key[key] ?? [];
  const sliceStats = useMemo(() => {
    let sell = 0;
    let neu = 0;
    let buy = 0;
    for (const v of labels) {
      if (v === -1) sell++;
      else if (v === 0) neu++;
      else if (v === 1) buy++;
    }
    const tot = Math.max(sell + neu + buy, 1);
    return {
      sellPct: ((sell / tot) * 100).toFixed(1),
      neuPct: ((neu / tot) * 100).toFixed(1),
      buyPct: ((buy / tot) * 100).toFixed(1),
    };
  }, [labels]);

  const applyPreset = (p: { horizon: number; k: number; rho: number; min_duration: number }) => {
    setHorizon(p.horizon);
    setK(p.k);
    setRho(p.rho);
    setMinDur(p.min_duration);
  };

  const isSelectedV2 =
    horizon === data.selected.horizon &&
    k === data.selected.k &&
    rho === data.selected.rho &&
    minDur === data.selected.min_duration;

  return (
    <div className="stack">
      <div className="screen-header">
        <div>
          <h1 className="screen-title">Разметка direction_state и 56 признаков</h1>
          <p className="screen-subtitle">
            Интерактивная сетка из {data.grid.length} наборов параметров разметчика на реальных минутных свечах{" "}
            <span className="mono">{data.symbol}</span> ({data.slice_label}).
          </p>
        </div>
        <div className="btn-row">
          <button
            className={`btn btn-sm ${isSelectedV2 ? "btn-primary" : ""}`}
            onClick={() => applyPreset(data.selected)}
          >
            Выбор v2 (15 / 0.5 / 0.6 / 3)
          </button>
          <button
            className="btn btn-sm"
            onClick={() => applyPreset(data.v1)}
          >
            Старт v1 (10 / 0.5 / 0.7 / 3)
          </button>
        </div>
      </div>

      {/* Параметры и интерактивный график */}
      <div className="grid grid-sidebar">
        <div className="card stack">
          <div className="card-title" style={{ marginBottom: 0 }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <Sliders size={14} className="text-accent" />
              Параметры разметчика
            </span>
            <span className={`badge ${gridPoint.passes ? "badge-buy" : "badge-sell"}`}>
              {gridPoint.passes ? "ПРОХОДИТ КРИТЕРИЙ" : "НЕ ПРОХОДИТ"}
            </span>
          </div>

          <div>
            <div className="stat-mini-label">Горизонт H (минут вперёд)</div>
            <div className="btn-row mt-sm">
              {HORIZONS.map((v) => (
                <button
                  key={v}
                  className={`btn btn-sm ${horizon === v ? "btn-active" : ""}`}
                  onClick={() => setHorizon(v)}
                >
                  H = {v}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="stat-mini-label">Порог движения k (в единицах σ·√H)</div>
            <div className="btn-row mt-sm">
              {KS.map((v) => (
                <button
                  key={v}
                  className={`btn btn-sm ${k === v ? "btn-active" : ""}`}
                  onClick={() => setK(v)}
                >
                  k = {v}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="stat-mini-label">Устойчивость ρ (доля баров по тренду)</div>
            <div className="btn-row mt-sm">
              {RHOS.map((v) => (
                <button
                  key={v}
                  className={`btn btn-sm ${rho === v ? "btn-active" : ""}`}
                  onClick={() => setRho(v)}
                >
                  ρ = {v}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="stat-mini-label">Мин. длительность серии m (минут)</div>
            <div className="btn-row mt-sm">
              {MINS.map((v) => (
                <button
                  key={v}
                  className={`btn btn-sm ${minDur === v ? "btn-active" : ""}`}
                  onClick={() => setMinDur(v)}
                >
                  m = {v}
                </button>
              ))}
            </div>
          </div>

          {/* Баланс классов на всём train из label-sensitivity.md */}
          <div className="stat-mini">
            <div className="stat-mini-label">Баланс классов на всём train (3.1M строк)</div>
            <div className="btn-row mt-sm" style={{ justifyContent: "space-between" }}>
              <span className="badge badge-sell">SELL {gridPoint.sell}%</span>
              <span className="badge badge-neutral">NEU {gridPoint.neutral}%</span>
              <span className="badge badge-buy">BUY {gridPoint.buy}%</span>
            </div>
            <div className="split-bar mt-sm" style={{ height: 14 }}>
              <div style={{ width: `${gridPoint.sell}%`, background: "#f85149" }} />
              <div style={{ width: `${gridPoint.neutral}%`, background: "#6e7681" }} />
              <div style={{ width: `${gridPoint.buy}%`, background: "#3fb950" }} />
            </div>
          </div>

          <div className="grid grid-2">
            <div className="stat-mini">
              <div className="stat-mini-label">Переключ. / 1000</div>
              <div className="stat-mini-val">{gridPoint.switches_per_1000}</div>
            </div>
            <div className="stat-mini">
              <div className="stat-mini-label">Мин. день / терциль</div>
              <div className="stat-mini-val">
                {gridPoint.day_min_side}% / {gridPoint.tercile_min_side}%
              </div>
            </div>
            <div className="stat-mini">
              <div className="stat-mini-label">Медиана серии B/S</div>
              <div className="stat-mini-val">
                {gridPoint.run_median_buy} / {gridPoint.run_median_sell}м
              </div>
            </div>
            <div className="stat-mini">
              <div className="stat-mini-label">Purge (H + m - 1)</div>
              <div className="stat-mini-val text-accent">{horizon + minDur - 1} бар.</div>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>
              Свечи {data.symbol} + зоны разметки (H={horizon}, k={k}, ρ={rho}, m={minDur})
            </span>
            <div className="btn-row" style={{ fontSize: 11 }}>
              <span className="badge badge-sell">SELL {sliceStats.sellPct}%</span>
              <span className="badge badge-neutral">NEU {sliceStats.neuPct}%</span>
              <span className="badge badge-buy">BUY {sliceStats.buyPct}%</span>
            </div>
          </div>
          <p className="card-desc">
            Фон свечей мгновенно пересчитывается при переключении параметров. При стартовом{" "}
            <span className="mono">v1 (10/0.5/0.7/3)</span> активных классов всего 11.4% / 12.1%; в{" "}
            <span className="mono">v2 (15/0.5/0.6/3)</span> — сбалансированные 16.1% SELL / 68.8% NEUTRAL / 15.1% BUY.
          </p>
          <CandleChart candles={data.candles} zoneStates={labels} height={340} />
          <div className="strip-row">
            <span className="strip-label">Зоны на срезе:</span>
            <div className="strip-track">
              {labels.map((v, idx) => (
                <div
                  key={idx}
                  className="strip-seg"
                  style={{
                    background:
                      v === 1 ? "#3fb950" : v === -1 ? "#f85149" : "rgba(110,118,129,0.28)",
                  }}
                />
              ))}
            </div>
          </div>
          <div className="banner banner-info mt-md">
            <span>
              Формула: <span className="mono">Δ = max(k·σ₆₀·√H, 5 bps)</span>; просадка против тренда не глубже{" "}
              <span className="mono">0.5·Δ</span>; серии короче <span className="mono">m</span> минут обнуляются в NEUTRAL. Метка становится известна только в{" "}
              <span className="mono">t + {data.label_available_offset_min} мин</span> → purge = {data.purge_bars} баров.
            </span>
          </div>
        </div>
      </div>

      {/* Преобразование 64x6 -> 56 признаков */}
      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Layers size={15} className="text-accent" />
            Преобразование окна {data.feature_schema.window_size}×6 → {data.feature_schema.n_features} признаков ({data.feature_schema.version})
          </span>
          <div className="btn-row">
            <span className="badge badge-warn">rd_lag = {data.feature_schema.rd_lag_bars} баров</span>
            <span className="badge">sha: {data.feature_schema.schema_hash.slice(0, 12)}…</span>
          </div>
        </div>
        <p className="card-desc">
          Один и тот же модуль <span className="mono">build_window_features</span> работает и в обучении, и в боевом FastAPI (train/serving parity гарантирована тестами). Безразмерные признаки не зависят от цены монеты — поэтому модель работает даже на 94 монетах вне universe.
        </p>

        <div className="btn-row mt-sm">
          {data.feature_schema.groups.map((g) => (
            <button
              key={g.group}
              className={`btn btn-sm ${openGroup === g.group ? "btn-active" : ""}`}
              onClick={() => setOpenGroup(g.group)}
            >
              {g.group} <span className="mono muted">({g.count})</span>
            </button>
          ))}
        </div>

        {data.feature_schema.groups
          .filter((g) => g.group === openGroup)
          .map((g) => (
            <div key={g.group} className="table-wrap mt-md">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Признак</th>
                    <th>Lookback</th>
                    <th>Описание</th>
                  </tr>
                </thead>
                <tbody>
                  {g.features.map((f) => (
                    <tr key={f.name}>
                      <td className="mono text-accent">{f.name}</td>
                      <td className="mono">{f.lookback}</td>
                      <td className="muted">{f.description}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
      </div>
    </div>
  );
}
