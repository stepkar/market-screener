import { useEffect, useRef } from "react";
import {
  ColorType,
  CrosshairMode,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type UTCTimestamp,
} from "lightweight-charts";
import type { CandlePoint } from "../types/data";

interface CandleChartProps {
  candles: CandlePoint[];
  /** Опциональное состояние по барам (-1 = SELL_HOLD, 0 = NEUTRAL, 1 = BUY_HOLD, null = не определено), отображается фоновой гистограммой */
  zoneStates?: (number | null)[];
  /** Опциональный второй ряд маркеров (например, переключения предсказаний) */
  predStates?: (number | null)[];
  height?: number;
  highlightEndIndex?: number;
}

export function CandleChart({
  candles,
  zoneStates,
  predStates,
  height = 330,
  highlightEndIndex,
}: CandleChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const zoneSeriesRef = useRef<ISeriesApi<"Histogram"> | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const chart = createChart(el, {
      height,
      width: el.clientWidth,
      layout: {
        background: { type: ColorType.Solid, color: "#0d1219" },
        textColor: "#8b949e",
        fontFamily: "'JetBrains Mono', monospace",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "rgba(38, 50, 66, 0.45)" },
        horzLines: { color: "rgba(38, 50, 66, 0.45)" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
      },
      rightPriceScale: {
        borderColor: "#263242",
      },
      timeScale: {
        borderColor: "#263242",
        timeVisible: true,
        secondsVisible: false,
      },
    });

    const zoneSeries = chart.addHistogramSeries({
      priceScaleId: "zones",
      priceFormat: { type: "volume" },
      lastValueVisible: false,
      priceLineVisible: false,
    });
    chart.priceScale("zones").applyOptions({
      scaleMargins: { top: 0, bottom: 0 },
      visible: false,
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#3fb950",
      downColor: "#f85149",
      wickUpColor: "#3fb950",
      wickDownColor: "#f85149",
      borderVisible: false,
    });

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    zoneSeriesRef.current = zoneSeries;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          chart.applyOptions({ width: entry.contentRect.width });
        }
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      zoneSeriesRef.current = null;
    };
  }, [height]);

  useEffect(() => {
    const cs = candleSeriesRef.current;
    const zs = zoneSeriesRef.current;
    const chart = chartRef.current;
    if (!cs || !zs || !chart || candles.length === 0) return;

    cs.setData(
      candles.map((c) => ({
        time: c.time as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    );

    if (zoneStates && zoneStates.length === candles.length) {
      zs.setData(
        candles.map((c, idx) => {
          const st = zoneStates[idx];
          let color = "rgba(0,0,0,0)";
          if (st === 1) color = "rgba(63, 185, 80, 0.19)";
          else if (st === -1) color = "rgba(248, 81, 73, 0.19)";
          else if (st === 0) color = "rgba(110, 118, 129, 0.05)";
          return {
            time: c.time as UTCTimestamp,
            value: 1,
            color,
          };
        })
      );
    } else {
      zs.setData([]);
    }

    // Опциональные маркеры для переключений предсказаний или выбранного бара
    const markers: {
      time: UTCTimestamp;
      position: "aboveBar" | "belowBar";
      color: string;
      shape: "arrowUp" | "arrowDown" | "circle";
      text: string;
    }[] = [];

    if (predStates && predStates.length === candles.length) {
      let prev: number | null = 0;
      for (let i = 0; i < predStates.length; i++) {
        const cur = predStates[i];
        if (cur !== null && cur !== prev && cur !== 0) {
          markers.push({
            time: candles[i].time as UTCTimestamp,
            position: cur === 1 ? "belowBar" : "aboveBar",
            color: cur === 1 ? "#3fb950" : "#f85149",
            shape: cur === 1 ? "arrowUp" : "arrowDown",
            text: cur === 1 ? "BUY" : "SELL",
          });
        }
        if (cur !== null) prev = cur;
      }
    }

    if (
      typeof highlightEndIndex === "number" &&
      highlightEndIndex >= 0 &&
      highlightEndIndex < candles.length
    ) {
      markers.push({
        time: candles[highlightEndIndex].time as UTCTimestamp,
        position: "aboveBar",
        color: "#58a6ff",
        shape: "circle",
        text: "END",
      });
    }

    cs.setMarkers(markers);
    chart.timeScale().fitContent();
  }, [candles, zoneStates, predStates, highlightEndIndex]);

  return (
    <div
      ref={containerRef}
      style={{
        width: "100%",
        height,
        borderRadius: "6px",
        overflow: "hidden",
        border: "1px solid #263242",
      }}
    />
  );
}
