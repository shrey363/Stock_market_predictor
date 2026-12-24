"use client";

import { useEffect, useState } from "react";
import { DataTable } from "@/components/DataTable";
import { CHART_COLORS, Plot, buildLayout } from "@/components/Plot";
import { fetchApi } from "@/lib/api";

interface MarketRow {
  session_date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  sma_10: number | null;
  sma_50: number | null;
  return_20d: number | null;
  rsi_14: number | null;
  [key: string]: unknown;
}

interface MarketPayload {
  instrument: string;
  source: string;
  rows: MarketRow[];
}

export default function MarketPage() {
  const [data, setData] = useState<MarketPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchApi<MarketPayload>("/market?limit=10000")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="error">
        <h2>Page unavailable</h2>
        <p>{error}</p>
      </div>
    );
  }
  if (!data) return <p>Loading…</p>;

  const marketRows = data.rows.filter((r) => r.return_20d !== null);
  const priceTrace = {
    x: data.rows.map((r) => r.session_date),
    open: data.rows.map((r) => r.open),
    high: data.rows.map((r) => r.high),
    low: data.rows.map((r) => r.low),
    close: data.rows.map((r) => r.close),
    name: `${data.instrument} OHLC`,
    type: "candlestick",
    increasing: { line: { color: "#26a69a", width: 1 } },
    decreasing: { line: { color: "#ef5350", width: 1 } },
  };
  const sma10 = {
    x: data.rows.map((r) => r.session_date),
    y: data.rows.map((r) => r.sma_10),
    name: "SMA 10",
    type: "scatter",
    mode: "lines",
    line: { color: "#ffa726", width: 1.2 },
  };
  const sma50 = {
    x: data.rows.map((r) => r.session_date),
    y: data.rows.map((r) => r.sma_50),
    name: "SMA 50",
    type: "scatter",
    mode: "lines",
    line: { color: "#29b6f6", width: 1.2 },
  };
  const vol = {
    x: data.rows.map((r) => r.session_date),
    y: data.rows.map((r) => r.volume),
    name: "Volume",
    type: "bar",
    yaxis: "y2",
    marker: {
      color: data.rows.map((r) =>
        r.close >= r.open ? "rgba(38,166,154,.5)" : "rgba(239,83,80,.5)"
      ),
    },
  };

  return (
    <section id="market">
      <h2>Market overview</h2>
      <p className="muted">
        {data.instrument} · {data.source}
      </p>
      <div className="grid">
        <article className="card wide">
          <Plot
            id="mkt-candle"
            data={[priceTrace, sma10, sma50, vol]}
            layout={buildLayout(
              `${data.instrument} OHLC candlesticks, moving averages & volume`,
              "USD",
              {
                height: 440,
                xaxis: { type: "category", nticks: 12 },
                yaxis: { domain: [0.25, 1] },
                yaxis2: { title: "Vol", domain: [0, 0.19], showgrid: false },
                legendY: -0.16,
              }
            )}
          />
          <DataTable
            rows={data.rows}
            columns={["session_date", "open", "high", "low", "close", "volume"]}
          />
        </article>

        <article className="card">
          <Plot
            id="mkt-ret"
            data={[
              {
                x: marketRows.map((r) => r.session_date),
                y: marketRows.map((r) => r.return_20d),
                type: "scatter",
                mode: "lines",
                line: { color: CHART_COLORS[2], width: 2 },
                name: "20-session return",
              },
            ]}
            layout={buildLayout("Pre-cutoff 20-session return", "Simple return")}
          />
        </article>

        <article className="card">
          <Plot
            id="mkt-rsi"
            data={[
              {
                x: marketRows.map((r) => r.session_date),
                y: marketRows.map((r) => r.rsi_14),
                type: "scatter",
                mode: "lines",
                line: { color: CHART_COLORS[3], width: 2 },
                name: "RSI 14",
              },
            ]}
            layout={buildLayout("Pre-cutoff RSI (14)", "RSI")}
          />
        </article>
      </div>
    </section>
  );
}
