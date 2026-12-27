"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { Activity, BarChart2, CandlestickChart } from "lucide-react";
import { ErrorPanel, PageSkeleton } from "@/components/PageState";
import { Plot, buildLayout, useThemeColors } from "@/components/Plot";
import { fetchApi, fmtPx, fmtVol, pct } from "@/lib/api";
import { formatDate } from "@/lib/labels";

interface MarketRow {
  session_date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  return_20d: number | null;
  rsi_14: number | null;
}

interface MarketPayload {
  instrument: string;
  source: string;
  rows: MarketRow[];
}

const RANGES = [
  { label: "1M", days: 22 },
  { label: "6M", days: 126 },
  { label: "1Y", days: 252 },
  { label: "All", days: 0 },
];

export default function MarketPage() {
  const palette = useThemeColors();
  const [data, setData] = useState<MarketPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [rangeDays, setRangeDays] = useState(126);

  const load = useCallback(() => {
    setError(null);
    setData(null);
    fetchApi<MarketPayload>("/market?limit=10000")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const rows = useMemo(() => {
    if (!data) return [];
    return rangeDays === 0 ? data.rows : data.rows.slice(-rangeDays);
  }, [data, rangeDays]);

  if (error) return <ErrorPanel message={error} onRetry={load} />;
  if (!data) return <PageSkeleton blocks={4} />;

  const dates = rows.map((r) => r.session_date);

  return (
    <div className="stack">
      <header className="page-header">
        <h2 className="icon-inline">
          <CandlestickChart size={20} strokeWidth={1.75} aria-hidden="true" />
          Market history ({data.instrument})
        </h2>
        <p>How did {data.instrument} price, volume, and momentum move over the study window?</p>
      </header>

      <div className="controls">
        {RANGES.map((r) => (
          <button
            key={r.label}
            type="button"
            className={`chip ${rangeDays === r.days ? "active" : ""}`}
            onClick={() => setRangeDays(r.days)}
          >
            {r.label}
          </button>
        ))}
        <span className="label">
          {formatDate(rows[0]?.session_date)} to {formatDate(rows[rows.length - 1]?.session_date)} (
          {rows.length} sessions)
        </span>
      </div>

      <section className="panel">
        <div className="panel-head">
          <h2>Price</h2>
          <span className="label">Daily OHLC candlesticks</span>
        </div>
        <Plot
          id="mkt-price"
          ariaLabel="Market OHLC price"
          data={[
            {
              x: dates,
              open: rows.map((r) => r.open),
              high: rows.map((r) => r.high),
              low: rows.map((r) => r.low),
              close: rows.map((r) => r.close),
              type: "candlestick",
              name: data.instrument,
              increasing: { line: { color: palette.up, width: 1 }, fillcolor: palette.up },
              decreasing: { line: { color: palette.down, width: 1 }, fillcolor: palette.down },
            },
          ]}
          layout={buildLayout("USD", {
            height: 300,
            xaxis: { type: "category", nticks: 10 },
          })}
        />
      </section>

      <section className="panel">
        <div className="panel-head">
          <h2 className="icon-inline">
            <BarChart2 size={18} strokeWidth={1.75} aria-hidden="true" />
            Volume
          </h2>
          <span className="label">Shares traded per session</span>
        </div>
        <Plot
          id="mkt-vol"
          ariaLabel="Trading volume"
          data={[
            {
              x: dates,
              y: rows.map((r) => r.volume),
              type: "bar",
              name: "Volume",
              marker: {
                color: rows.map((r) => (r.close >= r.open ? palette.up : palette.down)),
              },
            },
          ]}
          layout={buildLayout("Shares", {
            height: 200,
            xaxis: { type: "category", nticks: 10 },
          })}
        />
      </section>

      <section className="panel">
        <div className="panel-head">
          <h2>20-day return</h2>
          <span className="label">Pre-open trailing return</span>
        </div>
        <Plot
          id="mkt-ret"
          ariaLabel="20-day return"
          data={[
            {
              x: dates,
              y: rows.map((r) => (r.return_20d !== null ? r.return_20d * 100 : null)),
              type: "scatter",
              mode: "lines",
              name: "20-day return (%)",
              line: { color: palette.accent, width: 1.8 },
            },
          ]}
          layout={buildLayout("Percent", {
            height: 200,
            xaxis: { type: "category", nticks: 10 },
            shapes: [
              {
                type: "line",
                xref: "paper",
                x0: 0,
                x1: 1,
                y0: 0,
                y1: 0,
                line: { color: palette.secondary, width: 1, dash: "dash" },
              },
            ],
          })}
        />
      </section>

      <section className="panel">
        <div className="panel-head">
          <h2 className="icon-inline">
            <Activity size={18} strokeWidth={1.75} aria-hidden="true" />
            Relative strength index (14-day)
          </h2>
          <span className="label">Dashed lines mark 30 and 70</span>
        </div>
        <Plot
          id="mkt-rsi"
          ariaLabel="14-day RSI"
          data={[
            {
              x: dates,
              y: rows.map((r) => r.rsi_14),
              type: "scatter",
              mode: "lines",
              name: "RSI (14)",
              line: { color: palette.accent, width: 1.8 },
            },
          ]}
          layout={buildLayout("RSI", {
            height: 200,
            xaxis: { type: "category", nticks: 10 },
            yaxis: { range: [0, 100] },
            shapes: [
              {
                type: "line",
                xref: "paper",
                x0: 0,
                x1: 1,
                y0: 30,
                y1: 30,
                line: { color: palette.up, width: 1, dash: "dash" },
              },
              {
                type: "line",
                xref: "paper",
                x0: 0,
                x1: 1,
                y0: 70,
                y1: 70,
                line: { color: palette.down, width: 1, dash: "dash" },
              },
            ],
          })}
        />
      </section>

      <section className="panel">
        <div className="panel-head">
          <h2>Recent sessions</h2>
          <span className="label">Latest 20 rows in selected range</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Date</th>
                <th className="num">Open</th>
                <th className="num">High</th>
                <th className="num">Low</th>
                <th className="num">Close</th>
                <th className="num">Volume</th>
                <th className="num">20-day return</th>
              </tr>
            </thead>
            <tbody>
              {rows
                .slice(-20)
                .reverse()
                .map((r) => (
                  <tr key={r.session_date}>
                    <td>{formatDate(r.session_date)}</td>
                    <td className="num">{fmtPx(r.open)}</td>
                    <td className="num">{fmtPx(r.high)}</td>
                    <td className="num">{fmtPx(r.low)}</td>
                    <td className="num">{fmtPx(r.close)}</td>
                    <td className="num">{fmtVol(r.volume)}</td>
                    <td className="num">{pct(r.return_20d)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
