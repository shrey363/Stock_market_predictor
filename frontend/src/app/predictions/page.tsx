"use client";

import { useCallback, useEffect, useState } from "react";
import { Check, List, Target, X } from "lucide-react";
import { ErrorPanel, PageSkeleton } from "@/components/PageState";
import { Plot, buildLayout, useThemeColors } from "@/components/Plot";
import { fetchApi, pct } from "@/lib/api";
import { formatDate } from "@/lib/labels";

interface PredictionRow {
  session_date: string;
  target: number;
  probability_up_market_only: number;
  probability_up_market_news: number;
  correct_market_only: number;
  correct_market_news: number;
}

interface PredictionsPayload {
  rows: PredictionRow[];
}

export default function PredictionsPage() {
  const palette = useThemeColors();
  const [data, setData] = useState<PredictionsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    setData(null);
    fetchApi<PredictionsPayload>("/predictions?limit=10000")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (error) return <ErrorPanel message={error} onRetry={load} />;
  if (!data) return <PageSkeleton blocks={2} />;

  const dates = data.rows.map((r) => r.session_date);

  return (
    <div className="stack">
      <header className="page-header">
        <h2 className="icon-inline">
          <Target size={20} strokeWidth={1.75} aria-hidden="true" />
          Held-out predictions
        </h2>
        <p>
          How confident were the market-only and news-aware models across the 182 unseen test
          sessions?
        </p>
      </header>

      <section className="panel">
        <div className="panel-head">
          <h2>Chance of an up day</h2>
          <span className="label">Dashed line marks 50%</span>
        </div>
        <Plot
          id="pred-prob"
          ariaLabel="Predicted probability of an up session"
          data={[
            {
              x: dates,
              y: data.rows.map((r) => r.probability_up_market_only * 100),
              name: "Chance of up day (market only)",
              type: "scatter",
              mode: "lines",
              line: { color: palette.secondary, width: 1.8, dash: "dot" },
            },
            {
              x: dates,
              y: data.rows.map((r) => r.probability_up_market_news * 100),
              name: "Chance of up day (with news)",
              type: "scatter",
              mode: "lines",
              line: { color: palette.accent, width: 2 },
            },
          ]}
          layout={buildLayout("Percent", {
            height: 300,
            xaxis: { type: "category", nticks: 10 },
            yaxis: { range: [20, 80] },
            shapes: [
              {
                type: "line",
                xref: "paper",
                x0: 0,
                x1: 1,
                y0: 50,
                y1: 50,
                line: { color: palette.ink, width: 1, dash: "dash" },
              },
            ],
          })}
        />

        <div className="divider-top">
          <h3>Hits and misses (with news)</h3>
          <Plot
            id="pred-strip"
            ariaLabel="Daily hit and miss strip"
            data={[
              {
                x: dates,
                y: data.rows.map((r) => (r.correct_market_news === 1 ? 1 : -1)),
                type: "bar",
                name: "Outcome",
                marker: {
                  color: data.rows.map((r) =>
                    r.correct_market_news === 1 ? palette.up : palette.down
                  ),
                },
                hovertemplate: "%{x}<extra></extra>",
              },
            ]}
            layout={buildLayout("Result", {
              height: 140,
              margin: { l: 54, r: 16, t: 8, b: 32 },
              xaxis: { type: "category", nticks: 10 },
              yaxis: { tickvals: [-1, 1], ticktext: ["Wrong", "Right"], range: [-1.2, 1.2] },
            })}
          />
        </div>
      </section>

      <section className="panel">
        <div className="panel-head">
          <h2 className="icon-inline">
            <List size={18} strokeWidth={1.75} aria-hidden="true" />
            Session log
          </h2>
          <span className="label">All {data.rows.length} unseen sessions</span>
        </div>
        <div className="table-wrap" style={{ maxHeight: 420 }}>
          <table>
            <thead>
              <tr>
                <th>Date</th>
                <th>Actual day</th>
                <th className="num">Chance of up day (market only)</th>
                <th className="num">Chance of up day (with news)</th>
                <th>With news</th>
              </tr>
            </thead>
            <tbody>
              {data.rows.map((r) => (
                <tr key={r.session_date}>
                  <td>{formatDate(r.session_date)}</td>
                  <td>{r.target === 1 ? "Up" : "Down"}</td>
                  <td className="num">{pct(r.probability_up_market_only)}</td>
                  <td className="num">{pct(r.probability_up_market_news)}</td>
                  <td>
                    <span className="icon-inline">
                      {r.correct_market_news === 1 ? (
                        <>
                          Right <Check size={14} strokeWidth={2} aria-hidden="true" />
                        </>
                      ) : (
                        <>
                          Wrong <X size={14} strokeWidth={2} aria-hidden="true" />
                        </>
                      )}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
