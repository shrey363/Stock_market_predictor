"use client";

import { useCallback, useEffect, useState } from "react";
import { GitCompare, Table2 } from "lucide-react";
import { ErrorPanel, PageSkeleton } from "@/components/PageState";
import { Plot, buildLayout, useThemeColors } from "@/components/Plot";
import { fetchApi, pct } from "@/lib/api";

interface ModelsPayload {
  news_classifier: {
    naive_accuracy: number;
    test: {
      accuracy: number;
      balanced_accuracy: number;
      cohen_kappa: number;
      macro_average: { f1: number };
    };
  };
  movement_models: {
    naive_majority: { balanced_accuracy: number };
    market_only: { balanced_accuracy: number };
    market_plus_news: { balanced_accuracy: number };
  };
}

export default function ModelsPage() {
  const palette = useThemeColors();
  const [data, setData] = useState<ModelsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    setData(null);
    fetchApi<ModelsPayload>("/models")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (error) return <ErrorPanel message={error} onRetry={load} />;
  if (!data) return <PageSkeleton blocks={2} />;

  const m = data.movement_models;
  const rows = [
    { name: "Naive baseline", val: m.naive_majority.balanced_accuracy },
    { name: "Market only", val: m.market_only.balanced_accuracy },
    { name: "Market + news", val: m.market_plus_news.balanced_accuracy },
  ];

  return (
    <div className="stack">
      <header className="page-header">
        <h2 className="icon-inline">
          <GitCompare size={20} strokeWidth={1.75} aria-hidden="true" />
          Model comparison
        </h2>
        <p>
          <strong>Adding news made no distinguishable difference</strong> — balanced accuracy
          moved from {m.market_only.balanced_accuracy.toFixed(3)} to{" "}
          {m.market_plus_news.balanced_accuracy.toFixed(3)} on 182 unseen sessions.
        </p>
      </header>

      <section className="panel">
        <div className="panel-head">
          <h2>Next-day movement balanced accuracy</h2>
          <span className="label">0.50 marks random chance</span>
        </div>
        <Plot
          id="model-dots"
          ariaLabel="Balanced accuracy dot plot"
          data={[
            {
              x: rows.map((r) => r.val),
              y: rows.map((r) => r.name),
              type: "scatter",
              mode: "markers+text",
              text: rows.map((r) => r.val.toFixed(3)),
              textposition: "top center",
              marker: { size: 12, color: palette.accent },
              name: "Balanced accuracy",
            },
          ]}
          layout={buildLayout("", {
            height: 240,
            margin: { l: 120, r: 24, t: 16, b: 44 },
            xaxis: { title: "Balanced accuracy", range: [0.45, 0.56] },
            yaxis: { title: "" },
            shapes: [
              {
                type: "line",
                yref: "paper",
                y0: 0,
                y1: 1,
                x0: 0.5,
                x1: 0.5,
                line: { color: palette.secondary, width: 1.5, dash: "dash" },
              },
            ],
          })}
        />
      </section>

      <section className="panel">
        <div className="panel-head">
          <h2 className="icon-inline">
            <Table2 size={18} strokeWidth={1.75} aria-hidden="true" />
            News classifier vs. naive baseline
          </h2>
          <span className="label">Evaluated on 200 human-labelled headlines</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">Accuracy</th>
                <th className="num">Balanced accuracy</th>
                <th className="num">Macro F1</th>
                <th className="num">Cohen’s κ</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Naive majority</td>
                <td className="num">{pct(data.news_classifier.naive_accuracy)}</td>
                <td className="num">50.00%</td>
                <td className="num">—</td>
                <td className="num">0.000</td>
              </tr>
              <tr>
                <td>Rule classifier</td>
                <td className="num">{pct(data.news_classifier.test.accuracy)}</td>
                <td className="num">{pct(data.news_classifier.test.balanced_accuracy)}</td>
                <td className="num">{data.news_classifier.test.macro_average.f1.toFixed(3)}</td>
                <td className="num">{data.news_classifier.test.cohen_kappa.toFixed(3)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
