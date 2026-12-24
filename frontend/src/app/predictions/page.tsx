"use client";

import { useEffect, useState } from "react";
import { DataTable } from "@/components/DataTable";
import { CHART_COLORS, Plot, buildLayout } from "@/components/Plot";
import { fetchApi } from "@/lib/api";

interface PredictionsPayload {
  rows: Array<Record<string, unknown>>;
}

export default function PredictionsPage() {
  const [data, setData] = useState<PredictionsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchApi<PredictionsPayload>("/predictions?limit=10000")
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

  const traces = [
    {
      x: data.rows.map((r) => r.session_date),
      y: data.rows.map((r) => r.probability_up_market_only),
      name: "Market only",
      type: "scatter",
      mode: "lines",
      line: { color: CHART_COLORS[0], width: 2 },
    },
    {
      x: data.rows.map((r) => r.session_date),
      y: data.rows.map((r) => r.probability_up_market_news),
      name: "Market + news",
      type: "scatter",
      mode: "lines",
      line: { color: CHART_COLORS[1], width: 2 },
    },
  ];

  return (
    <section id="predictions">
      <h2>Prediction view</h2>
      <p className="muted">
        Probabilities are held-out model outputs, not forecasts for current or future sessions.
      </p>
      <div className="grid">
        <article className="card wide">
          <Plot
            id="pred-plot"
            data={traces}
            layout={buildLayout("Held-out probability of an up session", "Probability")}
          />
          <DataTable
            rows={data.rows}
            columns={[
              "session_date",
              "target",
              "probability_up_market_only",
              "probability_up_market_news",
              "correct_market_only",
              "correct_market_news",
            ]}
          />
        </article>
      </div>
    </section>
  );
}
