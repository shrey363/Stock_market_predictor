"use client";

import { useEffect, useState } from "react";
import { CHART_COLORS, Plot, buildLayout } from "@/components/Plot";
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
  comparison: { note: string };
}

export default function ModelsPage() {
  const [data, setData] = useState<ModelsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchApi<ModelsPayload>("/models")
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

  const m = data.movement_models;
  const summary: Array<[string, number]> = [
    ["Naive", m.naive_majority.balanced_accuracy],
    ["Market only", m.market_only.balanced_accuracy],
    ["Market + news", m.market_plus_news.balanced_accuracy],
  ];

  return (
    <section id="models">
      <h2>Model comparison</h2>
      <p className="muted">{data.comparison.note}</p>
      <div className="grid">
        <article className="card">
          <Plot
            id="model-bar"
            data={[
              {
                x: summary.map((x) => x[0]),
                y: summary.map((x) => x[1]),
                type: "bar",
                marker: { color: CHART_COLORS[0] },
                text: summary.map((x) => x[1].toFixed(3)),
                textposition: "outside",
              },
            ]}
            layout={buildLayout("Movement model balanced accuracy", "Balanced accuracy")}
          />
        </article>
        <article className="card">
          <h3>News classifier</h3>
          <p>
            Accuracy <strong>{pct(data.news_classifier.test.accuracy)}</strong> versus naive{" "}
            {pct(data.news_classifier.naive_accuracy)}.
          </p>
          <p>
            Balanced accuracy <strong>{pct(data.news_classifier.test.balanced_accuracy)}</strong>,
            macro F1 {data.news_classifier.test.macro_average.f1.toFixed(3)}, Cohen’s κ{" "}
            {data.news_classifier.test.cohen_kappa.toFixed(3)}.
          </p>
          <p className="muted">
            High raw accuracy is driven by the majority other_or_uncertain class.
          </p>
        </article>
      </div>
    </section>
  );
}
