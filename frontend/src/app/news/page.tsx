"use client";

import { useEffect, useState } from "react";
import { DataTable } from "@/components/DataTable";
import { fetchApi } from "@/lib/api";

interface NewsPayload {
  category_distribution: Record<string, unknown>;
  rows: Array<Record<string, unknown>>;
}

export default function NewsPage() {
  const [data, setData] = useState<NewsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("all");

  useEffect(() => {
    fetchApi<NewsPayload>("/news?limit=10000")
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

  const shown =
    filter === "all"
      ? data.rows
      : data.rows.filter((r) => r.event_category === filter);

  return (
    <section id="news">
      <h2>News explorer</h2>
      <p className="muted">
        Machine-generated rule labels. Rare categories are weakly classified; inspect matched
        terms rather than treating labels as ground truth.
      </p>
      <div className="controls">
        <label>
          Event category
          <select value={filter} onChange={(e) => setFilter(e.target.value)}>
            <option value="all">All</option>
            {Object.keys(data.category_distribution).map((cat) => (
              <option key={cat} value={cat}>
                {cat}
              </option>
            ))}
          </select>
        </label>
      </div>
      <article className="card wide">
        <DataTable
          rows={shown.slice(0, 500)}
          columns={[
            "published_at",
            "headline",
            "event_category",
            "sentiment_label",
            "sentiment_score",
            "matched_keywords",
            "source",
          ]}
        />
      </article>
    </section>
  );
}
