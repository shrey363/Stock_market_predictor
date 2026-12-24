"use client";

import { Fragment, useCallback, useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Newspaper, Search, Tag } from "lucide-react";
import { ErrorPanel, PageSkeleton } from "@/components/PageState";
import { fetchApi } from "@/lib/api";
import { categoryLabel, formatDate, sentimentLabel } from "@/lib/labels";

interface NewsRow {
  article_id: string;
  published_at: string;
  headline: string;
  event_category: string;
  sentiment_label: string;
  sentiment_score: number;
  matched_keywords: string;
  source: string;
}

interface NewsPayload {
  category_distribution: Record<string, { count: number }>;
  rows: NewsRow[];
}

const PAGE_SIZE = 25;

export default function NewsPage() {
  const [data, setData] = useState<NewsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [category, setCategory] = useState("all");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const [expanded, setExpanded] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    setData(null);
    fetchApi<NewsPayload>("/news?limit=10000")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const filtered = useMemo(() => {
    if (!data) return [];
    const q = query.trim().toLowerCase();
    return data.rows.filter((r) => {
      if (category !== "all" && r.event_category !== category) return false;
      if (q && !r.headline.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [data, category, query]);

  if (error) return <ErrorPanel message={error} onRetry={load} />;
  if (!data) return <PageSkeleton blocks={2} />;

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const slice = filtered.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);

  return (
    <div className="stack">
      <header className="page-header">
        <h2 className="icon-inline">
          <Newspaper size={20} strokeWidth={1.75} aria-hidden="true" />
          News archive
        </h2>
        <p>
          How did the rule classifier label the 5,930 political headlines? Click any row to
          inspect matched keywords.
        </p>
      </header>

      <section className="panel">
        <div className="controls">
          <span className="icon-inline">
            <Search size={15} strokeWidth={1.75} aria-hidden="true" />
            <input
              type="search"
              className="input"
              placeholder="Search headlines…"
              aria-label="Search headlines"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setPage(1);
              }}
            />
          </span>
          <button
            type="button"
            className={`chip ${category === "all" ? "active" : ""}`}
            onClick={() => {
              setCategory("all");
              setPage(1);
            }}
          >
            All ({data.rows.length.toLocaleString()})
          </button>
          {Object.entries(data.category_distribution).map(([cat, info]) => (
            <button
              key={cat}
              type="button"
              className={`chip ${category === cat ? "active" : ""}`}
              onClick={() => {
                setCategory(cat);
                setPage(1);
              }}
            >
              {categoryLabel(cat)} ({info.count.toLocaleString()})
            </button>
          ))}
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Date</th>
                <th>Headline</th>
                <th>Category</th>
                <th>Sentiment</th>
              </tr>
            </thead>
            <tbody>
              {slice.map((row) => {
                const isOpen = expanded === row.article_id;
                const sent = sentimentLabel(row.sentiment_label);
                const tone =
                  sent === "Positive" ? "up" : sent === "Negative" ? "down" : "";
                return (
                  <Fragment key={row.article_id}>
                    <tr
                      onClick={() => setExpanded(isOpen ? null : row.article_id)}
                      style={{ cursor: "pointer" }}
                    >
                      <td style={{ whiteSpace: "nowrap" }}>
                        {formatDate(row.published_at)}
                      </td>
                      <td>
                        <span className="icon-inline">
                          {isOpen ? (
                            <ChevronUp size={14} strokeWidth={1.75} aria-hidden="true" />
                          ) : (
                            <ChevronDown size={14} strokeWidth={1.75} aria-hidden="true" />
                          )}
                          {row.headline}
                        </span>
                      </td>
                      <td>
                        <span className="tag">{categoryLabel(row.event_category)}</span>
                      </td>
                      <td>
                        <span className={`tag ${tone}`}>{sent}</span>
                      </td>
                    </tr>
                    {isOpen && (
                      <tr>
                        <td colSpan={4} className="label">
                          <span className="icon-inline">
                            <Tag size={13} strokeWidth={1.75} aria-hidden="true" />
                            Matched keywords: {row.matched_keywords || "None"} · Source:{" "}
                            {row.source}
                          </span>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="controls" style={{ marginTop: 16, marginBottom: 0 }}>
          <button
            type="button"
            className="btn icon-inline"
            disabled={safePage <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
          >
            <ChevronLeft size={14} strokeWidth={2} aria-hidden="true" />
            Previous
          </button>
          <span className="label">
            Page {safePage} of {totalPages} ({filtered.length.toLocaleString()} articles)
          </span>
          <button
            type="button"
            className="btn icon-inline"
            disabled={safePage >= totalPages}
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
          >
            Next
            <ChevronRight size={14} strokeWidth={2} aria-hidden="true" />
          </button>
        </div>
      </section>
    </div>
  );
}
