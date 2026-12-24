"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, BookOpen, ShieldCheck } from "lucide-react";
import { ErrorPanel, PageSkeleton } from "@/components/PageState";
import { fetchApi } from "@/lib/api";
import { formatDate } from "@/lib/labels";

interface MethodologyPayload {
  disclaimer: string;
  prediction_cutoff: { news_rule: string };
  evaluation_period: { first_session: string; last_session: string };
  limitations: { models: string[]; reinforcement_learning: string[] };
}

export default function MethodologyPage() {
  const [data, setData] = useState<MethodologyPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    setData(null);
    fetchApi<MethodologyPayload>("/methodology")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (error) return <ErrorPanel message={error} onRetry={load} />;
  if (!data) return <PageSkeleton blocks={2} />;

  return (
    <div className="stack prose">
      <header className="page-header">
        <h2 className="icon-inline">
          <BookOpen size={20} strokeWidth={1.75} aria-hidden="true" />
          Methodology &amp; caveats
        </h2>
        <p>How are splits, cutoffs, and simulated trades kept honest?</p>
      </header>

      <section className="panel">
        <h2 className="icon-inline">
          <ShieldCheck size={18} strokeWidth={1.75} aria-hidden="true" />
          Evaluation contract
        </h2>
        <ul>
          <li>Prediction cutoff: {data.prediction_cutoff.news_rule}</li>
          <li>
            Unseen test period: {formatDate(data.evaluation_period.first_session)} to{" "}
            {formatDate(data.evaluation_period.last_session)}
          </li>
          <li>Agent hyperparameters were chosen on validation only; test ran once per seed.</li>
          <li>Simulated trades fill at the session open and mark at the close with 10 bps cost.</li>
        </ul>
      </section>

      <section className="panel">
        <h2 className="icon-inline">
          <AlertTriangle size={18} strokeWidth={1.75} aria-hidden="true" />
          Caveats: Models
        </h2>
        <ul>
          {data.limitations.models.map((item, idx) => (
            <li key={idx}>{item}</li>
          ))}
        </ul>

        <div className="divider-top">
          <h2>Caveats: Trading agent</h2>
          <ul>
            {data.limitations.reinforcement_learning.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </div>
      </section>

      <section className="panel">
        <strong>{data.disclaimer}</strong>
        <p className="label" style={{ marginTop: 8, marginBottom: 0 }}>
          Simulated research only — not a trading signal or financial advice.
        </p>
      </section>
    </div>
  );
}
