"use client";

import { useEffect, useState } from "react";
import { fetchApi } from "@/lib/api";

interface MethodologyPayload {
  disclaimer: string;
  prediction_cutoff: { news_rule: string };
  evaluation_period: { first_session: string; last_session: string };
  limitations: { models: string[]; reinforcement_learning: string[] };
}

export default function MethodologyPage() {
  const [data, setData] = useState<MethodologyPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchApi<MethodologyPayload>("/methodology")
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

  const caveats = [
    ...data.limitations.models,
    ...data.limitations.reinforcement_learning,
  ].slice(0, 8);

  return (
    <section id="methodology">
      <h2>Methodology &amp; limitations</h2>
      <div className="grid">
        <article className="card">
          <h3>Evaluation contract</h3>
          <ul>
            <li>Prediction cutoff: {data.prediction_cutoff.news_rule}</li>
            <li>
              Test period: {data.evaluation_period.first_session} to{" "}
              {data.evaluation_period.last_session}
            </li>
            <li>RL selection uses train/validation only; test is evaluated once per seed.</li>
            <li>Trading actions fill at the session open and mark at the close.</li>
          </ul>
        </article>
        <article className="card">
          <h3>Important caveats</h3>
          <ul>
            {caveats.map((c, i) => (
              <li key={i}>{c}</li>
            ))}
          </ul>
        </article>
        <article className="card wide">
          <strong>{data.disclaimer}</strong>
          <p className="muted">Simulated research only — not a trading signal or financial advice.</p>
        </article>
      </div>
    </section>
  );
}
