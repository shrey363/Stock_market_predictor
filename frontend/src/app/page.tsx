"use client";

import { useEffect, useState } from "react";
import { LiveReplay, NewsRow, SimRow, TimelineRow } from "@/components/LiveReplay";
import { fetchApi, pct } from "@/lib/api";

interface LiveReplayPayload {
  instrument: string;
  comparison: { news_minus_market_only: number };
  mean_ppo_return: number;
  timeline: TimelineRow[];
  simulation: SimRow[];
  news: NewsRow[];
}

export default function HomePage() {
  const [data, setData] = useState<LiveReplayPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchApi<LiveReplayPayload>("/live-replay")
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

  return (
    <>
      <div className="status">
        <strong>Research result, not a trading signal. </strong>
        News improved held-out balanced accuracy by only{" "}
        {pct(data.comparison.news_minus_market_only)}. PPO averaged{" "}
        {pct(data.mean_ppo_return)} and varied materially by seed.
      </div>
      <LiveReplay
        timeline={data.timeline}
        newsRows={data.news}
        simRows={data.simulation}
        instrument={data.instrument}
      />
    </>
  );
}
