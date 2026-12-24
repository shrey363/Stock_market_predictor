"use client";

import { useCallback, useEffect, useState } from "react";
import { LiveReplay, NewsRow, SimRow, TimelineRow } from "@/components/LiveReplay";
import { ErrorPanel, PageSkeleton } from "@/components/PageState";
import { fetchApi } from "@/lib/api";

interface LiveReplayPayload {
  instrument: string;
  timeline: TimelineRow[];
  simulation: SimRow[];
  news: NewsRow[];
}

export default function ReplayPage() {
  const [data, setData] = useState<LiveReplayPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    setData(null);
    fetchApi<LiveReplayPayload>("/live-replay")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (error) return <ErrorPanel message={error} onRetry={load} />;
  if (!data) return <PageSkeleton blocks={3} />;

  return (
    <LiveReplay
      timeline={data.timeline}
      newsRows={data.news}
      simRows={data.simulation}
      instrument={data.instrument}
    />
  );
}
