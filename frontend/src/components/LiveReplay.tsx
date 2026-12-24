"use client";

import { useEffect, useMemo, useState } from "react";
import { CHART_COLORS, Plot, buildLayout } from "./Plot";
import { fmtPx, money, pct } from "@/lib/api";

export interface TimelineRow {
  session_date: string;
  decision_time_utc?: string;
  open: number | null;
  high: number | null;
  low: number | null;
  close: number | null;
  volume: number | null;
  sma_10: number | null;
  sma_50: number | null;
  next_session_return: number;
  target: number;
  probability_up_market_only: number;
  probability_up_market_news: number;
  prediction_market_only: number;
  prediction_market_news: number;
  correct_market_only: number;
  correct_market_news: number;
}

export interface SimRow {
  strategy: string;
  session_date: string;
  action_name: string;
  executed: boolean;
  reason?: string;
  shares_after: number;
  portfolio_value: number;
}

export interface NewsRow {
  article_id: string;
  published_at: string;
  available_from?: string;
  headline: string;
  event_category: string;
  sentiment_label: string;
  sentiment_score: number;
}

function simpleDecision(row: SimRow | undefined): string {
  if (!row) return "Hold";
  if (row.action_name === "buy") {
    return row.executed ? "Buy (Bought)" : "Buy (Already holding)";
  }
  if (row.action_name === "sell") {
    return row.executed ? "Sell (Sold)" : "Sell (Nothing to sell)";
  }
  return "Hold";
}

const CATEGORY_LABELS: Record<string, string> = {
  armed_conflict: "Armed conflict",
  trade_restriction: "Trade restriction",
  sanctions: "Sanctions",
  diplomatic_development: "Diplomatic",
  energy_or_supply_disruption: "Supply / energy",
  other_or_uncertain: "General / uncertain",
};

function formatInterpretation(n: NewsRow): { text: string; tone: "up" | "down" | "neutral" } | null {
  const parts: string[] = [];
  let tone: "up" | "down" | "neutral" = "neutral";
  if (n.sentiment_label) {
    const s = n.sentiment_label.toLowerCase();
    if (s === "positive") {
      parts.push("Positive");
      tone = "up";
    } else if (s === "negative") {
      parts.push("Negative");
      tone = "down";
    } else if (s === "neutral") {
      parts.push("Neutral");
    }
  }
  if (n.event_category) {
    parts.push(CATEGORY_LABELS[n.event_category] || n.event_category);
  }
  if (parts.length === 0) return null;
  return { text: parts.join(" · "), tone };
}

export function LiveReplay({
  timeline,
  newsRows,
  simRows,
  instrument,
}: {
  timeline: TimelineRow[];
  newsRows: NewsRow[];
  simRows: SimRow[];
  instrument: string;
}) {
  const byDate = useMemo(
    () => Object.fromEntries(timeline.map((r) => [r.session_date, r])),
    [timeline]
  );
  const strategies = useMemo(
    () => [...new Set(simRows.map((r) => r.strategy))],
    [simRows]
  );
  const simByStrat = useMemo(() => {
    const grouped: Record<string, SimRow[]> = {};
    for (const row of simRows) {
      (grouped[row.strategy] ??= []).push(row);
    }
    return grouped;
  }, [simRows]);

  const [cursor, setCursor] = useState(() => Math.min(1, timeline.length));
  const [playing, setPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(250);
  const [revealFuture, setRevealFuture] = useState(false);
  const [activeStrat, setActiveStrat] = useState(() =>
    strategies.includes("ppo_seed_0") ? "ppo_seed_0" : strategies[0] || ""
  );

  useEffect(() => {
    if (!playing || timeline.length === 0) return;
    if (cursor >= timeline.length) {
      setPlaying(false);
      return;
    }
    const id = setTimeout(
      () => setCursor((c) => Math.min(timeline.length, c + 1)),
      speedMs
    );
    return () => clearTimeout(id);
  }, [playing, cursor, speedMs, timeline.length]);

  if (timeline.length === 0) return null;

  const visible = timeline.slice(0, cursor);
  const windowCandles = visible.slice(-20);
  const current = visible[visible.length - 1];
  const hitsSoFar = visible.filter((r) => r.correct_market_news === 1).length;
  const accuracySoFar = hitsSoFar / visible.length;
  const windowDates = new Set(windowCandles.map((r) => r.session_date));

  const stratWindow = (simByStrat[activeStrat] || []).filter((r) =>
    windowDates.has(r.session_date)
  );
  const curStratRow = (simByStrat[activeStrat] || []).find(
    (r) => r.session_date === current.session_date
  );
  const netPnl = curStratRow ? curStratRow.portfolio_value - 100000 : null;
  const netPnlPct = netPnl !== null ? netPnl / 100000 : null;

  const candleTrace = {
    x: windowCandles.map((r) => r.session_date),
    open: windowCandles.map((r) => r.open),
    high: windowCandles.map((r) => r.high),
    low: windowCandles.map((r) => r.low),
    close: windowCandles.map((r) => r.close),
    name: instrument,
    type: "candlestick",
    increasing: { line: { color: "#26a69a", width: 1 }, fillcolor: "#26a69a" },
    decreasing: { line: { color: "#ef5350", width: 1 }, fillcolor: "#ef5350" },
  };

  const execBuys = stratWindow
    .filter((r) => r.executed && r.action_name === "buy")
    .map((r) => ({ ...r, ...(byDate[r.session_date] || {}) }));
  const execSells = stratWindow
    .filter((r) => r.executed && r.action_name === "sell")
    .map((r) => ({ ...r, ...(byDate[r.session_date] || {}) }));

  const tradeTrace = (
    rows: Array<SimRow & Partial<TimelineRow>>,
    name: string,
    color: string
  ) => ({
    x: rows.map((r) => r.session_date),
    y: rows.map((r) => r.open ?? r.close),
    name,
    type: "scatter",
    mode: "markers+text",
    text: rows.map(() => name),
    textposition: "top center",
    textfont: { size: 10, color },
    marker: { symbol: "diamond", size: 10, color, line: { width: 1, color: "#ffffff" } },
  });

  const startIdx = Math.max(0, cursor - 20);
  const futureWindow = revealFuture
    ? timeline.slice(startIdx, Math.min(timeline.length, startIdx + 20))
    : [];

  const priceData: Record<string, unknown>[] = [
    ...(revealFuture && futureWindow.length > 0
      ? [
          {
            x: futureWindow.map((r) => r.session_date),
            y: futureWindow.map((r) => r.close),
            name: "Future",
            type: "scatter",
            mode: "lines",
            line: { color: CHART_COLORS[0], width: 1, dash: "dot" },
            opacity: 0.4,
            hoverinfo: "skip",
          },
        ]
      : []),
    candleTrace,
    tradeTrace(execBuys, "Buy", "#2a78d6"),
    tradeTrace(execSells, "Sell", "#eb6834"),
  ];

  const dayNews = newsRows.filter((n) => {
    const pub = String(n.published_at || "").slice(0, 10);
    const avail = String(n.available_from || "").slice(0, 10);
    return avail === current.session_date || pub === current.session_date;
  });

  return (
    <section id="live-replay">
      <h2>LIVE REPLAY</h2>

      <article className="card wide">
        <div className="controls">
          <button
            type="button"
            className="button primary"
            onClick={() => {
              if (cursor >= timeline.length && !playing) setCursor(1);
              setPlaying((p) => !p);
            }}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            className="button"
            disabled={cursor <= 1}
            onClick={() => {
              setPlaying(false);
              setCursor((c) => Math.max(1, c - 1));
            }}
          >
            ◀ Step
          </button>
          <button
            type="button"
            className="button"
            disabled={cursor >= timeline.length}
            onClick={() => {
              setPlaying(false);
              setCursor((c) => Math.min(timeline.length, c + 1));
            }}
          >
            Step ▶
          </button>
          <button
            type="button"
            className="button"
            disabled={cursor <= 1 && !playing}
            onClick={() => {
              setPlaying(false);
              setCursor(1);
            }}
          >
            Reset
          </button>

          <label>
            Speed ({speedMs}ms)
            <input
              type="range"
              min={50}
              max={1000}
              step={50}
              value={speedMs}
              onChange={(e) => setSpeedMs(Number(e.target.value))}
            />
          </label>

          <label>
            Portfolio strategy
            <select
              value={activeStrat}
              onChange={(e) => setActiveStrat(e.target.value)}
            >
              {strategies.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>

          <label style={{ display: "flex", alignItems: "center", gap: 6, paddingTop: 16 }}>
            <input
              type="checkbox"
              checked={revealFuture}
              onChange={(e) => setRevealFuture(e.target.checked)}
            />
            Reveal future path
          </label>

          <label className="scrubber">
            Session {cursor} / {timeline.length} ({current.session_date})
            <input
              type="range"
              min={1}
              max={timeline.length}
              value={cursor}
              onChange={(e) => {
                setPlaying(false);
                setCursor(Number(e.target.value));
              }}
            />
          </label>
        </div>

        <Plot
          id="replay-price-plot"
          data={priceData}
          layout={buildLayout(`${instrument} (${current.session_date})`, "USD", {
            height: 440,
            xaxis: {
              type: "category",
              range: [-0.5, 19.5],
              nticks: 10,
            },
            legendY: -0.15,
          })}
        />

        <div className="grid" style={{ marginTop: 16 }}>
          <article className="card stat">
            <h3>Opening Price</h3>
            <strong style={{ fontSize: "1.5rem" }}>{fmtPx(current.open)}</strong>
          </article>

          <article className="card stat">
            <h3>Closing Price</h3>
            <strong style={{ fontSize: "1.5rem" }}>{fmtPx(current.close)}</strong>
            {current.next_session_return !== undefined && current.next_session_return !== null && (
              <span className={`pill ${current.next_session_return >= 0 ? "up" : "down"}`}>
                {(current.next_session_return >= 0 ? "+" : "") + pct(current.next_session_return)}
              </span>
            )}
          </article>

          <article className="card stat">
            <h3>Model Call</h3>
            <strong style={{ fontSize: "1.5rem" }}>
              {current.prediction_market_news === 1 ? "Up" : "Down"}
            </strong>
            <span className={`pill ${current.correct_market_news === 1 ? "up" : "down"}`}>
              {current.correct_market_news === 1 ? "Correct" : "Wrong"}
            </span>
          </article>

          <article className="card stat">
            <h3>Model Accuracy</h3>
            <strong style={{ fontSize: "1.5rem" }}>{pct(accuracySoFar)}</strong>
            <span className="muted">
              {hitsSoFar} / {visible.length} correct
            </span>
          </article>

          <article className="card stat">
            <h3>Agent Decision</h3>
            <strong style={{ fontSize: "1.5rem" }}>{simpleDecision(curStratRow)}</strong>
            {curStratRow && (
              <span className="muted">{curStratRow.shares_after} shares held</span>
            )}
          </article>

          <article className="card stat">
            <h3>Net Profit / Loss</h3>
            <strong style={{ fontSize: "1.5rem" }}>
              {netPnl === null ? "n/a" : (netPnl >= 0 ? "+" : "") + money(netPnl)}
            </strong>
            {netPnlPct !== null && (
              <span className={`pill ${netPnl! >= 0 ? "up" : "down"}`}>
                {(netPnlPct >= 0 ? "+" : "") + pct(netPnlPct)} · {money(curStratRow!.portfolio_value)}
              </span>
            )}
          </article>

          <article className="card wide">
            <h3>News on {current.session_date}</h3>
            {dayNews.length === 0 ? (
              <p className="muted">No news for this day.</p>
            ) : (
              <ul>
                {dayNews.slice(0, 8).map((n) => {
                  const interp = formatInterpretation(n);
                  return (
                    <li key={n.article_id} style={{ marginBottom: 6 }}>
                      <span>{n.headline}</span>
                      {interp && (
                        <span className={`pill ${interp.tone}`} style={{ marginLeft: 8 }}>
                          Interpreted as: {interp.text}
                        </span>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </article>
        </div>
      </article>
    </section>
  );
}
