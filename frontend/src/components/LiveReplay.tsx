"use client";

import { useEffect, useMemo, useState } from "react";
import { CHART_COLORS, Plot, buildLayout } from "./Plot";
import { fmtPx, fmtVol, money, pct } from "@/lib/api";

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
  const current = visible[visible.length - 1];
  const visibleDates = new Set(visible.map((r) => r.session_date));

  const balAcc = (key: "correct_market_only" | "correct_market_news") => {
    const pos = visible.filter((r) => r.target === 1);
    const neg = visible.filter((r) => r.target === 0);
    const tpr = pos.length
      ? pos.filter((r) => r[key] === 1).length / pos.length
      : null;
    const tnr = neg.length
      ? neg.filter((r) => r[key] === 1).length / neg.length
      : null;
    if (tpr !== null && tnr !== null) return (tpr + tnr) / 2;
    return visible.filter((r) => r[key] === 1).length / visible.length;
  };

  const accOnly =
    visible.filter((r) => r.correct_market_only === 1).length / visible.length;
  const accNews =
    visible.filter((r) => r.correct_market_news === 1).length / visible.length;

  const stratVisible = (simByStrat[activeStrat] || []).filter((r) =>
    visibleDates.has(r.session_date)
  );
  const curStratRow = (simByStrat[activeStrat] || []).find(
    (r) => r.session_date === current.session_date
  );

  const candleTrace = {
    x: visible.map((r) => r.session_date),
    open: visible.map((r) => r.open),
    high: visible.map((r) => r.high),
    low: visible.map((r) => r.low),
    close: visible.map((r) => r.close),
    name: `${instrument} OHLC`,
    type: "candlestick",
    increasing: { line: { color: "#26a69a", width: 1 }, fillcolor: "#26a69a" },
    decreasing: { line: { color: "#ef5350", width: 1 }, fillcolor: "#ef5350" },
  };
  const sma10Trace = {
    x: visible.map((r) => r.session_date),
    y: visible.map((r) => r.sma_10),
    name: "SMA 10",
    type: "scatter",
    mode: "lines",
    line: { color: "#ffa726", width: 1.4 },
  };
  const sma50Trace = {
    x: visible.map((r) => r.session_date),
    y: visible.map((r) => r.sma_50),
    name: "SMA 50",
    type: "scatter",
    mode: "lines",
    line: { color: "#29b6f6", width: 1.4 },
  };
  const volTrace = {
    x: visible.map((r) => r.session_date),
    y: visible.map((r) => r.volume),
    name: "Volume",
    type: "bar",
    yaxis: "y2",
    marker: {
      color: visible.map((r) =>
        (r.close ?? 0) >= (r.open ?? 0)
          ? "rgba(38,166,154,.55)"
          : "rgba(239,83,80,.55)"
      ),
    },
  };

  const markerTrace = (
    rows: TimelineRow[],
    name: string,
    symbol: string,
    color: string,
    pos: "high" | "low"
  ) => ({
    x: rows.map((r) => r.session_date),
    y: rows.map((r) =>
      pos === "high"
        ? (r.high ?? r.close ?? 0) * 1.004
        : (r.low ?? r.close ?? 0) * 0.996
    ),
    name,
    type: "scatter",
    mode: "markers",
    marker: { symbol, size: 8, color, line: { width: 1, color: "#ffffff" } },
  });

  const execBuys = stratVisible
    .filter((r) => r.executed && r.action_name === "buy")
    .map((r) => ({ ...r, ...(byDate[r.session_date] || {}) }));
  const execSells = stratVisible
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
    text: rows.map(() => name.split(" ")[0]),
    textposition: "top center",
    textfont: { size: 9, color },
    marker: { symbol: "diamond", size: 10, color, line: { width: 1.2, color: "#ffffff" } },
  });

  const priceData: Record<string, unknown>[] = [
    ...(revealFuture
      ? [
          {
            x: timeline.map((r) => r.session_date),
            y: timeline.map((r) => r.close),
            name: "Full unseen close",
            type: "scatter",
            mode: "lines",
            line: { color: CHART_COLORS[0], width: 1, dash: "dot" },
            opacity: 0.35,
            hoverinfo: "skip",
          },
        ]
      : []),
    candleTrace,
    sma10Trace,
    sma50Trace,
    volTrace,
    markerTrace(
      visible.filter((r) => r.prediction_market_news === 1 && r.correct_market_news === 1),
      "Pred UP (hit)",
      "triangle-up",
      "#008300",
      "high"
    ),
    markerTrace(
      visible.filter((r) => r.prediction_market_news === 1 && r.correct_market_news === 0),
      "Pred UP (miss)",
      "triangle-up",
      "#d03b3b",
      "high"
    ),
    markerTrace(
      visible.filter((r) => r.prediction_market_news === 0 && r.correct_market_news === 1),
      "Pred DOWN (hit)",
      "triangle-down",
      "#008300",
      "low"
    ),
    markerTrace(
      visible.filter((r) => r.prediction_market_news === 0 && r.correct_market_news === 0),
      "Pred DOWN (miss)",
      "triangle-down",
      "#d03b3b",
      "low"
    ),
    tradeTrace(execBuys, "BUY fill", "#2a78d6"),
    tradeTrace(execSells, "SELL fill", "#eb6834"),
  ];

  const actToNum = (a: string) => (a === "buy" ? 1 : a === "sell" ? -1 : 0);
  const noopRows = stratVisible.filter((r) => !r.executed && r.action_name !== "hold");
  const actionTraces: Record<string, unknown>[] = [
    {
      x: stratVisible.map((r) => r.session_date),
      y: stratVisible.map((r) => actToNum(r.action_name)),
      name: "Agent decision (buy/hold/sell)",
      type: "scatter",
      mode: "lines+markers",
      line: { shape: "hv", color: CHART_COLORS[0], width: 1.8, dash: "dot" },
      marker: { size: 6, color: CHART_COLORS[0] },
      customdata: stratVisible.map((r) => [
        r.action_name,
        r.executed ? "Executed" : "No-op",
        r.reason || "",
        r.shares_after,
      ]),
      hovertemplate:
        "%{x}<br>Decision: %{customdata[0]}<br>Status: %{customdata[1]} (%{customdata[2]})<br>Shares: %{customdata[3]}<extra>Agent decision</extra>",
    },
    {
      x: execBuys.map((r) => r.session_date),
      y: execBuys.map(() => 1),
      name: "Actual: BUY filled",
      type: "scatter",
      mode: "markers",
      marker: { symbol: "triangle-up", size: 11, color: "#008300", line: { width: 1, color: "#ffffff" } },
    },
    {
      x: execSells.map((r) => r.session_date),
      y: execSells.map(() => -1),
      name: "Actual: SELL filled",
      type: "scatter",
      mode: "markers",
      marker: { symbol: "triangle-down", size: 11, color: "#eb6834", line: { width: 1, color: "#ffffff" } },
    },
    {
      x: noopRows.map((r) => r.session_date),
      y: noopRows.map((r) => actToNum(r.action_name)),
      name: "Blocked / no-op (already long/flat)",
      type: "scatter",
      mode: "markers",
      marker: { symbol: "x", size: 8, color: "#898781" },
      customdata: noopRows.map((r) => r.reason || "no-op"),
      hovertemplate: "%{x}<br>Actual: No-op (%{customdata})<extra>No trade</extra>",
    },
  ];

  const probData: Record<string, unknown>[] = [
    {
      x: visible.map((r) => r.session_date),
      y: visible.map((r) => r.probability_up_market_only),
      name: "Market only P(up)",
      type: "scatter",
      mode: "lines",
      line: { color: CHART_COLORS[0], width: 2 },
    },
    {
      x: visible.map((r) => r.session_date),
      y: visible.map((r) => r.probability_up_market_news),
      name: "Market + news P(up)",
      type: "scatter",
      mode: "lines",
      line: { color: CHART_COLORS[1], width: 2 },
    },
    {
      x: [visible[0].session_date, current.session_date],
      y: [0.5, 0.5],
      name: "Decision threshold (0.50)",
      type: "scatter",
      mode: "lines",
      line: { color: "#898781", width: 1, dash: "dash" },
      hoverinfo: "skip",
    },
  ];

  const stratOrder = [activeStrat, "buy_and_hold", "momentum_5"].filter(
    (v, i, a) => v && a.indexOf(v) === i && simByStrat[v]
  );
  const simReplayTraces: Record<string, unknown>[] = stratOrder.map((name, i) => {
    const rows = (simByStrat[name] || []).filter((r) =>
      visibleDates.has(r.session_date)
    );
    return {
      x: rows.map((r) => r.session_date),
      y: rows.map((r) => r.portfolio_value),
      name,
      type: "scatter",
      mode: "lines",
      line: { color: CHART_COLORS[i % CHART_COLORS.length], width: i === 0 ? 2.5 : 1.8 },
    };
  });

  const cutoffMs = Date.parse(
    current.decision_time_utc || `${current.session_date}T00:00:00Z`
  );
  const lookbackMs = cutoffMs - 7 * 86400000;
  const recentNews = newsRows
    .filter((n) => {
      const t = Date.parse(n.available_from || n.published_at);
      return !Number.isNaN(t) && t > lookbackMs && t <= cutoffMs;
    })
    .slice(0, 8);

  return (
    <section id="live-replay">
      <h2>Live replay (unseen test data)</h2>
      <p className="muted">
        Step-by-step replay over {timeline.length} held-out unseen sessions (
        {timeline[0].session_date} to {timeline[timeline.length - 1].session_date}).
      </p>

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
            {playing ? "Pause" : cursor >= timeline.length ? "Replay" : "Play"}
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
            onClick={() => {
              setPlaying(false);
              setCursor(1);
            }}
          >
            Reset
          </button>

          <label>
            Speed
            <select
              value={speedMs}
              onChange={(e) => setSpeedMs(Number(e.target.value))}
            >
              <option value={600}>Slow (0.6s)</option>
              <option value={250}>Normal (0.25s)</option>
              <option value={80}>Fast (0.08s)</option>
            </select>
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

        <div className="grid" style={{ marginTop: 12 }}>
          <article className="card stat">
            <span>Session &amp; {instrument} close</span>
            <strong>{fmtPx(current.close)}</strong>
            <span className={`pill ${current.next_session_return >= 0 ? "up" : "down"}`}>
              {(current.next_session_return >= 0 ? "+" : "") +
                pct(current.next_session_return)}{" "}
              actual
            </span>
          </article>

          <article className="card stat">
            <span>Market + news call</span>
            <strong>{current.prediction_market_news === 1 ? "UP" : "DOWN"}</strong>
            <span className={`pill ${current.correct_market_news === 1 ? "up" : "down"}`}>
              P(up) {pct(current.probability_up_market_news)} ·{" "}
              {current.correct_market_news === 1 ? "HIT" : "MISS"}
            </span>
          </article>

          <article className="card stat">
            <span>Running accuracy (1..{cursor})</span>
            <strong>{pct(accNews)}</strong>
            <span className="muted">
              Bal acc {pct(balAcc("correct_market_news"))} · Mkt-only {pct(accOnly)}
            </span>
          </article>

          <article className="card stat">
            <span>{activeStrat || "Agent"} decision → actual</span>
            <strong>{curStratRow ? curStratRow.action_name.toUpperCase() : "n/a"}</strong>
            <span
              className={`pill ${
                curStratRow
                  ? curStratRow.executed
                    ? curStratRow.action_name === "buy"
                      ? "up"
                      : "down"
                    : "neutral"
                  : "neutral"
              }`}
            >
              {curStratRow
                ? curStratRow.executed
                  ? `ACTUAL: ${curStratRow.action_name.toUpperCase()} FILLED (${curStratRow.shares_after} sh)`
                  : `ACTUAL: NO-OP (${curStratRow.reason || "hold"}, ${curStratRow.shares_after} sh)`
                : "No sim row"}
            </span>
            <div className="muted" style={{ fontSize: "0.8rem", marginTop: 4 }}>
              {curStratRow ? `Portfolio: ${money(curStratRow.portfolio_value)}` : ""}
            </div>
          </article>
        </div>

        <div className="grid" style={{ marginTop: 16 }}>
          <article className="card wide">
            <div className="muted" style={{ fontSize: "0.85rem", marginBottom: 8 }}>
              <strong style={{ color: "var(--ink)" }}>
                {instrument} · {current.session_date}
              </strong>
              {"   "}O: {fmtPx(current.open)} H: {fmtPx(current.high)} L:{" "}
              {fmtPx(current.low)} C: {fmtPx(current.close)} Vol: {fmtVol(current.volume)}
            </div>
            <Plot
              id="replay-price-plot"
              data={priceData}
              layout={buildLayout(
                `${instrument} Live Market Terminal · ${current.session_date}`,
                "USD",
                {
                  height: 490,
                  xaxis: { type: "category", nticks: 10 },
                  yaxis: { domain: [0.26, 1] },
                  yaxis2: { title: "Vol", domain: [0, 0.2], showgrid: false },
                  legendY: -0.14,
                }
              )}
            />
          </article>

          <article className="card wide">
            <Plot
              id="replay-action-plot"
              data={actionTraces}
              layout={buildLayout(
                `${activeStrat || "Agent"} · Decision vs. actual action`,
                "Action",
                {
                  height: 320,
                  xaxis: { type: "category", nticks: 10 },
                  yaxis: {
                    tickvals: [-1, 0, 1],
                    ticktext: ["SELL (-1)", "HOLD (0)", "BUY (+1)"],
                    range: [-1.35, 1.35],
                  },
                  legendY: -0.25,
                }
              )}
            />
          </article>

          <article className="card">
            <Plot
              id="replay-prob-plot"
              data={probData}
              layout={buildLayout("Pre-open P(up) confidence stream", "Probability")}
            />
          </article>

          <article className="card">
            <Plot
              id="replay-sim-plot"
              data={simReplayTraces}
              layout={buildLayout("Simulated portfolio value on unseen sessions", "USD")}
            />
          </article>
        </div>

        <div style={{ marginTop: 16 }}>
          <h3>
            Pre-cutoff geopolitical headlines visible on {current.session_date} (7-day window)
          </h3>
          {recentNews.length === 0 ? (
            <p className="muted">
              No articles in the pre-cutoff window for this session (explicit no_news = 1;
              news source ends ~3 months before the market series).
            </p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Available</th>
                    <th>Headline</th>
                    <th>Category</th>
                    <th>Sentiment</th>
                  </tr>
                </thead>
                <tbody>
                  {recentNews.map((n) => (
                    <tr key={n.article_id}>
                      <td>{String(n.available_from || "").slice(0, 10)}</td>
                      <td>{n.headline}</td>
                      <td>{n.event_category}</td>
                      <td>
                        {n.sentiment_label} ({Number(n.sentiment_score).toFixed(2)})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </article>
    </section>
  );
}
