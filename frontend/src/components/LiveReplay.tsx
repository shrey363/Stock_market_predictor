"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Bot,
  Calendar,
  Check,
  ChevronLeft,
  ChevronRight,
  Eye,
  Newspaper,
  Pause,
  Play,
  RotateCcw,
  Sunrise,
  Sunset,
  TrendingDown,
  TrendingUp,
  Wallet,
  X,
} from "lucide-react";
import { Plot, buildLayout, useThemeColors } from "./Plot";
import { fmtPx, money, pct } from "@/lib/api";
import {
  agentActionText,
  categoryLabel,
  formatDate,
  sentimentLabel,
  strategyLabel,
} from "@/lib/labels";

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

const SPEEDS = [
  { label: "1×", ms: 400 },
  { label: "2×", ms: 200 },
  { label: "4×", ms: 90 },
];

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
  const palette = useThemeColors();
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
  const [speedMs, setSpeedMs] = useState(400);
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
  const windowDates = new Set(windowCandles.map((r) => r.session_date));

  const hitsSoFar = visible.filter((r) => r.correct_market_news === 1).length;
  const probUp = current.probability_up_market_news;
  const probPct = Math.round(probUp * 100);
  const modelCall = current.prediction_market_news === 1 ? "Up" : "Down";
  const modelRight = current.correct_market_news === 1;

  const stratWindow = (simByStrat[activeStrat] || []).filter((r) =>
    windowDates.has(r.session_date)
  );
  const buyHoldWindow = (simByStrat["buy_and_hold"] || []).filter((r) =>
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
    increasing: { line: { color: palette.up, width: 1 }, fillcolor: palette.up },
    decreasing: { line: { color: palette.down, width: 1 }, fillcolor: palette.down },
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
    textfont: { size: 11, color },
    marker: {
      symbol: "diamond",
      size: 9,
      color,
      line: { width: 1, color: palette.ink },
    },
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
            name: "Future path",
            type: "scatter",
            mode: "lines",
            line: { color: palette.secondary, width: 1.5, dash: "dot" },
            hoverinfo: "skip",
          },
        ]
      : []),
    candleTrace,
    tradeTrace(execBuys, "Buy", palette.accent),
    tradeTrace(execSells, "Sell", palette.down),
  ];

  const portfolioData: Record<string, unknown>[] = [
    {
      x: stratWindow.map((r) => r.session_date),
      y: stratWindow.map((r) => r.portfolio_value),
      name: strategyLabel(activeStrat),
      type: "scatter",
      mode: "lines",
      line: { color: palette.accent, width: 2.2 },
    },
    ...(activeStrat !== "buy_and_hold" && buyHoldWindow.length > 0
      ? [
          {
            x: buyHoldWindow.map((r) => r.session_date),
            y: buyHoldWindow.map((r) => r.portfolio_value),
            name: "Buy and hold",
            type: "scatter",
            mode: "lines",
            line: { color: palette.secondary, width: 1.5, dash: "dash" },
          },
        ]
      : []),
    {
      x: windowCandles.map((r) => r.session_date),
      y: windowCandles.map(() => 100000),
      name: "Cash",
      type: "scatter",
      mode: "lines",
      line: { color: palette.divider, width: 1.2, dash: "dot" },
      hoverinfo: "skip",
    },
  ];

  const cutoffMs = Date.parse(
    current.decision_time_utc || `${current.session_date}T00:00:00Z`
  );
  const lookbackMs = cutoffMs - 7 * 86400000;
  const seenByModel = newsRows
    .filter((n) => {
      const t = Date.parse(n.available_from || "");
      return !Number.isNaN(t) && t > lookbackMs && t <= cutoffMs;
    })
    .slice(0, 6);
  const publishedToday = newsRows
    .filter((n) => String(n.published_at || "").slice(0, 10) === current.session_date)
    .slice(0, 6);

  const renderNewsList = (items: NewsRow[], emptyMsg: string) =>
    items.length === 0 ? (
      <p className="label">{emptyMsg}</p>
    ) : (
      <ul className="news-list">
        {items.map((n) => {
          const sent = n.sentiment_label ? sentimentLabel(n.sentiment_label) : null;
          const cat = n.event_category ? categoryLabel(n.event_category) : null;
          const tone =
            sent === "Positive" ? "up" : sent === "Negative" ? "down" : "";
          return (
            <li key={n.article_id}>
              <div>{n.headline}</div>
              <div className="news-tags">
                <span className="label">{formatDate(n.published_at)}</span>
                {sent && <span className={`tag ${tone}`}>{sent}</span>}
                {cat && <span className="tag">{cat}</span>}
              </div>
            </li>
          );
        })}
      </ul>
    );

  return (
    <div className="stack">
      <div className="playback-bar" role="region" aria-label="Replay controls">
        <div className="playback-buttons">
          <button
            type="button"
            className="btn primary icon-inline"
            aria-label={playing ? "Pause" : "Play"}
            onClick={() => {
              if (cursor >= timeline.length && !playing) setCursor(1);
              setPlaying((p) => !p);
            }}
          >
            {playing ? (
              <Pause size={15} strokeWidth={2} aria-hidden="true" />
            ) : (
              <Play size={15} strokeWidth={2} aria-hidden="true" />
            )}
          </button>
          <button
            type="button"
            className="btn icon-inline"
            aria-label="Previous day"
            disabled={cursor <= 1}
            onClick={() => {
              setPlaying(false);
              setCursor((c) => Math.max(1, c - 1));
            }}
          >
            <ChevronLeft size={16} strokeWidth={2} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="btn icon-inline"
            aria-label="Next day"
            disabled={cursor >= timeline.length}
            onClick={() => {
              setPlaying(false);
              setCursor((c) => Math.min(timeline.length, c + 1));
            }}
          >
            <ChevronRight size={16} strokeWidth={2} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="btn icon-inline"
            aria-label="Reset"
            disabled={cursor <= 1 && !playing}
            onClick={() => {
              setPlaying(false);
              setCursor(1);
            }}
          >
            <RotateCcw size={15} strokeWidth={2} aria-hidden="true" />
          </button>
        </div>

        <span className="playback-date icon-inline">
          <Calendar size={15} strokeWidth={1.75} aria-hidden="true" />
          {formatDate(current.session_date)}
        </span>

        <input
          className="playback-slider"
          type="range"
          aria-label="Session"
          min={1}
          max={timeline.length}
          value={cursor}
          onChange={(e) => {
            setPlaying(false);
            setCursor(Number(e.target.value));
          }}
        />

        <span className="playback-count">
          {cursor} of {timeline.length}
        </span>

        <div className="speed-group" role="group" aria-label="Playback speed">
          {SPEEDS.map((s) => (
            <button
              key={s.label}
              type="button"
              className={`chip ${speedMs === s.ms ? "active" : ""}`}
              onClick={() => setSpeedMs(s.ms)}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      <div className="replay-grid">
        <div className="replay-charts">
          <section className="panel">
            <div className="panel-head">
              <div className="panel-head-title">
                <h2>{instrument} price</h2>
                <span className="label">
                  Open {fmtPx(current.open)} · Close {fmtPx(current.close)}
                </span>
              </div>
              <label className="panel-tools icon-inline">
                <input
                  type="checkbox"
                  checked={revealFuture}
                  onChange={(e) => setRevealFuture(e.target.checked)}
                />
                <Eye size={14} strokeWidth={1.75} aria-hidden="true" />
                Reveal future path
              </label>
            </div>
            <Plot
              id="replay-price-plot"
              ariaLabel={`${instrument} candlestick price`}
              data={priceData}
              layout={buildLayout("USD", {
                height: 360,
                xaxis: { type: "category", range: [-0.5, 19.5], nticks: 8 },
                legendY: -0.18,
              })}
            />
          </section>

          <section className="panel">
            <div className="panel-head">
              <div className="panel-head-title">
                <h2 className="icon-inline">
                  <Wallet size={18} strokeWidth={1.75} aria-hidden="true" />
                  Portfolio value
                </h2>
                {netPnl !== null && netPnlPct !== null && (
                  <span className={`label ${netPnl >= 0 ? "up-text" : "down-text"}`}>
                    {(netPnl >= 0 ? "+" : "") + money(netPnl)} (
                    {(netPnlPct >= 0 ? "+" : "") + pct(netPnlPct)})
                  </span>
                )}
              </div>
              <select
                aria-label="Strategy"
                value={activeStrat}
                onChange={(e) => setActiveStrat(e.target.value)}
              >
                {strategies.map((s) => (
                  <option key={s} value={s}>
                    {strategyLabel(s)}
                  </option>
                ))}
              </select>
            </div>
            <Plot
              id="replay-portfolio-plot"
              ariaLabel="Portfolio value comparison"
              data={portfolioData}
              layout={buildLayout("USD", {
                height: 240,
                xaxis: { type: "category", range: [-0.5, 19.5], nticks: 8 },
                legendY: -0.25,
              })}
            />
          </section>
        </div>

        <aside className="panel replay-decision">
          <div>
            <h3 className="icon-inline">
              <Sunrise size={15} strokeWidth={1.75} aria-hidden="true" />
              Before the open
            </h3>
            <div className="key-fig">
              Model: {modelCall}, {probPct}%
            </div>
            <div
              className="prob-bar-track"
              role="img"
              aria-label={`Chance of up day ${probPct}%`}
            >
              <div className="prob-bar-fill" style={{ width: `${probPct}%` }} />
              <div className="prob-bar-mid" title="50%" />
            </div>
            <p className="icon-inline">
              <Bot size={15} strokeWidth={1.75} aria-hidden="true" />
              <span className="label">Agent:</span>
              {agentActionText(
                curStratRow?.action_name,
                curStratRow?.executed,
                curStratRow?.shares_after
              )}
            </p>
          </div>

          <div className="divider-top">
            <h3 className="icon-inline">
              <Sunset size={15} strokeWidth={1.75} aria-hidden="true" />
              After the close
            </h3>
            <div
              className={`key-fig icon-inline ${
                current.next_session_return >= 0 ? "up-text" : "down-text"
              }`}
            >
              {current.next_session_return >= 0 ? (
                <TrendingUp size={24} strokeWidth={2} aria-hidden="true" />
              ) : (
                <TrendingDown size={24} strokeWidth={2} aria-hidden="true" />
              )}
              {instrument}{" "}
              {(current.next_session_return >= 0 ? "+" : "−") +
                pct(Math.abs(current.next_session_return))}
            </div>
            <p className="label" style={{ marginTop: 4 }}>
              Change today from previous close
            </p>
            <p className="icon-inline" style={{ marginTop: 8 }}>
              {modelRight ? (
                <>
                  Model was right <Check size={16} strokeWidth={2} aria-hidden="true" />
                </>
              ) : (
                <>
                  Model was wrong <X size={16} strokeWidth={2} aria-hidden="true" />
                </>
              )}
            </p>
            <p className="label">
              {hitsSoFar} of {visible.length} correct
            </p>
          </div>
        </aside>
      </div>

      <section className="panel">
        <div className="panel-head">
          <h2 className="icon-inline">
            <Newspaper size={18} strokeWidth={1.75} aria-hidden="true" />
            News around this day
          </h2>
        </div>
        <div className="news-split">
          <div>
            <h3>Seen by the model (before open)</h3>
            {renderNewsList(seenByModel, "No articles in the 7-day pre-open window.")}
          </div>
          <div>
            <h3>Published this day</h3>
            {renderNewsList(publishedToday, "No articles published on this date.")}
          </div>
        </div>
      </section>
    </div>
  );
}
