"use client";

import { useCallback, useEffect, useState } from "react";
import { Award, Wallet } from "lucide-react";
import { ErrorPanel, PageSkeleton } from "@/components/PageState";
import { Plot, buildLayout, useThemeColors } from "@/components/Plot";
import { fetchApi, money, pct } from "@/lib/api";
import { strategyLabel } from "@/lib/labels";

interface StrategySummary {
  strategy: string;
  final_value: number;
  total_return: number;
  sharpe_ratio: number | null;
  number_of_trades: number;
  max_drawdown: number;
}

interface SimulationPayload {
  agent: { per_seed: StrategySummary[] };
  benchmarks: Record<string, StrategySummary>;
  rows: Array<{ strategy: string; session_date: string; portfolio_value: number }>;
}

const AGENT_SHADES = ["#2450B2", "#4E78CE", "#7EA6F0"];

export default function SimulationPage() {
  const palette = useThemeColors();
  const [data, setData] = useState<SimulationPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    setData(null);
    fetchApi<SimulationPayload>("/simulation?limit=10000")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (error) return <ErrorPanel message={error} onRetry={load} />;
  if (!data) return <PageSkeleton blocks={2} />;

  const cashBaseline: StrategySummary = {
    strategy: "cash",
    final_value: 100000,
    total_return: 0,
    sharpe_ratio: null,
    number_of_trades: 0,
    max_drawdown: 0,
  };

  const strategies = [
    cashBaseline,
    ...data.agent.per_seed,
    ...Object.values(data.benchmarks),
  ].sort((a, b) => b.total_return - a.total_return);

  const grouped: Record<string, Array<{ session_date: string; portfolio_value: number }>> = {};
  for (const row of data.rows) {
    (grouped[row.strategy] ??= []).push(row);
  }

  let agentIdx = 0;
  const traces: Record<string, unknown>[] = Object.entries(grouped).map(([name, rows]) => {
    const isAgent = name.startsWith("ppo_");
    const color = isAgent ? AGENT_SHADES[agentIdx++ % AGENT_SHADES.length] : palette.secondary;
    return {
      x: rows.map((r) => r.session_date),
      y: rows.map((r) => r.portfolio_value),
      name: strategyLabel(name),
      type: "scatter",
      mode: "lines",
      line: {
        color,
        width: isAgent ? 2.2 : 1.5,
        dash: isAgent ? "solid" : name === "buy_and_hold" ? "dash" : "dot",
      },
    };
  });

  const firstDates = Object.values(grouped)[0]?.map((r) => r.session_date) || [];
  if (firstDates.length > 0) {
    traces.push({
      x: firstDates,
      y: firstDates.map(() => 100000),
      name: "Cash",
      type: "scatter",
      mode: "lines",
      line: { color: palette.divider, width: 1.4, dash: "dot" },
    });
  }

  return (
    <div className="stack">
      <header className="page-header">
        <h2 className="icon-inline">
          <Wallet size={20} strokeWidth={1.75} aria-hidden="true" />
          Trading simulation
        </h2>
        <p>
          <strong>The agent does not reliably beat cash</strong> — only one of three training runs
          ended above $100,000 on the 182 unseen test days.
        </p>
      </header>

      <section className="panel">
        <div className="panel-head">
          <h2 className="icon-inline">
            <Award size={18} strokeWidth={1.75} aria-hidden="true" />
            Final comparison
          </h2>
          <span className="label">Sorted by total return</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Strategy</th>
                <th className="num">Final value</th>
                <th className="num">Return</th>
                <th className="num">Sharpe</th>
                <th className="num">Trades</th>
                <th className="num">Max drawdown</th>
              </tr>
            </thead>
            <tbody>
              {strategies.map((s) => (
                <tr key={s.strategy}>
                  <td>{strategyLabel(s.strategy)}</td>
                  <td className="num">{money(s.final_value)}</td>
                  <td className={`num ${s.total_return >= 0 ? "up-text" : "down-text"}`}>
                    {(s.total_return > 0 ? "+" : "") + pct(s.total_return)}
                  </td>
                  <td className="num">
                    {s.sharpe_ratio !== null ? s.sharpe_ratio.toFixed(2) : "—"}
                  </td>
                  <td className="num">{s.number_of_trades}</td>
                  <td className="num">{pct(s.max_drawdown)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel">
        <div className="panel-head">
          <h2>Portfolio value over unseen sessions</h2>
          <span className="label">Agent runs in blue; benchmarks in grey</span>
        </div>
        <Plot
          id="sim-equity"
          ariaLabel="Simulated portfolio value"
          data={traces}
          layout={buildLayout("USD", {
            height: 360,
            xaxis: { type: "category", nticks: 10 },
          })}
        />
      </section>
    </div>
  );
}
