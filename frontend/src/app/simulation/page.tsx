"use client";

import { useEffect, useState } from "react";
import { DataTable } from "@/components/DataTable";
import { CHART_COLORS, Plot, buildLayout } from "@/components/Plot";
import { fetchApi, money, pct } from "@/lib/api";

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
  rows: Array<Record<string, unknown>>;
}

export default function SimulationPage() {
  const [data, setData] = useState<SimulationPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchApi<SimulationPayload>("/simulation?limit=10000")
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

  const strategies = [...data.agent.per_seed, ...Object.values(data.benchmarks)];
  const grouped: Record<string, Array<Record<string, unknown>>> = {};
  for (const row of data.rows) {
    const key = String(row.strategy);
    (grouped[key] ??= []).push(row);
  }
  const simTraces = Object.entries(grouped).map(([name, rows], i) => ({
    x: rows.map((r) => r.session_date),
    y: rows.map((r) => r.portfolio_value),
    name,
    type: "scatter",
    mode: "lines",
    line: { color: CHART_COLORS[i % CHART_COLORS.length], width: 2 },
  }));

  return (
    <section id="simulation">
      <h2>Trading simulation</h2>
      <p className="muted">
        Same held-out sessions, starting capital, execution rules and transaction costs for every
        strategy.
      </p>
      <div className="grid">
        <article className="card wide">
          <Plot
            id="sim-plot"
            data={simTraces}
            layout={buildLayout("Held-out portfolio value", "USD")}
          />
          <DataTable
            rows={data.rows}
            columns={[
              "strategy",
              "session_date",
              "action_name",
              "executed",
              "transaction_cost",
              "cash",
              "shares_after",
              "portfolio_value",
            ]}
          />
        </article>
        <article className="card wide">
          <h3>Final comparison</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Final value</th>
                  <th>Return</th>
                  <th>Sharpe</th>
                  <th>Trades</th>
                  <th>Max drawdown</th>
                </tr>
              </thead>
              <tbody>
                {strategies.map((s) => (
                  <tr key={s.strategy}>
                    <td>{s.strategy}</td>
                    <td>{money(s.final_value)}</td>
                    <td>{pct(s.total_return)}</td>
                    <td>{s.sharpe_ratio ?? "n/a"}</td>
                    <td>{s.number_of_trades}</td>
                    <td>{pct(s.max_drawdown)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
      </div>
    </section>
  );
}
