export const STRATEGY_NAMES: Record<string, string> = {
  ppo_seed_0: "Agent, run 1",
  ppo_seed_1: "Agent, run 2",
  ppo_seed_2: "Agent, run 3",
  buy_and_hold: "Buy and hold",
  momentum_5: "5-day momentum",
  cash: "Cash",
};

export function strategyLabel(key: string): string {
  return STRATEGY_NAMES[key] || key;
}

export const CATEGORY_NAMES: Record<string, string> = {
  armed_conflict: "Armed conflict",
  trade_restriction: "Trade restriction",
  sanctions: "Sanctions",
  diplomatic_development: "Diplomatic",
  energy_or_supply_disruption: "Supply or energy",
  other_or_uncertain: "General or unclear",
};

export function categoryLabel(key: string): string {
  return CATEGORY_NAMES[key] || key;
}

export function sentimentLabel(key: string): string {
  const s = key.toLowerCase();
  if (s === "positive") return "Positive";
  if (s === "negative") return "Negative";
  if (s === "neutral") return "Neutral";
  return key;
}

export function formatDate(isoDate: string | null | undefined): string {
  if (!isoDate) return "";
  const d = new Date(`${String(isoDate).slice(0, 10)}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return String(isoDate);
  return d.toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
}

export function agentActionText(
  actionName: string | undefined,
  executed: boolean | undefined,
  sharesAfter: number | undefined
): string {
  const shares = sharesAfter ?? 0;
  if (!actionName || actionName === "hold") {
    return `Hold, ${shares} shares`;
  }
  if (actionName === "buy") {
    return executed
      ? `Buy signal, bought (${shares} shares)`
      : `Buy signal, already holding (${shares} shares)`;
  }
  if (actionName === "sell") {
    return executed
      ? `Sell signal, sold (${shares} shares)`
      : `Sell signal, no position`;
  }
  return `${actionName}, ${shares} shares`;
}
