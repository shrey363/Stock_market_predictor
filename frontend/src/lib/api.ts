export async function fetchApi<T>(path: string): Promise<T> {
  const res = await fetch(`/api${path}`, { cache: "no-store" });
  const body = await res.json();
  if (!res.ok) {
    throw new Error(body.detail || `Request failed: ${path}`);
  }
  return body as T;
}

export const pct = (n: number | null | undefined): string =>
  n === null || n === undefined ? "n/a" : `${(n * 100).toFixed(2)}%`;

export const money = (n: number | null | undefined): string =>
  n === null || n === undefined
    ? "n/a"
    : new Intl.NumberFormat("en-US", {
        style: "currency",
        currency: "USD",
        maximumFractionDigits: 0,
      }).format(n);

export const fmtPx = (v: number | null | undefined): string =>
  v === null || v === undefined ? "n/a" : `$${Number(v).toFixed(2)}`;

export const fmtVol = (v: number | null | undefined): string =>
  v === null || v === undefined ? "n/a" : `${(Number(v) / 1e6).toFixed(1)}M`;
