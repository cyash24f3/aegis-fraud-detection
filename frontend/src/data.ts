import { useEffect, useState } from "react";
export interface Bucket {
  ts: number;
  count: number;
  amount: number;
  review: number;
  risk: number;
  low: number;
  high: number;
}
export interface Tx {
  id: string;
  ts: number;
  amount: number;
  decision: string;
  risk: number;
  network: string;
  version: string;
  product: string;
}
export interface Detail extends Tx {
  entity: string;
  threshold: number;
  contributions: Record<string, number>;
  features: number[];
  base: number;
}
export interface Score {
  validation_ap: number;
  pr_auc: number;
  roc_auc: number;
  recall: number;
  fpr: number;
  brier: number;
  cost: number;
  threshold: number;
  reliability: number[][];
}
export interface Model {
  demo?: boolean;
  objective?: string;
  review_budget?: number;
  cutoffs?: Record<string, number>;
  model: string;
  version: string;
  threshold: number;
  fp_cost: number;
  fn_cost: number;
  comparison: Record<string, Score>;
  splits: Record<string, { rows: number; frauds: number }>;
}
export interface Drift {
  state: string;
  checked: string;
  rows: number;
  share: number;
  scores: Record<string, number>;
  version: string;
}

export async function request<T>(path: string, body?: object): Promise<T> {
  const r = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!r.ok) {
    const error = await r.json().catch(() => null);
    throw Error(
      typeof error?.detail === "string"
        ? error.detail
        : error?.detail?.[0]?.msg || "Unable to reach the scoring service",
    );
  }
  return r.json();
}
export function useApi<T>(path: string | null, tick: number) {
  const [data, set] = useState<T>(),
    [error, fail] = useState("");
  useEffect(() => {
    if (path === null) return;
    let current = true;
    request<T>(path)
      .then((x) => {
        if (current) {
          set(x);
          fail("");
        }
      })
      .catch((e) => {
        if (current) fail(e.message);
      });
    return () => {
      current = false;
    };
  }, [path, tick]);
  return { data, error };
}
export const num = (n: number) => n.toLocaleString("en-US");
export const pct = (n: number, d = 2) => (n * 100).toFixed(d) + "%";
export const dollars = (n: number, d = 2) =>
  n.toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: d,
    maximumFractionDigits: d,
  });
export const clock = (ts: number) =>
  new Date(ts * 1000).toISOString().slice(11, 19);
export const day = (ts: number) => "Day " + Math.floor(ts / 86400);
export const network = (name: string) =>
  name.replace(/\b\w/g, (v) => v.toUpperCase());

export function applyPolicy<T extends Tx>(tx: T, cutoff?: number): T {
  if (cutoff === undefined) return tx;
  return {
    ...tx,
    threshold: cutoff,
    decision: tx.risk >= cutoff ? "Review" : "Approve",
  };
}
