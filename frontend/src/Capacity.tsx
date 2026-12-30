import { useState } from "react";
import { num, pct, useApi } from "./data";

type Point = {
  reviewed: number;
  precision: number;
  recall: number;
  fp: number;
  fn: number;
  tp: number;
  cost: number;
  fpr: number;
};
type Candidate = {
  validation: {
    ap: number;
    cost: number;
    budgets: Record<string, { threshold: number }>;
  };
  test: Point & {
    pr_auc: number;
    budgets: Record<string, { queue: Point; online: Point }>;
  };
};
export type Study = {
  test_rows: number;
  selected: { ap: string; cost: string; budgets: Record<string, string> };
  models: Record<string, Candidate>;
};

export function Capacity() {
  const { data: study, error } = useApi<Study>("capacity", 0);
  const [budget, set] = useState("5");
  const [mode, select] = useState<"queue" | "online">("queue");
  if (!study) return <article>{error || "Loading review study…"}</article>;
  const exact = mode === "queue";
  const chosen = study.selected.budgets[budget];
  const base = study.models.XGBoost.test;
  const point = base.budgets[budget][mode];
  return (
    <>
      <article className="table">
        <div className="tableHead spread">
          <h2>Review capacity</h2>
          <div className="range" aria-label="Review budget" role="group">
            {Object.keys(base.budgets).map((b) => (
              <button
                key={b}
                aria-pressed={budget === b}
                onClick={() => set(b)}
              >
                {b}%
              </button>
            ))}
          </div>
          <div className="range" role="group" aria-label="Policy">
            <button aria-pressed={exact} onClick={() => select("queue")}>
              Top K
            </button>
            <button aria-pressed={!exact} onClick={() => select("online")}>
              Fixed threshold
            </button>
          </div>
        </div>
        <p>
          {exact
            ? "Rank the full holdout by risk and take the highest scores. Ties go to earlier events."
            : "Freeze the lowest-cost threshold that met the budget on validation. Actual review volume can drift."}{" "}
          Baseline XGBoost sends {num(point.reviewed)} of {num(study.test_rows)}{" "}
          payments to review, catches {num(point.tp)} frauds and misses{" "}
          {num(point.fn)}. Its original policy caught {num(base.tp)} with{" "}
          {num(base.fp)} false alarms.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Candidate",
                  exact ? "K" : "Threshold",
                  "Reviewed",
                  exact ? "Precision@K" : "Precision",
                  exact ? "Recall@K" : "Recall",
                  "False alarms",
                  "Missed",
                  "Cost",
                ].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(study.models).map(([name, m]) => {
                const p = m.test.budgets[budget][mode];
                return (
                  <tr
                    key={name}
                    className={name === "XGBoost" ? "highlight" : ""}
                  >
                    <td>{name}</td>
                    <td>
                      {exact
                        ? num(p.reviewed)
                        : pct(m.validation.budgets[budget].threshold)}
                    </td>
                    <td>{pct(p.reviewed / study.test_rows)}</td>
                    <td>{pct(p.precision)}</td>
                    <td>{pct(p.recall)}</td>
                    <td>{num(p.fp)}</td>
                    <td>{num(p.fn)}</td>
                    <td>{num(p.cost)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </article>
      <article className="table">
        <div className="tableHead">
          <h2>Which objective wins?</h2>
          Validation selected {study.selected.ap} for average precision,{" "}
          {study.selected.cost} for cost and {chosen} for cost under a {budget}%
          review limit. The table uses unconstrained cost thresholds. These
          experiments do not change the deployed model.
        </div>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Candidate",
                  "Validation AP",
                  "Validation cost",
                  "Test AP",
                  "Precision",
                  "Recall",
                  "Test cost",
                ].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(study.models).map(([name, m]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{m.validation.ap.toFixed(4)}</td>
                  <td>{num(m.validation.cost)}</td>
                  <td>{m.test.pr_auc.toFixed(4)}</td>
                  <td>{pct(m.test.precision)}</td>
                  <td>{pct(m.test.recall)}</td>
                  <td>{num(m.test.cost)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          IEEE-CIS study · 5 units per false alarm and 100 per miss. Behavior
          variants add nine history features. Tuned variants and CatBoost use
          all 33 features.
        </p>
      </article>
    </>
  );
}
