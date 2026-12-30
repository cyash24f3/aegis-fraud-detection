import { useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { num, pct, useApi } from "./data";

type Queue = {
  reviewed: number;
  precision: number;
  recall: number;
  tp: number;
  fp: number;
  cost: number;
};
type Result = { ap: number; brier: number; queues: Record<string, Queue> };
type Comparison = { baseline: Result; activity: Result; challenger: Result };
type Study = {
  label_delay_days: number;
  fit_days: number;
  calibration_days: number;
  rows: number;
  test_days: number;
  pooled: Comparison;
  folds: (Comparison & { test_start: number; test_end: number })[];
  gate: { passed: boolean; wins_at_5: number };
};
const names = {
  baseline: "24-hour history (24f)",
  activity: "7d/30d + cross-entity (52f)",
  challenger: "+ Delayed confirmed outcomes (61f)",
};

export function Backtest() {
  const [delay, setDelay] = useState("14");
  const { data, error } = useApi<Study>("rolling?delay=" + delay, 0);
  const [budget, choose] = useState("5");
  if (!data) return <article>{error || "Loading rolling backtest…"}</article>;
  const base = data.pooled.baseline.queues[budget];
  const queue = data.pooled.challenger.queues[budget];
  return (
    <article className="table">
      <div className="tableHead spread">
        <h2>Daily review queues (delayed labels)</h2>
        <div className="range" role="group" aria-label="Label delay">
          {["7", "14", "30"].map((d) => (
            <button
              key={d}
              aria-pressed={d === delay}
              onClick={() => setDelay(d)}
            >
              {d}-day delay
            </button>
          ))}
        </div>
        <div className="range" role="group" aria-label="Daily review budget">
          {Object.keys(data.pooled.baseline.queues).map((b) => (
            <button
              key={b}
              aria-pressed={budget === b}
              onClick={() => choose(b)}
            >
              {b}%
            </button>
          ))}
        </div>
      </div>
      {error && <p className="error">{error}</p>}
      {String(data.label_delay_days) !== delay && (
        <p>Showing the previous run until the new report loads.</p>
      )}
      <p>
        Across {num(data.rows)} payments, a {budget}% daily budget gives
        analysts {num(queue.reviewed)} reviews. The batch ranker caught{" "}
        {num(queue.tp)} frauds against {num(base.tp)} for the 24-hour baseline.
        Both used the same daily limits.
      </p>
      <div className="rolling">
        <div className="row spread">
          <b>Precision by test window</b>
          <span>24h baseline / Batch ranker</span>
        </div>
        {data.folds.map((f) => {
          const a = f.baseline.queues[budget].precision,
            b = f.challenger.queues[budget].precision;
          return (
            <div className="period" key={f.test_start}>
              <span>
                Days {f.test_start}–{f.test_end - 1}
              </span>
              <div aria-hidden="true">
                <i style={{ width: pct(a) }} />
                <i style={{ width: pct(b) }} />
              </div>
              <span>
                {pct(a, 1)} / <b>{pct(b, 1)}</b>
              </span>
            </div>
          );
        })}
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                "XGBoost inputs",
                "Precision@K",
                "Recall@K",
                "False alarms",
                "AP",
                "Brier",
                "Cost",
              ].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(Object.keys(names) as (keyof Comparison)[]).map((k) => {
              const m = data.pooled[k],
                q = m.queues[budget];
              return (
                <tr key={k} className={k === "challenger" ? "highlight" : ""}>
                  <td>{names[k]}</td>
                  <td>{pct(q.precision)}</td>
                  <td>{pct(q.recall)}</td>
                  <td>{num(q.fp)}</td>
                  <td>{m.ap.toFixed(4)}</td>
                  <td>{m.brier.toFixed(4)}</td>
                  <td>{num(q.cost)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p>
        Each window uses {data.fit_days} training days, {data.calibration_days}{" "}
        calibration days and a simulated {data.label_delay_days}-day wait for
        labels before {data.test_days} days of testing. The batch ranker{" "}
        {data.gate.passed ? "passed" : "failed"} the offline promotion checks.
        Live scoring uses the 52-feature label-free model.
      </p>
    </article>
  );
}

type MaturityPoint = {
  pr_auc: number;
  brier: number;
  threshold: number;
  mean_predicted_risk: number;
  actual_fraud_rate: number;
  calibration_ratio: number;
  online: Queue;
  queue_5pct: Queue;
};
type MaturityScenario = {
  delay_days: number;
  mature_rows: number;
  naive_censored_frauds: number;
  naive_censored_share: number;
  maturity_aware: MaturityPoint;
  naive_right_censored: MaturityPoint;
};
type MaturityReport = {
  deploy_day: number;
  test_rows: number;
  test_frauds: number;
  features: number;
  scenarios: MaturityScenario[];
};

export function Maturity() {
  const { data, error } = useApi<MaturityReport>("maturity", 0);
  if (!data) return <article>{error || "Loading chargeback maturity study…"}</article>;
  const chartData = data.scenarios.map((s) => ({
    delay: s.delay_days + "d",
    mature_cal: Number(s.maturity_aware.calibration_ratio.toFixed(3)),
    naive_cal: Number(s.naive_right_censored.calibration_ratio.toFixed(3)),
    mature_ap: Number(s.maturity_aware.pr_auc.toFixed(4)),
    naive_ap: Number(s.naive_right_censored.pr_auc.toFixed(4)),
  }));
  return (
    <article className="table">
      <div className="tableHead">
        <h2>Chargeback maturity delay (0–90 days)</h2>
        Holdout of {num(data.test_rows)} events ({num(data.test_frauds)} frauds)
        deployed on Day {data.deploy_day} · Maturity-aware gap training vs naive
        right-censored training
      </div>
      <p>
        Real chargebacks arrive 30–90 days after authorization. Training naively
        up to the deployment date mislabels in-flight frauds as legitimate,
        depressing predicted risk (calibration ratio &lt; 1.0) and inflating
        missed-fraud cost. Excluding the immature window preserves calibration.
      </p>
      <div className="plot" style={{ height: 220, margin: "0 24px 16px" }}>
        <ResponsiveContainer>
          <LineChart
            data={chartData}
            margin={{ top: 8, right: 22, bottom: 10, left: 0 }}
          >
            <CartesianGrid vertical={false} />
            <XAxis dataKey="delay" />
            <YAxis domain={[0, 1.25]} tickFormatter={(v) => v.toFixed(2) + "×"} />
            <Tooltip formatter={(v) => Number(v).toFixed(2) + "×"} />
            <Line
              dataKey="mature_cal"
              stroke="#148268"
              strokeWidth={3}
              name="Maturity-aware calibration"
            />
            <Line
              dataKey="naive_cal"
              stroke="#ed5224"
              strokeWidth={3}
              strokeDasharray="6 4"
              name="Naive right-censored calibration"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                "Chargeback delay",
                "Censored frauds",
                "Mature PR-AUC",
                "Naive PR-AUC",
                "Mature cal. ratio",
                "Naive cal. ratio",
                "Mature cost",
                "Naive cost",
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.scenarios.map((s) => (
              <tr
                key={s.delay_days}
                className={s.delay_days === 30 || s.delay_days === 60 ? "highlight" : ""}
              >
                <td>{s.delay_days} days</td>
                <td>
                  {num(s.naive_censored_frauds)} ({pct(s.naive_censored_share, 1)})
                </td>
                <td>{s.maturity_aware.pr_auc.toFixed(4)}</td>
                <td>{s.naive_right_censored.pr_auc.toFixed(4)}</td>
                <td>{s.maturity_aware.calibration_ratio.toFixed(2)}×</td>
                <td>{s.naive_right_censored.calibration_ratio.toFixed(2)}×</td>
                <td>{num(s.maturity_aware.online.cost)}</td>
                <td>{num(s.naive_right_censored.online.cost)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Calibration ratio is mean predicted probability divided by realized
        holdout fraud rate (1.00× is unbiased). Both strategies use the identical
        52-feature XGBoost architecture and 5:100 FP:FN cost threshold rule.
      </p>
    </article>
  );
}

type Load = {
  seconds: number;
  producer_threads: number;
  consumers: number;
  partitions: number;
  target_per_second: number;
  sent: number;
  committed: number;
  postgres_rows: number;
  drain_seconds: number;
  throughput_including_drain: number;
  producer_to_commit_ms: { p50: number; p95: number; p99: number };
};
export function LoadTests() {
  const { data, error } = useApi<Load[]>("load-tests", 0);
  if (!data?.length) return <article>{error || "Loading benchmark…"}</article>;
  const d = data[0];
  return (
    <article className="table">
      <div className="tableHead">
        <h2>Redpanda load tests</h2>Recorded locally · {d.producer_threads}{" "}
        producers · {d.partitions} partitions · {d.consumers} consumers ·{" "}
        {d.seconds} seconds per run
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                "Offered / s",
                "Processed / s",
                "Sent",
                "Committed",
                "SQL rows",
                "p50",
                "p95",
                "p99",
                "Drain",
              ].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.map((r) => (
              <tr key={r.target_per_second}>
                <td>{r.target_per_second}</td>
                <td>{r.throughput_including_drain.toFixed(1)}</td>
                <td>{num(r.sent)}</td>
                <td>{num(r.committed)}</td>
                <td>{num(r.postgres_rows)}</td>
                {Object.values(r.producer_to_commit_ms).map((n, i) => (
                  <td key={i}>{n.toFixed(1)} ms</td>
                ))}
                <td>{r.drain_seconds.toFixed(2)} s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Latency runs from producer submission through model inference, SHAP,
        database persistence and offset commit. Throughput includes the time
        needed to finish queued work. These figures describe the local test
        machine.
      </p>
    </article>
  );
}
