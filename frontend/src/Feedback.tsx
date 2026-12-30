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
import { FeedbackMetrics, num, pct, request, useApi } from "./data";

export function FeedbackMonitor({ tick }: { tick: number }) {
  const [bump, setBump] = useState(0);
  const { data, error } = useApi<FeedbackMetrics>(
    "feedback/metrics",
    tick + bump,
  );
  const [txId, setTxId] = useState("");
  const [fraud, setFraud] = useState("true");
  const [source, setSource] = useState("chargeback");
  const [delayDays, setDelayDays] = useState("45");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);

  if (!data) {
    return (
      <article>{error || "Loading delayed feedback metrics…"}</article>
    );
  }

  const chartData = data.series
    .filter((d) => d.labeled > 0)
    .map((d) => ({
      day: "Day " + d.day,
      precision: d.precision === null ? null : Number((d.precision * 100).toFixed(2)),
      recall: d.recall === null ? null : Number((d.recall * 100).toFixed(2)),
      coverage: Number((d.coverage * 100).toFixed(1)),
    }));

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setStatus("");
    try {
      const tx = await request<{ ts: number }>("transactions/" + txId.trim());
      const reportedTs = tx.ts + Math.round(Number(delayDays) * 86400);
      const res = await request<{ id: string; delay_days: number; demo_preview?: boolean }>(
        "feedback",
        {
          id: txId.trim(),
          fraud: fraud === "true",
          reported_ts: reportedTs,
          source,
          override: true,
        },
      );
      setStatus(
        `Recorded ${fraud === "true" ? "fraud" : "legitimate"} (${source}, +${res.delay_days}d) for #${res.id}${res.demo_preview ? " in demo preview" : ""}.`,
      );
      setTxId("");
      setBump((n) => n + 1);
    } catch (err) {
      setStatus((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <article className="table">
      <div className="tableHead spread">
        <div>
          <h2>Delayed feedback &amp; realized performance</h2>
          <span>
            {num(data.labeled)} of {num(data.total_transactions)} transactions
            labeled ({pct(data.coverage, 1)} mature)
            {data.demo ? " · Synthetic delayed outcomes" : ""}
          </span>
        </div>
      </div>

      <div className="kpi-grid">
        <div>
          <span>Realized precision</span>
          <strong>
            {data.realized_precision !== null
              ? pct(data.realized_precision, 1)
              : "—"}
          </strong>
          <small>
            {num(data.tp)} TP · {num(data.fp)} FP
          </small>
        </div>
        <div>
          <span>Realized recall</span>
          <strong>
            {data.realized_recall !== null ? pct(data.realized_recall, 1) : "—"}
          </strong>
          <small>
            {num(data.tp)} caught · {num(data.fn)} missed
          </small>
        </div>
        <div>
          <span>Calibration (pred / actual)</span>
          <strong>
            {data.mean_predicted_risk !== null && data.realized_fraud_rate !== null
              ? `${pct(data.mean_predicted_risk, 2)} / ${pct(data.realized_fraud_rate, 2)}`
              : "—"}
          </strong>
          <small>Realized cost {num(data.realized_cost)}</small>
        </div>
        <div>
          <span>Median label delay</span>
          <strong>
            {data.median_delay_days !== null
              ? `${data.median_delay_days.toFixed(1)}d`
              : "—"}
          </strong>
          <small>
            {data.p95_delay_days !== null
              ? `p95 arrival ${data.p95_delay_days.toFixed(1)}d`
              : "Waiting for outcomes"}
          </small>
        </div>
      </div>

      {chartData.length > 0 && (
        <div className="plot" style={{ height: 220, margin: "4px 24px 16px" }}>
          <ResponsiveContainer>
            <LineChart
              data={chartData}
              margin={{ top: 8, right: 22, bottom: 10, left: 0 }}
            >
              <CartesianGrid vertical={false} />
              <XAxis dataKey="day" />
              <YAxis domain={[0, 100]} tickFormatter={(v) => v + "%"} />
              <Tooltip formatter={(v) => v + "%"} />
              <Line
                dataKey="precision"
                stroke="#ed5224"
                strokeWidth={3}
                name="Realized precision"
                connectNulls
              />
              <Line
                dataKey="recall"
                stroke="#148268"
                strokeWidth={3}
                name="Realized recall"
                connectNulls
              />
              <Line
                dataKey="coverage"
                stroke="#a1abbd"
                strokeDasharray="5 5"
                dot={false}
                name="Label coverage"
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                "Arrival delay cohort",
                "Labeled",
                "Frauds",
                "Reviewed",
                "Realized precision",
                "Realized recall",
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(data.by_delay_bucket).map(([bucket, g]) => (
              <tr key={bucket}>
                <td>{bucket}</td>
                <td>{num(g.labeled)}</td>
                <td>{num(g.frauds)}</td>
                <td>{num(g.reviewed)}</td>
                <td>{g.precision !== null ? pct(g.precision, 1) : "—"}</td>
                <td>{g.recall !== null ? pct(g.recall, 1) : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <form className="inline-feedback" onSubmit={onSubmit}>
        <b>POST /api/feedback</b>
        <input
          aria-label="Feedback transaction ID"
          placeholder="Transaction ID (e.g. DEMO-00010)"
          value={txId}
          onChange={(e) => setTxId(e.target.value)}
          required
        />
        <select
          aria-label="Outcome label"
          value={fraud}
          onChange={(e) => setFraud(e.target.value)}
        >
          <option value="true">Confirmed fraud</option>
          <option value="false">Legitimate / cleared</option>
        </select>
        <select
          aria-label="Outcome source"
          value={source}
          onChange={(e) => setSource(e.target.value)}
        >
          <option value="chargeback">Chargeback</option>
          <option value="analyst_review">Analyst review</option>
          <option value="customer_dispute">Customer dispute</option>
          <option value="cleared">Cleared</option>
        </select>
        <input
          aria-label="Arrival delay days"
          type="number"
          min="0"
          max="365"
          step="1"
          value={delayDays}
          onChange={(e) => setDelayDays(e.target.value)}
          title="Days after transaction"
        />
        <button className="primary" disabled={busy}>
          {busy ? "Saving…" : "Ingest outcome"}
        </button>
      </form>
      {status && <p className="feedback-status">{status}</p>}
    </article>
  );
}
