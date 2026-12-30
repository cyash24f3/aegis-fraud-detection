import { Backtest, LoadTests, Maturity } from "./Backtest";
import { Capacity } from "./Capacity";
import { FeedbackMonitor } from "./Feedback";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Drift, Model, num, pct, useApi } from "./data";

export function Models({ model: m }: { model: Model }) {
  const test = m.splits.test;
  const score = m.comparison[m.model];
  return (
    <>
      <article>
        <h2>
          {m.model} · {m.version}
        </h2>
        <p>
          Selected by{" "}
          {m.objective === "cost"
            ? "validation cost"
            : "validation average precision"}{" "}
          between the two full-feature boosted trees (52 point-in-time
          multi-horizon &amp; cross-entity features). Review begins at{" "}
          {pct(m.threshold)} probability, minimizing validation cost at{" "}
          {m.fp_cost} units per false alarm and {m.fn_cost} per missed fraud
          {m.review_budget
            ? " with a " + m.review_budget + "% validation review limit"
            : ""}
          .
        </p>
        <div className="splits">
          {Object.entries(m.splits).map(([k, s]) => (
            <div key={k}>
              {k}
              <strong>{num(s.rows)}</strong>
              {pct(s.frauds / s.rows)} fraud
            </div>
          ))}
        </div>
      </article>
      <Backtest />
      <Maturity />
      <Capacity />
      <article className="table">
        <div className="tableHead">
          <h2>Model comparison</h2>Holdout of {num(test.rows)} events · PR-AUC
          uses average precision
        </div>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Model",
                  "Validation AP",
                  "PR-AUC",
                  "ROC-AUC",
                  "Recall",
                  "False positive rate",
                  "Brier",
                  "Cost",
                ].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(m.comparison).map(([k, v]) => (
                <tr key={k} className={k === m.model ? "highlight" : ""}>
                  <td>{k}</td>
                  <td>{v.validation_ap.toFixed(4)}</td>
                  <td>{v.pr_auc.toFixed(4)}</td>
                  <td>{v.roc_auc.toFixed(4)}</td>
                  <td>{pct(v.recall)}</td>
                  <td>{pct(v.fpr)}</td>
                  <td>{v.brier.toFixed(4)}</td>
                  <td>{num(v.cost)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </article>
      <article>
        <h2>Calibration on held-out data</h2>
        <p>
          Observed fraud frequency versus predicted probability in ten
          equal-sized groups. The dashed line shows perfect calibration.
        </p>
        <div className="plot">
          <ResponsiveContainer>
            <LineChart
              data={score.reliability.map(([x, y]) => ({ x, y }))}
              margin={{ top: 8, right: 22, bottom: 10, left: 0 }}
            >
              <CartesianGrid vertical={false} />
              <XAxis
                dataKey="x"
                type="number"
                tickFormatter={(v) => pct(v, 1)}
              />
              <YAxis tickFormatter={(v) => pct(v, 1)} />
              <Tooltip
                formatter={(n) => pct(Number(n))}
                labelFormatter={(n) => pct(Number(n))}
              />
              <Line
                dataKey="x"
                stroke="#a1abbd"
                dot={false}
                strokeDasharray="5 5"
                name="Predicted"
              />
              <Line
                dataKey="y"
                stroke="#ed5224"
                strokeWidth={3}
                name="Observed"
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </article>
    </>
  );
}
export function Monitoring({ tick, demo }: { tick: number; demo?: boolean }) {
  const { data: d, error } = useApi<Drift>("drift", tick);
  return (
    <>
      <FeedbackMonitor tick={tick} />
      <LoadTests />
      {!d?.scores ? (
        <article>{error || d?.state || "Loading…"}</article>
      ) : (
        <article>
          <h2>Feature drift · {pct(d.share, 1)} flagged</h2>
          <p>
            {demo
              ? "Evidently compared the last"
              : "Evidently compares the latest"}{" "}
            {num(d.rows)} {demo ? "synthetic events in this snapshot" : "events"}{" "}
            with the training sample using Jensen–Shannon distance. The tick
            marks the alert threshold of 0.10. Bars extend to 0.25. Last checked{" "}
            {new Date(d.checked).toLocaleString()} · {d.version}
          </p>
          {Object.entries(d.scores)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 24)
            .map(([k, v]) => (
              <div className="driver drift" key={k}>
                <span>{k.replaceAll("_", " ")}</span>
                <div>
                  <div
                    className={v >= 0.1 ? "bad" : "safe"}
                    style={{ width: Math.min(100, v * 400) + "%" }}
                  />
                </div>
                <b>{v.toFixed(4)}</b>
              </div>
            ))}
        </article>
      )}
    </>
  );
}
