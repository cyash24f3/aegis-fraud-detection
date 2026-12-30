import { useState } from "react";
import { Bucket, clock, day, dollars, num, pct } from "./data";

type Metric = "count" | "amount" | "review";
type Props = {
  series: Bucket[];
  hours: string;
  pinned: number | null;
  pin: (ts: number | null) => void;
};
const metrics: [Metric, string][] = [
  ["count", "Transactions"],
  ["amount", "Volume"],
  ["review", "Flagged for review"],
];
const format = (key: Metric, n: number) =>
  key === "amount" ? dollars(n, 0) : num(n);

function Distribution({ series }: { series: Bucket[] }) {
  const n = series.reduce((a, b) => a + b.count, 0),
    low = series.reduce((a, b) => a + b.low, 0),
    high = series.reduce((a, b) => a + b.high, 0);
  const avg = series.reduce((a, b) => a + b.count * b.risk, 0) / (n || 1);
  const bands = [
    ["Low", "< 2%", low],
    ["Medium", "2 – 10%", n - low - high],
    ["High", "≥ 10%", high],
  ] as const;
  const stop1 = Math.round((low * 80) / (n || 1)),
    stop2 = Math.round(((n - high) * 80) / (n || 1));
  return (
    <article className="distribution">
      <h2>Risk distribution</h2>
      <div className="gauge">
        <svg
          viewBox="0 0 300 156"
          role="img"
          aria-label="Share of transactions by risk band"
        >
          {Array.from({ length: 80 }, (_, i) => (
            <path
              key={i}
              d="M 6 150 H 39"
              transform={"rotate(" + ((i + 0.5) * 180) / 80 + " 150 150)"}
              strokeWidth="3.6"
              className={
                !n ? "empty" : i < stop1 ? "low" : i < stop2 ? "medium" : "high"
              }
            />
          ))}
        </svg>
        <div>
          <strong>{n ? pct(avg) : "—"}</strong>
          <span>Average risk</span>
        </div>
      </div>
      <div className="bands">
        {bands.map(([title, range, value], i) => (
          <div key={title} className="band">
            <span>
              <i className={["low", "medium", "high"][i]} />
              {title}
            </span>
            <small>{range}</small>
            <b>{num(value)}</b>
            <span>{pct(value / (n || 1), 1)}</span>
          </div>
        ))}
      </div>
    </article>
  );
}

// Monotone cubic interpolation keeps local peaks on the measured samples.
function curve(points: number[]) {
  const dx = 1000 / (points.length - 1);
  const slopes = points.map((value, i) => {
    const prev = value - points[i - 1],
      next = points[i + 1] - value;
    if (i === 0) return next;
    if (i === points.length - 1) return prev;
    return prev * next <= 0 ? 0 : (2 * prev * next) / (prev + next);
  });
  return points
    .map((y, i) =>
      i
        ? `C ${(i - 2 / 3) * dx} ${points[i - 1] + slopes[i - 1] / 3} ${(i - 1 / 3) * dx} ${y - slopes[i] / 3} ${i * dx} ${y}`
        : `M0 ${y}`,
    )
    .join(" ");
}
function Activity({ series, hours, pinned, pin }: Props) {
  const [metric, choose] = useState<Metric>("count"),
    [hover, focus] = useState<number | null>(null);
  const values = series.map((b) => b[metric]);
  const peak = Math.max(1, ...values);
  const base = 10 ** Math.floor(Math.log10(peak / 4));
  const step = Math.max(1, Math.ceil(peak / 4 / base) * base);
  const max = step * 4;
  const path = curve(values.map((n) => 200 - (200 * n) / max));
  const selected =
    pinned === null
      ? -1
      : series.findIndex(
          (b) => pinned >= b.ts && pinned < b.ts + Number(hours) * 150,
        );
  const idx =
    hover ?? (selected >= 0 ? selected : values.indexOf(Math.max(...values)));
  const active = series[idx];
  const x = (idx * 100) / (series.length - 1),
    y = 100 - (values[idx] * 100) / max;
  const label = (ts: number) =>
    hours === "168"
      ? "D" + Math.floor(ts / 86400) + " " + clock(ts).slice(0, 2) + "h"
      : clock(ts).slice(0, 5);

  return (
    <article className="activity">
      <div className="metrics">
        {metrics.map(([key, name]) => (
          <button
            key={key}
            aria-pressed={metric === key}
            onClick={() => choose(key)}
          >
            <span>{name}</span>
            <strong>
              {format(
                key,
                series.reduce((a, b) => a + b[key], 0),
              )}
            </strong>
          </button>
        ))}
      </div>
      <div className="chartBody">
        <div className="chartLegend row">
          <span>
            <em />
            {metric === "review"
              ? "Flagged"
              : metric === "count"
                ? "All transactions"
                : "Volume (USD)"}
          </span>
          {metric === "count" && (
            <span>
              <em className="barKey" />
              Flagged
            </span>
          )}
          <small>
            {hours === "24"
              ? "Hourly"
              : hours === "168"
                ? "7 hours"
                : "150 seconds"}
          </small>
        </div>
        <div className={"timeline " + metric} onMouseLeave={() => focus(null)}>
          {[0, 1, 2, 3, 4].map((i) => (
            <div className="guide" key={i} style={{ bottom: i * 25 + "%" }}>
              <span>
                {metric === "amount" && i * step >= 1000
                  ? "$" + (i * step) / 1000 + "k"
                  : format(metric, i * step)}
              </span>
            </div>
          ))}
          <svg viewBox="0 0 1000 200" preserveAspectRatio="none" aria-hidden>
            <defs>
              <linearGradient id="wash" x1="0" y1="0" x2="0" y2="1">
                <stop stopColor="#ff6735" stopOpacity=".21" />
                <stop offset="1" stopColor="#ff6735" stopOpacity=".02" />
              </linearGradient>
            </defs>
            <path d={path + " V200 H0Z"} fill="url(#wash)" />
            {metric === "count" &&
              series.map((b, i) => (
                <rect
                  key={i}
                  x={(i * 1000) / 23 - 6}
                  width={12}
                  y={200 - (b.review * 200) / max}
                  height={(b.review * 200) / max}
                  rx={2}
                  fill="#939c9b"
                />
              ))}
            <path
              d={path}
              fill="none"
              stroke="#ed5224"
              strokeWidth="2.5"
              vectorEffect="non-scaling-stroke"
            />
          </svg>
          <div className="marker" style={{ left: x + "%", top: y + "%" }} />
          <div className="guideLine" style={{ left: x + "%" }} />
          <div
            className="tip"
            style={{ left: `clamp(61px, ${x}%, 100% - 61px)`, top: y + "%" }}
          >
            <span>
              {hover === null && selected < 0
                ? "Peak"
                : clock(active.ts).slice(0, 5)}
            </span>
            {format(metric, active[metric])}
          </div>
          <div className="targets">
            {series.map((b, i) => (
              <button
                key={i}
                title={
                  day(b.ts) + " · " + clock(b.ts) + " · Filter transactions"
                }
                aria-label={
                  "Filter " +
                  day(b.ts) +
                  " " +
                  clock(b.ts) +
                  ", " +
                  format(metric, b[metric])
                }
                aria-pressed={i === selected}
                onMouseEnter={() => focus(i)}
                onFocus={() => focus(i)}
                onBlur={() => focus(null)}
                onClick={() => pin(i === selected ? null : b.ts)}
              />
            ))}
          </div>
          <div className="ticks">
            {series.map((b, i) =>
              i % 4 === 0 || i === 23 ? (
                <span key={i} style={{ left: (i * 100) / 23 + "%" }}>
                  {label(b.ts)}
                </span>
              ) : null,
            )}
          </div>
        </div>
      </div>
    </article>
  );
}
export function Overview(props: Props) {
  return (
    <section className="charts">
      <Activity {...props} />
      <Distribution series={props.series} />
    </section>
  );
}
