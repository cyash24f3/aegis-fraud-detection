import { useState } from "react";
import {
  ArrowRightLeft,
  Wallet,
  ShieldAlert,
  ChartNoAxesCombined,
} from "lucide-react";
import {
  AreaChart,
  Area,
  CartesianGrid,
  ResponsiveContainer,
  XAxis,
  YAxis,
  Tooltip,
} from "recharts";
import { Bucket, clock, colors, day, dollars, num, pct } from "./data";

function Spark({ values, color }: { values: number[]; color: string }) {
  const low = Math.min(...values),
    range = Math.max(...values) - low || 1;
  const points = values.map((v, i) => [
    (i * 100) / (values.length - 1),
    32 - (v - low) * 28,
  ]);
  const line =
    points.reduce(
      (s, [x, y], i) =>
        i
          ? s +
            " Q" +
            points[i - 1].join(" ") +
            " " +
            (points[i - 1][0] + x) / 2 +
            " " +
            (points[i - 1][1] + y) / 2
          : "M" + x + " " + y,
      "",
    ) +
    " L" +
    points.at(-1)!.join(" ");
  const id = "spark" + color.slice(1);
  return (
    <svg
      className="spark"
      viewBox="0 0 100 40"
      preserveAspectRatio="none"
      aria-hidden
    >
      <defs>
        <linearGradient id={id} x2="0" y2="1">
          <stop stopColor={color} stopOpacity=".23" />
          <stop offset="1" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={line + " V40 H0 Z"} fill={"url(#" + id + ")"} />
      <path
        d={line}
        fill="none"
        stroke={color}
        strokeWidth="2"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function Overview({
  series,
  hours,
}: {
  series: Bucket[];
  hours: string;
}) {
  const [mode, setMode] = useState("Count");
  const sum = (key: keyof Bucket) => series.reduce((n, b) => n + b[key], 0);
  const n = sum("count"),
    low = sum("low"),
    high = sum("high"),
    review = sum("review");
  const avg = series.reduce((a, b) => a + b.count * b.risk, 0) / (n || 1);
  const bands = [low, n - low - high, high];
  const cards = [
    {
      label: "Total transactions",
      value: num(n),
      icon: ArrowRightLeft,
      color: colors[0],
      key: "count",
    },
    {
      label: "Total volume",
      value: dollars(sum("amount"), 0),
      icon: Wallet,
      color: "#139c89",
      key: "amount",
    },
    {
      label: "Flagged for review",
      value: num(review),
      icon: ShieldAlert,
      color: "#e98522",
      key: "review",
    },
    {
      label: "Average risk",
      value: pct(avg),
      icon: ChartNoAxesCombined,
      color: "#357ee5",
      key: "risk",
    },
  ] as const;
  const label = (ts: number) =>
    hours === "168" ? day(ts) : clock(ts).slice(0, 5);
  const volume = mode === "Value";
  return (
    <>
      <section className="cards">
        {cards.map(({ label, value, icon: Icon, color, key }) => (
          <article key={key}>
            <div className="row muted">
              <span
                className="square"
                style={{ color, background: color + "17" }}
              >
                <Icon size={17} />
              </span>
              {label}
            </div>
            <div className="row spread">
              <strong>{value}</strong>
              <Spark values={series.map((b) => b[key])} color={color} />
            </div>
          </article>
        ))}
      </section>
      <section className="charts">
        <article className="activity">
          <div className="row spread">
            <h2>Transaction activity</h2>
            <div className="switch">
              {["Count", "Value"].map((v) => (
                <button
                  key={v}
                  className={mode === v ? "selected" : ""}
                  onClick={() => setMode(v)}
                >
                  {v}
                </button>
              ))}
            </div>
          </div>
          <div className="legend row">
            <span>
              <i />
              {volume ? "Total volume" : "All transactions"}
            </span>
            {!volume && (
              <span>
                <i style={{ background: colors[1] }} />
                Flagged for review
              </span>
            )}
          </div>
          <div className="plot">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart
                data={series}
                margin={{ top: 6, left: 0, right: 10, bottom: 0 }}
              >
                <defs>
                  {colors.slice(0, 2).map((color, i) => (
                    <linearGradient key={color} id={"fill" + i} x2="0" y2="1">
                      <stop stopColor={color} stopOpacity=".24" />
                      <stop offset="1" stopColor={color} stopOpacity=".015" />
                    </linearGradient>
                  ))}
                </defs>
                <CartesianGrid
                  strokeDasharray="4 4"
                  vertical={false}
                  stroke="#e6e9f2"
                />
                <XAxis
                  dataKey="ts"
                  tickFormatter={label}
                  ticks={series
                    .filter((_, i) => i % 4 === 0 || i === 23)
                    .map((b) => b.ts)}
                  axisLine={false}
                  tickLine={false}
                  tickMargin={11}
                  minTickGap={12}
                />
                <YAxis
                  axisLine={false}
                  tickLine={false}
                  width={volume ? 55 : 38}
                  tickMargin={10}
                  allowDecimals={false}
                  tickFormatter={(n) =>
                    volume ? "$" + num(Math.round(n)) : num(n)
                  }
                />
                <Tooltip
                  labelFormatter={(ts) =>
                    day(Number(ts)) + " · " + clock(Number(ts)).slice(0, 5)
                  }
                  formatter={(v) =>
                    volume ? dollars(Number(v)) : num(Number(v))
                  }
                  contentStyle={{
                    borderRadius: 10,
                    fontSize: 12,
                    border: "1px solid #e4e7ef",
                  }}
                />
                <Area
                  type="monotone"
                  dataKey={volume ? "amount" : "count"}
                  name={volume ? "Volume" : "Transactions"}
                  stroke={colors[0]}
                  strokeWidth={2.6}
                  fill="url(#fill0)"
                  isAnimationActive={false}
                />
                {!volume && (
                  <Area
                    type="monotone"
                    dataKey="review"
                    name="Flagged"
                    stroke={colors[1]}
                    strokeWidth={2.3}
                    fill="url(#fill1)"
                    isAnimationActive={false}
                  />
                )}
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </article>
        <article className="distribution">
          <h2>Risk distribution</h2>
          <div className="ring">
            <svg viewBox="0 0 120 120" aria-hidden>
              <circle
                cx="60"
                cy="60"
                r="50"
                stroke="#f1f2f7"
                fill="none"
                strokeWidth="15"
              />
              {bands.map((b, i) => (
                <circle
                  key={i}
                  cx="60"
                  cy="60"
                  r="50"
                  fill="none"
                  stroke={colors[i]}
                  strokeWidth="15"
                  pathLength={100}
                  transform="rotate(-90 60 60)"
                  strokeDasharray={
                    Math.max(0, (b * 100) / (n || 1) - 0.8) + " 100"
                  }
                  strokeDashoffset={
                    (-bands.slice(0, i).reduce((a, x) => a + x, 0) * 100) /
                    (n || 1)
                  }
                />
              ))}
            </svg>
            <div>
              <strong>{num(n)}</strong>
              <small>Transactions</small>
            </div>
          </div>
          {["Low risk", "Medium risk", "High risk"].map((name, i) => (
            <div
              className="band"
              key={name}
              title={["Below 2%", "2% to below 10%", "10% and above"][i]}
            >
              <span>
                <i style={{ background: colors[i] }} />
                {name}
              </span>
              <b>{num(bands[i])}</b>
              <span>{pct(bands[i] / (n || 1), 1)}</span>
            </div>
          ))}
        </article>
      </section>
    </>
  );
}
