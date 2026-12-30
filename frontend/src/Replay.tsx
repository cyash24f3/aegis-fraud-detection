import { useEffect, useState } from "react";
import { Pause, Play, RotateCcw, X } from "lucide-react";
import { Bucket, Tx, clock, day, num, pct, request } from "./data";

export function replayWindow(rows: Tx[], hours: number, finalTime?: number) {
  const end = rows[rows.length - 1].ts;
  const step = hours * 150;
  // Keep the full-week axis fixed while events fill the same buckets as the API.
  const axisEnd = hours === 168 && finalTime !== undefined ? finalTime : end;
  const start = axisEnd - 24 * step + 1;
  const series: Bucket[] = Array.from({ length: 24 }, (_, i) => ({
    ts: start + i * step,
    count: 0,
    amount: 0,
    risk: 0,
    review: 0,
    low: 0,
    high: 0,
  }));
  for (const row of rows) {
    if (row.ts < start) continue;
    const bucket = series[Math.floor((row.ts - start) / step)];
    bucket.count++;
    bucket.amount += row.amount;
    bucket.risk += row.risk;
    if (row.decision === "Review") bucket.review++;
    if (row.risk < 0.02) bucket.low++;
    if (row.risk >= 0.1) bucket.high++;
  }
  for (const bucket of series) bucket.risk /= bucket.count || 1;
  return { end, series };
}

export function useReplay() {
  const [events, load] = useState<Tx[]>([]);
  const [cursor, seek] = useState(0);
  const [running, play] = useState(false);
  const [speed, rate] = useState(25);
  const [budget, choose] = useState("");
  const [pending, wait] = useState(false);
  const [error, fail] = useState("");
  const done = cursor === events.length;
  useEffect(() => {
    if (!running || done) return;
    const timer = setInterval(
      () => seek((i) => Math.min(events.length, i + speed)),
      1000,
    );
    return () => clearInterval(timer);
  }, [running, done, speed, events.length]);
  async function start() {
    wait(true);
    fail("");
    try {
      const data = events.length ? events : await request<Tx[]>("replay");
      if (!data.length) throw Error("Replay is empty");
      load(data);
      seek(1);
      play(true);
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait(false);
    }
  }
  return {
    budget,
    choose,
    events,
    cursor,
    seek,
    running: running && !done,
    play,
    speed,
    rate,
    pending,
    error,
    done,
    start,
  };
}

export function Replay({
  replay: r,
  clear,
  cutoffs,
}: {
  cutoffs?: Record<string, number>;
  replay: ReturnType<typeof useReplay>;
  clear: () => void;
}) {
  const { cursor, events, seek, play } = r;
  function move(i: number) {
    clear();
    play(false);
    seek(i);
    if (i === 0) r.choose("");
  }
  if (!cursor)
    return (
      <div className="transport">
        <button
          disabled={r.pending}
          onClick={() => {
            clear();
            r.start();
          }}
        >
          <Play size={15} fill="currentColor" />
          {r.pending ? "Loading…" : "Start replay"}
        </button>
        <span>
          {r.error ||
            "Play seven days of synthetic transactions in event order"}
        </span>
      </div>
    );
  const ts = events[cursor - 1].ts;
  return (
    <div className="transport">
      <button
        onClick={() => {
          clear();
          if (r.done) seek(1);
          play(!r.running);
        }}
      >
        {r.running ? <Pause size={15} /> : <Play size={15} />}
        {r.done ? "Replay again" : r.running ? "Pause" : "Resume"}
      </button>
      <button aria-label="Rewind" onClick={() => move(1)}>
        <RotateCcw size={16} />
      </button>
      <span className="stamp">
        {day(ts)} · {clock(ts)}
      </span>
      <input
        type="range"
        aria-label="Replay position"
        min="1"
        max={events.length}
        value={cursor}
        onChange={(e) => move(Number(e.target.value))}
      />
      <span className="stamp">
        {num(cursor)} / {num(events.length)}
      </span>
      <select
        aria-label="Replay speed"
        value={r.speed}
        onChange={(e) => r.rate(Number(e.target.value))}
      >
        {[1, 5, 25, 100].map((n) => (
          <option value={n} key={n}>
            {n} tx/s
          </option>
        ))}
      </select>
      {cutoffs && (
        <label>
          Review target{" "}
          <select
            aria-label="Review target"
            value={r.budget}
            onChange={(e) => {
              r.choose(e.target.value);
              clear();
            }}
          >
            <option value="">Cost only</option>
            {Object.keys(cutoffs).map((b) => (
              <option value={b} key={b}>
                {b}% · ≥ {pct(cutoffs[b])}
              </option>
            ))}
          </select>
        </label>
      )}
      <button aria-label="Exit replay" onClick={() => move(0)}>
        <X size={17} />
      </button>
      {r.budget && (
        <small>
          Simulation · The target was set on validation data. Actual review
          volume varies. Risk scores are unchanged.
        </small>
      )}
    </div>
  );
}
