// @vitest-environment jsdom
import { expect, it, vi, afterEach } from "vitest";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
} from "@testing-library/react";
import { Replay, replayWindow, useReplay } from "./Replay";
import { Capacity } from "./Capacity";
import { applyPolicy, type Tx } from "./data";
import { readFileSync } from "node:fs";

const tx: Tx = {
  id: "1",
  version: "v1",
  network: "visa",
  product: "W",
  amount: 30,
  ts: 86000,
  risk: 0.08,
  decision: "Review",
};
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it("keeps only visible events, includes the left boundary, and recomputes decisions", () => {
  const rows = [tx, { ...tx, ts: 86001 }, { ...tx, ts: 89600, risk: 0.15 }];
  const { series } = replayWindow(
    rows.map((x) => applyPolicy(x, 0.15)),
    1,
  );
  expect(series[0]).toMatchObject({
    count: 1,
    risk: 0.08,
    review: 0,
    amount: 30,
  });
  expect(series[23]).toMatchObject({ count: 1, high: 1, review: 1 });
  expect(series.reduce((sum, x) => sum + x.count, 0)).toBe(2);
  expect(tx.decision).toBe("Review");
});

it("plays a bounded stream, pauses, seeks, changes policy and exits", async () => {
  vi.useFakeTimers();
  const rows = Array.from({ length: 30 }, (_, i) => ({
    ...tx,
    id: String(i),
    ts: tx.ts + i,
  }));
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify(rows))),
  );
  function Harness() {
    const r = useReplay();
    return <Replay replay={r} cutoffs={{ "5": 0.13 }} clear={() => {}} />;
  }
  render(<Harness />);
  await act(async () => {
    fireEvent.click(screen.getByText("Start replay"));
  });
  expect(screen.getByText("1 / 30")).toBeTruthy();
  act(() => vi.advanceTimersByTime(1000));
  expect(screen.getByText("26 / 30")).toBeTruthy();
  fireEvent.click(screen.getByText("Pause"));
  act(() => vi.advanceTimersByTime(3000));
  expect(screen.getByText("26 / 30")).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Review target"), {
    target: { value: "5" },
  });
  expect(screen.getByText(/Simulation/)).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Replay position"), {
    target: { value: "12" },
  });
  fireEvent.change(screen.getByLabelText("Replay speed"), {
    target: { value: "100" },
  });
  expect(screen.getByText("12 / 30")).toBeTruthy();
  fireEvent.click(screen.getByText("Resume"));
  act(() => vi.advanceTimersByTime(2000));
  expect(screen.getByText("30 / 30")).toBeTruthy();
  fireEvent.click(screen.getByLabelText("Rewind"));
  expect(screen.getByText("1 / 30")).toBeTruthy();
  fireEvent.click(screen.getByLabelText("Exit replay"));
  expect(screen.getByText("Start replay")).toBeTruthy();
});

it("distinguishes exact queues from thresholds on the real study", async () => {
  const json = readFileSync("../reports/capacity.json", "utf8");
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(json)),
  );
  render(<Capacity />);
  await screen.findByText("Precision@K");
  expect(screen.getByText(/sends 4,429/)).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Fixed threshold" }));
  expect(screen.getByText(/sends 5,438/)).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "1%" }));
  expect(screen.getByText(/sends 1,163/)).toBeTruthy();
});

it("keeps the weekly buckets aligned with the final event while excluding future rows", () => {
  const last = 691178;
  const first = last - 7 * 86400 + 1;
  const rows = [
    { ...tx, ts: first + 7 * 3600 - 1 },
    { ...tx, ts: first + 7 * 3600 },
    { ...tx, ts: last },
  ];
  const early = replayWindow(rows.slice(0, 1), 168, last);
  expect(early.end).toBe(rows[0].ts);
  expect(early.series[0]).toMatchObject({ ts: first, count: 1 });
  expect(early.series[1].count).toBe(0);
  const completed = replayWindow(rows, 168, last);
  expect(completed.series[0].count).toBe(1);
  expect(completed.series[1].count).toBe(1);
  expect(completed.series[23].count).toBe(1);
  expect(completed).toEqual(replayWindow(rows, 168));
});

it("compares matched rolling periods, 30-day delay, maturity study, and feedback metrics", async () => {
  const { Backtest, LoadTests, Maturity } = await import("./Backtest");
  const { FeedbackMonitor } = await import("./Feedback");
  const report = (name: string) =>
    JSON.parse(readFileSync("../reports/" + name + ".json", "utf8"));
  const fbMetrics = {
    total_transactions: 100,
    labeled: 40,
    coverage: 0.4,
    tp: 6,
    fp: 4,
    tn: 28,
    fn: 2,
    realized_precision: 0.6,
    realized_recall: 0.75,
    realized_fpr: 0.125,
    realized_cost: 220,
    mean_predicted_risk: 0.18,
    realized_fraud_rate: 0.2,
    median_delay_days: 34.5,
    p95_delay_days: 68.0,
    by_source: { chargeback: { count: 8, frauds: 8, median_delay_days: 42.0 } },
    by_delay_bucket: {
      "0-7d": { labeled: 10, frauds: 2, reviewed: 3, tp: 2, fp: 1, fn: 0, precision: 2 / 3, recall: 1.0 },
      "30-60d": { labeled: 30, frauds: 6, reviewed: 7, tp: 4, fp: 3, fn: 2, precision: 4 / 7, recall: 4 / 6 },
    },
    series: [
      {
        day: 1,
        transactions: 50,
        labeled: 40,
        coverage: 0.8,
        frauds: 8,
        reviewed: 10,
        tp: 6,
        fp: 4,
        fn: 2,
        precision: 0.6,
        recall: 0.75,
        mean_risk: 0.18,
        realized_rate: 0.2,
        median_delay_days: 34.5,
      },
    ],
  };
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  vi.stubGlobal(
    "fetch",
    vi.fn(async (path: string) => {
      if (path.includes("load-tests"))
        return new Response(
          JSON.stringify([report("stream-load"), report("stream-stress")]),
        );
      if (path.includes("maturity"))
        return new Response(JSON.stringify(report("maturity")));
      if (path.includes("feedback/metrics"))
        return new Response(JSON.stringify(fbMetrics));
      if (path.endsWith("=7"))
        return new Response(JSON.stringify(report("rolling-7d")));
      if (path.endsWith("=30"))
        return new Response(JSON.stringify(report("rolling-30d")));
      return new Response(JSON.stringify(report("rolling")));
    }),
  );
  render(
    <>
      <Backtest />
      <Maturity />
      <FeedbackMonitor tick={0} />
      <LoadTests />
    </>,
  );
  await screen.findByText("30.66%");
  expect(screen.getByText(/caught 3,153 frauds/)).toBeTruthy();
  fireEvent.click(screen.getByText("1%"));
  expect(screen.getByText("60.50%")).toBeTruthy();
  fireEvent.click(screen.getByText("30-day delay"));
  await screen.findByText(/simulated 30-day wait/);
  expect(screen.getByText(/Chargeback maturity delay/)).toBeTruthy();
  expect(screen.getByText("90 days")).toBeTruthy();
  expect(screen.getByText(/Delayed feedback/)).toBeTruthy();
  expect(screen.getByText("34.5d")).toBeTruthy();
  expect(screen.getByText(/Redpanda load tests/)).toBeTruthy();
  expect(screen.getByText("355.2 ms")).toBeTruthy();
});
