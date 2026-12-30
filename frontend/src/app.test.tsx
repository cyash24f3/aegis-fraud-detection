// @vitest-environment jsdom
import { expect, it, vi } from "vitest";
import { screen, fireEvent, within } from "@testing-library/react";

it("renders the replay, opens explanations, scores an event and filters the ledger", async () => {
  document.body.innerHTML = '<div id="root"></div>';
  vi.stubGlobal("scrollTo", vi.fn());
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  const tx = {
    id: "1234",
    version: "v1",
    ts: 86400,
    amount: 70,
    risk: 0.19,
    threshold: 0.05,
    decision: "Review",
    network: "visa",
    base: -2,
    contributions: { amount: 1 },
  };
  const series = Array.from({ length: 24 }, (_, i) => ({
    ts: 86400 + i * 3600,
    amount: 70,
    count: 1,
    risk: 0.19,
    review: 1,
    low: 0,
    high: 1,
  }));
  const api = vi.fn(async (url: string, options?: RequestInit) => {
    const path = url.split("?")[0];
    const data: Record<string, unknown> = {
      "/api/transactions": { total: 1, rows: [tx] },
      "/api/transactions/1234": tx,
      "/api/model": { version: "v1", model: "XGBoost" },
      "/api/overview": { end: 172799, series },
      "/api/score": { ...tx, ...JSON.parse(String(options?.body || "{}")) },
    };
    return new Response(JSON.stringify(data[path] || {}));
  });
  vi.stubGlobal("fetch", api);
  await import("./main");
  await screen.findByText("#1234");
  fireEvent.click(screen.getByRole("button", { name: /^Volume/ }));
  expect(screen.getByText("Volume (USD)")).toBeTruthy();
  fireEvent.click(screen.getAllByRole("button", { name: /^Filter Day/ })[0]);
  expect(
    api.mock.calls.some(([path]) => path.includes("start=86400&end=89999")),
  ).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Review" }));
  expect(
    api.mock.calls.some(
      ([path]) =>
        path.includes("start=86400&end=89999") &&
        path.includes("decision=Review"),
    ),
  ).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: /Day 1 · 00:00:00/ }));
  expect(screen.getByText("Recent transactions")).toBeTruthy();
  fireEvent.click(await screen.findByText("#1234"));
  await screen.findByText("Prediction drivers");
  fireEvent.click(screen.getByLabelText("Close"));
  fireEvent.click(screen.getByText("Score transaction"));
  const dialog = screen.getByRole("dialog");
  const entity = within(dialog).getByLabelText(
    "Entity key",
  ) as HTMLInputElement;
  expect(entity.validity.valid).toBe(true);
  fireEvent.click(
    within(dialog).getByRole("button", { name: "Score transaction" }),
  );
  await screen.findByText("Prediction drivers");
  const body = JSON.parse(
    String(api.mock.calls.find(([url]) => url === "/api/score")![1]!.body),
  );
  expect(body).toMatchObject({ ts: 172800, entity: "demo-001", amount: 125 });
  fireEvent.keyDown(window, { key: "Escape" });
  fireEvent.click(screen.getByText("View all"));
  fireEvent.change(await screen.findByLabelText("Decision"), {
    target: { value: "Review" },
  });
  expect(api.mock.calls.some(([url]) => url.includes("decision=Review"))).toBe(
    true,
  );
});
