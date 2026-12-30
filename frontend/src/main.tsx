import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { ArrowUpRight, Plus, Database, BookOpen } from "lucide-react";
import { Bucket, clock, day, Model, useApi, applyPolicy } from "./data";
import { Replay, replayWindow, useReplay } from "./Replay";
import { Overview } from "./Overview";
import { Drawer, Transactions } from "./Transactions";
import { Models, Monitoring } from "./Models";
import "@fontsource-variable/manrope";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import "./style.css";

const pages = ["Overview", "Transactions", "Models", "Monitoring"];
const pageIndex = () =>
  Math.max(
    0,
    pages.findIndex((p) => "#" + p.toLowerCase() === location.hash),
  );
function App() {
  const [page, goto] = useState(pageIndex),
    [hours, range] = useState("24"),
    [tick, refresh] = useState(0),
    [drawer, open] = useState<string | null>(null);
  const replay = useReplay();
  const { play } = replay;
  const [interval, pin] = useState<number | null>(null);
  useEffect(() => {
    const navigate = () => {
      goto(pageIndex());
      play(false);
      open(null);
      pin(null);
      window.scrollTo(0, 0);
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") open(null);
    };
    addEventListener("hashchange", navigate);
    addEventListener("keydown", escape);
    const timer = setInterval(() => refresh((t) => t + 1), 5000);
    return () => {
      removeEventListener("hashchange", navigate);
      removeEventListener("keydown", escape);
      clearInterval(timer);
    };
  }, [play]);
  const { data: snapshot, error } = useApi<{ series: Bucket[]; end: number }>(
    "overview?hours=" + hours,
    tick,
  );
  const report = useApi<Model>("model", tick);
  const cutoff =
    page <= 1 && replay.cursor
      ? report.data?.cutoffs?.[replay.budget]
      : undefined;
  const visible =
    page <= 1 && replay.cursor
      ? replay.events
          .slice(0, replay.cursor)
          .map((tx) => applyPolicy(tx, cutoff))
      : undefined;
  const overview = visible
    ? replayWindow(visible, Number(hours), replay.events.at(-1)?.ts)
    : snapshot;
  const inspect = (id: string) => {
    play(false);
    open(id);
  };
  const ready = overview && report.data && !error && !report.error;
  const step = Number(hours) * 150;
  return (
    <>
      <div className="mast">
        <div className="wrap">
          <a className="logo" href="#overview">
            <img src="/aegis.svg" alt="" width="36" height="34" />
            Aegis
          </a>
          <nav>
            {pages.map((p, i) => (
              <a
                key={p}
                href={"#" + p.toLowerCase()}
                aria-current={page === i ? "page" : undefined}
              >
                {p}
              </a>
            ))}
          </nav>
          <div className="utilities row">
            <a className="health" href="#models">
              <span className={ready ? "online" : ""} />
              {ready
                ? report.data?.model + " online"
                : error || report.error
                  ? "Disconnected"
                  : "Connecting"}
            </a>
            <a
              className="docs row"
              href="/docs"
              target="_blank"
              rel="noreferrer"
            >
              <BookOpen size={16} />
              API docs
              <ArrowUpRight size={14} />
            </a>
          </div>
        </div>
      </div>
      <main className="wrap">
        <header>
          <div>
            <h1>{page === 0 ? "Risk overview" : pages[page]}</h1>
            <div className="subtitle row">
              <Database size={14} />
              {report.data?.demo ? "Synthetic demo" : "IEEE-CIS replay"}
              <span>/</span>
              {overview
                ? day(overview.end) + " · " + clock(overview.end)
                : "Loading…"}
            </div>
          </div>
          <div className="row actions">
            {page === 0 && (
              <div className="range" aria-label="Time range" role="group">
                {[
                  ["1", "1H"],
                  ["24", "24H"],
                  ["168", "7D"],
                ].map(([key, label]) => (
                  <button
                    key={key}
                    aria-pressed={hours === key}
                    onClick={() => {
                      range(key);
                      pin(null);
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>
            )}
            <button
              className="primary"
              disabled={!ready}
              onClick={() => inspect("")}
            >
              <Plus size={17} />
              Score transaction
            </button>
          </div>
        </header>
        {(error || report.error) && (
          <p className="error">{error || report.error}. Retrying…</p>
        )}
        {overview && report.data && (
          <>
            {page <= 1 && report.data.demo && (page === 0 || visible) && (
              <Replay
                cutoffs={report.data.cutoffs}
                replay={replay}
                clear={() => pin(null)}
              />
            )}
            {page === 0 && (
              <Overview
                series={overview.series}
                hours={hours}
                pinned={interval}
                pin={(ts) => {
                  play(false);
                  pin(ts);
                }}
              />
            )}
            {page <= 1 && (
              <Transactions
                key={page + "-" + replay.budget}
                recent={page === 0}
                start={page === 0 ? (interval ?? overview.series[0].ts) : 0}
                end={interval === null ? undefined : interval + step - 1}
                clear={() => pin(null)}
                tick={tick}
                replay={visible}
                inspect={inspect}
              />
            )}
            {page === 2 && <Models model={report.data} />}
            {page === 3 && <Monitoring tick={tick} demo={report.data.demo} />}
            {drawer !== null && (
              <Drawer
                cutoff={cutoff}
                demo={report.data.demo}
                id={drawer}
                now={overview.end}
                close={() => open(null)}
                scored={() => refresh((t) => t + 1)}
              />
            )}
            <footer>
              <span>Aegis / Risk operations</span>
              <a href="#models">
                {report.data.version} <ArrowUpRight size={13} />
              </a>
            </footer>
          </>
        )}
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
