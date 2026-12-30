import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowLeftRight,
  ArrowUpRight,
  Boxes,
  CalendarDays,
  ChevronDown,
  CodeXml,
  Database,
  LayoutDashboard,
  Plus,
  Radio,
} from "lucide-react";
import { Bucket, clock, day, Model, useApi } from "./data";
import { Overview } from "./Overview";
import { Drawer, Transactions } from "./Transactions";
import { Models, Monitoring } from "./Models";
import "@fontsource-variable/inter";
import "./style.css";

const pages = [
  ["Overview", LayoutDashboard],
  ["Transactions", ArrowLeftRight],
  ["Models", Boxes],
  ["Monitoring", Activity],
] as const;
const pageIndex = () =>
  Math.max(
    0,
    pages.findIndex(([p]) => "#" + p.toLowerCase() === location.hash),
  );
function App() {
  const [page, goto] = useState(pageIndex),
    [hours, range] = useState("24"),
    [tick, refresh] = useState(0),
    [drawer, open] = useState<string | null>(null);
  useEffect(() => {
    const navigate = () => {
      goto(pageIndex());
      open(null);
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
  }, []);
  const { data: overview, error } = useApi<{ series: Bucket[]; end: number }>(
    "overview?hours=" + hours,
    tick,
  );
  const report = useApi<Model>("model", tick);
  const ready = overview && report.data && !error && !report.error;
  return (
    <>
      <aside>
        <div className="logo">
          <svg viewBox="0 0 40 44" width="36" aria-hidden>
            <path d="M20 1 38 8v12Q36 33 20 43 4 33 2 20V8Z" fill="#9188ff" />
            <path d="M20 1 38 8v12Q36 33 20 43Z" fill="#6654f1" />
            <path d="M8 26 18 11h4l10 15-7-3-5-7-5 7Z" fill="white" />
            <path d="m15 28 5-6 5 6-5 4Z" fill="#ded9ff" />
          </svg>
          Aegis
        </div>
        <div className="eyebrow">Workspace</div>
        <nav>
          {pages.map(([p, Icon], i) => (
            <a
              key={p}
              href={"#" + p.toLowerCase()}
              className={page === i ? "active" : ""}
            >
              <Icon size={19} />
              {p}
            </a>
          ))}
        </nav>
        <div className="bottom">
          <a href="/docs" target="_blank" rel="noreferrer">
            <CodeXml size={18} />
            API docs
            <ArrowUpRight size={15} />
          </a>
          <div className="model">
            <div className="row">
              <Radio size={16} />
              {ready
                ? "System online"
                : error || report.error
                  ? "Disconnected"
                  : "Connecting"}
            </div>
            {report.data && (
              <>
                <b>{report.data.model}</b>
                <small>{report.data.version}</small>
              </>
            )}
          </div>
        </div>
      </aside>
      <main>
        <header>
          <div>
            <h1>{page === 0 ? "Risk overview" : pages[page][0]}</h1>
            <div className="row subtitle">
              <Database size={14} /> IEEE-CIS replay <span>·</span>{" "}
              {overview
                ? day(overview.end) + " at " + clock(overview.end)
                : "Loading…"}
            </div>
          </div>
          <div className="row actions">
            {page === 0 && (
              <label className="row input range">
                <CalendarDays size={16} />
                <select
                  aria-label="Time range"
                  value={hours}
                  onChange={(e) => range(e.target.value)}
                >
                  <option value="1">Last hour</option>
                  <option value="24">Last 24 hours</option>
                  <option value="168">Last 7 days</option>
                </select>
                <ChevronDown size={15} />
              </label>
            )}
            <button
              className="primary"
              disabled={!ready}
              onClick={() => open("")}
            >
              <Plus size={18} />
              Score transaction
            </button>
          </div>
        </header>
        {(error || report.error) && (
          <p className="error">{error || report.error}. Retrying…</p>
        )}
        {overview && report.data && (
          <>
            {page === 0 && <Overview series={overview.series} hours={hours} />}
            {page <= 1 && (
              <Transactions
                key={page}
                recent={page === 0}
                start={page === 0 ? overview.series[0].ts : 0}
                tick={tick}
                inspect={open}
              />
            )}
            {page === 2 && <Models model={report.data} />}
            {page === 3 && <Monitoring tick={tick} />}
            {drawer !== null && (
              <Drawer
                id={drawer}
                now={overview.end}
                close={() => open(null)}
                scored={() => refresh((t) => t + 1)}
              />
            )}
          </>
        )}
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
