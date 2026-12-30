import { useState, useEffect, useRef } from "react";
import {
  ArrowRight,
  Check,
  Flag,
  Clock3,
  ChevronLeft,
  ChevronRight,
  Search,
  SlidersHorizontal,
  X,
  ScanLine,
} from "lucide-react";
import {
  clock,
  day,
  Detail,
  FeedbackOutcome,
  applyPolicy,
  dollars,
  network,
  num,
  pct,
  request,
  Tx,
  useApi,
} from "./data";

function Decision({ tx }: { tx: Tx }) {
  return (
    <span className={"pill " + tx.decision}>
      {tx.decision === "Review" ? <Flag size={13} /> : <Check size={14} />}
      {tx.decision === "Review" ? "Review" : "Approved"}
    </span>
  );
}

export function Transactions({
  recent,
  replay,
  start,
  end,
  clear,
  tick,
  inspect,
}: {
  recent: boolean;
  replay?: Tx[];
  end?: number;
  clear: () => void;
  start: number;
  tick: number;
  inspect: (id: string) => void;
}) {
  const [query, search] = useState(""),
    [filter, set] = useState(""),
    [offset, move] = useState(0);
  const limit = recent ? 6 : 15;
  useEffect(() => move(0), [end, replay?.length]);
  const { data: remote, error } = useApi<{ rows: Tx[]; total: number }>(
    replay
      ? null
      : `transactions?start=${start}${end === undefined ? "" : "&end=" + end}&limit=${limit}&q=${encodeURIComponent(query)}&decision=${filter}&offset=${offset}`,
    tick,
  );
  const matches = replay
    ?.filter(
      (tx) =>
        tx.ts >= start &&
        (end === undefined || tx.ts <= end) &&
        (!filter || tx.decision === filter) &&
        tx.id.toLowerCase().includes(query.toLowerCase()),
    )
    .reverse();
  const data = matches
    ? { rows: matches.slice(offset, offset + limit), total: matches.length }
    : remote;
  return (
    <article className="table ledger">
      <div className="row spread tableHead">
        {recent ? (
          <div className="row feed">
            <h2>
              {end === undefined
                ? "Recent transactions"
                : "Selected transactions"}
            </h2>
            {end !== undefined && (
              <button className="clear row" onClick={clear}>
                <Clock3 size={14} />
                {day(start)} · {clock(start)} – {clock(end)}
                <X size={14} />
              </button>
            )}
          </div>
        ) : (
          <div className="row input">
            <Search size={16} />
            <input
              aria-label="Search by ID"
              maxLength={64}
              placeholder="Search transaction ID"
              value={query}
              onChange={(e) => {
                search(e.target.value);
                move(0);
              }}
            />
          </div>
        )}
        <div className="row tools">
          {recent ? (
            <>
              <div className="filter">
                {[
                  ["", "All"],
                  ["Review", "Review"],
                  ["Approve", "Approved"],
                ].map(([key, label]) => (
                  <button
                    key={key}
                    aria-pressed={filter === key}
                    onClick={() => {
                      set(key);
                      move(0);
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <a href="#transactions">
                View all <ArrowRight size={15} />
              </a>
            </>
          ) : (
            <label className="row input">
              <SlidersHorizontal size={15} />
              <select
                aria-label="Decision"
                value={filter}
                onChange={(e) => {
                  set(e.target.value);
                  move(0);
                }}
              >
                <option value="">All decisions</option>
                <option value="Review">Review</option>
                <option value="Approve">Approved</option>
              </select>
            </label>
          )}
        </div>
      </div>
      {error && <p className="error">{error}</p>}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                "Transaction ID",
                "Event time",
                "Card network",
                "Amount",
                "Risk score",
                "Decision",
                "",
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data?.rows.map((tx) => (
              <tr className="click" key={tx.id} onClick={() => inspect(tx.id)}>
                <td>
                  <button className="id" title={tx.id}>
                    #{tx.id}
                  </button>
                </td>
                <td>
                  {!recent && day(tx.ts) + " · "}
                  {clock(tx.ts)}
                </td>
                <td>
                  <span className={"card " + tx.network}>
                    {tx.network === "visa"
                      ? "VISA"
                      : tx.network === "mastercard"
                        ? ""
                        : tx.network === "american express"
                          ? "AMEX"
                          : tx.network === "discover"
                            ? "DISC"
                            : "—"}
                  </span>{" "}
                  {network(tx.network)}
                </td>
                <td>
                  <b>{dollars(tx.amount)}</b>
                </td>
                <td>
                  <div
                    className="risk"
                    title="One segment per percentage point, up to 10%"
                  >
                    <span>
                      <span
                        className={
                          tx.risk >= 0.1
                            ? "bad"
                            : tx.risk >= 0.02
                              ? "warn"
                              : "safe"
                        }
                        style={{
                          width:
                            Math.min(100, Math.ceil(tx.risk * 100) * 10) + "%",
                        }}
                      />
                    </span>
                    {pct(tx.risk)}
                  </div>
                </td>
                <td>
                  <Decision tx={tx} />
                </td>
                <td>
                  <ChevronRight size={16} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!data?.rows.length && (
        <p>{data ? "No matching transactions" : "Loading transactions…"}</p>
      )}
      {(!recent || end !== undefined) && data && (
        <div className="row spread tableHead">
          <span>{num(data.total)} transactions</span>
          <div className="row">
            <button
              disabled={!offset}
              onClick={() => move(offset - limit)}
              aria-label="Previous"
            >
              <ChevronLeft size={16} />
            </button>
            Page {offset / limit + 1}
            <button
              disabled={offset + limit >= data.total}
              onClick={() => move(offset + limit)}
              aria-label="Next"
            >
              <ChevronRight size={16} />
            </button>
          </div>
        </div>
      )}
    </article>
  );
}

export function Drawer({
  cutoff,
  demo,
  id,
  now,
  close,
  scored,
}: {
  cutoff?: number;
  demo?: boolean;
  id: string;
  now: number;
  close: () => void;
  scored: () => void;
}) {
  const { data, error } = useApi<Detail>(
    id ? "transactions/" + id : "health",
    0,
  );
  const [result, set] = useState<Detail>(),
    [busy, wait] = useState(false),
    [failure, fail] = useState(""),
    [outcome, setOutcome] = useState<FeedbackOutcome | null>(null),
    [fbBusy, setFbBusy] = useState(false);
  const original = id ? data : result;
  const tx = original && applyPolicy(original, cutoff);
  const recordedOutcome = outcome ?? tx?.feedback ?? null;
  const values = Object.entries(tx?.contributions || {})
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 14);
  const panel = useRef<HTMLElement>(null);
  useEffect(() => {
    const previous = document.activeElement;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    panel.current?.querySelector("button")?.focus();
    return () => {
      document.body.style.overflow = overflow;
      if (previous instanceof HTMLElement) previous.focus();
    };
  }, []);
  const [ref] = useState(() => "TX-" + crypto.randomUUID().slice(0, 8));
  return (
    <div className="overlay" onClick={close}>
      <article
        className="drawer"
        ref={panel}
        onKeyDown={(e) => {
          if (e.key !== "Tab") return;
          const items = e.currentTarget.querySelectorAll<HTMLElement>(
            "button:not([disabled]),input,select",
          );
          if (e.shiftKey && document.activeElement === items[0]) {
            e.preventDefault();
            items[items.length - 1]?.focus();
          } else if (
            !e.shiftKey &&
            document.activeElement === items[items.length - 1]
          ) {
            e.preventDefault();
            items[0]?.focus();
          }
        }}
        role="dialog"
        aria-modal="true"
        aria-label="Transaction"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="row spread">
          <h2>{tx || id ? "Transaction details" : "Score transaction"}</h2>
          <button onClick={close} aria-label="Close">
            <X size={19} />
          </button>
        </div>
        {(failure || error) && <p className="error">{failure || error}</p>}
        {tx ? (
          <>
            <p>
              #{tx.id} · {day(tx.ts)} · {clock(tx.ts)}
            </p>
            <div className="result">
              <Decision tx={tx} />
              <strong>{pct(tx.risk)}</strong>Calibrated fraud probability
              <p>
                {cutoff !== undefined ? "Simulated review" : "Review"} at{" "}
                {pct(tx.threshold)} or higher
              </p>
            </div>
            <dl>
              {Object.entries({
                Amount: dollars(tx.amount),
                Network: network(tx.network),
                Product: tx.product,
                "Entity proxy": tx.entity,
                "Model version": tx.version,
              }).map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{v}</dd>
                </div>
              ))}
            </dl>
            {id && (
              <div className="feedback-box">
                <div className="row spread">
                  <b>Delayed outcome</b>
                  {recordedOutcome ? (
                    <span
                      className={
                        "pill " + (recordedOutcome.fraud ? "Review" : "Approve")
                      }
                    >
                      {recordedOutcome.fraud ? "Confirmed fraud" : "Legitimate"}{" "}
                      · +{recordedOutcome.delay_days}d (
                      {recordedOutcome.source.replaceAll("_", " ")})
                    </span>
                  ) : (
                    <span>Pending chargeback maturity</span>
                  )}
                </div>
                <div className="row">
                  <button
                    type="button"
                    className="mini-btn"
                    disabled={fbBusy}
                    onClick={async () => {
                      setFbBusy(true);
                      fail("");
                      try {
                        setOutcome(
                          await request<FeedbackOutcome>("feedback", {
                            id: tx.id,
                            fraud: true,
                            reported_ts: tx.ts + 35 * 86400,
                            source: "chargeback",
                            override: true,
                          }),
                        );
                        scored();
                      } catch (e) {
                        fail((e as Error).message);
                      } finally {
                        setFbBusy(false);
                      }
                    }}
                  >
                    Mark chargeback (+35d)
                  </button>
                  <button
                    type="button"
                    className="mini-btn"
                    disabled={fbBusy}
                    onClick={async () => {
                      setFbBusy(true);
                      fail("");
                      try {
                        setOutcome(
                          await request<FeedbackOutcome>("feedback", {
                            id: tx.id,
                            fraud: false,
                            reported_ts: tx.ts + 2 * 86400,
                            source: "analyst_review",
                            override: true,
                          }),
                        );
                        scored();
                      } catch (e) {
                        fail((e as Error).message);
                      } finally {
                        setFbBusy(false);
                      }
                    }}
                  >
                    Mark cleared (+2d)
                  </button>
                </div>
              </div>
            )}
            <h2>Prediction drivers</h2>
            <p>
              TreeSHAP contributions to the raw model score. Orange raises risk
              and green lowers it. Base score {tx.base.toFixed(3)}.
            </p>
            {values.map(([k, v]) => (
              <div className="driver signed" key={k}>
                <span>{k.replaceAll("_", " ")}</span>
                <div>
                  <div
                    className={v > 0 ? "bad" : "safe"}
                    style={{
                      width: Math.abs(v / (values[0][1] || 1)) * 50 + "%",
                    }}
                  />
                </div>
                <b>
                  {v > 0 ? "+" : ""}
                  {v.toFixed(3)}
                </b>
              </div>
            ))}
          </>
        ) : id ? null : (
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              wait(true);
              fail("");
              const fields = Object.fromEntries(new FormData(e.currentTarget));
              try {
                set(
                  await request<Detail>("score", {
                    ...fields,
                    id: ref,
                    ts: now + 1,
                    amount: Number(fields.amount),
                    credit: fields.credit === "credit",
                    address_missing: !!fields.address_missing,
                    mismatch: !!fields.mismatch,
                  }),
                );
                scored();
              } catch (e) {
                fail((e as Error).message);
              } finally {
                wait(false);
              }
            }}
          >
            <p>
              {demo ? (
                "Try a synthetic example. Your inputs are scored without being saved to the ledger. Use a demo entity key and avoid personal information."
              ) : (
                <>
                  Add an event to the replay at {day(now + 1)}, {clock(now + 1)}
                  . Use a pseudonymous entity key to build transaction history.
                </>
              )}
            </p>
            <label>
              Amount (USD)
              <input
                name="amount"
                type="number"
                min=".001"
                max="100000000"
                step=".001"
                required
                defaultValue="125.00"
              />
            </label>
            <label>
              Entity key
              <input
                name="entity"
                pattern={"[a-zA-Z0-9_\\-]{1,64}"}
                required
                defaultValue="demo-001"
              />
            </label>
            {Object.entries({
              network: [
                "visa",
                "mastercard",
                "american express",
                "discover",
                "unknown",
              ],
              product: ["W", "C", "H", "R", "S"],
              credit: ["credit", "debit"],
              email: ["gmail", "other", "missing"],
            }).map(([name, opts]) => (
              <label key={name}>
                {name === "credit"
                  ? "Card type"
                  : name === "email"
                    ? "Purchaser email"
                    : network(name)}
                <select name={name}>
                  {opts.map((o) => (
                    <option key={o} value={o}>
                      {network(o)}
                    </option>
                  ))}
                </select>
              </label>
            ))}
            <label>
              <input name="address_missing" type="checkbox" /> Missing billing
              address
            </label>
            <label>
              <input name="mismatch" type="checkbox" /> Email domains differ
            </label>
            <button className="primary" disabled={busy}>
              <ScanLine size={18} />
              {busy ? "Scoring…" : "Score transaction"}
            </button>
          </form>
        )}
      </article>
    </div>
  );
}
