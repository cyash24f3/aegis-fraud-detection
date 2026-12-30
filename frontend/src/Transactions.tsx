import { useState } from "react";
import {
  ArrowRight,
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
      <i />
      {tx.decision === "Review" ? "Review" : "Approved"}
    </span>
  );
}

export function Transactions({
  recent,
  start,
  tick,
  inspect,
}: {
  recent: boolean;
  start: number;
  tick: number;
  inspect: (id: string) => void;
}) {
  const [query, search] = useState(""),
    [filter, set] = useState(""),
    [offset, move] = useState(0);
  const limit = recent ? 6 : 15;
  const { data, error } = useApi<{ rows: Tx[]; total: number }>(
    `transactions?start=${start}&limit=${limit}&q=${encodeURIComponent(query)}&decision=${filter}&offset=${offset}`,
    tick,
  );
  return (
    <article className="table">
      <div className="row spread tableHead">
        {recent ? (
          <>
            <h2>Recent transactions</h2>
            <a href="#transactions">
              View all <ArrowRight size={15} />
            </a>
          </>
        ) : (
          <>
            <div className="row input">
              <Search size={17} />
              <input
                aria-label="Search by ID"
                placeholder="Search transaction ID"
                value={query}
                onChange={(e) => {
                  search(e.target.value);
                  move(0);
                }}
              />
            </div>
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
          </>
        )}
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
                  <button className="id">#{tx.id}</button>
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
                  <div className="risk">
                    <span>
                      <span
                        className={
                          tx.risk >= 0.1
                            ? "bad"
                            : tx.risk >= 0.02
                              ? "warn"
                              : "safe"
                        }
                        style={{ width: Math.min(100, tx.risk * 100) + "%" }}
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
      {!recent && data && (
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
  id,
  now,
  close,
  scored,
}: {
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
    [failure, fail] = useState("");
  const tx = id ? data : result;
  const values = Object.entries(tx?.contributions || {}).sort(
    (a, b) => Math.abs(b[1]) - Math.abs(a[1]),
  );
  const [ref] = useState(() => "TX-" + crypto.randomUUID().slice(0, 8));
  return (
    <div className="overlay" onClick={close}>
      <article
        className="drawer"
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
              <p>Review at {pct(tx.threshold)} or higher</p>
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
            <h2>Prediction drivers</h2>
            <p>
              TreeSHAP contributions to the raw model score. Pink raises risk
              and teal lowers it. Base score {tx.base.toFixed(3)}.
            </p>
            {values.map(([k, v]) => (
              <div className="driver" key={k}>
                <span>{k.replaceAll("_", " ")}</span>
                <div>
                  <div
                    className={v > 0 ? "bad" : "safe"}
                    style={{
                      width: Math.abs(v / (values[0][1] || 1)) * 100 + "%",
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
              Add an event to the replay at {day(now + 1)}, {clock(now + 1)}.
              Use a pseudonymous entity key to build transaction history.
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
