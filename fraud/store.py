import json
import os
import threading
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
import redis
from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    case,
    create_engine,
    func,
    literal,
    select,
    text,
)

from .features import DAY, MONTH, WEEK, assemble_vector, entity_keys

metadata = MetaData()
events = Table(
    "transactions",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("entity", String(64), nullable=False),
    Column("card", String(64), nullable=False),
    Column("address", String(64), nullable=False),
    Column("email_domain", String(64), nullable=False),
    Column("ts", BigInteger, nullable=False, index=True),
    Column("amount", Float, nullable=False),
    Column("network", String(32), nullable=False),
    Column("product", String(1), nullable=False),
    Column("decision", String(12), nullable=False),
    Column("risk", Float, nullable=False),
    Column("version", String(64), nullable=False),
    Column("payload", JSON, nullable=False),
    Column("features", JSON, nullable=False),
    Column("result", JSON, nullable=False),
)
Index("history", events.c.entity, events.c.ts)
Index("idx_card_ts", events.c.card, events.c.ts)
Index("idx_addr_ts", events.c.address, events.c.ts)
Index("idx_email_ts", events.c.email_domain, events.c.ts)
Index("idx_amount_ts", events.c.amount, events.c.ts)

feedback = Table(
    "feedback",
    metadata,
    Column("event_id", String(64), ForeignKey("transactions.id"), primary_key=True),
    Column("fraud", Integer, nullable=False),
    Column("reported_ts", BigInteger, nullable=False, index=True),
    Column("source", String(32), nullable=False),
)

c = events.c
fc = feedback.c
summary = [c.id, c.ts, c.amount, c.network, c.product, c.decision, c.risk, c.version]


def record(tx, x, result):
    card, address, email_domain = entity_keys(tx)
    return {
        **{k: tx[k] for k in ("id", "ts", "amount", "network", "product", "entity")},
        "card": card,
        "address": address,
        "email_domain": email_domain,
        **{k: result[k] for k in ("decision", "risk", "version")},
        "payload": tx,
        "features": x,
        "result": result,
    }


def detail(row, outcome=None):
    out = {**row["payload"], **row["result"], "features": row["features"]}
    if outcome is not None:
        out["feedback"] = outcome
    return out


class Conflict(ValueError):
    pass


class NotFound(LookupError):
    pass


class InvalidFeedback(ValueError):
    pass


def existing(data, tx):
    if data["payload"] != tx:
        raise Conflict("ID already exists with a different payload")
    return detail(data)


def _format_feedback(event_id, tx_ts, decision, risk, fraud, reported_ts, source):
    return {
        "id": event_id,
        "fraud": bool(fraud),
        "reported_ts": int(reported_ts),
        "tx_ts": int(tx_ts),
        "delay_days": round((reported_ts - tx_ts) / DAY, 2),
        "source": source,
        "decision": decision,
        "risk": float(risk),
    }


class Store:
    def __init__(self, url=None, cache=None):
        self.db = create_engine(
            url or os.getenv("DATABASE_URL", "sqlite:///risk.db"), pool_pre_ping=True
        )
        self.local = self.db.dialect.name == "sqlite"
        self.lock = threading.Lock()
        self.cache = (
            redis.from_url(cache, socket_connect_timeout=0.2, socket_timeout=0.2) if cache else None
        )
        if "mode=ro" not in str(self.db.url):
            metadata.create_all(self.db)

    def _features(self, conn, tx):
        t = tx["ts"]
        t24, t7, t30 = t - DAY, t - WEEK, t - MONTH
        card, addr, em = entity_keys(tx)

        past_entity = conn.execute(
            select(c.ts, c.amount)
            .where(c.entity == tx["entity"], c.ts >= t30, c.ts < t)
            .order_by(c.ts)
        ).all()

        ac24, ac7, ac30, amt_max, amt_cards_24, amt_cards_7 = conn.execute(
            select(
                func.coalesce(func.sum(case((c.ts >= t24, 1), else_=0)), 0),
                func.coalesce(func.sum(case((c.ts >= t7, 1), else_=0)), 0),
                func.count(),
                func.max(c.ts),
                func.count(func.distinct(case((c.ts >= t24, c.card)))),
                func.count(func.distinct(case((c.ts >= t7, c.card)))),
            ).where(c.amount == tx["amount"], c.ts >= t30, c.ts < t)
        ).one()

        cc7, cc30, card_max, card_addrs, card_emails, card_prods = conn.execute(
            select(
                func.coalesce(func.sum(case((c.ts >= t7, 1), else_=0)), 0),
                func.count(),
                func.max(c.ts),
                func.count(func.distinct(case((c.address != "missing", c.address)))),
                func.count(func.distinct(case((c.email_domain != "missing", c.email_domain)))),
                func.count(func.distinct(c.product)),
            ).where(c.card == card, c.ts >= t30, c.ts < t)
        ).one()

        if addr != "missing":
            ad7_cnt, ad7_cards, ad30_cards, ae7_cards, ae30_cards = conn.execute(
                select(
                    func.coalesce(func.sum(case((c.ts >= t7, 1), else_=0)), 0),
                    func.count(func.distinct(case((c.ts >= t7, c.card)))),
                    func.count(func.distinct(c.card)),
                    func.count(
                        func.distinct(case(((c.email_domain == em) & (c.ts >= t7), c.card)))
                    )
                    if em != "missing"
                    else literal(0),
                    func.count(func.distinct(case((c.email_domain == em, c.card))))
                    if em != "missing"
                    else literal(0),
                ).where(c.address == addr, c.ts >= t30, c.ts < t)
            ).one()
        else:
            ad7_cnt = ad7_cards = ad30_cards = ae7_cards = ae30_cards = 0

        if em != "missing":
            em7_cnt, em7_cards = conn.execute(
                select(func.count(), func.count(func.distinct(c.card))).where(
                    c.email_domain == em, c.ts >= t7, c.ts < t
                )
            ).one()
        else:
            em7_cnt = em7_cards = 0

        cross = {
            "amount_count_24h": int(ac24),
            "amount_count_7d": int(ac7),
            "amount_count_30d": int(ac30),
            "amount_gap_hours": (t - amt_max) / 3600.0 if ac30 and amt_max is not None else -1.0,
            "amount_distinct_cards_24h": int(amt_cards_24),
            "amount_distinct_cards_7d": int(amt_cards_7),
            "card_count_7d": int(cc7),
            "card_count_30d": int(cc30),
            "card_gap_hours": (t - card_max) / 3600.0 if cc30 and card_max is not None else -1.0,
            "card_distinct_addrs_30d": int(card_addrs),
            "card_distinct_emails_30d": int(card_emails),
            "card_distinct_products_30d": int(card_prods),
            "addr_distinct_cards_7d": int(ad7_cards),
            "addr_distinct_cards_30d": int(ad30_cards),
            "addr_card_density_7d": ad7_cards / ad7_cnt if ad7_cnt else 0.0,
            "addr_email_distinct_cards_7d": int(ae7_cards),
            "addr_email_distinct_cards_30d": int(ae30_cards),
            "email_card_density_7d": em7_cards / em7_cnt if em7_cnt else 0.0,
        }
        return assemble_vector(tx, past_entity, cross)

    def preview(self, tx, model):
        with self.db.connect() as conn:
            x = self._features(conn, tx)
        return detail(record(tx, x, model.score(x)))

    def score(self, tx, model):
        key = "aegis:event:" + tx["id"]
        if self.cache:
            try:
                hit = self.cache.get(key)
                if hit:
                    return existing(json.loads(hit), tx), False
            except redis.RedisError:
                pass
        with self.lock if self.local else nullcontext(), self.db.begin() as conn:
            if not self.local:
                # Serialize requests sharing either id or proxy, even across workers.
                for domain, value in enumerate([tx["id"], tx["entity"]]):
                    conn.execute(
                        text("SELECT pg_advisory_xact_lock(:domain,hashtext(:v))"),
                        {"domain": domain, "v": value},
                    )
            prev = conn.execute(select(events).where(c.id == tx["id"])).mappings().first()
            if prev:
                return existing(prev, tx), False
            latest = conn.scalar(select(func.max(c.ts)).where(c.entity == tx["entity"]))
            if latest is not None and latest > tx["ts"]:
                raise Conflict("Late event for this entity")
            x = self._features(conn, tx)
            data = record(tx, x, model.score(x))
            conn.execute(events.insert(), data)
        if self.cache:
            try:
                self.cache.setex(key, 3600, json.dumps(data))
            except redis.RedisError:
                pass
        return detail(data), True

    def get_feedback(self, event_id, overlay=None):
        if overlay and event_id in overlay:
            return overlay[event_id]
        with self.db.connect() as conn:
            row = (
                conn.execute(
                    select(
                        fc.event_id,
                        c.ts,
                        c.decision,
                        c.risk,
                        fc.fraud,
                        fc.reported_ts,
                        fc.source,
                    )
                    .join(events, fc.event_id == c.id)
                    .where(fc.event_id == event_id)
                )
                .mappings()
                .first()
            )
            if not row:
                return None
            return _format_feedback(
                row["event_id"],
                row["ts"],
                row["decision"],
                row["risk"],
                row["fraud"],
                row["reported_ts"],
                row["source"],
            )

    def validate_feedback(self, item, overlay=None):
        """Validate feedback against a read-only database (used in public demo preview mode)."""
        event_id = item["id"]
        with self.db.connect() as conn:
            tx_row = conn.execute(
                select(c.id, c.ts, c.decision, c.risk).where(c.id == event_id)
            ).mappings().first()
            if not tx_row:
                raise NotFound(f"Transaction {event_id} not found")
            if item["reported_ts"] < tx_row["ts"]:
                raise InvalidFeedback("Outcome timestamp cannot precede transaction timestamp")
            prev = (overlay or {}).get(event_id)
            if prev is None:
                prev_row = conn.execute(
                    select(fc).where(fc.event_id == event_id)
                ).mappings().first()
                if prev_row:
                    prev = _format_feedback(
                        event_id,
                        tx_row["ts"],
                        tx_row["decision"],
                        tx_row["risk"],
                        prev_row["fraud"],
                        prev_row["reported_ts"],
                        prev_row["source"],
                    )
        formatted = _format_feedback(
            event_id,
            tx_row["ts"],
            tx_row["decision"],
            tx_row["risk"],
            int(item["fraud"]),
            item["reported_ts"],
            item["source"],
        )
        if prev is not None:
            same = (
                prev["fraud"] == formatted["fraud"]
                and prev["reported_ts"] == formatted["reported_ts"]
                and prev["source"] == formatted["source"]
            )
            if same:
                return formatted, False
            if not item.get("override", False):
                raise Conflict(
                    "Feedback already recorded for this transaction; set override=true to update"
                )
        return formatted, True

    def record_feedback(self, item):
        event_id = item["id"]
        fraud_val = int(item["fraud"])
        reported_ts = int(item["reported_ts"])
        source = item["source"]
        override = bool(item.get("override", False))
        with self.lock if self.local else nullcontext(), self.db.begin() as conn:
            if not self.local:
                conn.execute(
                    text("SELECT pg_advisory_xact_lock(:domain,hashtext(:v))"),
                    {"domain": 2, "v": event_id},
                )
            tx_row = conn.execute(
                select(c.id, c.ts, c.decision, c.risk).where(c.id == event_id)
            ).mappings().first()
            if not tx_row:
                raise NotFound(f"Transaction {event_id} not found")
            if reported_ts < tx_row["ts"]:
                raise InvalidFeedback("Outcome timestamp cannot precede transaction timestamp")
            prev = conn.execute(select(fc).where(fc.event_id == event_id)).mappings().first()
            if prev:
                same = (
                    prev["fraud"] == fraud_val
                    and prev["reported_ts"] == reported_ts
                    and prev["source"] == source
                )
                if same:
                    return (
                        _format_feedback(
                            event_id,
                            tx_row["ts"],
                            tx_row["decision"],
                            tx_row["risk"],
                            fraud_val,
                            reported_ts,
                            source,
                        ),
                        False,
                    )
                if not override:
                    raise Conflict(
                        "Feedback already recorded for this transaction; set override=true to update"
                    )
                conn.execute(
                    feedback.update()
                    .where(fc.event_id == event_id)
                    .values(fraud=fraud_val, reported_ts=reported_ts, source=source)
                )
            else:
                conn.execute(
                    feedback.insert(),
                    {
                        "event_id": event_id,
                        "fraud": fraud_val,
                        "reported_ts": reported_ts,
                        "source": source,
                    },
                )
        return (
            _format_feedback(
                event_id,
                tx_row["ts"],
                tx_row["decision"],
                tx_row["risk"],
                fraud_val,
                reported_ts,
                source,
            ),
            True,
        )

    def feedback_metrics(self, fp_cost=5, fn_cost=100, overlay=None):
        with self.db.connect() as conn:
            total_tx = int(conn.scalar(select(func.count()).select_from(events)) or 0)
            day_expr = c.ts // DAY
            day_counts = {
                int(d): int(n)
                for d, n in conn.execute(
                    select(day_expr.label("day"), func.count()).group_by(day_expr)
                ).all()
            }
            joined = conn.execute(
                select(
                    fc.event_id,
                    c.ts,
                    c.decision,
                    c.risk,
                    fc.fraud,
                    fc.reported_ts,
                    fc.source,
                ).join(events, fc.event_id == c.id)
            ).mappings().all()

        records = {
            r["event_id"]: {
                "ts": int(r["ts"]),
                "decision": r["decision"],
                "risk": float(r["risk"]),
                "fraud": int(r["fraud"]),
                "reported_ts": int(r["reported_ts"]),
                "source": r["source"],
            }
            for r in joined
        }
        if overlay:
            for eid, item in overlay.items():
                records[eid] = {
                    "ts": int(item["tx_ts"]),
                    "decision": item["decision"],
                    "risk": float(item["risk"]),
                    "fraud": int(item["fraud"]),
                    "reported_ts": int(item["reported_ts"]),
                    "source": item["source"],
                }

        rows = list(records.values())
        labeled = len(rows)
        tp = sum(1 for r in rows if r["decision"] == "Review" and r["fraud"] == 1)
        fp = sum(1 for r in rows if r["decision"] == "Review" and r["fraud"] == 0)
        fn = sum(1 for r in rows if r["decision"] != "Review" and r["fraud"] == 1)
        tn = sum(1 for r in rows if r["decision"] != "Review" and r["fraud"] == 0)
        delays = [(r["reported_ts"] - r["ts"]) / DAY for r in rows]

        by_source = defaultdict(lambda: {"count": 0, "frauds": 0, "delays": []})
        by_day = defaultdict(list)
        delay_buckets = {
            "0-7d": [],
            "7-30d": [],
            "30-60d": [],
            "60-90d+": [],
        }

        for r, d in zip(rows, delays, strict=True):
            src = by_source[r["source"]]
            src["count"] += 1
            src["frauds"] += r["fraud"]
            src["delays"].append(d)
            by_day[r["ts"] // DAY].append((r, d))
            if d < 7:
                delay_buckets["0-7d"].append(r)
            elif d < 30:
                delay_buckets["7-30d"].append(r)
            elif d < 60:
                delay_buckets["30-60d"].append(r)
            else:
                delay_buckets["60-90d+"].append(r)

        def summarize_group(group):
            g_tp = sum(1 for r in group if r["decision"] == "Review" and r["fraud"] == 1)
            g_fp = sum(1 for r in group if r["decision"] == "Review" and r["fraud"] == 0)
            g_fn = sum(1 for r in group if r["decision"] != "Review" and r["fraud"] == 1)
            g_frauds = g_tp + g_fn
            g_rev = g_tp + g_fp
            return {
                "labeled": len(group),
                "frauds": g_frauds,
                "reviewed": g_rev,
                "tp": g_tp,
                "fp": g_fp,
                "fn": g_fn,
                "precision": g_tp / g_rev if g_rev else None,
                "recall": g_tp / g_frauds if g_frauds else None,
            }

        all_days = sorted(set(day_counts) | set(by_day))
        series = []
        for d_num in all_days:
            items = by_day.get(d_num, [])
            day_rows = [r for r, _ in items]
            day_delays = [dl for _, dl in items]
            stats = summarize_group(day_rows)
            tx_in_day = day_counts.get(d_num, len(day_rows))
            series.append(
                {
                    "day": d_num,
                    "transactions": tx_in_day,
                    "coverage": len(day_rows) / tx_in_day if tx_in_day else 0.0,
                    "mean_risk": float(np.mean([r["risk"] for r in day_rows]))
                    if day_rows
                    else None,
                    "realized_rate": stats["frauds"] / len(day_rows) if day_rows else None,
                    "median_delay_days": float(np.median(day_delays)) if day_delays else None,
                    **stats,
                }
            )

        reviewed = tp + fp
        frauds = tp + fn
        non_frauds = tn + fp
        return {
            "total_transactions": total_tx,
            "labeled": labeled,
            "coverage": labeled / total_tx if total_tx else 0.0,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "realized_precision": tp / reviewed if reviewed else None,
            "realized_recall": tp / frauds if frauds else None,
            "realized_fpr": fp / non_frauds if non_frauds else None,
            "realized_cost": fp * fp_cost + fn * fn_cost,
            "mean_predicted_risk": float(np.mean([r["risk"] for r in rows])) if rows else None,
            "realized_fraud_rate": frauds / labeled if labeled else None,
            "median_delay_days": float(np.median(delays)) if delays else None,
            "p95_delay_days": float(np.percentile(delays, 95)) if delays else None,
            "by_source": {
                k: {
                    "count": v["count"],
                    "frauds": v["frauds"],
                    "median_delay_days": round(float(np.median(v["delays"])), 2),
                }
                for k, v in sorted(by_source.items())
            },
            "by_delay_bucket": {k: summarize_group(v) for k, v in delay_buckets.items()},
            "series": series,
        }

    def overview(self, hours):
        with self.db.connect() as conn:
            end = conn.scalar(select(func.max(c.ts))) or 0
            start = end - hours * 3600 + 1
            step = hours * 3600 // 24
            bucket = (c.ts - start) // step
            query = (
                select(
                    bucket.label("i"),
                    func.count(),
                    func.sum(c.amount),
                    func.sum((c.decision == "Review").cast(Integer)),
                    func.sum(c.risk),
                    func.sum((c.risk < 0.02).cast(Integer)),
                    func.sum((c.risk >= 0.1).cast(Integer)),
                )
                .where(c.ts.between(start, end))
                .group_by(bucket)
            )
            series = [
                {
                    "ts": start + i * step,
                    "count": 0,
                    "amount": 0,
                    "review": 0,
                    "risk": 0,
                    "low": 0,
                    "high": 0,
                }
                for i in range(24)
            ]
            for i, n, a, r, p, low, high in conn.execute(query):
                series[int(i)].update(
                    count=n, amount=a, review=int(r), risk=p / n, low=int(low), high=int(high)
                )
            return {"series": series, "end": end}

    def search(self, q, decision, limit, offset, start, end=None):
        where = [c.ts >= start]
        if end is not None:
            where.append(c.ts <= end)
        if q:
            where.append(c.id.contains(q, autoescape=True))
        if decision:
            where.append(c.decision == decision)
        with self.db.connect() as conn:
            total = conn.scalar(select(func.count()).select_from(events).where(*where))
            rows = conn.execute(
                select(*summary)
                .where(*where)
                .order_by(c.ts.desc(), c.id.desc())
                .offset(offset)
                .limit(limit)
            ).mappings()
            return {"total": total, "rows": [dict(r) for r in rows]}
