import json
import os
import threading
from contextlib import nullcontext

import redis
from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    func,
    select,
    text,
)

from .features import DAY, vector

metadata = MetaData()
events = Table(
    "transactions",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("entity", String(64), nullable=False),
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
c = events.c
summary = [c.id, c.ts, c.amount, c.network, c.product, c.decision, c.risk, c.version]


def record(tx, x, result):
    return {
        **{k: tx[k] for k in ("id", "ts", "amount", "network", "product", "entity")},
        **{k: result[k] for k in ("decision", "risk", "version")},
        "payload": tx,
        "features": x,
        "result": result,
    }


def detail(row):
    return {**row["payload"], **row["result"], "features": row["features"]}


class Conflict(ValueError):
    pass


def existing(data, tx):
    if data["payload"] != tx:
        raise Conflict("ID already exists with a different payload")
    return detail(data)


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
        metadata.create_all(self.db)

    def preview(self, tx, model):
        with self.db.connect() as conn:
            past = conn.execute(
                select(c.ts, c.amount)
                .where(c.entity == tx["entity"], c.ts >= tx["ts"] - DAY, c.ts < tx["ts"])
                .order_by(c.ts)
            ).all()
        x = vector(tx, past)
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
            past = conn.execute(
                select(c.ts, c.amount)
                .where(c.entity == tx["entity"], c.ts >= tx["ts"] - DAY)
                .order_by(c.ts)
            ).all()
            if past and past[-1][0] > tx["ts"]:
                raise Conflict("Late event for this entity")
            x = vector(tx, past)
            data = record(tx, x, model.score(x))
            conn.execute(events.insert(), data)
        if self.cache:
            try:
                self.cache.setex(key, 3600, json.dumps(data))
            except redis.RedisError:
                pass
        return detail(data), True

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
