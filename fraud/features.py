"""Identical, label-free transforms for historical replay and online scoring."""

import itertools
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

DATA = Path("data/train_transaction.csv")
DAY = 86400
PRODUCTS = "WCHRS"
NETWORKS = ("visa", "mastercard", "american express", "discover")
BASE = [
    "amount",
    "fraction",
    "hour_sin",
    "hour_cos",
    "credit",
    "address_missing",
    "gmail",
    "email_missing",
    "email_mismatch",
    *NETWORKS,
    *["product_" + x for x in PRODUCTS],
]
HISTORY = ["count_1h", "count_24h", "spend_24h", "gap_minutes", "amount_ratio", "repeat_amount"]
COLUMNS = BASE + HISTORY
BEHAVIOR = [
    "count_5m",
    "count_6h",
    "spend_1h",
    "mean_24h",
    "max_24h",
    "amount_std_24h",
    "unique_amounts_24h",
    "age_minutes",
    "above_prior_max",
]
EXTENDED = COLUMNS + BEHAVIOR


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    entity: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    ts: int = Field(ge=0, le=2**40)
    amount: float = Field(gt=0, le=1e8)
    product: Literal["W", "C", "H", "R", "S"]
    network: Literal["visa", "mastercard", "american express", "discover", "unknown"]
    credit: bool
    address_missing: bool
    email: Literal["gmail", "other", "missing"]
    mismatch: bool


def read_data(path=DATA):
    import polars as pl

    # Explicit allowlist. Opaque precomputed aggregates and device linkage excluded.
    return (
        pl.scan_csv(path, infer_schema=False)
        .select(
            id=pl.col("TransactionID"),
            ts=pl.col("TransactionDT").cast(pl.Int64),
            entity=pl.concat_str(
                [
                    pl.col(c).str.split(".").list.first().fill_null("x")
                    for c in ("card1", "card2", "addr1")
                ],
                separator="-",
            ),
            amount=pl.col("TransactionAmt").cast(pl.Float64),
            product=pl.col("ProductCD"),
            network=pl.col("card4").fill_null("unknown"),
            credit=(pl.col("card6") == "credit").fill_null(False),
            address_missing=pl.col("addr1").is_null(),
            email=pl.when(pl.col("P_emaildomain").is_null())
            .then(pl.lit("missing"))
            .when(pl.col("P_emaildomain") == "gmail.com")
            .then(pl.lit("gmail"))
            .otherwise(pl.lit("other")),
            mismatch=(pl.col("P_emaildomain") != pl.col("R_emaildomain")).fill_null(False),
            label=pl.col("isFraud").cast(pl.Int8),
        )
        .sort(["ts", "id"])
        .collect()
    )


def vector(tx, past, *, extended=False):
    """past is ordered by event time. Include [ts - 24h, ts), excluding ties."""
    t, amt = tx["ts"], tx["amount"]
    angle = 2 * math.pi * (t % DAY) / DAY
    prior = [(s, a) for s, a in past if t - DAY <= s < t]
    n = len(prior)
    spend = sum(a for _, a in prior)
    features = [
        amt,
        round(amt % 1, 4),
        math.sin(angle),
        math.cos(angle),
        tx["credit"],
        tx["address_missing"],
        tx["email"] == "gmail",
        tx["email"] == "missing",
        tx["mismatch"],
        *(tx["network"] == v for v in NETWORKS),
        *(tx["product"] == p for p in PRODUCTS),
        sum(s >= t - 3600 for s, _ in prior),
        n,
        spend,
        (t - prior[-1][0]) / 60 if n else -1,
        amt * n / spend if spend else 1,
        sum(a == amt for _, a in prior),
    ]

    if extended:
        amounts = [a for _, a in prior]
        mean = spend / n if n else 0
        peak = max(amounts, default=0)
        features.extend(
            [
                sum(s >= t - 300 for s, _ in prior),
                sum(s >= t - 21600 for s, _ in prior),
                sum(a for s, a in prior if s >= t - 3600),
                mean,
                peak,
                math.sqrt(sum((a - mean) ** 2 for a in amounts) / n) if n else 0,
                len(set(amounts)),
                (t - prior[0][0]) / 60 if n else -1,
                bool(n and amt > peak),
            ]
        )
    return features


def matrix(frame, *, extended=False):
    history = defaultdict(deque)
    x = np.empty((len(frame), len(EXTENDED if extended else COLUMNS)), dtype=np.float32)
    for i, tx in enumerate(frame.drop("label").iter_rows(named=True)):
        q = history[tx["entity"]]
        while q and q[0][0] < tx["ts"] - DAY:
            q.popleft()
        x[i] = vector(tx, q, extended=extended)
        q.append((tx["ts"], tx["amount"]))
    return x


def boundaries(times):
    if np.any(np.diff(times) < 0):
        raise ValueError("Expected chronological data")
    cuts = [
        0,
        *(int(np.searchsorted(times, times[int(len(times) * p)])) for p in (0.65, 0.75, 0.85)),
        len(times),
    ]
    if min(np.diff(cuts)) <= 0:
        raise ValueError("Insufficient distinct timestamps")
    return [slice(a, b) for a, b in itertools.pairwise(cuts)]
