"""Identical, label-free transforms for historical replay and online scoring."""

import itertools
import math
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

DATA = Path("data/train_transaction.csv")
DAY = 86400
WEEK = 7 * DAY
MONTH = 30 * DAY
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
BASELINE_COLUMNS = BASE + HISTORY
MULTI_HORIZON = [
    "entity_count_7d",
    "entity_count_30d",
    "entity_spend_7d",
    "entity_spend_30d",
    "entity_amount_ratio_30d",
    "entity_burst_24h_30d",
    "entity_gap_hours",
    "entity_amount_count_7d",
    "entity_amount_count_30d",
    "entity_amount_share_7d",
]
CROSS_ENTITY = [
    "amount_count_24h",
    "amount_count_7d",
    "amount_count_30d",
    "amount_gap_hours",
    "amount_distinct_cards_24h",
    "amount_distinct_cards_7d",
    "card_count_7d",
    "card_count_30d",
    "card_gap_hours",
    "card_distinct_addrs_30d",
    "card_distinct_emails_30d",
    "card_distinct_products_30d",
    "addr_distinct_cards_7d",
    "addr_distinct_cards_30d",
    "addr_card_density_7d",
    "addr_email_distinct_cards_7d",
    "addr_email_distinct_cards_30d",
    "email_card_density_7d",
]
COLUMNS = BASELINE_COLUMNS + MULTI_HORIZON + CROSS_ENTITY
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
    card: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    address: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    email_domain: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.-]{1,64}$")


def entity_keys(tx):
    """Derive deterministic cross-entity keys while preserving backward compatibility."""
    card = tx.get("card") or tx["entity"]
    if tx["address_missing"]:
        address = "missing"
    else:
        address = tx.get("address") or "unknown"
    if tx["email"] == "missing":
        email_domain = "missing"
    else:
        email_domain = tx.get("email_domain") or (
            "gmail.com" if tx["email"] == "gmail" else "other"
        )
    return card, address, email_domain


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
            card=pl.concat_str(
                [
                    pl.col(c).str.split(".").list.first().fill_null("x")
                    for c in ("card1", "card2")
                ],
                separator="-",
            ),
            address=pl.col("addr1").str.split(".").list.first().fill_null("missing"),
            email_domain=pl.col("P_emaildomain").fill_null("missing"),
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


def _base_and_24h(tx, past):
    """Build the 18 base + 6 24-hour entity history features."""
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
    return features, prior, n, spend


def _behavior_extra(t, amt, prior, n, spend):
    amounts = [a for _, a in prior]
    mean = spend / n if n else 0
    peak = max(amounts, default=0)
    return [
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


def assemble_vector(tx, past_entity, cross, *, extended=False):
    """Combine base, 24h, 7d/30d entity, and cross-entity signals into the full feature vector."""
    t, amt = tx["ts"], tx["amount"]
    features, prior24, n24, spend24 = _base_and_24h(tx, past_entity)
    prior30 = [(s, a) for s, a in past_entity if t - MONTH <= s < t]
    prior7 = [(s, a) for s, a in prior30 if s >= t - WEEK]
    c7 = len(prior7)
    c30 = len(prior30)
    s7 = sum(a for _, a in prior7)
    s30 = sum(a for _, a in prior30)
    eac7 = sum(a == amt for _, a in prior7)
    eac30 = sum(a == amt for _, a in prior30)
    ac7 = cross["amount_count_7d"]
    multi = [
        c7,
        c30,
        s7,
        s30,
        (amt * c30 / s30) if s30 > 0 else 1.0,
        n24 / (c30 / 30.0 + 1.0),
        (t - prior30[-1][0]) / 3600.0 if c30 else -1.0,
        eac7,
        eac30,
        eac7 / ac7 if ac7 > 0 else 0.0,
    ]
    cross_vec = [
        cross["amount_count_24h"],
        ac7,
        cross["amount_count_30d"],
        cross["amount_gap_hours"],
        cross["amount_distinct_cards_24h"],
        cross["amount_distinct_cards_7d"],
        cross["card_count_7d"],
        cross["card_count_30d"],
        cross["card_gap_hours"],
        cross["card_distinct_addrs_30d"],
        cross["card_distinct_emails_30d"],
        cross["card_distinct_products_30d"],
        cross["addr_distinct_cards_7d"],
        cross["addr_distinct_cards_30d"],
        cross["addr_card_density_7d"],
        cross["addr_email_distinct_cards_7d"],
        cross["addr_email_distinct_cards_30d"],
        cross["email_card_density_7d"],
    ]
    result = features + multi + cross_vec
    if extended:
        result.extend(_behavior_extra(t, amt, prior24, n24, spend24))
    return [float(v) for v in result]


def vector(tx, past, *, extended=False, cross=None):
    """Build baseline 24h features, or full 52-feature vector when cross stats are provided."""
    if cross is not None:
        return assemble_vector(tx, past, cross, extended=extended)
    features, prior, n, spend = _base_and_24h(tx, past)
    if extended:
        features.extend(_behavior_extra(tx["ts"], tx["amount"], prior, n, spend))
    return features


def _dec(mapping, key, member):
    counts = mapping[key]
    counts[member] -= 1
    if counts[member] <= 0:
        del counts[member]
        if not counts:
            del mapping[key]


def matrix(frame, *, extended=False, baseline_only=False):
    """Strictly causal point-in-time feature matrix for chronological frames."""
    width = (
        len(BASELINE_COLUMNS)
        if baseline_only
        else len(EXTENDED if extended else COLUMNS)
    )
    if isinstance(frame, list):
        rows = frame
    else:
        rows = frame.drop("label").to_dicts() if "label" in frame.columns else frame.to_dicts()
    n = len(rows)
    x = np.empty((n, width), dtype=np.float32)

    if baseline_only:
        entity_hist = defaultdict(deque)
        for i, tx in enumerate(rows):
            q = entity_hist[tx["entity"]]
            while q and q[0][0] < tx["ts"] - DAY:
                q.popleft()
            x[i] = vector(tx, q, extended=False)
            q.append((tx["ts"], tx["amount"]))
        return x

    parsed = []
    for tx in rows:
        card, addr, em = entity_keys(tx)
        parsed.append((tx["ts"], tx["entity"], card, addr, em, tx["amount"], tx["product"]))

    entity_24 = defaultdict(deque)
    ent_cnt_7d, ent_cnt_30d = Counter(), Counter()
    ent_spend_7d, ent_spend_30d = defaultdict(float), defaultdict(float)
    ent_last = {}
    ent_amt_cnt_7d, ent_amt_cnt_30d = Counter(), Counter()

    amt_cnt_24h, amt_cnt_7d, amt_cnt_30d = Counter(), Counter(), Counter()
    amt_last = {}
    amt_cards_24h = defaultdict(Counter)
    amt_cards_7d = defaultdict(Counter)

    card_cnt_7d, card_cnt_30d = Counter(), Counter()
    card_last = {}
    card_addrs_30d = defaultdict(Counter)
    card_emails_30d = defaultdict(Counter)
    card_prods_30d = defaultdict(Counter)

    addr_cnt_7d = Counter()
    addr_cards_7d = defaultdict(Counter)
    addr_cards_30d = defaultdict(Counter)

    ae_cards_7d = defaultdict(Counter)
    ae_cards_30d = defaultdict(Counter)

    email_cnt_7d = Counter()
    email_cards_7d = defaultdict(Counter)

    p_next = p_24 = p_7 = p_30 = 0
    for i, tx in enumerate(rows):
        t, ent, card, addr, em, amt, _ = parsed[i]
        while p_next < i and parsed[p_next][0] < t:
            pt, pent, pcard, paddr, pem, pamt, pprod = parsed[p_next]
            entity_24[pent].append((pt, pamt))
            ent_cnt_7d[pent] += 1
            ent_cnt_30d[pent] += 1
            ent_spend_7d[pent] += pamt
            ent_spend_30d[pent] += pamt
            ent_last[pent] = pt
            ent_amt_cnt_7d[(pent, pamt)] += 1
            ent_amt_cnt_30d[(pent, pamt)] += 1
            amt_cnt_24h[pamt] += 1
            amt_cnt_7d[pamt] += 1
            amt_cnt_30d[pamt] += 1
            amt_last[pamt] = pt
            amt_cards_24h[pamt][pcard] += 1
            amt_cards_7d[pamt][pcard] += 1
            card_cnt_7d[pcard] += 1
            card_cnt_30d[pcard] += 1
            card_last[pcard] = pt
            card_prods_30d[pcard][pprod] += 1
            if paddr != "missing":
                card_addrs_30d[pcard][paddr] += 1
                addr_cnt_7d[paddr] += 1
                addr_cards_7d[paddr][pcard] += 1
                addr_cards_30d[paddr][pcard] += 1
            if pem != "missing":
                card_emails_30d[pcard][pem] += 1
                email_cnt_7d[pem] += 1
                email_cards_7d[pem][pcard] += 1
            if paddr != "missing" and pem != "missing":
                ae_cards_7d[(paddr, pem)][pcard] += 1
                ae_cards_30d[(paddr, pem)][pcard] += 1
            p_next += 1

        while p_24 < p_next and parsed[p_24][0] < t - DAY:
            _, pent, pcard, _, _, pamt, _ = parsed[p_24]
            q = entity_24[pent]
            if q:
                q.popleft()
            amt_cnt_24h[pamt] -= 1
            _dec(amt_cards_24h, pamt, pcard)
            p_24 += 1

        while p_7 < p_next and parsed[p_7][0] < t - WEEK:
            _, pent, pcard, paddr, pem, pamt, _ = parsed[p_7]
            ent_cnt_7d[pent] -= 1
            ent_spend_7d[pent] -= pamt
            ent_amt_cnt_7d[(pent, pamt)] -= 1
            amt_cnt_7d[pamt] -= 1
            _dec(amt_cards_7d, pamt, pcard)
            card_cnt_7d[pcard] -= 1
            if paddr != "missing":
                addr_cnt_7d[paddr] -= 1
                _dec(addr_cards_7d, paddr, pcard)
            if pem != "missing":
                email_cnt_7d[pem] -= 1
                _dec(email_cards_7d, pem, pcard)
            if paddr != "missing" and pem != "missing":
                _dec(ae_cards_7d, (paddr, pem), pcard)
            p_7 += 1

        while p_30 < p_next and parsed[p_30][0] < t - MONTH:
            _, pent, pcard, paddr, pem, pamt, pprod = parsed[p_30]
            ent_cnt_30d[pent] -= 1
            ent_spend_30d[pent] -= pamt
            ent_amt_cnt_30d[(pent, pamt)] -= 1
            amt_cnt_30d[pamt] -= 1
            card_cnt_30d[pcard] -= 1
            _dec(card_prods_30d, pcard, pprod)
            if paddr != "missing":
                _dec(card_addrs_30d, pcard, paddr)
                _dec(addr_cards_30d, paddr, pcard)
            if pem != "missing":
                _dec(card_emails_30d, pcard, pem)
            if paddr != "missing" and pem != "missing":
                _dec(ae_cards_30d, (paddr, pem), pcard)
            p_30 += 1

        q24 = entity_24[ent]
        base24, prior24, n24, spend24 = _base_and_24h(tx, q24)
        c30 = ent_cnt_30d[ent]
        s30 = ent_spend_30d[ent] if c30 > 0 else 0.0
        c7 = ent_cnt_7d[ent]
        s7 = ent_spend_7d[ent] if c7 > 0 else 0.0
        eac7 = ent_amt_cnt_7d[(ent, amt)]
        ac7 = amt_cnt_7d[amt]
        ac30 = amt_cnt_30d[amt]
        cc30 = card_cnt_30d[card]

        ent_gap = (t - ent_last[ent]) / 3600.0 if c30 > 0 and ent in ent_last else -1.0
        amt_gap = (t - amt_last[amt]) / 3600.0 if ac30 > 0 and amt in amt_last else -1.0
        card_gap = (t - card_last[card]) / 3600.0 if cc30 > 0 and card in card_last else -1.0

        ad7_cards = len(addr_cards_7d[addr]) if addr != "missing" and addr in addr_cards_7d else 0
        ad30_cards = (
            len(addr_cards_30d[addr]) if addr != "missing" and addr in addr_cards_30d else 0
        )
        ad7_cnt = addr_cnt_7d[addr] if addr != "missing" else 0
        ae7_cards = (
            len(ae_cards_7d[(addr, em)])
            if addr != "missing" and em != "missing" and (addr, em) in ae_cards_7d
            else 0
        )
        ae30_cards = (
            len(ae_cards_30d[(addr, em)])
            if addr != "missing" and em != "missing" and (addr, em) in ae_cards_30d
            else 0
        )
        em7_cards = len(email_cards_7d[em]) if em != "missing" and em in email_cards_7d else 0
        em7_cnt = email_cnt_7d[em] if em != "missing" else 0

        row_vec = [
            *base24,
            c7,
            c30,
            s7,
            s30,
            (amt * c30 / s30) if s30 > 0 else 1.0,
            n24 / (c30 / 30.0 + 1.0),
            ent_gap,
            eac7,
            ent_amt_cnt_30d[(ent, amt)],
            eac7 / ac7 if ac7 > 0 else 0.0,
            amt_cnt_24h[amt],
            ac7,
            ac30,
            amt_gap,
            len(amt_cards_24h[amt]) if amt in amt_cards_24h else 0,
            len(amt_cards_7d[amt]) if amt in amt_cards_7d else 0,
            card_cnt_7d[card],
            cc30,
            card_gap,
            len(card_addrs_30d[card]) if card in card_addrs_30d else 0,
            len(card_emails_30d[card]) if card in card_emails_30d else 0,
            len(card_prods_30d[card]) if card in card_prods_30d else 0,
            ad7_cards,
            ad30_cards,
            ad7_cards / ad7_cnt if ad7_cnt > 0 else 0.0,
            ae7_cards,
            ae30_cards,
            em7_cards / em7_cnt if em7_cnt > 0 else 0.0,
        ]
        if extended:
            row_vec.extend(_behavior_extra(t, amt, prior24, n24, spend24))
        x[i] = row_vec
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
