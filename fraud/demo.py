"""Package the public XGBoost demo without publishing any source transaction records."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from .features import COLUMNS, DAY, matrix
from .model import Scorer
from .store import Store, events, feedback, record

RELEASE = Path("deployment/render")
EMAIL_DOMAINS = ("gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "protonmail.com")


def samples():
    rng = random.Random(9301)
    index = 0
    for day in range(1, 8):
        for hour, rate in enumerate(
            [32, 21, 16, 10, 7, 5, 9, 17, 26, 35, 39, 56, 62, 55, 46, 52, 57, 72, 89, 75, 60, 72, 57, 41]
        ):
            count = round(rate * rng.uniform(0.7, 1.3))
            for second in sorted(rng.sample(range(3600), count)):
                index += 1
                entity = rng.randrange(400)
                addr_missing = rng.random() < 0.12
                # Create occasional shared billing-address clusters for cross-entity signal.
                address = "missing" if addr_missing else f"addr-{entity % 85:03d}"
                email_cat = rng.choice(["gmail", "other", "gmail", "other", "missing"])
                if email_cat == "missing":
                    email_domain = "missing"
                elif email_cat == "gmail":
                    email_domain = "gmail.com"
                else:
                    email_domain = EMAIL_DOMAINS[1 + (entity % (len(EMAIL_DOMAINS) - 1))]
                # Occasional scripted repeat amounts to exercise multi-entity amount velocity.
                if entity % 37 == 0 and rng.random() < 0.35:
                    amount = 149.99
                else:
                    amount = round(min(2900, rng.lognormvariate(4.1, 1.1)), 2)
                yield {
                    "id": f"DEMO-{index:05d}",
                    "entity": f"demo-{entity:03d}",
                    "card": f"card-{entity % 320:03d}",
                    "address": address,
                    "email_domain": email_domain,
                    "ts": day * DAY + hour * 3600 + second,
                    "amount": amount,
                    "network": (
                        "visa",
                        "mastercard",
                        "visa",
                        "discover",
                        "mastercard",
                        "american express",
                    )[entity % 6],
                    "product": rng.choices("WCHRS", weights=[72, 13, 6, 6, 3])[0],
                    "credit": entity % 3 == 0,
                    "address_missing": addr_missing,
                    "email": email_cat,
                    "mismatch": rng.random() < 0.07,
                }


def populate(store, model):
    tx_list = list(samples())
    x = matrix(tx_list)
    scored_rows = []
    with store.db.begin() as conn:
        for i in range(0, len(tx_list), 256):
            batch_tx = tx_list[i : i + 256]
            batch_x = x[i : i + 256]
            p, phi = model.predict(batch_x)
            db_rows = [
                record(tx, vec.tolist(), model.result(prob, values))
                for tx, vec, prob, values in zip(batch_tx, batch_x, p, phi, strict=True)
            ]
            conn.execute(events.insert(), db_rows)
            scored_rows.extend(db_rows)

        # Seed realistic delayed chargeback & analyst outcomes (higher maturity on earlier days).
        rng = random.Random(4207)
        fb_rows = []
        for row in scored_rows:
            tx_day = row["ts"] // DAY
            # Earlier days have higher label maturity; day 7 is mostly still pending chargebacks.
            maturity_prob = max(0.08, 0.72 - (tx_day - 1) * 0.095)
            if rng.random() > maturity_prob:
                continue
            # Sample synthetic outcome roughly calibrated to predicted risk.
            is_fraud = int(rng.random() < min(0.92, max(0.004, row["risk"] * 0.95)))
            if is_fraud:
                # Chargebacks arrive 14-75 days late; analyst catches arrive 0-3 days late.
                if row["decision"] == "Review" and rng.random() < 0.55:
                    source = "analyst_review"
                    delay_sec = int(rng.uniform(0.2, 3.0) * DAY)
                else:
                    source = "chargeback" if rng.random() < 0.8 else "customer_dispute"
                    delay_sec = int(rng.uniform(14.0, 72.0) * DAY)
            else:
                if row["decision"] == "Review" and rng.random() < 0.65:
                    source = "analyst_review"
                    delay_sec = int(rng.uniform(0.2, 4.0) * DAY)
                else:
                    source = "cleared"
                    delay_sec = int(rng.uniform(30.0, 65.0) * DAY)
            fb_rows.append(
                {
                    "event_id": row["id"],
                    "fraud": is_fraud,
                    "reported_ts": row["ts"] + delay_sec,
                    "source": source,
                }
            )
        for i in range(0, len(fb_rows), 500):
            conn.execute(feedback.insert(), fb_rows[i : i + 500])
    print(f"Scored {len(scored_rows)} synthetic examples ({len(fb_rows)} delayed outcomes)")


def export():
    from .monitor import measure

    model = Scorer()
    if model.light:
        raise ValueError("Public runtime requires XGBoost")
    model.model.get_booster().save_model(RELEASE / "model.ubj")
    metadata = {
        "report": model.report,
        "columns": COLUMNS,
        "calibration": [model.slope, model.intercept],
    }
    (RELEASE / "release.json").write_text(json.dumps(metadata, indent=2))
    # The public ledger is immutable. Compute its drift report once, off the web host.
    with TemporaryDirectory() as tmp:
        store = Store(f"sqlite:///{tmp}/snapshot.db")
        populate(store, model)
        drift = measure(store.db, model.version)
        store.db.dispose()
    (RELEASE / "drift.json").write_text(json.dumps(drift, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["export", "seed"])
    if parser.parse_args().action == "export":
        export()
    else:
        populate(Store(f"sqlite:///{RELEASE}/examples.db"), Scorer(release=RELEASE))
