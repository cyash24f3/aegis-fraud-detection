"""Package the public XGBoost demo without publishing any source transaction records."""

import argparse
import json
import random
from collections import defaultdict, deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .features import COLUMNS, DAY, vector
from .model import Scorer
from .store import Store, events, record

RELEASE = Path("deployment/render")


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
                yield {
                    "id": f"DEMO-{index:05d}",
                    "entity": f"demo-{entity:03d}",
                    "ts": day * DAY + hour * 3600 + second,
                    "amount": round(min(2900, rng.lognormvariate(4.1, 1.1)), 2),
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
                    "address_missing": rng.random() < 0.12,
                    "email": rng.choice(["gmail", "other", "gmail", "other", "missing"]),
                    "mismatch": rng.random() < 0.07,
                }


def populate(store, model):
    history = defaultdict(deque)
    rows = []
    for tx in samples():
        past = history[tx["entity"]]
        while past and past[0][0] < tx["ts"] - DAY:
            past.popleft()
        rows.append((tx, vector(tx, past)))
        past.append((tx["ts"], tx["amount"]))
    with store.db.begin() as conn:
        for i in range(0, len(rows), 256):
            batch = rows[i : i + 256]
            p, phi = model.predict(np.asarray([x for _, x in batch], dtype=np.float32))
            conn.execute(
                events.insert(),
                [
                    record(tx, x, model.result(prob, values))
                    for (tx, x), prob, values in zip(batch, p, phi, strict=True)
                ],
            )
    print(f"Scored {len(rows)} synthetic examples")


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
