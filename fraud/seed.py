"""Batch replay the last seven days, including 30 days of history for feature warmup."""

from sqlalchemy import select

from .features import DAY, MONTH, Transaction, matrix, read_data
from .model import Scorer
from .store import Store, events, record


def seed():
    store = Store()
    with store.db.connect() as conn:
        if conn.scalar(select(events.c.id).limit(1)):
            print("Skipping replay for nonempty database")
            return
    scorer = Scorer()
    frame = read_data()
    end = frame["ts"].max()
    frame = frame.filter(frame["ts"] > end - (7 * DAY + MONTH))
    x = matrix(frame)
    n = frame.filter(frame["ts"] <= end - 7 * DAY).height
    x = x[n:]
    rows = frame.slice(n).drop("label").iter_rows(named=True)
    if scorer.light:
        scorer.model.n_jobs = 4
    else:
        scorer.model.set_params(n_jobs=4)
    p, phi = scorer.predict(x)
    with store.db.begin() as conn:
        for i in range(0, len(x), 500):
            batch = [
                record(
                    Transaction(**next(rows)).model_dump(), x[j].tolist(), scorer.result(p[j], phi[j])
                )
                for j in range(i, min(i + 500, len(x)))
            ]
            conn.execute(events.insert(), batch)
    print(f"Replayed {len(x)} transactions")


if __name__ == "__main__":
    seed()
