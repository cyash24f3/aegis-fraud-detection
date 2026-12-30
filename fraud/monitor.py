import logging
from datetime import UTC, datetime

from prometheus_client import Gauge
from sqlalchemy import select

from .features import COLUMNS
from .model import ROOT
from .store import c

SHARE = Gauge("risk_drift_share", "Fraction of features exceeding the Jensen-Shannon threshold")
FRESH = Gauge("risk_drift_timestamp_seconds", "Last successful drift check")


def measure(db, version):
    import pandas as pd
    from evidently import Report
    from evidently.presets import DataDriftPreset

    with db.connect() as conn:
        rows = conn.scalars(select(c.features).order_by(c.ts.desc(), c.id.desc()).limit(5000)).all()
    if len(rows) < 200:
        return {"state": "Waiting for 200 transactions", "rows": len(rows)}
    reference = pd.read_parquet(ROOT / version / "reference.parquet")
    current = pd.DataFrame(rows, columns=COLUMNS, dtype=float)
    report = Report([DataDriftPreset(method="jensenshannon", threshold=0.1)])
    metrics = report.run(reference_data=reference, current_data=current).dict()["metrics"]
    scores = {m["config"]["column"]: float(m["value"]) for m in metrics[1:]}
    share = metrics[0]["value"]["share"]
    SHARE.set(share)
    FRESH.set_to_current_time()
    return {
        "state": "Ready",
        "version": version,
        "rows": len(rows),
        "scores": scores,
        "share": share,
        "checked": datetime.now(UTC).isoformat(),
    }


def watch(app, stop):
    while not stop.is_set():
        try:
            app.state.drift = measure(app.state.store.db, app.state.model.version)
        except Exception:
            logging.getLogger(__name__).exception("Drift check failed")
            app.state.drift = {"state": "Check failed"}
        stop.wait(60)
