import json

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from fraud import model, registry
from fraud.api import app
from fraud.features import COLUMNS, DAY

BASE_TX = {
    "entity": "e-fb",
    "product": "W",
    "network": "visa",
    "credit": True,
    "address_missing": False,
    "email": "gmail",
    "mismatch": False,
}


@pytest.fixture
def feedback_client(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    monkeypatch.delenv("AEGIS_PUBLIC_DEMO", raising=False)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/fb.db")
    monkeypatch.delenv("REDIS_URL", raising=False)

    # Train a tiny deterministic model where high amount => Review, low amount => Approve.
    x = np.zeros((20, len(COLUMNS)), dtype=np.float32)
    x[:, 0] = np.linspace(10.0, 500.0, 20)
    y = (x[:, 0] >= 250.0).astype(int)
    folder = tmp_path / "v-fb"
    folder.mkdir()
    clf = XGBClassifier(n_estimators=5, n_jobs=1).fit(x, y)
    joblib.dump(
        {"columns": COLUMNS, "model": clf, "calibration": (1.0, 0.0)}, folder / "bundle.joblib"
    )
    (folder / "report.json").write_text(
        json.dumps({"model": "XGBoost", "version": "v-fb", "threshold": 0.5, "fp_cost": 5, "fn_cost": 100})
    )
    (folder / "shap.png").touch()
    (folder / "reference.parquet").touch()
    registry.promote("v-fb")

    with TestClient(app) as client:
        yield client


def test_feedback_lifecycle_and_realized_metrics(feedback_client):
    client = feedback_client
    # Score 4 transactions across 2 days: 2 high-amount (Review), 2 low-amount (Approve).
    txs = [
        dict(BASE_TX, id="tx-tp", ts=1 * DAY + 10, amount=450.0),
        dict(BASE_TX, id="tx-fp", ts=1 * DAY + 20, amount=460.0),
        dict(BASE_TX, id="tx-fn", ts=2 * DAY + 10, amount=20.0),
        dict(BASE_TX, id="tx-tn", ts=2 * DAY + 20, amount=25.0),
    ]
    scored = {tx["id"]: client.post("/api/score", json=tx).json() for tx in txs}
    assert scored["tx-tp"]["decision"] == "Review"
    assert scored["tx-fp"]["decision"] == "Review"
    assert scored["tx-fn"]["decision"] == "Approve"
    assert scored["tx-tn"]["decision"] == "Approve"

    # Error handling: missing transaction -> 404, outcome before transaction -> 422.
    assert (
        client.post(
            "/api/feedback",
            json={"id": "missing", "fraud": True, "reported_ts": 5 * DAY, "source": "chargeback"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/feedback",
            json={"id": "tx-tp", "fraud": True, "reported_ts": 10, "source": "chargeback"},
        ).status_code
        == 422
    )

    # Record single delayed chargeback (+45d) and verify idempotency + conflict guard.
    fb_tp = {
        "id": "tx-tp",
        "fraud": True,
        "reported_ts": 46 * DAY + 10,
        "source": "chargeback",
    }
    r1 = client.post("/api/feedback", json=fb_tp)
    assert r1.status_code == 200
    assert r1.json()["delay_days"] == 45.0
    assert client.post("/api/feedback", json=fb_tp).json() == r1.json()
    assert (
        client.post("/api/feedback", json={**fb_tp, "fraud": False}).status_code == 409
    )

    # Batch ingest remaining outcomes: analyst review (+1d), late chargeback (+65d), cleared (+35d).
    batch_res = client.post(
        "/api/feedback/batch",
        json={
            "items": [
                {
                    "id": "tx-fp",
                    "fraud": False,
                    "reported_ts": 2 * DAY + 20,
                    "source": "analyst_review",
                },
                {
                    "id": "tx-fn",
                    "fraud": True,
                    "reported_ts": 67 * DAY + 10,
                    "source": "chargeback",
                },
                {
                    "id": "tx-tn",
                    "fraud": False,
                    "reported_ts": 37 * DAY + 20,
                    "source": "cleared",
                },
            ]
        },
    )
    assert batch_res.status_code == 200
    assert batch_res.json()["ingested"] == 3

    # Detail endpoint attaches the recorded feedback.
    tx_detail = client.get("/api/transactions/tx-tp").json()
    assert tx_detail["feedback"]["fraud"] is True
    assert tx_detail["feedback"]["delay_days"] == 45.0

    # Override workflow: initially cleared -> later confirmed chargeback.
    upd = client.post(
        "/api/feedback",
        json={
            "id": "tx-fp",
            "fraud": False,
            "reported_ts": 3 * DAY + 20,
            "source": "analyst_review",
            "override": True,
        },
    )
    assert upd.status_code == 200 and upd.json()["delay_days"] == 2.0

    # Realized metrics: TP=1, FP=1, FN=1, TN=1 -> precision=0.5, recall=0.5, cost=105.
    m = client.get("/api/feedback/metrics").json()
    assert m["total_transactions"] == 4
    assert m["labeled"] == 4
    assert m["coverage"] == 1.0
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["realized_precision"] == pytest.approx(0.5)
    assert m["realized_recall"] == pytest.approx(0.5)
    assert m["realized_fpr"] == pytest.approx(0.5)
    assert m["realized_cost"] == 105
    assert len(m["series"]) == 2
    assert m["series"][0]["day"] == 1 and m["series"][0]["precision"] == pytest.approx(0.5)
    assert m["series"][1]["day"] == 2 and m["series"][1]["recall"] == pytest.approx(0.0)
    assert m["by_delay_bucket"]["0-7d"]["labeled"] == 1
    assert m["by_delay_bucket"]["30-60d"]["labeled"] == 2
    assert m["by_delay_bucket"]["60-90d+"]["labeled"] == 1

    # Prometheus metrics exported.
    prom = client.get("/metrics").text
    assert "risk_feedback_total" in prom
    assert "risk_realized_precision 0.5" in prom
    assert "risk_realized_recall 0.5" in prom
