import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from fraud import model
from fraud.evaluation import optimal
from fraud.features import COLUMNS, DAY, MONTH, WEEK, Transaction, boundaries, matrix, vector
from fraud.store import Conflict, Store

TX = {
    "id": "one",
    "entity": "a",
    "ts": DAY,
    "amount": 30.0,
    "product": "W",
    "network": "visa",
    "credit": True,
    "address_missing": False,
    "email": "gmail",
    "mismatch": False,
}


class Stub:
    def score(self, x):
        return {"version": "v1", "risk": 0.2, "decision": "Review"}


def test_feature_windows():
    past = [(-1, 999), (0, 10), (DAY - 3600, 20), (DAY, 100), (DAY + 1, 100)]
    assert vector(TX, past)[-6:] == [1, 2, 30, 60, 2, 0]


def test_causality():
    frame = pl.DataFrame(
        [dict(TX, label=1), dict(TX, id="two", label=0), dict(TX, id="three", ts=DAY + 1, label=0)]
    )
    x = matrix(frame)
    np.testing.assert_array_equal(x[0], x[1])
    assert x[2, COLUMNS.index("count_24h")] == 2
    assert x[2, COLUMNS.index("entity_count_7d")] == 2
    assert x[2, COLUMNS.index("amount_count_24h")] == 2
    changed = frame.with_columns(
        label=1 - pl.col("label"),
        amount=pl.when(pl.col("id") == "three").then(987).otherwise(pl.col("amount")),
    )
    np.testing.assert_array_equal(x[:2], matrix(changed)[:2])
    np.testing.assert_array_equal(x, matrix(frame.with_columns(label=1 - pl.col("label"))))


def test_time_splits():
    t = np.repeat(np.arange(35), 3)
    splits = boundaries(t)
    for left, right in itertools.pairwise(splits):
        assert t[left].max() < t[right].min()
    assert sum(len(t[s]) for s in splits) == len(t)
    with pytest.raises(ValueError):
        boundaries(t[::-1])


@pytest.mark.parametrize("fp,fn", [(5, 100), (500, 1), (1, 1)])
def test_minimum_cost_with_tied_scores(fp, fn):
    y = np.array([0, 1, 1, 0, 0, 1])
    p = np.array([0.02, 0.02, 0.4, 0.4, 0.8, 0.3])

    def cost(t):
        return fn * ((p < t) & (y == 1)).sum() + fp * ((p >= t) & (y == 0)).sum()

    assert cost(optimal(y, p, fp, fn)) == min(cost(t) for t in [*p, 1])


@pytest.mark.parametrize(
    "change", [{"label": 1}, {"amount": float("nan")}, {"product": "Z"}, {"id": "../a"}]
)
def test_input_allowlist(change):
    with pytest.raises(ValidationError):
        Transaction(**{**TX, **change})


def test_idempotent_history(tmp_path):
    store = Store(f"sqlite:///{tmp_path}/test.db")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: store.score(TX, Stub()), range(8)))
    assert sum(new for _, new in results) == 1
    with pytest.raises(Conflict):
        store.score(dict(TX, amount=60), Stub())
    with pytest.raises(Conflict):
        store.score(dict(TX, id="past", ts=0), Stub())
    nxt = dict(TX, id="next", ts=DAY + 10)
    r, _ = store.score(nxt, Stub())
    expected = matrix([TX, nxt])[1]
    np.testing.assert_allclose(r["features"], expected, rtol=1e-6)
    assert sum(b["count"] for b in store.overview(1)["series"]) == 2
    assert store.search("", "", 5, 0, DAY, DAY + 9)["total"] == 1
    assert store.search("", "", 5, 0, DAY, DAY + 10)["total"] == 2
    assert store.search("ne", "Review", 5, 0, 0)["total"] == 2


def test_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "ROOT", tmp_path)
    for version in ("v1", "v2", "v1"):
        (tmp_path / version).mkdir(exist_ok=True)
        (tmp_path / version / "bundle.joblib").touch()
        model.activate(version)
        assert model.active() == version
    with pytest.raises(ValueError):
        model.activate("../bad")
    assert model.active() == "v1"


@pytest.fixture
def versions(tmp_path, monkeypatch):
    import json

    import joblib
    from xgboost import XGBClassifier

    from fraud import registry

    monkeypatch.setattr(model, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    monkeypatch.delenv("AEGIS_PUBLIC_DEMO", raising=False)
    train = np.zeros((16, len(COLUMNS)), dtype=np.float32)
    train[:, 0] = np.arange(16)
    for i, name in enumerate(("first", "second")):
        folder = tmp_path / name
        folder.mkdir()
        clf = XGBClassifier(n_estimators=3, n_jobs=1).fit(train, (train[:, 0] >= 8).astype(int) ^ i)
        joblib.dump(
            {"columns": COLUMNS, "model": clf, "calibration": (1.0, 0.0)}, folder / "bundle.joblib"
        )
        (folder / "report.json").write_text(
            json.dumps({"model": "XGBoost", "version": name, "threshold": 0.5})
        )
        (folder / "shap.png").touch()
        (folder / "reference.parquet").touch()
    registry.promote("first")


@pytest.mark.usefixtures("versions")
def test_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from fraud.api import app

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.delenv("REDIS_URL", raising=False)
    with TestClient(app) as client:
        assert client.get("/api/replay").status_code == 404
        assert client.get("/api/rolling").json()["label_delay_days"] == 14
        assert client.get("/api/rolling?delay=7").json()["label_delay_days"] == 7
        assert client.get("/api/rolling?delay=30").json()["label_delay_days"] == 30
        assert client.get("/api/rolling?delay=0").status_code == 422
        assert client.get("/api/maturity").json()["delays"] == [0, 14, 30, 60, 90]
        assert len(client.get("/api/load-tests").json()) == 2
        r = client.post("/api/score", json=TX)
        assert r.status_code == 200
        assert client.get("/api/transactions/one").json() == r.json()
        assert client.post("/api/score", json=TX).json() == r.json()
        assert client.post("/api/score", json=dict(TX, amount=20)).status_code == 409
        assert client.post("/api/score", json=dict(TX, label=1)).status_code == 422
        assert client.get("/api/transactions").json()["total"] == 1
        assert client.get("/api/transactions/missing").status_code == 404
        assert "risk_score_seconds_count" in client.get("/metrics").text
        assert len(r.json()["contributions"]) == len(r.json()["features"]) == len(COLUMNS)


def test_public_demo(tmp_path, monkeypatch):
    import shutil

    from fastapi.testclient import TestClient

    from fraud import demo
    from fraud.api import app

    for name in ["model.ubj", "release.json", "drift.json"]:
        shutil.copy(demo.RELEASE / name, tmp_path)
    monkeypatch.setattr(demo, "RELEASE", tmp_path)
    monkeypatch.setenv("AEGIS_PUBLIC_DEMO", "1")
    db = Store(f"sqlite:///{tmp_path}/examples.db")
    exported = model.Scorer(release=tmp_path)
    db.score(TX, exported)
    db.db.dispose()
    with TestClient(app) as client:
        assert client.get("/api/model").json()["demo"]
        assert client.get("/api/replay").json() == client.get("/api/transactions").json()["rows"]
        assert client.get("/api/capacity").json()["test_rows"] == 88581
        assert client.get("/api/drift").json()["state"] == "Ready"
        assert client.get("/metrics").status_code == 404
        tx = dict(TX, id="preview", ts=DAY + 1)
        res = client.post("/api/score", json=tx)
        assert res.status_code == 200
        assert res.json()["features"][COLUMNS.index("count_24h")] == 1
        assert client.get("/api/transactions/preview").status_code == 404
        assert client.get("/api/transactions").json()["total"] == 1
        fb = client.post(
            "/api/feedback",
            json={"id": "one", "fraud": True, "reported_ts": DAY + 40 * DAY, "source": "chargeback"},
        )
        assert fb.status_code == 200 and fb.json()["demo_preview"] is True
        assert client.get("/api/feedback/metrics").json()["labeled"] == 1
        if (model.ROOT / exported.version / "bundle.joblib").exists():
            original = model.Scorer(exported.version)
            expected = original.score(res.json()["features"])
            assert res.json()["risk"] == pytest.approx(expected["risk"])


@pytest.mark.usefixtures("versions")
def test_live_rollback(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from fraud.api import app
    from fraud.registry import promote

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/rollback.db")
    monkeypatch.delenv("REDIS_URL", raising=False)
    with TestClient(app) as client:
        first = client.post("/api/score", json=TX).json()
        promote("second")
        second = client.post("/api/score", json=dict(TX, id="two")).json()
        assert second["version"] == "second" and second["risk"] != first["risk"]
        promote("first")
        restored = client.post("/api/score", json=dict(TX, id="three")).json()
        assert restored["version"] == "first" and restored["risk"] == first["risk"]
        assert client.get("/api/transactions/two").json() == second


def test_feature_parity(tmp_path):
    rows = [
        dict(
            TX,
            ts=t,
            id=str(i),
            entity=e,
            card=card,
            address=addr,
            email_domain=em,
            address_missing=(addr == "missing"),
            email="missing" if em == "missing" else ("gmail" if em == "gmail.com" else "other"),
            amount=float(amt),
            product=prod,
        )
        for i, (t, e, card, addr, em, amt, prod) in enumerate(
            [
                (0, "c1-a1", "c1", "a1", "gmail.com", 50.0, "W"),
                (100, "c2-a1", "c2", "a1", "gmail.com", 50.0, "C"),
                (300, "c1-a1", "c1", "a1", "yahoo.com", 75.0, "H"),
                (300, "c1-a1", "c1", "a1", "yahoo.com", 75.0, "H"),
                (3600, "c1-a2", "c1", "a2", "missing", 50.0, "W"),
                (DAY + 1, "c1-a1", "c1", "a1", "gmail.com", 50.0, "W"),
                (WEEK + 50, "c3-a1", "c3", "a1", "gmail.com", 50.0, "W"),
                (MONTH + 1000, "c1-a1", "c1", "a1", "gmail.com", 50.0, "W"),
            ]
        )
    ]
    frame = pl.DataFrame([dict(tx, label=i % 2) for i, tx in enumerate(rows)])
    expected = matrix(frame)
    extended = matrix(frame, extended=True)
    np.testing.assert_array_equal(expected, extended[:, : expected.shape[1]])
    db = Store(f"sqlite:///{tmp_path}/parity.db")
    for i, tx in enumerate(rows):
        preview = db.preview(tx, Stub())
        saved, _ = db.score(tx, Stub())
        np.testing.assert_allclose(saved["features"], expected[i], rtol=1e-5, atol=1e-5)
        assert preview == saved
    # Tied timestamps (index 2 and 3) see identical strictly prior history.
    np.testing.assert_array_equal(expected[2], expected[3])
    # Cross-entity checks at index 5 (DAY+1): addr a1 saw c1 and c2 in last 7d.
    assert expected[5, COLUMNS.index("addr_distinct_cards_7d")] == 2
    assert expected[5, COLUMNS.index("card_distinct_addrs_30d")] == 2
    assert expected[5, COLUMNS.index("card_distinct_emails_30d")] == 2
    assert expected[5, COLUMNS.index("amount_distinct_cards_7d")] == 2
    # Strictly label-free.
    np.testing.assert_array_equal(
        extended, matrix(frame.with_columns(label=1 - pl.col("label")), extended=True)
    )


def test_capacity_and_ties():
    from fraud.evaluation import top_k

    y = np.array([1, 0, 1, 1, 0])
    p = np.array([0.9, 0.8, 0.8, 0.7, 0.6])
    assert top_k(y, p, 2, 5, 100)["precision"] == 0.5
    assert top_k(y, p, 2, 5, 100)["recall"] == 1 / 3
    assert top_k(y, p, 0, 5, 100)["reviewed"] == 0
    for k in range(6):
        t = optimal(y, p, 5, 100, capacity=k)
        assert int((p >= t).sum()) <= k

        def cost(q):
            return 5 * ((p >= q) & (y == 0)).sum() + 100 * ((p < q) & (y == 1)).sum()

        assert cost(t) == min(cost(q) for q in [*p, 1] if (p >= q).sum() <= k)
    with pytest.raises(ValueError):
        optimal(y, p, 5, 100, capacity=-1)


def test_review_study():
    import json
    from pathlib import Path

    from fraud.study import evaluate, select, validate

    report = json.loads(Path("reports/capacity.json").read_text())
    assert report["selected"] == select({n: r["validation"] for n, r in report["models"].items()})
    for candidate in report["models"].values():
        for b, policy in candidate["validation"]["budgets"].items():
            assert policy["online"]["reviewed"] <= report["validation_rows"] * int(b) // 100
            queue = candidate["test"]["budgets"][b]["queue"]
            assert queue["reviewed"] == report["test_rows"] * int(b) // 100
            assert queue["tp"] + queue["fn"] == report["test_frauds"]
    y = np.array([0, 1] * 50)
    fitted = validate(y, np.arange(100) / 100)
    shifted = evaluate(y, np.full(100, 0.999), fitted)
    assert shifted["budgets"]["5"]["queue"]["reviewed"] == 5
    assert shifted["budgets"]["5"]["online"]["reviewed"] == 100


@pytest.mark.usefixtures("versions")
def test_short_stream_load(request, tmp_path, monkeypatch):
    import json

    from fraud.load import run

    if not request.config.getoption("--services"):
        pytest.skip("Run make integration with Docker")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    output = tmp_path / "load.json"
    run(3, 2, 16, output)
    result = json.loads(output.read_text())
    assert result["committed"] == result["postgres_rows"] == result["sent"] == 48
    assert result["errors"] == 0 and result["consumers"] == 2
