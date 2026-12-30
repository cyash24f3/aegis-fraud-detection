import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from fraud import model
from fraud.evaluation import optimal
from fraud.features import DAY, Transaction, boundaries, matrix, vector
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
    assert x[2, -5] == 2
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
    r, _ = store.score(dict(TX, id="next", ts=DAY + 10), Stub())
    assert r["features"] == vector(dict(TX, ts=DAY + 10), [(DAY, 30)])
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


@pytest.mark.skipif(not (model.ROOT / "active").exists(), reason="Run training for integration test")
def test_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from fraud.api import app

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.delenv("REDIS_URL", raising=False)
    with TestClient(app) as client:
        r = client.post("/api/score", json=TX)
        assert r.status_code == 200
        assert client.get("/api/transactions/one").json() == r.json()
        assert client.post("/api/score", json=TX).json() == r.json()
        assert client.post("/api/score", json=dict(TX, amount=20)).status_code == 409
        assert client.post("/api/score", json=dict(TX, label=1)).status_code == 422
        assert client.get("/api/transactions").json()["total"] == 1
        assert client.get("/api/transactions/missing").status_code == 404
        assert "risk_score_seconds_count" in client.get("/metrics").text
        assert len(r.json()["contributions"]) == len(r.json()["features"])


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
        assert client.get("/api/drift").json()["state"] == "Ready"
        assert client.get("/metrics").status_code == 404
        tx = dict(TX, id="preview", ts=DAY + 1)
        res = client.post("/api/score", json=tx)
        assert res.status_code == 200
        assert res.json()["features"][-5] == 1
        assert client.get("/api/transactions/preview").status_code == 404
        assert client.get("/api/transactions").json()["total"] == 1
        if (model.ROOT / exported.version / "bundle.joblib").exists():
            original = model.Scorer(exported.version)
            expected = original.score(res.json()["features"])
            assert res.json()["risk"] == pytest.approx(expected["risk"])
