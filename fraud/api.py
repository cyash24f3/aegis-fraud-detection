import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy import select

from .features import COLUMNS, Transaction
from .model import Scorer, active
from .monitor import watch
from .store import Conflict, Store, c, detail, events, summary

LATENCY = Histogram(
    "risk_score_seconds",
    "Scoring time including database and cache",
    buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1),
)
COUNT = Counter("risk_decisions", "New decisions", ["decision"])
reload_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    app.state.demo = os.getenv("AEGIS_PUBLIC_DEMO") == "1"
    if app.state.demo:
        from .demo import RELEASE

        app.state.model = Scorer(release=RELEASE)
        app.state.drift = json.loads((RELEASE / "drift.json").read_text())
        app.state.store = Store(f"sqlite:///file:{RELEASE}/examples.db?mode=ro&immutable=1&uri=true")
        try:
            with app.state.store.db.connect() as conn:
                rows = conn.execute(select(*summary).order_by(c.ts, c.id)).mappings()
                app.state.replay = json.dumps(
                    [dict(row) for row in rows], separators=(",", ":")
                ).encode()
            yield
        finally:
            app.state.store.db.dispose()
        return
    app.state.store = Store(cache=os.getenv("REDIS_URL"))
    app.state.model = Scorer()
    app.state.drift = {"state": "Computing"}
    stop = threading.Event()
    worker = threading.Thread(target=watch, args=(app, stop), daemon=True)
    worker.start()
    yield
    stop.set()
    worker.join(timeout=5)
    app.state.store.db.dispose()


app = FastAPI(title="Aegis Risk", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=4096, compresslevel=3)


def model():
    if app.state.demo:
        return app.state.model
    with reload_lock:
        version = active()
        if app.state.model.version != version:
            app.state.model = Scorer(version)
        return app.state.model


@app.get("/api/health")
def health():
    with app.state.store.db.connect() as conn:
        conn.execute(select(1))
    return {"version": model().version}


@app.post("/api/score")
def score(tx: Transaction):
    try:
        with LATENCY.time():
            if app.state.demo:
                return app.state.store.preview(tx.model_dump(), model())
            result, fresh = app.state.store.score(tx.model_dump(), model())
        if fresh:
            COUNT.labels(result["decision"]).inc()
        return result
    except Conflict as e:
        raise HTTPException(409, str(e)) from e


@app.get("/api/replay")
def replay():
    if not app.state.demo:
        raise HTTPException(404)
    # The public ledger is immutable. Never export a connected scoring database.
    return Response(app.state.replay, media_type="application/json")


@app.get("/api/overview")
def overview(hours: Literal["1", "24", "168"] = "24"):
    return app.state.store.overview(int(hours))


@app.get("/api/transactions")
def transactions(
    q: str = Query("", max_length=64),
    decision: Literal["", "Review", "Approve"] = "",
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    start: int = 0,
    end: int | None = None,
):
    return app.state.store.search(q, decision, limit, offset, start, end)


@app.get("/api/transactions/{event_id}")
def transaction(event_id: str):
    with app.state.store.db.connect() as conn:
        row = conn.execute(select(events).where(c.id == event_id)).mappings().first()
    if not row:
        raise HTTPException(404, "Transaction not found")
    return detail(row)


@app.get("/api/capacity")
def capacity():
    return FileResponse("reports/capacity.json")


@app.get("/api/model")
def report():
    return {**model().report, "features": COLUMNS, "demo": app.state.demo}


@app.get("/api/drift")
def drift():
    return app.state.drift


@app.get("/metrics")
def metrics():
    if app.state.demo:
        raise HTTPException(404)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


dist = Path("frontend/dist")
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True))
