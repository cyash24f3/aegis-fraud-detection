import json
import os
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from .features import COLUMNS, Transaction
from .model import Scorer, active
from .monitor import watch
from .store import Conflict, InvalidFeedback, NotFound, Store, c, detail, events, summary

LATENCY = Histogram(
    "risk_score_seconds",
    "Scoring time including database and cache",
    buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1),
)
COUNT = Counter("risk_decisions", "New decisions", ["decision"])
FEEDBACK_COUNT = Counter("risk_feedback_total", "Delayed ground-truth outcomes ingested", ["source", "outcome"])
REALIZED_PRECISION = Gauge("risk_realized_precision", "Realized precision across labeled transactions")
REALIZED_RECALL = Gauge("risk_realized_recall", "Realized recall across labeled transactions")
LABEL_DELAY_DAYS = Gauge("risk_feedback_median_delay_days", "Median label arrival delay in days")
reload_lock = threading.Lock()
MAX_DEMO_OVERLAY = 512


class FeedbackPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    fraud: bool
    reported_ts: int = Field(ge=0, le=2**40)
    source: Literal["chargeback", "analyst_review", "customer_dispute", "cleared"] = "chargeback"
    override: bool = False


class FeedbackBatch(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    items: list[FeedbackPayload] = Field(min_length=1, max_length=500)


@asynccontextmanager
async def lifespan(app):
    app.state.demo = os.getenv("AEGIS_PUBLIC_DEMO") == "1"
    app.state.feedback_overlay = OrderedDict()
    app.state.feedback_lock = threading.Lock()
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


def _update_feedback_gauges(metrics_data):
    if metrics_data["realized_precision"] is not None:
        REALIZED_PRECISION.set(metrics_data["realized_precision"])
    if metrics_data["realized_recall"] is not None:
        REALIZED_RECALL.set(metrics_data["realized_recall"])
    if metrics_data["median_delay_days"] is not None:
        LABEL_DELAY_DAYS.set(metrics_data["median_delay_days"])


def _ingest_one(payload: FeedbackPayload):
    item = payload.model_dump()
    if app.state.demo:
        with app.state.feedback_lock:
            result, fresh = app.state.store.validate_feedback(item, app.state.feedback_overlay)
            if fresh:
                app.state.feedback_overlay[result["id"]] = result
                app.state.feedback_overlay.move_to_end(result["id"])
                while len(app.state.feedback_overlay) > MAX_DEMO_OVERLAY:
                    app.state.feedback_overlay.popitem(last=False)
            return {**result, "demo_preview": True}, fresh
    result, fresh = app.state.store.record_feedback(item)
    if fresh:
        FEEDBACK_COUNT.labels(result["source"], "fraud" if result["fraud"] else "legit").inc()
    return result, fresh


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


@app.post("/api/feedback")
def submit_feedback(payload: FeedbackPayload):
    try:
        result, _ = _ingest_one(payload)
    except NotFound as e:
        raise HTTPException(404, str(e)) from e
    except InvalidFeedback as e:
        raise HTTPException(422, str(e)) from e
    except Conflict as e:
        raise HTTPException(409, str(e)) from e
    if not app.state.demo:
        _update_feedback_gauges(app.state.store.feedback_metrics())
    return result


@app.post("/api/feedback/batch")
def submit_feedback_batch(batch: FeedbackBatch):
    results = []
    inserted = 0
    try:
        for item in batch.items:
            res, fresh = _ingest_one(item)
            results.append(res)
            inserted += int(fresh)
    except NotFound as e:
        raise HTTPException(404, str(e)) from e
    except InvalidFeedback as e:
        raise HTTPException(422, str(e)) from e
    except Conflict as e:
        raise HTTPException(409, str(e)) from e
    if not app.state.demo:
        _update_feedback_gauges(app.state.store.feedback_metrics())
    return {"ingested": inserted, "total": len(results), "results": results}


@app.get("/api/feedback/metrics")
def feedback_metrics():
    m = model().report
    fp_cost = m.get("fp_cost", 5)
    fn_cost = m.get("fn_cost", 100)
    overlay = None
    if app.state.demo:
        with app.state.feedback_lock:
            overlay = dict(app.state.feedback_overlay)
    data = app.state.store.feedback_metrics(fp_cost=fp_cost, fn_cost=fn_cost, overlay=overlay)
    if not app.state.demo:
        _update_feedback_gauges(data)
    return {**data, "demo": app.state.demo}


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
    overlay = None
    if app.state.demo:
        with app.state.feedback_lock:
            overlay = dict(app.state.feedback_overlay)
    outcome = app.state.store.get_feedback(event_id, overlay=overlay)
    return detail(row, outcome)


@app.get("/api/rolling")
def rolling(delay: Literal["7", "14", "30"] = "14"):
    paths = {"7": "reports/rolling-7d.json", "14": "reports/rolling.json", "30": "reports/rolling-30d.json"}
    return FileResponse(paths[delay])


@app.get("/api/maturity")
def maturity():
    return FileResponse("reports/maturity.json")


@app.get("/api/load-tests")
def load_tests():
    return [json.loads(Path(f"reports/stream-{name}.json").read_text()) for name in ("load", "stress")]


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
