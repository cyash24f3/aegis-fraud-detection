"""Only the test Compose project is stopped or removed. Never use production URLs."""

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import redis
from confluent_kafka import Consumer, Producer, TopicPartition
from sqlalchemy import select

from fraud import stream
from fraud.demo import RELEASE, samples
from fraud.features import COLUMNS
from fraud.load import isolated_services
from fraud.model import Scorer
from fraud.store import Conflict, Store, events


@pytest.fixture(scope="module")
def services(request):
    if not request.config.getoption("--services"):
        pytest.skip("Run make integration with Docker")
    with isolated_services() as compose:
        yield compose


@pytest.fixture
def store(services):
    pg = services("port", "postgres", "5432")
    cache = services("port", "redis", "6379")
    db = Store(f"postgresql+psycopg://postgres:disposable@{pg}/postgres", f"redis://{cache}/0")
    yield db
    db.cache.close()
    db.db.dispose()


def test_concurrent_duplicates_and_cache_recovery(store, services):
    scorer = Scorer(release=RELEASE)
    tx = next(samples())
    assert store.cache.ping()
    # Pause the server without changing its ephemeral port, keeping the client alive.
    services("pause", "redis")
    try:
        with pytest.raises(redis.exceptions.TimeoutError):
            store.cache.ping()
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: store.score(tx, scorer), range(4)))
        assert sum(fresh for _, fresh in results) == 1
        assert all(r == results[0][0] for r, _ in results)
        with pytest.raises(Conflict):
            store.score(dict(tx, amount=1), scorer)
    finally:
        services("unpause", "redis")
    assert store.cache.ping()
    assert store.score(tx, scorer) == (results[0][0], False)
    other = dict(tx, id="after", ts=tx["ts"] + 1)
    saved, fresh = store.score(other, scorer)
    assert fresh and saved["features"][COLUMNS.index("count_24h")] == 1
    assert store.cache.get("aegis:event:after")
    assert store.score(other, scorer) == (saved, False)
    assert store.search(tx["id"], "", 5, 0, 0)["total"] == 1
    assert sum(b["count"] for b in store.overview(1)["series"]) == 2
    fb, fb_fresh = store.record_feedback(
        {"id": tx["id"], "fraud": True, "reported_ts": tx["ts"] + 35 * 86400, "source": "chargeback"}
    )
    assert fb_fresh and fb["delay_days"] == 35.0
    fb_metrics = store.feedback_metrics()
    assert fb_metrics["labeled"] == 1 and fb_metrics["total_transactions"] == 2


def test_consumer_redelivery_after_post_commit_failure(store, monkeypatch):
    broker = "127.0.0.1:19092"
    monkeypatch.setattr(stream, "BROKERS", broker)
    stream.ensure_topics()
    scorer = Scorer(release=RELEASE)
    tx = dict(next(samples()), id="retry", entity="consumer")
    attempts = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if payload == {}:
                self.send_error(422)
                return
            _, fresh = store.score(payload, scorer)
            attempts.append(fresh)
            self.send_response(503 if len(attempts) == 1 else 200)
            self.end_headers()

    producer = Producer({"bootstrap.servers": broker})
    stream.deliver(producer, stream.TOPIC, "consumer", json.dumps(tx))
    stream.deliver(producer, stream.TOPIC, "consumer", "{}")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cmd = [sys.executable, "-m", "fraud.stream", "consume"]
        env = {**os.environ, "BROKERS": broker, "API_URL": f"http://127.0.0.1:{server.server_port}"}
        try:
            failed = subprocess.run(
                cmd, env=env, check=False, timeout=40, capture_output=True, text=True
            )
            assert failed.returncode != 0 and "503" in failed.stderr, failed.stderr
            assert attempts == [True]
            probe = Consumer(
                {"bootstrap.servers": broker, "group.id": "aegis-v1", "enable.auto.commit": False}
            )
            with subprocess.Popen(cmd, env=env) as restarted:
                try:
                    deadline = time.monotonic() + 45
                    while time.monotonic() < deadline:
                        offset = probe.committed([TopicPartition(stream.TOPIC, 0)], timeout=5)[0].offset
                        if offset == 2:
                            break
                        assert restarted.poll() is None
                        time.sleep(0.3)
                    assert offset == 2
                    assert attempts == [True, False]
                    probe.assign([TopicPartition("transactions.dlq", 0, 0)])
                    dead = probe.poll(10)
                    assert dead and not dead.error() and dead.value() == b"{}"
                    with store.db.connect() as conn:
                        assert conn.scalars(select(events.c.id).where(events.c.id == "retry")).all() == [
                            "retry"
                        ]
                finally:
                    probe.close()
                    restarted.terminate()
                    restarted.wait(timeout=15)
        finally:
            server.shutdown()
            thread.join(timeout=5)
