"""Paced producer-to-offset-commit benchmark against an isolated local stack."""

import argparse
import json
import multiprocessing
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
import numpy as np
from confluent_kafka import Producer
from sqlalchemy import create_engine, select

from . import stream
from .demo import samples
from .features import DAY
from .store import events

BROKER = "127.0.0.1:19092"


@contextmanager
def isolated_services():
    prefix = ["docker", "compose", "-p", "aegis-check-" + uuid4().hex[:10], "-f", "tests/services.yaml"]

    def compose(*args):
        return subprocess.check_output([*prefix, *args], text=True).strip()

    try:
        compose("up", "-d", "--wait", "--wait-timeout", "90")
        yield compose
    finally:
        compose("down", "--volumes", "--timeout", "5")


def worker(url, path):
    stream.BROKERS = BROKER
    stream.API = url
    with open(path, "w", buffering=1) as log:

        def record(msg, status):
            done = time.monotonic()
            print(json.loads(msg.value())["id"], done, status, msg.partition(), msg.offset(), file=log)

        stream.consume(record)


def stop(proc):
    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()


def publish(index, workers, rate, seconds, start):
    producer = Producer({"bootstrap.servers": BROKER, "enable.idempotence": True, "linger.ms": 1})
    sent = {}
    errors = []

    def ack(err, msg):
        if err:
            errors.append(str(err))

    rows = list(samples())
    source = cycle(rows)
    for i in range(index, rate * seconds, workers):
        seq = i // workers
        raw = next(source)
        tx = {
            **raw,
            "id": f"load-{i}",
            "entity": f"{index}-" + raw["entity"],
            "ts": raw["ts"] + seq // len(rows) * 7 * DAY,
        }
        value = json.dumps(tx)
        time.sleep(max(0, start + i / rate - time.monotonic()))
        sent[tx["id"]] = time.monotonic()
        producer.produce(stream.TOPIC, key=tx["entity"], value=value, partition=index, on_delivery=ack)
        producer.poll(0)
    if producer.flush(30) or errors:
        raise RuntimeError(f"Producer delivery failed {errors[:3]}")
    return sent


def summarize(sent, done, start, seconds, workers):
    if set(done) != set(sent) or not sent:
        raise ValueError("Incomplete run")
    latency = np.asarray([done[k] - t for k, t in sent.items()])
    if min(latency) < 0:
        raise ValueError("Clock mismatch")
    end = max(start + seconds, max(done.values()))
    return {
        "producer_threads": workers,
        "partitions": workers,
        "consumers": workers,
        "seconds": seconds,
        "target_per_second": len(sent) / seconds,
        "sent": len(sent),
        "committed": len(done),
        "completed_in_window": sum(t <= start + seconds for t in done.values()),
        "drain_seconds": round(end - start - seconds, 4),
        "throughput_including_drain": round(len(sent) / (end - start), 3),
        "producer_to_commit_ms": {
            f"p{q}": round(float(np.percentile(latency * 1000, q)), 3) for q in (50, 95, 99)
        },
        "scheduled_to_send_p99_ms": round(
            float(
                np.percentile(
                    [
                        (t - start - int(k.split("-")[1]) * seconds / len(sent)) * 1000
                        for k, t in sent.items()
                    ],
                    99,
                )
            ),
            3,
        ),
        "completions_by_10s": [
            sum(start + i <= t < start + min(i + 10, seconds) for t in done.values())
            for i in range(0, seconds, 10)
        ],
    }


def run(seconds, workers, rate, output):
    if min(seconds, workers, rate) < 1 or workers > rate:
        raise ValueError("Expected positive duration and rate >= workers >= 1")
    with ExitStack() as stack:
        compose = stack.enter_context(isolated_services())
        db = (
            "postgresql+psycopg://postgres:disposable@"
            + compose("port", "postgres", "5432")
            + "/postgres"
        )
        cache = "redis://" + compose("port", "redis", "6379") + "/0"
        engine = create_engine(db)
        stack.callback(engine.dispose)
        sock = stack.enter_context(socket.socket())
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        api = stack.enter_context(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "fraud.api:app",
                    "--fd",
                    str(sock.fileno()),
                    "--no-access-log",
                ],
                pass_fds=(sock.fileno(),),
                env={**os.environ, "DATABASE_URL": db, "REDIS_URL": cache, "AEGIS_PUBLIC_DEMO": "0"},
            )
        )
        stack.callback(api.terminate)
        for _ in range(90):
            try:
                version = httpx.get(url + "/api/health", timeout=2).raise_for_status().json()["version"]
                break
            except httpx.TransportError:
                if api.poll() is not None:
                    raise
                time.sleep(0.5)
        else:
            raise TimeoutError("API startup")
        stream.ensure_topics(workers, brokers=BROKER)
        tmp = Path(stack.enter_context(TemporaryDirectory()))
        processes = []
        paths = [tmp / str(i) for i in range(workers)]
        for path in paths:
            proc = multiprocessing.get_context("spawn").Process(target=worker, args=(url, path))
            proc.start()
            processes.append(proc)
            stack.callback(stop, proc)
        warm = Producer({"bootstrap.servers": BROKER})
        for i in range(workers):
            tx = dict(next(samples()), id=f"warm-{i}", entity=f"warm-{i}")
            warm.produce(stream.TOPIC, partition=i, value=json.dumps(tx))
        if warm.flush(10):
            raise RuntimeError("Warmup delivery failed")
        del warm

        def read_logs():
            if any(not p.is_alive() for p in processes):
                raise RuntimeError("Consumer exited")
            for path in paths:
                if path.exists():
                    for line in path.read_text().splitlines(keepends=True):
                        if line.endswith("\n"):
                            yield line.split()

        def drain(count, timeout):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                rows = list(read_logs())
                if len(rows) >= count:
                    return rows
                time.sleep(0.5)
            raise TimeoutError(f"Only {len(rows)} of {count} records committed")

        drain(workers, 60)
        print("Warmed up", version, flush=True)
        start = time.monotonic() + 1
        sent = {}
        with ThreadPoolExecutor(workers) as pool:
            for batch in pool.map(lambda i: publish(i, workers, rate, seconds, start), range(workers)):
                sent.update(batch)
        records = drain(len(sent) + workers, 120)
        if len(records) != len(sent) + workers or any(r[2] != "200" for r in records):
            raise RuntimeError("Duplicate or rejected event")
        done = {k: float(t) for k, t, *_ in records if k.startswith("load-")}
        with engine.connect() as conn:
            persisted = dict(conn.execute(select(events.c.id, events.c.version)).all())
        if persisted != {r[0]: version for r in records}:
            raise RuntimeError("Persistence mismatch")
        report = summarize(sent, done, start, seconds, workers)
        report.update(
            version=version,
            postgres_rows=len(persisted) - workers,
            warmup_events=workers,
            host=platform.system() + " " + platform.machine(),
            errors=0,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rate", type=int, default=80)
    parser.add_argument("--output", type=Path, default=Path("reports/stream-load.json"))
    args = parser.parse_args()
    run(args.seconds, args.workers, args.rate, args.output)
