"""At-least-once delivery. Commit only after a durable score or DLQ acknowledgement."""

import argparse
import json
import os
import signal
import time
from uuid import uuid4

import httpx
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic

BROKERS = os.getenv("BROKERS", "localhost:19092")
TOPIC = "transactions"
API = os.getenv("API_URL", "http://localhost:8000")


def deliver(producer, topic, key, value):
    errors = []
    producer.produce(topic, key=key, value=value, on_delivery=lambda err, msg: errors.append(err))
    if producer.flush(15) or not errors or errors[0]:
        raise RuntimeError(f"Delivery failed: {errors}")


def ensure_topics(partitions=1, *, brokers=None):
    admin = AdminClient({"bootstrap.servers": brokers or BROKERS})
    futures = admin.create_topics(
        [
            NewTopic(name, num_partitions=partitions, replication_factor=1)
            for name in (TOPIC, "transactions.dlq")
        ]
    )
    for future in futures.values():
        try:
            future.result()
        except KafkaException as e:
            if e.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


def consume(on_commit=None):
    stopping = False

    def request_shutdown(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_shutdown)
    ensure_topics()
    consumer = Consumer(
        {
            "bootstrap.servers": BROKERS,
            "group.id": "aegis-v1",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
            "session.timeout.ms": 10000,
        }
    )
    consumer.subscribe([TOPIC])
    producer = Producer({"bootstrap.servers": BROKERS})
    try:
        with httpx.Client(base_url=API, timeout=10) as client:
            while not stopping:
                msg = consumer.poll(1)
                if not msg:
                    continue
                if msg.error():
                    raise KafkaException(msg.error())
                r = client.post(
                    "/api/score", content=msg.value(), headers={"content-type": "application/json"}
                )
                if r.status_code in (400, 409, 422):
                    deliver(producer, "transactions.dlq", msg.key(), msg.value())
                else:
                    r.raise_for_status()
                offsets = consumer.commit(message=msg, asynchronous=False)
                for partition in offsets:
                    if partition.error:
                        raise KafkaException(partition.error)
                if on_commit is not None:
                    on_commit(msg, r.status_code)
    finally:
        consumer.close()


def replay(n, interval, append=False):
    from .features import read_data

    producer = Producer({"bootstrap.servers": BROKERS})
    if n < 1 or interval < 0:
        raise ValueError("Expected a positive count and nonnegative interval")
    frame = read_data().drop("label").tail(n)
    if append:
        res = httpx.get(f"{API}/api/overview")
        res.raise_for_status()
        shift = res.json()["end"] + 1 - frame["ts"][0]
        prefix = "replay-" + uuid4().hex[:8] + "-"
    for tx in frame.iter_rows(named=True):
        if append:
            tx["id"] = prefix + tx["id"]
            tx["ts"] += shift
        deliver(producer, TOPIC, tx["entity"], json.dumps(tx))
        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["replay", "consume"])
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--interval", type=float, default=0.1)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Assign fresh IDs and shift the batch after the last stored event",
    )
    args = parser.parse_args()
    if args.mode == "consume":
        consume()
    else:
        replay(args.count, args.interval, args.append)
