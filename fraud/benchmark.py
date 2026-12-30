import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np

from .features import matrix, read_data
from .model import Scorer


def run(count, url, workers):
    frame = read_data().tail(15000)
    x = matrix(frame)[-count:]
    scorer = Scorer()

    def measure(run_one):
        def call(i):
            start = time.perf_counter()
            run_one(i)
            return (time.perf_counter() - start) * 1000

        for i in range(10):
            call(i)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            start = time.perf_counter()
            elapsed = list(pool.map(call, range(count)))
            rate = count / (time.perf_counter() - start)
        return {
            "p50_ms": float(np.median(elapsed)),
            "p95_ms": float(np.percentile(elapsed, 95)),
            "p99_ms": float(np.percentile(elapsed, 99)),
            "transactions_per_second": rate,
        }

    results = {
        "platform": platform.platform(),
        "version": scorer.version,
        "requests": count,
        "workers": workers,
        "prediction_with_shap": measure(lambda i: scorer.score(x[i])),
    }
    if url:
        with httpx.Client(base_url=url, timeout=30) as client:
            payloads = frame.drop("label").tail(count).to_dicts()

            def send(i):
                tx = {**payloads[i], "id": uuid4().hex, "entity": uuid4().hex}
                client.post("/api/score", json=tx).raise_for_status()

            results["http_new_entities"] = measure(send)
    print(json.dumps(results, indent=2))
    Path("reports/benchmark.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1000, choices=range(10, 5001), metavar="N")
    parser.add_argument("--url", help="Use a disposable server. This inserts new rows.")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.count, args.url, args.workers)
