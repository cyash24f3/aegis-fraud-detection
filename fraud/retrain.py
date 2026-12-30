"""Scheduled retraining, atomic promotion and bounded daily queues for the batch ranker."""

import argparse
import fcntl
import hashlib
import json
import logging
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import xgboost as xgb

from .backtest import BUDGETS, SCHEMA, TEST_DAYS, backtest, daily_indices, evaluate, features, predict
from .features import DATA, DAY, read_data
from .model import ROOT

REGISTRY = ROOT / "queues"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def state(root):
    path = root / "state.json"
    return json.loads(path.read_text()) if path.exists() else {}


def load(root, version):
    folder = root / version
    meta = json.loads((folder / "release.json").read_text())
    path = folder / "model.ubj"
    if meta["columns"] != SCHEMA or meta["model_sha256"] != digest(path):
        raise ValueError("Incompatible or corrupted ranker")
    booster = xgb.Booster()
    booster.load_model(path)
    booster.set_param({"nthread": 4})
    if (
        len(meta["calibration"]) != 2
        or not np.isfinite(meta["calibration"]).all()
        or meta["calibration"][0] <= 0
    ):
        raise ValueError("Invalid ranker calibration")
    if booster.num_features() != len(SCHEMA):
        raise ValueError("Incorrect model width")
    return (booster, meta["calibration"]), meta


def beats_incumbent(new, old):
    return (
        new["queues"]["5"]["precision"] > old["queues"]["5"]["precision"]
        and new["ap"] >= old["ap"]
        and new["brier"] <= old["brier"] + 0.001
    )


def review(root, report, model, latest, version):
    # Caller holds the registry lock. A failed write or preflight leaves the old pointer intact.
    folder = root / version
    folder.mkdir()
    current = state(root)
    active = current.get("active")
    x, times, y = latest
    checks = dict(report["gate"]["checks"])
    if active:
        incumbent, meta = load(root, active)
        if (
            meta["delay"] != report["label_delay_days"]
            or report["folds"][-1]["test_start"] < meta["evaluated_until"]
        ):
            raise ValueError("An independent mature window with the same label delay is required")
        old = evaluate(times, y, predict(incumbent, x))
        report["incumbent_latest"] = old
        checks["beats_incumbent"] = beats_incumbent(report["folds"][-1]["challenger"], old)
    path = folder / "model.ubj"
    model[0].save_model(path)
    write(
        folder / "release.json",
        {
            "version": version,
            "columns": SCHEMA,
            "calibration": model[1],
            "model_sha256": digest(path),
            "delay": report["label_delay_days"],
            "as_of": report["as_of"],
            "evaluated_until": report["folds"][-1]["test_end"],
        },
    )
    restored, _ = load(root, version)
    probabilities = predict(restored, x)
    np.testing.assert_allclose(probabilities, predict(model, x), atol=1e-7)
    if evaluate(times, y, probabilities) != report["folds"][-1]["challenger"]:
        raise ValueError("Saved model does not reproduce its evaluation")
    passed = report["gate"]["passed"] and all(checks.values())
    decision = {"version": version, "incumbent": active, "promoted": passed, "checks": checks}
    write(folder / "report.json", report)
    write(folder / "decision.json", decision)
    current.update(
        last_attempt=version,
        sha256=report["sha256"],
        as_of=report["as_of"],
        delay=report["label_delay_days"],
    )
    if passed:
        current.update(active=version, previous=active)
    write(root / "state.json", current)
    return decision


def retrain(source=DATA, root=REGISTRY, delay=14):
    with locked(root):
        status = state(root)
        sha = digest(source)
        if status and delay != status["delay"]:
            raise ValueError("Use a separate queue registry for a different label delay")
        if status.get("sha256") == sha:
            return {"skipped": "unchanged data"}
        frame = read_data(source)
        as_of = int(frame["ts"][-1] // DAY) - 1
        if status and as_of < status["as_of"] + TEST_DAYS:
            return {"skipped": "waiting for 14 fresh days"}
        report, model, latest = backtest(frame, as_of, delay)
        if digest(source) != sha:
            raise RuntimeError("Source changed during training")
        report["sha256"] = sha
        version = datetime.now(UTC).strftime("q%Y%m%d-%H%M%S-") + uuid4().hex[:8]
        return review(root, report, model, latest, version)


def rollback(root):
    with locked(root):
        current = state(root)
        previous = current.get("previous")
        if not previous:
            raise ValueError("No previous ranker")
        load(root, previous)
        current.update(active=previous, previous=current["active"])
        write(root / "state.json", current)
        return current


def rank(source, root, budget, day=None):
    with locked(root):
        version = state(root).get("active")
        if not version:
            raise ValueError("No approved ranker")
        model, meta = load(root, version)
        frame = read_data(source)
        last = int(frame["ts"][-1] // DAY) - 1
        if day is None:
            day = last
        if day < meta["as_of"] or day > last:
            raise ValueError("Expected a complete day after evaluation")
        times = frame["ts"].to_numpy()
        start, end = map(int, np.searchsorted(times, [day * DAY, (day + 1) * DAY]))
        if end <= start:
            raise ValueError("Empty day")
        x = features(frame.head(end), meta["delay"])[start:]
        risk = predict(model, x)
        ids = frame["id"].slice(start, end - start).to_list()
        idx = next(daily_indices(times[start:end], risk, budget))
        rows = [{"id": ids[i], "risk": float(risk[i])} for i in idx]
        path = root / f"queue-{version}-{day}-{budget}.json"
        write(path, {"model": version, "day": day, "budget": budget, "events": len(ids), "queue": rows})
        return {"file": str(path), "events": len(ids), "reviews": len(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "watch", "rank", "rollback"))
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--delay", type=int, default=14)
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=5)
    parser.add_argument("--day", type=int)
    args = parser.parse_args()
    if args.action == "rollback":
        print(rollback(args.registry))
    elif args.action == "rank":
        print(rank(args.source, args.registry, args.budget, args.day))
    elif args.action == "run":
        print(retrain(args.source, args.registry, args.delay))
    else:
        while True:
            try:
                print(retrain(args.source, args.registry, args.delay), flush=True)
            except Exception:
                logging.getLogger(__name__).exception(
                    "Ranker update failed. Keeping the previous version."
                )
            time.sleep(86400)
