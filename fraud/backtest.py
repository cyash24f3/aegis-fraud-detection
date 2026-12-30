"""Walk-forward scoring for daily review queues, with a simulated outcome feed."""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import xgboost as xgb
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from .evaluation import operating_point
from .features import BASELINE_COLUMNS, COLUMNS, DATA, DAY, matrix, read_data

BUDGETS = (1, 2, 5, 10)
FOLDS, TEST_DAYS, FIT_DAYS, CAL_DAYS = 5, 14, 60, 10
KEYS = ("entity", "amount", "entity_amount")
OUTCOMES = [
    f"{key}_{name}" for key in KEYS for name in ("mature_count", "known_frauds", "smoothed_rate")
]
SCHEMA = COLUMNS + OUTCOMES
WIDTHS = {
    "baseline": len(BASELINE_COLUMNS),
    "activity": len(COLUMNS),
    "challenger": len(SCHEMA),
}


def history(frame, delay):
    """Sequential delayed-outcome state, observing strictly mature labels only."""
    if delay < 0:
        raise ValueError("Delay must be nonnegative")
    rows = list(frame.select("ts", "entity", "amount", "label").iter_rows())
    if any(a[0] > b[0] for a, b in itertools.pairwise(rows)):
        raise ValueError("Unsorted events")

    def keys(row):
        _, entity, amount, _ = row
        return (entity, amount, (entity, amount))

    # Strings, floats and tuples occupy disjoint namespaces.
    totals = Counter()
    frauds = Counter()
    next_tx = mature = 0
    extra = np.empty((len(rows), len(OUTCOMES)), dtype=np.float32)
    for i, row in enumerate(rows):
        t = row[0]
        while next_tx < i and rows[next_tx][0] < t:
            next_tx += 1
        while mature < next_tx and rows[mature][0] + delay * DAY < t:
            prev = rows[mature]
            if prev[3] not in (0, 1):
                raise ValueError("Missing mature outcome")
            for k in keys(prev):
                totals[k] += 1
                frauds[k] += prev[3]
            mature += 1
        outcomes = []
        for k in keys(row):
            # Fixed Beta(1, 19) smoothing, independent of all future rows.
            n = totals.get(k, 0)
            f = frauds.get(k, 0)
            outcomes.extend([n, f, (f + 1) / (n + 20)])
        extra[i] = outcomes
    return extra


def features(frame, delay):
    return np.column_stack((matrix(frame), history(frame, delay)))


def windows(times, as_of, delay, *, folds=FOLDS):
    """Day numbers and all temporal slices use exclusive upper endpoints."""
    if delay < 0 or folds < 1 or as_of > times[-1] // DAY:
        raise ValueError("Invalid label delay or observation day")
    end = as_of - delay
    first = end - folds * TEST_DAYS
    if (first - delay - CAL_DAYS - FIT_DAYS) * DAY < times[0]:
        raise ValueError("Insufficient history for requested delay")
    for origin in range(first, end, TEST_DAYS):
        cutoff = origin - delay
        days = [cutoff - CAL_DAYS - FIT_DAYS, cutoff - CAL_DAYS, cutoff, origin, origin + TEST_DAYS]
        a, b, c, d, e = map(int, np.searchsorted(times, np.array(days) * DAY))
        if not (a < b < c <= d < e):
            raise ValueError("Empty evaluation window")
        yield days, slice(a, b), slice(b, c), slice(d, e)


def fit_model(x, y, fit, cal):
    clf = xgb.XGBClassifier(
        n_estimators=175,
        learning_rate=0.075,
        n_jobs=4,
        random_state=42,
        tree_method="hist",
        max_depth=7,
    )
    clf.fit(x[fit], y[fit])
    booster = clf.get_booster()
    raw = booster.inplace_predict(x[cal], predict_type="margin")
    lr = LogisticRegression(C=100, solver="liblinear", random_state=42).fit(
        raw[:, None].astype(float), y[cal]
    )
    slope = float(lr.coef_[0, 0])
    if slope <= 0:
        raise ValueError("Invalid calibration slope")
    return booster, [slope, float(lr.intercept_[0])]


def predict(model, x):
    booster, (slope, intercept) = model
    p = expit(slope * booster.inplace_predict(x, predict_type="margin").astype(float) + intercept)
    if not np.isfinite(p).all():
        raise ValueError("Non-finite scores")
    return p


def daily_indices(times, p, budget):
    if budget not in BUDGETS or len(times) != len(p) or np.any(np.diff(times) < 0):
        raise ValueError("Invalid queue input")
    boundaries = np.r_[0, np.flatnonzero(np.diff(times // DAY)) + 1, len(times)]
    for start, end in itertools.pairwise(boundaries):
        k = (end - start) * budget // 100
        yield start + np.argsort(-p[start:end], kind="stable")[:k]


def evaluate(times, y, p):
    queues = {}
    for budget in BUDGETS:
        mask = np.zeros(len(y), dtype=bool)
        for idx in daily_indices(times, p, budget):
            mask[idx] = True
        queues[str(budget)] = operating_point(y, mask, 5, 100)
    return {
        "ap": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "queues": queues,
    }


def gate(folds, pooled, *, expected_folds=FOLDS):
    def precision(m, b="5"):
        return m["queues"][b]["precision"]

    ref = pooled["baseline"]
    new = pooled["challenger"]
    wins = sum(precision(f["challenger"]) > precision(f["baseline"]) for f in folds)
    majority = expected_folds // 2 + 1
    checks = {
        "complete_folds": len(folds) == expected_folds and all(f["frauds"] >= 100 for f in folds),
        "majority_wins_at_5": wins >= majority,
        "gain_at_5_at_least_1pp": precision(new) >= precision(ref) + 0.01,
        "no_budget_regression": all(precision(new, b) >= precision(ref, b) for b in ("1", "2", "10")),
        "no_ap_regression": new["ap"] >= ref["ap"],
        "brier_tolerance": new["brier"] <= ref["brier"] + 0.001,
        "latest_fold_noninferior": precision(folds[-1]["challenger"])
        >= precision(folds[-1]["baseline"]),
    }
    return {"wins_at_5": wins, "checks": checks, "passed": all(checks.values())}


def backtest(frame, as_of, delay, *, n_folds=FOLDS):
    # Never access outcomes still pending at the reporting date for evaluation.
    times = frame["ts"].to_numpy()
    splits = list(windows(times, as_of, delay, folds=n_folds))
    end = splits[-1][-1].stop
    observed = frame.head(end)
    y = observed["label"].to_numpy()
    if not np.isin(y, [0, 1]).all() or observed["id"].n_unique() != end:
        raise ValueError("Expected unique events with mature binary labels")
    if len(np.unique(times[splits[0][-1].start : end] // DAY)) != n_folds * TEST_DAYS:
        raise ValueError("Missing evaluation day")
    x = features(observed, delay)
    scores = {n: [] for n in WIDTHS}
    folds = []
    for days, fit, cal, test in splits:
        print("Scoring days", days[-2:], flush=True)
        fold = {
            "fit_start": days[0],
            "calibration_start": days[1],
            "label_cutoff": days[2],
            "test_start": days[3],
            "test_end": days[4],
            "fit_rows": fit.stop - fit.start,
            "calibration_rows": cal.stop - cal.start,
            "pending_rows": test.start - cal.stop,
            "rows": test.stop - test.start,
            "frauds": int(y[test].sum()),
        }
        for name, width in WIDTHS.items():
            model = fit_model(x[:, :width], y, fit, cal)
            p = predict(model, x[test, :width])
            if name == "challenger":
                challenger = model
            scores[name].append(p)
            fold[name] = evaluate(times[test], y[test], p)
        folds.append(fold)
    span = slice(splits[0][-1].start, end)
    pooled = {
        name: evaluate(times[span], y[span], np.concatenate(parts)) for name, parts in scores.items()
    }
    report = {
        "as_of": as_of,
        "label_delay_days": delay,
        "fit_days": FIT_DAYS,
        "calibration_days": CAL_DAYS,
        "test_days": TEST_DAYS,
        "rows": len(y[span]),
        "frauds": int(y[span].sum()),
        "columns": SCHEMA,
        "folds": folds,
        "pooled": pooled,
        "gate": gate(folds, pooled, expected_folds=n_folds),
    }
    # Last fold's challenger is the exact model whose metrics are available for promotion.
    return report, challenger, (x[test], times[test], y[test])


def run(source, delay, as_of, output, n_folds=FOLDS):
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    frame = read_data(source)
    # Reserve the last complete day for a shadow queue without consulting its labels.
    if as_of is None:
        as_of = int(frame["ts"][-1] // DAY) - 1
    report, model, latest = backtest(frame, as_of, delay, n_folds=n_folds)
    report["sha256"] = digest
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["gate"], flush=True)
    return report, model, latest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--delay", type=int, default=14)
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument("--as-of", type=int)
    parser.add_argument("--output", type=Path, default=Path("reports/rolling.json"))
    args = parser.parse_args()
    run(args.source, args.delay, args.as_of, args.output, args.folds)
