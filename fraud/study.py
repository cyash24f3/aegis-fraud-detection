"""Compare validation objectives, exact review queues and frozen online thresholds."""

import hashlib
import json
import os
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .evaluation import metrics, operating_point, optimal, top_k
from .features import COLUMNS, DATA, EXTENDED, boundaries, matrix, read_data
from .model import logits

BUDGETS = (1, 2, 5, 10)
FP, FN = 5, 100


def candidates():
    common = {"n_estimators": 175, "learning_rate": 0.075, "n_jobs": 4, "random_state": 42}
    regular = {
        "n_estimators": 350,
        "learning_rate": 0.045,
        "n_jobs": 4,
        "random_state": 42,
        "reg_lambda": 5,
    }
    for suffix in ("", " + behavior"):
        yield "XGBoost" + suffix, xgb.XGBClassifier(**common, tree_method="hist", max_depth=7)
        yield "LightGBM" + suffix, lgb.LGBMClassifier(**common, verbosity=-1, num_leaves=47)
    yield (
        "XGBoost tuned",
        xgb.XGBClassifier(
            **regular, tree_method="hist", max_depth=8, min_child_weight=12, colsample_bytree=0.85
        ),
    )
    yield (
        "LightGBM tuned",
        lgb.LGBMClassifier(
            **regular, verbosity=-1, num_leaves=63, min_child_samples=80, colsample_bytree=0.85
        ),
    )
    yield (
        "CatBoost",
        CatBoostClassifier(
            iterations=350,
            depth=8,
            learning_rate=0.075,
            random_seed=42,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        ),
    )


def validate(y, p):
    t = optimal(y, p, FP, FN)
    result = dict(
        ap=float(average_precision_score(y, p)),
        threshold=t,
        **operating_point(y, p >= t, FP, FN),
        budgets={},
    )
    for b in BUDGETS:
        k = len(y) * b // 100
        cutoff = optimal(y, p, FP, FN, capacity=k)
        result["budgets"][str(b)] = {
            "threshold": cutoff,
            "queue": top_k(y, p, k, FP, FN),
            "online": operating_point(y, p >= cutoff, FP, FN),
        }
    return result


def select(results):
    return {
        "ap": max(results, key=lambda n: results[n]["ap"]),
        "cost": min(results, key=lambda n: results[n]["cost"]),
        "budgets": {
            str(b): min(results, key=lambda n: results[n]["budgets"][str(b)]["online"]["cost"])
            for b in BUDGETS
        },
    }


def evaluate(y, p, validation):
    result = metrics(y, p, validation["threshold"], FP, FN)
    result["budgets"] = {}
    for b, policy in validation["budgets"].items():
        result["budgets"][b] = {
            "queue": top_k(y, p, len(y) * int(b) // 100, FP, FN),
            "online": operating_point(y, p >= policy["threshold"], FP, FN),
        }
    return result


def run():
    with DATA.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    frame = read_data()
    y = frame["label"].to_numpy()
    fit, cal, val, test = boundaries(frame["ts"].to_numpy())
    X = matrix(frame, extended=True)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("ieee-cis-capacity")
    validation, holdout, params = {}, {}, {}
    for name, model in candidates():
        print("Fitting", name, flush=True)
        width = len(COLUMNS) if name in ("XGBoost", "LightGBM") else len(EXTENDED)
        model.fit(X[fit, :width], y[fit])
        future = X[cal.start :, :width]
        prob = (
            model.booster_.predict(future, num_threads=4)
            if isinstance(model, lgb.LGBMClassifier)
            else model.predict_proba(future)[:, 1]
        )
        margin = logits(prob.astype(float))
        lr = LogisticRegression(C=100, solver="liblinear", random_state=42).fit(
            margin[: len(y[cal]), None], y[cal]
        )
        p = expit(lr.coef_[0, 0] * margin + lr.intercept_[0])
        validation[name] = validate(y[val], p[len(y[cal]) : test.start - cal.start])
        holdout[name] = p[-len(y[test]) :]
        params[name] = {
            k: v
            for k, v in model.get_params().items()
            if v is not None and not (isinstance(v, float) and np.isnan(v))
        }
    winners = select(validation)
    print("Selected", winners, flush=True)
    results = {}
    for name, p in holdout.items():
        v = validation[name]
        t = evaluate(y[test], p, v)
        results[name] = {"validation": v, "test": t, "parameters": params[name]}
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, "sha256": digest, "fp_cost": FP, "fn_cost": FN})
            mlflow.log_metrics(
                {
                    "validation_ap": v["ap"],
                    "validation_cost": v["cost"],
                    "test_ap": t["pr_auc"],
                    "test_cost": t["cost"],
                }
            )
            for b, policy in t["budgets"].items():
                mlflow.log_metrics(
                    {f"{key}_at_{b}pct": policy["queue"][key] for key in ("precision", "recall")}
                )
            mlflow.log_dict(results[name], "evaluation.json")
    report = {
        "sha256": digest,
        "fp_cost": FP,
        "fn_cost": FN,
        "features": EXTENDED,
        "test_rows": len(y[test]),
        "test_frauds": int(y[test].sum()),
        "validation_rows": len(y[val]),
        "selected": winners,
        "models": results,
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/capacity.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
