"""Train offline, select on validation, then open the chronological holdout."""

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .autoencoder import anomaly_scores
from .evaluation import metrics, optimal
from .features import BASE, BASELINE_COLUMNS, COLUMNS, DATA, boundaries, matrix, read_data
from .model import ROOT, Scorer, activate, logits


def train(fp, fn, promote, review_budget=None, objective="ap"):
    if not 0 < min(fp, fn) or not np.isfinite([fp, fn]).all():
        raise ValueError("Costs must be finite and positive")
    with DATA.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    frame = read_data()
    times = frame["ts"].to_numpy()
    y = frame["label"].to_numpy()
    slices = boundaries(times)
    fit, cal, val, test = slices
    version = datetime.now(UTC).strftime("v%Y%m%d-%H%M%S")
    folder = ROOT / version
    folder.mkdir(exist_ok=False, parents=True)
    print("Building features", version, flush=True)
    X = matrix(frame)
    pd.DataFrame(X[fit], columns=COLUMNS).sample(min(5000, fit.stop), random_state=42).to_parquet(
        folder / "reference.parquet"
    )
    splits = {
        name: {
            "rows": len(y[s]),
            "frauds": int(y[s].sum()),
            "start": int(times[s.start]),
            "end": int(times[s.stop - 1]),
        }
        for name, s in zip(("train", "calibration", "validation", "test"), slices)
    }
    print(splits, flush=True)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("ieee-cis")
    rich_common = {
        "n_estimators": 225,
        "learning_rate": 0.06,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "n_jobs": 4,
        "random_state": 42,
    }
    base_common = {"n_estimators": 175, "learning_rate": 0.075, "n_jobs": 4, "random_state": 42}
    models = {
        "XGBoost": (
            xgb.XGBClassifier(**rich_common, tree_method="hist", max_depth=7),
            len(COLUMNS),
        ),
        "LightGBM": (
            lgb.LGBMClassifier(**rich_common, verbosity=-1, num_leaves=47),
            len(COLUMNS),
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=80, n_jobs=4, max_depth=18, min_samples_leaf=8, random_state=42
            ),
            len(COLUMNS),
        ),
        "XGBoost (24h baseline)": (
            xgb.XGBClassifier(**base_common, tree_method="hist", max_depth=7),
            len(BASELINE_COLUMNS),
        ),
        "LightGBM (24h baseline)": (
            lgb.LGBMClassifier(**base_common, verbosity=-1, num_leaves=47),
            len(BASELINE_COLUMNS),
        ),
        "XGBoost without history": (
            xgb.XGBClassifier(**base_common, tree_method="hist", max_depth=7),
            len(BASE),
        ),
        "Autoencoder": (None, len(COLUMNS)),
    }
    capacity = None if review_budget is None else len(y[val]) * review_budget // 100
    runs = {}
    costs = {}
    cutoffs = {}
    for name, (model, width) in models.items():
        print("Fitting", name, flush=True)
        if model is None:
            raw = anomaly_scores(X[fit, :width], y[fit], X[cal.start :, :width])
        else:
            model.fit(X[fit, :width], y[fit])
            future = X[cal.start :, :width]
            prob = (
                model.booster_.predict(future, num_threads=4)
                if isinstance(model, lgb.LGBMClassifier)
                else model.predict_proba(future)[:, 1]
            )
            raw = logits(prob.astype(float))
        lr = LogisticRegression(C=100, solver="liblinear", random_state=42).fit(
            raw[: len(y[cal]), None], y[cal]
        )
        slope, offset = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        p = expit(slope * raw + offset)
        pv = p[len(y[cal]) : test.start - cal.start]
        threshold = optimal(y[val], pv, fp, fn, capacity=capacity)
        cutoffs[name] = {
            str(b): optimal(y[val], pv, fp, fn, capacity=len(y[val]) * b // 100)
            for b in (1, 2, 5, 10)
        }
        costs[name] = metrics(y[val], pv, threshold, fp, fn)["cost"]
        runs[name] = (
            float(average_precision_score(y[val], pv)),
            threshold,
            slope,
            offset,
            p[-len(y[test]) :],
        )
    eligible = ("LightGBM", "XGBoost")
    best = (
        min(eligible, key=costs.get)
        if objective == "cost"
        else max(eligible, key=lambda k: runs[k][0])
    )
    comparison = {}
    for name, (ap, t, slope, offset, p) in runs.items():
        result = metrics(y[test], p, t, fp, fn)
        result.update(validation_ap=ap, validation_cost=costs[name], threshold=t)
        comparison[name] = result
        with mlflow.start_run(run_name=f"{version} {name}"):
            mlflow.log_params(
                {
                    "version": version,
                    "model": name,
                    "features": models[name][1],
                    "fp_cost": fp,
                    "fn_cost": fn,
                    "sha256": digest,
                    "selected": name == best,
                    "objective": objective,
                    "review_budget": review_budget,
                    "seed": 42,
                    "slope": slope,
                    "intercept": offset,
                }
            )
            mlflow.log_dict(splits, "splits.json")
            mlflow.log_metrics({k: v for k, v in result.items() if k != "reliability"})
            if models[name][0] is not None:
                mlflow.log_dict(models[name][0].get_params(), "parameters.json")
    _, threshold, slope, offset, expected = runs[best]
    report = {
        "model": best,
        "cutoffs": cutoffs[best],
        "objective": objective,
        "review_budget": review_budget,
        "version": version,
        "threshold": threshold,
        "fp_cost": fp,
        "fn_cost": fn,
        "splits": splits,
        "comparison": comparison,
        "sha256": digest,
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    joblib.dump(
        {"columns": COLUMNS, "model": models[best][0], "calibration": (slope, offset)},
        folder / "bundle.joblib",
    )
    scorer = Scorer(version)
    sample = X[test][:64]
    p, phi = scorer.predict(sample)
    np.testing.assert_allclose(p, expected[: len(p)], atol=1e-5)
    import shap

    explanation = shap.TreeExplainer(models[best][0])(sample)
    np.testing.assert_allclose(phi[:, :-1], explanation.values, atol=1e-5)
    shap.summary_plot(explanation.values, sample, feature_names=COLUMNS, show=False)
    import matplotlib.pyplot as plt

    plt.savefig(folder / "shap.png", bbox_inches="tight")
    plt.savefig(Path("reports/shap.png"), bbox_inches="tight")
    plt.close()
    with mlflow.start_run(run_name=f"{version} release"):
        mlflow.log_params({"version": version, "selected_model": best})
        mlflow.log_artifacts(str(folder), artifact_path="release")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/evaluation.json").write_text(json.dumps(report, indent=2))
    if promote:
        activate(version)
    print(best, version, threshold, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp", type=float, default=5)
    parser.add_argument("--fn", type=float, default=100)
    parser.add_argument("--activate", action="store_true")
    parser.add_argument(
        "--review-budget",
        type=int,
        choices=(1, 2, 5, 10),
        help="Maximum percent reviewed on validation",
    )
    parser.add_argument("--objective", choices=("ap", "cost"), default="ap")
    args = parser.parse_args()
    train(args.fp, args.fn, args.activate, args.review_budget, args.objective)
