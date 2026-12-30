"""Simulate 0–90 day chargeback maturity delays on the chronological holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from .evaluation import operating_point, optimal, top_k
from .features import COLUMNS, DATA, DAY, boundaries, matrix, read_data
from .model import logits

DELAYS = (0, 14, 30, 60, 90)
FP, FN = 5, 100


def _fit_and_score(X, y_fit, y_cal, fit_idx, cal_idx, test_idx):
    clf = xgb.XGBClassifier(
        n_estimators=225,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        max_depth=7,
        tree_method="hist",
        n_jobs=4,
        random_state=42,
    )
    clf.fit(X[fit_idx], y_fit)
    cal_raw = logits(clf.predict_proba(X[cal_idx])[:, 1].astype(float))
    test_raw = logits(clf.predict_proba(X[test_idx])[:, 1].astype(float))
    lr = LogisticRegression(C=100, solver="liblinear", random_state=42).fit(
        cal_raw[:, None], y_cal
    )
    slope, intercept = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    p_cal = expit(slope * cal_raw + intercept)
    p_test = expit(slope * test_raw + intercept)
    threshold = optimal(y_cal, p_cal, FP, FN)
    return p_test, threshold


def _summarize(y_test, p_test, threshold):
    online = operating_point(y_test, p_test >= threshold, FP, FN)
    queue_5 = top_k(y_test, p_test, len(y_test) * 5 // 100, FP, FN)
    mean_pred = float(np.mean(p_test))
    actual_rate = float(np.mean(y_test))
    return {
        "pr_auc": float(average_precision_score(y_test, p_test)),
        "brier": float(brier_score_loss(y_test, p_test)),
        "threshold": float(threshold),
        "mean_predicted_risk": mean_pred,
        "actual_fraud_rate": actual_rate,
        "calibration_ratio": mean_pred / actual_rate if actual_rate else 0.0,
        "online": online,
        "queue_5pct": queue_5,
    }


def simulate_maturity(frame, X=None, delays=DELAYS):
    """Compare maturity-aware gap training against naive right-censored training."""
    times = frame["ts"].to_numpy()
    y = frame["label"].to_numpy()
    if X is None:
        X = matrix(frame)
    _, _, _, test = boundaries(times)
    deploy_ts = int(times[test.start])
    test_idx = np.arange(test.start, test.stop)
    y_test = y[test_idx]

    # Deterministic per-fraud chargeback arrival fraction in [0.15, 1.0] of max delay.
    rng = np.random.default_rng(2026)
    arrival_frac = rng.uniform(0.15, 1.0, size=len(y))

    fit_span = 95 * DAY
    cal_span = 15 * DAY

    scenarios = []
    for delay in delays:
        delay_sec = delay * DAY
        # 1. Maturity-aware strategy: exclude [deploy_ts - delay, deploy_ts) completely.
        mature_end = deploy_ts - delay_sec
        cal_start = mature_end - cal_span
        fit_start = max(int(times[0]), cal_start - fit_span)
        m_fit = np.flatnonzero((times >= fit_start) & (times < cal_start))
        m_cal = np.flatnonzero((times >= cal_start) & (times < mature_end))
        p_mature, t_mature = _fit_and_score(X, y[m_fit], y[m_cal], m_fit, m_cal, test_idx)

        # 2. Naive right-censored strategy: train up to deploy_ts; immature frauds look like 0.
        n_cal_start = deploy_ts - cal_span
        n_fit_start = max(int(times[0]), n_cal_start - fit_span)
        n_fit = np.flatnonzero((times >= n_fit_start) & (times < n_cal_start))
        n_cal = np.flatnonzero((times >= n_cal_start) & (times < deploy_ts))
        if delay == 0:
            y_obs = y.copy()
        else:
            arrived = (times + arrival_frac * delay_sec) <= deploy_ts
            y_obs = np.where((y == 1) & (~arrived), 0, y)
        censored_fit = int(y[n_fit].sum() - y_obs[n_fit].sum())
        censored_cal = int(y[n_cal].sum() - y_obs[n_cal].sum())
        total_recent_frauds = int(y[n_fit].sum() + y[n_cal].sum())
        if y_obs[n_cal].sum() < 5:
            # If extreme censoring wipes out nearly all calibration positives, fall back to
            # earliest partially-observed calibration slice while preserving the observed labels.
            cal_obs_pos = np.flatnonzero(y_obs[: test.start] == 1)
            fallback_start = int(cal_obs_pos[-min(50, len(cal_obs_pos))])
            n_cal = np.arange(fallback_start, test.start)
            n_fit = n_fit[n_fit < fallback_start]
        p_naive, t_naive = _fit_and_score(X, y_obs[n_fit], y_obs[n_cal], n_fit, n_cal, test_idx)

        scenarios.append(
            {
                "delay_days": delay,
                "mature_rows": int(len(m_fit) + len(m_cal)),
                "naive_censored_frauds": censored_fit + censored_cal,
                "naive_censored_share": (censored_fit + censored_cal) / max(1, total_recent_frauds),
                "maturity_aware": _summarize(y_test, p_mature, t_mature),
                "naive_right_censored": _summarize(y_test, p_naive, t_naive),
            }
        )
        print(
            f"delay={delay:2d}d | mature AP={scenarios[-1]['maturity_aware']['pr_auc']:.4f} "
            f"cal_ratio={scenarios[-1]['maturity_aware']['calibration_ratio']:.2f} "
            f"| naive AP={scenarios[-1]['naive_right_censored']['pr_auc']:.4f} "
            f"cal_ratio={scenarios[-1]['naive_right_censored']['calibration_ratio']:.2f} "
            f"censored={scenarios[-1]['naive_censored_share']:.1%}",
            flush=True,
        )

    return {
        "deploy_day": deploy_ts // DAY,
        "test_rows": len(y_test),
        "test_frauds": int(y_test.sum()),
        "features": len(COLUMNS),
        "fp_cost": FP,
        "fn_cost": FN,
        "delays": list(delays),
        "scenarios": scenarios,
    }


def run(source=DATA, output=Path("reports/maturity.json")):
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    frame = read_data(source)
    report = simulate_maturity(frame)
    report["sha256"] = digest
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path("reports/maturity.json"))
    args = parser.parse_args()
    run(args.source, args.output)
