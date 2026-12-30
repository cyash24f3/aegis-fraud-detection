import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score


def optimal(y, p, fp, fn):
    """Scan descending unique scores, including the approve-all policy."""
    order = np.argsort(-p)
    scores, target = p[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(y) - 1]
    tp = np.cumsum(target)[ends]
    cost = (ends + 1 - tp) * fp + (target.sum() - tp) * fn
    if target.sum() * fn <= cost.min():
        return float(np.nextafter(scores[0], np.inf))
    return float(scores[ends[cost.argmin()]])


def metrics(y, p, t, fp, fn):
    tn, fpos, fneg, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel().tolist()
    actual, pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall": tp / (tp + fneg),
        "fpr": fpos / (tn + fpos),
        "brier": float(brier_score_loss(y, p)),
        "cost": fp * fpos + fn * fneg,
        "tn": tn,
        "fp": fpos,
        "fn": fneg,
        "tp": tp,
        "reliability": list(zip(pred.tolist(), actual.tolist())),
    }
