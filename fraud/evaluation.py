import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score


def optimal(y, p, fp, fn, *, capacity=None):
    """Scan descending unique scores, including the approve-all policy."""
    order = np.argsort(-p)
    scores, target = p[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(y) - 1]
    if capacity is not None:
        if not 0 <= capacity <= len(y):
            raise ValueError("Invalid review capacity")
        ends = ends[ends < capacity]
    tp = np.cumsum(target)[ends]
    cost = (ends + 1 - tp) * fp + (target.sum() - tp) * fn
    if not len(ends) or target.sum() * fn <= cost.min():
        return float(np.nextafter(scores[0], np.inf))
    return float(scores[ends[cost.argmin()]])


def metrics(y, p, t, fp, fn):
    tn, fpos, fneg, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel().tolist()
    actual, pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": tp / (tp + fpos) if tp + fpos else 0.0,
        "reviewed": tp + fpos,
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


def operating_point(y, selected, fp, fn):
    reviewed = int(selected.sum())
    tp = int(y[selected].sum())
    frauds = int(y.sum())
    false_alarms = reviewed - tp
    missed = frauds - tp
    return {
        "reviewed": reviewed,
        "tp": tp,
        "fp": false_alarms,
        "fn": missed,
        "precision": tp / reviewed if reviewed else 0,
        "recall": tp / frauds if frauds else 0,
        "fpr": false_alarms / max(1, len(y) - frauds),
        "cost": false_alarms * fp + missed * fn,
    }


def top_k(y, scores, k, fp, fn):
    """Exactly k cases, with ties resolved by input order (event time then ID)."""
    if not 0 <= k <= len(y):
        raise ValueError("Invalid queue size")
    selected = np.zeros(len(y), dtype=bool)
    selected[np.argsort(-scores, kind="stable")[:k]] = True
    return operating_point(y, selected, fp, fn)
