import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from .features import COLUMNS

ROOT = Path(os.getenv("MODEL_DIR", "artifacts"))


def active():
    return (ROOT / "active").read_text().strip()


def activate(version):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", version) or not (ROOT / version / "bundle.joblib").is_file():
        raise ValueError("Unknown version")
    tmp = ROOT / f".active-{os.getpid()}"
    tmp.write_text(version)
    tmp.replace(ROOT / "active")


def logits(p):
    return logit(np.clip(p, 1e-7, 1 - 1e-7))


class Scorer:
    def __init__(self, version=None, *, release=None):
        if release is not None:
            import xgboost as xgb

            bundle = json.loads((release / "release.json").read_text())
            self.report = bundle["report"]
            self.version = self.report["version"]
            self.booster = xgb.Booster()
            self.booster.load_model(release / "model.ubj")
            self.booster.set_param({"nthread": 1})
        else:
            import joblib

            self.version = version or active()
            folder = ROOT / self.version
            self.report = json.loads((folder / "report.json").read_text())
            bundle = joblib.load(folder / "bundle.joblib")
            self.model = bundle["model"]
            if self.report["model"] == "XGBoost":
                self.booster = self.model.get_booster()
        if bundle["columns"] != COLUMNS:
            raise ValueError("Model schema mismatch")
        self.slope, self.intercept = bundle["calibration"]
        self.threshold = self.report["threshold"]
        self.light = self.report["model"] == "LightGBM"

    def predict(self, x):
        # Native TreeSHAP returns contributions in raw margin units, bias last.
        if self.light:
            phi = self.model.booster_.predict(x, pred_contrib=True, num_threads=1)
        else:
            import xgboost as xgb

            phi = self.booster.predict(xgb.DMatrix(x, nthread=1), pred_contribs=True)
        margins = phi.sum(axis=1)
        probs = expit(self.slope * np.clip(margins, -16.11809555, 16.11809555) + self.intercept)
        return probs, phi

    def score(self, x):
        p, contributions = self.predict(np.asarray([x], dtype=np.float32))
        return self.result(p[0], contributions[0])

    def result(self, p, phi):
        return {
            "risk": float(p),
            "decision": "Review" if p >= self.threshold else "Approve",
            "version": self.version,
            "threshold": self.threshold,
            "base": float(phi[-1]),
            "contributions": dict(zip(COLUMNS, map(float, phi[:-1]))),
        }
