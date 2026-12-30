"""Change the active pointer after a local preflight. Only load trusted bundles."""

import argparse
import json
import re

from .features import COLUMNS
from .model import ROOT, Scorer, activate, active


def promote(version):
    if not re.fullmatch("[a-zA-Z0-9_-]+", version):
        raise ValueError("Invalid version")
    folder = ROOT / version
    for name in ("bundle.joblib", "reference.parquet", "report.json", "shap.png"):
        if not (folder / name).is_file():
            raise ValueError("Unknown or incomplete version")
    model = Scorer(version)
    score = model.score([0] * len(COLUMNS))
    if not 0 <= score["risk"] <= 1 or model.report["version"] != version:
        raise ValueError("Failed model preflight")
    activate(version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?")
    args = parser.parse_args()
    if args.version:
        promote(args.version)
    for report in sorted(ROOT.glob("*/report.json")):
        data = json.loads(report.read_text())
        print(
            "*" if (ROOT / "active").exists() and active() == data["version"] else " ",
            data["version"],
            data["model"],
            data["threshold"],
        )
