import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import xgboost as xgb

from fraud import backtest as bt
from fraud import retrain as rt
from fraud.features import DAY
from fraud.load import summarize


def test_delayed_outcomes_exclude_ties_and_pending_events():
    t = np.array([0, 0, 7 * DAY, 14 * DAY, 14 * DAY + 1, 30 * DAY, 30 * DAY + 1])
    frame = pl.DataFrame(
        {
            "ts": t,
            "entity": ["a"] * len(t),
            "amount": [1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "label": [1, 0, 1, 1, 1, 1, 1],
        }
    )
    x = bt.history(frame, 14)
    np.testing.assert_array_equal(x[0], x[1])
    assert x[3, 0] == 0
    assert x[4, 0:2].tolist() == [2, 1]
    assert x[4, 3:5].tolist() == [1, 1]
    assert x[4, 6:8].tolist() == [1, 1]
    changed = bt.history(frame.with_columns(label=1 - pl.col("label")), 14)
    np.testing.assert_array_equal(x[:4], changed[:4])
    assert x[4, 4] != changed[4, 4]
    assert bt.history(frame, 0)[1, 0] == 0
    pending = frame.with_columns(label=pl.when(pl.col("ts") < 7 * DAY).then(pl.col("label")))
    np.testing.assert_array_equal(x[:5], bt.history(pending.head(5), 14))
    with pytest.raises(ValueError, match="mature"):
        bt.history(pending, 14)


def test_folds_never_use_unavailable_outcomes():
    times = np.repeat(np.arange(1, 183) * DAY, 2)
    folds = list(bt.windows(times, 181, 14))
    assert len(folds) == 5
    for i, (days, fit, cal, test) in enumerate(folds):
        assert fit.stop == cal.start and times[cal][-1] + 14 * DAY < days[3] * DAY
        assert times[cal.stop] + 14 * DAY == days[3] * DAY
        assert times[test][-1] + 14 * DAY < 181 * DAY
        assert times[test][0] == days[3] * DAY
        if i:
            assert test.start == folds[i - 1][-1].stop
    folds_30 = list(bt.windows(times, 181, 30, folds=3))
    assert len(folds_30) == 3
    for days, fit, cal, test in folds_30:
        assert fit.stop == cal.start and times[cal][-1] + 30 * DAY < days[3] * DAY
        assert times[test][-1] + 30 * DAY < 181 * DAY
    with pytest.raises(ValueError):
        list(bt.windows(times, 100, 14))


def test_daily_queue_uses_only_its_day_and_resolves_ties():
    times = np.repeat(np.arange(3) * DAY, [19, 20, 41])
    scores = np.repeat([1.0, 0.1, 0.9], [19, 20, 41])
    assert [idx.tolist() for idx in bt.daily_indices(times, scores, 5)] == [[], [19], [39, 40]]
    with pytest.raises(ValueError):
        list(bt.daily_indices(times[::-1], scores, 5))


def test_published_results_and_promotion_limits():
    for filename, expected_folds in (("rolling.json", 5), ("rolling-30d.json", 3)):
        report = json.loads((Path("reports") / filename).read_text())
        folds = report["folds"]
        pooled = report["pooled"]
        assert report["gate"] == bt.gate(folds, pooled, expected_folds=expected_folds)
        for b in map(str, bt.BUDGETS):
            assert len({m["queues"][b]["reviewed"] for m in pooled.values()}) == 1
            for key, result in pooled.items():
                for field in ("reviewed", "tp", "fp", "fn"):
                    assert (
                        sum(f[key]["queues"][b][field] for f in folds)
                        == result["queues"][b][field]
                    )
    report = json.loads(Path("reports/rolling.json").read_text())
    folds, pooled = report["folds"], report["pooled"]
    rival = deepcopy(pooled)
    rival["challenger"]["brier"] = pooled["baseline"]["brier"] + 0.002
    assert not bt.gate(folds, rival)["passed"]
    rival["challenger"] = deepcopy(rival["baseline"])
    assert not bt.gate(folds, rival)["passed"]
    assert not bt.gate(folds[:-1], pooled)["passed"]


def test_maturity_report_covers_30_to_90_day_delays():
    report = json.loads(Path("reports/maturity.json").read_text())
    assert report["delays"] == [0, 14, 30, 60, 90]
    by_delay = {s["delay_days"]: s for s in report["scenarios"]}
    assert by_delay[0]["naive_censored_frauds"] == 0
    assert by_delay[30]["naive_censored_frauds"] > 0
    assert by_delay[90]["naive_censored_frauds"] > by_delay[30]["naive_censored_frauds"]
    # Naive right-censoring depresses predicted probability relative to realized fraud rate.
    assert (
        by_delay[60]["naive_right_censored"]["calibration_ratio"]
        < by_delay[60]["maturity_aware"]["calibration_ratio"]
    )


def test_registry_preflight_rejection_rollback_and_source_guard(tmp_path):
    x = np.zeros((200, len(bt.SCHEMA)), dtype=np.float32)
    y = np.arange(len(x)) % 2
    x[:, 0] = y
    t = np.arange(len(y))

    def challenge(version, day, labels, passed=True):
        clf = xgb.XGBClassifier(n_jobs=1, n_estimators=3).fit(x, labels)
        model = (clf.get_booster(), [1.0, 0.0])
        point = bt.evaluate(t, y, bt.predict(model, x))
        report = {
            "gate": {"checks": {"gate": passed}, "passed": passed},
            "sha256": "source",
            "as_of": day + 28,
            "label_delay_days": 14,
            "folds": [{"test_start": day, "test_end": day + 14, "challenger": point}],
        }
        return rt.review(tmp_path, report, model, (x, t, y), version)

    assert not challenge("failed", 1, y, False)["promoted"]
    assert not rt.state(tmp_path).get("active")
    assert challenge("first", 15, 1 - y)["promoted"]
    assert challenge("second", 29, y)["promoted"]
    assert not challenge("tie", 43, y)["promoted"]
    assert rt.state(tmp_path)["active"] == "second"
    with pytest.raises(ValueError, match="independent"):
        challenge("reuse", 29, y)
    assert rt.rollback(tmp_path)["active"] == "first"
    (tmp_path / "second" / "model.ubj").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupted"):
        rt.rollback(tmp_path)
    assert rt.state(tmp_path)["active"] == "first"
    source = tmp_path / "stub"
    source.write_text("same")
    rt.write(tmp_path / "state.json", {"sha256": rt.digest(source), "delay": 14})
    assert rt.retrain(source, tmp_path)["skipped"] == "unchanged data"


def test_load_accounting_records_backlog_and_fails_on_loss():
    sent = {"load-0": 1.0, "load-1": 1.5}
    done = {"load-0": 1.1, "load-1": 3.0}
    stats = summarize(sent, done, 1.0, 1, 2)
    assert stats["drain_seconds"] == 1 and stats["completed_in_window"] == 1
    assert stats["throughput_including_drain"] == 1
    assert stats["producer_to_commit_ms"]["p50"] == 800
    with pytest.raises(ValueError):
        summarize(sent, {}, 1.0, 1, 2)
