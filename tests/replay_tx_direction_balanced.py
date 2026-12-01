"""Verify both daily TX forecast ledgers and refit V3 from the available inputs."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from scripts import tx_direction as original
from scripts import tx_direction_balanced as model
from tests.replay_tx_direction import BUNDLE, REFERENCE, raw_labels, verified_unpack, verify_daily_forecasts


def check_statistics(recomputed, published):
    for rule, metrics in published["metrics"].items():
        for key, value in metrics.items():
            if not math.isclose(recomputed["metrics"][rule][key], value, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"Metric differs at {rule}.{key}")
    for rule, comparison in published["paired_accuracy"].items():
        for key, value in comparison.items():
            np.testing.assert_allclose(recomputed["paired_accuracy"][rule][key], value, rtol=0, atol=1e-9)
        np.testing.assert_allclose(recomputed["paired_balanced_accuracy_ci95"][rule],
                                   published["paired_balanced_accuracy_ci95"][rule], rtol=0, atol=1e-9)
    if recomputed["by_month"] != published["by_month"]:
        raise ValueError("Monthly directional results differ")


def check_ledger(path, published):
    rows = original.records(path)
    dates = [row["date"] for row in rows]
    if len(rows) != published["n"] or dates != sorted(set(dates)):
        raise ValueError("Repeated, out-of-order or missing forecast origins")
    y = np.array([int(row["up"]) for row in rows])
    for row, label in zip(rows, y):
        start, end = float(row["close"]), float(row["next_close"])
        if not (published["test_start"] <= row["date"] < row["next_date"] <= published["test_end"]):
            raise ValueError(f"Dates outside evaluation at {row['date']}")
        if start == end or label != int(end > start):
            raise ValueError(f"Incorrect closing-price label at {row['date']}")
    if (y.sum(), len(y) - y.sum()) != (published["outcomes"]["up"], published["outcomes"]["down"]):
        raise ValueError("Rise or decline count differs")
    calls, metrics = {}, {}
    for rule in original.MODELS:
        column = [row[rule + "_call"] for row in rows]
        if not set(column) <= {"up", "down"}:
            raise ValueError(f"Invalid call for {rule}")
        calls[rule] = np.array(column) == "up"
        metrics[rule] = original.classification(y, calls[rule])
        key = rule + "_up_probability"
        if key in rows[0]:
            probabilities = np.array([float(row[key]) for row in rows])
            metrics[rule].update(original.proper(y, probabilities))
    months = np.array([day[:7] for day in dates])
    monthly = {}
    for month in sorted(set(months)):
        mask = months == month
        monthly[month] = {"n": int(mask.sum()), "up": int(y[mask].sum()),
                          "correct": {rule: int((side[mask] == y[mask]).sum()) for rule, side in calls.items()}}
    check_statistics({"metrics": metrics, "paired_accuracy": original.paired_intervals(y, calls),
                      "paired_balanced_accuracy_ci95": model.balanced_intervals(y, calls), "by_month": monthly},
                     published)


def verify_early_inputs(train, test):
    pins = json.loads((BUNDLE / "early_snapshot.json").read_bytes())["members"]
    for member, digest in pins.items():
        sample, name = member.split("/")
        path = {"train": train, "test": test}[sample] / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Rebuilt early input digest differs at {member}")


def refit(era, train, test, path, reference, published):
    template = json.loads((REFERENCE / f"tx_direction_balanced_{era}_profile.json").read_bytes())
    fit, score = path / "fit", path / "score"
    fit.mkdir()
    score.mkdir()
    with redirect_stdout(io.StringIO()):
        model.fit(SimpleNamespace(data=train, era=era), fit)
        model.evaluate(SimpleNamespace(data=test, profile=fit / "profile.json"), score)
    verify_daily_forecasts(score / "forecasts.csv", reference)
    fitted = json.loads((fit / "profile.json").read_bytes())
    for key in ("era", "training_start", "training_end", "n_train", "training_counts", "latest_training_outcome", "folds"):
        if fitted[key] != template[key]:
            raise ValueError(f"{era} development sample differs at {key}")
    for name in ("direction", "black_calibrated"):
        got, want = fitted[name], template[name]
        if got["features"] != want["features"] or got["shrinkage"] != want["shrinkage"]:
            raise ValueError(f"{era} selected specification changed for {name}")
        for key in ("weights", "intercept", "prior"):
            np.testing.assert_allclose(got[key], want[key], rtol=0, atol=1e-8)
    observed = json.loads((score / "summary.json").read_bytes())
    for key in ("era", "test_start", "test_end", "n", "outcomes", "volatility_sources"):
        if observed[key] != published[key]:
            raise ValueError(f"{era} test evidence differs at {key}")
    check_statistics(observed, published)


def replay(era, raw_cache=None, early_train=None, early_test=None):
    prefix = f"tx_direction_balanced_{era}_"
    reference = REFERENCE / (prefix + "forecasts.csv")
    published = json.loads((REFERENCE / (prefix + "results.json")).read_bytes())
    check_ledger(reference, published)
    report = {"era": era, "daily_forecasts_verified": published["n"],
              "balanced_accuracy": published["metrics"]["v3_direction"]["balanced_accuracy"],
              "profile_refitted": False}
    with TemporaryDirectory() as folder:
        root = Path(folder)
        if era == "recent":
            verified_unpack(root)
            train, test = root / "train", root / "test"
        elif early_train is not None and early_test is not None:
            train, test = early_train, early_test
            verify_early_inputs(train, test)
        else:
            train = test = None
        if train is not None:
            refit(era, train, test, root, reference, published)
            report["profile_refitted"] = True
        if raw_cache:
            report.update(raw_labels(raw_cache, test, reference, published["test_start"], published["test_end"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-cache", type=Path)
    parser.add_argument("--early-train", type=Path, help="Early training directory produced by prepare")
    parser.add_argument("--early-test", type=Path, help="Early evaluation directory produced by prepare")
    args = parser.parse_args()
    if (args.early_train is None) != (args.early_test is None):
        parser.error("Supply both --early-train and --early-test to refit the historical replication.")
    print(json.dumps([replay(era, args.raw_cache, args.early_train, args.early_test)
                      for era in ("early", "recent")], indent=2))
