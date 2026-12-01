"""Fit V3 to maximize correct next-session TX direction calls against calibrated Black 76."""
import argparse
import hashlib
import json
import math
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import tx_direction as original
from scripts import tx_direction_balanced as balanced
from scripts import tx_direction_data as data


HISTORICAL_FOLDS = (
    ("2013-07-01", "2013-09-30"), ("2013-10-01", "2013-12-31"),
    ("2014-01-01", "2014-03-31"), ("2014-04-01", "2014-06-30"),
    ("2014-07-01", "2014-09-30"), ("2014-10-01", "2014-12-31"),
)
ERAS = {**balanced.ERAS, "confirmation": ("2012-01-01", "2014-12-31", "2015-01-01", "2017-06-30", HISTORICAL_FOLDS)}
MINORITY_FRACTIONS = (0.10, 0.20, 0.35, 0.50)
SHRINKAGE = 0.9
BLACK_INPUT = (("black_signal",),)
REFERENCE = data.ROOT / "reference"


def decision_scores(rows, model):
    return balanced.matrix(rows, model["features"]) @ model["weights"] + model["intercept"]


def cut_at_fraction(scores, training_prior, fraction):
    quantile = fraction if training_prior >= 0.5 else 1.0 - fraction
    return float(np.quantile(scores, quantile, method="linear"))


def validation_splits(rows, folds):
    splits = []
    for start, end in folds:
        prefix = [r for r in rows if r["next_date"] < start]
        validation = [r for r in rows if start <= r["date"] and r["next_date"] <= end]
        if not prefix or not validation:
            raise ValueError(f"Empty chronological fold starting {start}")
        splits.append((prefix, validation))
    return splits


def select_for_accuracy(rows, splits, groups):
    candidates = []
    for features in groups:
        successes = {fraction: [] for fraction in MINORITY_FRACTIONS}
        sizes = []
        for prefix, validation in splits:
            model = balanced.train(prefix, features, SHRINKAGE)
            past_scores = decision_scores(prefix, model)
            next_scores = decision_scores(validation, model)
            actual = np.array([r["up"] for r in validation])
            sizes.append(len(actual))
            for fraction in MINORITY_FRACTIONS:
                cutoff = cut_at_fraction(past_scores, model["prior"], fraction)
                successes[fraction].append(int(np.count_nonzero((next_scores >= cutoff) == actual)))
        for fraction, counts in successes.items():
            candidates.append({"features": list(features), "minority_fraction": fraction, "correct": sum(counts),
                               "n": sum(sizes), "fold_correct": counts, "fold_n": sizes,
                               "worst_quarter_accuracy": min(c / n for c, n in zip(counts, sizes))})
    best = max(candidates, key=lambda m: (m["correct"], m["worst_quarter_accuracy"],
                                          -len(m["features"]), m["minority_fraction"]))
    fitted = balanced.train(rows, best["features"], SHRINKAGE)
    fitted["minority_fraction"] = best["minority_fraction"]
    fitted["cutoff"] = cut_at_fraction(decision_scores(rows, fitted), fitted["prior"], best["minority_fraction"])
    return fitted, candidates


def fit(era, folder):
    start, end, _, _, folds = ERAS[era]
    rows, counts = balanced.sample(folder, start, end)
    splits = validation_splits(rows, folds)
    v3, v3_grid = select_for_accuracy(rows, splits, balanced.GROUPS)
    black_accuracy, black_grid = select_for_accuracy(rows, splits, BLACK_INPUT)
    published_black, _ = balanced.select(rows, folds, BLACK_INPUT)
    return {
        "era": era, "training_start": start, "training_end": end,
        "latest_training_outcome": max(r["next_date"] for r in rows), "n_train": len(rows), "training_counts": counts,
        "input_sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                         for name in ("features.csv", "outcomes.csv")},
        "folds": list(folds), "v3_direction": v3, "black_accuracy": black_accuracy,
        "black_calibrated": published_black, "v3_selection": v3_grid, "black_selection": black_grid,
    }


def forecast(rows, profile):
    if not rows or any(r["date"] <= profile["training_end"] for r in rows):
        raise ValueError("Forecasts require eligible observations strictly after training.")
    calls, probabilities = {}, {}
    for rule in ("v3_direction", "black_calibrated", "black_accuracy"):
        model = profile[rule]
        scores = decision_scores(rows, model)
        calls[rule] = scores >= model.get("cutoff", 0.0)
        prior = model["prior"]
        probabilities[rule] = original.sigmoid(scores + math.log(prior / (1 - prior)))
    calls["always_up"] = np.ones(len(rows), dtype=bool)
    prior_up = profile["v3_direction"]["prior"] >= 0.5
    previous = np.array([float(row["previous_move"]) for row in rows])
    calls["persistence"] = np.where(previous == 0, prior_up, previous > 0)
    return calls, probabilities


def statistics(ledger):
    if not ledger:
        raise ValueError("No scored movements.")
    y = np.array([int(row["up"]) for row in ledger])
    if set(y) != {0, 1}:
        raise ValueError("The study period must include both rises and declines.")
    rules = ("v3_direction", "black_calibrated", "black_accuracy", "always_up", "persistence")
    hard, metrics = {}, {}
    for rule in rules:
        signs = [row[rule + "_call"] for row in ledger]
        if not set(signs) <= {"up", "down"}:
            raise ValueError(f"Invalid call for {rule}")
        hard[rule] = np.array(signs) == "up"
        metrics[rule] = original.classification(y, hard[rule])
        column = rule + "_up_probability"
        if column in ledger[0]:
            probabilities = np.array([float(r[column]) for r in ledger])
            if not (np.isfinite(probabilities).all() and ((0 <= probabilities) & (probabilities <= 1)).all()):
                raise ValueError(f"Invalid up probability for {rule}")
            metrics[rule].update(original.proper(y, probabilities))
    comparisons = original.paired_intervals(y, hard)
    v3_correct = hard["v3_direction"] == y
    for name, pair in comparisons.items():
        other_correct = hard[name] == y
        pair["v3_only_correct"] = int(np.count_nonzero(v3_correct & ~other_correct))
        pair["control_only_correct"] = int(np.count_nonzero(~v3_correct & other_correct))
        pair["net_correct"] = pair["v3_only_correct"] - pair["control_only_correct"]
    monthly = {}
    for i, row in enumerate(ledger):
        counts = monthly.setdefault(row["date"][:7], {k: 0 for k in ("n", "up", *rules)})
        counts["n"] += 1
        counts["up"] += int(y[i])
        for rule in rules:
            counts[rule] += int(hard[rule][i] == y[i])
    return {"metrics": metrics, "paired": comparisons, "by_month": monthly}


def check_original_black(era, ledger):
    if era == "confirmation":
        return
    original_ledger = original.records(REFERENCE / f"tx_direction_balanced_{era}_forecasts.csv")
    fields = ("date", "contract", "next_date", "up", "black_calibrated_call")

    def identity(row):
        return tuple(str(row[key]) for key in fields)

    if list(map(identity, ledger)) != list(map(identity, original_ledger)):
        raise ValueError(f"The {era} sample or calibrated Black calls differ from the published comparator.")


def evaluate(folder, profile, out):
    era = profile["era"]
    _, _, first, last, _ = ERAS[era]
    rows, counts = balanced.sample(folder, first, last)
    calls, probabilities = forecast(rows, profile)
    ledger = []
    for i, row in enumerate(rows):
        entry = {k: row[k] for k in ("date", "contract", "close", "next_date", "next_close", "up")}
        entry.update({rule + "_call": "up" if sides[i] else "down" for rule, sides in calls.items()})
        entry.update({rule + "_up_probability": format(values[i], ".12g") for rule, values in probabilities.items()})
        ledger.append(entry)
    check_original_black(era, ledger)
    result = {"era": era, "test_start": first, "test_end": last, "n": len(ledger), "outcomes": counts,
              "input_sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                               for name in ("features.csv", "outcomes.csv")},
              "first_origin": ledger[0]["date"], "last_outcome": ledger[-1]["next_date"], **statistics(ledger)}
    data.dump_csv(out / "forecasts.csv", list(ledger[0]), ledger)
    data.dump_json(out / "summary.json", result)
    return result


def predict(folder, as_of, profile):
    observations = [row for row in original.records(folder / "features.csv") if row["date"] <= as_of]
    ranks = balanced.ranked_features(observations)
    rows = [{**row, "ranks": ranks[as_of]} for row in observations if row["date"] == as_of]
    calls, probabilities = forecast(rows, profile)
    model = profile["v3_direction"]
    return {"date": as_of, "contract": rows[0]["contract"], "direction": "up" if calls["v3_direction"][0] else "down",
            "estimated_up_probability": float(probabilities["v3_direction"][0]),
            "score": float(decision_scores(rows, model)[0]), "decision_cutoff": model["cutoff"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "evaluate", "predict"):
        sub = subcommands.add_parser(command)
        sub.add_argument("--data", type=Path, required=True)
        if command == "fit":
            sub.add_argument("--era", choices=tuple(ERAS), required=True)
        else:
            sub.add_argument("--profile", type=Path, required=True)
        if command == "predict":
            sub.add_argument("--as-of", type=date.fromisoformat, required=True)
        else:
            sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command != "fit":
        profile = json.loads(args.profile.read_bytes())
    if args.command == "predict":
        print(json.dumps(predict(args.data, args.as_of.isoformat(), profile), indent=2))
        return
    dest = args.out.resolve()
    if dest.exists():
        parser.error(f"Output directory already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temporary:
        stage = Path(temporary) / "output"
        stage.mkdir()
        if args.command == "fit":
            profile = fit(args.era, args.data)
            data.dump_json(stage / "profile.json", profile)
            print(f"Fitted {args.era} on {profile['n_train']} outcomes through {profile['latest_training_outcome']}.")
        else:
            result = evaluate(args.data, profile, stage)
            print(json.dumps({"n": result["n"], "metrics": result["metrics"], "paired": result["paired"]}, indent=2))
        stage.rename(dest)


if __name__ == "__main__":
    main()
