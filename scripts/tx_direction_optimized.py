"""Forecast the next regular TX close using the option smile and the cash-futures basis."""
import argparse
import hashlib
import json
import math
from collections import deque
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import tx_direction as original, tx_direction_accuracy as accuracy
from scripts import tx_direction_balanced as balanced, tx_direction_data as data
from scripts import tx_direction_markets as markets


INDEPENDENT_FOLDS = (
    ("2007-07-01", "2007-09-30"), ("2007-10-01", "2007-12-31"),
    ("2008-01-01", "2008-03-31"), ("2008-04-01", "2008-06-30"),
    ("2008-07-01", "2008-09-30"), ("2008-10-01", "2008-12-31"),
)
ERAS = {**accuracy.ERAS, "independent": ("2006-01-01", "2008-12-31", "2009-01-01", "2011-12-31", INDEPENDENT_FOLDS)}
BASIS, WING, FLOW = "cash_basis", "wing_imbalance", "volume_imbalance"
CONTEXT = ((), (BASIS,), (BASIS, WING), (BASIS, FLOW), (BASIS, WING, FLOW))
RULES = ("v3_direction", "black_accuracy", "black_context")


def previous_rank(value, window):
    valid = [x for x in window if x is not None]
    rank = 0.0
    if value is not None and len(valid) >= 10:
        rank = (sum(x < value for x in valid) - sum(x > value for x in valid)) / (len(valid) + 1)
    window.append(value)
    return rank


def observations(folder, signals, last):
    features = [row for row in original.records(folder / "features.csv") if row["date"] <= last]
    additions = original.keyed(row for row in original.records(signals / "market_signals.csv") if row["date"] <= last)
    if set(original.keyed(features)) != set(additions):
        raise ValueError("Market signals must cover the same TX dates and contracts as the prepared features")
    ranks = balanced.ranked_features(features)
    history = {key: deque(maxlen=20) for key in (BASIS, WING, FLOW)}
    output = {}
    for row in sorted(features, key=lambda r: r["date"]):
        day = row["date"]
        extra = additions[day, row["contract"]]
        daily_vol = 0.25 * math.exp(float(row["log_vol"])) / math.sqrt(252)
        basis = None
        if extra["cash_close"]:
            cash = float(extra["cash_close"])
            if not math.isfinite(cash) or cash <= 0:
                raise ValueError(f"Invalid cash close at {day}")
            basis = math.log(cash / float(row["close"])) / daily_vol
        values = {BASIS: basis}
        for key in (WING, FLOW):
            value = float(extra[key]) if extra[key] else None
            if value is not None and not -1 <= value <= 1:
                raise ValueError(f"Invalid {key} at {day}")
            values[key] = value
        for key, value in values.items():
            ranks[day][key] = previous_rank(value, history[key])
        output[day] = {**row, "ranks": ranks[day]}
    return output


def input_hashes(folder, signals):
    paths = [folder / "features.csv", folder / "outcomes.csv", signals / "market_signals.csv"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def sample(folder, signals, first, last):
    ranked = observations(folder, signals, last)
    labels, counts = original.labeled(folder, first, last)
    return [{**r, "ranks": ranked[r["date"]]["ranks"]} for r in labels], counts


def fit(era, folder, signals):
    first, last, _, _, folds = ERAS[era]
    rows, counts = sample(folder, signals, first, last)
    splits = accuracy.validation_splits(rows, folds)
    def candidates(signal):
        # Either system can use a single observed option indicator if it validates better.
        return [(signal, *extra) for extra in CONTEXT] + [(WING,), (FLOW,)]

    groups = {"v3_direction": candidates("smile_logit"), "black_accuracy": accuracy.BLACK_INPUT,
              "black_context": candidates("black_signal")}
    profile = {"era": era, "training_start": first, "training_end": last, "training_counts": counts,
               "latest_training_outcome": max(r["next_date"] for r in rows), "n_train": len(rows),
               "input_sha256": input_hashes(folder, signals), "folds": list(folds), "validation": {}}
    for name, choices in groups.items():
        profile[name], profile["validation"][name] = accuracy.select_for_accuracy(rows, splits, choices)
    return profile


def forecast(rows, profile):
    if not rows or any(row["date"] <= profile["training_end"] for row in rows):
        raise ValueError("Require at least one forecast origin strictly after training")
    calls = {}
    for key in RULES:
        m = profile[key]
        calls[key] = accuracy.decision_scores(rows, m) >= m["cutoff"]
    calls["always_up"] = np.ones(len(rows), dtype=bool)
    return calls


def predict(folder, signals, day, profile):
    try:
        row = observations(folder, signals, day)[day]
    except KeyError as exc:
        raise ValueError(f"No forecast origin on {day}") from exc
    calls = forecast([row], profile)
    return {"date": day, "contract": row["contract"],
            **{rule + "_call": "up" if calls[rule][0] else "down" for rule in RULES}}


def statistics(ledger):
    if not ledger:
        raise ValueError("No eligible TX movements")
    y = np.array([int(row["up"]) for row in ledger])
    hard = {}
    for name in (*RULES, "always_up"):
        values = [row[name + "_call"] for row in ledger]
        if not set(values) <= {"up", "down"}:
            raise ValueError(f"Invalid direction for {name}")
        hard[name] = np.array(values) == "up"
    metrics = {name: original.classification(y, h) for name, h in hard.items()}
    paired = original.paired_intervals(y, hard)
    primary = hard["v3_direction"] == y
    for name, pair in paired.items():
        other = hard[name] == y
        pair["v3_only_correct"] = int(np.sum(primary & ~other))
        pair["control_only_correct"] = int(np.sum(other & ~primary))
        pair["net_correct"] = pair["v3_only_correct"] - pair["control_only_correct"]
    return {"metrics": metrics, "paired": paired}


def check_published_control(era, ledger):
    if era == "independent":
        return
    prior = original.records(accuracy.REFERENCE / f"tx_direction_accuracy_{era}_forecasts.csv")
    fields = ("date", "contract", "next_date", "up", "black_accuracy_call")
    def identity(row):
        return tuple(str(row[k]) for k in fields)
    if list(map(identity, prior)) != list(map(identity, ledger)):
        raise ValueError(f"Origin, outcome or optimized Black 76 call differs from the published {era} ledger")


def evaluate(folder, signals, profile, out):
    era = profile["era"]
    first, last = ERAS[era][2:4]
    rows, counts = sample(folder, signals, first, last)
    calls = forecast(rows, profile)
    ledger = []
    for i, row in enumerate(rows):
        entry = {k: row[k] for k in ("date", "contract", "close", "next_date", "next_close", "up")}
        entry.update({name + "_call": "up" if v[i] else "down" for name, v in calls.items()})
        ledger.append(entry)
    check_published_control(era, ledger)
    result = {"era": era, "test_start": first, "test_end": last, "n": len(ledger), "outcomes": counts,
              "input_sha256": input_hashes(folder, signals), **statistics(ledger)}
    data.dump_csv(out / "forecasts.csv", list(ledger[0]), ledger)
    data.dump_json(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("signals", "fit", "evaluate", "predict"):
        sub = commands.add_parser(name)
        sub.add_argument("--data", type=Path, required=True)
        if name == "signals":
            sub.add_argument("--cache", type=Path, default=Path("cache/tx-direction"))
            sub.add_argument("--offline", action="store_true")
        else:
            sub.add_argument("--signals", type=Path, help="Directory with market_signals.csv (default: --data)")
        if name == "fit":
            sub.add_argument("--era", choices=ERAS, required=True)
        elif name in ("evaluate", "predict"):
            sub.add_argument("--profile", type=Path, required=True)
        if name == "predict":
            sub.add_argument("--as-of", type=date.fromisoformat, required=True)
        else:
            sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    signals = getattr(args, "signals", None) or args.data
    if args.command in ("predict", "evaluate"):
        profile = json.loads(args.profile.read_bytes())
    if args.command == "predict":
        print(json.dumps(predict(args.data, signals, args.as_of.isoformat(), profile), indent=2))
        return
    dest = args.out.resolve()
    if dest.exists():
        parser.error(f"Output directory already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        if args.command == "signals":
            markets.build_signals(args.data, args.cache, stage, args.offline)
        elif args.command == "fit":
            data.dump_json(stage / "profile.json", fit(args.era, args.data, signals))
        else:
            result = evaluate(args.data, signals, profile, stage)
            print(json.dumps({k: v["correct"] for k, v in result["metrics"].items()}))
        stage.rename(dest)


if __name__ == "__main__":
    main()
