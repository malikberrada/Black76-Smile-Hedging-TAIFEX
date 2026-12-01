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
from scripts import tx_direction_markets as markets, tx_direction_recall as recall
from scripts import tx_direction_two_sided as two_sided, tx_direction_joint as joint
from scripts import tx_direction_snapshots as snapshots, tx_direction_refresh as refresh


INDEPENDENT_FOLDS = (
    ("2007-07-01", "2007-09-30"), ("2007-10-01", "2007-12-31"),
    ("2008-01-01", "2008-03-31"), ("2008-04-01", "2008-06-30"),
    ("2008-07-01", "2008-09-30"), ("2008-10-01", "2008-12-31"),
)
ERAS = {**accuracy.ERAS, "independent": ("2006-01-01", "2008-12-31", "2009-01-01", "2011-12-31", INDEPENDENT_FOLDS)}
TWO_SIDED_ERAS = {**ERAS, "followup": two_sided.FOLLOWUP}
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


def observations(folder, signals, last, *, cash_changes=False, joint_features=False):
    cash_changes = cash_changes or joint_features
    joint_history = joint.History() if joint_features else None
    features = [row for row in original.records(folder / "features.csv") if row["date"] <= last]
    additions = original.keyed(row for row in original.records(signals / "market_signals.csv") if row["date"] <= last)
    if set(original.keyed(features)) != set(additions):
        raise ValueError("Market signals must cover the same TX dates and contracts as the prepared features")
    ranks = balanced.ranked_features(features)
    keys = (BASIS, WING, FLOW, "cash_return", "basis_change") if cash_changes else (BASIS, WING, FLOW)
    history = {key: deque(maxlen=20) for key in keys}
    previous = None
    output = {}
    for row in sorted(features, key=lambda r: r["date"]):
        day = row["date"]
        extra = additions[day, row["contract"]]
        daily_vol = 0.25 * math.exp(float(row["log_vol"])) / math.sqrt(252)
        basis = cash = None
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
        if cash_changes:
            future = float(row["close"])
            values.update(two_sided.cash_moves(previous, cash, future, row["contract"], daily_vol))
            previous = (cash, future, row["contract"]) if cash is not None else None
        for key, value in values.items():
            ranks[day][key] = previous_rank(value, history[key])
        output[day] = {**row, "ranks": ranks[day]}
        if joint_history is not None:
            vector, past = joint_history.add(row, ranks[day], values)
            output[day].update(joint_x=vector, joint_past=past)
    return output


def input_hashes(folder, signals):
    paths = [folder / "features.csv", folder / "outcomes.csv", signals / "market_signals.csv"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def sample(folder, signals, first, last, *, cash_changes=False, joint_features=False):
    ranked = observations(folder, signals, last, cash_changes=cash_changes, joint_features=joint_features)
    labels, counts = original.labeled(folder, first, last)
    return [{**ranked[r["date"]], **r} for r in labels], counts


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


def fit_two_sided(era, folder, signals):
    window = TWO_SIDED_ERAS[era]
    rows, counts = sample(folder, signals, window[0], window[1], cash_changes=True)
    return two_sided.fit(era, window, rows, counts, input_hashes(folder, signals))


def earlier_joint_calibrations(published):
    """Reconstruct the same settled research history as the walk-forward replay."""
    era = published["era"]
    if era not in snapshots.ORDER:
        return []
    previous = snapshots.ORDER[:snapshots.ORDER.index(era)]
    archive = []
    with TemporaryDirectory() as tmp:
        inputs = snapshots.prepare_periods(Path(tmp), previous)
        for key in previous:
            base = json.loads((data.ROOT / "reference" / "tx_direction_two_sided" / (key+"_profile.json")).read_bytes())
            if base["test_end"] > published["training_end"]:
                raise ValueError("A historical candidate evaluation is unsettled at the requested fit")
            train, test = inputs[key]
            training, counts = sample(train, train, base["training_start"], base["training_end"], joint_features=True)
            _, local = joint.fit(training, counts, input_hashes(train, train), base, archive)
            scored, _ = sample(test, test, base["test_start"], base["test_end"], joint_features=True)
            archive.extend((local, joint.settled_track(training, scored, base)))
    return archive


def fit_joint(folder, signals, published, earlier=None):
    if earlier is None:
        earlier = earlier_joint_calibrations(published)
    rows, counts = sample(folder, signals, published["training_start"], published["training_end"], joint_features=True)
    return joint.fit(rows, counts, input_hashes(folder, signals), published, earlier)


def refresh_training(early):
    windows = (("train", "2017-07-01", "2019-12-31"), ("test", "2020-01-01", "2022-10-31"))
    rows = []
    for split, first, last in windows:
        folder = early / split
        settled, _ = sample(folder, folder, first, last, joint_features=True)
        rows.extend(settled)
    published = json.loads((data.ROOT / "reference" / "tx_direction_two_sided" / "early_profile.json").read_bytes())
    before, blocks = refresh.fit(rows, published)
    return rows, before, blocks


def fit_refresh(early, selection_data=None):
    rows, before, blocks = refresh_training(early)
    selected = None
    if selection_data is not None:
        with TemporaryDirectory() as tmp:
            prepared = Path(tmp)
            snapshots.join_followup_inputs(early / "test", selection_data, prepared, "2022-08-01", "2022-11-01")
            selected, _ = sample(prepared, prepared, "2022-11-01", "2024-10-31", joint_features=True)
    return refresh.blend_profile(rows, before, blocks, selected)


def fit_confirmation(folder, signals, base, direction):
    rows, counts = sample(folder, signals, direction["training_start"], direction["training_end"], cash_changes=True)
    return two_sided.confirm_profile(base, direction, rows, counts, input_hashes(folder, signals))


def forecast(rows, profile, pooled=False):
    if "rise_recall" in profile:
        calls = recall.forecast(rows, profile, pooled)
        return {**calls, "always_up": np.ones(len(rows), dtype=bool)}
    if pooled:
        raise ValueError("The pooled recall cutoff requires a rise-recall profile")
    if not rows or any(row["date"] <= profile["training_end"] for row in rows):
        raise ValueError("Require at least one forecast origin strictly after training")
    if profile.get("objective") in ("refresh", "refresh_blend"):
        return refresh.forecast(rows, profile)
    if profile.get("objective") == "joint":
        return joint.forecast(rows, profile)
    if profile.get("objective") == "confirm_down":
        calls = two_sided.confirmed_calls(rows, profile["rules"])
        return {**calls, "always_up": np.ones(len(rows), dtype=bool)}
    score = two_sided.scores if profile.get("objective") == "two_sided" else accuracy.decision_scores
    calls = {}
    for key in RULES:
        m = profile[key]
        calls[key] = score(rows, m) >= m["cutoff"]
    calls["always_up"] = np.ones(len(rows), dtype=bool)
    return calls


def predict(folder, signals, day, profile, pooled=False):
    try:
        row = observations(folder, signals, day, cash_changes=profile.get("objective") in ("two_sided", "confirm_down"),
                           joint_features=profile.get("objective") in ("joint", "refresh", "refresh_blend"))[day]
    except KeyError as exc:
        raise ValueError(f"No forecast origin on {day}") from exc
    calls = forecast([row], profile, pooled)
    rules = (*RULES, "v3_preserve", "black_joint", "black_joint_preserve", "original_v3") if profile.get("objective") == "joint" else RULES
    if profile.get("objective") in ("refresh", "refresh_blend"):
        rules = tuple(k for k in calls if k != "always_up")
    return {"date": day, "contract": row["contract"],
            **{rule + "_call": "up" if calls[rule][0] else "down" for rule in rules}}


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


def direction_ledger(rows, calls):
    ledger = []
    for i, row in enumerate(rows):
        entry = {k: row[k] for k in ("date", "contract", "close", "next_date", "next_close", "up")}
        entry.update({name + "_call": "up" if v[i] else "down" for name, v in calls.items()})
        ledger.append(entry)
    return ledger


def write_recall_report(out, summary, ledger, prefix=""):
    data.dump_csv(out / f"{prefix}forecasts.csv", list(ledger[0]), ledger)
    data.dump_json(out / f"{prefix}summary.json", summary)


def calibrate_recall(folder, signals, base, first, last, out):
    if base.get("objective") in ("two_sided", "confirm_down", "joint", "refresh", "refresh_blend"):
        raise ValueError("calibrate-recall takes an original accuracy profile")
    rows, counts = sample(folder, signals, first, last)
    hashes = input_hashes(folder, signals)
    fitted = recall.calibrate(base, rows, first, last, counts, hashes)
    summary, ledger = recall.report(rows, fitted, first, last, counts, hashes, calibration=True)
    data.dump_json(out / "profile.json", fitted)
    write_recall_report(out, summary, ledger, "calibration_")
    return fitted


def evaluate(folder, signals, profile, out, first=None, last=None):
    era = profile["era"]
    if (first is None) != (last is None) or (first is not None and first > last):
        raise ValueError("Supply an ordered evaluation start and end together")
    if profile.get("objective") in ("two_sided", "confirm_down", "joint", "refresh", "refresh_blend"):
        if first is None:
            first, last = profile["test_start"], profile["test_end"]
        if first <= max(profile["training_end"], profile.get("selection_end", profile["training_end"])):
            raise ValueError("Evaluation must begin after training and model selection")
        rows, counts = sample(folder, signals, first, last, cash_changes=True, joint_features=profile.get("objective") in ("joint", "refresh", "refresh_blend"))
        calls = forecast(rows, profile)
        ledger = direction_ledger(rows, calls)
        summary = {"era": era, "test_start": first, "test_end": last, "n": len(rows), "outcomes": counts,
                   "input_sha256": input_hashes(folder, signals), **two_sided.summarize(ledger, calls)}
        write_recall_report(out, summary, ledger)
        return summary
    if first is None:
        first, last = ERAS[era][2:4]
    if "rise_recall" in profile:
        if first <= max(profile["training_end"], profile["rise_recall"]["end"]):
            raise ValueError("The evaluation period must begin after the fit and recall calibration")
        rows, counts = sample(folder, signals, first, last)
        summary, ledger = recall.report(rows, profile, first, last, counts, input_hashes(folder, signals))
        write_recall_report(out, summary, ledger)
        return summary
    if (first, last) != ERAS[era][2:4]:
        raise ValueError("The published accuracy study has fixed evaluation dates")
    rows, counts = sample(folder, signals, first, last)
    calls = forecast(rows, profile)
    ledger = direction_ledger(rows, calls)
    check_published_control(era, ledger)
    result = {"era": era, "test_start": first, "test_end": last, "n": len(ledger), "outcomes": counts,
              "input_sha256": input_hashes(folder, signals), **statistics(ledger)}
    data.dump_csv(out / "forecasts.csv", list(ledger[0]), ledger)
    data.dump_json(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("signals", "fit", "fit-both", "fit-confirm", "fit-joint", "fit-refresh", "calibrate-recall", "evaluate", "predict"):
        sub = commands.add_parser(name)
        sub.add_argument("--data", type=Path, required=True)
        if name == "signals":
            sub.add_argument("--cache", type=Path, default=Path("cache/tx-direction"))
            sub.add_argument("--offline", action="store_true")
        elif name != "fit-refresh":
            sub.add_argument("--signals", type=Path, help="Directory with market_signals.csv (default: --data)")
        if name in ("fit", "fit-both"):
            choices = TWO_SIDED_ERAS if name == "fit-both" else ERAS
            sub.add_argument("--era", choices=choices, required=True)
        elif name == "fit-confirm":
            sub.add_argument("--base-profile", type=Path, required=True)
            sub.add_argument("--direction-profile", type=Path, required=True)
        elif name in ("fit-joint", "calibrate-recall", "evaluate", "predict"):
            sub.add_argument("--profile", type=Path, required=True)
        if name == "fit-refresh":
            sub.add_argument("--selection-data", type=Path, help="Use the recent bundle train directory to select on the 479 additional movements. Default: use only prior validation.")
        if name == "fit-joint":
            sub.add_argument("--prior-calibrations", type=Path, help="Saved earlier calibration and forward evidence. Default: reconstruct from pinned panels.")
        if name in ("calibrate-recall", "evaluate"):
            sub.add_argument("--start", type=date.fromisoformat, required=name == "calibrate-recall")
            sub.add_argument("--end", type=date.fromisoformat, required=name == "calibrate-recall")
        if name == "predict":
            sub.add_argument("--as-of", type=date.fromisoformat, required=True)
            sub.add_argument("--pooled", action="store_true", help="Use one recall cutoff across market conditions")
        else:
            sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    signals = getattr(args, "signals", None) or args.data
    if args.command in ("fit-joint", "calibrate-recall", "predict", "evaluate"):
        profile = json.loads(args.profile.read_bytes())
    if args.command == "predict":
        print(json.dumps(predict(args.data, signals, args.as_of.isoformat(), profile, args.pooled), indent=2))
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
        elif args.command in ("fit", "fit-both"):
            fit_model = fit_two_sided if args.command == "fit-both" else fit
            data.dump_json(stage / "profile.json", fit_model(args.era, args.data, signals))
        elif args.command == "fit-joint":
            earlier = (json.loads(args.prior_calibrations.read_bytes()) if args.prior_calibrations
                       else earlier_joint_calibrations(profile))
            fitted, current = fit_joint(args.data, signals, profile, earlier)
            data.dump_json(stage / "profile.json", fitted)
            data.dump_json(stage / "calibrations.json", [*earlier, current])
        elif args.command == "fit-refresh":
            data.dump_json(stage / "profile.json", fit_refresh(args.data, args.selection_data))
        elif args.command == "fit-confirm":
            fitted = fit_confirmation(args.data, signals, json.loads(args.base_profile.read_bytes()),
                                      json.loads(args.direction_profile.read_bytes()))
            data.dump_json(stage / "profile.json", fitted)
        elif args.command == "calibrate-recall":
            calibrate_recall(args.data, signals, profile, args.start.isoformat(), args.end.isoformat(), stage)
        else:
            result = evaluate(args.data, signals, profile, stage, args.start.isoformat() if args.start else None,
                              args.end.isoformat() if args.end else None)
            print(json.dumps({k: v["correct"] for k, v in result["metrics"].items()}))
        stage.rename(dest)


if __name__ == "__main__":
    main()
