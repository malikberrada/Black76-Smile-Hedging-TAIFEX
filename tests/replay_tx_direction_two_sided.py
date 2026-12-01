"""Refit the two-sided TX study, verify the day-by-day calls and optionally audit them against raw futures."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import tx_direction as original, tx_direction_data as data, tx_direction_optimized as model
from scripts import tx_direction_two_sided as both
from tests.replay_tx_direction import REFERENCE, raw_labels
from tests.replay_tx_direction_accuracy import check_values
from tests.replay_tx_direction_optimized import ORDER as BUNDLES, SOURCES, RESULTS as OLD, checksum, rebuild, unpack
from tests.replay_tx_direction_recall import RESULTS as RISE, export_ledgers, join_followup_inputs, read_json


ORDER = ("independent", "followup", "confirmation", "early", "recent")
RESULTS = REFERENCE / "tx_direction_two_sided"
IDENTITY = ("date", "contract", "close", "next_date", "next_close", "up")


def prepare(root, from_exchange, cache, offline):
    sets = {}
    for era in BUNDLES:
        source = root / era
        source.mkdir()
        if from_exchange:
            rebuild(era, source, cache, offline)
        else:
            unpack(era, source)
        sets[era] = (source / "train", source / "test")
    later = root / "followup"
    later.mkdir()
    join_followup_inputs(sets["independent"][1], sets["confirmation"][0], later)
    sets["followup"] = (sets["independent"][1], later)
    return sets


def transitions(rows, before, column):
    """Count newly right and newly wrong calls for each realized direction on identical movements."""
    counts = {k: dict(both_correct=0, recovered=0, lost=0, both_wrong=0) for k in ("up", "down")}
    states = {(True, True): "both_correct", (True, False): "lost",
              (False, True): "recovered", (False, False): "both_wrong"}
    for row, old in zip(rows, before, strict=True):
        if any(row[k] != old[k] for k in IDENTITY):
            raise ValueError(f"Different TX movement at {row['date']}")
        truth = "up" if row["up"] == "1" else "down"
        past, now = old[column] == truth, row["v3_direction_call"] == truth
        counts[truth][states[past, now]] += 1
    return counts


def check_individual_calls(test, rows, fitted):
    origins = model.observations(test, test, rows[-1]["date"], cash_changes=True)
    for row in rows:
        item = origins[row["date"]]
        calls = model.forecast([{"date": item["date"], "ranks": item["ranks"]}], fitted)
        for k in model.RULES:
            if bool(calls[k][0]) != (row[k+"_call"] == "up"):
                raise ValueError(f"Single-origin forecast differs for {k} on {row['date']}")


def totals(ledgers):
    joined = [r for era in ORDER for r in ledgers[era]]
    dates = [r["date"] for r in joined]
    if dates != sorted(set(dates)):
        raise ValueError("Scoring periods must be disjoint and chronological")
    y = np.array([int(r["up"]) for r in joined])
    up, down = int(y.sum()), int((1-y).sum())
    out = {"n": len(y), "up": up, "down": down, "metrics": {}}
    for k in (*model.RULES, "always_up"):
        h = np.array([r[k+"_call"] == "up" for r in joined])
        m = original.classification(y, h)
        m["harmonic_recall"] = both.objective(m["up_correct"], m["down_correct"], up, down)
        out["metrics"][k] = m
    return out


def confirmation_study(root, inputs, files, raw, cache):
    base = read_json(OLD / "independent_profile.json")
    profiles = {}
    for era in ("independent", "followup"):
        training = inputs[era][0]
        direction = read_json(RESULTS / (era+"_profile.json"))
        profile = model.fit_confirmation(training, training, base, direction)
        check_values(profile, read_json(RESULTS / (era+"_confirm.json")), era+".confirmation")
        profiles[era] = profile
    additional = root / "later_2017_2019"
    additional.mkdir()
    join_followup_inputs(inputs["confirmation"][1], inputs["early"][0], additional, "2017-04-01", "2017-07-01")
    specs = [("independent", inputs["independent"][1], profiles["independent"], "2009-01-01", "2011-12-31"),
             ("followup", inputs["followup"][1], profiles["followup"], "2012-01-01", "2014-12-31"),
             ("additional", additional, profiles["followup"], "2017-07-01", "2019-12-31")]
    periods = {}
    for name, test, fitted, first, last in specs:
        dest = root / ("confirmed_"+name)
        dest.mkdir()
        summary = model.evaluate(test, test, fitted, dest, first, last)
        forecast_file = dest / "forecasts.csv"
        rows = original.records(forecast_file)
        check_individual_calls(test, rows, fitted)
        labeled, _ = model.sample(test, test, first, last, cash_changes=True)
        prior_calls = model.forecast(labeled, base)
        prior = model.direction_ledger(labeled, prior_calls)
        y = np.array([r["up"] for r in labeled])
        summary["original_metrics"] = {k: original.classification(y, prior_calls[k]) for k in model.RULES}
        # CSV fields are strings in both ledgers used for the independent identity check.
        prior = [{k: str(v) for k, v in r.items()} for r in prior]
        summary["versus_original_v3"] = transitions(rows, prior, "v3_direction_call")
        if any(old[k+"_call"] == "up" and new[k+"_call"] == "down"
               for new, old in zip(rows, prior, strict=True) for k in model.RULES):
            raise ValueError("An original up call was lost")
        summary["forecast_sha256"] = checksum(forecast_file.read_bytes())
        files["confirmed_"+name+"_forecasts.csv"] = forecast_file
        if name == "independent":
            direct = read_json(RISE / "through_2008_profile.json")
            earlier = model.forecast(labeled, direct)
            audit = [{**{k: r[k] for k in IDENTITY}, "original_call": old["v3_direction_call"],
                      "rise_focused_call": "up" if earlier["v3_direction"][i] else "down",
                      "confirmed_call": r["v3_direction_call"]}
                     for i, (r, old) in enumerate(zip(rows, prior, strict=True))
                     if r["up"] == "1" and old["v3_direction_call"] == "down"]
            if len(audit) != 151:
                raise ValueError("Different set of original misses")
            file = dest / "confirmed_original_151_rises.csv"
            data.dump_csv(file, list(audit[0]), audit)
            summary["original_151_sha256"] = checksum(file.read_bytes())
            files[file.name] = file
        if cache is not None and name == "additional":
            proof = raw_labels(cache, test, forecast_file, first, last, REFERENCE / SOURCES["early"])
            if proof["missing_forecast_origins"] or proof["raw_labels_verified"] != len(rows):
                raise ValueError("Incomplete verification on the additional window")
            raw[name] = proof
        periods[name] = summary
    return periods


def run_study(root, from_exchange, cache, offline):
    inputs = prepare(root, from_exchange, cache, offline)
    studies, ledgers, files, raw = {}, {}, {}, {}
    for era in ORDER:
        train, test = inputs[era]
        profile = model.fit_two_sided(era, train, train)
        check_values(profile, read_json(RESULTS / (era+"_profile.json")), era+".profile")
        first, last = profile["test_start"], profile["test_end"]
        dest = root / ("result_"+era)
        dest.mkdir()
        summary = model.evaluate(test, test, profile, dest)
        forecasts = dest / "forecasts.csv"
        rows = original.records(forecasts)
        check_individual_calls(test, rows, profile)
        summary["forecast_sha256"] = checksum(forecasts.read_bytes())
        files[era+"_forecasts.csv"], ledgers[era] = forecasts, rows
        if era in ("independent", "followup"):
            previous_path = root / ("rise_"+era)
            previous_path.mkdir()
            early = era == "independent"
            previous = read_json(RISE / ("through_2008_profile.json" if early else "through_2011_profile.json"))
            previous_stats = model.evaluate(test, test, previous, previous_path, first, last)
            prior_file = previous_path / "forecasts.csv"
            name = "prior_forecasts_2009_2011.csv" if early else "forward_forecasts_2012_2014.csv"
            if checksum(prior_file.read_bytes()) != read_json(RISE / "replay_checksums.json")["ledger_sha256"][name]:
                raise ValueError("Prior bearish and bullish calls differ from the published study")
            prior = original.records(prior_file)
            summary["versus_original_v3"] = transitions(rows, prior, "v3_direction_base_call")
            summary["versus_rise_focused_v3"] = transitions(rows, prior, "v3_direction_call")
            summary["previous_correct"] = {k: previous_stats["metrics"][k]["correct"] for k in
                                           ("v3_direction", "v3_direction_base", "black_accuracy_base", "black_context_base")}
            if early:
                audit = [{**{k: row[k] for k in IDENTITY}, "original_call": old["v3_direction_base_call"],
                          "rise_focused_call": old["v3_direction_call"], "two_sided_call": row["v3_direction_call"]}
                         for row, old in zip(rows, prior, strict=True) if row["up"] == "1" and old["v3_direction_base_call"] == "down"]
                if len(audit) != 151:
                    raise ValueError("Expected the 151 original missed rises")
                file = dest / "original_151_rises.csv"
                data.dump_csv(file, list(audit[0]), audit)
                summary["original_151_sha256"] = checksum(file.read_bytes())
                files[file.name] = file
        else:
            prior = original.records(OLD / (era+"_forecasts.csv"))
            summary["versus_original_v3"] = transitions(rows, prior, "v3_direction_call")
        studies[era] = summary
        if cache is not None:
            source = SOURCES["confirmation" if era == "followup" else era]
            raw[era] = raw_labels(cache, test, forecasts, first, last, REFERENCE / source)
            if raw[era]["missing_forecast_origins"] or raw[era]["raw_labels_verified"] != len(rows):
                raise ValueError(f"Incomplete raw verification for {era}")
    confirmation = confirmation_study(root, inputs, files, raw, cache)
    return {"periods": studies, "pooled": totals(ledgers)}, confirmation, files, raw


def replay(from_exchange, cache, offline, out):
    with TemporaryDirectory() as tmp:
        report, confirmation, files, raw = run_study(Path(tmp), from_exchange, cache, offline)
        check_values(report, read_json(RESULTS / "results.json"), "two_sided")
        check_values(confirmation, read_json(RESULTS / "confirmation_results.json"), "confirmation")
        if out is not None:
            export_ledgers(out, files)
        return {"two_sided_forecasts_verified": report["pooled"]["n"],
                "confirmed_forecasts_verified": sum(r["n"] for r in confirmation.values()),
                "correct": {k: m["correct"] for k, m in report["pooled"]["metrics"].items()}, "raw": raw}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-exchange", action="store_true", help="Rebuild from the dated TX, TXO and TAIEX sources")
    parser.add_argument("--cache", type=Path, help="Raw report directory. Also check each forecasted price movement.")
    parser.add_argument("--offline", action="store_true", help="Rebuild from an already populated raw cache")
    parser.add_argument("--out", type=Path, help="Write verified daily forecasts and the 151-date audit to a new directory")
    args = parser.parse_args()
    if args.offline and not args.from_exchange:
        parser.error("--offline is for the exchange rebuild. The standard replay already runs offline.")
    cache = args.cache or (Path("cache/tx-direction") if args.from_exchange else None)
    print(json.dumps(replay(args.from_exchange, cache, args.offline, args.out), indent=2))
