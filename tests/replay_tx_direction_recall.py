"""Rebuild the two calibration profiles and verify recovered rises and later forecasts."""
import argparse
import json
from datetime import date
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from scripts import tx_direction as original, tx_direction_data as data
from scripts import tx_direction_markets as markets, tx_direction_optimized as model
from tests.replay_tx_direction import REFERENCE, raw_labels
from tests.replay_tx_direction_accuracy import check_values
from tests.replay_tx_direction_optimized import FILES, RESULTS as ORIGINAL, checksum, rebuild, unpack


RESULTS = REFERENCE / "tx_direction_recall"
TRAIN = ("2006-01-01", "2008-12-31")
TARGET = ("2009-01-01", "2011-12-31")
FORWARD = ("2012-01-01", "2014-12-31")


def read_json(path):
    return json.loads(path.read_bytes())


def missed_rises(published, earlier, calibrated):
    identity = ("date", "contract", "close", "next_date", "next_close", "up")
    misses = []
    for before, prior, fit in zip(published, earlier, calibrated, strict=True):
        for current in (prior, fit):
            if any(current[key] != before[key] for key in identity):
                raise ValueError(f"The underlying movement differs on {before['date']}")
            for name in model.RULES:
                if current[name + "_base_call"] != before[name + "_call"]:
                    raise ValueError(f"The original {name} call differs on {before['date']}")
        if before["up"] == "1" and before["v3_direction_call"] == "down":
            misses.append({**{k: before[k] for k in identity}, "original_call": before["v3_direction_call"],
                           "through_2008_call": prior["v3_direction_call"],
                           "through_2008_pooled_call": prior["v3_direction_pooled_call"],
                           "fit_2009_2011_call": fit["v3_direction_call"],
                           "fit_2009_2011_pooled_call": fit["v3_direction_pooled_call"]})
    return misses


def check_as_of_calls(folder, ledger, profile):
    rows = model.observations(folder, folder, ledger[-1]["date"])
    for entry in ledger:
        row = rows[entry["date"]]
        for pooled, suffix in ((False, "_call"), (True, "_pooled_call")):
            calls = model.forecast([row], profile, pooled)
            for rule in model.RULES:
                call = "up" if calls[rule][0] else "down"
                if call != entry[rule + suffix]:
                    raise ValueError(f"Individual {rule}{suffix} differs at {entry['date']}")


def join_followup_inputs(warmup_folder, later_folder, forward, warmup_start="2011-10-01", first=FORWARD[0]):
    for name in FILES:
        warmup = original.records(warmup_folder / name)
        later = original.records(later_folder / name)
        rows = [r for r in warmup if warmup_start <= r["date"] < first] + later
        dates = [r["date"] for r in rows]
        if dates != sorted(set(dates)):
            raise ValueError(f"Unexpected overlap or ordering in {name}")
        data.dump_csv(forward / name, list(rows[0]), rows)


def prepare_inputs(root, from_exchange, cache, offline):
    forward = root / "forward"
    forward.mkdir()
    if from_exchange:
        rebuild("independent", root, cache, offline)
        dates = SimpleNamespace(start=date(2011, 10, 1), end=date.fromisoformat(FORWARD[1]),
                                threads=4, backend="cpu", arch=86, nvcc=None, cache=cache, offline=offline)
        data.prepare(dates, forward)
        markets.build_signals(forward, cache, forward, offline)
    else:
        unpack("independent", root)
        additional = root / "confirmation"
        additional.mkdir()
        unpack("confirmation", additional)
        join_followup_inputs(root / "test", additional / "train", forward)
    return root / "train", root / "test", forward


def export_ledgers(out, ledgers):
    if out.exists():
        raise ValueError(f"Output directory already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "forecasts"
        stage.mkdir()
        for name, source in ledgers.items():
            copyfile(source, stage / name)
        stage.rename(out)


def replay(from_exchange, cache, offline, out=None):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, target, forward = prepare_inputs(root, from_exchange, cache, offline)
        base = model.fit("independent", train, train)
        check_values(json.loads(json.dumps(base)), read_json(ORIGINAL / "independent_profile.json"), "base")
        before, fitted = root / "through_2008", root / "through_2011"
        prior, later = root / "prior_on_target", root / "locked_forward"
        for p in (before, fitted, prior, later):
            p.mkdir()
        early = model.calibrate_recall(train, train, base, *TRAIN, before)
        target_stats = model.evaluate(target, target, early, prior, *TARGET)
        updated = model.calibrate_recall(target, target, base, *TARGET, fitted)
        forward_stats = model.evaluate(forward, forward, updated, later, *FORWARD)
        for name, profile in (("through_2008", early), ("through_2011", updated)):
            check_values(profile, read_json(RESULTS / (name + "_profile.json")), name)
        summaries = {"prior_on_target": target_stats, "fitted_on_target": read_json(fitted / "calibration_summary.json"),
                     "locked_forward": forward_stats}
        expected = read_json(RESULTS / "results.json")
        pins = read_json(RESULTS / "replay_checksums.json")
        if not from_exchange:
            # These existing bundles initialize the October and January inputs separately.
            # The audit below verifies equality of every scored call to the continuous source replay.
            expected["locked_forward"]["input_sha256"] = pins["joined_input_sha256"]
        check_values(summaries, expected, "summary")
        prior_ledger = original.records(prior / "forecasts.csv")
        misses = missed_rises(original.records(ORIGINAL / "independent_forecasts.csv"), prior_ledger,
                              original.records(fitted / "calibration_forecasts.csv"))
        audit = root / "missed_rises.csv"
        data.dump_csv(audit, list(misses[0]), misses)
        ledgers = {"missed_rises_2009_2011.csv": audit, "prior_forecasts_2009_2011.csv": prior / "forecasts.csv",
                   "calibration_forecasts_2009_2011.csv": fitted / "calibration_forecasts.csv",
                   "forward_forecasts_2012_2014.csv": later / "forecasts.csv"}
        check_values({name: checksum(source.read_bytes()) for name, source in ledgers.items()},
                     pins["ledger_sha256"], "daily forecasts")
        check_as_of_calls(target, prior_ledger, early)
        check_as_of_calls(forward, original.records(later / "forecasts.csv"), updated)
        output = {}
        for key, summary in summaries.items():
            v3 = summary["metrics"]["v3_direction"]
            output[key] = {"moves": summary["n"], "correct": v3["correct"], "recovered": v3["recovered_original_up_misses"],
                           "missed_originally": v3["original_up_misses"], "correct_declines": v3["down_correct"]}
        if cache is not None:
            for key, source, folder, csv, period in (
                    ("prior_on_target", "tx_direction_optimized_sources.json", target, prior / "forecasts.csv", TARGET),
                    ("locked_forward", "tx_direction_accuracy_sources.json", forward, later / "forecasts.csv", FORWARD)):
                proof = raw_labels(cache, folder, csv, *period, REFERENCE / source)
                if proof["missing_forecast_origins"]:
                    raise ValueError(f"Missing forecast origins in {key}")
                output[key].update(proof)
        if out is not None:
            export_ledgers(out, ledgers)
        return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-exchange", action="store_true", help="Prepare features again from TAIFEX and cash data")
    parser.add_argument("--cache", type=Path, help="Raw data directory, also used to check TX closes independently")
    parser.add_argument("--offline", action="store_true", help="Read the original source reports from the local cache")
    parser.add_argument("--out", type=Path, help="Write the four verified CSV files to a new local directory")
    args = parser.parse_args()
    if args.offline and not args.from_exchange:
        parser.error("--offline applies to --from-exchange. The standard replay is already offline.")
    cache = args.cache or (Path("cache/tx-direction") if args.from_exchange else None)
    print(json.dumps(replay(args.from_exchange, cache, args.offline, args.out), indent=2))
