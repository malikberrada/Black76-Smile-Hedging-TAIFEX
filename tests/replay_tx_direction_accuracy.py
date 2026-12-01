"""Check the daily V3 accuracy study, optionally refitting from TAIFEX-derived observations."""
import argparse
from datetime import date
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import tx_direction as original
from scripts import tx_direction_accuracy as model
from scripts import tx_direction_data as data
from tests.replay_tx_direction import REFERENCE, raw_labels, verified_unpack, verify_daily_forecasts


def check_values(got, expected, field):
    if isinstance(expected, dict):
        if got.keys() != expected.keys():
            raise ValueError(f"Fields differ at {field}")
        for key, value in expected.items():
            check_values(got[key], value, f"{field}.{key}")
    elif isinstance(expected, list):
        if len(got) != len(expected):
            raise ValueError(f"Lengths differ at {field}")
        for i, value in enumerate(expected):
            check_values(got[i], value, f"{field}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(got, expected, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"Numerical value differs at {field}")
    elif got != expected:
        raise ValueError(f"Value differs at {field}")


def verify_ledger(era, rows, report):
    first, last = model.ERAS[era][2:4]
    dates = [r["date"] for r in rows]
    if len(rows) != report["n"] or dates != sorted(set(dates)):
        raise ValueError("Missing, duplicate or out-of-order forecasts")
    for r in rows:
        if not first <= r["date"] < r["next_date"] <= last:
            raise ValueError(f"Misaligned forecast horizon at {r['date']}")
        if r["contract"] != data.contract_at_close(date.fromisoformat(r["date"])):
            raise ValueError(f"Unexpected contract at {r['date']}")
        left, right = float(r["close"]), float(r["next_close"])
        if left == right or int(r["up"]) != int(right > left):
            raise ValueError(f"Incorrect signed change at {r['date']}")
    up = sum(int(r["up"]) for r in rows)
    if (report["outcomes"]["up"], report["outcomes"]["down"]) != (up, len(rows) - up):
        raise ValueError("Outcome counts differ")
    model.check_original_black(era, rows)
    calculated = model.statistics(rows)
    for key in calculated:
        check_values(calculated[key], report[key], key)


def refit(era, train, test, out, profile, expected, reference_ledger):
    for name, digest in expected["input_sha256"].items():
        if hashlib.sha256((test / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected evaluation input at {name}")
    calculated = model.fit(era, train)
    # JSON normalizes fold tuples to the list representation used in the published profile.
    check_values(json.loads(json.dumps(calculated)), profile, "profile")
    report = model.evaluate(test, calculated, out)
    check_values(report, expected, "results")
    verify_daily_forecasts(out / "forecasts.csv", reference_ledger)


def replay(era, train=None, test=None, cache=None):
    prefix = "tx_direction_accuracy_" + era
    profile = json.loads((REFERENCE / (prefix + "_profile.json")).read_bytes())
    expected = json.loads((REFERENCE / (prefix + "_results.json")).read_bytes())
    reference_ledger = REFERENCE / (prefix + "_forecasts.csv")
    verify_ledger(era, original.records(reference_ledger), expected)
    info = {"era": era, "daily_forecasts": expected["n"],
            "v3_correct": expected["metrics"]["v3_direction"]["correct"],
            "published_black_correct": expected["metrics"]["black_calibrated"]["correct"], "refitted": False}
    with TemporaryDirectory() as folder:
        root = Path(folder)
        if era == "recent" and train is None:
            verified_unpack(root)
            train, test = root / "train", root / "test"
        if train is not None:
            score = root / "score"
            score.mkdir()
            refit(era, train, test, score, profile, expected, reference_ledger)
            info["refitted"] = True
        if cache is not None:
            source = REFERENCE / ("tx_direction_accuracy_sources.json" if era == "confirmation" else
                                  "tx_direction_sources.json")
            info.update(raw_labels(cache, test, reference_ledger, expected["test_start"], expected["test_end"], source))
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--era", choices=tuple(model.ERAS), help="Check a single period (default: all three)")
    parser.add_argument("--train", type=Path, help="Development dataset produced by prepare")
    parser.add_argument("--test", type=Path, help="Evaluation dataset with the documented warm-up")
    parser.add_argument("--raw-cache", type=Path, help="Verify the two official TX closing trades at each origin")
    args = parser.parse_args()
    if (args.train is None) != (args.test is None) or (args.train is not None and not args.era):
        parser.error("When supplying prepared data, specify --era, --train and --test together.")
    eras = (args.era,) if args.era else ("confirmation", "early", "recent")
    print(json.dumps([replay(era, args.train, args.test, args.raw_cache) for era in eras], indent=2))
