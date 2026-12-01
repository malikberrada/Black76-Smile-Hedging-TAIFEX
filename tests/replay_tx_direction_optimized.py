"""Refit both TX systems, reproduce every call, and optionally rebuild from the source reports."""
import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

from scripts import tx_direction_data as data
from scripts import tx_direction_markets as markets, tx_direction_optimized as model
from tests.replay_tx_direction import BUNDLE, REFERENCE, raw_labels, verify_daily_forecasts
from tests.replay_tx_direction_accuracy import check_values


ORDER = ("independent", "confirmation", "early", "recent")
WARMUP = {"independent": "2008-10-01", "confirmation": "2014-10-01",
          "early": "2019-09-01", "recent": "2024-09-01"}
SOURCES = {"independent": "tx_direction_optimized_sources.json", "confirmation": "tx_direction_accuracy_sources.json",
           "early": "tx_direction_sources.json", "recent": "tx_direction_sources.json"}
FILES = ("features.csv", "outcomes.csv", "market_signals.csv")
RESULTS = REFERENCE / "tx_direction_optimized"


def checksum(raw):
    return hashlib.sha256(raw).hexdigest()


def unpack(era, target):
    meta = json.loads((BUNDLE / "optimized_snapshot.json").read_bytes())[era]
    path = BUNDLE / meta["archive"]
    if checksum(path.read_bytes()) != meta["sha256"]:
        raise ValueError(f"Changed input archive for {era}")
    expected = {f"{split}/{name}" for split in ("train", "test") for name in FILES}
    with ZipFile(path) as archive:
        if set(meta["members"]) != expected or sorted(archive.namelist()) != sorted(expected):
            raise ValueError(f"Unexpected input files in {era}")
        for member in sorted(expected):
            raw = archive.read(member)
            if checksum(raw) != meta["members"][member]:
                raise ValueError(f"Changed input {era}/{member}")
            out = target / member
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(raw)


def rebuild(era, root, cache, offline):
    start, end, _, last, _ = model.ERAS[era]
    for split, (first, final) in (("train", (start, end)), ("test", (WARMUP[era], last))):
        folder = root / split
        folder.mkdir()
        args = SimpleNamespace(start=date.fromisoformat(first), end=date.fromisoformat(final), backend="cpu",
                               threads=4, arch=86, nvcc=None, cache=cache, offline=offline)
        data.prepare(args, folder)
        markets.build_signals(folder, cache, folder, offline)


def replay(era, from_exchange=False, cache=None, offline=False):
    expected_profile = json.loads((RESULTS / f"{era}_profile.json").read_bytes())
    expected = json.loads((RESULTS / f"{era}_summary.json").read_bytes())
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        if from_exchange:
            rebuild(era, root, cache, offline)
        else:
            unpack(era, root)
        train, test = root / "train", root / "test"
        profile = model.fit(era, train, train)
        check_values(json.loads(json.dumps(profile)), expected_profile, f"{era}.profile")
        score = root / "score"
        score.mkdir()
        result = model.evaluate(test, test, profile, score)
        check_values(result, expected, f"{era}.summary")
        verify_daily_forecasts(score / "forecasts.csv", RESULTS / f"{era}_forecasts.csv")
        correct = {rule: metrics["correct"] for rule, metrics in result["metrics"].items()}
        check = {"era": era, "moves": result["n"], "refitted": True, "correct": correct,
                 "always_up_net_correct": {rule: correct["always_up"] - correct[rule]
                                           for rule in ("black_accuracy", "black_context")}}
        if cache is not None:
            check.update(raw_labels(cache, test, score / "forecasts.csv", result["test_start"], result["test_end"],
                                    REFERENCE / SOURCES[era]))
        return check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--era", choices=ORDER, help="Default: run all four periods")
    parser.add_argument("--from-exchange", action="store_true", help="Rebuild every input using the dated sources")
    parser.add_argument("--cache", type=Path, help="Raw input cache, also used to audit TX closing trades")
    parser.add_argument("--offline", action="store_true", help="Rebuild using the local raw cache")
    args = parser.parse_args()
    if args.offline and not args.from_exchange:
        parser.error("--offline applies to --from-exchange; the default replay is already offline")
    cache = args.cache or (Path("cache/tx-direction") if args.from_exchange else None)
    print(json.dumps([replay(era, args.from_exchange, cache, args.offline)
                      for era in ((args.era,) if args.era else ORDER)], indent=2))
