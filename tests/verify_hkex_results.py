"""Recompute PHS held-out price errors from raw HKEX records and native predictions."""
import argparse
from collections import defaultdict
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference" / "hkex_phs"
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
DETAIL = re.compile(r"^([A-Z]{3})-(\d{2})\s+")
# The published optimum is the full one-event model. The replay therefore reads
# its native 12-node output independently of the Python 64-node research pricer.
TOLERANCE = .001


def load(path):
    return json.loads(path.read_bytes())


def market_records(path, option):
    records = {}
    for line in path.read_text(encoding="latin1").splitlines():
        m = DETAIL.match(line)
        cells = line.split("|")
        if not m or len(cells) < 3:
            continue
        left, regular = cells[0].split(), cells[1].replace(",", "").split()
        if left[1:3] == ["E", "X"]:
            continue
        month = f"20{m[2]}-{MONTHS.index(m[1])+1:02d}"
        key = (month, int(left[1].replace(",", "")), left[2]) if option else month
        volume = regular[6 if option else 3]
        if volume in ("0", "-", "--", "N/A"):
            continue
        if key in records:
            raise ValueError(f"Duplicate record {key} in {path.name}")
        records[key] = (float(regular[0]), float(regular[3 if option else 4]))
    return records


def source_check(phase, cache):
    pins = load(REF / (phase + "_sources.json"))["sha256"]
    for name, expected in pins.items():
        if hashlib.sha256((cache / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Source digest mismatch for " + name)
    return len(pins)


def replay(run, cache):
    ref = load(REF / "validation.json")
    selection = load(REF / "selection.json")
    if ref["selected_retention"] != 1 or selection["selected_retention"] != 1:
        raise ValueError("This reference audit is for the published full-retention optimum")
    n_sources = sum(source_check(phase, cache) for phase in ("development", "validation"))
    cohort = None
    result = {"verified_reports": n_sources}
    for idx, track in enumerate(("opening", "official")):
        observed = defaultdict(list)
        keys = set()
        prior = None
        with (run / (track + "_native.csv")).open(newline="") as stream:
            for row in csv.DictReader(stream):
                day, expiry, k, side = row["day"], row["expiry"], int(row["strike"]), row["side"]
                key = (day, expiry, k, side)
                month = expiry[:7]
                digest = hashlib.sha256(f"BB76-PHS-v1|{month}|{k}".encode()).digest()
                if int.from_bytes(digest[:8], "big") % 5 or key in keys or row["price"] or row["split"] != "1":
                    raise ValueError(f"Invalid held-out observation {key}")
                keys.add(key)
                if day != prior:
                    suffix = date.fromisoformat(day).strftime("%y%m%d.htm")
                    opts = market_records(cache / ("phso" + suffix), True)
                    futs = market_records(cache / ("hsif" + suffix), False)
                    prior = day
                actual = opts[(month, k, side)][idx]
                if float(row["forward"]) != futs[month][idx]:
                    raise ValueError(f"Wrong delivery month or futures price for {key}")
                errors = float(row["black"]) - actual, float(row["model"]) - actual
                for group in ("pooled", day[:7], side):
                    observed[group].append(errors)
        if cohort is not None and keys != cohort:
            raise ValueError("Opening and closing samples differ")
        cohort = keys
        published = ref["tracks"][track]
        expected = {"pooled": published["pooled"], **published["by_month"], **published["by_side"]}
        if expected.keys() != observed.keys():
            raise ValueError("Missing comparison groups")
        max_diff = 0.
        for group, values in observed.items():
            n = len(values)
            if n != expected[group]["observations"]:
                raise ValueError("Different observation count in " + group)
            for col, label in enumerate(("black", "optimized")):
                errs = [v[col] for v in values]
                rmse = math.sqrt(math.fsum(v*v for v in errs) / n)
                mae = math.fsum(map(abs, errs)) / n
                for value, stat in ((rmse, "rmse"), (mae, "mae")):
                    diff = abs(value - expected[group][label][stat])
                    if diff > TOLERANCE:
                        raise ValueError(f"{track} {group} {label} {stat} differs by {diff}")
                    max_diff = max(max_diff, diff)
        result[track] = {"scored": len(keys), "max_absolute_metric_difference": max_diff}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "hkex_phs" / "validation")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache" / "hkex-phs")
    args = parser.parse_args()
    print(json.dumps(replay(args.run, args.cache), indent=2))
