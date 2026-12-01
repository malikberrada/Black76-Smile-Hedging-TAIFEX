"""Refit and replay the frozen TX direction study; optionally audit labels against raw TX files."""
import argparse
import hashlib
import io
import json
import math
from contextlib import redirect_stdout
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from run import ROOT
from scripts import market, tx_direction as direction


BUNDLE = ROOT / "data" / "tx_direction"
REFERENCE = ROOT / "reference"


def verified_unpack(dest, archive="daily_sessions.zip", snapshot="snapshot.json"):
    meta = json.loads((BUNDLE / snapshot).read_bytes())
    packed = BUNDLE / archive
    if hashlib.sha256(packed.read_bytes()).hexdigest() != meta["archive_sha256"]:
        raise ValueError("Daily dataset archive digest differs.")
    required = {f"{sample}/{name}" for sample in ("train", "test")
                for name in ("features.csv", "outcomes.csv", "coverage.json")}
    if set(meta["members"]) != required:
        raise ValueError("Unexpected set of daily inputs.")
    with ZipFile(packed) as source:
        if set(source.namelist()) != required or len(source.namelist()) != len(required):
            raise ValueError("Unexpected or duplicate archive member.")
        for name in sorted(required):
            raw = source.read(name)
            if hashlib.sha256(raw).hexdigest() != meta["members"][name]:
                raise ValueError(f"Daily input digest differs for {name}")
            target = dest / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(raw)


def verify_daily_forecasts(actual_file, reference_file):
    actual = direction.records(actual_file)
    expected = direction.records(reference_file)
    if len(actual) != len(expected) or not expected:
        raise ValueError(f"Forecast count differs for {reference_file.name}")
    for observed, published in zip(actual, expected):
        if observed.keys() != published.keys():
            raise ValueError(f"Forecast columns differ for {reference_file.name}")
        for field, value in published.items():
            if field.endswith("_up_probability"):
                matches = math.isclose(float(observed[field]), float(value), rel_tol=0, abs_tol=1e-9)
            else:
                matches = observed[field] == value
            if not matches:
                raise ValueError(f"Forecast differs at {published['date']} in {field}")


def raw_labels(cache, test, forecasts, first=direction.TEST_START, last=direction.TEST_END, source_manifest=None):
    """Read official last trades independently, retaining one fixed delivery month per origin."""
    pins = json.loads((source_manifest or REFERENCE / "tx_direction_sources.json").read_bytes())
    marks, sessions = {}, set()
    for name, pin in pins.items():
        if not name.startswith("futures_"):
            continue
        _, source_start, source_end = Path(name).stem.split("_")
        if source_end < first or source_start > last:
            continue
        path = cache / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
            raise ValueError(f"Official TX CSV digest differs: {name}")
        for row in market.rows(path):
            month = row["contract month(week)"]
            if row["contract"] != "TX" or row["trading session"].lower() != "regular" or not (
                    len(month) == 6 and month.isdigit()):
                continue
            d = market.dated(row["date"]).isoformat()
            sessions.add(d)
            o, h, l, c, v = (market.number(row.get(k)) for k in ("open","high","low","last","volume"))
            if all(x is not None and x > 0 for x in (o, h, l, c, v)) and l <= min(o,c) <= max(o,c) <= h:
                marks[d,month] = c
    dates = sorted(d for d in sessions if first <= d <= last)
    expected = {}
    for current, following in zip(dates, dates[1:]):
        day = date.fromisoformat(current)
        month = day if day.day <= 10 else day.replace(day=28)+timedelta(days=4)
        series = month.strftime("%Y%m")
        left, right = marks.get((current,series)), marks.get((following,series))
        if left is not None and right is not None and left != right:
            expected[current] = (series, following, left, right, int(right>left))
    actual = {r["date"]:(r["contract"],r["next_date"],float(r["close"]),float(r["next_close"]),int(r["up"]))
              for r in direction.records(forecasts)}
    if expected != actual:
        raise ValueError("A scored date, contract, close or realized direction differs from the raw TX reports.")
    report = {"raw_labels_verified": len(expected), "raw_test_sessions": len(dates)}
    if test is not None:
        origins = {r["date"] for r in direction.records(test / "features.csv")}
        report["missing_forecast_origins"] = sum(d not in origins for d in dates)
    return report


def replay(raw_cache=None):
    reference_profile = json.loads((REFERENCE / "tx_direction_profile.json").read_bytes())
    reference_stats = json.loads((REFERENCE / "tx_direction_results.json").read_bytes())
    with TemporaryDirectory() as path:
        root = Path(path)
        verified_unpack(root)
        model, scoring = root/"model", root/"score"
        model.mkdir()
        scoring.mkdir()
        with redirect_stdout(io.StringIO()):
            direction.fit(SimpleNamespace(data=root/"train"), model)
            direction.evaluate(SimpleNamespace(data=root/"test",profile=model/"profile.json"), scoring)
        verify_daily_forecasts(scoring / "forecasts.csv", REFERENCE / "tx_direction_forecasts.csv")
        profile = json.loads((model/"profile.json").read_bytes())
        stats = json.loads((scoring/"summary.json").read_bytes())
        for key in ("training_end","latest_training_outcome","n_train","training_counts",
                    "training_features_sha256","training_outcomes_sha256"):
            if profile[key] != reference_profile[key]:
                raise ValueError(f"Training evidence differs at {key}")
        for name in ("v3_direction","black_calibrated"):
            got, want = profile[name], reference_profile[name]
            if (got["features"],got["ridge"]) != (want["features"],want["ridge"]):
                raise ValueError(f"Selected specification differs at {name}")
            for key in ("mean","scale","weights","intercept"):
                np.testing.assert_allclose(got[key],want[key],rtol=0,atol=1e-8)
        for key in ("test_start","test_end","n","outcomes","volatility_sources","by_month"):
            if stats[key] != reference_stats[key]:
                raise ValueError(f"Held-out counts differ at {key}")
        for name in direction.MODELS:
            for key, want in reference_stats["metrics"][name].items():
                actual = stats["metrics"][name][key]
                if not math.isclose(actual,want,abs_tol=1e-9,rel_tol=0):
                    raise ValueError(f"Metric differs at {name}.{key}: {actual} vs {want}")
        for name, want in reference_stats["paired_accuracy"].items():
            np.testing.assert_allclose(stats["paired_accuracy"][name]["ci95"],want["ci95"],rtol=0,atol=1e-9)
        report = {"training_observations": profile["n_train"], "test_observations": stats["n"],
                  "v3_correct": stats["metrics"]["v3_direction"]["correct"],
                  "black_correct": stats["metrics"]["black_76"]["correct"]}
        if raw_cache:
            report.update(raw_labels(raw_cache, root/"test", scoring/"forecasts.csv"))
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-cache", type=Path)
    print(json.dumps(replay(parser.parse_args().raw_cache), indent=2))
