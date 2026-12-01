"""Construct same-date TX session and TXO activity measures from pinned TAIFEX reports."""

import argparse
import csv
import hashlib
import io
import json
from calendar import monthrange
from collections import defaultdict
from datetime import date
from math import exp, log, log1p, sqrt
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from scripts import (
    market,
    tx_direction as original,
    tx_direction_data as data,
    tx_direction_snapshots as snapshots,
)

FUTURES = (
    "night_return",
    "opening_gap",
    "day_return",
    "night_location",
    "day_location",
    "night_range",
    "day_range",
    "night_volume_share",
    "future_mid_gap",
    "future_spread",
    "market_volume",
    "delivery_volume_share",
)
OPTIONS = (
    "monthly_flow",
    "weekly_flow",
    "near_flow",
    "tail_flow",
    "near_premium_flow",
    "tail_premium_flow",
    "night_option_flow",
    "option_forward_gap",
)
FIELDS = FUTURES + OPTIONS


def imbalance(call, put):
    return (call - put) / (call + put) if call + put else 0.0


def futures_reports(path, origins, bars, total):
    for row in market.rows(path):
        day = row["date"].replace("/", "-")
        series = row["contract month(week)"]
        session = row["trading session"].lower()
        if day not in origins or row["contract"] != "TX" or len(series) != 6 or not series.isdigit():
            continue
        volume = market.number(row["volume"]) or 0.0
        if session == "regular":
            total[day] += volume
        if series == origins[day]["contract"]:
            key = (day, session)
            if key in bars:
                raise ValueError(f"Duplicate TX bar for {key}")
            bars[key] = {
                k: market.number(row[k])
                for k in ("open", "high", "low", "last", "best bid", "best ask", "volume")
            }


def option_reports(path, origins, activity, quotes):
    for row in market.rows(path):
        day = row["date"].replace("/", "-")
        if day not in origins or row["contract"] != "TXO":
            continue
        series, side = row["contract month(week)"], row["call/put"]
        if "/" in series or side not in ("Call", "Put"):
            continue
        j = int(side == "Put")
        volume = market.number(row["volume"]) or 0.0
        session = row["trading session"].lower()
        if session == "after-hours":
            # TAIFEX assigns the preceding night to the following regular trading date.
            activity[day][6][j] += volume
            continue
        if session != "regular":
            continue
        origin = origins[day]
        is_month = series == origin["contract"]
        if is_month:
            activity[day][0][j] += volume
        elif "W" in series or "F" in series:
            activity[day][1][j] += volume
        strike = market.number(row["strike price"])
        if not strike or strike <= 0:
            continue
        m = log(strike / float(origin["close"]))
        if abs(m) > 0.06:
            continue
        bid, ask = (market.number(row[k]) for k in ("best bid", "best ask"))
        mid = (bid + ask) / 2 if market.inside_quote(bid, ask) else None
        if mid is not None and is_month and abs(m) <= 0.025:
            quotes[day][strike][j] = mid
        if (m if j == 0 else -m) >= 0:
            band = 2 + int(abs(m) > 0.015)
            activity[day][band][j] += volume
            if mid is not None:
                activity[day][band + 2][j] += volume * mid


def signed_move(a, b, unit):
    return max(-5.0, min(5.0, log(a / b) / unit)) if a and b and min(a, b) > 0 else 0.0


def location(bar):
    low, high, last = (bar.get(k) for k in ("low", "high", "last"))
    if not all((low, high, last)) or high <= low:
        return 0.0
    return (2 * last - high - low) / (high - low)


def session_values(day, row, bars, total, activity, quotes):
    close = float(row["close"])
    unit = 0.25 * exp(float(row["log_vol"])) / sqrt(252)
    regular, night = bars[day, "regular"], bars.get((day, "after-hours"), {})
    if regular["last"] != close:
        raise ValueError(f"Raw and bundled TX close differ on {day}")
    o, high, low, bid, ask, vol = (
        regular[k] for k in ("open", "high", "low", "best bid", "best ask", "volume")
    )
    if vol is None or vol <= 0:
        raise ValueError(f"Missing regular TX volume on {day}")
    night_vol = night.get("volume") or 0.0
    mid = (bid + ask) / 2 if bid and ask and 0 < bid <= ask else None
    pairs = [strike + c - p for strike, (c, p) in quotes[day].items() if c and p]
    values = (
        signed_move(night.get("last"), night.get("open"), unit),
        signed_move(o, night.get("last"), unit),
        signed_move(close, o, unit),
        location(night),
        location(regular),
        signed_move(night.get("high"), night.get("low"), unit),
        signed_move(high, low, unit),
        night_vol / (night_vol + vol) if night_vol + vol else 0.0,
        signed_move(mid, close, unit),
        signed_move(ask, bid, unit) if mid else 0.0,
        log1p(total[day]),
        vol / total[day] if total[day] else 0.0,
        *(imbalance(c, p) for c, p in activity[day]),
        signed_move(median(pairs), close, unit) if len(pairs) >= 3 else 0.0,
    )
    return dict(
        date=day,
        contract=row["contract"],
        **{k: format(v, ".12g") for k, v in zip(FIELDS, values, strict=True)},
    )


def build(rows, cache, first, last, manifest=None):
    """Project origin features, with no outcome, settlement price or open interest as input."""
    origins = {r["date"]: r for r in rows if first <= r["date"] <= last}
    if not origins:
        raise ValueError("No feature origins in requested range")
    bars, total = {}, defaultdict(float)
    activity = defaultdict(lambda: [[0.0, 0.0] for _ in range(7)])
    quotes = defaultdict(lambda: defaultdict(lambda: [None, None]))
    if manifest is None:
        start = date.fromisoformat(first).replace(day=1)
        stop = date.fromisoformat(last)
        months = data.monthly_windows(start, stop.replace(day=monthrange(stop.year, stop.month)[1]))
        pins = data.official_pins()
        files = market.sources(months)
    else:
        pins = files = manifest
    for name in sorted(files):
        if not name.startswith(("futures_", "options_")):
            continue
        path = cache / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != pins[name]["sha256"]:
            raise ValueError(f"Changed TAIFEX input {name}")
        if name.startswith("futures_"):
            futures_reports(path, origins, bars, total)
        else:
            option_reports(path, origins, activity, quotes)
    return [session_values(d, origins[d], bars, total, activity, quotes) for d in sorted(origins)]


def bundled(member):
    """Read just one of the two raw-market feature panels after verifying its identity."""
    meta = json.loads((snapshots.BUNDLE / "session_signals.json").read_bytes())
    archive = snapshots.BUNDLE / meta["archive"]
    if snapshots.checksum(archive.read_bytes()) != meta["sha256"]:
        raise ValueError("The TX session input archive has changed")
    with ZipFile(archive) as source:
        if sorted(source.namelist()) != sorted(meta["members"]):
            raise ValueError("Unexpected TX session input files")
        raw = source.read(member)
    if snapshots.checksum(raw) != meta["members"][member]:
        raise ValueError(f"Incorrect TX session features for {member}")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Prepared TX directory with features.csv and sources.json"
    )
    parser.add_argument(
        "--cache", type=Path, required=True, help="Cache populated by the TX data preparation command"
    )
    parser.add_argument("--out", type=Path, required=True, help="New output CSV")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    rows = original.records(args.data / "features.csv")
    manifest = json.loads((args.data / "sources.json").read_bytes())
    values = build(rows, args.cache, min(r["date"] for r in rows), max(r["date"] for r in rows), manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.dump_csv(args.out, list(values[0]), values)
