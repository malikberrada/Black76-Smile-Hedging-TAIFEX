"""Inputs for the PHS two-sided opening-price experiment."""
from collections import defaultdict
import csv
import math

from run import native
from .hkex_data import (DayPrice, Observation, bucket, cohort, filename, parse_prices,
                        previous_session)
from .hkex_phs import write_panel

PHASES = {"develop": "opening_training", "confirm": "opening_confirmation", "repeat": "validation"}


def grouping(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.day, row.expiry].append(row)
    return groups


def prior_panel(groups, cache, heldout):
    """Construct only past calibration marks. A masked query exports each fitted law."""
    quotes = []
    last = None
    for (day, expiry), group in groups.items():
        past = previous_session(day)
        if past != last:
            options, futures = [parse_prices((cache / filename(p, past)).read_bytes(), p, past)
                                for p in ("phso", "hsif")]
            last = past
        month = expiry.isoformat()[:7]
        f = futures.get(month)
        if f is None or f.official <= 0:
            continue
        training = []
        for (series, strike, side), obj in sorted(options.items()):
            if series != month or obj.official <= 0 or abs(math.log(strike / f.official)) > .12:
                continue
            b = bucket(series, strike)
            if b == heldout or (heldout != 0 and b == 0):
                continue
            training.append(Observation(past, expiry, strike, side, obj, f, False))
        if len({q.strike for q in training}) < 8 or len({q.side for q in training}) < 2:
            continue
        quotes.extend(training)
        query = next(q for q in group if q.test)
        quotes.append(Observation(past, expiry, query.strike, query.side, DayPrice(0, 0, 0), f, True))
    return quotes


def fitted(rows, track, folder, tag, engine, args, ui):
    if not rows:
        return {}
    panel, predictions = folder / (tag + ".tsv"), folder / (tag + ".csv")
    write_panel(panel, rows, track)
    native([engine, panel, predictions, args.backend, args.threads], ui, "PHS " + tag)
    law = {}
    with predictions.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["price"] or row["split"] != "1":
                raise ValueError("A reserved price reached the native fitter")
            key = row["day"], row["expiry"]
            params = tuple(float(row[s]) for s in ("black_vol", "base_vol", "stress_vol", "jump", "hazard"))
            if key in law and law[key] != params:
                raise ValueError("Inconsistent parameter export")
            law[key] = params
    return law


def batches(phase, cache, folder, engine, args, ui):
    for fold in ((1, 2, 3, 4) if phase == "develop" else (0,)):
        rows, _ = cohort(PHASES[phase], cache, fold)
        groups = grouping(rows)
        prefix = f"fold{fold}_"
        current = fitted(rows, "opening", folder, prefix + "open", engine, args, ui)
        prior_rows = prior_panel(groups, cache, fold)
        previous = fitted(prior_rows, "official", folder, prefix + "previous", engine, args, ui)
        for (day, expiry), group in groups.items():
            theta = current[day.isoformat(), expiry.isoformat()]
            lag = previous.get((previous_session(day).isoformat(), expiry.isoformat()))
            yield fold, group, theta, lag
