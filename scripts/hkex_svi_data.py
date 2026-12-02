"""Build matched native V3 and raw SVI fits from the pinned PHS reports."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
import csv

from run import ROOT
from .hkex_data import TITLES, cohort, days_in, filename, previous_session, sources
from .hkex_opening_data import grouping, fitted, prior_panel
from .hkex_phs import read_json, source_id
from .svi import fit_slice

PHASES = {"develop": "opening_training", "april_june": "opening_confirmation",
          "july_august": "development", "september_november": "validation"}


def pinned_data(phase, cache, offline, *, sessions=None):
    requested = list(days_in(PHASES[phase]) if sessions is None else sessions)
    dates = [previous_session(requested[0]), *requested]
    required = {filename(p, d) for p in TITLES for d in dates}
    known = {}
    for group in ("hkex_phs", "hkex_opening"):
        for path in (ROOT/"reference"/group).glob("*_sources.json"):
            for key, value in read_json(path)["sha256"].items():
                if key in known and known[key] != value:
                    raise ValueError("Conflicting source pin for " + key)
                known[key] = value
    pins = {name: known[name] for name in required}
    got = sources(PHASES[phase], cache, pins, offline, include_previous=True, sessions=requested)
    if got != pins:
        raise ValueError("Incomplete source set for " + phase)
    return {"reports":len(pins), "source_sha256":source_id(pins)}


def calibration_jobs(tag, groups, native_laws, track):
    for (day, exp), rows in groups.items():
        training = [r for r in rows if not r.test]
        key = day.isoformat(), exp.isoformat()
        future = getattr(training[0].future, track)
        years = (exp-day).days/365
        strikes = [r.strike for r in training]
        signs = [1 if r.side == "C" else -1 for r in training]
        targets = [getattr(r.option, track) for r in training]
        yield (tag, *key, future, years, native_laws[key][0], strikes, signs, targets)


def slices(phase, folder, args, engine, ui, diagnostics):
    """The native and SVI fitting inputs share the same masked option records."""
    folds = (1, 2, 3, 4) if phase == "develop" else (0,)
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext(None)
    with pool as workers, (folder/"svi_fits.csv").open("w", newline="") as out:
        writer = None
        for fold in folds:
            rows, _ = cohort(PHASES[phase], args.cache, fold)
            current_groups = grouping(rows)
            past_rows = prior_panel(current_groups, args.cache, fold)
            past_groups = grouping(past_rows)
            jobs, native, svi = [], {}, {}
            tracks = [("open", rows, current_groups, "opening"), ("prior", past_rows, past_groups, "official")]
            if phase != "develop":
                tracks.append(("close", rows, current_groups, "official"))
            for tag, panel, groups, field in tracks:
                theta = fitted(panel, field, folder, f"fold{fold}_{tag}", engine, args, ui)
                jobs.extend(calibration_jobs(tag, groups, theta, field))
                native[tag] = theta
            results = workers.map(fit_slice, jobs, chunksize=2) if workers else map(fit_slice, jobs)
            for count, (key, curve, diag) in enumerate(results, 1):
                svi[key] = curve
                tag, day, expiry = key
                entry = {"fold":fold, "source":tag, "day":day, "expiry":expiry, **asdict(curve), **diag}
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=entry)
                    writer.writeheader()
                writer.writerow(entry)
                diagnostics.append(diag)
                if count % 10 == 0 or count == len(jobs):
                    ui.update("Raw SVI price calibration", count, len(jobs), "slices", f"{phase}, fold {fold}")
            for (day, expiry), group in current_groups.items():
                now = day.isoformat(), expiry.isoformat()
                past = previous_session(day).isoformat(), expiry.isoformat()
                current = (native["open"][now], svi[("open", *now)])
                prior = ((native["prior"][past], svi[("prior", *past)]) if past in native["prior"] else None)
                closing = (native["close"][now], svi[("close", *now)]) if "close" in native else None
                yield fold, group, current, prior, closing
