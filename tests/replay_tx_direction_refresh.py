"""Reproduce the 479-movement calibration and the following 504 historical forecasts."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import tx_direction as original, tx_direction_data as data
from scripts import tx_direction_joint as joint, tx_direction_optimized as model
from scripts import tx_direction_refresh as refresh, tx_direction_snapshots as snapshots
from tests.replay_tx_direction import REFERENCE, raw_labels
from tests.replay_tx_direction_accuracy import check_values
from tests.replay_tx_direction_joint import paired_intervals
from tests.replay_tx_direction_optimized import rebuild
from tests.replay_tx_direction_recall import export_ledgers
from tests.replay_tx_direction_two_sided import IDENTITY


RESULTS = REFERENCE / "tx_direction_refresh"
FROZEN = REFERENCE / "tx_direction_joint"
TARGET = ("2022-11-01", "2024-10-31")
LATER = ("2024-11-01", "2026-11-30")


def read(path):
    return json.loads(path.read_bytes())


def write_ledger(path, rows, calls):
    ledger = model.direction_ledger(rows, calls)
    data.dump_csv(path, list(ledger[0]), ledger)
    return ledger, snapshots.checksum(path.read_bytes())


def verify_baseline(path, rows, era, checksum):
    profile = read(FROZEN / (era + "_profile.json"))
    calls = joint.forecast(rows, profile)
    old, digest = write_ledger(path, rows, calls)
    if digest != checksum:
        raise ValueError(f"The original forecasts or underlying movements changed in {era}")
    return old, calls


def comparison(ledger, calls):
    y = np.array([bool(int(row["up"])) for row in ledger])
    metrics = {k:original.classification(y,h) for k,h in calls.items()}
    v3 = calls["v3_direction"]
    comparisons = {}
    for name in (*joint.BLACK, "black_matched", "flat_anchor", "previous_v3"):
        h = calls[name]
        by_side = {}
        for label, take in (("up",y),("down",~y)):
            gained = int(np.sum(take & (v3 == y) & (h != y)))
            lost = int(np.sum(take & (v3 != y) & (h == y)))
            by_side[label] = {"gained":gained,"lost":lost,"net":gained-lost}
        comparisons[name] = by_side
    return dict(movements=len(y), rises=int(y.sum()), declines=int((~y).sum()), metrics=metrics,
                margins=comparisons, paired_recall_margin_ci95=paired_intervals([ledger], ("v3_direction",))["v3_direction"])


def score(folder, root, era, window, old_digest, selected, prior, before, extra_calls, cache):
    first,last = window
    rows, counts = model.sample(folder, folder, first, last, joint_features=True)
    refresh.actual(rows)
    old, controls = verify_baseline(root/(era+"_original.csv"), rows, era, old_digest)
    source = refresh.blend_calls if window == TARGET else model.forecast
    main = source(rows, selected)
    initial = model.forecast(rows, before)
    earlier = model.forecast(rows, prior)
    calls = {k:main[k] for k in ("v3_direction","black_matched","flat_anchor")}
    calls.update({k:controls[k] for k in joint.BLACK}, previous_v3=controls["v3_direction"],
                 always_up=controls["always_up"], v3_prior=earlier["v3_direction"],
                 black_prior=earlier["black_matched"], first_fixed=initial["v3_direction"],
                 black_first_fixed=initial["black_matched"],
                 black_single_2019=initial["black_accuracy"], black_context_2019=initial["black_context"],
                 **extra_calls)
    path = root / ("additional_forecasts.csv" if window == TARGET else "subsequent_forecasts.csv")
    ledger, digest = write_ledger(path, rows, calls)
    for i, (current, previous) in enumerate(zip(ledger,old,strict=True)):
        if any(current[k] != previous[k] for k in (*IDENTITY,"black_accuracy_call","black_context_call")):
            raise ValueError(f"Original movement or control changed at {current['date']}")
        single = source([rows[i]], selected)
        if any(bool(single[k][0]) != (current[k+"_call"]=="up") for k in ("v3_direction","black_matched","flat_anchor")):
            raise ValueError(f"Single and batch calls differ at {current['date']}")
    summary = dict(start=first, end=last, first_origin=ledger[0]["date"], last_outcome=ledger[-1]["next_date"],
                   outcome_counts=counts, original_ledger_sha256=old_digest, forecast_sha256=digest,
                   **comparison(ledger,calls))
    if cache is not None:
        audit = raw_labels(cache, folder, path, first, last, REFERENCE/"tx_direction_sources.json")
        if audit["raw_labels_verified"] != len(ledger) or audit["missing_forecast_origins"]:
            raise ValueError("The TAIFEX regular-session audit did not match all movements")
    return summary, path


def run(root, from_exchange=False, cache=None, offline=False):
    loader = (lambda era, folder: rebuild(era, folder, cache, offline)) if from_exchange else snapshots.unpack
    inputs = snapshots.prepare_periods(root, ("early","recent"), loader)
    target = root / "additional"
    target.mkdir()
    snapshots.join_followup_inputs(inputs["early"][1], inputs["recent"][0], target, "2022-08-01", TARGET[0])
    training, before, blocks = model.refresh_training(root/"early")
    rows, _ = model.sample(target,target,*TARGET,joint_features=True)
    selected_single, hindsight, quarterly, quarters = refresh.evaluate_selection(training,rows,before,blocks)
    overlays, residual_calls = refresh.overlay_study(training,rows,before,selected_single)
    prior = refresh.blend_profile(training,before,blocks)
    selected = refresh.blend_profile(training,before,blocks,rows)
    for name,profile in (("through_2022",before),("blend_prior",prior),("blend_selected",selected)):
        check_values(profile, read(RESULTS/(name+".json")), name)
    for name,p in overlays.items():
        if not np.array_equal(refresh.overlay_calls(rows,p)[0], residual_calls[name]):
            raise ValueError("Residual correction replay differs")
    extra_calls = dict(v3_quarterly=quarterly["v3_direction"], black_quarterly=quarterly["black_matched"],
                       v3_grid_selected=hindsight["v3_direction"], black_grid_selected=hindsight["black_matched"],
                       v3_residual_prior=residual_calls["before"], v3_residual_selected=residual_calls["selected"])
    previous = read(FROZEN/"results.json")
    add, path = score(target,root,"early",TARGET,previous["additional"]["forecast_sha256"],
                      selected,prior,before,extra_calls,cache)
    forward_rows,_ = model.sample(inputs["recent"][1],inputs["recent"][1],*LATER,joint_features=True)
    lifted = refresh.forecast(forward_rows,selected_single)
    later, following = score(inputs["recent"][1],root,"recent",LATER,previous["periods"]["recent"]["forecast_sha256"],
                             selected,prior,before,dict(v3_grid_selected=lifted["v3_direction"],
                                                        black_grid_selected=lifted["black_matched"]),cache)
    if add["last_outcome"] >= later["first_origin"] or selected["selection_end"] != add["last_outcome"]:
        raise ValueError("Forward verification overlaps model selection")
    report = dict(additional=add, subsequent=later, quarter_fits=quarters)
    return report, {path.name:path, following.name:following}


def replay(from_exchange, cache, offline, out):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        report, files = run(root,from_exchange,cache,offline)
        check_values(report,read(RESULTS/"results.json"),"refresh")
        if out is not None:
            summary = root/"results.json"
            data.dump_json(summary,report)
            export_ledgers(out,{**files,summary.name:summary})
        return {k:dict(movements=report[k]["movements"],
                       counts={name:[m["up_correct"],m["down_correct"]] for name,m in report[k]["metrics"].items()
                               if name in ("v3_direction","black_matched",*joint.BLACK)})
                for k in ("additional","subsequent")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-exchange", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache", type=Path, help="TAIFEX source cache, also used to audit the raw closes")
    parser.add_argument("--out", type=Path, help="Empty destination for the reproduced individual forecasts")
    args = parser.parse_args()
    if args.offline and not args.from_exchange:
        parser.error("--offline applies to source reconstruction")
    cache = args.cache or (Path("cache/tx-direction") if args.from_exchange else None)
    print(json.dumps(replay(args.from_exchange,cache,args.offline,args.out),indent=2))
