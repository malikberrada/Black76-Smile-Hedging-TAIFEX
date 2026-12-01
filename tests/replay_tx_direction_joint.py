"""Refit chronological TX forecasts and verify the upside and downside margins against the frozen Black controls."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import tx_direction as original, tx_direction_data as data, tx_direction_joint as joint
from scripts import tx_direction_optimized as model
from tests.replay_tx_direction import REFERENCE, raw_labels
from tests.replay_tx_direction_accuracy import check_values
from tests.replay_tx_direction_optimized import SOURCES, RESULTS as ACCURACY, checksum
from tests.replay_tx_direction_recall import export_ledgers, join_followup_inputs, read_json
from tests.replay_tx_direction_two_sided import prepare, IDENTITY, ORDER, RESULTS as FROZEN


RESULTS = REFERENCE / "tx_direction_joint"
NAMES = ("v3_direction", "v3_preserve", "original_v3", *joint.BLACK, "black_joint", "black_joint_preserve", "always_up")


def margins(metrics, name):
    m = metrics[name]
    per_control = {k: {"up": m["up_correct"]-metrics[k]["up_correct"],
                       "down": m["down_correct"]-metrics[k]["down_correct"]} for k in joint.BLACK}
    worst = {side: min(pair[side] for pair in per_control.values()) for side in ("up","down")}
    return {"per_control":per_control, "versus_best":worst, "leads_both":min(worst.values()) > 0,
            "change_in_original_correct_rises":m["up_correct"]-metrics["original_v3"]["up_correct"]}


def counts(rows):
    y = np.array([int(r["up"]) for r in rows])
    if len(set(r["date"] for r in rows)) != len(rows) or set(y) != {0,1}:
        raise ValueError("Expected unique dated movements and two realized classes")
    metrics = {k:original.classification(y,np.array([r[k+"_call"]=="up" for r in rows])) for k in NAMES}
    return {"n":len(rows), "up":int(y.sum()), "down":int(len(y)-y.sum()), "metrics":metrics,
            "margins":{k:margins(metrics,k) for k in ("v3_direction","v3_preserve","black_joint","black_joint_preserve")}}


def paired_intervals(windows, models=("v3_direction", "v3_preserve")):
    """Paired ten-session circular blocks sampled within each distinct era."""
    group = (*models, *joint.BLACK)
    totals = np.zeros((original.RESAMPLES, 2, len(group)), dtype=int)
    classes = np.zeros((original.RESAMPLES, 2), dtype=int)
    rng = np.random.default_rng(original.SEED)
    for rows in windows:
        y = np.array([int(r["up"]) for r in rows], dtype=bool)
        calls = np.array([[r[k+"_call"]=="up" for k in group] for r in rows])
        n, width = len(rows), min(len(rows),original.BLOCK)
        for i in range(0, original.RESAMPLES, 100):
            b = min(100, original.RESAMPLES-i)
            starts = rng.integers(n,size=(b,(n+width-1)//width))
            ids = ((starts[:,:,None]+np.arange(width))%n).reshape(b,-1)[:,:n]
            sign, h = y[ids], calls[ids]
            classes[i:i+b] += np.stack((sign.sum(axis=1),(~sign).sum(axis=1)),axis=1)
            totals[i:i+b,0,:] += (sign[:,:,None]&h).sum(axis=1)
            totals[i:i+b,1,:] += (~sign[:,:,None]&~h).sum(axis=1)
    valid = (classes > 0).all(axis=1)
    best = totals[valid,:,len(models):].max(axis=2)
    out = {}
    for j,k in enumerate(models):
        diffs = (totals[valid,:,j]-best)/classes[valid]
        out[k] = {side:np.quantile(diffs[:,d],[.025,.975]).tolist() for d,side in enumerate(("up","down"))}
    return out


def check_legacy(rows, earlier):
    for row, old in zip(rows,earlier,strict=True):
        if any(row[k] != old[k] for k in IDENTITY):
            raise ValueError(f"Different underlying movement at {row['date']}")
        if any(row[k+"_call"] != old[k+"_call"] for k in joint.BLACK) or row["original_v3_call"] != old["v3_direction_call"]:
            raise ValueError(f"Different frozen benchmark at {row['date']}")


def score_period(root, name, source, profile, published, first, last, expected_legacy_hash, cache):
    dest, old = root/("score_"+name), root/("old_"+name)
    dest.mkdir()
    old.mkdir()
    model.evaluate(source,source,published,old,first,last)
    if expected_legacy_hash and checksum((old/"forecasts.csv").read_bytes()) != expected_legacy_hash:
        raise ValueError("Legacy calls differ from the previous historical study")
    summary = model.evaluate(source,source,profile,dest,first,last)
    forecasts = dest/"forecasts.csv"
    rows = original.records(forecasts)
    check_legacy(rows, original.records(old/"forecasts.csv"))
    dates = model.observations(source,source,last,joint_features=True)
    for r in rows:
        day = dates[r["date"]]
        calls = model.forecast([day],profile)
        if any(bool(calls[k][0]) != (r[k+"_call"]=="up") for k in NAMES):
            raise ValueError(f"Individual forecast differs at {r['date']}")
    audit = {}
    if cache is not None:
        src = "recent" if name=="additional" else "confirmation" if name=="followup" else name
        audit = raw_labels(cache,source,forecasts,first,last,REFERENCE/SOURCES[src])
        if audit["missing_forecast_origins"] or audit["raw_labels_verified"] != len(rows):
            raise ValueError(f"Incomplete raw-price verification in {name}")
    report = {"start":first, "end":last, "fit_end":profile["training_end"], "input_sha256":summary["input_sha256"],
              "forecast_sha256":checksum(forecasts.read_bytes()), **counts(rows)}
    return report, forecasts, rows, audit


def run(root, from_exchange=False, cache=None, offline=False, pin=True):
    inputs = prepare(root,from_exchange,cache,offline)
    hashes = read_json(FROZEN/"results.json")["periods"]
    history, results, ledgers, files, profiles, audits = [], {}, {}, {}, {}, {}
    for era in ORDER:
        train, test = inputs[era]
        published = read_json(FROZEN/(era+"_profile.json"))
        train_rows, train_counts = model.sample(train,train,published["training_start"],published["training_end"],joint_features=True)
        fitted, local = joint.fit(train_rows,train_counts,model.input_hashes(train,train),published,history)
        if pin or era=="independent":
            check_values(fitted, read_json(RESULTS/(era+"_profile.json")), era+".fit")
        profiles[era] = fitted
        # Save the exact aggregate calibration history required to refit this deployment with the normal CLI.
        prior_file = root/(era+"_prior.json")
        data.dump_json(prior_file,history)
        files[prior_file.name] = prior_file
        first, last = published["test_start"], published["test_end"]
        results[era], path, ledgers[era], audits[era] = score_period(root,era,test,fitted,published,first,last,
                                                                    hashes[era]["forecast_sha256"],cache)
        files[era+"_forecasts.csv"] = path
        test_rows, _ = model.sample(test,test,first,last,joint_features=True)
        history.extend((local,joint.settled_track(train_rows,test_rows,published)))
    additional = root/"additional"
    additional.mkdir()
    join_followup_inputs(inputs["early"][1],inputs["recent"][0],additional,"2022-08-01","2022-11-01")
    extra, path, extra_rows, audits["additional"] = score_period(root,"additional",additional,profiles["early"],
        read_json(FROZEN/"early_profile.json"),"2022-11-01","2024-10-31",None,cache)
    files["additional_forecasts.csv"] = path
    primary = [ledgers[k] for k in ORDER]
    pooled = counts([r for segment in primary for r in segment])
    pooled["paired_recall_margin_ci95"] = paired_intervals(primary)
    extra["paired_recall_margin_ci95"] = paired_intervals([extra_rows])
    # The original total-accuracy-tuned Black rules have archived forecasts on four of the five periods.
    prior = [r for era in ORDER if era != "followup" for r in original.records(ACCURACY/(era+"_forecasts.csv"))]
    common = [r for era in ORDER if era != "followup" for r in ledgers[era]]
    if any(any(a[k]!=b[k] for k in IDENTITY) for a,b in zip(common,prior,strict=True)):
        raise ValueError("The four accuracy-tuned Black comparisons use different movements")
    y = np.array([int(r["up"]) for r in prior])
    accuracy_controls = {k:original.classification(y,np.array([r[k+"_call"]=="up" for r in prior])) for k in joint.BLACK}
    common_metrics = counts(common)["metrics"]
    external = {"n":len(y),"metrics":{**accuracy_controls,**{k:common_metrics[k] for k in ("v3_direction","v3_preserve")}}}
    return {"periods":results, "pooled":pooled, "additional":extra, "accuracy_controls_four_periods":external}, files, profiles, audits


def replay(from_exchange, cache, offline, out):
    with TemporaryDirectory() as tmp:
        report, files, _, raw = run(Path(tmp),from_exchange,cache,offline)
        check_values(report,read_json(RESULTS/"results.json"),"joint")
        if out is not None:
            export_ledgers(out,files)
        return {"moves":report["pooled"]["n"], "primary":report["pooled"]["margins"]["v3_direction"],
                "preserve":report["pooled"]["margins"]["v3_preserve"],
                "additional":report["additional"]["margins"]["v3_direction"],"raw":raw}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-exchange",action="store_true",help="Rebuild the dated TX, TXO and cash inputs")
    parser.add_argument("--cache",type=Path,help="Raw reports used for the independent TX last-trade audit")
    parser.add_argument("--offline",action="store_true",help="Rebuild using only the populated raw cache")
    parser.add_argument("--out",type=Path,help="Write the verified predictions and earlier aggregate evidence locally")
    args=parser.parse_args()
    if args.offline and not args.from_exchange:
        parser.error("--offline applies to source reconstruction. The bundled replay is already offline.")
    cache=args.cache or (Path("cache/tx-direction") if args.from_exchange else None)
    print(json.dumps(replay(args.from_exchange,cache,args.offline,args.out),indent=2))
