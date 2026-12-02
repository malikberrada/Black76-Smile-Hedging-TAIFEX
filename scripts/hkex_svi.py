"""Compare frozen V3 with a raw SVI smile on HKEX options on deliverable futures."""
import argparse
from copy import copy
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from run import ROOT
from .hkex_data import days_in
from .hkex_opening import develop
from .hkex_opening_model import CENTER, Policy, Surface, prices
from .hkex_phs import build_points, read_json
from .hkex_svi_data import PHASES, pinned_data, slices
from .hkex_svi_stats import summarize
from .progress import Monitor, atomic_json

REF = ROOT/"reference"/"hkex_svi"
PROTOCOL = ROOT/"research"/"hkex_svi_protocol.md"


def design_hash():
    return hashlib.sha256(PROTOCOL.read_text(encoding="utf-8").encode()).hexdigest()


def surfaces(rows, current, prior):
    f = rows[0].future.opening
    t = (rows[0].expiry-rows[0].day).days/365
    strikes = np.asarray([r.strike for r in rows])
    signs = np.asarray([1 if r.side=="C" else -1 for r in rows])
    v3 = Surface(rows, current[0], prior[0] if prior is not None else None)
    svi = copy(v3)
    svi.current = [v3.current[0], current[1].cube(f,t,strikes,signs)]
    svi.previous = (svi.current if prior is None else [v3.previous[0], prior[1].cube(f,t,strikes,signs)])
    return v3, svi


def svi_surface(rows, current, prior):
    return surfaces(rows, current, prior)[1]


def quality(diags):
    return {"calibrations":len(diags), "flat_selected":sum(bool(x["flat"]) for x in diags),
            "no_start_reported_convergence":sum(x["converged_starts"]==0 for x in diags),
            "multistart_converged":sum(x["converged_starts"] for x in diags),
            "multistart_attempts":sum(x["starts"] for x in diags),
            "constraint_refinement_improved":sum(bool(x["constraint_refinement_improved"]) for x in diags),
            "smallest_checked_density":float(min(x["density_min"] for x in diags)),
            "smallest_wing_margin":float(min(x["wing_margin"] for x in diags)),
            "median_final_training_rmse":float(np.median([x["svi_rmse"] for x in diags])),
            "median_unconstrained_training_rmse":float(np.median([x["unconstrained_rmse"] for x in diags]))}


def score(rows, current, prior, closing, v_policy, s_policy):
    v3, svi = surfaces(rows, current, prior)
    v_cube, s_cube = v3.components(v_policy), svi.components(v_policy)
    common_black = v3.components(replace(v_policy,smile_weight=0.))
    a, b = v3.fit_shifts(common_black, v_policy.shift_fraction, v_policy.volatility_fraction)
    va, vb = v3.fit_shifts(v_cube, v_policy.shift_fraction, v_policy.volatility_fraction)
    test = [q for q in rows if q.test]
    k = np.asarray([r.strike for r in test])
    s = np.asarray([1 if r.side=="C" else -1 for r in test])
    q = rows[0]
    f, t = q.future.official, (q.expiry-q.day).days/365
    mask = v3.test
    vals = {"v3_common":v3.at(v_cube,a,b,mask), "svi_common":svi.at(s_cube,a,b,mask),
            "v3_published":v3.at(v_cube,va,vb,mask), "svi_v3_adjustment":svi.at(s_cube,va,vb,mask),
            "svi_selected":svi.predict(s_policy),
            "v3_raw":v3.current[1][CENTER,CENTER,mask], "svi_raw":svi.current[1][CENTER,CENTER,mask],
            "v3_close":prices(f,t,closing[0],k,s,True)[CENTER,CENTER],
            "svi_close":closing[1].cube(f,t,k,s)[CENTER,CENTER]}
    records = []
    for i, q in enumerate(test):
        row = dict(zip(("day","expiry","strike","side"),q.key()))
        row.update(open=q.option.opening, official=q.option.official,
                   common_f=q.future.opening*(1+.005*a), common_vol_multiplier=1+.125*b,
                   v3_f=q.future.opening*(1+.005*va), v3_vol_multiplier=1+.125*vb)
        row.update((name,float(data[i])) for name,data in vals.items())
        if not all(np.isfinite(v) for v in row.values() if isinstance(v,float)):
            raise ValueError("Nonfinite price")
        records.append(row)
    return records


def check_published(phase, stats):
    older = {"april_june":"confirm","september_november":"repeat"}.get(phase)
    if older is None:
        return
    old = read_json(ROOT/"reference"/"hkex_opening"/(older+"_results.json"))
    for s, metrics in stats["pooled"].items():
        prev = old["all"] if s=="all" else old["by_side"][s]
        if metrics["n"]!=prev["observations"]:
            raise ValueError("Published sample size changed")
        for label, baseline in (("published_v3_adjustment","optimized"),("observed_future","original_v3")):
            if abs(metrics["comparisons"][label]["v3_rmse"]-prev[baseline]["rmse"])>1.e-7:
                raise ValueError("Published V3 RMSE changed")


def execute(args, out, ui):
    engine = build_points(args, ui)
    if args.phase == "develop":
        diag = []
        pins = pinned_data("develop",args.cache,args.offline)
        stream = slices("develop",out,args,engine,ui,diag)
        result = develop(((fold,rows,cur,past) for fold,rows,cur,past,_ in stream),out,
                         surface_factory=svi_surface, standalone_name="raw_svi", design_hash=design_hash())
        result.update(sources=pins, calibration=quality(diag))
        atomic_json(out/"selection.json", result)
        print(json.dumps(result["optimized"],indent=2))
        return
    selection = read_json(REF/"selection.json")
    if selection["protocol_sha256"] != design_hash():
        raise ValueError("Inconsistent SVI protocol")
    v3 = Policy(**read_json(ROOT/"reference"/"hkex_opening"/"selection.json")["optimized"]["policy"])
    svi = Policy(**selection["optimized"]["policy"])
    records, windows = [], []
    for phase in ("april_june","july_august","september_november"):
        folder = out/phase
        folder.mkdir(parents=True, exist_ok=True)
        pins = pinned_data(phase,args.cache,args.offline)
        diag, block = [], []
        for _, rows, cur, past, close in slices(phase,folder,args,engine,ui,diag):
            block.extend(score(rows,cur,past,close,v3,svi))
        dates = [day.isoformat() for day in days_in(PHASES[phase])]
        stats = summarize(block,[dates])
        check_published(phase,stats)
        with (folder/"predictions.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=block[0])
            writer.writeheader()
            writer.writerows(block)
        stats.update(sources=pins, calibration=quality(diag))
        atomic_json(folder/"results.json",stats)
        records.extend(block)
        windows.append(dates)
        print(phase, json.dumps(stats["pooled"]["all"]["comparisons"]["common_adjustment"]), flush=True)
    result = summarize(records,windows)
    result.update(protocol_sha256=design_hash(), published_policy=asdict(v3), svi_policy=asdict(svi))
    atomic_json(out/"combined.json",result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("develop","validate"))
    p.add_argument("--cache",type=Path,default=ROOT/"cache"/"hkex-phs")
    p.add_argument("--out",type=Path)
    p.add_argument("--offline",action="store_true")
    p.add_argument("--workers",type=int,choices=range(1,65),metavar="1..64",default=4)
    p.add_argument("--threads",type=int,choices=range(1,257),metavar="1..256",default=4)
    p.add_argument("--backend",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--arch",type=int,default=86)
    p.add_argument("--nvcc")
    p.add_argument("--progress",choices=("auto","quiet"),default="auto")
    args = p.parse_args()
    out = args.out or ROOT/"runs"/"hkex_svi"/args.phase
    out.mkdir(parents=True,exist_ok=True)
    ui = Monitor(out,args.progress)
    try:
        execute(args,out,ui)
    except BaseException:
        ui.close(False,"SVI study failed")
        raise
    ui.close(True,"SVI study complete")


if __name__=="__main__":
    main()
