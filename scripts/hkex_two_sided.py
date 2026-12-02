"""Train or evaluate a V3 extension against the frozen PHS opening SVI."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from run import ROOT
from .hkex_data import cohort, days_in, previous_session
from .hkex_opening_data import fitted, grouping, prior_panel
from .hkex_phs import build_points
from .hkex_smile_mixture import GRID, OpeningSlice, Settings
from .hkex_svi_data import PHASES, calibration_jobs, pinned_data
from .hkex_svi_stats import bootstrap
from .progress import Monitor, atomic_json
from .svi import fit_slice

REF = ROOT/"reference"/"hkex_two_sided"
PROTOCOL = ROOT/"research"/"hkex_two_sided_protocol.md"
HISTORICAL = ("april_june","july_august","september_november")
MODELS = ("old_v3","svi","new_v3","tuned_svi","matched_svi")
COMPARISONS = {"fixed_svi":("open","new_v3","svi"), "old_v3":("open","new_v3","old_v3"),
               "tuned_svi":("open","new_v3","tuned_svi"), "matched_svi":("open","new_v3","matched_svi")}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def frozen_design():
    return {p.name:digest(p.read_text(encoding="utf8")) for p in
            (PROTOCOL, Path(__file__), Path(__file__).with_name("hkex_smile_mixture.py"))}


def dates_for(period):
    if period in ("train","march"):
        days = list(days_in(PHASES["develop"]))
        return [d for d in days if (d.month <= 2 if period == "train" else d.month == 3)]
    return list(days_in(PHASES[period]))


def inputs(args, period, fold, work, engine, ui, pool):
    underlying = "develop" if period in ("train","march") else period
    dates = dates_for(period)
    panel,_ = cohort(PHASES[underlying],args.cache,fold,sessions=dates)
    current = grouping(panel)
    prior = prior_panel(current,args.cache,fold)
    groups = {"open":current,"prior":grouping(prior)}
    native, jobs = {}, []
    for tag,rows,track in (("open",panel,"opening"),("prior",prior,"official")):
        native[tag] = fitted(rows,track,work,f"fold{fold}_{tag}",engine,args,ui)
        jobs.extend(calibration_jobs(tag,groups[tag],native[tag],track))
    svi = {}
    with (work/f"fold{fold}_svi.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("source","day","expiry","a","b","rho","m","width","years"))
        for key,curve,_ in pool.map(fit_slice,jobs,chunksize=2):
            svi[key] = curve
            writer.writerow((*key,curve.a,curve.b,curve.rho,curve.m,curve.width,curve.years))
    def laws(tag, pair):
        return native[tag][pair], svi[tag,*pair]
    for (d, ex), rows in current.items():
        now = d.isoformat(), ex.isoformat()
        prev = previous_session(d).isoformat(), ex.isoformat()
        yield rows, laws("open",now), (laws("prior",prev) if prev in native["prior"] else None)


def selection_slice(item):
    rows,current,prior = item
    fit = OpeningSlice(rows,current,prior)
    obs = [r for r in rows if r.test]
    target = np.array([r.option.opening for r in obs])
    signs = fit.sign[fit.test]
    sums = []
    for anchor in ("v3","svi"):
        errors = (fit.prices(anchor,GRID)[:,fit.test]-target)**2
        sums.append([errors[:,signs==sign].sum(axis=1) for sign in (1,-1)])
    return (rows[0].day.isoformat()[:7], [r.key() for r in obs], np.array(sums),
            [int(np.sum(signs==sign)) for sign in (1,-1)])


def train(args, engine, ui, pool):
    scores = np.zeros((2,2,len(GRID)))
    counts = np.zeros(2,dtype=int)
    per_month = {}
    per_fold = {}
    seen = set()
    pins = pinned_data("develop",args.cache,args.offline,sessions=dates_for("train"))
    work = args.out/"train_fits"
    work.mkdir(exist_ok=True)
    for fold in (1,2,3,4):
        jobs = list(inputs(args,"train",fold,work,engine,ui,pool))
        folds = np.zeros_like(scores)
        for month,keys,loss,n in pool.map(selection_slice,jobs,chunksize=2):
            if len(keys)!=len(set(keys)) or seen.intersection(keys):
                raise ValueError("Repeated development observation")
            seen.update(keys)
            counts += n
            folds += loss
            per_month.setdefault(month,np.zeros_like(scores))[:] += loss
        scores += folds
        per_fold[str(fold)] = folds
        print(f"Development fold {fold} complete",flush=True)

    def gains(sse):
        # Denominator is the original SVI, separately for calls and puts.
        return 100*(1-np.sqrt(sse/sse[1,:,0][None,:,None]))
    ratios = gains(scores)
    selected = {}
    for a,kind in enumerate(("v3","svi")):
        ix = min(range(len(GRID)),key=lambda i: (-ratios[a,:,i].min(),-ratios[a,:,i].mean(),
                                                GRID[i].fraction,i))
        selected[kind] = {"settings":asdict(GRID[ix]),"rmse_C_P":np.sqrt(scores[a,:,ix]/counts).tolist(),
                          "gain_vs_fixed_svi_pct_C_P":ratios[a,:,ix].tolist(),
                          "gain_by_month_C_P":{k:gains(v)[a,:,ix].tolist() for k,v in per_month.items()},
                          "gain_by_fold_C_P":{k:gains(v)[a,:,ix].tolist() for k,v in per_fold.items()}}
    result = {"training_range":["2026-01-01","2026-02-28"], "frozen_design":frozen_design(), "sources":pins,
              "observations_C_P":counts.tolist(), "settings_per_model":len(GRID),
              "old_v3_rmse_C_P":np.sqrt(scores[0,:,0]/counts).tolist(),
              "fixed_svi_rmse_C_P":np.sqrt(scores[1,:,0]/counts).tolist(),"selection":selected}
    with (args.out/"grid.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["base",*asdict(GRID[0]),"call_rmse","put_rmse","call_gain_pct","put_gain_pct"])
        for a, name in enumerate(("v3","svi")):
            for i,rule in enumerate(GRID):
                w.writerow([name,*asdict(rule).values(),*np.sqrt(scores[a,:,i]/counts),*ratios[a,:,i]])
    atomic_json(args.out/"selection.json",result)
    print(json.dumps(result,indent=2),flush=True)


def evaluate_slice(item):
    (rows,current,prior), p, q = item
    fit = OpeningSlice(rows,current,prior)
    new = fit.prices("v3",[p])[0]
    svi_tuned, svi_matched = fit.prices("svi",[q,p])
    pred = [fit.base["v3"],fit.base["svi"],new,svi_tuned,svi_matched]
    results = []
    for i, r in enumerate(rows):
        if r.test:
            row = dict(zip(("day","expiry","strike","side"),r.key()))
            row.update(open=r.option.opening,effective_future=fit.effective_future,
                       vol_multiplier=fit.vol_multiplier)
            row.update((label,float(data[i])) for label,data in zip(MODELS,pred))
            results.append(row)
    return results


def measures(rows):
    out = {}
    for key, side in (("all",None),("C","C"),("P","P")):
        part = rows if side is None else [r for r in rows if r["side"]==side]
        metrics = {}
        for model in MODELS:
            errors = np.array([r[model]-r["open"] for r in part])
            metrics[model] = {"rmse":float(np.sqrt(np.mean(errors**2))),"mae":float(np.mean(np.abs(errors)))}
        out[key] = {"n":len(part),"sessions":len({r["day"] for r in part}),"models":metrics,
                    "gain_pct":{tag:100*(1-metrics[a]["rmse"]/metrics[b]["rmse"])
                                for tag,(_,a,b) in COMPARISONS.items()}}
    return out


def key_digest(rows):
    ordered = sorted((r["day"],r["expiry"],int(r["strike"]),r["side"],int(r["open"])) for r in rows)
    if len(ordered) != len(set(row[:4] for row in ordered)):
        raise ValueError("Duplicate scored option")
    return digest("".join(f"{d},{ex},{k},{s},{price}\n" for d,ex,k,s,price in ordered))


def summarize(rows, windows):
    return {"keys_and_targets_sha256":key_digest(rows), "pooled":measures(rows),
            "by_month":{m:measures([r for r in rows if r["day"][:7]==m]) for m in sorted({r["day"][:7] for r in rows})},
            "ci95_pct":bootstrap(rows,windows,COMPARISONS)}


def check_original(result):
    old = json.loads((REF/"historical_reference.json").read_text())
    if result["keys_and_targets_sha256"]!=old["keys_and_targets_sha256"]:
        raise ValueError("Historical option keys or first trades differ from the previous comparison")
    for side,m in result["pooled"].items():
        for model in ("old_v3","svi"):
            if abs(m["models"][model]["rmse"]-old["rmse"][side][model])>1.e-7:
                raise ValueError("Historical baseline changed")


def evaluate(args, engine, ui, pool):
    lock = json.loads(args.settings.read_text())
    if lock["frozen_design"] != frozen_design():
        raise ValueError("The selected settings do not match this model and design")
    policies = [Settings(**lock["selection"][anchor]["settings"]) for anchor in ("v3","svi")]
    historical,windows = [], []
    for period in ("march",*HISTORICAL):
        work = args.out/period
        work.mkdir(exist_ok=True)
        pins = pinned_data("develop" if period=="march" else period,args.cache,args.offline,sessions=dates_for(period))
        jobs = [(panel,*policies) for panel in inputs(args,period,0,work,engine,ui,pool)]
        rows = [r for batch in pool.map(evaluate_slice,jobs,chunksize=2) for r in batch]
        dates = [d.isoformat() for d in dates_for(period)]
        stats = summarize(rows,[dates])
        stats["sources"] = pins
        with (work/"predictions.csv").open("w",newline="") as f:
            w = csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        atomic_json(work/"results.json",stats)
        if period in HISTORICAL:
            historical.extend(rows)
            windows.append(dates)
        print(period, {s:round(v["gain_pct"]["fixed_svi"],3) for s,v in stats["pooled"].items()},flush=True)
    result = summarize(historical,windows)
    check_original(result)
    result["source_windows"] = list(HISTORICAL)
    atomic_json(args.out/"april_november.json",result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","evaluate"))
    p.add_argument("--cache",type=Path,default=ROOT/"cache"/"hkex-phs")
    p.add_argument("--out",type=Path)
    p.add_argument("--settings",type=Path,default=REF/"selection.json")
    p.add_argument("--offline",action="store_true")
    p.add_argument("--workers",type=int,choices=range(1,65),metavar="1..64",default=4)
    p.add_argument("--threads",type=int,choices=range(1,257),metavar="1..256",default=4)
    p.add_argument("--backend",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--arch",type=int,default=86)
    p.add_argument("--nvcc")
    p.add_argument("--progress",choices=("auto","quiet"),default="quiet")
    args = p.parse_args()
    args.out = args.out or ROOT/"runs"/"hkex_two_sided"/args.stage
    args.out.mkdir(parents=True,exist_ok=True)
    ui = Monitor(args.out,args.progress)
    try:
        engine = build_points(args,ui)
        with ProcessPoolExecutor(args.workers) as pool:
            (train if args.stage=="train" else evaluate)(args,engine,ui,pool)
    except BaseException:
        ui.close(False,"PHS two-sided study failed")
        raise
    ui.close(True,"PHS two-sided study completed")


if __name__=="__main__":
    main()
