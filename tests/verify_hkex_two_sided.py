"""Replay the new price corrections with scalar Black prices and a separate QP solver."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from run import ROOT
from scripts.audit import black
from scripts.hkex_data import bucket, cohort, previous_session
from scripts.hkex_opening_data import grouping
from scripts.hkex_smile_mixture import OpeningSlice, Settings
from scripts.hkex_svi_data import PHASES, pinned_data
from scripts.hkex_two_sided import HISTORICAL, MODELS, REF, dates_for
from scripts.svi import Slice
from tests.verify_hkex_opening import read_csv


def scalar_bank(fit, width):
    """Undiscounted state prices in the 17 fixed-mean laws, plus the common Black share."""
    moves = (.35,1.,2.,4.)
    total = np.zeros((len(fit.k),17))
    for move, parallel, weight in fit.nodes:
        mean = fit.f*move
        for sigma, fraction in zip(fit.sd,(.75,.25)):
            sd = sigma*parallel
            down = [mean*math.exp(-n*sd) for n in moves]
            up = [mean*math.exp(n*sd) for n in moves]
            for i,(k,sg) in enumerate(zip(fit.k,fit.sign)):
                lo = [black(m,k,width*sd,sg) for m in down]
                hi = [black(m,k,width*sd,sg) for m in up]
                prices = [black(mean,k,width*sd,sg)]
                for low,p0 in zip(down,lo):
                    for high,p1 in zip(up,hi):
                        prices.append(((high-mean)*p0+(mean-low)*p1)/(high-low))
                total[i] += weight*fraction*np.array(prices)
    return .5*(total + fit.black[:,None])


def independent_fit(fit, bank, anchor, rule):
    base = fit.base[anchor]
    if rule.fraction == 0:
        return base
    x = (bank - base[:,None]) / fit.unit
    ids = np.flatnonzero(fit.training)
    s = fit.sign[ids]
    w = np.where(s*(fit.effective_future-fit.k[ids])>0,rule.itm_weight,1.)
    for side in (1,-1):
        mask = s==side
        w[mask] = w[mask]/(2*w[mask].sum())
    a = x[ids]
    y = (fit.targets-base[ids])/fit.unit
    def objective(z):
        e = a@z-y
        return .5*(w@(e*e) + rule.ridge*(z@z)), a.T@(w*e) + rule.ridge*z
    n = a.shape[1]
    constraints = {"type":"ineq","fun":lambda z:1.-np.sum(z),"jac":lambda z:-np.ones(n)}
    result = minimize(objective,np.zeros(n),method="SLSQP",jac=True,bounds=[(0.,1.)]*n,
                      constraints=constraints,options={"maxiter":250,"ftol":1e-13})
    z = result.x
    if max(0., -z.min(), z.sum()-1.)>1e-8:
        raise ValueError("Infeasible independent mixture")
    return base + rule.fraction*fit.unit*(x@z)


def read_laws(work):
    native = {}
    for tag in ("open","prior"):
        for r in read_csv(work/f"fold0_{tag}.csv"):
            if r["price"] or r["split"] != "1":
                raise ValueError("Unexpected training target in a held-out price export")
            native[tag,r["day"],r["expiry"]] = tuple(float(r[p]) for p in ("black_vol","base_vol","stress_vol","jump","hazard"))
    out = {}
    for r in read_csv(work/"fold0_svi.csv"):
        key = r["source"],r["day"],r["expiry"]
        curve = Slice(*(float(r[k]) for k in ("a","b","rho","m","width","years")))
        out[key] = native[key],curve
    return out


def key(r):
    return r["day"],r["expiry"],int(r["strike"]),r["side"]


def verify(cache, run, settings):
    policies = [Settings(**settings["selection"][a]["settings"]) for a in ("v3","svi")]
    checks = {}
    for period in ("march",*HISTORICAL):
        underlying = "develop" if period=="march" else period
        sessions = dates_for(period)
        pinned_data(underlying,cache,True,sessions=sessions)
        work = run/period
        groups = grouping(cohort(PHASES[underlying],cache,0,sessions=sessions)[0])
        laws = read_laws(work)
        ledger = read_csv(work/"predictions.csv")
        issued = {key(r):r for r in ledger}
        observed = {r.key() for rows in groups.values() for r in rows if r.test}
        if issued.keys()!=observed or len(ledger)!=len(issued):
            raise ValueError("Different reserved contracts")
        maximum = dict.fromkeys(MODELS,0.)
        max_reference = 0.
        for (d,ex),rows in groups.items():
            current = laws["open",d.isoformat(),ex.isoformat()]
            prior = laws.get(("prior",previous_session(d).isoformat(),ex.isoformat()))
            fit = OpeningSlice(rows,current,prior)
            banks = {width:scalar_bank(fit,width) for width in {p.width for p in policies if p.fraction}}
            v,s = policies
            vals = [fit.base["v3"],fit.base["svi"],independent_fit(fit,banks.get(v.width),"v3",v),
                    independent_fit(fit,banks.get(s.width),"svi",s), independent_fit(fit,banks.get(v.width),"svi",v)]
            for i,r in enumerate(rows):
                if r.test != (bucket(ex.isoformat()[:7],r.strike)==0):
                    raise ValueError("Changed calibration/holdout split")
                if not r.test:
                    continue
                got = issued[r.key()]
                if int(got["open"]) != r.option.opening:
                    raise ValueError("First trade differs from the exchange report")
                max_reference = max(max_reference,abs(fit.effective_future-float(got["effective_future"])))
                for name,prices in zip(MODELS,vals):
                    maximum[name] = max(maximum[name],abs(prices[i]-float(got[name])))
        if max(maximum.values())>.001 or max_reference>1e-8:
            raise ValueError(f"Price verification failed in {period}: {maximum}")
        stats = json.loads((work/"results.json").read_text())
        max_loss = 0.
        for side in ("all","C","P"):
            part = [r for r in ledger if side=="all" or r["side"]==side]
            for name in MODELS:
                errors = [float(r[name])-int(r["open"]) for r in part]
                rmse = math.sqrt(math.fsum(e*e for e in errors)/len(errors))
                mae = math.fsum(abs(e) for e in errors)/len(errors)
                check = stats["pooled"][side]["models"][name]
                max_loss = max(max_loss,abs(check["rmse"]-rmse),abs(check["mae"]-mae))
        if max_loss>1e-9:
            raise ValueError("Replayed loss differs from published metrics")
        checks[period] = {"observations":len(ledger),"slices":len(groups),"max_abs_price_difference":maximum,
                          "max_abs_forward_difference":max_reference,"max_abs_metric_difference":max_loss}
    return checks


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/"cache"/"hkex-phs")
    p.add_argument("--run",type=Path,default=ROOT/"runs"/"hkex_two_sided"/"evaluate")
    p.add_argument("--settings",type=Path,default=REF/"selection.json")
    args = p.parse_args()
    out = verify(args.cache,args.run,json.loads(args.settings.read_text()))
    (args.run/"verification.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))
