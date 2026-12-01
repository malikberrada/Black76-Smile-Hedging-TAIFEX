"""Independent stdlib replay of V3 positions and realized errors from a completed run."""
from collections import defaultdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import json
import math
from scripts import market, audit
from scripts.progress import Monitor

def coefficients(row,rate,quadrature):
    f,k,t = row["forward"],row["strike"],(row["expiry"]-row["day"]).days/365
    disc=math.exp(-rate*t);sign=1 if row["side"]=="C" else -1
    lo,hi=0.,5.
    while hi<40 and disc*audit.black(f,k,hi,sign)<row["model"]:hi*=2
    for _ in range(47):
        mid=(hi+lo)/2
        if disc*audit.black(f,k,mid,sign)<row["model"]:lo=mid
        else:hi=mid
    sd=(hi+lo)/2
    z=math.log(f/k)/sd+sd/2
    iv=disc*sign*.5*math.erfc(-sign*z/math.sqrt(2))
    v=disc*math.exp(-z*z/2)/math.sqrt(2*math.pi)
    lam,jump=row["hazard"],row["jump"]
    h=min(t,1/252)
    branches=[(t,False,math.exp(-lam*t))]
    if lam>0:
        for a,b in [(0.,h),(h,t)]:
            if a==b:continue
            for u,w in quadrature:
                s=a+(b-a)*u
                branches.append((s,True,(b-a)*w*lam*math.exp(-lam*s)))
    cov,var=[],[]
    for s,hit,weight in branches:
        sh=min(h,s)
        vh=row["base_vol"]**2*sh+row["stress_vol"]**2*(h-sh)
        vt=row["base_vol"]**2*s+row["stress_vol"]**2*(t-s)
        mh=math.exp(-lam*jump*sh)*(1+jump*int(hit and s<=h))
        mt=math.exp(-lam*jump*s)*(1+jump*int(hit))
        g=audit.black(mt,k/f,math.sqrt(vt),sign)
        tilted=audit.black(mt*math.exp(vh),k/f,math.sqrt(vt),sign)
        cov.append(weight*(mh*tilted-g))
        var.append(weight*((mh-1)**2+mh*mh*math.expm1(vh)))
    q=math.exp(-rate*(t-h))*math.fsum(cov)/math.fsum(var)
    return iv,v,v*max(-3.,min(3.,z)),q

def replay(run,quotes,ui):
    summary=json.loads((run/"summary.json").read_bytes())
    profile=json.loads((run/"hedge_profile.json").read_bytes())
    if profile["version"]!=3:raise ValueError("Le rejeu indépendant attend un calcul V3.")
    manifest=json.loads((run/"sources.json").read_bytes())
    rate=summary["flat_rate"]
    with TemporaryDirectory() as td:
        books,tx,days,_=market.prepare(quotes,manifest,Path(td),rate,ui)
    observations=defaultdict(dict)
    with (run/"predictions.csv").open(newline="",encoding="utf-8") as fp:
        for vals in csv.DictReader(fp):
            d,e=map(date.fromisoformat,[vals["day"],vals["expiry"]])
            if (d,e) not in tx:continue
            row={k:float(v) for k,v in vals.items() if k not in ("day","expiry","side")}
            row.update(day=d,expiry=e,side=vals["side"])
            observations[d][e,int(row["strike"]),row["side"]]=row
    quadrature=audit.gauss_unit(12);dates={d:i for i,d in enumerate(days)}
    all_positions={};errors={};cut=date.fromisoformat(profile["training_cutoff"])
    b=profile["coefficients"];strength=20*profile["daily_information"]
    # Store dated observations. Recompute the decay weights from their actual ages at each close.
    for first,last in summary["windows"]:
        history=defaultdict(list);mom=defaultdict(list);prev=None
        for d in (d for d in days if first<=d.isoformat()<=last):
            ui.update("Rejeu indépendant des positions",dates[d],len(days),"séances",str(d))
            if prev is None or (d-prev).days>7:
                history.clear();mom.clear()
            else:
                dt=(d-prev).days/365;by_exp=defaultdict(list);prev_vol={}
                for (e,k,side),old in observations[prev].items():
                    if (d,e) not in tx:continue
                    prev_vol[e]=old["black_vol"]
                    mark=books.get((d,e),{}).get((k,side))
                    if mark is None:continue
                    x=tx[d,e]-tx[prev,e];y=sum(mark)/2-math.exp(rate*dt)*old["mid"]
                    ratio,pre,g,q=all_positions[prev,e,k,side]
                    if old["split"]:
                        errors[prev,e,k,side]=y-x*ratio
                    elif prev>cut:
                        a=g*(q-pre)*x/tx[prev,e]
                        by_exp[e].append((a*a,a*(y-pre*x)/tx[prev,e]))
                for e,sig in prev_vol.items():
                    z=math.log(tx[d,e]/tx[prev,e])/(sig*math.sqrt(dt))
                    mom[e].append((dates[d],max(-4.,min(4.,z))))
                for e,vals in by_exp.items():
                    history[e].append((dates[d],sum(a for a,_ in vals)/len(vals),sum(v for _,v in vals)/len(vals)))
            for (e,k,side),row in observations[d].items():
                iv,v,shape,q=coefficients(row,rate,quadrature)
                trend_terms=[(2**(-(dates[d]-t)/5),r) for t,r in mom[e]]
                trend=sum(w*r for w,r in trend_terms)/(1+sum(w for w,_ in trend_terms))
                g=max(0.,min(1.,(row["black_vol"]-.2)/.2))
                fs=[v,v*math.log(row["black_vol"]/.25),shape,v*max(-2.,min(2.,trend)),g*(q-iv)]
                pre=iv+sum(a*x for a,x in zip(b,fs))
                st=[(2**(-(dates[d]-t)/10),a,c) for t,a,c in history[e]]
                weight=max(0.,min(1.,sum(w*c for w,_,c in st)/(strength+sum(w*a for w,a,_ in st))))
                ratio=pre+weight*g*(q-pre) if d>cut else row["black_delta"]
                all_positions[d,e,k,side]=ratio,pre,g,q
            prev=d
    def read(path,column):
        with path.open(newline="",encoding="utf-8") as stream:
            return {(date.fromisoformat(r["day"]),date.fromisoformat(r["expiry"]),int(r["strike"]),r["side"]):float(r[column])
                    for r in csv.DictReader(stream)}
    reported=read(run/"hedge_positions.csv","ratio");loss=read(run/"hedges.csv","optimized")
    if all_positions.keys()!=reported.keys() or errors.keys()!=loss.keys():
        raise ValueError("Les contrats du rejeu indépendant diffèrent.")
    diff=max((abs(reported[k]-v[0]) for k,v in all_positions.items()),default=0.)
    pnl=max((abs(loss[k]-v) for k,v in errors.items()),default=0.)
    if diff>3e-8 or pnl>1e-4: raise ValueError(f"Écart du rejeu {diff:.4g}, {pnl:.4g}")
    ui.update("Rejeu indépendant des positions",len(days),len(days),"séances","terminé",True)
    return {"matched_entry_positions":len(reported),"matched_scored_positions":len(errors),
            "max_ratio_difference":diff,"max_realized_error_difference_points":pnl}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--quotes",type=Path,required=True)
    parser.add_argument("--progress",choices=["auto","quiet","plain"],default="auto")
    opts=parser.parse_args();ui=Monitor(None,opts.progress)
    try:res=replay(opts.run,opts.quotes,ui)
    except BaseException as exc:ui.close(False,str(exc));raise
    ui.close(True,"Rejeu terminé")
    print(json.dumps(res,indent=2))
