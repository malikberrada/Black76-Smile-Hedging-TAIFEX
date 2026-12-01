"""Paired held-out pricing and a causal, one-session futures hedge."""
from collections import defaultdict, deque
from datetime import date
import csv
import math
import statistics
from . import hedge, adaptive_hedge, market

def rmse(xs):
    return math.sqrt(math.fsum(x*x for x in xs)/len(xs)) if xs else None

def price_metrics(rows):
    out={"n":len(rows)}
    if not rows: return out
    for name in ("black","no_jump","model"):
        err=[r[name]-r["mid"] for r in rows]
        out[name]={"rmse":rmse(err),"mae":statistics.mean(map(abs,err)),
                   "inside":sum(r["bid"]<=r[name]<=r["ask"] for r in rows)}
    if out["black"]["rmse"]:
        out["rmse_reduction_pct"]=100*(1-out["model"]["rmse"]/out["black"]["rmse"])
    return out

def key_period(day,windows):
    for a,b in windows:
        if a<=day.isoformat()<=b: return a+"__"+b
    raise ValueError(f"Séance sans période : {day}")

def load_predictions(path):
    with path.open(newline="",encoding="utf-8") as fp:
        by_day=defaultdict(list)
        for row in csv.DictReader(fp):
            r={k:float(v) for k,v in row.items() if k not in ("day","expiry","side")}
            r.update(day=date.fromisoformat(row["day"]),expiry=date.fromisoformat(row["expiry"]),side=row["side"])
            by_day[r["day"]].append(r)
    return by_day

HEDGES=("black","black_empirical","model_partial","model_jump","model_empirical","optimized_v2","optimized")
def hedge_metrics(rows):
    out={"n":len(rows),"intervals":len({r["day"] for r in rows}),"after_warmup":sum(r["warm"] for r in rows)}
    if rows:
        out["rmse"]={k:rmse([r[k] for r in rows]) for k in HEDGES}
        out["bias"]={k:statistics.mean(r[k] for r in rows) for k in HEDGES}
        for base in ("black","model_jump","optimized_v2"):
            if out["rmse"][base]>0:
                out["gain_pct_vs_"+base]=100*(1-out["rmse"]["optimized"]/out["rmse"][base])
        # Cluster sensitivity: remove all contracts exposed to one origin-day move.
        by_day=defaultdict(list)
        for row in rows: by_day[row["day"]].append(row)
        if len(by_day)>1:
            total_b=math.fsum(r["black"]**2 for r in rows)
            total_h=math.fsum(r["optimized"]**2 for r in rows)
            leave_one=[]
            for sample in by_day.values():
                b=total_b-math.fsum(r["black"]**2 for r in sample)
                h=total_h-math.fsum(r["optimized"]**2 for r in sample)
                if b>0: leave_one.append(100*(1-math.sqrt(max(0.,h)/b)))
            if leave_one: out["leave_one_origin_out_gain_pct_range"]=[min(leave_one),max(leave_one)]
    return out

def estimate_beta(history):
    # Cross-sectional sums from past TRAINING contracts only. A completed
    # interval enters history after the hedge formed at its left endpoint.
    if len(history)<4: return 0.,0.,False
    sums=[math.fsum(v[i] for v in history) for i in range(4)]
    def slope(num,den):
        return max(-5.,min(5.,num/den)) if den>1e-12 else 0.
    return slope(*sums[:2]),slope(*sums[2:]),True

def evaluate(run,books,futures,sessions,counts,windows,rate,ui,profile,legacy_profile):
    by_day=load_predictions(run/"predictions.csv")
    hedge.attach_factors(by_day,run/"hedge_factors.csv")
    previous=hedge.decisions(by_day,books,futures,sessions,windows,rate,legacy_profile,ui)
    current=(adaptive_hedge.decisions(by_day,books,futures,sessions,windows,rate,profile,ui)
             if profile["version"]==3 else None)
    positions=previous if current is None else current
    hedge.write_decisions(run/"hedge_positions.csv",previous,by_day,current)
    held=[r for rows in by_day.values() for r in rows if r["split"]]
    price_groups=defaultdict(list)
    for r in held: price_groups[r["day"],r["expiry"]].append(r)
    by_period={key_period(d,windows) for d in sessions}
    periods=sorted(by_period)
    pricing={"all":price_metrics(held),"by_period":{p:price_metrics([r for r in held if key_period(r["day"],windows)==p]) for p in periods}}
    wing=[r for r in held if r["side"]=="P" and r["strike"]/r["forward"]<=.985 and (r["expiry"]-r["day"]).days<=7]
    pricing["puts_le_7d_k_over_f_le_0985"]=price_metrics(wing)
    pricing["unique_contracts"]=len({(r["expiry"],r["strike"],r["side"]) for r in held})
    wins=0
    with (run/"pricing_by_expiry.csv").open("w",newline="",encoding="utf-8") as fp:
        w=csv.writer(fp);w.writerow(["day","expiry","n_test","black_rmse","model_rmse","black_inside","model_inside","no_jump_rmse"])
        for key,rows in sorted(price_groups.items()):
            stats=price_metrics(rows);b,m=stats["black"],stats["model"]
            wins+=m["rmse"]<b["rmse"]
            w.writerow([*key,len(rows),b["rmse"],m["rmse"],b["inside"],m["inside"],stats["no_jump"]["rmse"]])
    pricing["evaluated_slices"]=len(price_groups)
    pricing["slices_with_lower_model_rmse"]=wins
    result=[];history=deque(maxlen=10); prior_period=None
    for i,(day,nxt) in enumerate(zip(sessions,sessions[1:])):
        ui.update("Couverture sur futures TX",i,len(sessions)-1,"intervalles",str(day))
        per=key_period(day,windows)
        if prior_period!=per: history.clear()
        prior_period=per
        if per!=key_period(nxt,windows) or (nxt-day).days>7:
            history.clear()
            continue
        beta0,beta1,warm=estimate_beta(history)
        sums=[0.,0.,0.,0.];ntrain=0
        funding=math.exp(rate*(nxt-day).days/365)
        for r in by_day.get(day,[]):
            exp=r["expiry"];series=day,exp;end=nxt,exp
            if series not in futures or end not in futures: continue
            k=int(r["strike"]);quote=books.get(end,{}).get((k,r["side"]))
            if not quote: continue
            fut=futures[series];df=futures[end]-fut
            dv=sum(quote)/2-r["mid"]*funding
            t=(exp-day).days/365
            sd=r["black_vol"]*math.sqrt(t)
            d1=math.log(r["forward"]/k)/sd+.5*sd
            v0=math.exp(-rate*t)*r["forward"]*math.exp(-.5*d1*d1)*math.sqrt(t/(2*math.pi))
            x0=v0/fut*df;x1=r["vega"]/fut*df
            e0=dv-r["black_delta"]*df;e1=dv-r["jump_hedge"]*df
            if r["split"]:
                ratio=positions[hedge.key(r)][0]
                result.append(dict(day=day,next_day=nxt,expiry=exp,strike=k,side=r["side"],period=per,
                    future=fut,next_future=futures[end],option_mid=r["mid"],next_mid=sum(quote)/2,
                    beta_black=beta0,beta_model=beta1,warm=warm,black=e0,black_empirical=e0-beta0*x0,
                    model_partial=dv-r["model_delta"]*df,model_jump=e1,model_empirical=e1-beta1*x1,
                    optimized_v2=dv-previous[hedge.key(r)][0]*df,optimized=dv-ratio*df,optimized_ratio=ratio))
            else:
                sums[0]+=x0*e0;sums[1]+=x0*x0;sums[2]+=x1*e1;sums[3]+=x1*x1;ntrain+=1
        if ntrain: history.append(sums)
    ui.update("Couverture sur futures TX",len(sessions)-1,len(sessions)-1,"intervalles",f"{len(result)} observations",True)
    fields="day next_day expiry strike side period future next_future option_mid next_mid beta_black beta_model warm".split()+list(HEDGES)+["optimized_ratio"]
    with (run/"hedges.csv").open("w",newline="",encoding="utf-8") as fp:
        w=csv.DictWriter(fp,fieldnames=fields);w.writeheader();w.writerows(result)
    day_rows=defaultdict(list)
    for row in result: day_rows[row["day"]].append(row)
    with (run/"hedging_by_day.csv").open("w",newline="",encoding="utf-8") as fp:
        w=csv.writer(fp)
        w.writerow(["day","next_day","n","black_rmse","previous_jump_rmse","v2_rmse","optimized_rmse"])
        for day, sample in sorted(day_rows.items()):
            w.writerow([day,sample[0]["next_day"],len(sample),
                        *(rmse([r[k] for r in sample]) for k in ("black","model_jump","optimized_v2","optimized"))])
    hedges={"all":hedge_metrics(result),"after_warmup":hedge_metrics([r for r in result if r["warm"]]),
            "by_period":{p:hedge_metrics([r for r in result if r["period"]==p]) for p in periods}}
    valid=[s for s in hedges["by_period"].values() if s["n"]]
    hedges["periods_evaluated"]=len(valid)
    hedges["periods_won_vs_black"]=sum(s["rmse"]["optimized"]<s["rmse"]["black"] for s in valid)
    hedges["periods_won_vs_previous"]=sum(s["rmse"]["optimized"]<s["rmse"]["model_jump"] for s in valid)
    hedges["periods_won_vs_v2"]=sum(s["rmse"]["optimized"]<s["rmse"]["optimized_v2"] for s in valid)
    hedges["by_sample"]={}
    for name,sample_windows in [("reference",market.WINDOWS),
                                ("previous_controls",hedge.month_windows(hedge.CONTROL_MONTHS)),
                                ("reserved_v3",hedge.month_windows(adaptive_hedge.RESERVED_MONTHS))]:
        keys=[a+"__"+b for a,b in sample_windows if a+"__"+b in hedges["by_period"]]
        if keys:
            stats=[hedges["by_period"][k] for k in keys if hedges["by_period"][k]["n"]]
            hedges["by_sample"][name]={
                "windows":keys,"evaluated":len(stats),
                "won_vs_black":sum(a["rmse"]["optimized"]<a["rmse"]["black"] for a in stats),
                "observations":sum(a["n"] for a in stats)}
    hedges["policy_version"]=profile["version"]
    hedges["training_cutoff"]=profile["training_cutoff"]
    hedges["asof_positions"]=len(positions)
    hedges["pre_cutoff_black_positions"]=sum(pos[-1]=="black_before_cutoff" for pos in positions.values())
    return {"counts":counts,"flat_rate":rate,"windows":windows,"pricing":pricing,"hedging":hedges}
