"""Preserve the frequency of up calls while choosing which sessions receive them."""
from itertools import product

import numpy as np

from scripts import tx_direction_sessions as sessions


# Penalty is measured in forecast-score units per excess up call. The limit applies to all issued dates.
LIMITS = (1, 3, 6)
PENALTIES = (.04, .12)
OFFSETS = (-.08, 0., .08)
ANCHORS = ("single", "context", "both")


def target_share(controls, name):
    if name == "single":
        return controls["black_accuracy"].astype(float)
    if name == "context":
        return controls["black_context"].astype(float)
    if name == "both":
        return .5*(controls["black_accuracy"].astype(float)+controls["black_context"])
    raise ValueError(f"Unknown up-call frequency reference {name}")


def track(scores, targets, cutoff, penalty, limit):
    """All state updates use current forecasts and can be performed before the next close."""
    if len(scores) != len(targets) or penalty < 0 or limit < 1:
        raise ValueError("Invalid TX frequency tracker inputs")
    out = np.empty(len(scores),dtype=bool)
    excess = 0.
    for i,(s,expected) in enumerate(zip(scores,targets,strict=True)):
        up = s >= cutoff + penalty*excess
        if excess + 1 - expected > limit:
            up = False
        elif excess - expected < -limit:
            up = True
        out[i] = up
        excess += float(up)-expected
    return out


def fit(previous,rows,labels,matrix):
    if any(row["date"]>sessions.END for row in rows) or any(row["next_date"]>sessions.END for row in labels.values()):
        raise ValueError("Frequency calibration must finish before the subsequent TX window")
    blocks=sessions.validation(rows,labels,matrix,full_sessions=True)
    output={}
    for signal, model in previous["models"].items():
        ids = [sessions.SPECS.index((c["rules"][0]["group"],c["rules"][0]["curved"])) for c in model["components"]]
        output[signal]={}
        for anchor in ANCHORS:
            setting = model["thresholds"]["single" if anchor=="single" else "both"]
            prepared = []
            for y, controls, ranks, valid in blocks:
                z = sessions.gated_score(ranks[signal][:,ids].mean(axis=1),controls,setting["single_weight"],setting["context_weight"])
                prepared.append((y,valid,z,target_share(controls,anchor),controls))
            names = ("black_accuracy",) if anchor=="single" else ("black_context",) if anchor=="context" else ("black_accuracy","black_context")
            def result(parts,pars):
                gains=np.zeros((len(names),2))
                sizes=np.zeros(2)
                for y,valid,z,expected,controls in parts:
                    call=track(z,expected,*pars)
                    up,down=valid & y, valid & ~y
                    sizes += [up.sum(),down.sum()]
                    for i,name in enumerate(names):
                        baseline=controls[name]
                        gains[i] += [(call[up].sum()-baseline[up].sum()),((~call[down]).sum()-(~baseline[down]).sum())]
                return gains.min(axis=0)/sizes
            best=None
            for limit,penalty,offset in product(LIMITS,PENALTIES,OFFSETS):
                pars=(setting["quantile"]+offset,penalty,limit)
                gain=.5*(result(prepared,pars)+result(prepared[-4:],pars))
                order=(min(gain),sum(gain),-limit,-abs(offset),-penalty)
                if best is None or order>best[0]:
                    best=(order,dict(cutoff=pars[0],penalty=penalty,limit=limit))
            output[signal][anchor]=best[1]
    return dict(deployment_start="2024-11-01", training_end=sessions.END,
                latest_outcome=previous["latest_outcome"],settings=output)


def forecast(rows,matrix,profile,frequency):
    origin=np.array([r["date"]>=frequency["deployment_start"] for r in rows])
    if not origin.any() or frequency["deployment_start"] <= max(profile["training_end"],frequency["training_end"]):
        raise ValueError("Frequency forecasts must start after calibration")
    controls=sessions.benchmark(None,rows,profile["black_controls"])
    current={k:h[origin] for k,h in controls.items()}
    output={}
    for signal,model in profile["models"].items():
        ranks=[sessions.score_percentile(sessions.ensemble_score(matrix[signal],c["rules"]),c["knots"]) for c in model["components"]]
        p=np.mean(ranks,axis=0)[origin]
        for anchor,params in frequency["settings"][signal].items():
            setting=model["thresholds"]["single" if anchor=="single" else "both"]
            z=sessions.gated_score(p,current,setting["single_weight"],setting["context_weight"])
            output[signal+"_frequency_"+anchor]=track(z,target_share(current,anchor),**params)
    return origin,output
