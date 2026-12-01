"""Balance up and down recall in a V3 directional forecast and test it in a separate era."""
import argparse
import csv
import json
import math
from collections import Counter, deque
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scripts import tx_direction as original, tx_direction_data as data


EARLY_FOLDS = (("2018-07-01","2018-09-30"), ("2018-10-01","2018-12-31"),
               ("2019-01-01","2019-03-31"), ("2019-04-01","2019-06-30"),
               ("2019-07-01","2019-09-30"), ("2019-10-01","2019-12-31"))
ERAS = {
    "early": ("2017-07-01", "2019-12-31", "2020-01-01", "2022-10-31", EARLY_FOLDS),
    "recent": (original.TRAIN_START, original.TRAIN_END, original.TEST_START, original.TEST_END, original.FOLDS),
}
EXTRA = ("weekday_sin", "weekday_cos", "month_edge", "bar_vol", "gap_vol")
GROUPS = (data.FIELDS[:3], data.FIELDS[:6], data.FIELDS + EXTRA)
SHRINKAGE = (0.9, 0.5, 0.1)


def ranked_features(rows):
    """Use only the preceding twenty issued observations to rank today's readings."""
    keys = (*data.FIELDS, "black_signal")
    history = {k:deque(maxlen=20) for k in keys}
    result = {}
    for row in sorted(rows, key=lambda r:r["date"]):
        day = date.fromisoformat(row["date"])
        if row["date"] in result or row["contract"] != data.contract_at_close(day):
            raise ValueError(f"Unexpected contract or repeated session at {day}")
        numbers = {k:float(row[k]) for k in data.FIELDS}
        numbers["black_signal"] = float(row["black_up"])
        ranks = {}
        for k, v in numbers.items():
            if not math.isfinite(v):
                raise ValueError(f"Nonfinite feature {k} at {day}")
            past = history[k]
            if len(past) < 10:
                ranks[k] = 0.0
            else:
                less = sum(x < v for x in past)
                ties = sum(x == v for x in past)
                ranks[k] = 2*(less + 0.5*ties + 0.5)/(len(past)+1) - 1
            past.append(v)
        angle = 2*math.pi*day.weekday()/5
        ranks.update(weekday_sin=math.sin(angle), weekday_cos=math.cos(angle),
                     month_edge=int(day.day <= 3 or day.day >= 27),
                     bar_vol=ranks["close_location"]*ranks["log_vol"],
                     gap_vol=ranks["overnight"]*ranks["log_vol"])
        result[row["date"]] = ranks
    return result


def sample(folder, start, end):
    rows, counts = original.labeled(folder, start, end)
    ranks = ranked_features(original.records(folder/"features.csv"))
    return [{**r, "ranks":ranks[r["date"]]} for r in rows], counts


def matrix(rows, features):
    return np.array([[r["ranks"][k] for k in features] for r in rows], dtype=float)


def train(rows, features, alpha):
    x = matrix(rows, features)
    y = np.array([r["up"] for r in rows])
    if min(sum(y), len(y)-sum(y)) < 2:
        raise ValueError("Both classes need at least two training examples.")
    up, down = x[y == 1], x[y == 0]
    a, b = up.mean(axis=0), down.mean(axis=0)
    u, v = up-a, down-b
    cov = 0.5*(u.T@u/(len(u)-1) + v.T@v/(len(v)-1))
    cov = (1-alpha)*cov + alpha*np.diag(np.diag(cov)) + 1e-4*np.eye(len(features))
    weights = np.linalg.solve(cov, a-b)
    return {"features":list(features), "shrinkage":alpha, "weights":weights.tolist(),
            "intercept":-0.5*float((a+b)@weights), "prior":float(y.mean())}


def infer(rows, fit):
    score = matrix(rows, fit["features"]) @ fit["weights"] + fit["intercept"]
    prior = fit["prior"]
    physical = original.sigmoid(score+math.log(prior/(1-prior)))
    return physical, score >= 0


def select(rows, folds, groups):
    results = []
    for features in groups:
        for alpha in SHRINKAGE:
            ys, ps, calls = [], [], []
            for start, end in folds:
                prefix = [r for r in rows if r["next_date"] < start]
                valid = [r for r in rows if start <= r["date"] and r["next_date"] <= end]
                if not prefix or not valid:
                    raise ValueError(f"Insufficient observations in fold {start}")
                p, h = infer(valid,train(prefix,features,alpha))
                ps.extend(p)
                calls.extend(h)
                ys.extend(r["up"] for r in valid)
            y = np.array(ys)
            metrics = original.classification(y,np.array(calls))
            results.append({"features":list(features),"shrinkage":alpha,"n":len(y),
                            **metrics, **original.proper(y,np.array(ps))})
    def order(r):
        low = min(r["up_recall"],r["down_recall"])
        return (low < .35, -r["balanced_accuracy"] if low >= .35 else -low,
                -r["balanced_accuracy"], r["log_loss"], -r["shrinkage"])
    chosen = min(results,key=order)
    return train(rows,chosen["features"],chosen["shrinkage"]), results


def fit(args, out):
    start, end, _, _, folds = ERAS[args.era]
    rows, counts = sample(args.data,start,end)
    model, val = select(rows,folds,GROUPS)
    black, ref_val = select(rows,folds,(("black_signal",),))
    profile = {"era":args.era,"training_start":start,"training_end":end,"latest_training_outcome":
               max(r["next_date"] for r in rows),"n_train":len(rows),"training_counts":counts,
               "direction":model,"black_calibrated":black,"direction_validation":val,
               "black_validation":ref_val,"folds":folds}
    data.dump_json(out/"profile.json",profile)
    print(f"Fitted {args.era} sample on {len(rows)} outcomes through {profile['latest_training_outcome']}.")


def forecast(rows, profile):
    if not rows or any(r["date"] <= profile["training_end"] for r in rows):
        raise ValueError("Forecasts need eligible origins strictly after training.")
    p1,h1 = infer(rows,profile["direction"])
    p2,h2 = infer(rows,profile["black_calibrated"])
    ps = {"v3_direction":p1,"black_calibrated":p2,
          "black_76":np.array([float(r["black_up"]) for r in rows]),
          "v3_risk_neutral":np.array([float(r["smile_up"]) for r in rows]),
          "training_frequency":np.full(len(rows),profile["direction"]["prior"])}
    hard = {k:p >= .5 for k,p in ps.items()}
    hard.update(v3_direction=h1,black_calibrated=h2,always_up=np.ones(len(rows),dtype=bool),
                persistence=np.array([float(r["previous_move"])>0 if float(r["previous_move"]) else
                                      profile["direction"]["prior"]>=.5 for r in rows]))
    return ps,hard


def balanced_intervals(y, hard):
    n = len(y)
    width = min(original.BLOCK,n)
    rng = np.random.default_rng(original.SEED)
    a = rng.integers(n, size=(original.RESAMPLES, math.ceil(n/width)))
    idx = ((a[:,:,None]+np.arange(width))%n).reshape(original.RESAMPLES,-1)[:,:n]
    sign = y[idx]
    n_up, n_down = sign.sum(axis=1), (1-sign).sum(axis=1)
    good = (n_up > 0) & (n_down > 0)
    v3 = (hard["v3_direction"]==y).astype(float)
    output = {}
    for k, h in hard.items():
        if k == "v3_direction":
            continue
        diff = (v3-(h==y))[idx]
        changes = ((diff*sign).sum(axis=1)[good]/n_up[good] +
                   (diff*(1-sign)).sum(axis=1)[good]/n_down[good])/2
        output[k] = np.quantile(changes,[.025,.975]).tolist()
    return output


def evaluate(args, out):
    profile = json.loads(args.profile.read_bytes())
    _, _, first, end, _ = ERAS[profile["era"]]
    rows, counts = sample(args.data,first,end)
    y = np.array([r["up"] for r in rows])
    ps,hard = forecast(rows,profile)
    scores = {k:{**original.classification(y,h),**(original.proper(y,ps[k]) if k in ps else {})}
              for k,h in hard.items()}
    monthly = {}
    months = np.array([r["date"][:7] for r in rows])
    for month in sorted(set(months)):
        mask = months == month
        monthly[str(month)] = {"n":int(mask.sum()), "up":int(y[mask].sum()),
                               "correct":{k:int((h[mask] == y[mask]).sum()) for k,h in hard.items()}}
    summary = {"era":profile["era"],"test_start":first,"test_end":end,"n":len(y),"outcomes":counts,
               "volatility_sources":dict(Counter(r["vol_source"] for r in rows)),
               "metrics":scores,"paired_accuracy":original.paired_intervals(y,hard),
               "paired_balanced_accuracy_ci95":balanced_intervals(y,hard),"by_month":monthly}
    data.dump_json(out/"summary.json",summary)
    ledger = []
    for i,row in enumerate(rows):
        result = {k:row[k] for k in ("date","contract","close","vol_source","next_date","next_close","up")}
        result.update({k+"_call":"up" if val[i] else "down" for k,val in hard.items()})
        result.update({k+"_up_probability":format(val[i],".12g") for k,val in ps.items()})
        ledger.append(result)
    data.dump_csv(out/"forecasts.csv",list(ledger[0]),ledger)
    print(json.dumps({"era":profile["era"],"n":len(rows),"metrics":scores},indent=2))


def predict(args):
    features = [r for r in original.records(args.data/"features.csv") if r["date"] <= args.as_of]
    ranks = ranked_features(features)
    rows = [{**r,"ranks":ranks[r["date"]]} for r in features if r["date"] == args.as_of]
    profile = json.loads(args.profile.read_bytes())
    p,h = forecast(rows,profile)
    print(json.dumps({"date":args.as_of,"contract":rows[0]["contract"],"direction":"up" if h["v3_direction"][0] else "down",
                      "estimated_up_probability":float(p["v3_direction"][0]),
                      "equal_prior_decision_threshold_on_estimated_probability":profile["direction"]["prior"]},indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    for cmd in ("fit","evaluate","predict"):
        p = sub.add_parser(cmd)
        p.add_argument("--data",type=Path,required=True)
        if cmd == "fit":
            p.add_argument("--era",choices=tuple(ERAS),required=True)
        else:
            p.add_argument("--profile",type=Path,required=True)
        if cmd == "predict":
            p.add_argument("--as-of",required=True)
        else:
            p.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.command == "predict":
        predict(args)
        return
    dest = args.out.resolve()
    if dest.exists():
        parser.error(f"Output already exists: {dest}")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage=Path(temp)/"output"
        stage.mkdir()
        (fit if args.command=="fit" else evaluate)(args,stage)
        stage.rename(dest)


if __name__ == "__main__":
    main()
