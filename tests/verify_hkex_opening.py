"""Replay held-out PHS opening prices from raw HKEX fields and native law exports."""
import argparse
from collections import defaultdict
import csv
from datetime import date
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from run import ROOT
from scripts.audit import black, gauss_unit
from scripts.hkex_data import bucket, filename, parse_prices, previous_session

REF = ROOT / "reference" / "hkex_opening"
NODES = gauss_unit(32)


def load(path):
    return json.loads(path.read_bytes())


def read_csv(path, delimiter=","):
    with path.open(newline="", encoding="utf-8") as src:
        return list(csv.DictReader(src, delimiter=delimiter))


def distributions(f, t, theta):
    flat, vol, stress, jump, hazard = theta
    h = hazard*t
    law = [(math.exp(-h), f*math.exp(-h*jump), vol*math.sqrt(t))]
    if h:
        law += [(w*h*math.exp(-h*u), f*(1+jump)*math.exp(-h*jump*u),
                 math.sqrt(t*(u*vol**2+(1-u)*stress**2))) for u, w in NODES]
    return [[(1., f, flat*math.sqrt(t))], law]


def reprice(group, laws, policy):
    prev, smile = policy["previous_weight"], policy["smile_weight"]
    level, scale = policy["shift_fraction"], policy["volatility_fraction"]
    atoms = []
    for src, time_weight in zip(laws, (1-prev, prev)):
        for law, weight in zip(src, (1-smile, smile)):
            if time_weight*weight:
                atoms.extend((time_weight*weight*w, f, sd) for w, f, sd in law)

    def value(k, sign, x, y):
        return math.fsum(w*black(f*(1+.005*x), k, sd*(1+.125*y), sign) for w, f, sd in atoms)

    training = [p for p in group if p["split"] == "0"]
    sides = {s:sum(p["side"]==s for p in training) for s in ("C", "P")}
    xx = yy = xy = xr = yr = 0.
    for p in training:
        side, k = p["side"], int(p["strike"])
        sg = 1 if side == "C" else -1
        res = float(p["price"]) - value(k, sg, 0, 0)
        w = .5 / sides[side]
        x = .5 * (value(k, sg, 1, 0) - value(k, sg, -1, 0)) if level else 0.
        y = .5 * (value(k, sg, 0, 1) - value(k, sg, 0, -1)) if scale else 0.
        xx += w*x*x
        yy += w*y*y
        xy += w*x*y
        xr += w*x*res
        yr += w*y*res
    xx, yy = 1.05*xx+1.e-12, 1.05*yy+1.e-12
    det = xx*yy - xy*xy
    a = max(-2., min(2., (yy*xr-xy*yr)/det))*level
    b = max(-2., min(2., (xx*yr-xy*xr)/det))*scale
    i, j = min(1, math.floor(a)), min(1, math.floor(b))
    ax, by = a-i, b-j
    ans = {}
    for p in group:
        if p["split"] != "1":
            continue
        k, s = int(p["strike"]), p["side"]
        sign = 1 if s == "C" else -1
        price = sum(wx*wy*value(k,sign,ix,iy) for ix,wx in ((i,1-ax),(i+1,ax))
                    for iy,wy in ((j,1-by),(j+1,by)) if wx*wy)
        ans[k, s] = price
    return ans


def audit(phase, cache, run):
    pins = load(REF / (phase+"_sources.json"))["sha256"]
    for name, sha in pins.items():
        if hashlib.sha256((cache/name).read_bytes()).hexdigest() != sha:
            raise ValueError("Changed report " + name)

    @lru_cache(maxsize=8)
    def markets(day):
        return [parse_prices((cache/filename(kind,day)).read_bytes(), kind, day) for kind in ("phso","hsif")]

    panels, fits, native_prices = {}, {}, {}
    allowed_past = set()
    for tag, field in (("open","opening"), ("previous","official")):
        groups = defaultdict(list)
        for r in read_csv(run/("fold0_"+tag+".tsv"), "\t"):
            d, ex = date.fromisoformat(r["day"]), r["expiry"]
            month, k, s = ex[:7], int(r["strike"]), r["side"]
            opts, futs = markets(d)
            test = r["split"] == "1"
            if (bucket(month,k)==0) != test or (r["price"]=="NA") != test:
                raise ValueError("Strike holdout inconsistency")
            if getattr(futs[month],field) != float(r["forward"]):
                raise ValueError("Incorrect delivery future or price field")
            if not test and getattr(opts[month,k,s],field) != float(r["price"]):
                raise ValueError("Calibration input differs from raw report")
            if tag == "open":
                allowed_past.add((previous_session(d).isoformat(),ex))
            elif (r["day"],ex) not in allowed_past:
                raise ValueError("Prior fit does not come from the previous session")
            groups[r["day"],ex].append(r)
        panels[tag] = groups
        law = {}
        for p in read_csv(run/("fold0_"+tag+".csv")):
            key = p["day"], p["expiry"]
            law[key] = tuple(float(p[n]) for n in ("black_vol","base_vol","stress_vol","jump","hazard"))
            if tag == "open":
                native_prices[(*key,int(p["strike"]),p["side"])] = float(p["black"]), float(p["model"])
        fits[tag] = law

    rows = read_csv(run/"predictions.csv")
    predictions = {(r["day"],r["expiry"],int(r["strike"]),r["side"]):r for r in rows}
    if predictions.keys() != native_prices.keys() or len(predictions) != len(rows):
        raise ValueError("Inconsistent scored option keys")
    selected = load(REF / "selection.json")
    methods = {n:selected[n]["policy"] for n in ("optimized","adjusted_black","fixed_future_v3")}
    methods["matched_black"] = dict(methods["optimized"], smile_weight=0.)
    maximum = {n:0. for n in methods}
    maximum["native_baselines"] = 0.
    errors = defaultdict(list)
    for (day, ex), group in panels["open"].items():
        d = date.fromisoformat(day)
        f = float(group[0]["forward"])
        t = (date.fromisoformat(ex)-d).days / 365
        cur = fits["open"][day,ex]
        lag = fits["previous"].get((previous_session(d).isoformat(),ex), cur)
        laws = [distributions(f, t, params) for params in (cur, lag)]
        for name, policy in methods.items():
            for (strike,s), price in reprice(group, laws, policy).items():
                key = day, ex, strike, s
                got = predictions[key]
                maximum[name] = max(maximum[name], abs(price-float(got[name])))
                if name == "optimized":
                    true_price = markets(d)[0][ex[:7],strike,s].opening
                    if true_price != int(got["observed"]):
                        raise ValueError("Wrong observed opening trade")
                    baseline, original = native_prices[key]
                    maximum["native_baselines"] = max(maximum["native_baselines"], abs(baseline-float(got["black"])),
                                                      abs(original-float(got["original_v3"])))
                    errors[s].append((baseline-true_price, price-true_price))
    if max(maximum.values()) > .002:
        raise ValueError(f"Native/32/64-node replay difference: {maximum}")
    expected = load(REF / (phase+"_results.json"))
    for side, pairs in errors.items():
        exp = expected["by_side"][side]
        if len(pairs) != exp["observations"]:
            raise ValueError("Different option count")
        for i, name in enumerate(("black","optimized")):
            rmse = math.sqrt(math.fsum(p[i]**2 for p in pairs)/len(pairs))
            if abs(rmse-exp[name]["rmse"]) > .002:
                raise ValueError("Different published RMSE")
    return {"reports":len(pins), "observations":len(rows), "max_abs_price_difference":maximum}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("confirm","repeat"))
    parser.add_argument("--cache", type=Path, default=ROOT/"cache"/"hkex-phs")
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.phase,args.cache,args.run or ROOT/"runs"/"hkex_opening"/args.phase), indent=2))
