"""Optimize and verify separate call and put errors for opening trades of HKEX PHS options."""
import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import hashlib
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from run import ROOT
from .hkex_data import REPORT_ROOT, days_in, sources
from .hkex_opening_data import PHASES, batches
from .hkex_opening_model import CENTER, Policy, Surface, candidates
from .hkex_phs import build_points, read_json, source_id
from .progress import Monitor, atomic_json

REFERENCE = ROOT / "reference" / "hkex_opening"
PROTOCOL = ROOT / "research" / "hkex_opening_protocol.md"
METHODS = ("black", "original_v3", "optimized", "adjusted_black", "matched_black", "fixed_future_v3")


def protocol_hash():
    return hashlib.sha256(PROTOCOL.read_text(encoding="utf8").encode()).hexdigest()


def relative(benchmark, model):
    return 100 * (1 - np.sqrt(model / benchmark))


def develop(stream, out, surface_factory=Surface, standalone_name="original_v3", design_hash=None):
    policies = candidates()
    sse = np.zeros((len(policies), 2))
    n = np.zeros(2, dtype=int)
    info = defaultdict(int)
    seen = set()
    for fold, rows, current, previous in stream:
        surface = surface_factory(rows, current, previous)
        test = [q for q in rows if q.test]
        for q in test:
            if q.key() in seen:
                raise ValueError("Overlapping development fold scoring keys")
            seen.add(q.key())
        observed = np.array([q.option.opening for q in test])
        calls = np.array([q.side == "C" for q in test])
        n += (calls.sum(), (~calls).sum())
        info["fold_date_expiry_slices"] += 1
        info["slices_with_previous_close"] += int(previous is not None)
        for _, section in groupby(enumerate(policies), key=lambda p: (p[1].previous_weight, p[1].smile_weight)):
            section = list(section)
            cube = surface.components(section[0][1])
            for i, policy in section:
                error2 = (surface.predict(policy, cube) - observed)**2
                sse[i] += (error2[calls].sum(), error2[~calls].sum())
    base = sse[policies.index(Policy(0., 0., 0., 0.))]
    reductions = relative(base, sse)
    def ranking(i):
        return (-min(reductions[i]), -np.mean(reductions[i]), policies[i].shift_fraction,
                policies[i].volatility_fraction, policies[i].previous_weight, policies[i].smile_weight)
    order = sorted(range(len(policies)), key=ranking)
    best = next(i for i in order if policies[i].smile_weight > 0)
    control = next(i for i in order if policies[i].smile_weight == 0)
    fixed_future = next(i for i in order if policies[i].smile_weight > 0 and policies[i].shift_fraction == 0)
    def record(i):
        return {"policy": asdict(policies[i]), "call_rmse": float(np.sqrt(sse[i, 0] / n[0])),
                "put_rmse": float(np.sqrt(sse[i, 1] / n[1])),
                "call_reduction_pct": float(reductions[i, 0]), "put_reduction_pct": float(reductions[i, 1])}
    with (out / "development_grid.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*asdict(policies[0]), "call_rmse", "put_rmse", "call_reduction_pct", "put_reduction_pct"])
        for i in order:
            row = record(i)
            w.writerow([*row.pop("policy").values(), *row.values()])
    original = policies.index(Policy(0., 1., 0., 0.))
    return {"protocol_sha256": design_hash or protocol_hash(), "observations": {"C": int(n[0]), "P": int(n[1])},
            "coverage": dict(info), "candidates": len(policies), "optimized": record(best),
            "adjusted_black": record(control), ("fixed_future_" + standalone_name.removeprefix("original_")): record(fixed_future),
            standalone_name: record(original),
            "standard_black_rmse": dict(zip(("C", "P"), np.sqrt(base / n).tolist()))}


def score(stream, policies, out):
    records = []
    used, previous_available = 0, 0
    for _, rows, theta, prior in stream:
        surf = Surface(rows, theta, prior)
        used += 1
        previous_available += int(prior is not None)
        predictions = {"black": surf.current[0][CENTER, CENTER, surf.test],
                       "original_v3": surf.current[1][CENTER, CENTER, surf.test]}
        predictions.update((label, surf.predict(policy)) for label, policy in policies.items())
        for j, q in enumerate(p for p in rows if p.test):
            row = dict(zip(("day", "expiry", "strike", "side"), q.key()))
            row["observed"] = q.option.opening
            row.update((label, float(values[j])) for label, values in predictions.items())
            records.append(row)
    if len({(r["day"], r["expiry"], r["strike"], r["side"]) for r in records}) != len(records):
        raise ValueError("Duplicate held-out observation")
    with (out / "predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["day", "expiry", "strike", "side", "observed", *METHODS])
        w.writeheader()
        w.writerows(records)
    return records, {"used_slices": used, "slices_with_previous_close": previous_available}


def metrics(rows):
    summary = {"observations": len(rows), "sessions": len({r["day"] for r in rows}),
               "series": len({(r["expiry"], r["strike"], r["side"]) for r in rows})}
    for name in METHODS:
        errors = np.array([r[name] - r["observed"] for r in rows])
        summary[name] = {"rmse": float(np.sqrt(np.mean(errors**2))),
                         "mae": float(np.mean(np.abs(errors)))}
    rms = summary["optimized"]["rmse"]
    summary["reduction_vs_black_pct"] = 100 * (1 - rms / summary["black"]["rmse"])
    summary["reduction_vs_original_v3_pct"] = 100 * (1 - rms / summary["original_v3"]["rmse"])
    summary["reduction_vs_adjusted_black_pct"] = 100 * (1 - rms / summary["adjusted_black"]["rmse"])
    return summary


def by_side(rows):
    return {side: metrics([r for r in rows if r["side"] == side]) for side in ("C", "P")}


def bootstrap(rows, dates):
    dates = [d.isoformat() for d in dates]
    rng = np.random.default_rng(7604)
    n = len(dates)
    starts = rng.integers(0, n, size=(5000, (n + 4)//5))
    sample = ((starts[..., None] + np.arange(5)) % n).reshape(5000, -1)[:, :n]
    result = {}
    for side in ("C", "P"):
        daily = np.zeros((n, 3))
        for r in rows:
            if r["side"] == side:
                i = dates.index(r["day"])
                daily[i] += [(r[name] - r["observed"])**2 for name in ("black", "optimized", "adjusted_black")]
        sums = daily[sample].sum(axis=1)
        result[side] = {"vs_black": np.quantile(relative(sums[:, 0], sums[:, 1]), [.025, .975]).tolist(),
                        "vs_adjusted_black": np.quantile(relative(sums[:, 2], sums[:, 1]), [.025, .975]).tolist()}
    return result


def execute(args, out, ui):
    phase = args.phase
    selection = None if phase == "develop" else read_json(REFERENCE / "selection.json")
    if selection and selection["protocol_sha256"] != protocol_hash():
        raise ValueError("The model selection belongs to a different evaluation protocol")
    manifest = REFERENCE / (phase + "_sources.json")
    expected = read_json(manifest)["sha256"] if manifest.exists() else None
    pins = sources(PHASES[phase], args.cache, expected, args.offline, include_previous=True)
    if expected is not None and expected != pins:
        raise ValueError("Incorrect source manifest")
    atomic_json(out / "sources.json", {"url_prefix": REPORT_ROOT, "sha256": pins})
    engine = build_points(args, ui)
    stream = batches(phase, args.cache, out, engine, args, ui)
    if phase == "develop":
        result = develop(stream, out)
        result["source_sha256"] = source_id(pins)
        atomic_json(out / "selection.json", result)
        print(json.dumps(result, indent=2))
        return
    policies = {name: Policy(**selection[name]["policy"]) for name in ("optimized", "adjusted_black", "fixed_future_v3")}
    v = policies["optimized"]
    policies["matched_black"] = Policy(v.previous_weight, 0., v.shift_fraction, v.volatility_fraction)
    rows, coverage = score(stream, policies, out)
    periods = sorted({r["day"][:7] for r in rows})
    result = {"phase": phase, "protocol_sha256": protocol_hash(), "source_sha256": source_id(pins),
              "policies": {n: asdict(p) for n, p in policies.items()}, "coverage": coverage,
              "all": metrics(rows), "by_side": by_side(rows),
              "by_month": {m: by_side([r for r in rows if r["day"][:7] == m]) for m in periods},
              "block_bootstrap_pct_95": bootstrap(rows, days_in(PHASES[phase]))}
    result["both_sides_beat_standard_black"] = all(g["reduction_vs_black_pct"] > 0 for g in result["by_side"].values())
    atomic_json(out / "results.json", result)
    print(json.dumps({s: (g["observations"], g["reduction_vs_black_pct"]) for s, g in result["by_side"].items()}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=PHASES)
    p.add_argument("--cache", type=Path, default=ROOT / "cache" / "hkex-phs")
    p.add_argument("--out", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, choices=range(1, 257), metavar="1..256", default=4)
    p.add_argument("--arch", type=int, default=86)
    p.add_argument("--nvcc")
    p.add_argument("--progress", choices=("auto", "quiet"), default="auto")
    args = p.parse_args()
    out = args.out or ROOT / "runs" / "hkex_opening" / args.phase
    out.mkdir(parents=True, exist_ok=True)
    ui = Monitor(out, args.progress)
    try:
        execute(args, out, ui)
    except BaseException:
        ui.close(False, "Opening study failed")
        raise
    ui.close(True, "Opening study complete")


if __name__ == "__main__":
    main()
