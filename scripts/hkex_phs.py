"""Cross-sectional repricing of HKEX PHS options on same-month HSI futures."""
import argparse
from collections import defaultdict
import csv
from datetime import date
import hashlib
import json
import math
import os
from pathlib import Path
import random

from run import ROOT, build_lock, cmake_tool, exe_name, locate, native
from .audit import black, gauss_unit
from .hkex_data import REPORT_ROOT, cohort, days_in, sources
from .progress import Monitor, atomic_json

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
AB = gauss_unit(64)
REFERENCE = ROOT / "reference" / "hkex_phs"
PROTOCOL = ROOT / "research" / "hkex_phs_protocol.md"
TRACKS = ("opening", "official")


def protocol_id():
    return hashlib.sha256(PROTOCOL.read_text(encoding="utf-8").encode()).hexdigest()


def source_id(pins):
    payload = "".join(f"{k} {v}\n" for k, v in sorted(pins.items()))
    return hashlib.sha256(payload.encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_points(args, ui):
    src = ROOT / "research" / "hkex_native"
    cuda = args.backend == "cuda"
    nvcc = args.nvcc if cuda else None
    tag = hashlib.sha256(str(nvcc).encode()).hexdigest()[:8]
    folder = ROOT / "build" / (f"phs-cuda-{args.arch}-{tag}" if cuda else "phs-cpu")
    folder.mkdir(parents=True, exist_ok=True)
    with build_lock(folder, ui):
        cmake = cmake_tool()
        binary = exe_name("better76-points")
        if cmake:
            configure = [cmake, "-S", src, "-B", folder, "-DCMAKE_BUILD_TYPE=Release",
                         "-DBB_ENABLE_CUDA=" + ("ON" if cuda else "OFF")]
            if cuda:
                configure.append(f"-DCMAKE_CUDA_ARCHITECTURES={args.arch}")
                if nvcc:
                    compiler = Path(nvcc).resolve(strict=True)
                    configure.append("-DCMAKE_CUDA_COMPILER=" + str(compiler))
                    if os.name == "nt" and "Visual Studio" in os.getenv("CMAKE_GENERATOR", "Visual Studio"):
                        configure += ["-T", "cuda=" + str(compiler.parent.parent)]
            native(configure, ui, "PHS CMake", True)
            native([cmake, "--build", folder, "--config", "Release", "--parallel", "4"], ui, "PHS build", True)
            return next(p for p in (folder / "Release" / binary, folder / binary) if p.is_file())
        cxx = locate("g++")
        if not cxx or cuda or os.name == "nt":
            raise RuntimeError("This build requires CMake 3.22 or later")
        exe = folder / binary
        dependencies = [src / "point_fit.cpp", *(ROOT / "src").iterdir()]
        if not exe.exists() or any(p.stat().st_mtime > exe.stat().st_mtime for p in dependencies):
            native([cxx, "-std=c++17", "-O3", "-fopenmp", src / "point_fit.cpp", "-o", exe],
                   ui, "PHS C++ build", True)
        return exe


def write_panel(path, rows, track):
    with path.open("w", newline="", encoding="ascii") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow("day expiry side strike price forward discount years split".split())
        for q in rows:
            price = "NA" if q.test else getattr(q.option, track)
            writer.writerow((q.day, q.expiry, q.side, q.strike, price, getattr(q.future, track),
                             1, (q.expiry - q.day).days / 365, int(q.test)))


def mixture(f, t, flat, vol, stress, jump, hazard, strength):
    if strength == 0:
        return [(1.0, f, flat * math.sqrt(t))]
    base_var = (1 - strength) * flat**2 + strength * vol**2
    stress_var = (1 - strength) * flat**2 + strength * stress**2
    jump *= strength
    h = hazard * t
    branches = [(math.exp(-h), f * math.exp(-h * jump), math.sqrt(t * base_var))]
    if h:
        for u, w in AB:
            weight = w * h * math.exp(-h * u)
            mean = f * (1 + jump) * math.exp(-h * jump * u)
            sd = math.sqrt(t * (u * base_var + (1 - u) * stress_var))
            branches.append((weight, mean, sd))
    return branches


def fit_and_score(exe, args, ui, folder, rows, track, strengths):
    panel, predictions = folder / (track + ".tsv"), folder / (track + "_native.csv")
    write_panel(panel, rows, track)
    native([exe, panel, predictions, args.backend, args.threads], ui, "PHS " + track)
    targets = {q.key(): q for q in rows if q.test}
    errors = {}
    checks = {"black_native_max_abs": 0.0, "v3_native_max_abs": 0.0}
    last = None
    with predictions.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["split"] == "0":
                continue
            key = r["day"], r["expiry"], int(r["strike"]), r["side"]
            q = targets[key]
            f = float(r["forward"])
            if key in errors or r["price"] or f != getattr(q.future, track):
                raise ValueError(f"Invalid masked prediction or futures match for {key}")
            if key[:2] != last:
                t = (q.expiry - q.day).days / 365
                params = [float(r[k]) for k in ("black_vol", "base_vol", "stress_vol", "jump", "hazard")]
                branches = {s: mixture(f, t, *params, s) for s in strengths}
                last = key[:2]
            sign = 1 if q.side == "C" else -1
            prices = {s: math.fsum(w * black(m, q.strike, sd, sign) for w, m, sd in dist)
                      for s, dist in branches.items()}
            for col, strength, stat in (("black", 0, "black_native_max_abs"), ("model", 1, "v3_native_max_abs")):
                checks[stat] = max(checks[stat], abs(float(r[col]) - prices[strength]))
            errors[key] = {s: v - getattr(q.option, track) for s, v in prices.items()}
    if targets.keys() != errors.keys():
        raise ValueError("Native output did not cover all reserved observations exactly once")
    return errors, checks


def metrics(vals):
    n = len(vals)
    return {"rmse": math.sqrt(math.fsum(x*x for x in vals) / n),
            "mae": math.fsum(abs(x) for x in vals) / n}


def summarize(errors, selected):
    keys = list(errors)
    stats = {name: metrics([v[s] for v in errors.values()])
             for name, s in (("black", 0), ("optimized", selected), ("original_v3", 1))}
    return {
        "observations": len(keys), "unique_series": len({k[1:] for k in keys}),
        "sessions": len({k[0] for k in keys}), "expiry_dates": sorted({k[1] for k in keys}),
        "first_session": min(k[0] for k in keys), "last_session": max(k[0] for k in keys),
        **stats,
        "rmse_reduction_pct": 100 * (1 - stats["optimized"]["rmse"] / stats["black"]["rmse"])
    }


def paired_interval(errors, selected):
    by_day = defaultdict(list)
    for key, values in errors.items():
        by_day[key[0]].append(values)
    # Keep the scheduled-session clock, including any days without eligible slices.
    daily = []
    for day in days_in("validation"):
        group = by_day[day.isoformat()]
        daily.append((math.fsum(v[0]**2 for v in group), math.fsum(v[selected]**2 for v in group)))
    rng = random.Random(7603)
    n = len(daily)
    reductions = []
    for _ in range(5000):
        indices = []
        while len(indices) < n:
            start = rng.randrange(n)
            indices.extend((start + j) % n for j in range(5))
        indices = indices[:n]
        b = math.fsum(daily[i][0] for i in indices)
        v = math.fsum(daily[i][1] for i in indices)
        reductions.append(100 * (1 - math.sqrt(v / b)))
    reductions.sort()
    def quantile(p):
        i = (len(reductions) - 1) * p
        lo = int(i)
        return reductions[lo] + (i - lo) * (reductions[lo + 1] - reductions[lo])
    return [quantile(.025), quantile(.975)]


def validation_summary(errors, selected):
    months, sides = defaultdict(dict), defaultdict(dict)
    for k, v in errors.items():
        months[k[0][:7]][k] = v
        sides[k[3]][k] = v
    if set(months) != {"2026-09", "2026-10", "2026-11"}:
        raise ValueError("Incomplete validation months")
    groups = {m: summarize(rows, selected) for m, rows in sorted(months.items())}
    all_rows = summarize(errors, selected)
    return {
        "pooled": all_rows, "by_month": groups,
        "by_side": {s: summarize(rows, selected) for s, rows in sorted(sides.items())},
        "paired_rmse_reduction_pct_95_interval": paired_interval(errors, selected),
        "lower_rmse_pooled_and_each_month": all_rows["rmse_reduction_pct"] > 0 and
            all(g["rmse_reduction_pct"] > 0 for g in groups.values())
    }


def load_selection():
    locked = read_json(REFERENCE / "selection.json")
    if locked["protocol_sha256"] != protocol_id() or locked["selected_retention"] not in GRID:
        raise ValueError("Selection does not match the study protocol")
    return locked


def execute(args, out, ui):
    phase = args.phase
    selection = load_selection() if phase == "validation" else None
    manifest = REFERENCE / (phase + "_sources.json")
    expected = read_json(manifest)["sha256"] if manifest.is_file() else None
    pins = sources(phase, args.cache, expected, args.offline)
    if expected is not None and pins != expected:
        raise ValueError("Incomplete reference manifest")
    atomic_json(out / "sources.json", {"url_prefix": REPORT_ROOT, "sha256": pins})
    rows, counts = cohort(phase, args.cache)
    exe = build_points(args, ui)
    if phase == "development":
        errors, checks = fit_and_score(exe, args, ui, out, rows, "opening", GRID)
        grid = {s: metrics([v[s] for v in errors.values()])["rmse"] for s in GRID}
        selected = min(GRID, key=lambda s: (grid[s], s))
        result = {"protocol_sha256": protocol_id(), "source_manifest_sha256": source_id(pins),
                  "selected_retention": selected, "opening_rmse_by_retention": grid,
                  "coverage": counts, "opening": summarize(errors, selected), "audit": checks}
        atomic_json(out / "selection.json", result)
        return result
    selected = selection["selected_retention"]
    result = {"protocol_sha256": protocol_id(), "source_manifest_sha256": source_id(pins),
              "selected_retention": selected, "coverage": counts, "tracks": {}, "audit": {}}
    for track in TRACKS:
        errors, checks = fit_and_score(exe, args, ui, out, rows, track, sorted({0, selected, 1}))
        result["tracks"][track] = validation_summary(errors, selected)
        result["audit"][track] = checks
    result["primary_criterion_met"] = result["tracks"]["opening"]["lower_rmse_pooled_and_each_month"]
    atomic_json(out / "validation.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "validation"))
    parser.add_argument("--cache", type=Path, default=ROOT / "cache" / "hkex-phs")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--arch", type=int, default=86)
    parser.add_argument("--nvcc")
    parser.add_argument("--threads", type=int, choices=range(1, 257), metavar="1..256", default=4)
    parser.add_argument("--progress", choices=("auto", "quiet"), default="auto")
    args = parser.parse_args()
    out = args.out or ROOT / "runs" / "hkex_phs" / args.phase
    out.mkdir(parents=True, exist_ok=True)
    ui = Monitor(out, args.progress)
    try:
        result = execute(args, out, ui)
    except BaseException:
        ui.close(False, "PHS run failed")
        raise
    ui.close(True, "PHS run complete")
    if args.phase == "development":
        print("Selected retention", result["selected_retention"], "on", result["opening"]["observations"], "observations")
    else:
        for track, results in result["tracks"].items():
            p = results["pooled"]
            print(f"{track}: n={p['observations']}, Black={p['black']['rmse']:.4f}, V3={p['optimized']['rmse']:.4f}")
        print("Primary criterion met:", result["primary_criterion_met"])


if __name__ == "__main__":
    main()
