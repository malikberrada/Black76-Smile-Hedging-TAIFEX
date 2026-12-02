"""Audit a native refit and separately reprice a benchmark with its archived base laws."""
from collections import defaultdict
import csv
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys
import tempfile

import numpy
import scipy

from scripts import hkex_two_sided as study
from scripts.hkex_data import cohort, previous_session
from scripts.hkex_opening_data import grouping, prior_panel
from scripts.hkex_phs import write_panel
from scripts.hkex_smile_mixture import Settings
from scripts.hkex_svi_data import PHASES, pinned_data
from scripts.progress import atomic_json
from scripts.svi import Slice
from tests.verify_hkex_two_sided import verify


PERIODS = ("march", *study.HISTORICAL)
NATIVE = ("black_vol", "base_vol", "stress_vol", "jump", "hazard")
SVI = ("a", "b", "rho", "m", "width", "years")
SIDES = ("C", "P", "all")
TOL = 1.e-7   # Same historical RMSE allowance as study.check_original.


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text_sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_curves(payload):
    curves = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(payload.decode("ascii"))):
        native = tuple(float(row[k]) for k in NATIVE)
        svi = tuple(float(row[k]) for k in SVI)
        key = (row["source"], row["day"], row["expiry"])
        section = curves[row["period"]]
        if key in section or not all(map(math.isfinite, (*native, *svi))):
            raise ValueError(f"Courbe de base invalide : {key}")
        section[key] = native, Slice(*svi)
    if set(curves) != set(PERIODS):
        raise ValueError("Fenêtres de calibration manquantes ou inattendues.")
    return curves


def write_rows(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_predictions(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for k in ("open", "strike"):
            row[k] = int(row[k])
        for k in (*study.MODELS, "vol_multiplier", "effective_future"):
            row[k] = float(row[k])
            if not math.isfinite(row[k]):
                raise ValueError(f"Valeur non finie dans {path.name}, colonne {k}")
    return rows


def check_observations(label, rows, expected):
    if len(rows) != expected["groups"]["all"]["n"] or study.key_digest(rows) != expected["keys"]:
        raise ValueError(f"{label} : contrats ou prix d'ouverture différents de la référence.")


def check_scores(label, stats, expected):
    if stats["keys_and_targets_sha256"] != expected["keys"]:
        raise ValueError(f"{label} : empreinte des observations incorrecte.")
    for side in SIDES:
        got, ref = stats["pooled"][side], expected["groups"][side]
        if got["n"] != ref["n"]:
            raise ValueError(f"{label} / {side} : nombre d'observations incorrect.")
        for model in study.MODELS:
            for metric in ("rmse", "mae"):
                value = got["models"][model][metric]
                error = value - ref["models"][model][metric]
                if not math.isfinite(error) or abs(error) > TOL:
                    raise ValueError(f"{label} / {side} / {model} / {metric} : écart {error:.12g}")


def window(period):
    return [d.isoformat() for d in study.dates_for(period)]


def historical_scores(rows_by_period, reference):
    rows = [r for p in study.HISTORICAL for r in rows_by_period[p]]
    check_observations("avril-novembre", rows, reference)
    stats = study.summarize(rows, [window(p) for p in study.HISTORICAL])
    stats["source_windows"] = list(study.HISTORICAL)
    return stats


def native_audit(project, cache, out, manifest, frozen):
    run = project / "runs/hkex_two_sided"
    local = read_json(run / "train/selection.json")
    if local["frozen_design"] != study.frozen_design() or local["sources"] != frozen["sources"]:
        raise ValueError("Sources d'entraînement ou protocole du calcul local différents.")
    if any(local[k] != frozen[k] for k in ("observations_C_P", "settings_per_model")):
        raise ValueError("Taille de l'entraînement ou grille de réglages différente.")
    checks = verify(cache, run / "evaluate", local)
    rows_by_period = {}
    for period in PERIODS:
        folder = run / "evaluate" / period
        expected = manifest["periods"][period]
        recorded = read_json(folder / "results.json")
        if recorded["sources"] != expected["sources"]:
            raise ValueError(f"{period} : sources du calcul local différentes.")
        for tag, digest in expected["panels"].items():
            if text_sha(folder/f"fold0_{tag}.tsv") != digest:
                raise ValueError(f"{period}/{tag} : entrées de calibration du calcul local différentes.")
        rows = read_predictions(folder / "predictions.csv")
        check_observations(period, rows, expected)
        rows_by_period[period] = rows
    stats = historical_scores(rows_by_period, manifest["historical"])
    diffs = {s: {m: stats["pooled"][s]["models"][m]["rmse"] -
                 manifest["historical"]["groups"][s]["models"][m]["rmse"] for m in ("old_v3", "svi")}
             for s in SIDES}
    strict = True
    try:
        study.check_original(stats)
    except ValueError as exc:
        if str(exc) != "Historical baseline changed":
            raise
        strict = False
    same = all(local["selection"][m]["settings"] == frozen["selection"][m]["settings"] for m in ("v3", "svi"))
    result = {"mode": "native_full_refit", "prices_verified": True,
              "historical_baselines_match_1e_7": strict, "selected_settings_match": same,
              "local_minus_reference_rmse": diffs, "period_verification": checks, "scores": stats}
    atomic_json(out / "recalibrage_local.json", result)
    print("Recalibrage local | prix contrôlés | baselines historiques à 1e-7 : "
          + ("conformes" if strict else "écart mesuré"), flush=True)
    for side in SIDES:
        print(f"  {side}: écarts de RMSE (local - référence), V3 initial={diffs[side]['old_v3']:+.10f}, "
              f"SVI={diffs[side]['svi']:+.10f}", flush=True)
    return result


def export_laws(folder, panels, laws):
    expected_keys = {(tag, q.day.isoformat(), q.expiry.isoformat())
                     for tag, panel in panels.items() for q in panel if q.test}
    if set(laws) != expected_keys:
        raise ValueError(f"{folder.name} : les dates et échéances des lois diffèrent des données.")
    for tag, panel in panels.items():
        records = []
        for q in panel:
            if q.test:
                day, expiry = q.day.isoformat(), q.expiry.isoformat()
                native, _ = laws[tag, day, expiry]
                records.append(dict(day=day, expiry=expiry, strike=q.strike, side=q.side,
                                    price="", split=1, **dict(zip(NATIVE, native))))
        write_rows(folder/f"fold0_{tag}.csv", ("day", "expiry", "strike", "side", "price", "split", *NATIVE), records)
    records = [dict(source=tag, day=day, expiry=expiry, **asdict(svi))
               for (tag, day, expiry), (_, svi) in laws.items()]
    write_rows(folder/"fold0_svi.csv", ("source", "day", "expiry", *SVI), records)


def replay_period(cache, folder, period, expected, laws, policies):
    phase = "develop" if period == "march" else period
    days = study.dates_for(period)
    pins = pinned_data(phase, cache, True, sessions=days)
    if pins != expected["sources"]:
        raise ValueError(f"{period} : la signature des rapports HKEX a changé.")
    opening = cohort(PHASES[phase], cache, 0, sessions=days)[0]
    groups = grouping(opening)
    panels = {"open": opening, "prior": prior_panel(groups, cache, 0)}
    folder.mkdir()
    for tag, panel in panels.items():
        path = folder/f"fold0_{tag}.tsv"
        write_panel(path, panel, "opening" if tag == "open" else "official")
        if text_sha(path) != expected["panels"][tag]:
            raise ValueError(f"{period}/{tag} : les entrées de calibration masquées ont changé.")
    export_laws(folder, panels, laws)
    rows = []
    for (day, expiry), panel in groups.items():
        now = laws["open", day.isoformat(), expiry.isoformat()]
        past = laws.get(("prior", previous_session(day).isoformat(), expiry.isoformat()))
        rows.extend(study.evaluate_slice(((panel, now, past), *policies)))
    check_observations(period, rows, expected)
    scores = study.summarize(rows, [window(period)])
    scores["sources"] = pins
    check_scores(period, scores, expected)
    write_rows(folder/"predictions.csv", list(rows[0]), rows)
    atomic_json(folder/"results.json", scores)
    print(f"Référence | {period} | {len(rows)} observations recalculées", flush=True)
    return rows


def reference_replay(cache, out, manifest, curve_bytes, settings):
    folder = out / "reference"
    folder.mkdir()
    laws = load_curves(curve_bytes)
    policies = tuple(Settings(**settings["selection"][m]["settings"]) for m in ("v3", "svi"))
    periods = {p: replay_period(cache, folder/p, p, manifest["periods"][p], laws[p], policies) for p in PERIODS}
    pooled = historical_scores(periods, manifest["historical"])
    study.check_original(pooled)
    check_scores("avril-novembre", pooled, manifest["historical"])
    checks = verify(cache, folder, settings)
    atomic_json(folder/"verification.json", checks)
    atomic_json(folder/"april_november.json", pooled)
    return {"mode": "replay_of_archived_base_curves", "historical_baselines_match_1e_7": True,
            "prices_verified": True, "observations_verified": sum(x["observations"] for x in checks.values()),
            "pooled": pooled["pooled"]}


def display(label, pooled):
    print(label + " | RMSE d'avril à novembre 2026", flush=True)
    for side in SIDES:
        v = pooled[side]
        print(f"  {side:3} n={v['n']:4}  V3={v['models']['new_v3']['rmse']:.6f}  "
              f"SVI de référence={v['models']['svi']['rmse']:.6f}  gain={v['gain_pct']['fixed_svi']:+.3f} %")


def execute(project, cache, manifest, curves, reference_only):
    parent = project / "runs"
    parent.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="reprise-", dir=parent))
    env = dict(version=platform.python_version(), numpy=numpy.__version__,
               scipy=scipy.__version__, system=platform.platform())
    print(f"Output: {out}\nPython {env['version']} | NumPy {env['numpy']} | SciPy {env['scipy']}", flush=True)
    settings = read_json(study.REF/"selection.json")
    if settings["frozen_design"] != study.frozen_design():
        raise ValueError("Les réglages archivés ne correspondent pas au modèle.")
    if pinned_data("develop", cache, True, sessions=study.dates_for("train")) != settings["sources"]:
        raise ValueError("Empreintes du jeu d'entraînement différentes.")
    summary = {"environment": env, "tolerance_historical_rmse": TOL}
    failed = False
    if not reference_only:
        try:
            native = native_audit(project, cache, out, manifest, settings)
            display("Recalibrage local", native["scores"]["pooled"])
            summary["native"] = {k: v for k, v in native.items() if k not in ("scores", "period_verification")}
            summary["native"]["pooled"] = native["scores"]["pooled"]
            if not native["selected_settings_match"]:
                failed = True
                print("The refit selected different training settings.", file=sys.stderr, flush=True)
        except Exception as exc:
            failed = True
            summary["native"] = {"prices_verified": False, "error": f"{type(exc).__name__}: {exc}"}
            print(f"Audit local interrompu : {exc}", file=sys.stderr, flush=True)
    if curves is None:
        summary["reference"] = {"status": "not_requested"}
    else:
        summary["archived_curve_sha256"] = manifest["courbes_sha256"]
        try:
            result = reference_replay(cache, out, manifest, curves, settings)
            summary["reference"] = result
            display("Courbes de base archivées", result["pooled"])
        except Exception as exc:
            failed = True
            summary["reference"] = {"prices_verified": False, "error": f"{type(exc).__name__}: {exc}"}
            print(f"Reproduction de référence interrompue : {exc}", file=sys.stderr, flush=True)
    atomic_json(out/"synthese.json", summary)
    print(f"Synthèse : {out/'synthese.json'}", flush=True)
    if summary["reference"].get("prices_verified"):
        print(f"Référence vérifiée : {out/'reference'/'april_november.json'}", flush=True)
    return int(failed)
