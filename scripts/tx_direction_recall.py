"""Choose stricter down-call cutoffs to recover rises missed by a frozen TX direction model."""
from itertools import combinations

import numpy as np

from scripts import tx_direction as original, tx_direction_accuracy as accuracy


RULES = ("v3_direction", "black_accuracy", "black_context")
# Sign of a historical rank, available when the origin session closes.
AXES = ("log_vol", "cash_basis", "wing_imbalance", "volume_imbalance")
MIN_RISES = 20
PRECISION = 12


def states(rows, axes):
    groups = np.zeros(len(rows), dtype=int)
    for key in axes:
        groups = 2 * groups + np.array([r["ranks"][key] >= 0 for r in rows], dtype=int)
    return groups


def fit_rule(rows, fitted):
    actual_up = np.array([r["up"] == 1 for r in rows])
    if not actual_up.any() or actual_up.all():
        raise ValueError("Recall calibration requires both rises and declines")
    scores = accuracy.decision_scores(rows, fitted)
    base_up = scores >= fitted["cutoff"]
    rounded = np.round(scores, PRECISION)
    pooled = float(rounded[actual_up].min())
    best = None
    for size in range(3):
        for axes in combinations(AXES, size):
            group = states(rows, axes)
            cutoffs = []
            for i in range(2 ** size):
                rises = rounded[(group == i) & actual_up]
                cutoffs.append(float(rises.min()) if len(rises) >= MIN_RISES else pooled)
            call_up = base_up | (rounded >= np.asarray(cutoffs)[group])
            retained = int(np.count_nonzero(~call_up & ~actual_up))
            # Earlier candidates use fewer axes. Remaining ties follow the declared axis order.
            if best is None or retained > best["calibration_down_correct"]:
                best = {"axes": list(axes), "cutoffs": cutoffs, "calibration_down_correct": retained}
    return {**best, "pooled_cutoff": pooled}


def calibrate(base, rows, first, last, counts, hashes):
    if "rise_recall" in base or first > last or last < base["training_end"]:
        raise ValueError("Supply a base accuracy profile and a calibration window ending on or after its fit")
    if not rows or any(not first <= r["date"] < r["next_date"] <= last for r in rows):
        raise ValueError("Every calibration outcome must fall inside the calibration window")
    return {"era": base["era"], "training_start": base["training_start"], "training_end": base["training_end"],
            **{key: base[key] for key in RULES},
            "rise_recall": {"start": first, "end": last, "last_outcome": max(r["next_date"] for r in rows),
                            "counts": counts, "input_sha256": hashes,
                            "rules": {key: fit_rule(rows, base[key]) for key in RULES}}}


def check_forward(rows, profile):
    last = max(profile["training_end"], profile["rise_recall"]["end"])
    if not rows or any(r["date"] <= last for r in rows):
        raise ValueError(f"Recall predictions require an origin strictly after {last}")


def rule_calls(rows, fitted, gate):
    scores = accuracy.decision_scores(rows, fitted)
    base = scores >= fitted["cutoff"]
    rounded = np.round(scores, PRECISION)
    pooled = base | (rounded >= gate["pooled_cutoff"])
    ids = states(rows, gate["axes"])
    selected = base | (rounded >= np.asarray(gate["cutoffs"])[ids])
    return {"base": base, "pooled": pooled, "selected": selected}


def forecast(rows, profile, pooled=False):
    check_forward(rows, profile)
    gates = profile["rise_recall"]["rules"]
    return {key: rule_calls(rows, profile[key], gates[key])["pooled" if pooled else "selected"] for key in RULES}


def directional_counts(y, base, new):
    ok = original.classification(y.astype(int), new)
    originally_missed = ~base & y
    originally_correct_down = ~base & ~y
    ok.update(original_up_misses=int(originally_missed.sum()),
              recovered_original_up_misses=int((originally_missed & new).sum()),
              lost_original_correct_ups=int((base & y & ~new).sum()),
              original_down_correct=int(originally_correct_down.sum()),
              lost_original_correct_downs=int((originally_correct_down & new).sum()))
    return ok


def report(rows, profile, first, last, counts, hashes, *, calibration=False):
    if not rows:
        raise ValueError("No scored movements")
    if calibration:
        cal = profile["rise_recall"]
        if (first, last, hashes) != (cal["start"], cal["end"], cal["input_sha256"]):
            raise ValueError("In-sample scoring requires the exact fitted dates and inputs")
    else:
        check_forward(rows, profile)
    y = np.array([r["up"] == 1 for r in rows])
    calls, metrics = {}, {}
    for key in RULES:
        variants = rule_calls(rows, profile[key], profile["rise_recall"]["rules"][key])
        for which, sides in variants.items():
            name = key if which == "selected" else f"{key}_{which}"
            calls[name] = sides
            metrics[name] = directional_counts(y, variants["base"], sides)
    calls["always_up"] = np.ones(len(rows), dtype=bool)
    metrics["always_up"] = original.classification(y.astype(int), calls["always_up"])
    paired = original.paired_intervals(y.astype(int), {k: calls[k] for k in
                                      ("v3_direction", "v3_direction_base", "black_accuracy", "black_context", "always_up")})
    ledger = []
    for i, row in enumerate(rows):
        entry = {k: row[k] for k in ("date", "contract", "close", "next_date", "next_close", "up")}
        entry.update({k + "_call": "up" if sides[i] else "down" for k, sides in calls.items()})
        ledger.append(entry)
    return ({"sample": "calibration" if calibration else "later_evaluation", "start": first, "end": last,
             "n": len(rows), "outcomes": counts, "input_sha256": hashes, "metrics": metrics, "paired": paired}, ledger)
