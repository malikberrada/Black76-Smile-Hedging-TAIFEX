"""Fit TX direction scores to recover both rises and declines in walk-forward validation."""
import math

import numpy as np

from scripts import tx_direction as original, tx_direction_accuracy as accuracy
from scripts import tx_direction_balanced as balanced


FOLLOWUP_FOLDS = (
    ("2010-07-01", "2010-09-30"), ("2010-10-01", "2010-12-31"),
    ("2011-01-01", "2011-03-31"), ("2011-04-01", "2011-06-30"),
    ("2011-07-01", "2011-09-30"), ("2011-10-01", "2011-12-31"),
)
FOLLOWUP = ("2009-01-01", "2011-12-31", "2012-01-01", "2014-12-31", FOLLOWUP_FOLDS)
QUANTILES = (.30, .35, .40, .45, .50, .55, .60)
SHRINKAGE = (.5, .9)
# Add the selected model's own option signal to each market feature group.
CONTEXT = (
    (), ("cash_basis",), ("cash_basis", "wing_imbalance"), ("cash_basis", "volume_imbalance"),
    ("cash_return", "basis_change"), ("cash_return", "basis_change", "cash_basis"),
    ("cash_return", "basis_change", "wing_imbalance", "volume_imbalance"),
    ("cash_return", "basis_change", "log_vol", "parity_gap", "curve"),
    ("cash_basis", "basis_change", "volume_imbalance", "wing_imbalance"),
    ("cash_basis", "volume_imbalance", "close_location", "intraday", "overnight"),
    ("cash_basis", "basis_change", "curve", "momentum_5", "momentum_20"),
    ("cash_basis", "basis_change", "cash_return", "wing_imbalance", "volume_imbalance",
     "close_location", "overnight", "momentum_5", "curve", "bar_vol", "gap_vol"),
)


def cash_moves(previous, cash, future, contract, unit):
    """One-session cash return and change in cash/future basis in daily volatility units."""
    if cash is None or previous is None:
        return {"cash_return": None, "basis_change": None}
    last_cash, last_future, last_contract = previous
    cash_return = math.log(cash / last_cash)
    change = (cash_return - math.log(future / last_future)) / unit if contract == last_contract else None
    return {"cash_return": cash_return / unit, "basis_change": change}


def objective(up_hits, down_hits, up, down):
    """Harmonic mean of the fractions of actual rises and declines called correctly."""
    if not up or not down:
        raise ValueError("Both directions are required to select a model")
    denominator = up_hits * down + down_hits * up
    return 2 * up_hits * down_hits / denominator if denominator else 0.


def scores(rows, fitted):
    return np.round(accuracy.decision_scores(rows, fitted), 12)


def cutoff(values, quantiles):
    return np.round(np.quantile(values, quantiles, method="linear"), 12)


def select(rows, folds, groups):
    splits = accuracy.validation_splits(rows, folds)
    labels = [np.asarray([r["up"] for r in valid], dtype=bool) for _, valid in splits]
    y = np.concatenate(labels)
    up, down = int(y.sum()), int((~y).sum())
    best, best_key = None, None
    for features in groups:
        for shrinkage in SHRINKAGE:
            hits = np.zeros((len(QUANTILES), 2), dtype=int)
            for (train, valid), actual in zip(splits, labels):
                model = balanced.train(train, features, shrinkage)
                train_scores = scores(train, model)
                test_scores = scores(valid, model)
                thresholds = cutoff(train_scores, QUANTILES)
                calls = test_scores[None, :] >= thresholds[:, None]
                hits[:, 0] += (calls & actual).sum(axis=1)
                hits[:, 1] += (~calls & ~actual).sum(axis=1)
            for quantile, (tp, tn) in zip(QUANTILES, hits.tolist()):
                h = objective(tp, tn, up, down)
                # The search order settles residual exact ties.
                key = (h, min(tp/up, tn/down), tp + tn, -len(features), shrinkage, -abs(quantile-.5))
                if best_key is None or key > best_key:
                    best_key = key
                    best = dict(features=list(features), shrinkage=shrinkage, quantile=quantile, up=up, down=down,
                                up_correct=tp, down_correct=tn, harmonic_recall=h)
    fitted = balanced.train(rows, best["features"], best["shrinkage"])
    fitted["down_score_quantile"] = best["quantile"]
    fitted["cutoff"] = float(cutoff(scores(rows, fitted), best["quantile"]))
    return fitted, best


def fit(era, window, rows, counts, hashes):
    first, last, test_first, test_last, folds = window
    if not rows or any(not first <= r["date"] < r["next_date"] <= last for r in rows):
        raise ValueError("Every training outcome must be known inside the fitting period")
    if test_first <= last:
        raise ValueError("The evaluation must start after training")
    profile = dict(era=era, objective="two_sided", training_start=first, training_end=last,
                   latest_training_outcome=max(r["next_date"] for r in rows), n_train=len(rows),
                   training_counts=counts, input_sha256=hashes, test_start=test_first, test_end=test_last,
                   folds=[list(fold) for fold in folds], validation={})
    for name, signal, contexts in (("v3_direction", "smile_logit", CONTEXT),
                                   ("black_accuracy", "black_signal", ((),)),
                                   ("black_context", "black_signal", CONTEXT)):
        groups = [(signal, *g) for g in contexts]
        profile[name], profile["validation"][name] = select(rows, folds, groups)
    return profile


def summarize(ledger, hard):
    y = np.array([r["up"] for r in ledger], dtype=int)
    if set(y) != {0, 1}:
        raise ValueError("The two-sided evaluation requires rises and declines")
    metrics = {}
    for name, calls in hard.items():
        m = original.classification(y, calls)
        m["predicted_down"] = len(y) - m["predicted_up"]
        m["down_precision"] = m["down_correct"] / m["predicted_down"] if m["predicted_down"] else None
        m["harmonic_recall"] = objective(m["up_correct"], m["down_correct"], int(y.sum()), int((1-y).sum()))
        metrics[name] = m
    return {"metrics": metrics, "paired_accuracy": original.paired_intervals(y, hard),
            "paired_balanced_accuracy_ci95": balanced.balanced_intervals(y, hard)}


def confirm_profile(base, direction, rows, counts, hashes):
    """Calibrate a second opinion on originally correct down calls, retaining at least two thirds in the fit."""
    first, last = direction["training_start"], direction["training_end"]
    if (direction.get("objective") != "two_sided" or base.get("objective") or "rise_recall" in base
            or base["training_end"] > last):
        raise ValueError("Supply an earlier accuracy profile and a fitted two-sided profile")
    if not rows or any(not first <= r["date"] < r["next_date"] <= last for r in rows):
        raise ValueError("Confirmation requires known outcomes inside its calibration window")
    rules = {}
    down = np.array([r["up"] == 0 for r in rows])
    for k in ("v3_direction", "black_accuracy", "black_context"):
        original_fit, second = base[k], direction[k]
        originally_down = accuracy.decision_scores(rows, original_fit) < original_fit["cutoff"]
        bearish = originally_down & down
        vals = np.sort(scores(rows, second)[bearish])
        # The inclusive boundary also retains every tie at the selected order statistic.
        required = (2 * len(vals) + 2) // 3
        boundary = float(vals[required-1]) if required else None
        rules[k] = {"original": original_fit, "second": second, "cutoff": boundary,
                    "original_correct_downs": len(vals), "required_downs": required,
                    "retained_downs": int(np.count_nonzero(vals <= boundary)) if required else 0}
    return {"objective": "confirm_down", "era": direction["era"], "training_start": first, "training_end": last,
            "original_trained_through": base["training_end"], "latest_training_outcome": max(r["next_date"] for r in rows),
            "test_start": direction["test_start"], "test_end": direction["test_end"], "training_counts": counts,
            "input_sha256": hashes, "rules": rules}


def confirmed_calls(rows, rules):
    calls = {}
    for key, rule in rules.items():
        old = rule["original"]
        up = accuracy.decision_scores(rows, old) >= old["cutoff"]
        if rule["cutoff"] is not None:
            up |= scores(rows, rule["second"]) > rule["cutoff"]
        calls[key] = up
    return calls
