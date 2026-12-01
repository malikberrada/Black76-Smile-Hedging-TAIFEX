"""Fit, evaluate and issue one-session V3 directional forecasts for the TX future."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import tx_direction_data as data


TRAIN_START, TRAIN_END = "2022-11-01", "2024-10-31"
TEST_START, TEST_END = "2024-11-01", "2026-11-30"
FOLDS = (("2023-11-01", "2024-01-31"), ("2024-02-01", "2024-04-30"),
         ("2024-05-01", "2024-07-31"), ("2024-08-01", "2024-10-31"))
SMILE = data.FIELDS[:3]
FAST = data.FIELDS[:6]
JOINT = data.FIELDS
RIDGES = (0.5, 0.05, 0.005)
MODELS = ("v3_direction", "black_76", "black_calibrated", "v3_risk_neutral",
          "training_frequency", "always_up", "persistence")
BLOCK, RESAMPLES, SEED = 10, 5000, 7603


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(rows):
    result = {}
    for r in rows:
        k = (r["date"], r["contract"])
        if k in result:
            raise ValueError(f"Duplicate observation {k}")
        result[k] = r
    return result


def labeled(folder, first, last):
    features = keyed(records(folder / "features.csv"))
    outcomes = keyed(records(folder / "outcomes.csv"))
    if set(features) != set(outcomes):
        raise ValueError("Feature and outcome keys differ.")
    matched, status = [], Counter()
    seen_dates = set()
    for (day, series), row in sorted(features.items()):
        if not first <= day <= last:
            continue
        if day in seen_dates or series != data.contract_at_close(date.fromisoformat(day)):
            raise ValueError(f"Unexpected forecast contract or duplicate date at {day}")
        seen_dates.add(day)
        mark = outcomes[day, series]
        target = mark["next_date"]
        if target and target <= day:
            raise ValueError(f"Non-forward target at {day}")
        if not target or target > last:
            status["pending_or_beyond_end"] += 1
            continue
        side = mark["direction"]
        if not mark["next_close"]:
            if side != "missing":
                raise ValueError(f"Inconsistent missing close at {day}")
            status["missing"] += 1
            continue
        start_close, end_close = float(row["close"]), float(mark["next_close"])
        actual = "up" if end_close > start_close else "down" if end_close < start_close else "flat"
        if side != actual:
            raise ValueError(f"Incorrect label at {day}")
        status[actual] += 1
        if actual != "flat":
            matched.append({**row, "next_date": target, "next_close": end_close, "up": int(side == "up")})
    return matched, dict(sorted(status.items()))


def column(row, name):
    if name == "black_logit":
        p = float(row["black_up"])
        return math.log(p / (1-p))
    return float(row[name])


def matrix(rows, features):
    x = np.array([[column(r, f) for f in features] for r in rows], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input feature.")
    return x


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def fit_logit(rows, features, ridge):
    """Ridge logistic regression. All standardization and coefficients use this prefix only."""
    x = matrix(rows, features)
    y = np.array([r["up"] for r in rows])
    if len(np.unique(y)) != 2:
        raise ValueError("Training requires examples of both directions.")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    z = np.column_stack((np.ones(len(y)), (x-mean) / scale))
    penalty = np.full(z.shape[1], ridge)
    penalty[0] = 0
    coef = np.zeros(z.shape[1])

    def loss(beta):
        logits = z @ beta
        return np.mean(np.logaddexp(0.0, logits) - y*logits) + 0.5 * np.dot(penalty, beta**2)

    for _ in range(60):
        p = sigmoid(z @ coef)
        gradient = z.T @ (p-y) / len(y) + penalty*coef
        if np.max(np.abs(gradient)) < 1e-10:
            break
        hessian = (z.T * (p*(1-p))) @ z / len(y) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        before = loss(coef)
        for j in range(30):
            candidate = coef - step*(0.5**j)
            if loss(candidate) <= before + 1e-15:
                coef = candidate
                break
        else:
            raise ValueError("Directional logistic line search failed.")
    else:
        raise ValueError("Directional logistic fit failed to converge.")
    return dict(features=list(features), ridge=ridge, mean=mean.tolist(), scale=scale.tolist(),
                intercept=float(coef[0]), weights=coef[1:].tolist())


def probabilities(rows, model):
    z = (matrix(rows, model["features"]) - model["mean"]) / model["scale"]
    return sigmoid(model["intercept"] + z @ model["weights"])


def classification(y, pred):
    tp, tn = int(sum(pred & (y == 1))), int(sum((~pred) & (y == 0)))
    n_up, n_down = int(sum(y)), int(len(y)-sum(y))
    ba = (tp/n_up + tn/n_down)/2 if n_up and n_down else None
    return dict(correct=tp+tn, accuracy=(tp+tn)/len(y), balanced_accuracy=ba,
                up_correct=tp, down_correct=tn, predicted_up=int(sum(pred)),
                up_recall=tp/n_up if n_up else None, down_recall=tn/n_down if n_down else None)


def proper(y, p):
    p = np.clip(p, 1e-12, 1-1e-12)
    return {"brier": float(np.mean((p-y)**2)),
            "log_loss": float(-np.mean(y*np.log(p) + (1-y)*np.log1p(-p)))}


def select_model(rows, groups):
    scores = []
    for fields in groups:
        for ridge in RIDGES:
            actual, probability = [], []
            for start, end in FOLDS:
                train = [r for r in rows if r["next_date"] < start]
                valid = [r for r in rows if start <= r["date"] and r["next_date"] <= end]
                if not train or not valid:
                    raise ValueError(f"Empty chronological fold starting {start}")
                m = fit_logit(train, fields, ridge)
                probability.extend(probabilities(valid, m))
                actual.extend(r["up"] for r in valid)
            y, p = np.array(actual), np.array(probability)
            scores.append({"features": list(fields), "ridge": ridge, "n": len(y),
                           **classification(y, p >= 0.5), **proper(y, p)})
    best = min(scores, key=lambda s: (-s["balanced_accuracy"], s["log_loss"], -s["ridge"]))
    return fit_logit(rows, best["features"], best["ridge"]), scores


def training_profile(rows):
    if any(r["date"] < TRAIN_START or r["next_date"] > TRAIN_END for r in rows):
        raise ValueError("A training label falls outside the fixed development period.")
    v3, cv = select_model(rows, (SMILE, FAST, JOINT))
    black, black_cv = select_model(rows, (("black_logit",),))
    return {"training_start": TRAIN_START, "training_end": TRAIN_END, "n_train": len(rows),
            "latest_training_outcome": max(r["next_date"] for r in rows),
            "training_up_frequency": sum(r["up"] for r in rows)/len(rows),
            "threshold": 0.5, "v3_direction": v3, "black_calibrated": black,
            "folds": FOLDS, "v3_validation": cv, "calibrated_black_validation": black_cv}


def fit(args, out):
    rows, counts = labeled(args.data, TRAIN_START, TRAIN_END)
    model = training_profile(rows)
    model["training_counts"] = counts
    model["training_features_sha256"] = hashlib.sha256((args.data/"features.csv").read_bytes()).hexdigest()
    model["training_outcomes_sha256"] = hashlib.sha256((args.data/"outcomes.csv").read_bytes()).hexdigest()
    data.dump_json(out / "profile.json", model)
    print(f"Fitted through {model['latest_training_outcome']} on {len(rows)} nonflat TX sessions.")


def forecast_all(rows, model):
    if any(row["date"] <= model["training_end"] for row in rows):
        raise ValueError("A forecast date overlaps the model's development period.")
    prior = model["training_up_frequency"]
    p = {"v3_direction": probabilities(rows, model["v3_direction"]),
         "black_76": np.array([float(r["black_up"]) for r in rows]),
         "black_calibrated": probabilities(rows, model["black_calibrated"]),
         "v3_risk_neutral": np.array([float(r["smile_up"]) for r in rows]),
         "training_frequency": np.full(len(rows), prior)}
    hard = {k: v >= 0.5 for k, v in p.items()}
    hard["always_up"] = np.ones(len(rows), dtype=bool)
    hard["persistence"] = np.array([float(r["previous_move"]) > 0 if float(r["previous_move"]) != 0
                                    else prior >= 0.5 for r in rows])
    return p, hard


def paired_intervals(y, hard):
    rng = np.random.default_rng(SEED)
    count = len(y)
    block = min(BLOCK, count)
    starts = rng.integers(count, size=(RESAMPLES, math.ceil(count/block)))
    idx = ((starts[:, :, None] + np.arange(block)) % count).reshape(RESAMPLES, -1)[:, :count]
    wins = (hard["v3_direction"] == y).astype(float)
    result = {}
    for name, pred in hard.items():
        if name != "v3_direction":
            diff = wins-(pred == y)
            interval = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
            result[name] = {"accuracy_difference": float(np.mean(diff)), "ci95": interval.tolist()}
    return result


def evaluate(args, out):
    model = json.loads(args.profile.read_bytes())
    rows, counts = labeled(args.data, TEST_START, TEST_END)
    if not rows:
        raise ValueError("No eligible test observations.")
    y = np.array([r["up"] for r in rows])
    ps, hard = forecast_all(rows, model)
    scores = {k: {**classification(y, hard[k]), **(proper(y, ps[k]) if k in ps else {})}
              for k in MODELS}
    by_month = {}
    months = np.array([r["date"][:7] for r in rows])
    for month in sorted(set(months)):
        mask = months == month
        by_month[str(month)] = {"n": int(sum(mask)), "up": int(sum(y[mask])),
                                "correct": {k: int(sum(hard[k][mask] == y[mask])) for k in MODELS}}
    report = {"test_start": TEST_START, "test_end": TEST_END, "first_origin": rows[0]["date"],
              "last_outcome": rows[-1]["next_date"], "n": len(y), "outcomes": counts,
              "volatility_sources": dict(Counter(r["vol_source"] for r in rows)),
              "profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest(), "metrics": scores,
              "paired_accuracy": paired_intervals(y, hard), "bootstrap": {"block": BLOCK, "resamples": RESAMPLES,
                                                                           "seed": SEED},
              "by_month": by_month}
    data.dump_json(out / "summary.json", report)
    ledger = []
    for i, row in enumerate(rows):
        r = {k: row[k] for k in ("date", "contract", "close", "vol_source", "next_date", "next_close", "up")}
        r.update({k + "_up_probability": format(float(p[i]), ".12g") for k, p in ps.items()})
        r.update({k + "_call": "up" if pred[i] else "down" for k, pred in hard.items()})
        ledger.append(r)
    data.dump_csv(out / "forecasts.csv", list(ledger[0]), ledger)
    print(json.dumps({"n": len(rows), "metrics": scores}, indent=2))


def predict(args):
    asof = args.as_of.isoformat()
    # The single-date forecast reads only features. It works without an outcomes file.
    rows = [r for r in records(args.data / "features.csv") if r["date"] == asof]
    if len(rows) != 1:
        raise ValueError(f"Expected one eligible TX contract at {asof}, found {len(rows)}.")
    model = json.loads(args.profile.read_bytes())
    p, hard = forecast_all(rows, model)
    row = rows[0]
    print(json.dumps({"as_of": asof, "contract": row["contract"], "entry_close": float(row["close"]),
                      "up_probability": float(p["v3_direction"][0]),
                      "direction": "up" if hard["v3_direction"][0] else "down",
                      "black_risk_neutral_up_probability": float(p["black_76"][0])}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Download or verify raw sources and compute as-of features.")
    prep.add_argument("--start", type=date.fromisoformat, required=True)
    prep.add_argument("--end", type=date.fromisoformat, required=True)
    prep.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    prep.add_argument("--threads", type=int, default=0)
    prep.add_argument("--arch", type=int, default=86)
    prep.add_argument("--nvcc")
    prep.add_argument("--cache", type=Path, default=Path("cache/tx-direction"))
    prep.add_argument("--offline", action="store_true")
    for cmd, desc in (("fit", "Select and freeze coefficients on development data."),
                      ("evaluate", "Score the fixed historical test period."),
                      ("predict", "Issue one forecast using only information at the specified close.")):
        p = sub.add_parser(cmd, help=desc)
        p.add_argument("--data", type=Path, required=True)
        if cmd != "fit":
            p.add_argument("--profile", type=Path, required=True)
        if cmd == "predict":
            p.add_argument("--as-of", type=date.fromisoformat, required=True)
        else:
            p.add_argument("--out", required=True, type=Path)
    prep.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "predict":
        predict(args)
        return
    dest = args.out.resolve()
    if dest.exists():
        parser.error(f"Output directory already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as parent:
        staging = Path(parent)/"output"
        staging.mkdir()
        {"prepare": data.prepare, "fit": fit, "evaluate": evaluate}[args.command](args, staging)
        staging.rename(dest)


if __name__ == "__main__":
    main()
