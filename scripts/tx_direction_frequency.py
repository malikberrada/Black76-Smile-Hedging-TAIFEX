"""Preserve the frequency of up calls while choosing which sessions receive them."""

import argparse
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import tx_direction as original, tx_direction_data as data, tx_direction_sessions as sessions
from scripts import tx_direction_snapshots as snapshots, tx_session_signals as signals

# Penalty is measured in forecast-score units per excess up call. The limit applies to all issued dates.
LIMITS = (1, 3, 6)
PENALTIES = (0.04, 0.12)
OFFSETS = (-0.08, 0.0, 0.08)
ANCHORS = {
    "single": ("black_accuracy",),
    "context": ("black_context",),
    "both": ("black_accuracy", "black_context"),
}


def target_share(controls, name):
    return np.mean([controls[k] for k in ANCHORS[name]], axis=0)


def track(scores, targets, cutoff, penalty, limit):
    """All state updates use current forecasts and can be performed before the next close."""
    if len(scores) != len(targets) or penalty < 0 or limit < 1:
        raise ValueError("Invalid TX frequency tracker inputs")
    out = np.empty(len(scores), dtype=bool)
    excess = 0.0
    for i, (s, expected) in enumerate(zip(scores, targets, strict=True)):
        up = s >= cutoff + penalty * excess
        if excess + 1 - expected > limit:
            up = False
        elif excess - expected < -limit:
            up = True
        out[i] = up
        excess += float(up) - expected
    return out


def fit(previous, rows, labels, matrix):
    if any(row["date"] > sessions.END for row in rows) or any(
        row["next_date"] > sessions.END for row in labels.values()
    ):
        raise ValueError("Frequency calibration must finish before the subsequent TX window")
    if max(previous["training_end"], previous["latest_outcome"]) > sessions.END:
        raise ValueError("The direction score must precede the forecast window")
    blocks = sessions.validation(rows, labels, matrix, full_sessions=True)
    output = {}
    for signal, model in previous["models"].items():
        ids = [
            sessions.SPECS.index((c["rules"][0]["group"], c["rules"][0]["curved"])) for c in model["components"]
        ]
        output[signal] = {}
        for anchor in ANCHORS:
            setting = model["thresholds"]["single" if anchor == "single" else "both"]
            prepared = []
            for y, controls, ranks, valid in blocks:
                z = sessions.gated_score(
                    ranks[signal][:, ids].mean(axis=1),
                    controls,
                    setting["single_weight"],
                    setting["context_weight"],
                )
                prepared.append((y, valid, z, target_share(controls, anchor), controls))
            names = ANCHORS[anchor]

            def result(parts, pars):
                gains = np.zeros((len(names), 2))
                sizes = np.zeros(2)
                for y, valid, z, expected, controls in parts:
                    call = track(z, expected, *pars)
                    up, down = valid & y, valid & ~y
                    sizes += [up.sum(), down.sum()]
                    for i, name in enumerate(names):
                        baseline = controls[name]
                        gains[i] += [
                            (call[up].sum() - baseline[up].sum()),
                            ((~call[down]).sum() - (~baseline[down]).sum()),
                        ]
                return gains.min(axis=0) / sizes

            best = None
            for limit, penalty, offset in product(LIMITS, PENALTIES, OFFSETS):
                pars = (setting["quantile"] + offset, penalty, limit)
                gain = 0.5 * (result(prepared, pars) + result(prepared[-4:], pars))
                order = (min(gain), sum(gain), -limit, -abs(offset), -penalty)
                if best is None or order > best[0]:
                    best = (order, dict(cutoff=pars[0], penalty=penalty, limit=limit))
            output[signal][anchor] = best[1]
    return dict(
        deployment_start="2024-11-01",
        training_end=sessions.END,
        latest_outcome=previous["latest_outcome"],
        settings=output,
    )


def forecast(rows, matrix, profile, frequency):
    if profile["feature_order"] != list(sessions.NAMES):
        raise ValueError("Unrecognized TX session feature order")
    origin = np.array([r["date"] >= frequency["deployment_start"] for r in rows])
    if not origin.any() or frequency["deployment_start"] <= max(
        profile["training_end"], frequency["training_end"]
    ):
        raise ValueError("Frequency forecasts must start after calibration")
    controls = sessions.benchmark(None, rows, profile["black_controls"])
    dates = [r["date"] for r in rows]
    if dates != sorted(set(dates)) or dates[int(np.flatnonzero(origin)[0])] != frequency["deployment_start"]:
        raise ValueError("Supply the chronological session history from the tracker deployment date")
    current = {k: h[origin] for k, h in controls.items()}
    output = {}
    for signal, model in profile["models"].items():
        p = sessions.component_ranks(matrix[signal], model)[origin]
        for anchor, params in frequency["settings"][signal].items():
            setting = model["thresholds"]["single" if anchor == "single" else "both"]
            z = sessions.gated_score(p, current, setting["single_weight"], setting["context_weight"])
            output[signal + "_frequency_" + anchor] = track(z, target_share(current, anchor), **params)
    return origin, output


REFERENCE = data.ROOT / "reference" / "tx_direction_sessions"


def predict(folder, extra, day, profile, frequency):
    if day < frequency["deployment_start"]:
        raise ValueError("Prediction must follow the October 2024 calibration")
    rows, matrix = sessions.design(folder, extra, day)
    if not rows or rows[-1]["date"] != day:
        raise ValueError(f"No TX forecast origin on {day}")
    _, hard = forecast(rows, matrix, profile, frequency)
    published = sessions.benchmark(None, [rows[-1]], profile["black_controls"])
    return {
        "date": day,
        "contract": rows[-1]["contract"],
        **{k + "_call": "up" if h[-1] else "down" for k, h in {**published, **hard}.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Issue one TX direction forecast from the fitted frequency rule."
    )
    parser.add_argument("--as-of", required=True, help="ISO regular-session origin")
    parser.add_argument(
        "--data", type=Path, help="Dated TX features and market_signals.csv including deployment history"
    )
    parser.add_argument(
        "--sessions", type=Path, help="Session feature CSV. Defaults to the published subsequent panel."
    )
    args = parser.parse_args()
    profile = json.loads((REFERENCE / "profile.json").read_bytes())
    frequency = json.loads((REFERENCE / "frequency.json").read_bytes())
    extra = original.records(args.sessions) if args.sessions else signals.bundled("subsequent.csv")
    with TemporaryDirectory() as tmp:
        folder = args.data
        if folder is None:
            snapshots.unpack(
                "recent", Path(tmp), splits=("test",), files=("features.csv", "market_signals.csv")
            )
            folder = Path(tmp) / "test"
        print(json.dumps(predict(folder, extra, args.as_of, profile, frequency), indent=2))
