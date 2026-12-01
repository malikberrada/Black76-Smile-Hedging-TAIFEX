"""Refit pre-November 2024 TX rules, issue forecasts, then check the following 504 movements."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import tx_direction as original, tx_direction_data as data
from scripts import tx_direction_frequency as frequency, tx_direction_joint as joint
from scripts import tx_direction_optimized as model, tx_direction_sessions as sessions
from scripts import tx_direction_snapshots as snapshots, tx_session_signals as signals
from tests.replay_tx_direction import raw_labels
from tests.replay_tx_direction_accuracy import check_values
from tests.replay_tx_direction_optimized import rebuild
from tests.replay_tx_direction_recall import export_ledgers
from tests.replay_tx_direction_refresh import LATER, TARGET, verify_baseline

REFERENCE = frequency.REFERENCE
UP = "smile_frequency_single"
COMPARISONS = (
    "black_accuracy",
    "black_context",
    "black_frequency_single",
    "previous_v3",
    "previous_matched",
    "always_up",
)


def read(path):
    return json.loads(path.read_bytes())


def load_panels(root, source, cache, offline):
    early, recent = root / "early", root / "recent"
    early.mkdir()
    recent.mkdir()
    if source:
        rebuild("early", early, cache, offline)
        rebuild("recent", recent, cache, offline)
    else:
        snapshots.unpack("early", early)
        # Read the two recent splits separately. Only the first is used for fitting.
        snapshots.unpack("recent", recent, splits=("train",))
    prior = root / "prior"
    prior.mkdir()
    snapshots.join_followup_inputs(early / "test", recent / "train", prior, "2022-08-01", TARGET[0])
    panels = [
        (early / "train", sessions.START, "2019-12-31"),
        (early / "test", "2020-01-01", "2022-10-31"),
        (prior, TARGET[0], sessions.END),
    ]
    return panels, recent


def session_inputs(panels, member, source, cache):
    expected = signals.bundled(member)
    if not source:
        return expected
    by_date = {}
    for folder, _, _ in panels:
        for row in original.records(folder / "features.csv"):
            by_date[row["date"]] = row
    actual = signals.build(by_date.values(), cache, min(by_date), max(by_date))
    if actual != expected:
        raise ValueError(f"Daily TX/TXO measurements differ from {member}")
    return actual


def paired(y, challenger, control):
    """Paired ten-session circular block intervals, retaining both directions within each draw."""
    n = len(y)
    rng = np.random.default_rng(original.SEED)
    starts = rng.integers(n, size=(original.RESAMPLES, (n + original.BLOCK - 1) // original.BLOCK))
    ids = ((starts[:, :, None] + np.arange(original.BLOCK)) % n).reshape(original.RESAMPLES, -1)[:, :n]
    difference = (challenger == y).astype(int) - (control == y).astype(int)
    output = {}
    for label, take in (("all", np.ones(n, dtype=bool)), ("rises", y), ("declines", ~y)):
        denominator = take[ids].sum(axis=1)
        valid = denominator > 0
        rep = (difference * take)[ids].sum(axis=1)[valid] / denominator[valid]
        output[label] = dict(
            gained=int(np.sum(difference[take] > 0)),
            lost=int(np.sum(difference[take] < 0)),
            net=int(difference[take].sum()),
            rate_difference=float(difference[take].mean()),
            ci95=np.quantile(rep, [0.025, 0.975]).tolist(),
        )
    return output


def score(root, test, extra, profile, frequency_profile, cache=None):
    first, last = LATER
    observations, matrix = sessions.design(test, extra, last)
    include, tracked = frequency.forecast(observations, matrix, profile, frequency_profile)
    dates = [r["date"] for r, keep in zip(observations, include, strict=True) if keep]
    absolute = sessions.calls(observations, matrix, profile)
    issued = {**{k: h[include] for k, h in absolute.items()}, **tracked}
    # The state advances on every origin including flat/pending dates, before outcomes are joined.
    rows, counts = model.sample(test, test, first, last, joint_features=True)
    index = {day: i for i, day in enumerate(dates)}
    keep = [index[r["date"]] for r in rows]
    calls = {k: h[keep] for k, h in issued.items()}
    previous = read(REFERENCE.parent / "tx_direction_refresh" / "blend_selected.json")
    old = model.forecast(rows, previous)
    calls.update(
        previous_v3=old["v3_direction"], previous_matched=old["black_matched"], always_up=old["always_up"]
    )
    legacy = read(REFERENCE.parent / "tx_direction_joint" / "results.json")["periods"]["recent"][
        "forecast_sha256"
    ]
    baseline, hard = verify_baseline(root / "published.csv", rows, "recent", legacy)
    for name in joint.BLACK:
        if not np.array_equal(calls[name], hard[name]):
            raise ValueError(f"Published {name} calls differ")
    ledger = model.direction_ledger(rows, calls)
    for a, b in zip(ledger, baseline, strict=True):
        if any(a[k] != b[k] for k in ("date", "contract", "close", "next_date", "next_close", "up")):
            raise ValueError(f"Underlying movement differs at {a['date']}")
    path = root / "subsequent_forecasts.csv"
    data.dump_csv(path, list(ledger[0]), ledger)
    y = np.array([bool(r["up"]) for r in rows])
    summary = dict(
        first_origin=dates[0],
        last_scored_origin=rows[-1]["date"],
        last_outcome=rows[-1]["next_date"],
        last_issued_origin=dates[-1],
        issued=len(dates),
        scored=len(y),
        outcomes=counts,
        latest_calibration_outcome=frequency_profile["latest_outcome"],
        original_ledger_sha256=legacy,
        ledger_sha256=snapshots.checksum(path.read_bytes()),
        metrics={k: original.classification(y, h) for k, h in calls.items()},
        paired={k: paired(y, calls[UP], calls[k]) for k in COMPARISONS},
    )
    if cache is not None:
        audit = raw_labels(cache, test, path, first, last, REFERENCE.parent / "tx_direction_sources.json")
        if audit["raw_labels_verified"] != len(y) or audit["missing_forecast_origins"]:
            raise ValueError("Missing movements in the audit of raw TX closes")
    return summary, path


def replay(root, source=False, cache=None, offline=False):
    panels, recent = load_panels(root, source, cache, offline)
    extra = session_inputs(panels, "development.csv", source, cache)
    rows, labels, x = sessions.training_panels(panels, extra)
    controls = read(REFERENCE.parent / "tx_direction_joint" / "recent_profile.json")["black_controls"]
    profile = sessions.fit(rows, labels, x, controls)
    check_values(profile, read(REFERENCE / "profile.json"), "TX session score")
    freq = frequency.fit(profile, rows, labels, x)
    check_values(freq, read(REFERENCE / "frequency.json"), "TX frequency fit")
    if not source:
        snapshots.unpack("recent", recent, splits=("test",))
    test = recent / "test"
    extra = session_inputs([(test, *LATER)], "subsequent.csv", source, cache)
    return score(root, test, extra, profile, freq, cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for the verified daily forecasts and results")
    parser.add_argument(
        "--from-exchange",
        action="store_true",
        help="Rebuild both periods and session indicators from dated official reports",
    )
    parser.add_argument(
        "--cache", type=Path, help="TAIFEX raw cache for rebuilding or verifying all realized moves"
    )
    parser.add_argument("--offline", action="store_true", help="Use a complete local source cache")
    args = parser.parse_args()
    if args.offline and not args.from_exchange:
        parser.error("--offline applies to --from-exchange")
    cache = args.cache or (Path("cache/tx-direction") if args.from_exchange else None)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        report, ledger = replay(root, args.from_exchange, cache, args.offline)
        check_values(report, read(REFERENCE / "results.json"), "subsequent TX forecasts")
        if snapshots.checksum((REFERENCE / ledger.name).read_bytes()) != report["ledger_sha256"]:
            raise ValueError("Published TX ledger digest differs")
        if args.out:
            summary = root / "results.json"
            data.dump_json(summary, report)
            export_ledgers(args.out, {ledger.name: ledger, summary.name: summary})
        print(
            json.dumps(
                {
                    k: {field: value[field] for field in ("up_correct", "down_correct", "correct")}
                    for k, value in report["metrics"].items()
                },
                indent=2,
            )
        )
