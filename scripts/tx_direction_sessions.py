"""Fit a direction score on chronological TX sessions, with a separate operating point for each comparator objective."""

from collections import deque
from datetime import date

import numpy as np

from scripts import tx_direction as original, tx_direction_balanced as balanced, tx_direction_optimized as model
from scripts import (
    tx_direction_refresh as refresh,
    tx_direction_two_sided as both,
    tx_session_signals as session,
)

START = "2017-07-01"
END = "2024-10-31"
FOLDS = tuple(
    (f"{year}-{start}", f"{year}-{end}")
    for year in range(2020, 2025)
    for start, end in (("01-01", "06-30"), ("07-01", "12-31"))
    if year < 2024 or start == "01-01"
) + (("2024-07-01", END),)
OPTION = ("option_rank", "option_change", "option_level", "option_excess")
TAPE = (
    "cash_basis",
    "relative",
    "move",
    "cash_move",
    "momentum_5",
    "momentum_20",
    "close_location",
    "intraday",
    "overnight",
    "flow_shock",
    "volume_imbalance",
    "wing_imbalance",
)
CARRY = (
    "cash_level",
    "cash_basis",
    "relative",
    "parity_gap",
    "curve",
    "basis_change",
    "volume_imbalance",
    "wing_imbalance",
)
CYCLE = (
    "mon",
    "tue",
    "wed",
    "thu",
    "month_start",
    "month_end",
    "early_month",
    "delivery_week",
    "weekday_sin",
    "weekday_cos",
    "month_phase_sin",
    "month_phase_cos",
    "year_sin",
    "year_cos",
)


def columns(fields):
    return tuple(kind + k for k in fields for kind in ("level_", "rank_"))


NIGHT = columns(
    (
        "night_return",
        "opening_gap",
        "day_return",
        "night_location",
        "day_location",
        "night_range",
        "day_range",
        "night_volume_share",
    )
)
ORDER = columns(
    ("future_mid_gap", "future_spread", "option_forward_gap", "market_volume", "delivery_volume_share")
)
ACTIVITY = columns(
    (
        "monthly_flow",
        "weekly_flow",
        "near_flow",
        "tail_flow",
        "near_premium_flow",
        "tail_premium_flow",
        "night_option_flow",
    )
)
GROUPS = {
    "tape": OPTION + TAPE,
    "carry": OPTION + CARRY,
    "sessions": OPTION + NIGHT,
    "closing_quotes": OPTION + ORDER + CARRY,
    "option_activity": OPTION + ACTIVITY,
    "calendar": OPTION + CYCLE,
    "price_pressure": OPTION + TAPE + NIGHT + ORDER,
    "flow_and_carry": OPTION + ACTIVITY + CARRY,
    "market": OPTION + TAPE + CARRY + NIGHT + ORDER + ACTIVITY + CYCLE,
}
GROUPS = {k: tuple(dict.fromkeys(v)) for k, v in GROUPS.items()}
NAMES = tuple(dict.fromkeys(k for group in GROUPS.values() for k in group))
IDS = {k: np.array([NAMES.index(x) for x in fields]) for k, fields in GROUPS.items()}


def design(folder, additions, last):
    ranked = model.observations(folder, folder, last, joint_features=True)
    inputs = original.keyed(r for r in additions if r["date"] <= last)
    trailing = {k: deque(maxlen=40) for k in session.FIELDS}
    matrices = {"smile": [], "black": []}
    for day, row in ranked.items():
        extra = inputs.get((day, row["contract"]))
        if extra is None:
            raise ValueError(f"Missing TAIFEX session inputs for {day} {row['contract']}")
        common = {}
        for k in session.FIELDS:
            value = float(extra[k])
            if not np.isfinite(value):
                raise ValueError(f"Invalid {k} on {day}")
            common["level_" + k] = value
            common["rank_" + k] = model.previous_rank(value, trailing[k])
        dt = date.fromisoformat(day)
        common.update(
            mon=float(dt.weekday() == 0),
            tue=float(dt.weekday() == 1),
            wed=float(dt.weekday() == 2),
            thu=float(dt.weekday() == 3),
            month_start=float(dt.day <= 3),
            month_end=float(dt.day >= 27),
            early_month=float(dt.day <= 10),
            delivery_week=float(15 <= dt.day <= 21),
        )
        for signal in matrices:
            x = dict(zip(refresh.FEATURES, refresh.vector(row, signal), strict=True))
            x.update(common)
            matrices[signal].append([x[k] for k in NAMES])
    return list(ranked.values()), {k: np.asarray(v) for k, v in matrices.items()}


def fit_rule(x, y, group, window, curved):
    xs, target = x[-window:, IDS[group]], y[-window:]
    if min(target.sum(), (~target).sum()) < 2:
        raise ValueError("Both directions required to fit the TX model")
    center = np.median(xs, axis=0)
    scale = np.maximum(xs.std(axis=0), 0.0001)
    z = np.clip((xs - center) / scale, -3.0, 3.0)
    if curved:
        z = np.column_stack((z, np.abs(z)))
    w = np.where(target, 0.5 / target.sum(), 0.5 / (~target).sum())
    z -= w @ z
    weights = np.linalg.solve(
        z.T @ (w[:, None] * z) + 0.60 * np.eye(z.shape[1]), z.T @ (w * (2.0 * target - 1.0))
    )
    return dict(
        group=group,
        window=window,
        curved=curved,
        center=center.tolist(),
        scale=scale.tolist(),
        weights=weights.tolist(),
    )


def score(x, rule):
    z = np.clip((x[:, IDS[rule["group"]]] - rule["center"]) / rule["scale"], -3.0, 3.0)
    if rule["curved"]:
        z = np.column_stack((z, np.abs(z)))
    return z @ rule["weights"]


WINDOWS = (504, 1008, 2520)
SPECS = tuple((group, curved) for group in GROUPS for curved in (False, True))
QUANTILES = tuple(round(0.22 + 0.02 * i, 2) for i in range(17))


def fit_ensemble(x, y, spec):
    group, curved = spec
    rules = []
    for size in WINDOWS:
        rule = fit_rule(x, y, group, size, curved)
        previous = score(x[-size:], rule)
        # Each fit votes in units of its own training score scale.
        rule["mean"] = float(previous.mean())
        rule["std"] = max(float(previous.std()), 1e-8)
        rules.append(rule)
    return rules


def ensemble_score(x, rules):
    return np.mean([(score(x, r) - r["mean"]) / r["std"] for r in rules], axis=0)


def score_percentile(scores, prior, width=63):
    """Rank each score against earlier scores with 32 pseudo-observations from frozen training quantiles."""
    grid = np.asarray(prior)
    out = np.empty(len(scores))
    history = deque(maxlen=width)
    for i, value in enumerate(np.round(scores, 12)):
        sample = np.asarray(history)
        local = np.count_nonzero(sample < value) + 0.5 * np.count_nonzero(sample == value)
        before = (
            0.5 * (np.searchsorted(grid, value, "left") + np.searchsorted(grid, value, "right")) / len(grid)
        )
        out[i] = (local + 32 * before) / (len(history) + 32)
        history.append(value)
    return out


def benchmark(past, valid, full_profiles=None):
    # The two comparison templates use their published recent feature sets and operating quantiles.
    controls = {}
    if full_profiles is None:
        for name, feats, q in (
            ("black_accuracy", ("black_signal",), 0.35),
            ("black_context", ("black_signal", "cash_basis", "volume_imbalance"), 0.5),
        ):
            m = balanced.train(past, feats, 0.9)
            m["cutoff"] = float(both.cutoff(both.scores(past, m), q))
            controls[name] = m
    else:
        controls = full_profiles
    return {k: both.scores(valid, v) >= v["cutoff"] for k, v in controls.items()}


def training_panels(panels, inputs):
    """Use only labeled movements settled within the declared era. Keep flat sessions in the feature clock."""
    rows, labels = {}, {}
    matrix = {"smile": {}, "black": {}}
    for folder, first, last in panels:
        observed, x = design(folder, inputs, last)
        for i, row in enumerate(observed):
            if first <= row["date"] <= last:
                if row["date"] in rows:
                    raise ValueError(f"Overlapping training panels at {row['date']}")
                rows[row["date"]] = row
                for k in x:
                    matrix[k][row["date"]] = x[k][i]
        resolved, _ = original.labeled(folder, first, last)
        labels.update({r["date"]: r for r in resolved})
    dates = sorted(rows)
    return [rows[d] for d in dates], labels, {k: np.stack([v[d] for d in dates]) for k, v in matrix.items()}


def validation(rows, labels, matrix, *, full_sessions=False):
    dates = np.array([r["date"] for r in rows])
    outcome_dates = np.array([labels[d]["next_date"] if d in labels else "9999" for d in dates])
    y = np.array([bool(labels[d]["up"]) if d in labels else False for d in dates])
    blocks = []
    for first, last in FOLDS:
        past = outcome_dates < first
        valid = (dates >= first) & (outcome_dates <= last)
        window = (dates >= first) & (dates <= last)
        train = [{**rows[i], "up": int(y[i])} for i in np.flatnonzero(past)]
        issued = window if full_sessions else valid
        target = [rows[i] for i in np.flatnonzero(issued)]
        controls = benchmark(train, target)
        ranks = {}
        # Warm up score ranks on the 63 preceding origin observations for every validation period.
        start = max(0, np.flatnonzero(window)[0] - 63)
        last_index = np.flatnonzero(window)[-1] + 1
        indices = np.flatnonzero(issued) - start
        for signal, x in matrix.items():
            columns = []
            for spec in SPECS:
                rules = fit_ensemble(x[past], y[past], spec)
                calibration = ensemble_score(x[past][-504:], rules)
                knots = np.round(np.quantile(calibration, np.linspace(0, 1, 101)), 12)
                s = ensemble_score(x[start:last_index], rules)
                columns.append(score_percentile(s, knots)[indices])
            ranks[signal] = np.column_stack(columns)
        blocks.append(
            (y[issued], controls, ranks, valid[issued]) if full_sessions else (y[valid], controls, ranks)
        )
    return blocks


def auc(y, values):
    # Average ranks at ties, equivalent to the probability of correctly ordering a rise and a decline.
    ranks = np.empty(len(y))
    order = np.argsort(values)
    _, first, counts = np.unique(values[order], return_index=True, return_counts=True)
    ranks[order] = np.repeat(first + (counts + 1) / 2, counts)
    return float((ranks[y].mean() - (y.sum() + 1) / 2) / (~y).sum())


def choose_components(blocks, signal):
    labels = [b[0] for b in blocks]
    scores = [b[2][signal] for b in blocks]

    def skill(ids):
        per_fold = [auc(y, p[:, ids].mean(axis=1)) for y, p in zip(labels, scores, strict=True)]
        return 0.5 * np.average(per_fold, weights=[len(y) for y in labels]) + 0.5 * np.average(
            per_fold[-4:], weights=[len(y) for y in labels[-4:]]
        )

    selected = []
    for _ in range(3):
        groups = {SPECS[i][0] for i in selected}
        candidates = [i for i, s in enumerate(SPECS) if s[0] not in groups]
        chosen = max(candidates, key=lambda i: (skill(selected + [i]), -i))
        if selected and skill(selected + [chosen]) <= skill(selected):
            break
        selected.append(chosen)
    return selected


GATES = (0.0, 0.125, 0.25, 0.5, 0.75)
TARGETS = ("single", "both")


def gated_score(p, controls, single_weight, context_weight):
    return (
        p
        + single_weight * (controls["black_accuracy"].astype(float) - 0.65)
        + context_weight * (controls["black_context"].astype(float) - 0.5)
    )


def select_threshold(blocks, signal, ids, target):
    quantiles = np.asarray(QUANTILES)
    evidence = []
    for y, controls, ranks in blocks:
        evidence.append((y, controls, ranks[signal][:, ids].mean(axis=1)))

    # Pool hits for each individual control before taking the better count in each class.
    def margins(parts, weights):
        up, down = 0, 0
        total_up, total_down = 0, 0
        base_up = np.zeros(2)
        base_down = np.zeros(2)
        for y, c, p in parts:
            values = gated_score(p, c, *weights)
            calls = values[:, None] >= quantiles[None, :]
            up += calls[y].sum(axis=0)
            down += (~calls[~y]).sum(axis=0)
            total_up += y.sum()
            total_down += (~y).sum()
            base_up += [h[y].sum() for h in c.values()]
            base_down += [(~h[~y]).sum() for h in c.values()]
        ref_up = base_up[0] if target == "single" else np.max(base_up)
        ref_down = base_down[0] if target == "single" else np.max(base_down)
        return np.stack(((up - ref_up) / total_up, (down - ref_down) / total_down))

    winner = None
    for a in GATES:
        for b in GATES:
            gains = 0.5 * (margins(evidence, (a, b)) + margins(evidence[-4:], (a, b)))
            for i in range(1, len(quantiles) - 1):
                # Smooth neighboring thresholds to avoid selecting a single fortuitous cutoff.
                smooth = gains[:, i - 1 : i + 2] @ np.array([0.25, 0.5, 0.25])
                key = (min(smooth), sum(smooth), -(a + b), -abs(quantiles[i] - 0.4))
                if winner is None or key > winner[0]:
                    winner = (key, dict(quantile=float(quantiles[i]), single_weight=a, context_weight=b))
    return winner[1]


def fit(rows, labels, matrix, controls):
    if not rows or max(r["date"] for r in rows) > END or max(r["next_date"] for r in labels.values()) > END:
        raise ValueError("The session-direction fit must end by October 2024")
    blocks = validation(rows, labels, matrix)
    dates = [r["date"] for r in rows]
    use = np.array([d in labels for d in dates])
    y = np.array([bool(labels[d]["up"]) for d in dates if d in labels])
    profile = dict(
        training_start=START,
        training_end=END,
        latest_outcome=max(r["next_date"] for r in labels.values()),
        movements=len(y),
        validation_movements=sum(len(b[0]) for b in blocks),
        feature_order=list(NAMES),
        black_controls=controls,
        models={},
    )
    for signal, x in matrix.items():
        ids = choose_components(blocks, signal)
        components = []
        for i in ids:
            rules = fit_ensemble(x[use], y, SPECS[i])
            values = ensemble_score(x[use][-504:], rules)
            components.append(
                dict(rules=rules, knots=np.round(np.quantile(values, np.linspace(0, 1, 101)), 12).tolist())
            )
        profile["models"][signal] = dict(
            components=components, thresholds={k: select_threshold(blocks, signal, ids, k) for k in TARGETS}
        )
    return profile


def component_ranks(x, model):
    ranks = [
        score_percentile(ensemble_score(x, component["rules"]), component["knots"])
        for component in model["components"]
    ]
    return np.mean(ranks, axis=0)


def calls(rows, matrix, profile):
    if profile["feature_order"] != list(NAMES):
        raise ValueError("Unrecognized TX session feature order")
    controls = benchmark(None, rows, profile["black_controls"])
    output = dict(controls)
    for signal, spec in profile["models"].items():
        average = component_ranks(matrix[signal], spec)
        for target, settings in spec["thresholds"].items():
            z = gated_score(average, controls, settings["single_weight"], settings["context_weight"])
            output[signal + "_" + target] = z >= settings["quantile"]
    return output
