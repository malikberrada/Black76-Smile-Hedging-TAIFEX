"""Fit and select a close-to-close TX score relative to two published Black controls."""
from datetime import date
from itertools import product
import math

import numpy as np

from scripts import tx_direction_joint as joint, tx_direction_two_sided as both


# Every family sees the model's own option probability. Market features are common to both models.
OPTION = ("option_rank", "option_change", "option_level", "option_excess")
BASIS = ("cash_basis", "cash_level", "basis_change", "cash_shock", "curve", "parity_gap")
TAPE = ("move", "intraday", "overnight", "close_location", "momentum_5", "momentum_20", "cash_move")
FLOW = ("volume_imbalance", "wing_imbalance", "flow_shock", "wing_shock", "flow_curve", "wing_curve")
CYCLE = ("weekday_sin", "weekday_cos", "month_phase_sin", "month_phase_cos", "year_sin", "year_cos")
SLOW = ("option_mean", "basis_mean", "move_mean", "flow_mean", "wing_mean", "curve_mean", "vol_mean")
GATES = ("signal_basis", "signal_flow", "signal_wing", "signal_move", "signal_vol", "basis_flow",
         "basis_vol", "flow_vol", "wing_vol", "vol_move", "flow_move", "overnight_location")
CURVES = ("abs_move", "abs_basis", "abs_signal", "abs_flow", "abs_wing", "abs_gap", "abs_location")
GROUPS = {
    "option_probability": OPTION,
    "option_volume": OPTION + ("volume_imbalance", "flow_shock"),
    "option_skew": OPTION + ("wing_imbalance", "parity_gap", "wing_shock"),
    "cash_and_carry": OPTION + ("cash_basis", "relative", "cash_move"),
    "option_basis": OPTION + BASIS,
    "option_flow": OPTION + FLOW,
    "price_reversal": OPTION + TAPE + ("cash_basis", "relative", "recent_price"),
    "term_structure": OPTION + BASIS + SLOW + CYCLE,
    "positioning": OPTION + FLOW + SLOW + ("cash_basis", "basis_change", "curve", "log_vol"),
    "interactions": OPTION + BASIS + FLOW + GATES,
    "price_and_flow": OPTION + TAPE + FLOW + SLOW + CYCLE,
    "nonlinear": OPTION + BASIS + TAPE + FLOW + SLOW + GATES + CURVES + CYCLE,
}
FEATURES = tuple(dict.fromkeys(k for group in GROUPS.values() for k in group))
COLUMNS = {name: np.array([FEATURES.index(k) for k in fields]) for name, fields in GROUPS.items()}
# Quantiles are applied to scores from the selected fitting window.
QUANTILES = tuple(round(.40 + .025 * i, 3) for i in range(11))
WINDOWS = (252, 630, 1260)
PENALTIES = (.15, 1.)
SPECS = tuple(product(GROUPS, WINDOWS, PENALTIES))
KEYS = ("v3_direction", "black_matched")
FOLDS = (("2020-01-01", "2020-06-30"), ("2020-07-01", "2020-12-31"),
         ("2021-01-01", "2021-06-30"), ("2021-07-01", "2021-12-31"),
         ("2022-01-01", "2022-06-30"), ("2022-07-01", "2022-10-31"))


def vector(row, signal):
    x = dict(zip(joint.NAMES, row["joint_x"], strict=True))
    own, change = ("smile_logit", "smile_shock") if signal == "smile" else ("black_signal", "black_shock")
    black = float(row["black_up"])
    black_logit = math.log(black / (1 - black))
    logit = float(row["smile_logit"]) if signal == "smile" else black_logit
    day = date.fromisoformat(row["date"])
    month_phase = 2 * math.pi * (day.day - 1) / 31
    year_phase = 2 * math.pi * (day.month - 1) / 12
    past = row["joint_past"][-10:]
    mean = np.mean(past, axis=0) if past else np.zeros(len(joint.NAMES))
    rank = x[own]
    flow, wing, vol = (x[k] for k in ("volume_imbalance", "wing_imbalance", "log_vol"))
    x.update(option_rank=rank, option_change=x[change], option_level=math.tanh(8 * logit),
             option_excess=math.tanh(8 * (logit - black_logit)) if row["vol_source"] == "option_slice" else 0.,
             month_phase_sin=math.sin(month_phase), month_phase_cos=math.cos(month_phase),
             year_sin=math.sin(year_phase), year_cos=math.cos(year_phase),
             signal_basis=rank*x["cash_basis"], signal_flow=rank*flow, signal_wing=rank*wing,
             signal_move=rank*x["move"], signal_vol=rank*vol, basis_vol=x["cash_basis"]*vol,
             flow_vol=flow*vol, wing_vol=wing*vol, flow_move=flow*x["move"],
             overnight_location=x["overnight"]*x["close_location"], abs_signal=abs(rank),
             abs_flow=abs(flow), abs_wing=abs(wing), abs_gap=abs(x["overnight"]), abs_location=abs(x["close_location"]))
    for name, key in zip(SLOW, (own, "cash_basis", "move", "volume_imbalance", "wing_imbalance", "curve", "log_vol"), strict=True):
        x[name] = mean[joint.INDEX[key]]
    return [x[k] for k in FEATURES]


def matrix(rows, signal):
    if signal not in ("smile", "black"):
        raise ValueError("Unknown option signal")
    x = np.array([vector(r, signal) for r in rows], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite direction input")
    return x


def fit_score(x, y, spec):
    group, window, penalty = spec
    a = x[-window:, COLUMNS[group]]
    target = y[-window:]
    n_up = int(target.sum())
    n_down = len(target) - n_up
    if min(n_up, n_down) < 2:
        raise ValueError("Insufficient training outcomes in either class")
    weight = np.where(target, .5 / n_up, .5 / n_down)
    center = weight @ a
    a = a - center
    scale = np.maximum(np.sqrt(weight @ (a*a)), .05)
    a /= scale
    cov = a.T @ (weight[:, None]*a)
    coef = np.linalg.solve(cov + penalty*np.eye(len(center)), a.T @ (weight*(2*target.astype(float)-1)))
    coef /= scale
    fitted = dict(group=group, window=window, penalty=penalty, weights=coef.tolist())
    # Centering subtracts the same constant from the score and all its cutoffs.
    scores = x[-window:, COLUMNS[group]] @ coef
    return fitted, np.quantile(scores, QUANTILES)


def candidates(x, y, forward):
    decisions = []
    for spec in SPECS:
        fitted, cuts = fit_score(x, y, spec)
        score = forward[:, COLUMNS[spec[0]]] @ fitted["weights"]
        decisions.append(score[:, None] >= cuts[None, :])
    return np.stack(decisions, axis=1)


def actual(rows):
    dates = [r["date"] for r in rows]
    if dates != sorted(set(dates)) or not dates or any(r["next_date"] <= r["date"] for r in rows):
        raise ValueError("Expected unique chronological forecast origins with forward targets")
    return np.array([r["up"] for r in rows], dtype=bool)


def black_calls(rows, published):
    return {k: both.scores(rows, published[k]) >= published[k]["cutoff"] for k in joint.BLACK}


def evidence(grid, y, controls):
    if min(int(y.sum()), int((~y).sum())) == 0:
        raise ValueError("Both directions required for model selection")
    return dict(hits_up=grid[y].sum(axis=0), hits_down=(~grid[~y]).sum(axis=0), n_up=int(y.sum()),
                n_down=int((~y).sum()), black_up=np.array([h[y].sum() for h in controls.values()]),
                black_down=np.array([(~h[~y]).sum() for h in controls.values()]))


def combine(evidence_blocks):
    return {k: sum(block[k] for block in evidence_blocks) for k in evidence_blocks[0]}


def select(block):
    u = (block["hits_up"] - np.max(block["black_up"])) / block["n_up"]
    d = (block["hits_down"] - np.max(block["black_down"])) / block["n_down"]
    def order(pair):
        i, j = pair
        group, window, penalty = SPECS[i]
        return (min(u[i,j], d[i,j]), u[i,j]+d[i,j], block["hits_up"][i,j]+block["hits_down"][i,j],
                -len(GROUPS[group]), penalty, window, -abs(QUANTILES[j]-.5))
    return max(product(range(len(SPECS)), range(len(QUANTILES))), key=order)


def freeze(x, y, choice):
    i, j = choice
    model, cuts = fit_score(x, y, SPECS[i])
    model.update(features=list(GROUPS[model["group"]]), quantile=QUANTILES[j], cutoff=float(cuts[j]))
    return model


def fit(rows, published):
    y = actual(rows)
    start, end = FOLDS[0][0], FOLDS[-1][1]
    if published["training_end"] >= start or rows[-1]["next_date"] > end:
        raise ValueError("Calibration dates exceed the historical deployment cutoff")
    control = black_calls(rows, published)
    profile = dict(objective="refresh", era="additional", training_start=rows[0]["date"], training_end=end,
                   latest_training_outcome=max(r["next_date"] for r in rows), n_train=len(rows),
                   selection_end=end, test_start="2022-11-01", test_end="2024-10-31",
                   black_controls={k: published[k] for k in joint.BLACK})
    blocks = {}
    for key, signal in zip(KEYS, ("smile","black"), strict=True):
        x = matrix(rows, signal)
        parts = []
        for first, last in FOLDS:
            past = np.array([r["next_date"] < first for r in rows])
            test = np.array([first <= r["date"] and r["next_date"] <= last for r in rows])
            if not past.any() or not test.any():
                raise ValueError(f"Missing training or validation period at {first}")
            grid = candidates(x[past], y[past], x[test])
            parts.append(evidence(grid, y[test], {k: v[test] for k, v in control.items()}))
        blocks[key] = combine(parts)
        profile[key] = freeze(x, y, select(blocks[key]))
    return profile, blocks


def fitted_calls(rows, profile):
    calls = {}
    for key, signal in zip(KEYS, ("smile", "black"), strict=True):
        score = profile[key]
        if score["features"] != list(GROUPS[score["group"]]):
            raise ValueError("Incompatible forecast feature order")
        x = matrix(rows, signal)
        calls[key] = x[:, COLUMNS[score["group"]]] @ score["weights"] >= score["cutoff"]
    return calls


def forecast(rows, profile):
    if not rows or min(r["date"] for r in rows) <= max(profile["training_end"], profile["selection_end"]):
        raise ValueError("Forecasts must follow both coefficient fitting and model selection")
    return {**fitted_calls(rows, profile), **black_calls(rows, profile["black_controls"]),
            "always_up": np.ones(len(rows), dtype=bool)}


def quarter_start(day):
    """Quarterly refits anchored to the first November deployment (Nov, Feb, May, Aug)."""
    current = date.fromisoformat(day)
    index = current.year * 12 + current.month - 1
    year, month = divmod(index - (current.month - 11) % 3, 12)
    return date(year, month + 1, 1).isoformat()


def evaluate_selection(training, target, base, validation):
    """Three declared policies. Only the retrospective policy selects on the whole target."""
    y, realized = actual(training), actual(target)
    cutoff = base["training_end"]
    if max(r["next_date"] for r in training) > cutoff or min(r["date"] for r in target) <= cutoff:
        raise ValueError("Training and target overlap")
    controls = black_calls(target, base["black_controls"])
    target_end = max(r["next_date"] for r in target)
    chosen = {**base, "selection_end": target_end}
    retrospective, quarterly = {}, {}
    history = []
    starts = np.array([quarter_start(r["date"]) for r in target])
    settled = np.array([r["next_date"] for r in target])
    for key, signal in zip(KEYS, ("smile", "black"), strict=True):
        x, xt = matrix(training, signal), matrix(target, signal)
        fixed_grid = candidates(x, y, xt)
        block = evidence(fixed_grid, realized, controls)
        pick = select(block)
        chosen[key] = freeze(x, y, pick)
        retrospective[key] = fixed_grid[:, pick[0], pick[1]]
        pieces = [validation[key]]
        calls = np.zeros(len(target), dtype=bool)
        for start in sorted(set(starts)):
            test = starts == start
            past = settled < start
            fit_x = np.concatenate((x, xt[past]), axis=0)
            fit_y = np.concatenate((y, realized[past]))
            choice = select(combine(pieces))
            grid = candidates(fit_x, fit_y, xt[test])
            calls[test] = grid[:, choice[0], choice[1]]
            history.append(dict(rule=key, start=start, last_fit_outcome=max([cutoff, *settled[past]]),
                                group=SPECS[choice[0]][0], window=SPECS[choice[0]][1],
                                penalty=SPECS[choice[0]][2], quantile=QUANTILES[choice[1]]))
            inside = test & (np.array([quarter_start(d) for d in settled]) == start)
            if inside.any():
                pieces.append(evidence(grid[inside[test]], realized[inside], {k: v[inside] for k,v in controls.items()}))
        quarterly[key] = calls
    return chosen, retrospective, quarterly, history
