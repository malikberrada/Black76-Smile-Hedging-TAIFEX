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
    if not dates or dates != sorted(set(dates)) or any(r["next_date"] <= r["date"] for r in rows):
        raise ValueError("Expected unique chronological forecast origins with forward targets")
    labels = [int(r["up"]) for r in rows]
    if not set(labels) <= {0, 1}:
        raise ValueError("Expected binary movement labels")
    return np.asarray(labels, dtype=bool)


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
    if published["training_end"] >= start or max(r["next_date"] for r in rows) > end:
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
    calls = blend_calls(rows, profile) if profile["objective"] == "refresh_blend" else fitted_calls(rows, profile)
    return {**calls, **black_calls(rows, profile["black_controls"]),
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
    settled_quarters = np.array([quarter_start(d) for d in settled])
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
            inside = test & (settled_quarters == start)
            if inside.any():
                pieces.append(evidence(grid[inside[test]], realized[inside], {k: v[inside] for k,v in controls.items()}))
        quarterly[key] = calls
    return chosen, retrospective, quarterly, history


# Incremental smile corrections are in units of one standard deviation of the anchor score.
# The zero correction is the exact flat-Black ablation.
SMILE_TERMS = {
    "level": ("option_level", "option_excess"),
    "changes": ("option_rank", "option_change", "option_level", "option_excess", "option_mean"),
    "conditional": ("option_rank", "option_change", "option_level", "option_excess", "option_mean",
                    "signal_basis", "signal_flow", "signal_wing", "signal_move", "signal_vol", "abs_signal"),
}
OVERLAYS = tuple(product(SMILE_TERMS, (.125, .25, .5, 1.), (.5, 1.)))  # group, correction size, gate width


def correction_fit(xb, xs, y, available, anchor, terms):
    """Learn the smile's contribution to the residual after conditioning on the flat score."""
    w = np.asarray(anchor["weights"])
    n = min(len(y), anchor["window"])
    cols = COLUMNS[anchor["group"]]
    scores = xb[-n:, cols] @ w
    sd = max(float(scores.std()), 1e-8)
    z = (scores - anchor["cutoff"]) / sd
    ids = [FEATURES.index(k) for k in SMILE_TERMS[terms]]
    delta = (xs[-n:, ids] - xb[-n:, ids])[available[-n:]]
    target = y[-n:][available[-n:]]
    z = z[available[-n:]]
    if min(int(target.sum()), int((~target).sum())) < 2:
        raise ValueError("The smile correction needs quotes in both training classes")
    weight = np.where(target, .5/target.sum(), .5/(~target).sum())
    center = weight @ delta
    std = np.maximum(np.sqrt(weight @ (delta-center)**2), .05)
    a = (delta - center) / std
    residual = 2*target.astype(float)-1 - np.tanh(.5*z)
    cov = a.T @ (weight[:, None]*a)
    coef = np.linalg.solve(cov + np.eye(len(ids)), a.T @ (weight*residual)) / std
    unit = max(float(np.sqrt(weight @ ((delta-center)@coef)**2)), 1e-8)
    return dict(terms=terms, anchor_sd=sd, center=center.tolist(), weights=(coef/unit).tolist())


def correction_scores(xb, xs, available, anchor, rule):
    z = (xb[:, COLUMNS[anchor["group"]]] @ anchor["weights"] - anchor["cutoff"]) / rule["anchor_sd"]
    ids = [FEATURES.index(k) for k in SMILE_TERMS[rule["terms"]]]
    h = ((xs[:, ids]-xb[:, ids]) - rule["center"]) @ rule["weights"]
    return z, np.where(available, np.clip(h, -2., 2.), 0.)


def correction_grid(train, future, y, anchor):
    xb, xs, available = train
    scores, fitted = [], {}
    flat = future[0][:, COLUMNS[anchor["group"]]] @ anchor["weights"] >= anchor["cutoff"]
    scores.append(flat)
    for terms in SMILE_TERMS:
        rule = correction_fit(xb, xs, y, available, anchor, terms)
        fitted[terms] = rule
        z, h = correction_scores(*future, anchor, rule)
        for _, size, width in (item for item in OVERLAYS if item[0] == terms):
            scores.append(z + size*np.exp(-.5*(z/width)**2)*h >= 0)
    return np.stack(scores, axis=1), fitted


def surfaces(rows):
    return matrix(rows, "black"), matrix(rows, "smile"), np.array([r["vol_source"]=="option_slice" for r in rows])


def pick_correction(block):
    u = (block["hits_up"] - max(block["black_up"])) / block["n_up"]
    d = (block["hits_down"] - max(block["black_down"])) / block["n_down"]
    return max(range(len(u)), key=lambda i: (min(u[i],d[i]), u[i]+d[i], block["hits_up"][i]+block["hits_down"][i], -i))


def overlay_study(training, target, before, selected):
    """Select an overlay by pre-2022 folds and, separately, on the requested 479 outcomes."""
    y, actual_target = actual(training), actual(target)
    if max(r["next_date"] for r in training) > before["training_end"] or min(r["date"] for r in target) <= before["selection_end"]:
        raise ValueError("Calibration overlaps deployment")
    train, forward = surfaces(training), surfaces(target)
    controls = black_calls(training, before["black_controls"])
    target_controls = black_calls(target, before["black_controls"])
    spec = before["black_matched"]
    i = SPECS.index((spec["group"], spec["window"], spec["penalty"]))
    j = QUANTILES.index(spec["quantile"])
    pieces = []
    for first, last in FOLDS:
        past = np.array([r["next_date"] < first for r in training])
        test = np.array([first <= r["date"] and r["next_date"] <= last for r in training])
        anchor = freeze(train[0][past], y[past], (i,j))
        grid, _ = correction_grid(tuple(x[past] for x in train), tuple(x[test] for x in train), y[past], anchor)
        pieces.append(evidence(grid, y[test], {k: v[test] for k, v in controls.items()}))
    primary_grid, primary_fits = correction_grid(train, forward, y, spec)
    retro_grid, retro_fits = correction_grid(train, forward, y, selected["black_matched"])
    historic = evidence(retro_grid, actual_target, target_controls)
    profiles, calls = {}, {}
    for name, profile, index, grid, fits in (
            ("before", before, pick_correction(combine(pieces)), primary_grid, primary_fits),
            ("selected", selected, pick_correction(historic), retro_grid, retro_fits)):
        if index:
            terms, size, width = OVERLAYS[index-1]
            correction = {**fits[terms], "size":size, "width":width}
        else:
            correction = None
        profiles[name] = {**profile, "objective":"smile_correction", "correction":correction}
        calls[name] = grid[:, index]
    return profiles, calls


def overlay_calls(rows, profile):
    xb, xs, available = surfaces(rows)
    anchor, rule = profile["black_matched"], profile["correction"]
    flat = xb[:, COLUMNS[anchor["group"]]] @ anchor["weights"] >= anchor["cutoff"]
    if rule is None:
        return flat, flat
    z, h = correction_scores(xb, xs, available, anchor, rule)
    return z + rule["size"]*np.exp(-.5*(z/rule["width"])**2)*h >= 0, flat


MIX = (0., .125, .25, .5, .75, 1.)


def ordered_choice(block, excluded=None):
    """Choose the best score with a different set of coefficients from the anchor."""
    if excluded is None:
        return select(block)
    allowed = np.array([s != excluded for s in SPECS])
    copy = dict(block)
    for k in ("hits_up", "hits_down"):
        copy[k] = block[k].copy()
        copy[k][~allowed] = -max(block["n_up"], block["n_down"])*4
    return select(copy)


def calibrated_margin(x, model):
    if model["features"] != list(GROUPS[model["group"]]) or not math.isfinite(model["scale"]) or model["scale"] <= 0:
        raise ValueError("Invalid score scale or feature order")
    return (x[:, COLUMNS[model["group"]]] @ model["weights"] - model["cutoff"]) / model["scale"]


def standardized_score(x, y, choice):
    model = freeze(x, y, choice)
    values = x[-model["window"]:, COLUMNS[model["group"]]] @ model["weights"]
    model["scale"] = max(float(values.std()), 1e-8)
    return model


def mix_cut(z, y, controls):
    """Rank all distinct interior cuts; use the midpoint between adjacent score values."""
    ids = np.argsort(z, kind="stable")
    a, b = z[ids], y[ids].astype(int)
    changes = np.flatnonzero(np.diff(a)>1.e-12)
    if not len(changes):
        raise ValueError("Need distinct calibration scores")
    end = np.cumsum(b)[changes]
    up, down = b.sum()-end, changes+1-end
    cu = max(int(h[y].sum()) for h in controls.values())
    cd = max(int((~h[~y]).sum()) for h in controls.values())
    u, d = (up-cu)/int(b.sum()), (down-cd)/(len(b)-int(b.sum()))
    cuts = (a[changes]+a[changes+1])/2
    i = max(range(len(changes)), key=lambda j: (min(u[j],d[j]), u[j]+d[j], up[j]+down[j], -abs(cuts[j])))
    return (min(u[i],d[i]), u[i]+d[i], int(up[i]+down[i])), float(cuts[i])


def select_mix(a, companion, y, controls):
    choices = []
    for weight in MIX:
        scores = (1-weight)*a+weight*companion
        quality, cut = mix_cut(scores, y, controls)
        choices.append(((*quality, -abs(cut), -weight), dict(weight=weight, cutoff=cut)))
    return max(choices, key=lambda v:v[0])[1]


def blend_profile(training, before, blocks, selection=None):
    """Use historical folds or an explicitly declared, already observed calibration window."""
    historical = selection is not None
    y = actual(training)
    if max(r["next_date"] for r in training) > before["training_end"]:
        raise ValueError("Unsettled outcomes in score calibration")
    if historical and (not selection or min(r["date"] for r in selection) <= before["training_end"]):
        raise ValueError("Retrospective selection must follow training")
    xb, xs = matrix(training,"black"), matrix(training,"smile")
    if historical:
        y_select = actual(selection)
        control = black_calls(selection, before["black_controls"])
        xtb, xts = matrix(selection,"black"), matrix(selection,"smile")
        block = {key:evidence(candidates(x,y,xt), y_select, control)
                 for key,x,xt in zip(KEYS,(xs,xb),(xts,xtb),strict=True)}
    else:
        block = blocks
        xtb = xts = None
    anchor_choice = select(block["black_matched"])
    smile_choice = select(block["v3_direction"])
    flat_choice = ordered_choice(block["black_matched"], SPECS[anchor_choice[0]])
    legs = (("anchor",xb,xtb,anchor_choice), ("smile",xs,xts,smile_choice), ("flat",xb,xtb,flat_choice))
    fitted = {k:standardized_score(x,y,pick) for k,x,_,pick in legs}
    if historical:
        margins = {k:calibrated_margin(xt,fitted[k]) for k,_,xt,_ in legs}
        truth, controls = y_select, control
    else:
        chunks, true_chunks = {name:[] for name in fitted}, []
        ctrls = {k:[] for k in joint.BLACK}
        training_controls = black_calls(training, before["black_controls"])
        for first,last in FOLDS:
            past = np.array([r["next_date"]<first for r in training])
            test = np.array([first<=r["date"] and r["next_date"]<=last for r in training])
            true_chunks.append(y[test])
            for k,h in training_controls.items():
                ctrls[k].append(h[test])
            for k,x,_,pick in legs:
                current = standardized_score(x[past],y[past],pick)
                chunks[k].append(calibrated_margin(x[test],current))
        truth, controls = np.concatenate(true_chunks), {k:np.concatenate(v) for k,v in ctrls.items()}
        margins = {k:np.concatenate(v) for k,v in chunks.items()}
    profile = {k:before[k] for k in ("era","training_start","training_end","latest_training_outcome","n_train","test_start","test_end","black_controls")}
    profile.update(objective="refresh_blend", selection_end=max(r["next_date"] for r in selection) if historical else before["training_end"],
                   selection="additional_window" if historical else "prior_folds", legs=fitted,
                   v3_direction=select_mix(margins["anchor"],margins["smile"],truth,controls),
                   black_matched=select_mix(margins["anchor"],margins["flat"],truth,controls))
    if historical:
        profile.update(test_start="2024-11-01", test_end="2026-11-30")
    return profile


def blend_calls(rows, profile):
    xb, xs = matrix(rows,"black"), matrix(rows,"smile")
    anchor = calibrated_margin(xb,profile["legs"]["anchor"])
    calls = {"flat_anchor":anchor>=0.}
    for key,x,leg in (("v3_direction",xs,"smile"), ("black_matched",xb,"flat")):
        margin = calibrated_margin(x,profile["legs"][leg])
        rule = profile[key]
        calls[key] = (1-rule["weight"])*anchor+rule["weight"]*margin >= rule["cutoff"]
    return calls
