"""Select a TX direction forecast against separate upside and downside benchmarks."""
from collections import deque
import math

import numpy as np

from scripts import tx_direction_accuracy as accuracy, tx_direction_balanced as balanced
from scripts import tx_direction_two_sided as two_sided


BLACK = ("black_accuracy", "black_context")
WINDOW = 63
# Ranks supplied by the existing TX feature builder, followed by bounded levels and interactions.
BASE = ("smile_logit", "black_signal", "log_vol", "parity_gap", "close_location", "intraday", "overnight",
        "momentum_5", "momentum_20", "curve", "weekday_sin", "weekday_cos", "month_edge",
        "cash_basis", "wing_imbalance", "volume_imbalance", "basis_change", "cash_return", "bar_vol", "gap_vol")
EXTRA = ("move", "cash_level", "relative", "cash_move", "curve_level", "parity_level", "cash_shock", "wing_shock",
         "flow_shock", "smile_shock", "black_shock", "abs_move", "abs_basis", "vol_move", "basis_flow",
         "recent_price", "recent_basis", "recent_flow", "recent_smile", "recent_black",
         "smile_excess", "wing_curve", "flow_curve", "carry_curve")
NAMES = BASE + EXTRA
INDEX = {key: i for i, key in enumerate(NAMES)}
GROUPS = {
    "basis": ("cash_basis", "cash_level", "basis_change", "relative", "cash_shock", "cash_return", "move"),
    "reversal": ("move", "cash_move", "momentum_5", "momentum_20", "close_location", "intraday", "overnight",
                 "cash_basis", "relative", "recent_price", "recent_basis"),
    "surface": ("cash_basis", "relative", "cash_shock", "parity_level", "curve_level", "wing_imbalance",
                "volume_imbalance", "wing_curve", "flow_curve", "carry_curve", "move"),
    "flow": ("cash_basis", "basis_change", "volume_imbalance", "wing_imbalance", "flow_shock", "wing_shock",
             "parity_gap", "curve", "recent_flow"),
    "shape": ("cash_basis", "cash_level", "move", "cash_move", "relative", "momentum_5", "close_location",
              "volume_imbalance", "wing_imbalance", "abs_move", "abs_basis", "vol_move", "basis_flow",
              "weekday_sin", "weekday_cos", "month_edge", "recent_basis", "recent_price"),
}
CUTS = tuple(round(float(x), 2) for x in np.arange(.37, .611, .01))
OFFSETS = (-.06, -.04, -.02, 0., .02, .04, .06)
BUFFERS = (0., .12, .24)
RIDGE = .08
# Mixtures are formed in training-standard-deviation units.
MIXES = {"incumbent": {"incumbent": 1.}, "basis": {"basis": 1.}, "reversal": {"reversal": 1.},
         "flow": {"flow": 1.}, "shape": {"shape": 1.}, "surface": {"surface": 1.},
         "surface_blend": {"surface": .5, "basis": .25, "incumbent": .25},
         "market_ensemble": {"basis": .3, "reversal": .3, "shape": .25, "flow": .15},
         "blended": {"incumbent": .4, "basis": .2, "reversal": .2, "shape": .1, "flow": .1},
         "reversal_blend": {"reversal": .5, "shape": .25, "incumbent": .25}}


class History:
    """All buffered observations are features known at a regular close."""
    def __init__(self):
        self.values = deque(maxlen=WINDOW)
        self.last_levels = {}
        self.last = None
        self.association = np.zeros(5)
        self.mean_x = np.zeros(5)
        self.mean_y = 0.
        self.excess = deque(maxlen=63)

    def add(self, row, ranks, market):
        move = math.tanh(float(row["intraday"]) + float(row["overnight"]))
        basis = math.tanh(market["cash_basis"] or 0.)
        relative = math.tanh(market["basis_change"] or 0.)
        cash = math.tanh(market["cash_return"] or 0.)
        levels = {k: ranks[k] for k in ("cash_basis", "wing_imbalance", "volume_imbalance", "smile_logit", "black_signal")}
        shocks = [(x - self.last_levels.get(k, x)) / 2 for k, x in levels.items()]
        self.last_levels = levels

        # At this close the preceding observed same-delivery movement has matured.
        # A roll or a flat move contributes no update to these trailing associations.
        close = float(row["close"])
        if self.last is not None:
            series, old_close, old_x = self.last
            if series == row["contract"] and close != old_close:
                y = 1. if close > old_close else -1.
                a = 1. - .5 ** (1./63.)
                self.association = (1-a)*self.association + a*(old_x-self.mean_x)*(y-self.mean_y)
                self.mean_x += a*(old_x-self.mean_x)
                self.mean_y += a*(y-self.mean_y)
        current = np.array([move, ranks["cash_basis"], ranks["volume_imbalance"], ranks["smile_logit"], ranks["black_signal"]])
        self.last = (row["contract"], close, current)
        adaptive = 5. * (current-self.mean_x) * self.association
        residual = 0.
        if row["vol_source"] == "option_slice":
            black = float(row["black_up"])
            excess = float(row["smile_logit"]) - math.log(black/(1-black))
            if len(self.excess) >= 10:
                residual = sum((excess > z) - (excess < z) for z in self.excess)/(1+len(self.excess))
            self.excess.append(excess)
        extras = (move, basis, relative, cash, math.tanh(float(row["curve"])), math.tanh(float(row["parity_gap"])),
                  *shocks, abs(move), abs(basis), move*ranks["log_vol"], ranks["cash_basis"]*ranks["volume_imbalance"],
                  *adaptive, residual, abs(ranks["wing_imbalance"]), abs(ranks["volume_imbalance"]), abs(ranks["curve"]))
        vector = np.array([*(ranks[k] for k in BASE), *extras])
        if not np.isfinite(vector).all():
            raise ValueError("Nonfinite joint direction input")
        past = tuple(self.values)
        self.values.append(vector)
        return vector, past


def margin(tp, tn, black_up, black_down, rises, declines):
    if min(rises, declines) <= 0:
        raise ValueError("Both realized directions are required for selection")
    return (tp-black_up)/rises, (tn-black_down)/declines


def reference_fit(train, spec):
    model = balanced.train(train, spec["features"], spec["shrinkage"])
    model["cutoff"] = float(two_sided.cutoff(two_sided.scores(train, model), spec["down_score_quantile"]))
    return model


def score_vector(fitted):
    out = np.zeros(len(NAMES))
    for k, w in zip(fitted["features"], fitted["weights"], strict=True):
        out[INDEX[k]] = w
    return out


def standardized(w, x):
    sd = float((x@w).std())
    return w / max(sd, 1e-8)


def components(rows, incumbent, signal):
    x = np.stack([r["joint_x"] for r in rows])
    y = np.array([r["up"] for r in rows], dtype=bool)
    up, dn = y.sum(), (~y).sum()
    if min(up, dn) < 2:
        raise ValueError("Both directions need at least two training movements")
    weights = np.where(y, .5/up, .5/dn)
    signed = 2*y.astype(float)-1
    out = {"incumbent": standardized(score_vector(incumbent), x)}
    own = ("smile_logit", "smile_shock", "recent_smile") if signal == "smile" else ("black_signal", "black_shock", "recent_black")
    for key, group in GROUPS.items():
        features = own + group + (("smile_excess",) if key == "surface" and signal == "smile" else ())
        ids = [INDEX[k] for k in features]
        small = x[:, ids]
        centered = small - weights@small
        cov = centered.T@(weights[:, None]*centered)
        coefs = np.linalg.solve(cov + RIDGE*np.eye(len(ids)), centered.T@(weights*signed))
        w = np.zeros(len(NAMES))
        w[ids] = coefs
        out[key] = standardized(w, x)
    return {key: sum(a*out[name] for name, a in terms.items()) for key, terms in MIXES.items()}


def knots(x, w):
    return np.round(np.quantile(x@w, np.linspace(0, 1, 51)), 12)


def batch(rows):
    x = np.stack([r["joint_x"] for r in rows])
    n = np.array([len(r["joint_past"]) for r in rows], dtype=int)
    past = np.zeros((len(rows), WINDOW, len(NAMES)))
    for i, r in enumerate(rows):
        if n[i]:
            past[i, :n[i]] = r["joint_past"]
    valid = np.arange(WINDOW)[None, :] < n[:, None]
    return x, past, valid, n


def score_ranks(x, past, valid, n, w, grid):
    now = np.round(x@w, 12)
    history = np.round(past@w, 12)
    local = ((history < now[:, None]) & valid).sum(axis=1) + .5*((history == now[:, None]) & valid).sum(axis=1)
    # Pseudocounts from stored training quantiles stabilize short histories and ties.
    prior = (np.searchsorted(grid, now, side="left") + np.searchsorted(grid, now, side="right")) / (2*len(grid))
    return (local + 24*prior)/(n+24)


def bearish_share(past, valid, n, controls):
    shares = []
    for k in BLACK:
        m = controls[k]
        w = score_vector(m)
        bearish = np.round(past@w + m["intercept"], 12) < m["cutoff"]
        # Use only previous origin calls. The calibration percentile supplies the starting frequency.
        shares.append(((bearish & valid).sum(axis=1) + 24*m["down_score_quantile"])/(n+24))
    return (shares[0] + shares[1])/2


SETTINGS = tuple((k, mode, float(level), buf)
                 for k in MIXES for mode, levels in (("fixed", CUTS), ("controls", OFFSETS))
                 for level in levels for buf in BUFFERS)


def observation_counts(train, outcomes, controls, signal):
    """Score every predeclared rule by class, after fitting its weights on the earlier data."""
    incumbent = controls["v3_direction" if signal == "smile" else "black_context"]
    y = np.array([r["up"] for r in outcomes], dtype=bool)
    inc_up = two_sided.scores(outcomes, incumbent) >= incumbent["cutoff"]
    targets = []
    for k in (*BLACK, "v3_direction"):
        call = two_sided.scores(outcomes, controls[k]) >= controls[k]["cutoff"]
        targets.append([int((y & call).sum()), int((~y & ~call).sum())])
    train_x = np.stack([r["joint_x"] for r in train])
    data = batch(outcomes)
    share = bearish_share(*data[1:], controls)
    ranks = {}
    for name, w in components(train, incumbent, signal).items():
        w = np.round(w, 12)
        ranks[name] = score_ranks(*data, w, knots(train_x, w))
    hits = []
    for name, mode, level, buf in SETTINGS:
        q = level if mode == "fixed" else np.clip(share+level, .25, .75)
        call = ranks[name] >= q + np.where(inc_up, -buf, buf)
        hits.append([int((y & call).sum()), int((~y & ~call).sum())])
    return {"up": int(y.sum()), "down": int((~y).sum()), "benchmarks": targets, "hits": hits}


def evidence(rows, folds, published, signal):
    partial = []
    for train, valid in accuracy.validation_splits(rows, folds):
        controls = {}
        for name in (*BLACK, "v3_direction"):
            spec = published[name]
            fitted = reference_fit(train, spec)
            fitted["down_score_quantile"] = spec["down_score_quantile"]
            controls[name] = fitted
        partial.append(observation_counts(train, valid, controls, signal))
    out = {key: sum(p[key] for p in partial) for key in ("up","down")}
    for key in ("benchmarks","hits"):
        out[key] = np.sum([p[key] for p in partial], axis=0).tolist()
    for j, name in enumerate((*BLACK, "v3_direction")):
        expected = published["validation"][name]
        if out["benchmarks"][j] != [expected["up_correct"], expected["down_correct"]]:
            raise ValueError(f"Validation benchmark differs for {name}")
    return out


def settled_track(train, test, published):
    first, last = published["test_start"], published["test_end"]
    if not test or any(not first <= r["date"] < r["next_date"] <= last for r in test):
        raise ValueError("Track requires the original later evaluation window")
    if not train or any(not published["training_start"] <= r["date"] < r["next_date"] <= published["training_end"] for r in train):
        raise ValueError("Track fit must precede its evaluation")
    if published["training_end"] >= first:
        raise ValueError("The score evidence must be later than its fit")
    return {"kind":"track", "era":published["era"], "start":first, "end":last,
            "v3": observation_counts(train, test, published, "smile"),
            "matched_black": observation_counts(train, test, published, "black")}


def prior_blocks(archive, train_start):
    # A full historical forward replay supersedes an overlapping development block.
    # Evidence inside the current fit is supplied only by its chronological validation folds.
    known = [b for b in archive if b["end"] < train_start]
    tracks = [b for b in known if b["kind"] == "track"]
    past = tracks + [b for b in known if b["kind"] == "development" and
                     all(t["end"] < b["start"] or b["end"] < t["start"] for t in tracks)]
    past.sort(key=lambda b: b["start"])
    if any(b["start"] > b["end"] for b in past) or any(a["end"] >= b["start"] for a,b in zip(past, past[1:])):
        raise ValueError("Historical evidence must cover disjoint ordered intervals")
    return past


def choose(past, rows, incumbent, signal, preserve):
    up = sum(s["up"] for s in past)
    down = sum(s["down"] for s in past)
    ref = np.sum([s["benchmarks"] for s in past], axis=0)
    targets = ref[:2].max(axis=0)
    up_target = int(max(targets[0], ref[2, 0]) if preserve else targets[0])
    dn_target = int(targets[1])
    hits = np.sum([s["hits"] for s in past], axis=0)
    best = order = None
    for (key, mode, val, buf), (tp, tn) in zip(SETTINGS, hits.tolist(), strict=True):
        u, d = margin(tp, tn, up_target, dn_target, up, down)
        priority = (min(u, d), u+d, tp+tn, -buf, mode == "fixed", -abs(val-(.5 if mode=="fixed" else 0.)))
        if order is None or priority > order:
            order = priority
            best = dict(mixture=key, threshold_mode=mode, threshold=val, buffer=buf, up_correct=tp, down_correct=tn,
                        up=up, down=down, target_up=up_target, target_down=dn_target, up_margin=u, down_margin=d)
    w = np.round(components(rows, incumbent, signal)[best["mixture"]], 12)
    x = np.stack([r["joint_x"] for r in rows])
    return {"weights": w.tolist(), "knots": knots(x, w).tolist(), **best}


def fit(rows, counts, hashes, published, earlier=()):
    if published.get("objective") != "two_sided":
        raise ValueError("Supply the frozen two-sided V3 and Black profile")
    first, last = published["training_start"], published["training_end"]
    if (not rows or counts != published["training_counts"] or hashes != published["input_sha256"]
            or any(not first <= r["date"] < r["next_date"] <= last for r in rows)):
        raise ValueError("Joint fit requires the original training dates, sources and outcomes")
    if any(b["end"] > last or b["kind"] not in ("track", "development") for b in earlier):
        raise ValueError("Earlier evidence must be settled by the fitting cutoff")
    past = prior_blocks(earlier, first)
    profile = {k: published[k] for k in ("era","training_start","training_end","test_start","test_end","training_counts","input_sha256","latest_training_outcome")}
    profile.update(objective="joint", black_controls={k: published[k] for k in BLACK}, original_v3=published["v3_direction"],
                   feature_order=list(NAMES), calibration_blocks=[{k: b[k] for k in ("kind", "era", "start", "end")} for b in past])
    current = {"kind":"development", "era": published["era"], "start": published["folds"][0][0], "end": last}
    profile["calibration_blocks"].append(dict(current))
    for label, signal, inc_key in (("v3","smile","v3_direction"), ("matched_black","black","black_context")):
        current[label] = evidence(rows, published["folds"], published, signal)
        pooled = [a[label] for a in past]+[current[label]]
        profile[label] = choose(pooled, rows, published[inc_key], signal, False)
        profile[label+"_preserve"] = choose(pooled, rows, published[inc_key], signal, True)
    return profile, current


def forecast(rows, profile):
    if not rows or any(r["date"] <= profile["training_end"] for r in rows):
        raise ValueError("Joint forecasts require origins strictly after training")
    if list(NAMES) != profile["feature_order"]:
        raise ValueError("Joint profile feature order differs")
    data = batch(rows)
    controls = profile["black_controls"]
    share = bearish_share(*data[1:], controls)
    calls = {k: two_sided.scores(rows, m) >= m["cutoff"] for k, m in controls.items()}
    original = profile["original_v3"]
    calls["original_v3"] = two_sided.scores(rows, original) >= original["cutoff"]
    for key, name, prior in (("v3","v3_direction","original_v3"), ("v3_preserve","v3_preserve","original_v3"),
                             ("matched_black","black_joint","black_context"),
                             ("matched_black_preserve","black_joint_preserve","black_context")):
        m = profile[key]
        rank = score_ranks(*data, np.asarray(m["weights"]), np.asarray(m["knots"]))
        q = m["threshold"] if m["threshold_mode"] == "fixed" else np.clip(share+m["threshold"], .25, .75)
        calls[name] = rank >= q + np.where(calls[prior], -m["buffer"], m["buffer"])
    calls["always_up"] = np.ones(len(rows), dtype=bool)
    return calls
