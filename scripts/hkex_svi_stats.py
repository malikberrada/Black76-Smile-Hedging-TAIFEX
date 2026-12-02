"""Paired error measures and trading-session block intervals for V3 against SVI."""
import numpy as np

PAIRS = {
    "common_adjustment": ("open", "v3_common", "svi_common"),
    "published_v3_adjustment": ("open", "v3_published", "svi_v3_adjustment"),
    "separate_selection": ("open", "v3_published", "svi_selected"),
    "observed_future": ("open", "v3_raw", "svi_raw"),
    "official_close": ("official", "v3_close", "svi_close"),
}


def group_stats(rows, pairs=PAIRS):
    result = {"n":len(rows), "sessions":len({r["day"] for r in rows}),
              "series":len({(r["expiry"],r["strike"],r["side"]) for r in rows}), "comparisons":{}}
    for label in pairs:
        observed, left, right = PAIRS[label]
        e = np.array([[r[left]-r[observed], r[right]-r[observed]] for r in rows])
        v, s = np.sqrt(np.mean(e*e, axis=0))
        mv, ms = np.mean(np.abs(e), axis=0)
        result["comparisons"][label] = {"v3_rmse":float(v), "svi_rmse":float(s),
                                         "v3_mae":float(mv), "svi_mae":float(ms),
                                         "v3_rmse_gain_pct":float(100*(1-v/s))}
    return result


def bootstrap(rows, windows, pairs=PAIRS):
    rng = np.random.default_rng(7605)
    # Accumulate SSE on each entire day, pairing methods and preserving window lengths.
    sums = np.zeros((5000, 3, len(pairs), 2))
    for dates in windows:
        ndays = len(dates)
        idx = {d:i for i,d in enumerate(dates)}
        daily = np.zeros((ndays, 3, len(pairs), 2))
        for r in rows:
            if r["day"] not in idx:
                continue
            errors = np.array([[(r[l]-r[o])**2, (r[h]-r[o])**2] for o,l,h in pairs.values()])
            day = idx[r["day"]]
            daily[day, 0] += errors
            daily[day, 1 if r["side"]=="C" else 2] += errors
        starts = rng.integers(0, ndays, size=(5000, (ndays+4)//5))
        draws = ((starts[...,None]+np.arange(5)) % ndays).reshape(5000,-1)[:,:ndays]
        for offset in range(0,5000,250):
            sums[offset:offset+250] += daily[draws[offset:offset+250]].sum(axis=1)
    intervals = 100*(1-np.sqrt(sums[...,0]/sums[...,1]))
    endpoints = np.quantile(intervals, [.025,.975], axis=0)
    return {side:{key:endpoints[:, i, j].tolist() for j,key in enumerate(pairs)}
            for i,side in enumerate(("all","C","P"))}


def summarize(rows, windows):
    keys = {(r["day"],r["expiry"],r["strike"],r["side"]) for r in rows}
    if len(keys)!=len(rows):
        raise ValueError("Duplicate held-out keys")
    scheduled = {d for w in windows for d in w}
    if any(r["day"] not in scheduled for r in rows):
        raise ValueError("Outside the scheduled sessions")
    def partitions(data, pairs):
        return {s:group_stats(data if s=="all" else [r for r in data if r["side"]==s], pairs)
                for s in ("all","C","P")}
    monthly_pairs = ("common_adjustment","separate_selection","official_close")
    return {"pooled":partitions(rows, PAIRS),
            "by_month":{m:partitions([r for r in rows if r["day"][:7]==m], monthly_pairs)
                        for m in sorted({r["day"][:7] for r in rows})},
            "gain_pct_95_block_interval":bootstrap(rows, windows)}
