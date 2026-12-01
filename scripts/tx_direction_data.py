"""Build one causal observation per regular TX close from official TAIFEX files."""
import calendar
import csv
import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory

from run import ROOT, build_engine, native
from scripts import audit, market
from scripts.progress import Monitor


HORIZON = 1.0 / 252
QUADRATURE = audit.gauss_unit(12)
FIELDS = ("smile_logit", "log_vol", "parity_gap", "close_location", "intraday",
          "overnight", "momentum_5", "momentum_20", "curve")
ASOF_COLUMNS = ("date", "contract", "close", "vol_source", "previous_move",
                "black_up", "smile_up", *FIELDS)
OUTCOME_COLUMNS = ("date", "contract", "next_date", "next_close", "direction")


def dump_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def monthly_windows(start, end):
    if start.day != 1 or start > end:
        raise ValueError("Start on the first of a month and end on or after the start.")
    while start <= end:
        last = min(end, start.replace(day=calendar.monthrange(start.year, start.month)[1]))
        yield start.isoformat(), last.isoformat()
        start = last + timedelta(days=1)


def official_pins():
    reference = ROOT / "reference"
    names = ["hedge_training_v3_sources.json", "sources.json",
             "hedge_reserved_sources.json", "hedge_confirmation_sources.json"]
    files = [reference / n for n in names]
    for name in ("tx_direction_sources.json", "tx_direction_accuracy_sources.json", "tx_direction_optimized_sources.json"):
        extra = reference / name
        if extra.is_file():
            files.append(extra)
    pins = {}
    for path in files:
        for key, value in json.loads(path.read_bytes()).items():
            if key in pins and (pins[key]["url"], pins[key]["sha256"]) != (value["url"], value["sha256"]):
                raise ValueError(f"Conflicting source pins for {key}")
            pins[key] = value
    return pins


def contract_at_close(day):
    """Roll after the tenth. The selected delivery month is known at the close."""
    month = day if day.day <= 10 else day.replace(day=28) + timedelta(days=4)
    return month.strftime("%Y%m")


def next_delivery(series):
    first = date(int(series[:4]), int(series[4:]), 28)
    return (first + timedelta(days=4)).strftime("%Y%m")


def normal_cdf(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def option_probabilities(params):
    """Black and V3 risk-neutral probabilities that the same future rises in one session."""
    flat, base, stress, jump, hazard, _ = params
    black = normal_cdf(-0.5 * flat * math.sqrt(HORIZON))

    def up(duration, event):
        var = base * base * duration + stress * stress * (HORIZON - duration)
        log_mean = -hazard * jump * duration + (math.log1p(jump) if event else 0.0)
        return normal_cdf((log_mean - 0.5 * var) / math.sqrt(var))

    mass = hazard * HORIZON
    smile = math.exp(-mass) * up(HORIZON, False)
    smile += math.fsum(w * mass * math.exp(-mass * t) * up(HORIZON * t, True)
                       for t, w in QUADRATURE) if mass else 0.0
    return black, min(1 - 1e-12, max(1e-12, smile))


def collect_bars(cache, names, bars, sessions):
    for name in sorted(names):
        if not name.startswith("futures_"):
            continue
        for row in market.rows(cache / name):
            series = row["contract month(week)"]
            if (row["contract"] != "TX" or row["trading session"].lower() != "regular"
                    or len(series) != 6 or not series.isdecimal()):
                continue
            day = market.dated(row["date"])
            sessions.add(day)
            o, h, l, c, volume = [market.number(row.get(k)) for k in ("open", "high", "low", "last", "volume")]
            if (any(x is None or x <= 0 for x in (o, h, l, c, volume))
                    or not l <= min(o, c) <= max(o, c) <= h):
                continue
            key = (day, series)
            value = (o, h, l, c)
            if key in bars and bars[key] != value:
                raise ValueError(f"Conflicting regular-session TX marks at {key}")
            bars[key] = value


def dated_features(day, history, bars, params):
    series = contract_at_close(day)
    bar = bars.get((day, series))
    if bar is None:
        return None
    opening, high, low, close = bar
    # history contains at most the preceding 20 session dates, in chronological order.
    closes = [bars.get((old, series), (None,) * 4)[3] for old in history] + [close]
    returns = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a and b]
    if params:
        flat = params[0]
        black, smile = option_probabilities(params)
        source = "option_slice"
        parity = math.log(params[-1] / close)
    else:
        flat = min(2.0, max(0.01, stdev(returns) * math.sqrt(252))) if len(returns) >= 5 else 0.20
        black = smile = normal_cdf(-0.5 * flat * math.sqrt(HORIZON))
        source = "trailing_vol" if len(returns) >= 5 else "initial_vol"
        parity = 0.0
    unit = flat * math.sqrt(HORIZON)

    def scale(v):
        return max(-5.0, min(5.0, v / unit))

    def momentum(n):
        old = closes[-1-n] if len(closes) > n else None
        return scale(math.log(close / old) / math.sqrt(n)) if old else 0.0

    prev = closes[-2] if len(closes) >= 2 else None
    following = bars.get((day, next_delivery(series)))
    values = (math.log(smile / (1 - smile)), math.log(flat / 0.25), scale(parity),
              (2 * close - low - high) / (high - low) if high > low else 0.0,
              scale(math.log(close / opening)), scale(math.log(opening / prev)) if prev else 0.0,
              momentum(5), momentum(20), scale(math.log(following[3] / close)) if following else 0.0)
    row = dict(date=day.isoformat(), contract=series, close=close, vol_source=source,
               previous_move=int(close > prev) - int(close < prev) if prev else 0,
               black_up=black, smile_up=smile, **dict(zip(FIELDS, values)))
    return {k: (format(v, ".12g") if isinstance(v, float) else v) for k, v in row.items()}


def outcome(row, next_day, bars):
    """Score the contract fixed at entry. Never substitute another contract or later close."""
    end = bars.get((next_day, row["contract"])) if next_day else None
    close = float(row["close"])
    direction = "pending" if next_day is None else "missing"
    if end is not None:
        direction = "up" if end[3] > close else "down" if end[3] < close else "flat"
    return dict(date=row["date"], contract=row["contract"], next_date=next_day.isoformat() if next_day else "",
                next_close=end[3] if end else "", direction=direction)


def fit_slices(panel, dest, args, ui):
    with panel.open(encoding="utf-8") as stream:
        if not next(stream, None) or not next(stream, None):
            return {}
    engine = build_engine(args, ui)
    output = dest / "predictions.csv"
    native([engine, "fit", "--backend", args.backend, "--threads", args.threads,
            "--input", panel, "--output", output], ui, "Fitting TXO smiles")
    fits = {}
    with output.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = market.dated(row["day"])
            if key not in fits:
                fits[key] = tuple(float(row[k]) for k in
                                  ("black_vol", "base_vol", "stress_vol", "jump", "hazard", "forward"))
    return fits


def prepare(args, out):
    windows = list(monthly_windows(args.start, args.end))
    cache = args.cache.resolve()
    pins = official_pins()
    ui = Monitor(None, "quiet")
    bars, sessions, sources = {}, set(), {}

    def download(window):
        return market.download(cache, [window], ui, pinned=pins, offline=args.offline)

    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            manifests = list(pool.map(download, windows))
        with TemporaryDirectory(dir=out) as tmp:
            temp = Path(tmp)
            combined = temp / "selected.tsv"
            with combined.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=market.PANEL_FIELDS, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                for manifest in manifests:
                    sources.update({k: {f: v[f] for f in ("url", "sha256", "hash_scope")} for k, v in manifest.items()})
                    collect_bars(cache, manifest, bars, sessions)
                    try:
                        _, futures, _, _ = market.prepare(cache, manifest, temp, 0.02, ui)
                    except ValueError as exc:
                        if "Aucune cotation de test admissible" not in str(exc):
                            raise
                        continue
                    chosen = {(d.isoformat(), e.isoformat()) for d, e in futures
                              if e.strftime("%Y%m") == contract_at_close(d)}
                    with (temp / "panel.tsv").open(newline="", encoding="utf-8") as part:
                        writer.writerows(r for r in csv.DictReader(part, delimiter="\t")
                                         if (r["day"], r["expiry"]) in chosen)
            fits = fit_slices(combined, temp, args, ui)
        days = sorted(sessions)
        features, outcomes = [], []
        for i, day in enumerate(days):
            row = dated_features(day, days[max(0, i-20):i], bars, fits.get(day))
            if row:
                features.append(row)
                outcomes.append(outcome(row, days[i+1] if i+1 < len(days) else None, bars))
        if not features:
            raise ValueError("No eligible regular-session TX contracts.")
        dump_csv(out / "features.csv", ASOF_COLUMNS, features)
        dump_csv(out / "outcomes.csv", OUTCOME_COLUMNS, outcomes)
        dump_json(out / "sources.json", dict(sorted(sources.items())))
        dump_json(out / "coverage.json", {"sessions": len(days), "issued": len(features),
                                         "missing_origin": len(days) - len(features)})
        print(f"{len(features)} dated observations from {len(sources)} official source files")
    finally:
        ui.close(True, "Closed")
