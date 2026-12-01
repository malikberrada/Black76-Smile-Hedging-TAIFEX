"""Closing hedge decisions and historical calibration for positive index futures."""
from collections import defaultdict
from datetime import date
import calendar
import csv
import json
import math

TRAIN_MONTHS = ("2020-03", "2022-06", "2023-03", "2023-10", "2024-03",
                "2024-07", "2024-08", "2024-09", "2024-10")
CONTROL_MONTHS = ("2025-05", "2026-09")
PRIOR_SESSIONS = 20
HALF_LIFE = 10
RIDGE = 0.05

def month_windows(months):
    result = []
    for month in months:
        year, number = map(int, month.split("-"))
        result.append((month + "-01", f"{month}-{calendar.monthrange(year, number)[1]:02d}"))
    return result

def key(row):
    return row["day"], row["expiry"], int(row["strike"]), row["side"]

def attach_factors(by_day, path):
    """Join by contract. Never use realized changes or the held-out option quote for factors."""
    factors = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            ident = (date.fromisoformat(row["day"]), date.fromisoformat(row["expiry"]),
                     int(row["strike"]), row["side"])
            values = {n: float(row[n]) for n in ("iv_delta", "scaled_vega", "session_delta")}
            if "delta_shape" in row: values["delta_shape"] = float(row["delta_shape"])
            if ident in factors or not all(map(math.isfinite, values.values())):
                raise ValueError(f"Facteurs natifs incorrects pour {ident}")
            factors[ident] = values
    for rows in by_day.values():
        for row in rows:
            row.update(factors.pop(key(row)))
    if factors:
        raise ValueError("Contrats inattendus dans les facteurs de couverture.")

def empirical(row, coefficients, clip=True):
    t = (row["expiry"] - row["day"]).days / 365
    adjustment = (coefficients[0] + coefficients[1] * math.log(t / .10)
                  + coefficients[2] * math.log(row["black_vol"] / .25))
    if clip:
        adjustment = max(-1., min(1., adjustment))
    return row["iv_delta"] + row["scaled_vega"] * adjustment

def completed(rows, day, nxt, books, futures, rate):
    """Training-only transitions that have been marked by the close of nxt."""
    funding = math.exp(rate * (nxt - day).days / 365)
    for row in rows:
        if row["split"]:
            continue
        expiry = row["expiry"]
        initial = futures.get((day, expiry))
        terminal = futures.get((nxt, expiry))
        if initial is None or terminal is None:
            continue
        quote = books.get((nxt, expiry), {}).get((int(row["strike"]), row["side"]))
        if quote is not None:
            move = (terminal - initial) / initial
            change = (sum(quote) / 2 - funding * row["mid"]) / initial
            yield row, move, change

def day_periods(sessions, windows):
    result = {}
    for current in sessions:
        for start, end in windows:
            if start <= current.isoformat() <= end:
                result[current] = (start, end)
                break
        else:
            raise ValueError(f"Séance extérieure aux périodes : {current}")
    return result

def adjacent(a, b, periods):
    return a is not None and periods[a] == periods[b] and 0 < (b-a).days <= 7

def decisions(by_day, books, futures, sessions, windows, rate, profile, ui):
    """At day t, settle training changes ending at t, then emit every available t position."""
    periods = day_periods(sessions, windows)
    cutoff = date.fromisoformat(profile["training_cutoff"])
    coef = profile["coefficients"]
    strength = PRIOR_SESSIONS * profile["daily_information"]
    prior = profile["prior_weight"]
    if strength <= 0 or not 0 <= prior <= 1 or len(coef) != 3:
        raise ValueError("Profil de couverture invalide.")
    decay = 2 ** (-1 / HALF_LIFE)
    state, positions = {}, {}
    previous = None
    for i, day in enumerate(sessions):
        ui.update("Positions formées à la clôture", i, len(sessions), "séances", str(day))
        if not adjacent(previous, day, periods) or previous <= cutoff:
            state.clear()
        else:
            for expiry in list(state):
                if expiry <= day:
                    del state[expiry]
                else:
                    state[expiry][0] *= decay
                    state[expiry][1] *= decay
            totals = {}
            for row, move, change in completed(by_day.get(previous, ()), previous, day, books, futures, rate):
                expiry = row["expiry"]
                h = empirical(row, coef)
                x = (row["session_delta"] - h) * move
                a = totals.setdefault(expiry, [0., 0., 0])
                a[0] += x*x
                a[1] += x*(change - h*move)
                a[2] += 1
            for expiry, (xx, xy, n) in totals.items():
                values = state.setdefault(expiry, [0., 0., 0])
                values[0] += xx/n
                values[1] += xy/n
                values[2] += 1
        for row in by_day.get(day, ()):
            expiry = row["expiry"]
            if (day, expiry) not in futures:
                continue
            if day <= cutoff:
                positions[key(row)] = (row["black_delta"], None, row["session_delta"], None, 0, "black_before_cutoff")
                continue
            xx, xy, age = state.get(expiry, (0., 0., 0))
            weight = max(0., min(1., (strength * prior + xy) / (strength + xx)))
            h = empirical(row, coef)
            positions[key(row)] = (h + weight*(row["session_delta"] - h), h, row["session_delta"],
                                    weight, age, "optimized")
        previous = day
    ui.update("Positions formées à la clôture", len(sessions), len(sessions), "séances",
              f"{len(positions)} positions avec future TX disponible", True)
    return positions

def write_decisions(path, positions, by_day, current=None):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["day","expiry","strike","side","split","ratio","empirical_ratio","session_ratio",
                         "session_weight","completed_training_sessions","rule","v2_ratio","v3_base","v3_update_weight",
                         "v3_gate","v3_trend","v3_completed_sessions"])
        for rows in by_day.values():
            for row in rows:
                ident = key(row)
                if ident in positions:
                    old = positions[ident]
                    if current is None:
                        writer.writerow([*ident,int(row["split"]),*old,old[0],None,None,None,None,None])
                    else:
                        h,base,w,g,trend,n,rule = current[ident]
                        writer.writerow([*ident,int(row["split"]),h,*old[1:5],rule,old[0],base,w,g,trend,n])

def solve(matrix, rhs):
    """Three-variable ridge normal equations with partial pivoting."""
    work = [r[:] + [b] for r, b in zip(matrix, rhs)]
    for i in range(3):
        pivot = max(range(i, 3), key=lambda j: abs(work[j][i]))
        work[i], work[pivot] = work[pivot], work[i]
        divisor = work[i][i]
        if abs(divisor) < 1e-14:
            raise ValueError("Historique insuffisant pour estimer les sensibilités.")
        work[i] = [x/divisor for x in work[i]]
        for j in range(3):
            if j != i:
                multiplier = work[j][i]
                work[j] = [x-multiplier*y for x, y in zip(work[j], work[i])]
    return [row[-1] for row in work]

def normal_equations(observations):
    xx = [[0.]*3 for _ in range(3)]
    xy = [0.]*3
    black_loss = 0.
    for row, move, change in observations:
        v = row["scaled_vega"] * move
        t = (row["expiry"]-row["day"]).days / 365
        features = (v, v*math.log(t/.10), v*math.log(row["black_vol"]/.25))
        y = change - row["iv_delta"]*move
        black_loss += (change - row["black_delta"]*move)**2
        for i in range(3):
            xy[i] += features[i]*y
            for j in range(3):
                xx[i][j] += features[i]*features[j]
    if black_loss <= 0:
        raise ValueError("La perte de référence du mois doit être positive.")
    return [[v/black_loss for v in r] for r in xx], [v/black_loss for v in xy]

def fitted(equations):
    # Using sums scales both sides, including the relative ridge, equally.
    matrix = [[sum(eq[0][i][j] for eq in equations) for j in range(3)] for i in range(3)]
    for i in range(3):
        matrix[i][i] *= 1+RIDGE
    return solve(matrix, [sum(eq[1][i] for eq in equations) for i in range(3)])

def fit_profile(by_day, books, futures, sessions, windows, rate, ui):
    periods = day_periods(sessions, windows)
    months = defaultdict(list)
    for i, (day, nxt) in enumerate(zip(sessions, sessions[1:])):
        ui.update("Transitions historiques d’apprentissage", i, len(sessions)-1, "intervalles", str(day))
        if adjacent(day, nxt, periods):
            rows = list(completed(by_day.get(day, ()), day, nxt, books, futures, rate))
            if rows:
                months[day.isoformat()[:7]].extend(rows)
    ui.update("Transitions historiques d’apprentissage", len(sessions)-1, len(sessions)-1, "intervalles", "terminées", True)
    if len(months) < 3:
        raise ValueError("Il faut au moins trois mois avec des transitions historiques.")
    equations = {m: normal_equations(rows) for m, rows in months.items()}
    cross = {}
    for i, (m, rows) in enumerate(months.items()):
        ui.update("Validation croisée du profil historique", i, len(months), "mois", m)
        coeff = fitted([eq for n, eq in equations.items() if n != m])
        daily = {}
        for row, move, change in rows:
            h = empirical(row, coeff, clip=False)
            x = (row["session_delta"] - h)*move
            a = daily.setdefault(row["day"], [0., 0., 0])
            a[0] += x*x
            a[1] += x*(change - h*move)
            a[2] += 1
        cross[m] = (sum(a/n for a, b, n in daily.values()),
                    sum(b/n for a, b, n in daily.values()), len(daily))
    xx, xy, ndays = map(sum, zip(*cross.values()))
    if any(xx-a<=0 for a, _, _ in cross.values()):
        raise ValueError("Information historique insuffisante pour le mélange.")
    raw = xy/xx
    jack = [(xy-b)/(xx-a) for a, b, _ in cross.values()]
    mean = sum(jack)/len(jack)
    var = (len(jack)-1)*sum((w-mean)**2 for w in jack)/len(jack)
    w0 = max(0., min(1., (raw/12 + .5*var)/(1/12 + var)))
    ui.update("Validation croisée du profil historique", len(months), len(months), "mois", "profil estimé", True)
    return dict(version=2, training_cutoff=max(w[1] for w in windows), training_months=sorted(months),
                training_observations={m: len(rows) for m, rows in months.items()},
                training_intervals=ndays, training_rate=rate, coefficients=fitted(list(equations.values())),
                daily_information=xx/ndays, prior_weight=w0, raw_weight=raw, jackknife_variance=var,
                ridge=RIDGE, half_life_sessions=HALF_LIFE, prior_sessions=PRIOR_SESSIONS)

def read_profile(path):
    p = json.loads(path.read_text(encoding="utf-8"))
    if p.get("version")==3:
        from .adaptive_hedge import validate
        return validate(p)
    if p.get("version") != 2 or (p.get("half_life_sessions"), p.get("prior_sessions"), p.get("ridge")) != (HALF_LIFE, PRIOR_SESSIONS, RIDGE):
        raise ValueError("Version du profil ou constantes incompatibles.")
    values = [*p["coefficients"], p["daily_information"], p["prior_weight"]]
    if not all(map(math.isfinite, values)) or p["daily_information"] <= 0 or not 0 <= p["prior_weight"] <= 1:
        raise ValueError("Paramètres de couverture invalides.")
    return p
