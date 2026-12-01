"""V3 one-session hedge. Training and decisions share the same information set."""
from collections import defaultdict
from datetime import date
import math

from . import hedge

TRAIN_MONTHS = ("2020-03", "2022-06") + tuple(
    f"{year}-{month:02d}" for year in (2022, 2023, 2024) for month in range(1, 13)
    if "2022-11" <= f"{year}-{month:02d}" <= "2024-10")
RESERVED_MONTHS = ("2025-06", "2026-10")
FEATURES = ("scaled_vega", "vega_log_flat_vol", "delta_shape", "vega_futures_trend", "stress_session_delta")
SETTINGS = {"ridge": .2, "loss_temperature": 6., "trend_half_life": 5,
            "update_half_life": 10, "prior_sessions": 20, "gate_start_vol": .20, "gate_full_vol": .40}
N = len(FEATURES)

def clip(value, lower, upper):
    return max(lower, min(upper, value))

def gate(flat_vol):
    return clip((flat_vol-SETTINGS["gate_start_vol"])/(SETTINGS["gate_full_vol"]-SETTINGS["gate_start_vol"]), 0., 1.)

def dot(a, b):
    return math.fsum(x*y for x,y in zip(a,b))

def market_trends(by_day, futures, sessions, windows):
    """EW mean of observed TX log returns, standardized with yesterday's fitted vol."""
    periods = hedge.day_periods(sessions,windows)
    expiry_by_day = defaultdict(set)
    for day, expiry in futures:
        expiry_by_day[day].add(expiry)
    vols = {(d,r["expiry"]):r["black_vol"] for d,rows in by_day.items() for r in rows}
    previous = None
    state, result = {}, {}
    decay = 2**(-1/SETTINGS["trend_half_life"])
    for day in sessions:
        if not hedge.adjacent(previous,day,periods):
            state.clear()
        else:
            root_dt = math.sqrt((day-previous).days/365)
            for expiry in list(state):
                if expiry <= day:
                    del state[expiry]
                else:
                    state[expiry][0] *= decay
                    state[expiry][1] *= decay
            for expiry in expiry_by_day[previous] & expiry_by_day[day]:
                vol = vols.get((previous,expiry))
                if vol is None:
                    continue
                move = math.log(futures[day,expiry]/futures[previous,expiry])
                z = clip(move/(vol*root_dt), -4., 4.)
                sums = state.setdefault(expiry,[0.,0.])
                sums[0] += z
                sums[1] += 1.
        for expiry in expiry_by_day[day]:
            zsum, mass = state.get(expiry,(0.,0.))
            result[day,expiry] = clip(zsum/(1+mass),-2.,2.)
        previous = day
    return result

def features(row, trend):
    v = row["scaled_vega"]
    return (v, v*math.log(row["black_vol"]/.25), row["delta_shape"], v*trend,
            gate(row["black_vol"])*(row["session_delta"]-row["iv_delta"]))

def month_moments(observations):
    matrix = [[0.]*N for _ in range(N)]
    vector = [0.]*N
    sse = black_sse = 0.
    for feats, move, y, black_error in observations:
        x = [f*move for f in feats]
        for i in range(N):
            vector[i] += x[i]*y
            for j in range(N):
                matrix[i][j] += x[i]*x[j]
        sse += y*y
        black_sse += black_error*black_error
    if black_sse <= 0:
        raise ValueError("Perte Black nulle dans un mois d’apprentissage.")
    return ([[a/black_sse for a in row] for row in matrix],
            [a/black_sse for a in vector], sse/black_sse)

def solve(matrix, rhs):
    work = [row[:] + [b] for row,b in zip(matrix,rhs)]
    for i in range(N):
        pivot = max(range(i,N),key=lambda j: abs(work[j][i]))
        work[i],work[pivot] = work[pivot],work[i]
        a = work[i][i]
        if abs(a)<1e-14: raise ValueError("Historique insuffisant pour identifier les cinq coefficients.")
        work[i] = [v/a for v in work[i]]
        for j in range(N):
            if i!=j:
                c = work[j][i]
                work[j] = [x-c*y for x,y in zip(work[j],work[i])]
    return [row[-1] for row in work]

def robust_fit(moments):
    """Convex smooth maximum of monthly losses with a diagonal ridge. Exact Newton Hessian."""
    temp = SETTINGS["loss_temperature"]
    reg = [SETTINGS["ridge"]*math.fsum(M[i][i] for M,_,_ in moments)/len(moments) for i in range(N)]
    def components(b):
        losses, gradients = [], []
        for M,u,c in moments:
            mb = [dot(row,b) for row in M]
            losses.append(c+dot(mb,b)-2*dot(u,b))
            gradients.append([2*(v-z) for v,z in zip(mb,u)])
        high = max(losses)
        raw = [math.exp(temp*(l-high)) for l in losses]
        total = math.fsum(raw)
        weights = [v/total for v in raw]
        loss = high+math.log(total/len(raw))/temp+math.fsum(a*x*x for a,x in zip(reg,b))
        return loss,weights,gradients
    b = [0.]*N
    for _ in range(48):
        loss,weights,gs = components(b)
        avg = [math.fsum(w*g[i] for w,g in zip(weights,gs)) for i in range(N)]
        grad = [v+2*r*x for v,r,x in zip(avg,reg,b)]
        if max(map(abs,grad)) < 2e-11: return b
        hess = [[math.fsum(w*(2*m[0][i][j]+temp*(g[i]-avg[i])*(g[j]-avg[j]))
                             for w,g,m in zip(weights,gs,moments)) for j in range(N)] for i in range(N)]
        for i in range(N): hess[i][i] += 2*reg[i]
        step = solve(hess,grad)
        improvement = dot(grad,step)
        if not math.isfinite(improvement) or improvement<=0:
            raise ValueError("Direction de Newton invalide.")
        if improvement < 1e-20:
            return [v-z for v,z in zip(b,step)]
        for power in range(32):
            a = 2.**(-power)
            cand = [v-a*z for v,z in zip(b,step)]
            if components(cand)[0] <= loss-1e-4*a*improvement+2e-15:
                b = cand
                break
        else: raise ValueError("La recherche du pas de Newton a échoué.")
    raise ValueError("Le calibrage robuste n’a pas convergé.")

def fit_profile(by_day, books, futures, sessions, windows, rate, ui):
    periods = hedge.day_periods(sessions,windows)
    trends = market_trends(by_day,futures,sessions,windows)
    monthly, daily_info = defaultdict(list), []
    for i,(day,nxt) in enumerate(zip(sessions,sessions[1:])):
        ui.update("Transitions historiques du delta V3",i,len(sessions)-1,"intervalles",str(day))
        if not hedge.adjacent(day,nxt,periods): continue
        info = []
        for row,move,change in hedge.completed(by_day.get(day,()),day,nxt,books,futures,rate):
            feats = features(row,trends[day,row["expiry"]])
            iv_error = change-row["iv_delta"]*move
            flat_error = change-row["black_delta"]*move
            monthly[day.isoformat()[:7]].append((feats,move,iv_error,flat_error))
            info.append((move*feats[-1])**2)
        if info: daily_info.append(math.fsum(info)/len(info))
    ui.update("Transitions historiques du delta V3",len(sessions)-1,len(sessions)-1,"intervalles","terminées",True)
    if len(monthly)<3 or not daily_info or math.fsum(daily_info)<=0:
        raise ValueError("Au moins trois mois et une exposition au régime de stress sont nécessaires.")
    moments = []
    for i,(month,rows) in enumerate(sorted(monthly.items())):
        ui.update("Ajustement robuste par mois",i,len(monthly),"mois",month)
        moments.append(month_moments(rows))
    b = robust_fit(moments)
    ui.update("Ajustement robuste par mois",len(monthly),len(monthly),"mois","coefficients estimés",True)
    return {"version":3, "settings":dict(SETTINGS), "features":list(FEATURES),
            "coefficients":b, "daily_information":math.fsum(daily_info)/len(daily_info),
            "training_rate":rate, "training_cutoff":max(w[1] for w in windows),
            "training_months":sorted(monthly), "training_observations":{m:len(x) for m,x in sorted(monthly.items())},
            "training_intervals":len(daily_info)}

def validate(profile):
    if profile.get("version")!=3 or profile.get("settings")!=SETTINGS or profile.get("features")!=list(FEATURES):
        raise ValueError("Le profil ne correspond pas à la règle V3.")
    b = profile["coefficients"]
    if len(b)!=N or not all(map(math.isfinite,b)) or not (math.isfinite(profile["daily_information"]) and profile["daily_information"]>0):
        raise ValueError("Coefficients ou information du profil V3 invalides.")
    date.fromisoformat(profile["training_cutoff"])
    return profile

def decisions(by_day, books, futures, sessions, windows, rate, profile, ui):
    validate(profile)
    periods = hedge.day_periods(sessions,windows)
    trends = market_trends(by_day,futures,sessions,windows)
    cutoff = date.fromisoformat(profile["training_cutoff"])
    prior = SETTINGS["prior_sessions"]*profile["daily_information"]
    decay = 2**(-1/SETTINGS["update_half_life"])
    b = profile["coefficients"]
    previous = None
    state,positions = {},{}
    for i,day in enumerate(sessions):
        ui.update("Couverture V3 à la clôture",i,len(sessions),"séances",str(day))
        if not hedge.adjacent(previous,day,periods) or previous<=cutoff:
            state.clear()
        else:
            for e in list(state):
                if e<=day:
                    del state[e]
                else:
                    state[e][0] *= decay
                    state[e][1] *= decay
            updates = {}
            for row,move,change in hedge.completed(by_day.get(previous,()),previous,day,books,futures,rate):
                # Retrieve the preliminary hedge actually issued at the previous close.
                _,base,_,g,_,_,_ = positions[hedge.key(row)]
                x = g*(row["session_delta"]-base)*move
                y = change-base*move
                vals = updates.setdefault(row["expiry"],[0.,0.,0])
                vals[0] += x*x
                vals[1] += x*y
                vals[2] += 1
            for e,(xx,xy,n) in updates.items():
                vals = state.setdefault(e,[0.,0.,0])
                vals[0] += xx/n
                vals[1] += xy/n
                vals[2] += 1
        for row in by_day.get(day,()):
            e = row["expiry"]
            if (day,e) not in futures: continue
            trend = trends[day,e]
            if day<=cutoff:
                positions[hedge.key(row)] = (row["black_delta"],row["black_delta"],0.,0.,trend,0,"black_before_cutoff")
                continue
            base = row["iv_delta"]+dot(features(row,trend),b)
            xx,xy,n = state.get(e,(0.,0.,0))
            w = clip(xy/(prior+xx),0.,1.)
            g = gate(row["black_vol"])
            positions[hedge.key(row)] = (base+w*g*(row["session_delta"]-base),base,w,g,trend,n,"v3")
        previous = day
    ui.update("Couverture V3 à la clôture",len(sessions),len(sessions),"séances",f"{len(positions)} positions",True)
    return positions
