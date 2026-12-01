"""Regression checks for the information set used to choose a hedge."""
from datetime import date, timedelta
import math
from scripts import hedge

def check_policy(ui):
    sessions = [date(2025, 4, 1)+timedelta(days=i) for i in range(5)]
    expiry = date(2025, 4, 16)
    profile = {"training_cutoff":"2024-10-31", "coefficients":[-.1,.01,-.02],
               "daily_information":2.5e-6, "prior_weight":.2}
    windows = [(sessions[0].isoformat(), sessions[-1].isoformat())]
    futures, books, by_day = {}, {}, {}
    for i, day in enumerate(sessions):
        futures[day, expiry] = 100.+i
        by_day[day] = []
        for k, test in [(100, 0), (105, 1)]:
            value = (2.+.4*i+.1*i*i) if not test else 1.+.25*i
            books.setdefault((day,expiry), {})[k,"C"] = (value-.05, value+.05)
            by_day[day].append(dict(day=day, expiry=expiry, strike=k, side="C", split=test,
                                    mid=value, iv_delta=.42, scaled_vega=.34, session_delta=.72,
                                    black_delta=.5, black_vol=.21))
    def make(book=books, sess=sessions, win=windows, prices=by_day, policy=profile):
        return hedge.decisions(prices,book,futures,sess,win,.02,policy,ui)
    base = make()
    def require(condition, label):
        if not condition:
            raise ValueError("Échec de causalité de la couverture : "+label)
    require(len(base)==2*len(sessions),"positions de la dernière séance incluses")
    for end in range(1, len(sessions)):
        prefix = make(sess=sessions[:end])
        require(all(base[k]==v for k,v in prefix.items()), "identité sur le préfixe")
    marked = {k:dict(v) for k,v in books.items()}
    for vals in marked.values():
        vals[105, "C"] = (.01,100.)
    priced = {day:[{**r,"mid":300.} if r["split"] else r for r in rows] for day,rows in by_day.items()}
    require(base==make(marked,prices=priced), "perturbation des marques réservées")
    changed = {k:dict(v) for k,v in books.items()}
    changed[sessions[2],expiry][100,"C"] = (15.,16.)
    after = make(changed)
    require(all(after[k]==v for k,v in base.items() if k[0]<sessions[2]), "observation future")
    require(any(after[k]!=v for k,v in base.items() if k[0]>=sessions[2]), "mise à jour à réception d’une marque")
    row = by_day[sessions[0]][0]
    h = hedge.empirical(row, profile["coefficients"])
    move = 1./100
    change = (2.5-2.*math.exp(.02/365))/100
    x = (.72-h)*move
    a = 20*profile["daily_information"]
    weight = min(1.,max(0.,(a*.2+x*(change-h*move))/(a+x*x)))
    require(abs(base[sessions[1],expiry,105,"C"][3]-weight)<1e-12, "mise à jour à une observation")
    split = [(windows[0][0],sessions[1].isoformat()),(sessions[2].isoformat(),windows[0][1])]
    restart = make(win=split)
    require(restart[sessions[2],expiry,105,"C"][3:5]==(.2,0), "remise à zéro entre périodes")
    later_profile = {**profile,"training_cutoff":sessions[1].isoformat()}
    guarded = make(policy=later_profile)
    require(all(v[0]==.5 and v[-1]=="black_before_cutoff" for k,v in guarded.items() if k[0]<=sessions[1]),
            "protection contre l’antidatation")
    require(guarded[sessions[2],expiry,105,"C"][3:5]==(.2,0), "initialisation après la date limite")
    return {"prefixes_compared":len(sessions)-1, "positions_checked":len(base),
            "reserved_marks_independent":True, "last_session_emitted":True,
            "manual_update_matches":True, "window_reset":True, "training_cutoff_enforced":True}
