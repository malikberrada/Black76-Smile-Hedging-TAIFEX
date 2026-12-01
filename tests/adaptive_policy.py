"""Test the timing of V3 ratios, its monthly fit, and a hand-computed update."""
from datetime import date, timedelta
import math
from scripts import adaptive_hedge as policy

def check_v3(ui):
    ds=[date(2025,6,9)+timedelta(days=i) for i in range(5)]
    expiry=date(2025,7,16)
    windows=[(ds[0].isoformat(),ds[-1].isoformat())]
    profile={"version":3,"settings":dict(policy.SETTINGS),"features":list(policy.FEATURES),
             "training_cutoff":"2024-10-31","coefficients":[-.01,-.04,.02,.06,.04],"daily_information":1.2e-6}
    by, books, futures = {},{},{}
    for i,day in enumerate(ds):
        futures[day,expiry]=100.+i
        by[day]=[]
        for k,test in ((100,0),(102,1)):
            mid=(2+.6*i+.1*i*i) if not test else 1+.3*i
            books.setdefault((day,expiry),{})[k,"C"]=(mid-.01,mid+.01)
            by[day].append(dict(day=day,expiry=expiry,strike=k,side="C",split=test,mid=mid,black_vol=.32,
                                iv_delta=.4,scaled_vega=.36,delta_shape=-.04,session_delta=.69,black_delta=.44))
    def replay(series=ds,marks=books,prices=by,tx=futures,periods=windows,prof=profile):
        return policy.decisions(prices,marks,tx,series,periods,.02,prof,ui)
    def require(condition,description):
        if not condition: raise ValueError("Échec du contrôle V3 : "+description)
    base=replay()
    ident=lambda day:(day,expiry,102,"C")
    for n in range(1,len(ds)):
        prefix=replay(series=ds[:n])
        require(all(base[k]==v for k,v in prefix.items()),"positions antérieures à la fin du préfixe")
    changed={k:dict(v) for k,v in books.items()}
    for pairs in changed.values():pairs[102,"C"]=(20.,21.)
    pr={d:[{**r,"mid":40.} if r["split"] else r for r in rs] for d,rs in by.items()}
    require(replay(marks=changed,prices=pr)==base,"exclusion des prix réservés")
    tx=dict(futures);tx[ds[3],expiry]=75.
    shocked=replay(tx=tx)
    require(all(v==shocked[k] for k,v in base.items() if k[0]<ds[3]),"variation future du TX")
    require(shocked[ident(ds[3])]!=base[ident(ds[3])],"mise à jour à la clôture du choc")
    h,pre,w,g,trend,n,_=base[ident(ds[1])]
    old=base[ident(ds[0])][1]
    move=.01
    x=g*(.69-old)*move
    y=(2.7-2*math.exp(.02/365))/100-old*move
    expected=max(0.,min(1.,x*y/(20*profile["daily_information"]+x*x)))
    require(abs(w-expected)<1e-12 and n==1,"poids calculé sur une transition")
    z=math.log(101/100)/(.32*math.sqrt(1/365))
    require(abs(trend-z/2)<1e-12 and abs(h-pre-w*g*(.69-pre))<1e-12,"tendance et position")
    require(ident(ds[-1]) in base,"dernière clôture sans résultat futur")
    cuts=[(ds[0].isoformat(),ds[1].isoformat()),(ds[2].isoformat(),ds[-1].isoformat())]
    restarted=replay(periods=cuts)[ident(ds[2])]
    require(restarted[2]==0 and restarted[4:6]==(0.,0),"remise à zéro de la fenêtre")
    pg={**profile,"training_cutoff":ds[1].isoformat()}
    guarded=replay(prof=pg)
    require(all(v[0]==.44 and v[-1]=="black_before_cutoff" for k,v in guarded.items() if k[0]<=ds[1]),"protection de la date d’apprentissage")
    eye=[[float(i==j) for j in range(5)] for i in range(5)]
    rhs=[.1,.05,-.37,.02,-.04]
    estimate=policy.robust_fit([(eye,rhs,1.)]*3)
    require(max(abs(x-y/(1+policy.SETTINGS["ridge"])) for x,y in zip(estimate,rhs))<1e-10,"solution analytique du calibrage")
    return {"prefixes":len(ds)-1,"heldout_marks_excluded":True,"next_futures_cannot_change_prior_positions":True,
            "manual_momentum_and_weight":True,"window_reset":True,"historical_cutoff_guard":True,
            "ridge_solution_verified":True}
