"""Independent pricing replay of every held-out quote with a 64-node quadrature."""
import csv
from datetime import date
import math
from .market import is_test

def gauss_unit(n):
    pts=[]
    for i in range(n//2):
        z=math.cos(math.pi*(i+.75)/(n+.5))
        for _ in range(32):
            a,b=1.,z
            for j in range(2,n+1): a,b=b,((2*j-1)*z*b-(j-1)*a)/j
            dp=n*(z*b-a)/(z*z-1)
            step=b/dp
            if abs(step)<2e-16: break
            z-=step
        w=1/((1-z*z)*dp*dp)
        pts.extend([((1-z)/2,w),((1+z)/2,w)])
    return pts

def black(f,k,sd,sign):
    if sd<=1e-14: return max(0.,sign*(f-k))
    d=math.log(f/k)/sd
    return .5*sign*(f*math.erfc(-sign*(d+sd/2)/math.sqrt(2))-
                    k*math.erfc(-sign*(d-sd/2)/math.sqrt(2)))

def replay(path,rate,expected,ui):
    ab=gauss_unit(64)
    errors=[];b_errors=[];native=[];key=None;branches=[];seen=set()
    with path.open(newline="",encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            day=date.fromisoformat(row["day"]);exp=date.fromisoformat(row["expiry"]);k=int(row["strike"])
            if bool(int(row["split"]))!=is_test(exp,k): raise ValueError("Affectation train/test incohérente")
            if not int(row["split"]): continue
            side=row["side"];idx=day,exp,k,side
            if idx in seen: raise ValueError("Contrat dupliqué dans l'audit")
            seen.add(idx)
            sign=1 if side=="C" else -1
            if key!=(day,exp):
                key=day,exp;ui.update("Audit indépendant à 64 nœuds",len(errors),expected,"prix",str(day)+" / "+str(exp))
                t=(exp-day).days/365;f=float(row["forward"]);disc=math.exp(-rate*t)
                v=float(row["base_vol"]);sv=float(row["stress_vol"]);j=float(row["jump"])
                h=float(row["hazard"])*t;bs=float(row["black_vol"])*math.sqrt(t)
                branches=[(math.exp(-h),f*math.exp(-h*j),v*math.sqrt(t))]
                if h:
                    branches += [(w*h*math.exp(-h*u),f*(1+j)*math.exp(-h*j*u),math.sqrt(t*(u*v*v+(1-u)*sv*sv)))
                                 for u,w in ab]
            ref=disc*math.fsum(w*black(m,k,sd,sign) for w,m,sd in branches)
            mid=float(row["mid"])
            native.append(float(row["model"])-ref)
            errors.append((ref-mid)**2);b_errors.append((disc*black(f,k,bs,sign)-mid)**2)
    if len(native)!=expected: raise ValueError("Nombre de prix audités incohérent.")
    ui.update("Audit indépendant à 64 nœuds",expected,expected,"prix","terminé",True)
    return {"n":expected,"independent_black_rmse":math.sqrt(math.fsum(b_errors)/expected),
            "independent_model_rmse":math.sqrt(math.fsum(errors)/expected),
            "native_vs_64node_rms":math.sqrt(math.fsum(e*e for e in native)/expected),
            "native_vs_64node_max_abs":max(map(abs,native))}
