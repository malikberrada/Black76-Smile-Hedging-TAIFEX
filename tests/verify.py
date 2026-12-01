"""Independent scalar integration, analytic limits, convexity, tree and stochastic tests."""
import json
import math

def norm(x): return .5*math.erfc(-x/math.sqrt(2))
def euro(f,k,s,normal,sign):
    if s==0: return max(0.,sign*(f-k))
    if normal:
        z=sign*(f-k)/s
        return s*(z*norm(z)+math.exp(-.5*z*z)/math.sqrt(2*math.pi))
    d1=math.log(f/k)/s+.5*s
    return sign*(f*norm(sign*d1)-k*norm(sign*(d1-s)))

def midpoint_shock(f,k,t,r,v,sv,j,lam,normal,sign):
    # Uniform midpoint integration in event time, independent of native Gauss nodes.
    def component(s,event):
        m=f-lam*j*s+j*event if normal else f*math.exp(-lam*j*s)*(1+j*event)
        return euro(m,k,math.sqrt(v*v*s+sv*sv*(t-s)),normal,sign)
    n=24000;dt=t/n
    continuous=math.fsum(lam*math.exp(-lam*(i+.5)*dt)*component((i+.5)*dt,1) for i in range(n))*dt
    return math.exp(-r*t)*(math.exp(-lam*t)*component(t,0)+continuous)

def session_hedge_reference(f,k,t,r,v,sv,j,lam,sign):
    # Direct raw moments, integrated by the composite midpoint rule independently on both segments.
    h=min(t,1./252)
    def moments(s,event):
        u=min(h,s)
        vh=v*v*u+sv*sv*(h-u)
        sd=math.sqrt(v*v*s+sv*sv*(t-s))
        mh=f*math.exp(-lam*j*u)*(1+j if event and s<=h else 1.)
        mt=f*math.exp(-lam*j*s)*(1+j if event else 1.)
        cross=mh*euro(mt*math.exp(vh),k,sd,False,sign)
        return cross,mh*mh*math.exp(vh),euro(mt,k,sd,False,sign)
    terms=[tuple(math.exp(-lam*t)*x for x in moments(t,False))]
    for start,end in ((0.,h),(h,t)):
        n=12000;dt=(end-start)/n
        for i in range(n):
            s=start+(i+.5)*dt;w=dt*lam*math.exp(-lam*s)
            terms.append(tuple(w*x for x in moments(s,True)))
    cross,second,price=map(math.fsum,zip(*terms))
    return math.exp(-r*(t-h))*(cross-f*price)/(second-f*f)

def american_tree(f,k,t,r,v,steps):
    dt=t/steps;u=math.exp(v*math.sqrt(dt));p=1/(1+u);d=math.exp(-r*dt)
    values=[max(0,k-f*u**(2*i-steps)) for i in range(steps+1)]
    for level in range(steps-1,-1,-1):
        for i in range(level+1):
            values[i]=max(k-f*u**(2*i-level),d*((1-p)*values[i]+p*values[i+1]))
    return values[0]

def verify(exe,backend,ui,invoke):
    vals={}
    def quote(**args):
        cmd=[exe,"price","--backend",backend]
        for k,v in args.items(): cmd+=["--"+k.replace("_","-"),str(v)]
        return json.loads(invoke(cmd,ui,"Test de valorisation"))
    def same(name,a,b,tol):
        vals[name]={"actual":a,"reference":b,"abs_difference":abs(a-b),"tolerance":tol}
        if not (math.isfinite(a) and math.isfinite(b) and abs(a-b)<=tol):
            raise ValueError(f"{name} : résultat {a}, référence {b}, tolérance {tol}")
    args=dict(level=100,strike=103,years=.8,rate=.025,vol=.21,stress_vol=.44,hazard=0,jump=0)
    row=quote(**args)
    same("Black 76",row["price"],math.exp(-.025*.8)*euro(100,103,.21*math.sqrt(.8),False,-1),1e-10)
    signed=dict(model="normal",level=-37.63,strike=-35,years=1/365,rate=.02,vol=36,stress_vol=60,hazard=0,jump=0)
    row=quote(**signed)
    same("Bachelier, niveau WTI du 20 avril 2020",row["price"],math.exp(-.02/365)*euro(-37.63,-35,36/math.sqrt(365),True,-1),1e-10)
    same("Niveau et strike nuls",quote(**{**signed,"level":0,"strike":0})["price"],
         math.exp(-.02/365)*36/math.sqrt(365*2*math.pi),1e-10)
    for normal in (False,True):
        f,k,v,sv,j=(100,96,.18,.39,-.09) if not normal else (-8.,2.,18.,39.,-9.)
        base=dict(model="normal" if normal else "log",level=f,strike=k,years=.45,rate=.05,
                  vol=v,stress_vol=sv,jump=j,hazard=2.2)
        abc=quote(**base)
        same("Intégration indépendante "+base["model"],abc["price"],midpoint_shock(f,k,.45,.05,v,sv,j,2.2,normal,-1),2e-6)
        if not normal:
            same("Couverture à une séance, intégration indépendante",abc["european_session_hedge"],
                 session_hedge_reference(f,k,.45,.05,v,sv,j,2.2,-1),2e-6)
        arr=[quote(**{**base,"strike":k+h})["price"] for h in (-4,-2,0,2,4)]
        if min(arr[i+1]-arr[i] for i in range(4))<0 or min(arr[i+2]-2*arr[i+1]+arr[i] for i in range(3))<-1e-10:
            raise ValueError("Monotonie ou convexité en strike")
        base.update(rate_vol=.04,rate_speed=.25,rho=-.7)
        b=quote(**base);c=quote(**base,side="call")
        same("Parité stochastique "+base["model"],c["price"]-b["price"],b["discount"]*(b["payment_forward"]-k),2e-10)
        inv=quote(**{**base,"level":b["payment_forward"]},underlying="forward")
        same("Inversion forward/futures "+base["model"],inv["future"],f,2e-10)
        am=quote(**base,style="american",steps=24,paths=8192,seed=17386)
        same("Simulation taux corrélés "+base["model"],am["european_mc"],b["price"],5*am["european_mc_se"]+2e-5)
    am=quote(style="american",level=100,strike=115,years=1,rate=.11,vol=.25,stress_vol=.25,
             hazard=0,jump=0,steps=64,paths=24576,seed=2098)
    tree=.5*(american_tree(100,115,1,.11,.25,500)+american_tree(100,115,1,.11,.25,501))
    same("Put américain sur futures contre arbre indépendant",am["price"],tree,.12+5*am["standard_error"])
    if am["price"]<=am["european"] or am["exercise_early_fraction"]<=0:
        raise ValueError("La prime d'exercice anticipé du scénario de référence doit être positive.")
    vals["american_exercise"]={k:am[k] for k in ("price","european","standard_error","exercise_early_fraction","policy","exercise_dates")}
    from .holdout import check_holdout
    vals["Affectation et parité insensibles aux prix réservés"]=check_holdout(ui)
    from .hedge_causality import check_policy
    vals["Chronologie de la couverture optimisée"]=check_policy(ui)
    from .adaptive_policy import check_v3
    vals["Chronologie et estimation V3"]=check_v3(ui)
    return {"passed":True,"checks":vals}
