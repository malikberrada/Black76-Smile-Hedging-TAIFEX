#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define BBHD __host__ __device__ inline
#else
#define BBHD inline
#endif

namespace bb {
struct Law { double vol, stress, jump, hazard; };
struct Market { double f, t, disc, eta, a, rho; bool normal; };
struct Quote { double k, logk, mid; int sign; };
struct Branch { double w, m, logm, sd; };

// Integral of exp(-a u), of B_a(u), and of B_a(u)^2 on [0,t].
// Series avoid catastrophic cancellation for short dates or small mean reversion.
BBHD double B(double a,double t) {
    return a==0 ? t : -expm1(-a*t)/a;
}
BBHD double G(double a,double t) {
    double z=a*t;
    if (fabs(z)<0.01) return t*t*(0.5+z*(-1./6+z*(1./24+z*(-1./120+z/720))));
    return (t-B(a,t))/a;
}
BBHD double H(double a,double t) {
    double z=a*t;
    if (fabs(z)<0.025) return t*t*t*(1./3+z*(-.25+z*(7./60+z*(-1./24+z*(31./2520-z/320)))));
    return (t-2*B(a,t)+B(2*a,t))/(a*a);
}
BBHD double cdf(double x) { return .5*erfc(-0.70710678118654752440*x); }
BBHD double phi(double x) { return .39894228040143267794*exp(-.5*x*x); }
BBHD double intrinsic(double f,double k,int sign) { return fmax(0.,sign*(f-k)); }
BBHD double black(double f,double logf,double k,double logk,double sd,int s) {
    if (sd<=1.e-14) return intrinsic(f,k,s);
    double d=(logf-logk)/sd-.5*sd;
    return fmax(0.,s*(f*cdf(s*(d+sd))-k*cdf(s*d)));
}
BBHD double bachelier(double f,double k,double sd,int s) {
    if (sd<=1.e-14) return intrinsic(f,k,s);
    double d=s*(f-k)/sd;
    return fmax(0.,sd*(d*cdf(d)+phi(d)));
}
// 12-point Gauss-Legendre on [0,1]. The no-event atom has exact mass.
constexpr int nodes=12;
struct Mixture { Branch b[nodes+1]; int count; };
BBHD void gauss_point(int i,double& x,double& w) {
    const double ab[6]={.1252334085114689,.3678314989981802,.5873179542866175,
                         .7699026741943047,.9041172563704749,.9815606342467193};
    const double wt[6]={.2491470458134028,.2334925365383548,.2031674267230659,
                         .1600783285433462,.1069393259953184,.04717533638651183};
    int p=i/2;
    x=.5*(1+(i%2 ? ab[p] : -ab[p])); w=.5*wt[p];
}
BBHD Branch conditional(const Market& m,const Law& l,double pre,bool event,double weight) {
    double post=m.t-pre;
    double cov=0;
    if(m.eta!=0 && m.rho!=0)
        cov=m.rho*m.eta*(l.vol*(G(m.a,m.t)-G(m.a,post))+l.stress*G(m.a,post));
    double mean=m.normal ? m.f-l.hazard*l.jump*pre+(event?l.jump:0.)-cov
        : m.f*exp(-l.hazard*l.jump*pre-cov)*(event?1.+l.jump:1.);
    return {weight,mean,m.normal ? 0. : log(mean),
            sqrt(l.vol*l.vol*pre+l.stress*l.stress*post)};
}
BBHD void build(const Market& m,const Law& l,Mixture& mix) {
    double h=l.hazard*m.t;
    mix.count=h==0 ? 1 : nodes+1;
    mix.b[0]=conditional(m,l,m.t,false,exp(-h));
    for(int i=0;i<mix.count-1;++i) {
        double u,w; gauss_point(i,u,w);
        mix.b[i+1]=conditional(m,l,u*m.t,true,h*w*exp(-h*u));
    }
}
BBHD double value(const Market& m,const Mixture& mix,const Quote& q) {
    double v=0;
    for(int i=0;i<mix.count;++i) {
        const auto& b=mix.b[i];
        v+=b.w*(m.normal?bachelier(b.m,q.k,b.sd,q.sign):black(b.m,b.logm,q.k,q.logk,b.sd,q.sign));
    }
    return m.disc*v;
}
BBHD double price(const Market& m,const Law& l,const Quote& q) {
    Mixture mix; build(m,l,mix); return value(m,mix,q);
}
BBHD double forward(const Market& m,const Law& l) {
    Mixture mix; build(m,l,mix);
    double f=0;
    for(int i=0;i<mix.count;++i) f+=mix.b[i].w*mix.b[i].m;
    return f;
}
BBHD double delta(const Market& m,const Law& l,const Quote& q) {
    Mixture mix; build(m,l,mix); double result=0;
    for(int i=0;i<mix.count;++i) {
        const auto& b=mix.b[i];
        double n;
        if(b.sd<=1e-14) n=b.m==q.k?.5:double(q.sign*(b.m-q.k)>0.);
        else {
            double d=m.normal?(b.m-q.k)/b.sd:(b.logm-q.logk)/b.sd+.5*b.sd;
            n=cdf(q.sign*d);
        }
        result+=b.w*(m.normal?1.:b.m/m.f)*q.sign*n;
    }
    return m.disc*result;
}
// Local quadratic hedge with the futures at deterministic rates, before the shock.
BBHD double jump_hedge(const Market& m,const Law& l,const Quote& q) {
    double d=delta(m,l,q);
    if(l.hazard==0 || l.jump==0) return d;
    double j=m.normal ? l.jump : m.f*l.jump;
    double diffusion=m.normal ? l.vol : m.f*l.vol;
    Market after=m; after.f+=j;
    Law stressed={l.stress,l.stress,0.,0.};
    double change=price(after,stressed,q)-price(m,l,q);
    return (diffusion*diffusion*d+l.hazard*j*change)/(diffusion*diffusion+l.hazard*j*j);
}
// Parallel sensitivity to base volatility with the stress/base ratio held fixed.
BBHD double vega(const Market& m,Law l,const Quote& q) {
    double eps=1e-4, step=eps*l.vol;
    Law up=l,down=l;
    up.vol*=1+eps; up.stress*=1+eps;
    down.vol*=1-eps; down.stress*=1-eps;
    return (price(m,up,q)-price(m,down,q))/(2*step);
}
} // namespace bb
