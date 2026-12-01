#pragma once
#include "model.hpp"

namespace bb {
// Same-expiry, positive log-futures law under deterministic rates.
struct HedgeInput { Market m; Law law; Quote quote; double model_price; };
struct HedgeFactors { double iv_delta, scaled_vega, session_delta, delta_shape; };
struct HedgeMoments { double covariance, variance; };

BBHD void add_moments(const HedgeInput& in,double h,double pre,bool event,double weight,HedgeMoments& out) {
    const auto& l=in.law;
    const double before=fmin(h,pre);
    const double var_h=l.vol*l.vol*before+l.stress*l.stress*(h-before);
    const double sd=sqrt(l.vol*l.vol*pre+l.stress*l.stress*(in.m.t-pre));
    const double m_h=exp(-l.hazard*l.jump*before)*(event && pre<=h ? 1+l.jump : 1.);
    const double m_T=exp(-l.hazard*l.jump*pre)*(event ? 1+l.jump : 1.);
    const double strike=in.quote.k/in.m.f, logk=log(strike), logm=log(m_T);
    const double vanilla=black(m_T,logm,strike,logk,sd,in.quote.sign);
    const double shifted=black(m_T*exp(var_h),logm+var_h,strike,logk,sd,in.quote.sign);
    // Exponential tilting by the first-session futures level shifts the terminal mean.
    out.covariance+=weight*(m_h*(shifted-vanilla)+(m_h-1.)*vanilla);
    out.variance+=weight*(m_h*m_h*expm1(var_h)+(m_h-1.)*(m_h-1.));
}
BBHD HedgeFactors hedge_factors(const HedgeInput& in) {
    const auto& m=in.m; const auto& q=in.quote; const auto& law=in.law;
    const double logf=log(m.f);
    const double target=in.model_price/m.disc;
    double lo=0.,hi=5.;
    // Widen the standard deviation bracket for unusually dispersed custom panels.
    while(hi<40 && black(m.f,logf,q.k,q.logk,hi,q.sign)<target) hi*=2;
    for(int i=0;i<43;++i) {
        double mid=.5*(lo+hi);
        if(black(m.f,logf,q.k,q.logk,mid,q.sign)<target) lo=mid; else hi=mid;
    }
    const double sd=.5*(lo+hi), d1=log(m.f/q.k)/sd+.5*sd;
    const double implied=m.disc*q.sign*cdf(q.sign*d1);
    const double h=fmin(m.t,1./252);
    HedgeMoments moments={0.,0.};
    add_moments(in,h,m.t,false,exp(-law.hazard*m.t),moments);
    for(int part=0;part<2 && law.hazard>0;++part) {
        double left=part?h:0., width=part?m.t-h:h;
        if(width<=0) continue;
        for(int i=0;i<nodes;++i) {
            double node,w;gauss_point(i,node,w);
            double pre=left+width*node;
            add_moments(in,h,pre,true,law.hazard*exp(-law.hazard*pre)*width*w,moments);
        }
    }
    const double discount_to_h=exp(log(m.disc)*((m.t-h)/m.t));
    const double ratio=moments.variance>0. ? discount_to_h*moments.covariance/moments.variance : implied;
    const double v=m.disc*phi(d1);
    return {implied,v,ratio,v*fmax(-3.,fmin(3.,d1))};
}
}
