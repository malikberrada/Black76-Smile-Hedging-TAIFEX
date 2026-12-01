#pragma once
#include "model.hpp"
#include <string>
namespace bb {
struct PathConfig { Market m; Law l; double rate, strike; int sign, steps; };
struct State { double f, x, disc; int stress; };
struct Segment { double t, root, b, decay, wr_loading, integral_sd; };
BBHD Segment segment(double a,double t) {
    if(t==0) return {0,0,0,1,0,0};
    double g=G(a,t),h=H(a,t);
    return {t,sqrt(t),B(a,t),exp(-a*t),g/t,sqrt(fmax(0.,h-g*g/t))};
}
// Philox4x32-10 uses disjoint counters per (seed, path, block). All variates
// are indexed independently of launch order, OpenMP scheduling and batch size.
struct Rng {
    std::uint64_t path,seed;
    std::uint32_t block=0,buf[4]={0,0,0,0};
    int index=4;
    bool spare=false;
    double stored=0;
    BBHD Rng(std::uint64_t p,std::uint64_t s):path(p),seed(s){}
    BBHD double uniform() {
        if(index==4) {
            std::uint32_t x=block++,y=0,z=std::uint32_t(path),w=std::uint32_t(path>>32);
            std::uint32_t k0=std::uint32_t(seed),k1=std::uint32_t(seed>>32);
            for(int r=0;r<10;++r) {
                std::uint64_t a=0xd2511f53ULL*x,b=0xcd9e8d57ULL*z;
                std::uint32_t nx=std::uint32_t(b>>32)^y^k0,nz=std::uint32_t(a>>32)^w^k1;
                x=nx;y=std::uint32_t(b);z=nz;w=std::uint32_t(a);
                k0+=0x9e3779b9U;k1+=0xbb67ae85U;
            }
            buf[0]=x;buf[1]=y;buf[2]=z;buf[3]=w;index=0;
        }
        return (double(buf[index++])+.5)/4294967296.;
    }
    BBHD double normal() {
        if(spare){spare=false;return stored;}
        double radius=sqrt(-2*log(uniform())),angle=6.2831853071795864769*uniform();
        stored=radius*sin(angle);spare=true;return radius*cos(angle);
    }
};
BBHD void evolve(const PathConfig& c,const Segment& s,State& p,double& integral,Rng& rng) {
    double vol=p.stress?c.l.stress:c.l.vol, wf;
    if(c.m.eta!=0) {
        double wr=s.root*rng.normal();
        double vi=s.wr_loading*wr+s.integral_sd*rng.normal();
        wf=c.m.rho*wr+sqrt(fmax(0.,1-c.m.rho*c.m.rho))*s.root*rng.normal();
        integral+=p.x*s.b+c.m.eta*vi;
        p.x=s.decay*p.x+c.m.eta*(wr-c.m.a*vi);
    } else wf=s.root*rng.normal();
    double drift=p.stress ? 0 : -c.l.hazard*c.l.jump;
    if(c.m.normal) p.f+=drift*s.t+vol*wf;
    else p.f*=exp((drift-.5*vol*vol)*s.t+vol*wf);
}
BBHD void simulate_one(const PathConfig& c,std::uint64_t seed,std::uint64_t path,
                       State* out,int stride,int col) {
    Rng rng(path,seed);
    double hit=c.l.hazard>0 ? -log(rng.uniform())/c.l.hazard : 1.e100;
    double dt=c.m.t/c.steps;
    Segment full=segment(c.m.a,dt);
    State p={c.m.f,0.,1.,0};
    for(int s=0;s<c.steps;++s) {
        double start=s*dt, end=(s+1)*dt, integral=c.rate*dt;
        if(c.m.eta!=0) integral+=.5*c.m.eta*c.m.eta*(H(c.m.a,end)-H(c.m.a,start));
        if(hit>=start && hit<end && !p.stress) {
            evolve(c,segment(c.m.a,hit-start),p,integral,rng);
            if(c.m.normal) p.f+=c.l.jump; else p.f*=1.+c.l.jump;
            p.stress=1;
            evolve(c,segment(c.m.a,end-hit),p,integral,rng);
        } else evolve(c,full,p,integral,rng);
        p.disc*=exp(-integral);
        out[s*stride+col]=p;
    }
}
struct American {
    double value,se,euro_mc,euro_se,early_fraction,alpha;
    std::string policy;
};
American american(const PathConfig&,bool gpu,int paths,std::uint64_t seed);
}
