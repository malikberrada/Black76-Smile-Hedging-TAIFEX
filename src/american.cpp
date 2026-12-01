#include "paths.hpp"
#include "backend.hpp"
#include "progress.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <vector>
namespace bb {
namespace {
constexpr int nf=7;
using Vec=std::array<double,nf>;
struct Equation { double a[nf][nf]={}, rhs[nf]={}; int n=0; };
struct Rule { Vec b{}; bool fitted=false; };
using DateRule=std::array<Rule,2>;
Vec basis(const PathConfig& c,const State& p) {
    double scale=(c.m.normal?1.:c.m.f)*std::max(c.l.vol,c.l.stress)*std::sqrt(c.m.t);
    double z=std::clamp((p.f-c.strike)/std::max(1e-12,scale),-8.,8.);
    double y=c.m.eta ? std::clamp(p.x/(c.m.eta*std::sqrt(c.m.t)),-6.,6.):0.;
    return {1.,z,z*z,z*z*z,y,y*y,y*z};
}
void accumulate(Equation& e,const Vec& x,double v) {
    ++e.n;
    for(int i=0;i<nf;++i) {
        e.rhs[i]+=x[i]*v;
        for(int j=0;j<=i;++j) e.a[i][j]+=x[i]*x[j];
    }
}
Rule solve(Equation e) {
    if(e.n<4*nf) return {};
    for(int i=0;i<nf;++i) {
        for(int j=i+1;j<nf;++j) e.a[i][j]=e.a[j][i];
        e.a[i][i]+=1.e-8*std::max(double(e.n),e.a[i][i]);
    }
    for(int i=0;i<nf;++i) {
        int pivot=i;
        for(int j=i+1;j<nf;++j) if(std::abs(e.a[j][i])>std::abs(e.a[pivot][i])) pivot=j;
        if(std::abs(e.a[pivot][i])<1.e-13) return {};
        std::swap(e.a[i],e.a[pivot]);std::swap(e.rhs[i],e.rhs[pivot]);
        double divisor=e.a[i][i];
        for(int k=i;k<nf;++k) e.a[i][k]/=divisor;
        e.rhs[i]/=divisor;
        for(int j=0;j<nf;++j) if(j!=i) {
            double factor=e.a[j][i];
            for(int k=i;k<nf;++k) e.a[j][k]-=factor*e.a[i][k];
            e.rhs[j]-=factor*e.rhs[i];
        }
    }
    Rule rule;rule.fitted=true;std::copy(e.rhs,e.rhs+nf,rule.b.begin());return rule;
}
bool exercise(const PathConfig& c,const State& p,const DateRule& rules,double imm) {
    const auto& r=rules[p.stress];
    if(!r.fitted || imm<=0) return false;
    auto x=basis(c,p);
    return imm>=std::inner_product(x.begin(),x.end(),r.b.begin(),0.);
}
void simulate(const PathConfig& c,bool gpu,std::uint64_t seed,int first,int n,State* out) {
#ifdef BB_CUDA
    if(gpu) {cuda_paths(c,seed,first,n,out);return;}
#else
    (void)gpu;
#endif
    #pragma omp parallel for schedule(static)
    for(int j=0;j<n;++j) simulate_one(c,seed,first+j,out,n,j);
}
struct Stats {
    int n=0;double avg=0,m2=0;
    void add(double x){++n;double d=x-avg;avg+=d/n;m2+=d*(x-avg);}
    double se()const{return std::sqrt(std::max(0.,m2)/((double(n)-1)*n));}
};
}
American american(const PathConfig& c,bool gpu,int n,std::uint64_t seed) {
    constexpr int batch=2048;
    auto payoff=[&](const State& p){return intrinsic(p.f,c.strike,c.sign);};
    Quote q={c.strike,c.m.normal?0.:std::log(c.strike),0.,c.sign};
    double european=price(c.m,c.l,q);
    std::vector<DateRule> rules(c.steps-1);
    std::vector<State> chunk(size_t(std::min(n,batch))*c.steps), train(size_t(n)*c.steps);
    auto simulate_block=[&](int first,int count){simulate(c,gpu,seed,first,count,chunk.data());};
    progress("Simulation apprentissage",0,n,"trajectoires");
    for(int i=0;i<n;i+=batch) {
        int count=std::min(batch,n-i);simulate_block(i,count);
        for(int s=0;s<c.steps;++s) std::copy_n(chunk.data()+s*count,count,train.data()+size_t(s)*n+i);
        progress("Simulation apprentissage",i+count,n,"trajectoires");
    }
    std::vector<double> cash(n),terminal(n);
    for(int i=0;i<n;++i) {
        auto& p=train[size_t(c.steps-1)*n+i];terminal[i]=cash[i]=p.disc*payoff(p);
    }
    progress("Politique exercice",0,c.steps-1,"dates");
    for(int s=c.steps-2;s>=0;--s) {
        Equation equations[2];
        auto row=train.data()+size_t(s)*n;
        for(int i=0;i<n;++i) if(payoff(row[i])>0) accumulate(equations[row[i].stress],basis(c,row[i]),cash[i]/row[i].disc);
        for(int j=0;j<2;++j) rules[s][j]=solve(equations[j]);
        for(int i=0;i<n;++i) {
            double imm=payoff(row[i]);
            if(exercise(c,row[i],rules[s],imm)) cash[i]=row[i].disc*imm;
        }
        progress("Politique exercice",c.steps-1-s,c.steps-1,"dates");
    }
    train.clear();train.shrink_to_fit();
    double ex=std::accumulate(terminal.begin(),terminal.end(),0.)/n,ey=std::accumulate(cash.begin(),cash.end(),0.)/n;
    double xx=0,xy=0;
    for(int i=0;i<n;++i){xx+=(terminal[i]-ex)*(terminal[i]-ex);xy+=(terminal[i]-ex)*(cash[i]-ey);}
    double alpha=xx>0?std::clamp(xy/xx,0.,2.):0.;
    double imm=intrinsic(c.m.f,c.strike,c.sign);
    // Select on a separate set, then estimate the price on fresh paths.
    int validation=std::max(512,n/2);
    Stats advantage;
    auto policy_cash=[&](int i,int count,double terminal_cash,bool& early) {
        for(int s=0;s<c.steps-1;++s) {
            auto& p=chunk[size_t(s)*count+i];
            double h=payoff(p);
            if(exercise(c,p,rules[s],h)){early=true;return p.disc*h;}
        }
        return terminal_cash;
    };
    progress("Validation politique",0,validation,"trajectoires");
    for(int start=0;start<validation;start+=batch) {
        int count=std::min(batch,validation-start);simulate_block(n+start,count);
        for(int i=0;i<count;++i) {
            auto& end=chunk[size_t(c.steps-1)*count+i];double x=end.disc*payoff(end);bool early=false;
            double y=policy_cash(i,count,x,early);
            advantage.add(y-alpha*(x-european)-european);
        }
        progress("Validation politique",start+count,validation,"trajectoires");
    }
    std::string policy="LSM";
    if((c.m.eta==0 && c.rate<=0) || european+advantage.avg-1.96*advantage.se()<=std::max(imm,european)) {
        policy=imm>european?"inception":"maturity";
        alpha=policy=="inception"?0.:1.;
    }
    int early=0;Stats result,eu;
    progress("Valorisation indépendante",0,n,"trajectoires");
    for(int start=0;start<n;start+=batch) {
        int count=std::min(batch,n-start);
        simulate_block(n+validation+start,count);
        for(int i=0;i<count;++i) {
            auto& end=chunk[size_t(c.steps-1)*count+i];double x=end.disc*payoff(end);eu.add(x);
            double y=x;
            if(policy=="inception") {y=imm;++early;}
            else if(policy=="LSM") {
                bool exercised=false;y=policy_cash(i,count,x,exercised);
                early+=exercised?1:0;
            }
            result.add(y-alpha*(x-european));
        }
        progress("Valorisation indépendante",start+count,n,"trajectoires");
    }
    return {result.avg,result.se(),eu.avg,eu.se(),double(early)/n,alpha,policy};
}
}
