#include "backend.hpp"
#include "paths.hpp"
#include "progress.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace {
class Args {
    std::map<std::string,std::string> opts;
public:
    Args(int argc,char** argv){
        for(int i=2;i<argc;i+=2) {
            std::string k=argv[i];
            if(k.rfind("--",0)!=0 || i+1==argc || !opts.emplace(k,argv[i+1]).second)
                throw std::invalid_argument("Argument manquant ou duplique : "+k);
        }
    }
    std::string take(const std::string& k,std::string fallback){
        auto it=opts.find(k);if(it==opts.end()) return fallback;
        auto v=it->second;opts.erase(it);return v;
    }
    double number(const std::string& k,const std::string& def){
        auto s=take(k,def);size_t pos=0;
        double v=std::stod(s,&pos);
        if(pos!=s.size() || !std::isfinite(v)) throw std::invalid_argument("Valeur invalide : "+k);
        return v;
    }
    int integer(const std::string& k,const std::string& def,int lo,int hi) {
        double d=number(k,def);
        if(d!=std::floor(d) || d<lo || d>hi) throw std::invalid_argument("Entier hors limites : "+k);
        return int(d);
    }
    void end()const{if(!opts.empty()) throw std::invalid_argument("Option inconnue : "+opts.begin()->first);}
};
void require(bool ok,const char* msg){if(!ok)throw std::invalid_argument(msg);}
void near(double a,double b,double tol,const char* what){
    if(!std::isfinite(a) || std::abs(a-b)>tol*(1+std::abs(b))) throw std::runtime_error(std::string("Echec : ")+what);
}
void tests(bool gpu) {
    using namespace bb;
    Market m={100.,.5,std::exp(-.015),0.,.1,0.,false};
    Law l={.18,.47,-.11,2.4};Quote c={105.,std::log(105.),0.,1},p=c;p.sign=-1;
    near(forward(m,l),100.,2e-13,"martingale Q");
    near(price(m,l,c)-price(m,l,p),m.disc*(m.f-c.k),5e-13,"parite log");
    Market up=m,dn=m;up.f+=1e-3;dn.f-=1e-3;
    near(delta(m,l,c),(price(up,l,c)-price(dn,l,c))/.002,2e-8,"delta differences finies");
    near(jump_hedge(m,{.2,.2,0.,0.},c),delta(m,{.2,.2,0.,0.},c),1e-13,"delta sans saut");
    auto call_factors=hedge_factors({m,l,c,price(m,l,c)});
    auto put_factors=hedge_factors({m,l,p,price(m,l,p)});
    near(call_factors.session_delta-put_factors.session_delta,
         std::pow(m.disc,1.-1./(252*m.t)),2e-10,"parite couverture a une seance");
    Law flat={.2,.2,0.,0.};
    auto flat_factors=hedge_factors({m,flat,c,price(m,flat,c)});
    near(flat_factors.iv_delta,delta(m,flat,c),2e-11,"delta a volatilite implicite");
    const double d1=std::log(m.f/c.k)/(.2*std::sqrt(m.t))+.1*std::sqrt(m.t);
    near(flat_factors.delta_shape,m.disc*phi(d1)*std::clamp(d1,-3.,3.),2e-11,"exposition de forme");
    const double vh=.04/252;
    Market tilted=m;tilted.f*=std::exp(vh);
    near(flat_factors.session_delta,(price(tilted,flat,c)-price(m,flat,c))/
         (std::pow(m.disc,1./(252*m.t))*m.f*std::expm1(vh)),1e-10,"tilt lognormal independant");
    m.eta=.03;m.rho=-.65;
    near(price(m,l,c)-price(m,l,p),m.disc*(forward(m,l)-c.k),2e-12,"parite taux aleatoires");
    m.f=-37.63;m.normal=true;c.k=-40.;p.k=c.k;l={24.,48.,-14.,1.2};
    near(price(m,l,c)-price(m,l,p),m.disc*(forward(m,l)-c.k),1e-12,"parite prix signes");
    near(G(0,.7),.245,1e-14,"limite Ho-Lee G");
    near(H(0,.7),.343/3,1e-14,"limite Ho-Lee H");
    double fwd=forward(m,{l.vol,l.vol,0.,0.});
    near(fwd,m.f-m.rho*m.eta*l.vol*G(m.a,m.t),1e-12,"ajustement normal");
    if(gpu) {
#ifdef BB_CUDA
        m={100.,.4,.99,0.,.1,0.,false};
        std::vector<Quote> qs{{80.,std::log(80.),1.,-1},{110.,std::log(110.),3.,1}};
        std::vector<Law> ls{{.2,.2,0.,0.},{.16,.45,-.12,1.7}};
        Market m2=m;m2.f=105.;m2.t=.8;
        std::vector<Market> ms{m,m2};std::vector<std::vector<Quote>> qq{qs,{qs[0]}};
        ls.push_back({.19,.29,-.06,3.});ls.push_back({.2,.32,.05,1.1});
        auto cpu=cpu_evaluator(ms,qq);auto device=cuda_evaluator(ms,qq);
        auto a=cpu->scores(ls),b=device->scores(ls);
        for(size_t i=0;i<a.size();++i) near(b[i],a[i],2e-11,"objectifs CUDA/CPU");
        std::vector<HedgeInput> inputs{{m,ls[1],qs[0],price(m,ls[1],qs[0])},{m2,ls[2],qs[1],price(m2,ls[2],qs[1])}};
        auto factors=cuda_hedge_factors(inputs);
        for(size_t i=0;i<inputs.size();++i) {
            auto expected=hedge_factors(inputs[i]);
            near(factors[i].session_delta,expected.session_delta,2e-10,"couverture CUDA/CPU");
            near(factors[i].delta_shape,expected.delta_shape,2e-10,"exposition de forme CUDA/CPU");
            near(factors[i].iv_delta,expected.iv_delta,2e-10,"delta implicite CUDA/CPU");
            near(factors[i].scaled_vega,expected.scaled_vega,2e-10,"vega normalise CUDA/CPU");
        }
        PathConfig cfg={m,ls[1],-std::log(m.disc)/m.t,105.,-1,9};
        cfg.m.eta=.02;cfg.m.rho=.6;
        constexpr int n=128;
        std::vector<State> lhs(cfg.steps*n),rhs(lhs.size());
        for(int j=0;j<n;++j) simulate_one(cfg,375,123+j,lhs.data(),n,j);
        cuda_paths(cfg,375,123,n,rhs.data());
        for(size_t i=0;i<lhs.size();++i) {
            near(rhs[i].f,lhs[i].f,2e-10,"trajectoire CUDA/CPU");
            near(rhs[i].disc,lhs[i].disc,2e-11,"actualisation CUDA/CPU");
            near(rhs[i].x,lhs[i].x,2e-11,"taux CUDA/CPU");
            require(rhs[i].stress==lhs[i].stress,"regime CUDA/CPU");
        }
#endif
    }
    std::cout<<"{\"selftest\":\"passed\",\"cuda_parity\":"<<(gpu?"true":"false")<<"}\n";
}
void price_cmd(Args& a,bool gpu) {
    using namespace bb;
    std::string model=a.take("--model","log"), side=a.take("--side","put"),style=a.take("--style","european");
    std::string input=a.take("--underlying","future");
    require(model=="normal" || model=="log","--model log ou normal");
    require(side=="call" || side=="put","--side call ou put");
    require(style=="european" || style=="american","--style european ou american");
    require(input=="future" || input=="forward","--underlying future ou forward");
    double f=a.number("--level","100"),k=a.number("--strike","100"),t=a.number("--years","0.25"),r=a.number("--rate","0.02");
    double sig=a.number("--vol","0.20"),stress=a.number("--stress-vol","0.40");
    Law l={sig,stress,a.number("--jump","-0.08"),a.number("--hazard","2")};
    double eta=a.number("--rate-vol","0"),speed=a.number("--rate-speed","0.35"),rho=a.number("--rho","0");
    int steps=a.integer("--steps","48",2,512),paths=a.integer("--paths","16384",512,1000000);
    auto seed=std::uint64_t(a.integer("--seed","761976",0,2147483647));
    a.end();
    bool normal=model=="normal";int sign=side=="call"?1:-1;
    require(t>=0 && l.vol>=0 && l.stress>=0 && l.hazard>=0 && l.hazard*t<=8,
            "Temps et volatilites positifs ou nuls ; hazard * years doit etre dans [0,8].");
    require(normal || (f>0 && k>0 && l.jump>-1),"Le mode log exige F,K>0 et jump>-1. Utiliser normal pour niveaux signes.");
    require(eta>=0 && speed>=0 && std::abs(rho)<=1,"Verifier la volatilite des taux, la vitesse et rho.");
    require(std::abs(r*t)<100 && std::isfinite(std::exp(-r*t)), "Facteur d'actualisation hors limites.");
    Market m={f,t,std::exp(-r*t),eta,speed,rho,normal};
    if(input=="forward") {
        // Translation (normal) or homogeneity (log) with fixed process parameters.
        Market anchor=m;anchor.f=normal?0.:1.;
        double implied=forward(anchor,l);m.f=normal ? f-implied : f/implied;
    }
    require(std::isfinite(m.f),"Conversion forward/future non finie.");
    Quote q={k,normal?0.:std::log(k),0.,sign};
    double euro=price(m,l,q),fw=forward(m,l);
    require(std::isfinite(euro) && std::isfinite(fw),"Prix non fini. Verifier les echelles et unites.");
    std::ostringstream report;
    report<<std::setprecision(15)<<"{\"model\":\""<<model<<"\",\"style\":\""<<style<<"\",\"future\":"<<m.f
             <<",\"payment_forward\":"<<fw<<",\"discount\":"<<m.disc<<",\"european\":"<<euro;
    report<<",\"european_delta_future\":"<<delta(m,l,q);
    if(eta==0 && l.vol>0 && t>0) report<<",\"european_jump_hedge\":"<<jump_hedge(m,l,q);
    if(!normal && eta==0 && l.vol>0 && t>0) {
        const auto factors=hedge_factors({m,l,q,euro});
        report<<",\"european_session_hedge\":"<<factors.session_delta
              <<",\"model_implied_delta\":"<<factors.iv_delta<<",\"scaled_vega\":"<<factors.scaled_vega
              <<",\"delta_shape\":"<<factors.delta_shape;
    }
    if(style=="american" && t>0) {
        require(std::uint64_t(paths)*steps*sizeof(State)<=1200ULL*1024*1024,"Memoire LSM > 1200 MiB : reduire --paths ou --steps.");
        auto result=american({m,l,r,k,sign,steps},gpu,paths,seed);
        report<<",\"price\":"<<result.value<<",\"standard_error\":"<<result.se
                 <<",\"european_mc\":"<<result.euro_mc<<",\"european_mc_se\":"<<result.euro_se
                 <<",\"exercise_early_fraction\":"<<result.early_fraction<<",\"control_coefficient\":"<<result.alpha
                 <<",\"policy\":\""<<result.policy<<"\",\"paths_per_sample\":"<<paths<<",\"exercise_dates\":"<<steps+1;
    } else report<<",\"price\":"<<euro;
    report<<"}\n";
    std::cout<<report.str();
}
}
int main(int argc,char** argv) {
    try {
        if(argc<2) throw std::invalid_argument("Utilisation : better76 doctor | selftest | fit | price. Guide : README.md");
        Args a(argc,argv);
        std::string cmd=argv[1],description;
        int threads=a.integer("--threads","0",0,256);
#ifdef _OPENMP
        if(threads) omp_set_num_threads(threads);
        else omp_set_num_threads(std::min(8,omp_get_max_threads()));
#else
        (void)threads;
#endif
        bool gpu=bb::select_backend(a.take("--backend","auto"),description);
        std::cerr<<"Backend : "<<description<<"\n";
        if(cmd=="doctor") {a.end();std::cout<<"Backend disponible : "<<description<<"\n";}
        else if(cmd=="selftest") {a.end();tests(gpu);}
        else if(cmd=="price") price_cmd(a,gpu);
        else if(cmd=="fit") {
            auto in=a.take("--input","panel.tsv"),out=a.take("--output","predictions.csv"),factors=a.take("--hedge-output","");a.end();
            bb::fit_panel(in,out,gpu,factors);
        } else throw std::invalid_argument("Commande inconnue : "+cmd);
        return 0;
    } catch(const std::exception& e) {std::cerr<<"\nERREUR : "<<e.what()<<"\n";return 2;}
}
