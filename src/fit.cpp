#include "backend.hpp"
#include "progress.hpp"
#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace bb {
class CpuEvaluator final : public Evaluator {
    const std::vector<Market>& markets;
    const std::vector<std::vector<Quote>>& all_quotes;
public:
    CpuEvaluator(const std::vector<Market>& ms,const std::vector<std::vector<Quote>>& qs):markets(ms),all_quotes(qs) {}
    std::vector<double> scores(const std::vector<Law>& laws) override {
        std::vector<double> scores(laws.size());
        const int width=int(laws.size()/markets.size());
        #pragma omp parallel for schedule(static) if(laws.size() >= 8)
        for(int i=0;i<int(laws.size());++i) {
            const auto& m=markets[i/width]; const auto& quotes=all_quotes[i/width];
            Mixture mix; build(m,laws[i],mix);
            double loss=0;
            for(auto& q:quotes) { double err=value(m,mix,q)-q.mid; loss+=err*err; }
            scores[i]=loss/quotes.size();
        }
        return scores;
    }
};
std::unique_ptr<Evaluator> cpu_evaluator(const std::vector<Market>& m,const std::vector<std::vector<Quote>>& q) {
    return std::make_unique<CpuEvaluator>(m,q);
}
bool select_backend(const std::string& mode,std::string& desc) {
    if(mode!="cpu" && mode!="cuda" && mode!="auto") throw std::invalid_argument("backend: auto, cpu ou cuda");
    if(mode!="cpu") {
#ifdef BB_CUDA
        if(cuda_device(desc)) return true;
#else
        desc="compilation CPU uniquement";
#endif
        if(mode=="cuda") throw std::runtime_error("CUDA exige : "+desc);
        desc="CPU ("+desc+")";
    } else desc="CPU C++";
#ifdef _OPENMP
    desc+=" | OpenMP "+std::to_string(omp_get_max_threads())+" threads";
#endif
    return false;
}
struct Row { Quote q; double bid,ask; bool test; };
struct Group { std::string day,expiry; Market m; std::vector<Row> rows; };
using Pos=std::array<double,4>;
struct Point { Pos pos; double score; };
double flat_sigma(const Market& m,const std::vector<Quote>& train) {
    auto loss=[&](double v) {
        double sum=0;
        double ln=std::log(m.f),sd=v*std::sqrt(m.t);
        for(auto& q:train) { double e=m.disc*black(m.f,ln,q.k,q.logk,sd,q.sign)-q.mid; sum+=e*e; }
        return sum/train.size();
    };
    double lo=.001,hi=4.;
    // First bracket the global coarse minimum of the one-dimensional price loss.
    constexpr int grid=64;
    int best=0; double value=std::numeric_limits<double>::infinity();
    for(int i=0;i<=grid;++i) {
        double e=loss(std::exp(std::log(lo)+(std::log(hi)-std::log(lo))*i/grid));
        if(e<value) {value=e;best=i;}
    }
    double dl=std::log(hi/lo)/grid,l=lo*std::exp(dl*std::max(0,best-1)),h=lo*std::exp(dl*std::min(grid,best+1));
    for(int i=0;i<55;++i) {
        double a=(2*l+h)/3,b=(l+2*h)/3;
        if(loss(a)<loss(b)) h=b; else l=a;
    }
    return .5*(l+h);
}
double halton(int n,int base) {
    double x=0,f=1.;
    while(n>0){f/=base;x+=f*(n%base);n/=base;}
    return x;
}
Law decode(const Pos& x,double flat,double t,bool fixed_zero_jump) {
    double v=flat*std::exp(std::log(.15)+x[0]*std::log(12.));
    double ratio=std::exp(std::log(5.)*x[1]);
    double j=fixed_zero_jump?0.:std::clamp((-4.+5.5*x[2])*flat*std::sqrt(t),-.85,.65);
    return {v,v*ratio,j,2.5*x[3]/t};
}
struct Best { Law law; double flat,training_mse; };
std::vector<Best> optimize(const std::vector<Group>& groups,int first,int count,bool gpu,bool fixed_zero_jump) {
    std::vector<Market> markets;
    std::vector<std::vector<Quote>> training(count);
    std::vector<double> flat(count);
    for(int g=0;g<count;++g) {
        auto& group=groups[first+g]; markets.push_back(group.m);
        for(auto& row:group.rows) if(!row.test) training[g].push_back(row.q);
        if(training[g].empty()) throw std::runtime_error("Coupe sans apprentissage");
    }
    #pragma omp parallel for schedule(static)
    for(int g=0;g<count;++g) flat[g]=flat_sigma(markets[g],training[g]);
    auto eval=cpu_evaluator(markets,training);
#ifdef BB_CUDA
    if(gpu) eval=cuda_evaluator(markets,training);
#else
    (void)gpu;
#endif
    constexpr int seeds=192,starts=3,rounds=28,neighbors=8;
    auto score=[&](const std::vector<Pos>& points,int width) {
        std::vector<Law> laws; laws.reserve(points.size());
        for(size_t i=0;i<points.size();++i) {
            size_t g=i/width; laws.push_back(decode(points[i],flat[g],markets[g].t,fixed_zero_jump));
        }
        return eval->scores(laws);
    };
    auto update=[&](int stage,const std::string& detail) {
        progress(fixed_zero_jump?"Calibration sans saut de prix":"Calibration Black 76 et sauts",first*(rounds+1)+count*stage,groups.size()*(rounds+1),"lots",
            groups[first].day+".."+groups[first+count-1].day+" | coupes "+std::to_string(first+1)+"-"+std::to_string(first+count)+
            "/"+std::to_string(groups.size())+" | "+detail);
    };
    update(0,"exploration de 192 candidats par coupe");
    std::vector<Pos> points; points.reserve(count*seeds);
    for(int g=0;g<count;++g) for(int i=1;i<=seeds;++i)
        points.push_back({halton(i,2),halton(i,3),halton(i,5),halton(i,7)});
    auto loss=score(points,seeds);
    std::vector<std::array<Point,starts>> centers(count);
    std::vector<std::array<double,starts>> step(count);
    for(int g=0;g<count;++g) {
        std::vector<Point> sorted;
        for(int i=g*seeds;i<(g+1)*seeds;++i) sorted.push_back({points[i],loss[i]});
        std::stable_sort(sorted.begin(),sorted.end(),[](auto& a,auto& b){return a.score<b.score;});
        int found=0;
        for(auto& p:sorted) {
            bool distinct=true;
            for(int k=0;k<found;++k) {
                double dist=0;
                for(int d=0;d<4;++d) if(!fixed_zero_jump || d!=2) dist+=std::pow(p.pos[d]-centers[g][k].pos[d],2);
                if(dist<.04) distinct=false;
            }
            if(distinct) centers[g][found++]=p;
            if(found==starts) break;
        }
        if(found!=starts) throw std::logic_error("Exploration initiale insuffisante");
        step[g].fill(.13);
    }
    for(int t=0;t<rounds;++t) {
        update(t+1,"raffinement "+std::to_string(t+1)+"/"+std::to_string(rounds));
        points.clear();
        for(int g=0;g<count;++g) for(int k=0;k<starts;++k)
            for(int d=0;d<4;++d) for(int sign:{-1,1}) {
                Pos p=centers[g][k].pos; p[d]=std::clamp(p[d]+step[g][k]*sign,0.,1.);
                points.push_back(p);
            }
        loss=score(points,starts*neighbors);
        for(int g=0;g<count;++g) for(int k=0;k<starts;++k) {
            auto begin=loss.begin()+(g*starts+k)*neighbors;
            auto best=std::min_element(begin,begin+neighbors);
            if(*best<centers[g][k].score*(1.-1e-12)) centers[g][k]={points[size_t(best-loss.begin())],*best};
            else step[g][k]*=.55;
        }
    }
    std::vector<Law> baseline;
    for(double v:flat) baseline.push_back({v,v,0.,0.});
    auto bound=eval->scores(baseline);
    std::vector<Best> result;
    for(int g=0;g<count;++g) {
        auto best=std::min_element(centers[g].begin(),centers[g].end(),[](auto& a,auto& b){return a.score<b.score;});
        result.push_back(best->score<bound[g]?Best{decode(best->pos,flat[g],markets[g].t,fixed_zero_jump),flat[g],best->score}:
                         Best{baseline[g],flat[g],bound[g]});
    }
    return result;
}
void fit_panel(const std::string& input,const std::string& output,bool gpu,const std::string& factor_path) {
    std::ifstream in(input); if(!in) throw std::runtime_error("Lecture impossible : "+input);
    std::vector<Group> groups;
    std::string line; std::getline(in,line);
    if(line!="day\texpiry\tside\tstrike\tmid\tbid\task\tforward\tdiscount\tyears\tsplit") throw std::runtime_error("En-tête panel.tsv invalide");
    while(std::getline(in,line)) {
        std::istringstream ss(line); std::string d,e;char cp;double k,mid,b,a,f,disc,t;int test;
        if(!(ss>>d>>e>>cp>>k>>mid>>b>>a>>f>>disc>>t>>test) || (cp!='C' && cp!='P') ||
           !(k>0 && f>0 && disc>0 && t>0 && b>0 && b<=mid && mid<=a) || (test!=0 && test!=1))
            throw std::runtime_error("Ligne de panel invalide");
        if(groups.empty() || groups.back().day!=d || groups.back().expiry!=e) groups.push_back({d,e,{f,t,disc,0.,.1,0.,false},{}});
        groups.back().rows.push_back({{k,std::log(k),mid,cp=='C'?1:-1},b,a,test==1});
    }
    if(groups.empty()) throw std::runtime_error("Panel vide");
    std::ofstream out(output); out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<"day,expiry,side,strike,split,forward,bid,ask,mid,black,model,black_delta,model_delta,jump_hedge,vega,black_vol,base_vol,stress_vol,jump,hazard,training_mse,no_jump,no_jump_base_vol,no_jump_stress_vol,no_jump_hazard\n"<<std::setprecision(15);
    int batch=gpu?128:32;
    auto fit_all=[&](bool fixed_zero_jump) {
        std::vector<Best> fits;
        for(int first=0;first<int(groups.size());first+=batch) {
            auto chunk=optimize(groups,first,std::min(batch,int(groups.size())-first),gpu,fixed_zero_jump);
            fits.insert(fits.end(),chunk.begin(),chunk.end());
        }
        progress(fixed_zero_jump?"Calibration sans saut de prix":"Calibration Black 76 et sauts",groups.size()*29,groups.size()*29,"lots","terminée");
        return fits;
    };
    std::vector<HedgeInput> inputs;
    auto fits=fit_all(false);
    auto no_jump=fit_all(true);
    for(int i=0;i<int(groups.size());++i) {
        auto& g=groups[i];
        progress("Prix et sensibilités",i,groups.size(),"coupes",g.day+" / "+g.expiry);
        // The restricted fit is another admissible candidate for the full law.
        auto best=no_jump[i].training_mse<fits[i].training_mse?no_jump[i]:fits[i];
        auto m=g.m;auto l=best.law;
        Law baseline={best.flat,best.flat,0.,0.};
        for(auto& r:g.rows) {
            auto& q=r.q;
            double model_price=price(m,l,q);
            if(!factor_path.empty()) inputs.push_back({m,l,q,model_price});
            out<<g.day<<','<<g.expiry<<','<<(q.sign==1?'C':'P')<<','<<q.k<<','<<int(r.test)<<','<<m.f<<','<<r.bid<<','<<r.ask<<','<<q.mid<<','
               <<price(m,baseline,q)<<','<<model_price<<','<<delta(m,baseline,q)<<','<<delta(m,l,q)<<','<<jump_hedge(m,l,q)<<','<<vega(m,l,q)<<','
               <<best.flat<<','<<l.vol<<','<<l.stress<<','<<l.jump<<','<<l.hazard<<','<<best.training_mse<<','<<price(m,no_jump[i].law,q)<<','
               <<no_jump[i].law.vol<<','<<no_jump[i].law.stress<<','<<no_jump[i].law.hazard<<'\n';
        }
    }
    progress("Prix et sensibilités",groups.size(),groups.size(),"coupes","export terminé");
    if(!factor_path.empty()) {
        std::ofstream fp(factor_path); fp.exceptions(std::ios::badbit|std::ios::failbit);
        fp<<"day,expiry,side,strike,iv_delta,scaled_vega,session_delta,delta_shape\n"<<std::setprecision(17);
        size_t first=0,group=0,row=0;
        while(first<inputs.size()) {
            size_t end=std::min(first+4096,inputs.size());
            progress("Facteurs de couverture à une séance",first,inputs.size(),"options",gpu?"CUDA":"CPU");
            std::vector<HedgeFactors> factors(end-first);
#ifdef BB_CUDA
            if(gpu) factors=cuda_hedge_factors({inputs.begin()+first,inputs.begin()+end});
            else
#endif
            {
                #pragma omp parallel for schedule(static)
                for(int j=0;j<int(end-first);++j) factors[j]=hedge_factors(inputs[first+j]);
            }
            for(const auto& f:factors) {
                const Group& g=groups[group];
                const Quote& q=g.rows[row].q;
                fp<<g.day<<','<<g.expiry<<','<<(q.sign==1?'C':'P')<<','<<q.k<<','
                  <<f.iv_delta<<','<<f.scaled_vega<<','<<f.session_delta<<','<<f.delta_shape<<'\n';
                if(++row==g.rows.size()) {++group;row=0;}
            }
            first=end;
        }
        progress("Facteurs de couverture à une séance",inputs.size(),inputs.size(),"options","export terminé");
    }
}
}
