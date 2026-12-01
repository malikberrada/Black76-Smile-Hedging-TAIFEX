// Use the original, hash-locked optimizer and its internal Group type in this
// separate executable. The historical TAIFEX build and its inputs stay reproducible.
#include "../../src/fit.cpp"
#include <iostream>

namespace {
std::vector<bb::Group> read_points(const std::string& path) {
    std::ifstream in(path);
    std::string line;
    if(!std::getline(in,line)) throw std::runtime_error("Could not read point-price panel");
    if(!line.empty() && line.back()=='\r') line.pop_back();
    if(line!="day\texpiry\tside\tstrike\tprice\tforward\tdiscount\tyears\tsplit")
        throw std::runtime_error("Invalid point-price header");
    std::vector<bb::Group> groups;
    while(std::getline(in,line)) {
        std::istringstream ss(line);
        std::string day,expiry,side,target,extra;
        double strike,forward,discount,years,price=0.;
        int heldout;
        if(!(ss>>day>>expiry>>side>>strike>>target>>forward>>discount>>years>>heldout) || ss>>extra ||
           (side!="C" && side!="P") || (heldout!=0 && heldout!=1) ||
           !(strike>0 && forward>0 && years>0 && discount==1))
            throw std::runtime_error("Invalid futures-style point-price record");
        if(heldout) {
            if(target!="NA") throw std::runtime_error("Held-out point price must be masked");
        } else {
            size_t end=0;
            price=std::stod(target,&end);
            if(end!=target.size() || !std::isfinite(price) || price<=0)
                throw std::runtime_error("Invalid calibration price");
        }
        if(groups.empty() || groups.back().day!=day || groups.back().expiry!=expiry)
            groups.push_back({day,expiry,{forward,years,discount,0.,.1,0.,false},{}});
        const auto& m=groups.back().m;
        if(m.f!=forward || m.t!=years) throw std::runtime_error("Inconsistent futures inputs in slice");
        groups.back().rows.push_back({{strike,std::log(strike),price,side=="C"?1:-1},0.,0.,bool(heldout)});
    }
    if(groups.empty()) throw std::runtime_error("Empty point-price panel");
    return groups;
}

void fit_points(const std::vector<bb::Group>& groups,const std::string& filename,bool gpu) {
    std::ofstream out(filename);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<"day,expiry,side,strike,split,forward,price,black,model,black_vol,base_vol,stress_vol,jump,hazard\n"
       <<std::setprecision(17);
    const int batch=gpu?128:32;
    for(int start=0;start<int(groups.size());start+=batch) {
        const int count=std::min(batch,int(groups.size())-start);
        auto full=bb::optimize(groups,start,count,gpu,false);
        auto restricted=bb::optimize(groups,start,count,gpu,true);
        for(int i=0;i<count;++i) {
            const auto& group=groups[start+i];
            const auto& m=group.m;
            const auto& best=restricted[i].training_mse<full[i].training_mse?restricted[i]:full[i];
            const auto& law=best.law;
            const bb::Law flat={best.flat,best.flat,0.,0.};
            for(const auto& row:group.rows) {
                if(!row.test) continue;
                const auto& q=row.q;
                out<<group.day<<','<<group.expiry<<','<<(q.sign==1?'C':'P')<<','<<q.k<<",1,"<<m.f<<",,"
                   <<bb::price(m,flat,q)<<','<<bb::price(m,law,q)<<','<<best.flat<<','<<law.vol<<','
                   <<law.stress<<','<<law.jump<<','<<law.hazard<<'\n';
            }
        }
    }
}
}

int main(int argc,char** argv) {
    try {
        if(argc!=5) throw std::runtime_error("Usage: better76-points INPUT OUTPUT BACKEND THREADS");
        const int threads=std::stoi(argv[4]);
        if(threads<1 || threads>256) throw std::runtime_error("Expected 1 to 256 threads");
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        std::string desc;
        const bool gpu=bb::select_backend(argv[3],desc);
        fit_points(read_points(argv[1]),argv[2],gpu);
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 2;
    }
    return 0;
}
