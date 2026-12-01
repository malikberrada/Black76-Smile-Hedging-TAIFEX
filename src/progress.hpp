#pragma once
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
namespace bb {
inline void progress(const std::string& stage,long long done,long long total,
                     const std::string& unit,const std::string& detail="") {
    if(std::getenv("BB76_EVENTS")) {
        std::cerr<<"@@\t"<<stage<<'\t'<<done<<'\t'<<total<<'\t'<<unit<<'\t'<<detail<<'\n';
        return;
    }
    using clock=std::chrono::steady_clock;
    static std::string last_stage;
    static auto begin=clock::now(),last=begin-std::chrono::seconds(1);
    auto now=clock::now();
    if(last_stage!=stage) { begin=now; last=now-std::chrono::seconds(1); last_stage=stage; }
    if(done!=total && now-last<std::chrono::milliseconds(400)) return;
    last=now;
    double elapsed=std::chrono::duration<double>(now-begin).count();
    double p=total ? double(done)/total:0;
    int n=std::clamp(int(p*18),0,18);
    std::cerr<<stage<<" ["<<std::string(n,'#')<<std::string(18-n,'-')<<"] "
             <<int(100*p)<<"% "<<done<<"/"<<total<<" "<<unit<<" | "<<detail
             <<" | "<<std::fixed<<std::setprecision(1)<<elapsed<<"s";
    if(done>0) std::cerr<<" | ETA "<<elapsed*(total-done)/done<<"s";
    std::cerr<<'\n';
}
}
