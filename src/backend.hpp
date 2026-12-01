#pragma once
#include "hedge.hpp"
#include <memory>
#include <string>
#include <vector>
namespace bb {
struct PathConfig;
struct State;
class Evaluator {
public:
    virtual ~Evaluator()=default;
    virtual std::vector<double> scores(const std::vector<Law>& laws)=0;
};
std::unique_ptr<Evaluator> cpu_evaluator(const std::vector<Market>& markets,const std::vector<std::vector<Quote>>& quotes);
#ifdef BB_CUDA
std::unique_ptr<Evaluator> cuda_evaluator(const std::vector<Market>& markets,const std::vector<std::vector<Quote>>& quotes);
std::vector<HedgeFactors> cuda_hedge_factors(const std::vector<HedgeInput>& inputs);
bool cuda_device(std::string& description);
void cuda_paths(const PathConfig&,std::uint64_t,int,int,State*);
#endif
bool select_backend(const std::string& name,std::string& description);
void fit_panel(const std::string& input,const std::string& output,bool gpu,const std::string& factor_path);
}
