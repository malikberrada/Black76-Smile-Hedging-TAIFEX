#include "backend.hpp"
#include "paths.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>
namespace bb {
namespace {
void check(cudaError_t code,const char* operation) {
    if(code!=cudaSuccess) throw std::runtime_error(std::string(operation)+" : "+cudaGetErrorString(code));
}
template<class T> class DeviceBuffer {
    T* ptr_=nullptr;
    size_t capacity_=0;
public:
    DeviceBuffer()=default;
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    ~DeviceBuffer(){if(ptr_) cudaFree(ptr_);}
    T* get()const{return ptr_;}
    void reserve(size_t n){
        if(n<=capacity_) return;
        T* next=nullptr; check(cudaMalloc(reinterpret_cast<void**>(&next),sizeof(T)*n),"cudaMalloc");
        if(ptr_) cudaFree(ptr_);
        ptr_=next;capacity_=n;
    }
};
constexpr int threads=128;
__global__ void loss_kernel(const Market* markets,const int* offsets,const Quote* all_quotes,int width,const Law* laws,double* out) {
    __shared__ Mixture mix;
    __shared__ double sums[threads];
    const int lane=threadIdx.x;
    int group=blockIdx.x/width;
    const Market m=markets[group];
    const Quote* quotes=all_quotes+offsets[group];
    int n=offsets[group+1]-offsets[group];
    const Law law=laws[blockIdx.x];
    double h=law.hazard*m.t;
    if(lane==0) {mix.count=h==0?1:nodes+1;mix.b[0]=conditional(m,law,m.t,false,exp(-h));}
    if(lane>0 && lane<=nodes && h>0){
        double u,w;gauss_point(lane-1,u,w);
        mix.b[lane]=conditional(m,law,m.t*u,true,w*h*exp(-h*u));
    }
    __syncthreads();
    double loss=0;
    for(int s=lane;s<n;s+=threads) {double e=value(m,mix,quotes[s])-quotes[s].mid;loss+=e*e;}
    sums[lane]=loss;__syncthreads();
    for(int stride=threads/2;stride>0;stride/=2) {
        if(lane<stride) sums[lane]+=sums[lane+stride];
        __syncthreads();
    }
    if(lane==0) out[blockIdx.x]=sums[0]/n;
}
class GpuEvaluator final : public Evaluator {
    int groups; DeviceBuffer<Market> markets; DeviceBuffer<int> offsets; DeviceBuffer<Quote> quotes; DeviceBuffer<Law> candidates; DeviceBuffer<double> loss;
public:
    GpuEvaluator(const std::vector<Market>& ms,const std::vector<std::vector<Quote>>& qs):groups(int(ms.size())){
        std::vector<Quote> flat; std::vector<int> bounds{0};
        for(auto& slice:qs) {flat.insert(flat.end(),slice.begin(),slice.end());bounds.push_back(int(flat.size()));}
        markets.reserve(ms.size());quotes.reserve(flat.size());offsets.reserve(bounds.size());
        check(cudaMemcpy(markets.get(),ms.data(),ms.size()*sizeof(Market),cudaMemcpyHostToDevice),"copie des marches");
        check(cudaMemcpy(quotes.get(),flat.data(),flat.size()*sizeof(Quote),cudaMemcpyHostToDevice),"copie cotations");
        check(cudaMemcpy(offsets.get(),bounds.data(),bounds.size()*sizeof(int),cudaMemcpyHostToDevice),"copie indices");
    }
    std::vector<double> scores(const std::vector<Law>& laws) override {
        candidates.reserve(laws.size());loss.reserve(laws.size());
        check(cudaMemcpy(candidates.get(),laws.data(),laws.size()*sizeof(Law),cudaMemcpyHostToDevice),"copie parametres");
        loss_kernel<<<int(laws.size()),threads>>>(markets.get(),offsets.get(),quotes.get(),int(laws.size())/groups,candidates.get(),loss.get());
        check(cudaGetLastError(),"noyau calibration");
        std::vector<double> result(laws.size());
        check(cudaMemcpy(result.data(),loss.get(),result.size()*sizeof(double),cudaMemcpyDeviceToHost),"retour objectifs");
        return result;
    }
};
__global__ void hedge_kernel(const HedgeInput* inputs,int n,HedgeFactors* out) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[i]=hedge_factors(inputs[i]);
}
__global__ void paths_kernel(PathConfig c,std::uint64_t seed,int first,int n,State* out) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n) simulate_one(c,seed,first+j,out,n,j);
}
}
std::unique_ptr<Evaluator> cuda_evaluator(const std::vector<Market>& m,const std::vector<std::vector<Quote>>& q) {
    return std::make_unique<GpuEvaluator>(m,q);
}
std::vector<HedgeFactors> cuda_hedge_factors(const std::vector<HedgeInput>& inputs) {
    static thread_local DeviceBuffer<HedgeInput> in;
    static thread_local DeviceBuffer<HedgeFactors> out;
    std::vector<HedgeFactors> result(inputs.size());
    if(inputs.empty()) return result;
    in.reserve(inputs.size());out.reserve(inputs.size());
    check(cudaMemcpy(in.get(),inputs.data(),inputs.size()*sizeof(HedgeInput),cudaMemcpyHostToDevice),"entrees couverture");
    hedge_kernel<<<int((inputs.size()+threads-1)/threads),threads>>>(in.get(),int(inputs.size()),out.get());
    check(cudaGetLastError(),"noyau couverture");
    check(cudaMemcpy(result.data(),out.get(),result.size()*sizeof(HedgeFactors),cudaMemcpyDeviceToHost),"facteurs couverture");
    return result;
}
bool cuda_device(std::string& description) {
    int n=0;auto rc=cudaGetDeviceCount(&n);
    if(rc!=cudaSuccess || !n) {
        description=rc!=cudaSuccess?cudaGetErrorString(rc):"aucun GPU NVIDIA visible";return false;
    }
    cudaDeviceProp p{};check(cudaGetDeviceProperties(&p,0),"proprietes GPU");
    int driver=0,runtime=0;
    check(cudaDriverGetVersion(&driver),"version pilote");
    check(cudaRuntimeGetVersion(&runtime),"version runtime");
    description="CUDA natif | "+std::string(p.name)+" | sm_"+std::to_string(p.major)+std::to_string(p.minor)+
        " | VRAM "+std::to_string(p.totalGlobalMem/(1024*1024))+" MiB | pilote/runtime "+
        std::to_string(driver)+"/"+std::to_string(runtime);
    return true;
}
void cuda_paths(const PathConfig& c,std::uint64_t seed,int first,int n,State* out) {
    static thread_local DeviceBuffer<State> states;
    size_t count=size_t(n)*c.steps;states.reserve(count);
    paths_kernel<<<(n+threads-1)/threads,threads>>>(c,seed,first,n,states.get());
    check(cudaGetLastError(),"noyau trajectoires");
    check(cudaMemcpy(out,states.get(),count*sizeof(State),cudaMemcpyDeviceToHost),"retour trajectoires");
}
}
