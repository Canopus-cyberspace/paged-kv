#pragma once
#include "manager.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <thread>

namespace request_test {
using kv207::check;
inline void require(bool value,const char* why){if(!value)throw std::runtime_error(why);}
struct Stream {
    cudaStream_t value=nullptr;
    Stream(){check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking),"test caller stream");}
    ~Stream(){kv207::cleanup(cudaStreamSynchronize(value));kv207::cleanup(cudaStreamDestroy(value));}
};
struct DeviceFloats {
    static constexpr int guard=16;
    std::vector<float> initial;
    kv207::Buffer device;
    explicit DeviceFloats(const std::vector<float>& values,cudaStream_t stream)
        :initial(values.size()+2*guard,-777.25f),device(initial.size()*sizeof(float)){
        std::copy(values.begin(),values.end(),initial.begin()+guard);
        check(cudaMemcpyAsync(device.data,initial.data(),initial.size()*sizeof(float),cudaMemcpyHostToDevice,stream),"upload complete test fixture");
        check(cudaStreamSynchronize(stream),"fixture producer complete before independent stream consumption");
    }
    float* data() const {return static_cast<float*>(device.data)+guard;}
    std::vector<float> all() const {
        std::vector<float> values(initial.size());
        check(cudaMemcpy(values.data(),device.data,values.size()*sizeof(float),cudaMemcpyDeviceToHost),"read complete actual buffer");
        return values;
    }
    void unchanged() const {
        auto actual=all();require(std::memcmp(actual.data(),initial.data(),actual.size()*sizeof(float))==0,"external K/V/Q fixture modified");
    }
    std::vector<float> output() const {
        auto actual=all();
        for(int i=0;i<guard;++i){require(actual[i]==initial[i],"output prefix guard");require(actual[actual.size()-1-i]==initial[initial.size()-1-i],"output suffix guard");}
        return {actual.begin()+guard,actual.end()-guard};
    }
};
struct Fixture {
    std::vector<int> tokens;
    std::uint64_t salt;
    int heads,dim;
    std::vector<float> k,v,q;
    Fixture(std::vector<int> input,std::uint64_t context,int h=1,int d=3)
        :tokens(std::move(input)),salt(context),heads(h),dim(d),k(tokens.size()*h*d),v(k.size()),q(h*d){
        // Synthetic INPUTS with causal prefix dependence, not a model encoder.
        // The implementation receives these already-real device K/V pointers.
        int prefix=0;
        for(std::size_t t=0;t<tokens.size();++t){
            prefix+=tokens[t]+1;
            for(int head=0;head<h;++head)for(int lane=0;lane<d;++lane){
                auto at=(t*h+head)*d+lane;
                k[at]=float(int((prefix*13+head*7+lane*3+salt%103)%97)-48)/32;
                v[at]=float(int((prefix*29+head*11+lane*5+salt%101)%127)-63)/8;
            }
        }
        for(int i=0;i<h*d;++i)q[i]=float(i%9-4)/8;
    }
    std::vector<long double> oracle(std::size_t count) const {
        std::vector<long double> result(heads*dim,0),scores(count);
        if(!count)return result;
        for(int head=0;head<heads;++head){
            for(std::size_t t=0;t<count;++t){
                long double score=0;
                for(int lane=0;lane<dim;++lane)score+=(long double)q[head*dim+lane]*k[(t*heads+head)*dim+lane];
                scores[t]=score/std::sqrt((long double)dim);
            }
            auto maximum=*std::max_element(scores.begin(),scores.end());long double denominator=0;
            for(auto& score:scores){score=std::exp(score-maximum);denominator+=score;}
            for(std::size_t t=0;t<count;++t)for(int lane=0;lane<dim;++lane)
                result[head*dim+lane]+=scores[t]/denominator*v[(t*heads+head)*dim+lane];
        }
        return result;
    }
};
inline std::size_t checked_outputs=0;
inline long double maximum_error=0;
inline void compare(const std::vector<float>& actual,const std::vector<long double>& expected){
    require(actual.size()==expected.size(),"output shape");
    for(std::size_t i=0;i<actual.size();++i){
        long double error=std::abs((long double)actual[i]-expected[i]);maximum_error=std::max(maximum_error,error);
        require(std::isfinite(actual[i])&&error<=2e-6L+3e-6L*std::abs(expected[i]),"actual paged attention vs independent dense oracle");++checked_outputs;
    }
}
inline void write(request_cuda::Manager& manager,const std::string& id,const Fixture& f,cudaStream_t stream){
    auto view=manager.state().requests.at(id);
    DeviceFloats k(f.k,stream),v(f.v,stream);
    manager.write(id,k.data()+view.computed*f.heads*f.dim,v.data()+view.computed*f.heads*f.dim,stream);
    k.unchanged();v.unchanged();
}
inline void decode(request_cuda::Manager& manager,const std::string& id,const Fixture& f,cudaStream_t stream){
    DeviceFloats query(f.q,stream),output(std::vector<float>(f.q.size(),-123),stream);
    auto ticket=manager.attention(id,query.data(),output.data(),stream);ticket.wait();
    compare(output.output(),f.oracle(manager.state().requests.at(id).computed));query.unchanged();
}
struct Gate {
    std::atomic<bool> entered{false},released{false},expired{false};
    cudaStream_t stream=nullptr;
    static void CUDART_CB callback(void* pointer){
        auto& gate=*static_cast<Gate*>(pointer);gate.entered=true;
        const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(12);
        while(!gate.released.load()){
            if(std::chrono::steady_clock::now()>end){gate.expired=true;break;}
            std::this_thread::yield();
        }
    }
    void start(cudaStream_t value){stream=value;check(cudaLaunchHostFunc(stream,callback,this),"gate actual caller stream");}
    ~Gate(){released=true;if(stream)kv207::cleanup(cudaStreamSynchronize(stream));}
};
template<class F>void rejects(F operation){bool rejected=false;try{operation();}catch(const std::logic_error&){rejected=true;}require(rejected,"state error not rejected");}
}
