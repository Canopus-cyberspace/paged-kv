#include "manager.hpp"
#include <iostream>
int main(int argc,char**argv){
    using namespace kv207;
    if(argc!=2){std::cerr<<"supply absolute device.cu path\n";return 2;}
    try{
        cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"caller stream");
        {
            request_cuda::Manager manager(4,2,1,1,argv[1]);
            Buffer k(5*sizeof(float)),v(5*sizeof(float)),q(sizeof(float)),out(sizeof(float));
            const float host_k[]={0,1,2,3,4},host_v[]={2,4,8,16,32},host_q=1;float actual=0;
            check(cudaMemcpyAsync(k.data,host_k,sizeof(host_k),cudaMemcpyHostToDevice,stream),"initial K producer");
            check(cudaMemcpyAsync(v.data,host_v,sizeof(host_v),cudaMemcpyHostToDevice,stream),"initial V producer");
            check(cudaMemcpyAsync(q.data,&host_q,sizeof(host_q),cudaMemcpyHostToDevice,stream),"initial Q producer");
            manager.open("A",{1,2,3,4,5},7);manager.reserve("A",5);
            std::cout<<"A reserved="<<manager.state().requests.at("A").reserved<<" computed="<<manager.state().requests.at("A").computed<<'\n';
            manager.write("A",static_cast<float*>(k.data),static_cast<float*>(v.data),stream);
            manager.open("B",{1,2,3,4,5},7);
            if(!manager.reserve("B",5))throw std::runtime_error("demo capacity");
            auto state=manager.state().requests.at("B");
            std::cout<<"B prefix_hits="<<state.prefix_hits<<" computed="<<state.computed<<" blocks=";
            for(int id:state.physical)std::cout<<id<<' ';
            std::cout<<'\n';
            manager.write("B",static_cast<float*>(k.data)+4,static_cast<float*>(v.data)+4,stream);
            auto ticket=manager.attention("B",static_cast<float*>(q.data),static_cast<float*>(out.data),stream);ticket.wait();
            check(cudaMemcpy(&actual,out.data,sizeof(actual),cudaMemcpyDeviceToHost),"read actual GPU result");
            std::cout<<"actual GPU paged attention="<<actual<<'\n';
            manager.release("A");manager.release("B");
        }
        check(cudaStreamSynchronize(stream),"complete before stream release");check(cudaStreamDestroy(stream),"destroy caller stream");
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
