#include "test_support.hpp"
int main(int argc,char**argv){
    using namespace request_test;
    if(argc!=2)return 2;
    try{
        Stream stream;request_cuda::Manager manager(3,2,1,1,argv[1]);std::size_t maximum=0;
        for(int generation=0;generation<32;++generation){
            Fixture f({1,2,3,4,5},100+generation,1,1);
            manager.open("current",f.tokens,f.salt);require(manager.reserve("current",5),"registry probe reserve");
            write(manager,"current",f,stream.value);decode(manager,"current",f,stream.value);manager.release("current");
            maximum=std::max(maximum,manager.state().identities.size());
        }
        auto final_keys = manager.state().identities.size();
        require(final_keys == 2 && maximum == 2, "only the latest two full pages should remain canonical");
        std::cout<<"REGISTRY_TRACE generations=32 capacity=3 final_keys="<<final_keys
                 <<" max_keys="<<maximum<<" checked_actual_outputs="<<checked_outputs<<" real_CUDA=1\n";
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
