#include "test_support.hpp"
#include <fstream>
#include <numeric>
#include <optional>

namespace trace {
std::atomic<std::size_t> kernels{0},copies{0};
request_test::Gate* gate_on_next_kernel=nullptr;
}
extern "C" CUresult __real_cuLaunchKernel(CUfunction,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,CUstream,void**,void**);
extern "C" CUresult __wrap_cuLaunchKernel(CUfunction fn,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,unsigned shared,CUstream stream,void**args,void**extra){
    // Install the gate only after Ticket's real table/pinned allocations. A
    // gate before cudaMalloc could block that allocation rather than the read.
    if(trace::gate_on_next_kernel){auto* gate=trace::gate_on_next_kernel;trace::gate_on_next_kernel=nullptr;gate->start(stream);}
    ++trace::kernels;return __real_cuLaunchKernel(fn,gx,gy,gz,bx,by,bz,shared,stream,args,extra);
}
extern "C" cudaError_t __real_cudaMemcpyAsync(void*,const void*,std::size_t,cudaMemcpyKind,cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void*d,const void*s,std::size_t bytes,cudaMemcpyKind kind,cudaStream_t stream){
    ++trace::copies;return __real_cudaMemcpyAsync(d,s,bytes,kind,stream);
}
int main(int argc,char**argv){
    using namespace request_test;using request_cuda::Manager;
    if(argc!=2){std::cerr<<"supply absolute backend device.cu path\n";return 2;}
    int passed=0,failed=0;
    auto test=[&](const char* name,const std::function<void()>& body){
        try{body();check(cudaDeviceSynchronize(),"scenario complete");++passed;std::cout<<"PASS "<<name<<'\n';}
        catch(const std::exception&e){++failed;std::cerr<<"FAIL "<<name<<": "<<e.what()<<'\n';}
    };
    cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0),"real device properties");int runtime,driver;
    check(cudaRuntimeGetVersion(&runtime),"runtime version");check(cudaDriverGetVersion(&driver),"driver version");
    std::cout<<"DEVICE "<<prop.name<<" runtime="<<runtime<<" driver="<<driver<<'\n';
    const std::string source=argv[1];
    test("reserve-not-compute-and-empty-attention",[&]{Stream s;Manager m(3,2,1,3,source);Fixture f({1,2,3,4,5},9);m.open("A",f.tokens,f.salt);auto k=trace::kernels.load(),c=trace::copies.load();require(m.reserve("A",5),"reserve");auto v=m.state().requests.at("A");require(v.computed==0&&v.reserved==5&&m.state().identities.empty(),"reserved falsely committed");require(k==trace::kernels&&c==trace::copies,"reserve touched device");decode(m,"A",f,s.value);write(m,"A",f,s.value);decode(m,"A",f,s.value);});
    test("block-internal-growth-and-partial-reservation-read",[&]{Stream s;Manager m(3,4,1,3,source);Fixture f({1,2,3,4,5},1);m.open("A",f.tokens,f.salt);m.reserve("A",1);write(m,"A",f,s.value);auto id=m.state().requests.at("A").physical;m.reserve("A",2);require(m.state().requests.at("A").physical==id,"unneeded page allocation");decode(m,"A",f,s.value);write(m,"A",f,s.value);decode(m,"A",f,s.value);m.reserve("A",4);require(m.state().requests.at("A").computed==2,"growth committed unwritten data");decode(m,"A",f,s.value);});
    test("growth17-to33-keeps-first-two-pages",[&]{Stream s;Manager m(4,16,2,7,source);std::vector<int>tokens(33);std::iota(tokens.begin(),tokens.end(),0);Fixture f(tokens,2,2,7);m.open("A",tokens,2);m.reserve("A",17);write(m,"A",f,s.value);auto before=m.state().requests.at("A");m.reserve("A",33);auto after=m.state().requests.at("A");require(after.physical.size()==3&&std::equal(before.physical.begin(),before.physical.end(),after.physical.begin()),"grow lost existing physical mapping");decode(m,"A",f,s.value);write(m,"A",f,s.value);decode(m,"A",f,s.value);});
    test("active-prefix-sharing-and-release-one-owner",[&]{Stream s;Manager m(4,2,1,3,source);Fixture a({1,2,3,4,5},3),b({1,2,3,4,6},3);m.open("A",a.tokens,3);m.reserve("A",5);write(m,"A",a,s.value);m.open("B",b.tokens,3);require(m.reserve("B",5),"active prefix capacity");auto av=m.state().requests.at("A"),bv=m.state().requests.at("B");require(bv.prefix_hits==2&&bv.computed==4&&bv.physical[0]==av.physical[0]&&bv.physical[1]==av.physical[1],"active full prefix not shared");write(m,"B",b,s.value);decode(m,"A",a,s.value);m.release("A");decode(m,"B",b,s.value);});
    test("pin-active-hits-capacity-failure-restores-state",[&]{Stream s;Manager m(3,2,1,3,source);Fixture f({1,2,3,4,5},4);m.open("A",f.tokens,4);m.reserve("A",5);write(m,"A",f,s.value);m.open("B",f.tokens,4);auto before=m.state();auto k=trace::kernels.load(),c=trace::copies.load();require(!m.reserve("B",5),"full pool admission");require(m.state()==before&&k==trace::kernels&&c==trace::copies,"failed admission changed state/device");decode(m,"A",f,s.value);m.release("A");require(m.reserve("B",5),"temporary hit references leaked");require(m.state().requests.at("B").prefix_hits==2,"free cached hits lost");write(m,"B",f,s.value);decode(m,"B",f,s.value);});
    test("free-prefix-pinned-before-fresh-page-eviction",[&]{Stream s;Manager m(3,2,1,3,source);Fixture f({1,2,3,4,5},5);m.open("A",f.tokens,5);m.reserve("A",5);write(m,"A",f,s.value);auto a=m.state().requests.at("A");m.release("A");m.open("B",f.tokens,5);require(m.reserve("B",5),"free hits reserve");auto b=m.state().requests.at("B");require(b.prefix_hits==2&&b.physical[0]==a.physical[0]&&b.physical[1]==a.physical[1],"fresh allocation evicted planned prefix");write(m,"B",f,s.value);decode(m,"B",f,s.value);});
    test("aligned-prompt-final-full-block-recomputed",[&]{Stream s;Manager m(3,2,1,3,source);Fixture f({1,2,3,4},6);m.open("A",f.tokens,6);m.reserve("A",4);write(m,"A",f,s.value);m.open("B",f.tokens,6);require(m.reserve("B",4),"aligned reserve");auto b=m.state().requests.at("B");require(b.prefix_hits==1&&b.computed==2,"last aligned block improperly reused");write(m,"B",f,s.value);decode(m,"B",f,s.value);});
    test("unwritten-reservation-never-cache-hit",[&]{Stream s;Manager m(4,2,1,3,source);Fixture f({1,2,3,4,5},7);m.open("A",f.tokens,7);m.reserve("A",5);m.open("B",f.tokens,7);require(m.reserve("B",2),"private partial reserve");require(m.state().requests.at("B").prefix_hits==0&&m.state().identities.empty(),"unwritten KV published");decode(m,"B",f,s.value);write(m,"B",f,s.value);write(m,"A",f,s.value);decode(m,"A",f,s.value);decode(m,"B",f,s.value);});
    test("partial-computed-block-is-private",[&]{Stream s;Manager m(4,4,1,3,source);Fixture f({1,2,3,4,5},8);m.open("A",f.tokens,8);m.reserve("A",3);write(m,"A",f,s.value);require(m.state().identities.empty(),"partial published");m.open("B",f.tokens,8);m.reserve("B",4);require(m.state().requests.at("B").prefix_hits==0,"partial prefix reused");decode(m,"A",f,s.value);});
    test("duplicate-private-full-blocks-use-one-canonical",[&]{Stream s;Manager m(6,2,1,3,source);Fixture f({1,2,3,4,5},9);m.open("A",f.tokens,9);m.open("B",f.tokens,9);m.reserve("A",4);m.reserve("B",4);write(m,"A",f,s.value);write(m,"B",f,s.value);require(m.state().identities.size()==2,"identity duplicated");decode(m,"A",f,s.value);decode(m,"B",f,s.value);m.release("A");m.open("C",{7,8,9,10,11},10);Fixture c({7,8,9,10,11},10);m.reserve("C",4);write(m,"C",c,s.value);m.reserve("B",5);write(m,"B",f,s.value);decode(m,"B",f,s.value);});
    test("salt-isolation-changes-real-KV-output",[&]{Stream s;Manager m(3,2,1,3,source);Fixture a({1,2,3,4,5},10),b(a.tokens,91);m.open("A",a.tokens,10);m.reserve("A",5);write(m,"A",a,s.value);m.release("A");m.open("B",b.tokens,91);m.reserve("B",5);require(m.state().requests.at("B").prefix_hits==0,"cross-salt hit");write(m,"B",b,s.value);decode(m,"B",b,s.value);});
    test("same-child-tokens-different-parent-context",[&]{Stream s;Manager m(6,2,1,3,source);Fixture a({1,2,3,4,5},11),b({9,8,3,4,5},11);m.open("A",a.tokens,11);m.reserve("A",2);write(m,"A",a,s.value);m.open("B",b.tokens,11);m.reserve("B",4);write(m,"B",b,s.value);m.open("C",a.tokens,11);m.reserve("C",5);auto c=m.state().requests.at("C");require(c.prefix_hits==1&&c.computed==2,"local-block identity ignored parent history");write(m,"C",a,s.value);decode(m,"C",a,s.value);});
    test("identity-registry-is-not-cache-availability",[&]{Stream s;Manager m(3,2,1,3,source);Fixture a({1,2,3,4,5},12),b({9,8,7,6,5},13);m.open("A",a.tokens,12);m.reserve("A",5);write(m,"A",a,s.value);m.release("A");m.open("B",b.tokens,13);m.reserve("B",5);write(m,"B",b,s.value);m.release("B");m.open("C",a.tokens,12);m.reserve("C",5);require(m.state().requests.at("C").prefix_hits==0,"stale registry treated as physical hit");write(m,"C",a,s.value);decode(m,"C",a,s.value);});
    test("identity-registry-bounded-across-physical-reuse",[&]{
        Stream s;Manager m(3,2,1,1,source);
        for(int generation=0;generation<16;++generation){
            Fixture f({1,2,3,4,5},200+generation,1,1);m.open("current",f.tokens,f.salt);
            require(m.reserve("current",5),"churn reservation");write(m,"current",f,s.value);
            if(generation%4==0)decode(m,"current",f,s.value);
            m.release("current");require(m.state().identities.size()<=3,"evicted prefix identity retained forever");
        }
    });
    test("eviction-keeps-unrelated-canonical-prefix-reusable", [&] {
        Stream stream;
        Manager manager(2, 2, 1, 3, source);
        Fixture evicted({1, 2, 3}, 101);
        Fixture kept({4, 5, 6}, 102);
        manager.open("first", evicted.tokens, evicted.salt);
        require(manager.reserve("first", 2), "first page");
        write(manager, "first", evicted, stream.value);
        manager.open("second", kept.tokens, kept.salt);
        require(manager.reserve("second", 2), "second page");
        write(manager, "second", kept, stream.value);
        const auto previous = manager.state().identities;
        manager.release("first");
        manager.release("second");

        manager.open("replacement", {7, 8, 9}, 103);
        require(manager.reserve("replacement", 2), "replacement page");
        const auto remaining = manager.state().identities;
        request_cuda::Identity kept_prefix{kept.salt, {4, 5}};
        require(remaining.size() == 1 && remaining.at(kept_prefix) == previous.at(kept_prefix),
                "reuse erased an unrelated canonical page");
        manager.release("replacement");

        manager.open("reuse", kept.tokens, kept.salt);
        require(manager.reserve("reuse", 3), "reused prefix and private tail");
        require(manager.state().requests.at("reuse").prefix_hits == 1, "canonical page not reusable");
        write(manager, "reuse", kept, stream.value);
        decode(manager, "reuse", kept, stream.value);
    });
    test("capacity-refusal-new-request-no-device-work",[&]{Manager m(1,2,1,3,source);m.open("A",{1,2,3,4,5},1);auto before=m.state();auto k=trace::kernels.load(),c=trace::copies.load();require(!m.reserve("A",5)&&m.state()==before,"impossible reservation state");require(k==trace::kernels&&c==trace::copies,"failure wrote device");});
    test("capacity-refusal-growth-keeps-existing-computed-prefix",[&]{Stream s;Manager m(2,2,1,3,source);Fixture f({1,2,3,4,5},14);m.open("A",f.tokens,14);m.reserve("A",2);write(m,"A",f,s.value);auto before=m.state();require(!m.reserve("A",5)&&m.state()==before,"grow refusal changed old prefix");decode(m,"A",f,s.value);});
    test("same-target-and-write-noop",[&]{Stream s;Manager m(2,2,1,3,source);Fixture f({1,2,3},15);m.open("A",f.tokens,15);m.reserve("A",2);auto before=m.state();require(m.reserve("A",2)&&m.state()==before,"same-target changed metadata");write(m,"A",f,s.value);before=m.state();auto k=trace::kernels.load(),c=trace::copies.load();m.write("A",nullptr,nullptr,s.value);require(m.state()==before&&k==trace::kernels&&c==trace::copies,"completed write was not no-op");});
    test("state-errors-before-mutation",[&]{Manager m(2,2,1,3,source);m.open("A",{1,2,3},16);auto before=m.state();rejects([&]{m.open("A",{4},17);});require(m.state()==before,"duplicate changed request");rejects([&]{m.reserve("A",4);});require(m.state()==before,"invalid target changed state");m.reserve("A",1);before=m.state();rejects([&]{m.reserve("A",2);});rejects([&]{m.reserve("A",0);});require(m.state()==before,"uncomputed growth/drop changed state");rejects([&]{m.reserve("missing",1);});});
    test("empty-ID-empty-prompt-zero-output",[&]{Stream s;Manager m(1,2,1,3,source);Fixture f({},17);m.open("",{},17);auto before=m.state();auto k=trace::kernels.load(),c=trace::copies.load();require(m.reserve("",0)&&m.state()==before,"target0 mutation");m.write("",nullptr,nullptr,s.value);require(k==trace::kernels&&c==trace::copies,"empty write enqueued work");decode(m,"",f,s.value);m.release("");m.release("");require(m.state().requests.empty(),"empty request release");});
    test("real-pending-reader-prevents-reallocation",[&]{Stream s,read;Manager m(2,2,1,3,source);Fixture a({1,2,3},18),b({7,8,9},19);m.open("A",a.tokens,18);m.reserve("A",3);write(m,"A",a,s.value);DeviceFloats q(a.q,read.value),out(std::vector<float>(3,-123),read.value);Gate gate;trace::gate_on_next_kernel=&gate;auto ticket=m.attention("A",q.data(),out.data(),read.value);require(!ticket.ready(),"gate did not hold actual decode");m.release("A");m.open("B",b.tokens,19);auto before=m.state();require(!m.reserve("B",3)&&m.state()==before,"busy physical pages recycled");gate.released=true;ticket.wait();require(!gate.expired,"gate timed out");compare(out.output(),a.oracle(3));require(m.reserve("B",3),"completed pages not reusable");write(m,"B",b,s.value);decode(m,"B",b,read.value);});
    test("write-commit-waits-real-stream-completion",[&]{
        Stream s;Manager m(2,2,1,3,source);Fixture f({1,2,3},20);
        DeviceFloats k(f.k,s.value),v(f.v,s.value);m.open("A",f.tokens,20);m.reserve("A",3);
        Gate gate;gate.start(s.value);std::atomic<bool>done{false};std::exception_ptr error;
        auto before=trace::kernels.load();
        std::thread worker([&]{
            try{check(cudaSetDevice(0),"writer thread device");m.write("A",k.data(),v.data(),s.value);}
            catch(...){error=std::current_exception();}done=true;
        });
        auto end=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        while(trace::kernels.load()<before+2&&std::chrono::steady_clock::now()<end)std::this_thread::yield();
        bool queued=trace::kernels.load()>=before+2;
        // All writes are submitted, but the stream callback still holds them.
        // A version without the completion boundary has time to return early.
        auto observation=std::chrono::steady_clock::now()+std::chrono::milliseconds(200);
        while(!done.load()&&std::chrono::steady_clock::now()<observation)std::this_thread::yield();
        bool early=done.load();gate.released=true;worker.join();
        if(error)std::rethrow_exception(error);
        require(queued&&!early&&!gate.expired,"write did not respect actual completion boundary");
        require(m.state().requests.at("A").computed==3,"completed write not committed");decode(m,"A",f,s.value);
    });
    test("ticket-outlives-manager-and-request",[&]{Stream s;Fixture f({1,2,3},21);DeviceFloats q(f.q,s.value),out(std::vector<float>(3,-123),s.value);std::optional<kv207::Ticket> ticket;Gate gate;{Manager m(2,2,1,3,source);m.open("A",f.tokens,21);m.reserve("A",3);write(m,"A",f,s.value);trace::gate_on_next_kernel=&gate;ticket.emplace(m.attention("A",q.data(),out.data(),s.value));m.release("A");}require(!ticket->ready(),"pending ticket lifetime not exercised");gate.released=true;ticket->wait();require(!gate.expired,"lifetime gate expired");compare(out.output(),f.oracle(3));ticket.reset();});
    test("max1024-eight-heads-dimension128-real-payload",[&]{Stream s;Manager m(17,64,8,128,source);std::vector<int>tokens(1024);for(int i=0;i<1024;++i)tokens[i]=i%31;Fixture f(tokens,22,8,128);m.open("A",tokens,22);m.reserve("A",1024);write(m,"A",f,s.value);decode(m,"A",f,s.value);});
    test("non-power-of-two-block-head-dimension",[&]{Stream s;Manager m(8,3,3,7,source);Fixture f({1,2,3,4,5,6,7,8,9,10},23,3,7);m.open("A",f.tokens,23);m.reserve("A",10);write(m,"A",f,s.value);decode(m,"A",f,s.value);});
    test("lease-validity-query-preserves-ID-error-semantics",[&]{kv207::Pool p(1,2,1,1,source);auto miss=p.find_cached(999);require(!miss,"empty cache lease truth value");rejects([&]{(void)miss.id();});auto leases=p.allocate(1);require(bool(leases[0]),"allocated lease false");auto moved=std::move(leases[0]);require(!leases[0]&&bool(moved),"move validity");moved.reset();require(!moved,"released lease true");});
    std::cout<<"REQUEST_SUMMARY passed="<<passed<<" failed="<<failed<<" actual_driver_launches="<<trace::kernels<<" actual_async_copies="<<trace::copies<<" logical_outputs="<<checked_outputs<<" max_abs="<<double(maximum_error)<<" real_CUDA=1\n";
    return failed?1:0;
}
