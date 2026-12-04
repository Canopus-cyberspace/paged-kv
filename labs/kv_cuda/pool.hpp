#pragma once
#include "runtime.hpp"
#include <memory>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace kv207 {
struct State {
    struct Block { int refs = 0, used = 0; bool recorded = false; std::optional<std::uint64_t> key; Event last; };
    int device = 0, P, B, H, D;
    Buffer keys, values;
    Module module;
    CUfunction append_kernel, attention_kernel;
    std::vector<Block> blocks;
    std::unordered_map<std::uint64_t,int> cache;
    std::mutex mutex;
    static int current_device() { int d; check(cudaGetDevice(&d),"current device"); check(cudaFree(nullptr),"initialize context"); return d; }
    static std::size_t bytes(int p,int b,int h,int d) {
        if (p<1||p>4096||b<1||b>128||h<1||h>8||d<1||d>128) throw std::invalid_argument("pool shape outside contract");
        return std::size_t(p)*b*h*d*sizeof(float);
    }
    State(int p,int b,int h,int d,const std::string& source): device(current_device()),P(p),B(b),H(h),D(d),
        keys(bytes(p,b,h,d)),values(bytes(p,b,h,d)),module(source,device),
        append_kernel(module.function("append_kv")),attention_kernel(module.function("paged_decode")),blocks(p) {}
    void selected() const { int d; check(cudaGetDevice(&d),"current device"); if (d!=device) throw std::logic_error("wrong current CUDA device"); }
    bool ready(Block& b) {
        if (!b.recorded) return true;
        const auto result = cudaEventQuery(b.last.value);
        if (result==cudaErrorNotReady) return false;
        check(result,"block completion query"); return true;
    }
    void wait(Block& b,cudaStream_t stream) { if (b.recorded) check(cudaStreamWaitEvent(stream,b.last.value,0),"wait for previous block use"); }
    void record(Block& b,cudaStream_t stream) { check(cudaEventRecord(b.last.value,stream),"record block use"); b.recorded=true; }
    ~State() {
        // Member destructors run after this body: keep device selected through
        // their destruction by requiring all resources released here explicitly.
        DeviceScope scope(device); cleanup(cudaDeviceSynchronize());
        for (auto& b:blocks) { cleanup(cudaEventDestroy(b.last.value)); b.last.value=nullptr; }
        if (keys.data) { cleanup(cudaFree(keys.data)); keys.data=nullptr; }
        if (values.data) { cleanup(cudaFree(values.data)); values.data=nullptr; }
        if (module.module) { if (cuModuleUnload(module.module)!=CUDA_SUCCESS) std::abort(); module.module=nullptr; }
    }
};

class Pool;
class Lease {
    std::shared_ptr<State> state_; int id_ = -1;
    Lease(std::shared_ptr<State> state,int id):state_(std::move(state)),id_(id) {}
    friend class Pool;
public:
    Lease() = default;
    Lease(const Lease&) = delete; Lease& operator=(const Lease&) = delete;
    Lease(Lease&& rhs) noexcept:state_(std::move(rhs.state_)),id_(std::exchange(rhs.id_,-1)) {}
    Lease& operator=(Lease&& rhs) noexcept { if (this!=&rhs) { reset(); state_=std::move(rhs.state_); id_=std::exchange(rhs.id_,-1); } return *this; }
    ~Lease() { reset(); }
    explicit operator bool() const noexcept { return bool(state_); }
    int id() const { if (!state_) throw std::logic_error("empty Lease"); return id_; }
    Lease share() const {
        if (!state_) throw std::logic_error("share empty Lease");
        std::lock_guard<std::mutex> lock(state_->mutex); ++state_->blocks[id_].refs; return Lease(state_,id_);
    }
    void reset() noexcept {
        if (!state_) return;
        { std::lock_guard<std::mutex> lock(state_->mutex); --state_->blocks[id_].refs; }
        state_.reset(); id_=-1;
    }
};

class Ticket {
    struct Pending {
        std::shared_ptr<State> state;
        Buffer table;
        int* host_table = nullptr;
        Event complete;
        bool recorded = false;
        Pending(std::shared_ptr<State> s,std::size_t n):state(std::move(s)),table(n*sizeof(int)) {
            if (n) { void* p=nullptr; check(cudaMallocHost(&p,n*sizeof(int)),"pinned block table"); host_table=static_cast<int*>(p); }
        }
        ~Pending() {
            DeviceScope scope(state->device);
            if (recorded) cleanup(cudaEventSynchronize(complete.value));
            if (host_table) cleanup(cudaFreeHost(host_table));
            if (table.data) { cleanup(cudaFree(table.data)); table.data=nullptr; }
            cleanup(cudaEventDestroy(complete.value)); complete.value=nullptr;
        }
    };
    std::unique_ptr<Pending> pending_;
    explicit Ticket(std::unique_ptr<Pending> p):pending_(std::move(p)) {}
    friend class Pool;
public:
    Ticket(Ticket&&) noexcept = default; Ticket& operator=(Ticket&&) noexcept = default;
    Ticket(const Ticket&) = delete; Ticket& operator=(const Ticket&) = delete;
    void wait() const { if (pending_) { DeviceScope scope(pending_->state->device); check(cudaEventSynchronize(pending_->complete.value),"attention completion"); } }
    bool ready() const {
        if (!pending_) return true;
        DeviceScope scope(pending_->state->device); auto result=cudaEventQuery(pending_->complete.value);
        if (result==cudaErrorNotReady) return false;
        check(result,"query attention completion"); return true;
    }
};

class Pool {
    std::shared_ptr<State> s_;
    int owned(const Lease& lease) const {
        if (lease.state_!=s_) throw std::invalid_argument("foreign or empty Lease");
        return lease.id_;
    }
public:
    Pool(int p,int b,int h,int d,const std::string& source):s_(std::make_shared<State>(p,b,h,d,source)) {}
    std::vector<Lease> allocate(std::size_t count, std::vector<std::uint64_t>* evicted = nullptr) {
        s_->selected();
        if (count == 0) return {};
        std::lock_guard<std::mutex> lock(s_->mutex);
        std::vector<int> ids;
        if (count>std::size_t(s_->P)) return {};
        for (int id=0;id<s_->P && ids.size()<count;++id) if (!s_->blocks[id].refs && s_->ready(s_->blocks[id])) ids.push_back(id);
        if (ids.size()!=count) return {};
        std::vector<Lease> result;
        result.reserve(count);
        // Report keys only after the entire allocation can succeed.
        if (evicted) evicted->reserve(evicted->size() + count);
        for (int id:ids) {
            auto& b=s_->blocks[id];
            if (b.key) {
                if (evicted) evicted->push_back(*b.key);
                s_->cache.erase(*b.key);
            }
            b.key.reset(); b.refs=1; b.used=0; result.push_back(Lease(s_,id));
        }
        return result;
    }
    Lease find_cached(std::uint64_t key) {
        s_->selected(); std::lock_guard<std::mutex> lock(s_->mutex);
        const auto it=s_->cache.find(key); if (it==s_->cache.end()) return {};
        ++s_->blocks[it->second].refs; return Lease(s_,it->second);
    }
    void publish(const Lease& lease,std::uint64_t key) {
        s_->selected(); std::lock_guard<std::mutex> lock(s_->mutex); auto& b=s_->blocks[owned(lease)];
        if (b.used!=s_->B || b.key) throw std::logic_error("publish requires a full unpublished block");
        if (!s_->cache.emplace(key,lease.id_).second) throw std::logic_error("duplicate cache key");
        b.key=key;
    }
    void append(const Lease& lease,const float* k,const float* v,int count,cudaStream_t stream) {
        s_->selected(); std::lock_guard<std::mutex> lock(s_->mutex); int id=owned(lease); auto& b=s_->blocks[id];
        if (b.refs!=1 || b.key || count<=0 || count>s_->B-b.used) throw std::logic_error("append requires exclusive writable capacity");
        device_pointer(k,s_->device); device_pointer(v,s_->device);
        s_->wait(b,stream); int used=b.used,B=s_->B,H=s_->H,D=s_->D;
        void* args[]={&s_->keys.data,&s_->values.data,&k,&v,&id,&used,&count,&B,&H,&D};
        try {
            check(cuLaunchKernel(s_->append_kernel,(count*H*D+127)/128,1,1,128,1,1,0,stream,args,nullptr),"append launch");
            s_->record(b,stream); b.used+=count;
        } catch (...) {
            // A launch may already be queued when event recording fails. Retire
            // that work before exposing writable capacity to another operation.
            cleanup(cudaStreamSynchronize(stream)); throw;
        }
    }
    Ticket attention(const std::vector<const Lease*>& leases,const float* q,float* output,cudaStream_t stream) {
        s_->selected(); std::lock_guard<std::mutex> lock(s_->mutex);
        device_pointer(q,s_->device); device_pointer(output,s_->device);
        std::vector<int> ids; ids.reserve(leases.size()); int length=0;
        for (std::size_t i=0;i<leases.size();++i) {
            if (!leases[i]) throw std::invalid_argument("null Lease in block table");
            int id=owned(*leases[i]); const auto& b=s_->blocks[id];
            if (!b.used || (i+1<leases.size() && b.used!=s_->B)) throw std::logic_error("only final block may be partial");
            if (b.used>1024-length) throw std::invalid_argument("sequence exceeds 1024 tokens");
            ids.push_back(id); length+=b.used;
        }
        if (length>1024) throw std::invalid_argument("sequence exceeds 1024 tokens");
        auto p=std::make_unique<Ticket::Pending>(s_,ids.size());
        for (std::size_t i=0;i<ids.size();++i) p->host_table[i]=ids[i];
        int B=s_->B,H=s_->H,D=s_->D;
        void* table=p->table.data;
        void* args[]={&s_->keys.data,&s_->values.data,&table,&q,&output,&length,&B,&H,&D};
        try {
            if (!ids.empty()) check(cudaMemcpyAsync(table,p->host_table,ids.size()*sizeof(int),cudaMemcpyHostToDevice,stream),"upload block table");
            for (int id:ids) s_->wait(s_->blocks[id],stream);
            check(cuLaunchKernel(s_->attention_kernel,H,1,1,128,1,1,0,stream,args,nullptr),"attention launch");
            for (int id:ids) s_->record(s_->blocks[id],stream);
            check(cudaEventRecord(p->complete.value,stream),"record attention completion"); p->recorded=true;
        } catch (...) { cleanup(cudaStreamSynchronize(stream)); throw; }
        return Ticket(std::move(p));
    }
};
}
