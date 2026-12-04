#pragma once
#include "../kv_cuda/pool.hpp"
#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace request_cuda {
// Exact Host identity: all preceding tokens and model/context salt, not a
// local-block hash with an unspoken collision or parent-context assumption.
struct Identity {
    std::uint64_t salt;
    std::vector<int> prefix;
    bool operator<(const Identity& b) const {return std::tie(salt,prefix)<std::tie(b.salt,b.prefix);}
    bool operator==(const Identity& b) const {return salt==b.salt&&prefix==b.prefix;}
};
struct RequestView {
    std::vector<int> tokens,physical;
    std::uint64_t salt;
    std::size_t computed,reserved,prefix_hits;
    bool operator==(const RequestView& b) const {
        return tokens==b.tokens&&physical==b.physical&&salt==b.salt&&computed==b.computed&&reserved==b.reserved&&prefix_hits==b.prefix_hits;
    }
};
struct Metadata {
    std::map<std::string,RequestView> requests;
    std::map<Identity,std::uint64_t> identities;
    std::uint64_t next;
    bool operator==(const Metadata& b) const {return requests==b.requests&&identities==b.identities&&next==b.next;}
};
class Manager {
    struct Request {
        std::vector<int> tokens;
        std::uint64_t salt;
        std::vector<kv207::Lease> blocks;
        std::size_t computed=0,reserved=0,prefix_hits=0;
    };
    kv207::Pool pool_;
    std::size_t block_size_,width_;
    std::map<std::string,Request> requests_;
    using IdentityMap = std::map<Identity, std::uint64_t>;
    IdentityMap identities_;
    // Iterators stay valid until their canonical entry is erased.
    std::map<std::uint64_t, IdentityMap::iterator> identities_by_id_;
    std::uint64_t next_=1;
    std::size_t blocks_for(std::size_t tokens) const {return tokens/block_size_+std::size_t(tokens%block_size_!=0);}
    Identity identity(const Request& r,std::size_t block) const {
        return {r.salt,std::vector<int>(r.tokens.begin(),r.tokens.begin()+(block+1)*block_size_)};
    }
    void forget_evicted_identities(const std::vector<std::uint64_t>& evicted) {
        for (auto id : evicted) {
            auto entry = identities_by_id_.find(id);
            if (entry == identities_by_id_.end()) continue;
            identities_.erase(entry->second);
            identities_by_id_.erase(entry);
        }
    }
    void publish_prefix(const Request& request, std::size_t block) {
        auto [entry, inserted] = identities_.emplace(identity(request, block), next_);
        // Keep the first canonical page when requests computed duplicate copies.
        if (!inserted) return;
        try {
            identities_by_id_.emplace(next_, entry);
            pool_.publish(request.blocks[block], next_);
        } catch (...) {
            identities_by_id_.erase(next_);
            identities_.erase(entry);
            throw;
        }
        ++next_;
    }
public:
    Manager(int capacity,int block_size,int heads,int dimension,const std::string& source)
        :pool_(capacity,block_size,heads,dimension,source),block_size_(block_size),width_(std::size_t(heads)*dimension) {}
    Manager(const Manager&)=delete;Manager& operator=(const Manager&)=delete;
    void open(const std::string& id,std::vector<int> tokens,std::uint64_t salt){
        if(!requests_.emplace(id,Request{std::move(tokens),salt,{}}).second)throw std::invalid_argument("duplicate request");
    }
    bool reserve(const std::string& id,std::size_t target){
        auto& r=requests_.at(id);
        if(target<r.reserved||target>r.tokens.size())throw std::invalid_argument("reservation target");
        if(target==r.reserved)return true;
        if(r.computed!=r.reserved)throw std::logic_error("complete existing reservation before growth");
        const auto needed=blocks_for(target);
        r.blocks.reserve(needed); // Host allocation before any reference/cache mutation
        std::vector<kv207::Lease> hits;
        if(r.reserved==0){
            const auto limit=std::min((r.tokens.size()-1)/block_size_,target/block_size_);
            hits.reserve(limit);
            for(std::size_t i=0;i<limit;++i){
                auto key=identities_.find(identity(r,i));
                if(key==identities_.end())break;
                auto block=pool_.find_cached(key->second);
                if(!block)break;
                hits.push_back(std::move(block)); // pin BEFORE fresh allocation can evict it
            }
        }
        const auto fresh=needed-r.blocks.size()-hits.size();
        std::vector<std::uint64_t> evicted;
        auto allocated=pool_.allocate(fresh, &evicted);
        if(allocated.size()!=fresh)return false; // staged hit Leases restore refs on exit
        // Fresh allocation may evict old canonical pages. Their full-prefix
        // Host keys must not accumulate forever across distinct prompts.
        forget_evicted_identities(evicted);
        if(r.reserved==0){r.computed=hits.size()*block_size_;r.prefix_hits=hits.size();}
        for(auto& block:hits)r.blocks.push_back(std::move(block));
        for(auto& block:allocated)r.blocks.push_back(std::move(block));
        r.reserved=target;return true;
    }
    void write(const std::string& id,const float* device_k,const float* device_v,cudaStream_t stream){
        auto& r=requests_.at(id);
        if(r.computed==r.reserved)return;
        std::size_t position=r.computed,offset=0;
        while(position<r.reserved){
            const auto count=std::min(block_size_-position%block_size_,r.reserved-position);
            pool_.append(r.blocks[position/block_size_],device_k+offset*width_,device_v+offset*width_,int(count),stream);
            position+=count;offset+=count;
        }
        // This manager intentionally commits synchronously. Submitted capacity
        // cannot become a completed/published prefix before real GPU completion.
        kv207::check(cudaStreamSynchronize(stream),"complete request KV writes");
        r.computed=r.reserved;
        for (std::size_t i = 0; i < r.computed / block_size_; ++i) publish_prefix(r, i);
    }
    kv207::Ticket attention(const std::string& id,const float* query,float* output,cudaStream_t stream){
        auto& r=requests_.at(id);
        std::vector<const kv207::Lease*> table;table.reserve(blocks_for(r.computed));
        for(std::size_t i=0;i<blocks_for(r.computed);++i)table.push_back(&r.blocks[i]);
        return pool_.attention(table,query,output,stream);
    }
    void release(const std::string& id){requests_.erase(id);}
    Metadata state() const {
        Metadata result{{},identities_,next_};
        for(const auto& [id,r]:requests_){
            RequestView view{r.tokens,{},r.salt,r.computed,r.reserved,r.prefix_hits};
            for(const auto& block:r.blocks)view.physical.push_back(block.id());
            result.requests.emplace(id,std::move(view));
        }
        return result; // Host bookkeeping only, never a CPU K/V payload mirror
    }
};
}
