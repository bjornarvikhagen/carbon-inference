#pragma once

#include "common.h"

namespace carbon {

// ============================================================================
// Paged KV Cache Manager with Cumulative Block-Level Prefix Caching & LRU
// ============================================================================
// Physical KV pool consists of `num_blocks` blocks, each storing `KV_BLOCK_SIZE` (16) tokens
// across all `num_layers` layers.
// Full blocks (16 tokens) are content-addressed by cumulative 64-bit hash:
//   H(block_k) = hash(H(block_{k-1}), tokens[k*16 .. k*16+15])
// When a new prompt arrives with a shared system prompt or multi-turn prefix,
// matching blocks are immediately reused (`ref_count++`, zero GPU prefill compute!).
// Copy-on-write / unreferenced cached blocks stay in an LRU list and are evicted
// on demand when free uncached blocks run out.

class PagedKVCacheManager {
public:
    explicit PagedKVCacheManager(uint32_t num_blocks);

    struct PrefixMatchResult {
        std::vector<int32_t> matched_blocks;  // Physical block IDs already populated in GPU KV cache
        uint32_t matched_tokens = 0;          // Multiple of KV_BLOCK_SIZE (always leaves >= 1 token to run LM head)
        std::vector<uint64_t> block_hashes;   // Cumulative hashes for matched blocks
    };

    // Match full blocks of a prompt against cached prefix blocks and pin them (ref_count++)
    PrefixMatchResult match_and_pin_prefix(const std::vector<int32_t>& prompt_tokens);

    // Allocate `count` writable physical blocks (from free list or LRU unpinned cached blocks)
    bool allocate_blocks(uint32_t count, std::vector<int32_t>& out_blocks);

    // Register a newly filled full block (16 tokens) into the prefix hash table
    uint64_t register_full_block(int32_t block_id, uint64_t parent_hash, const int32_t* tokens16);

    // Release sequence's blocks (decrements ref_count; moves ref_count==0 blocks to LRU or free list)
    void release_blocks(const std::vector<int32_t>& blocks);

    uint32_t total_blocks() const { return num_blocks_; }
    uint32_t available_blocks() const;  // Free + evictable (ref_count == 0) cached blocks
    uint32_t active_pinned_blocks() const;
    uint64_t prefix_hit_tokens() const { std::lock_guard lk(mu_); return prefix_hit_tokens_; }
    uint64_t total_prompt_tokens() const { std::lock_guard lk(mu_); return total_prompt_tokens_; }
    double prefix_hit_rate() const {
        std::lock_guard lk(mu_);
        return total_prompt_tokens_ > 0
                   ? static_cast<double>(prefix_hit_tokens_) / static_cast<double>(total_prompt_tokens_)
                   : 0.0;
    }

    static uint64_t compute_block_hash(uint64_t parent_hash, const int32_t* tokens16);

private:
    struct BlockMeta {
        int32_t ref_count = 0;
        bool has_hash = false;
        uint64_t hash = 0;
        uint64_t last_access_tick = 0;
        std::array<int32_t, KV_BLOCK_SIZE> tokens{};
    };

    uint32_t num_blocks_ = 0;
    uint64_t tick_ = 0;
    std::vector<BlockMeta> blocks_;
    std::vector<int32_t> free_unhashed_;            // Never-used or invalidated blocks (O(1) pop)
    std::unordered_map<uint64_t, int32_t> hash_to_block_;

    uint64_t prefix_hit_tokens_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    mutable std::mutex mu_;

    int32_t evict_one_lru_locked();
};

}  // namespace carbon
