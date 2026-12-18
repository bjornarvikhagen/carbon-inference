#include <limits>

#include "kv_cache.h"

namespace carbon {

PagedKVCacheManager::PagedKVCacheManager(uint32_t num_blocks)
    : num_blocks_(num_blocks), blocks_(num_blocks) {
    free_unhashed_.reserve(num_blocks);
    // Push in reverse so block 0 is popped first
    for (int32_t i = static_cast<int32_t>(num_blocks) - 1; i >= 0; --i) {
        free_unhashed_.push_back(i);
    }
}

uint64_t PagedKVCacheManager::compute_block_hash(uint64_t parent_hash, const int32_t* tokens16) {
    uint64_t h = parent_hash ^ 0xCBF29CE484222325ULL;
    for (int i = 0; i < KV_BLOCK_SIZE; ++i) {
        uint64_t k = static_cast<uint64_t>(static_cast<uint32_t>(tokens16[i]));
        k += 0x9E3779B97F4A7C15ULL;
        k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ULL;
        k = (k ^ (k >> 27)) * 0x94D049BB133111EBULL;
        h ^= k ^ (k >> 31);
        h = (h * 0x100000001B3ULL) ^ (h >> 29);
    }
    // Avoid 0 sentinel
    return (h == 0) ? 1ULL : h;
}

PagedKVCacheManager::PrefixMatchResult PagedKVCacheManager::match_and_pin_prefix(
    const std::vector<int32_t>& prompt_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    PrefixMatchResult res;
    if (prompt_tokens.empty()) return res;

    total_prompt_tokens_ += prompt_tokens.size();

    // Always leave >= 1 token uncached so forward() runs LM head on the final prompt token
    const uint32_t max_full_blocks = static_cast<uint32_t>((prompt_tokens.size() - 1) / KV_BLOCK_SIZE);
    uint64_t parent_hash = 0;

    for (uint32_t b = 0; b < max_full_blocks; ++b) {
        const int32_t* tok_ptr = prompt_tokens.data() + b * KV_BLOCK_SIZE;
        uint64_t h = compute_block_hash(parent_hash, tok_ptr);
        auto it = hash_to_block_.find(h);
        if (it == hash_to_block_.end()) break;

        int32_t bid = it->second;
        BlockMeta& meta = blocks_[static_cast<size_t>(bid)];
        if (!meta.has_hash || meta.hash != h ||
            std::memcmp(meta.tokens.data(), tok_ptr, KV_BLOCK_SIZE * sizeof(int32_t)) != 0) {
            break;
        }

        meta.ref_count += 1;
        meta.last_access_tick = ++tick_;
        res.matched_blocks.push_back(bid);
        res.block_hashes.push_back(h);
        res.matched_tokens += KV_BLOCK_SIZE;
        parent_hash = h;
    }

    prefix_hit_tokens_ += res.matched_tokens;
    return res;
}

int32_t PagedKVCacheManager::evict_one_lru_locked() {
    int32_t best_bid = -1;
    uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();

    for (uint32_t i = 0; i < num_blocks_; ++i) {
        const auto& m = blocks_[i];
        if (m.ref_count == 0 && m.has_hash) {
            if (m.last_access_tick < oldest_tick) {
                oldest_tick = m.last_access_tick;
                best_bid = static_cast<int32_t>(i);
            }
        }
    }

    if (best_bid >= 0) {
        auto& m = blocks_[static_cast<size_t>(best_bid)];
        hash_to_block_.erase(m.hash);
        m.has_hash = false;
        m.hash = 0;
    }
    return best_bid;
}

bool PagedKVCacheManager::allocate_blocks(uint32_t count, std::vector<int32_t>& out_blocks) {
    if (count == 0) return true;
    std::lock_guard<std::mutex> lk(mu_);

    // Check total available before mutating
    uint32_t evictable = 0;
    if (free_unhashed_.size() < count) {
        for (uint32_t i = 0; i < num_blocks_; ++i) {
            if (blocks_[i].ref_count == 0 && blocks_[i].has_hash) ++evictable;
        }
        if (free_unhashed_.size() + evictable < count) {
            return false;
        }
    }

    out_blocks.reserve(out_blocks.size() + count);
    for (uint32_t k = 0; k < count; ++k) {
        int32_t bid = -1;
        if (!free_unhashed_.empty()) {
            bid = free_unhashed_.back();
            free_unhashed_.pop_back();
        } else {
            bid = evict_one_lru_locked();
        }
        assert(bid >= 0);
        auto& m = blocks_[static_cast<size_t>(bid)];
        m.ref_count = 1;
        m.has_hash = false;
        m.hash = 0;
        m.last_access_tick = ++tick_;
        out_blocks.push_back(bid);
    }
    return true;
}

uint64_t PagedKVCacheManager::register_full_block(
    int32_t block_id,
    uint64_t parent_hash,
    const int32_t* tokens16) {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t h = compute_block_hash(parent_hash, tokens16);
    auto& m = blocks_[static_cast<size_t>(block_id)];
    m.last_access_tick = ++tick_;

    if (m.has_hash) return m.hash;

    if (hash_to_block_.find(h) == hash_to_block_.end()) {
        m.has_hash = true;
        m.hash = h;
        std::memcpy(m.tokens.data(), tokens16, KV_BLOCK_SIZE * sizeof(int32_t));
        hash_to_block_[h] = block_id;
    }
    return h;
}

void PagedKVCacheManager::release_blocks(const std::vector<int32_t>& blocks) {
    if (blocks.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    // Give the tail the oldest ticks so LRU preserves the usable prefix.
    for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
        const int32_t bid = *it;
        if (bid < 0 || static_cast<uint32_t>(bid) >= num_blocks_) continue;
        auto& m = blocks_[static_cast<size_t>(bid)];
        assert(m.ref_count > 0);
        m.ref_count -= 1;
        m.last_access_tick = ++tick_;
        if (m.ref_count == 0 && !m.has_hash) {
            free_unhashed_.push_back(bid);
        }
    }
}

uint32_t PagedKVCacheManager::available_blocks() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t avail = static_cast<uint32_t>(free_unhashed_.size());
    for (uint32_t i = 0; i < num_blocks_; ++i) {
        if (blocks_[i].ref_count == 0 && blocks_[i].has_hash) ++avail;
    }
    return avail;
}

uint32_t PagedKVCacheManager::active_pinned_blocks() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t used = 0;
    for (uint32_t i = 0; i < num_blocks_; ++i) {
        if (blocks_[i].ref_count > 0) ++used;
    }
    return used;
}

}  // namespace carbon
