#pragma once

#include "common.h"
#include "model_config.h"

namespace carbon {

// ============================================================================
// Ragged Iteration Step Descriptor (Unifies Prefill, Chunked Prefill & Batched Decode)
// ============================================================================
struct SequenceAttnMeta {
    int32_t q_start = 0;       // Offset into ragged batch [0 .. total_tokens)
    int32_t q_len = 0;         // 1 for decode, >= 1 for prefill chunk
    int32_t kv_len = 0;        // Total populated KV length including these q_len tokens
    int32_t block_table_offset = 0; // Offset into flat block_tables array
};

struct RaggedBatchInput {
    // Per-token ragged arrays of length `total_tokens`
    const int32_t* token_ids = nullptr;
    const int32_t* positions = nullptr;
    const int32_t* kv_slots = nullptr;  // physical_block * KV_BLOCK_SIZE + slot_in_block
    uint32_t total_tokens = 0;

    // Per-sequence attention metadata of length `num_seqs`
    const SequenceAttnMeta* seq_meta = nullptr;
    uint32_t num_seqs = 0;

    // Flat physical block IDs referenced by seq_meta[s].block_table_offset
    const int32_t* block_tables = nullptr;
    uint32_t total_block_table_entries = 0;

    // Selective LM Head execution: indices into [0 .. total_tokens) that emit next-token logits!
    const int32_t* logit_token_indices = nullptr;
    uint32_t num_logit_tokens = 0;

    // Fast path flag: true when every logit token uses pure greedy argmax (no temp / penalties)
    bool greedy_only = false;
};

struct BackendInfo {
    std::string name;
    std::string device_name;
    size_t recommended_working_set_bytes = 0;
    bool is_gpu = false;
};

// ============================================================================
// Compute Backend Interface (Metal 3 Apple Silicon GPU + ARM NEON Fallback)
// ============================================================================
class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    virtual BackendInfo info() const = 0;

    // Upload / zero-copy bind model weights & allocate physical Paged KV Cache + scratch workspace
    virtual void init(
        const ModelWeights& weights,
        uint32_t num_kv_blocks,
        uint32_t max_batch_tokens,
        uint32_t max_seqs) = 0;

    // Execute full Transformer forward pass for a ragged batch.
    // - If input.greedy_only == true: fills `out_greedy_ids[0 .. num_logit_tokens-1]` directly via on-GPU ArgMax!
    // - Otherwise: populates unified-memory logits pointer accessible via `logits_fp16_ptr()` (or `read_logits_fp32`).
    virtual void forward(
        const RaggedBatchInput& input,
        int32_t* out_greedy_ids) = 0;

    // Direct zero-copy pointer to [num_logit_tokens, vocab_size] FP16 logits (if supported) or FP32 conversion
    virtual const uint16_t* logits_fp16_ptr() const { return nullptr; }
    virtual void read_logits_row_fp32(uint32_t logit_row_idx, float* dst_vocab) const = 0;

    virtual size_t kv_cache_bytes() const = 0;
};

// Factory functions
// Returns nullptr if Metal GPU is unavailable (e.g., headless sandboxed environment without IOKit)
std::unique_ptr<ComputeBackend> create_metal_backend(const std::string& metallib_or_shader_dir = "");
std::unique_ptr<ComputeBackend> create_neon_backend(int num_threads = 8);

}  // namespace carbon
