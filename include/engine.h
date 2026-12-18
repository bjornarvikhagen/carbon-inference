#pragma once

#include <condition_variable>
#include <deque>
#include <future>
#include <thread>

#include "backend.h"
#include "common.h"
#include "kv_cache.h"
#include "model_config.h"
#include "tokenizer.h"

namespace carbon {

struct SamplingParams {
    float temperature = 0.0f;         // 0.0 -> greedy argmax (zero-overhead GPU fast path!)
    float top_p = 1.0f;
    int32_t top_k = 0;                // 0 = disabled, >0 = keep top_k candidates
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;  // 1.0 = disabled
    uint32_t max_tokens = 256;
    uint64_t seed = 0;                // 0 = random seed
    bool ignore_eos = false;
    std::vector<std::string> stop_strings;
};

struct StreamChunk {
    int32_t token_id = -1;
    std::string text_delta;
    bool finished = false;
    std::string finish_reason;        // "stop", "length", "cancelled", "error"
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t cached_prefix_tokens = 0;
    double ttft_ms = 0.0;
};

using TokenStreamCallback = std::function<bool(const StreamChunk&)>; // Return false to cancel request!

struct GenerationResult {
    std::string text;
    std::vector<int32_t> token_ids;
    std::string finish_reason;
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t cached_prefix_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
};

struct EngineConfig {
    uint32_t max_batch_tokens = 512;      // Max tokens per ragged forward pass (chunked prefill + decode)
    uint32_t max_concurrent_seqs = 64;    // Max simultaneous active sequences
    uint32_t num_kv_blocks = 0;           // 0 = auto-size from available unified memory budget
    size_t kv_cache_budget_mb = 2048;     // Default 2 GB KV cache pool if num_kv_blocks == 0
    bool enable_prefix_cache = true;
    uint32_t draft_tokens = 0;       // Prompt lookup, solo greedy only (0..7)
    uint32_t mixed_prefill = 0;      // Limit total prefill tokens when decoding (0 = remaining budget)
    std::string prefix_file, prefix_snapshot;
};

struct EngineMetrics {
    uint64_t total_requests = 0;
    uint64_t completed_requests = 0;
    uint64_t active_requests = 0;
    uint64_t queued_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_generated_tokens = 0;
    uint64_t draft_proposed = 0, draft_accepted = 0;
    uint64_t prefix_cached_tokens = 0;
    double avg_decode_tok_per_s = 0.0;
    double recent_tok_per_s = 0.0;
    uint32_t kv_total_blocks = 0;
    uint32_t kv_used_blocks = 0;
    double rss_mb = 0.0;
    double peak_rss_mb = 0.0;
    double weight_mb = 0.0;
    double kv_cache_mb = 0.0;
    std::string backend_name;
    std::string device_name;
};

// ============================================================================
// Iteration-Level Continuous Batching Inference Engine
// ============================================================================
class InferenceEngine {
public:
    InferenceEngine(
        ModelWeights weights,
        Tokenizer tokenizer,
        std::unique_ptr<ComputeBackend> backend,
        const EngineConfig& cfg = {});
    ~InferenceEngine();

    // Start/stop background continuous-batching scheduler loop
    void start();
    void stop();

    // Submit an asynchronous streaming request (thread-safe, lock-minimal)
    uint64_t submit_request(
        std::vector<int32_t> prompt_tokens,
        const SamplingParams& sampling,
        TokenStreamCallback on_chunk);

    // Synchronous convenience wrapper (safe to call from multiple HTTP worker threads concurrently!)
    GenerationResult generate(
        const std::string& prompt,
        const SamplingParams& sampling,
        TokenStreamCallback on_stream = nullptr);

    GenerationResult generate_from_tokens(
        std::vector<int32_t> prompt_tokens,
        const SamplingParams& sampling,
        TokenStreamCallback on_stream = nullptr);

    void cancel_request(uint64_t request_id);

    // Direct single-thread step execution (for deterministic unit tests without background thread)
    bool step_once();

    size_t kv_token_capacity() const { return size_t(cfg_.num_kv_blocks) * KV_BLOCK_SIZE; }
    const ModelConfig& model_config() const { return weights_.config; }
    const Tokenizer& tokenizer() const { return tokenizer_; }
    EngineMetrics metrics() const;

private:
    struct SequenceState {
        uint64_t id = 0;
        std::vector<int32_t> prompt_tokens;
        std::vector<int32_t> generated_tokens;
        SamplingParams sampling;
        TokenStreamCallback callback;

        std::vector<int32_t> block_table;
        uint64_t last_full_block_hash = 0;
        uint32_t num_computed_tokens = 0; // Prefix-matched or already prefilled tokens
        uint32_t cached_prefix_tokens = 0;

        std::string pending_utf8;
        std::string pending_stop;
        uint64_t rng_state = 0x853c49e6748fea9bULL;

        double enqueue_ms = 0.0;
        double first_token_ms = 0.0;
        std::atomic<bool> cancelled{false};
        bool finished = false;
    };

    ModelWeights weights_;
    Tokenizer tokenizer_;
    std::unique_ptr<ComputeBackend> backend_;
    EngineConfig cfg_;
    std::unique_ptr<PagedKVCacheManager> kv_manager_;

    mutable std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<SequenceState>> waiting_queue_;
    std::unordered_map<uint64_t, std::shared_ptr<SequenceState>> active_map_;
    std::vector<std::shared_ptr<SequenceState>> running_seqs_;

    std::atomic<bool> running_{false};
    std::atomic<uint64_t> next_req_id_{1};
    std::thread worker_thread_;

    // Pre-allocated scratch arrays for zero-allocation ragged batch construction per iteration
    std::vector<int32_t> batch_token_ids_;
    std::vector<int32_t> batch_positions_;
    std::vector<int32_t> batch_kv_slots_;
    std::vector<SequenceAttnMeta> batch_seq_meta_;
    std::vector<int32_t> batch_block_tables_;
    std::vector<int32_t> batch_logit_indices_;
    std::vector<int32_t> batch_output_ids_;
    std::vector<RowSampling> batch_sampling_;
    std::vector<float> logits_scratch_;

    // Metrics counters
    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> completed_requests_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_generated_tokens_{0};
    std::atomic<uint64_t> draft_proposed_{0}, draft_accepted_{0};
    std::atomic<double> engine_active_decode_ms_{0.0};
    double recent_window_start_ms_ = 0.0;
    uint64_t recent_window_tokens_ = 0;
    std::atomic<double> recent_tok_per_s_{0.0};

    void prepare_prefix();
    void scheduler_loop();
    void emit_token(SequenceState& seq, int32_t token, double time_ms);
    int32_t sample_token(SequenceState& seq, uint32_t logit_row_idx);
    void release_sequence(SequenceState& seq);
};

}  // namespace carbon
