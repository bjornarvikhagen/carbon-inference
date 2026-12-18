#include <numeric>
#include <random>

#include "engine.h"

namespace carbon {

namespace {

inline float next_uniform01(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

// A byte-level tokenizer can split one character across several tokens.
// Each callback must still be valid UTF-8 on its own (especially SSE JSON).
void complete_utf8(std::string& delta, std::string& pending, bool final) {
    if (!pending.empty()) {
        delta.insert(0, pending);
        pending.clear();
    }
    size_t i = 0;
    while (i < delta.size()) {
        const uint8_t first = delta[i];
        if (first < 0x80) { ++i; continue; }
        const size_t width = first < 0xc2 || first > 0xf4 ? 0 :
                             first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
        size_t n = 1;
        while (n < width && i + n < delta.size()) {
            const uint8_t b = delta[i + n];
            if ((b & 0xc0) != 0x80) break;
            if (n == 1 && ((first == 0xe0 && b < 0xa0) || (first == 0xed && b >= 0xa0) ||
                           (first == 0xf0 && b < 0x90) || (first == 0xf4 && b >= 0x90))) break;
            ++n;
        }
        if (n == width) {
            i += width;
        } else if (n < width && i + n == delta.size() && !final) {
            pending = delta.substr(i);
            delta.resize(i);
            break;
        } else {
            delta.replace(i, n, "\xef\xbf\xbd");
            i += 3;
        }
    }
}

}  // namespace

InferenceEngine::InferenceEngine(
    ModelWeights weights,
    Tokenizer tokenizer,
    std::unique_ptr<ComputeBackend> backend,
    const EngineConfig& cfg)
    : weights_(std::move(weights)),
      tokenizer_(std::move(tokenizer)),
      backend_(std::move(backend)),
      cfg_(cfg) {
    if (!backend_) {
        throw std::runtime_error("InferenceEngine requires a non-null ComputeBackend");
    }

    const auto& mcfg = weights_.config;
    if (!cfg_.max_batch_tokens || !cfg_.max_concurrent_seqs || cfg_.draft_tokens > 7)
        throw std::invalid_argument("Require positive batch limits and 0..7 draft tokens");
    const size_t bytes_per_kv_block = backend_->kv_page_bytes(mcfg);

    uint32_t num_blocks = cfg_.num_kv_blocks;
    if (num_blocks == 0) {
        size_t budget_bytes = cfg_.kv_cache_budget_mb * 1024ULL * 1024ULL;
        const BackendInfo bi = backend_->info();
        if (bi.recommended_working_set_bytes > 0) {
            size_t weights_bytes = weights_.total_weight_bytes();
            if (bi.recommended_working_set_bytes > weights_bytes + 512ULL * 1024 * 1024) {
                size_t max_safe = (bi.recommended_working_set_bytes - weights_bytes) / 2;
                budget_bytes = std::min(budget_bytes, max_safe);
            }
        }
        num_blocks = static_cast<uint32_t>(std::max<size_t>(64, budget_bytes / std::max<size_t>(1, bytes_per_kv_block)));
    }

    cfg_.num_kv_blocks = num_blocks;
    kv_manager_ = std::make_unique<PagedKVCacheManager>(num_blocks);
    cfg_.max_concurrent_seqs = std::min(cfg_.max_concurrent_seqs, cfg_.max_batch_tokens);
    const auto rows = std::max(cfg_.max_concurrent_seqs, cfg_.draft_tokens + 1);
    backend_->init(weights_, num_blocks, cfg_.max_batch_tokens, rows);
    if (!cfg_.prefix_file.empty() || !cfg_.prefix_snapshot.empty()) prepare_prefix();

    batch_token_ids_.reserve(cfg_.max_batch_tokens);
    batch_positions_.reserve(cfg_.max_batch_tokens);
    batch_kv_slots_.reserve(cfg_.max_batch_tokens);
    batch_seq_meta_.reserve(cfg_.max_concurrent_seqs);
    batch_logit_indices_.reserve(cfg_.max_concurrent_seqs);
    batch_sampling_.reserve(cfg_.max_concurrent_seqs);
    batch_output_ids_.reserve(cfg_.max_concurrent_seqs);
    logits_scratch_.resize(mcfg.vocab_size);
    recent_window_start_ms_ = now_ms();
}

InferenceEngine::~InferenceEngine() {
    stop();
}

void InferenceEngine::start() {
    bool expected = false;
    if (!running_.compare_exchange_strong(expected, true)) return;
    worker_thread_ = std::thread([this]() { scheduler_loop(); });
}

void InferenceEngine::stop() {
    bool expected = true;
    if (!running_.compare_exchange_strong(expected, false)) return;
    queue_cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    std::lock_guard<std::mutex> lk(queue_mu_);
    for (auto& s : running_seqs_) release_sequence(*s);
    running_seqs_.clear();
    waiting_queue_.clear();
    active_map_.clear();
}

uint64_t InferenceEngine::submit_request(
    std::vector<int32_t> prompt_tokens,
    const SamplingParams& sampling,
    TokenStreamCallback on_chunk) {
    if (prompt_tokens.empty()) {
        prompt_tokens.push_back(tokenizer_.bos_id() >= 0 ? tokenizer_.bos_id() : 1);
    }
    const uint32_t max_prompt =
        (weights_.config.max_seq_len > 16) ? (weights_.config.max_seq_len - 8) : weights_.config.max_seq_len;
    if (prompt_tokens.size() > max_prompt) {
        // Keep most recent tail fitting max_seq_len
        prompt_tokens.erase(prompt_tokens.begin(),
                            prompt_tokens.begin() + static_cast<ptrdiff_t>(prompt_tokens.size() - max_prompt));
    }

    auto seq = std::make_shared<SequenceState>();
    seq->id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    seq->prompt_tokens = std::move(prompt_tokens);
    seq->sampling = sampling;
    seq->callback = std::move(on_chunk);
    seq->enqueue_ms = now_ms();
    seq->rng_state = (sampling.seed != 0) ? sampling.seed : (now_us() ^ (seq->id * 0x9E3779B97F4A7C15ULL));

    total_requests_.fetch_add(1, std::memory_order_relaxed);
    total_prompt_tokens_.fetch_add(seq->prompt_tokens.size(), std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        active_map_[seq->id] = seq;
        waiting_queue_.push_back(seq);
    }
    queue_cv_.notify_one();
    return seq->id;
}

void InferenceEngine::cancel_request(uint64_t request_id) {
    std::lock_guard<std::mutex> lk(queue_mu_);
    auto it = active_map_.find(request_id);
    if (it != active_map_.end()) {
        it->second->cancelled.store(true, std::memory_order_relaxed);
    }
}

GenerationResult InferenceEngine::generate(
    const std::string& prompt,
    const SamplingParams& sampling,
    TokenStreamCallback on_stream) {
    std::vector<int32_t> prompt_ids = tokenizer_.encode(prompt, false);
    return generate_from_tokens(std::move(prompt_ids), sampling, std::move(on_stream));
}

GenerationResult InferenceEngine::generate_from_tokens(
    std::vector<int32_t> prompt_tokens,
    const SamplingParams& sampling,
    TokenStreamCallback on_stream) {
    const bool auto_started = !running_.load(std::memory_order_acquire);
    if (auto_started) start();

    const double t0 = now_ms();
    std::promise<GenerationResult> prom;
    auto fut = prom.get_future();

    GenerationResult acc;
    acc.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    bool promise_set = false;

    submit_request(
        std::move(prompt_tokens),
        sampling,
        [&](const StreamChunk& ch) -> bool {
            bool keep_going = true;
            if (on_stream) {
                keep_going = on_stream(ch);
            }
            if (ch.token_id >= 0) acc.token_ids.push_back(ch.token_id);
            acc.text += ch.text_delta;
            if ((ch.finished || !keep_going) && !promise_set) {
                acc.finish_reason = ch.finished ? ch.finish_reason : "cancelled";
                acc.completion_tokens = ch.completion_tokens;
                acc.cached_prefix_tokens = ch.cached_prefix_tokens;
                acc.ttft_ms = ch.ttft_ms;
                acc.total_ms = now_ms() - t0;
                promise_set = true;
                prom.set_value(std::move(acc));
            }
            return keep_going;
        });

    return fut.get();
}

void InferenceEngine::release_sequence(SequenceState& seq) {
    if (!seq.block_table.empty()) {
        kv_manager_->release_blocks(seq.block_table);
        seq.block_table.clear();
    }
}

void InferenceEngine::scheduler_loop() {
    while (running_.load(std::memory_order_acquire)) {
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            if (running_seqs_.empty() && waiting_queue_.empty()) {
                queue_cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return !running_.load(std::memory_order_acquire) || !waiting_queue_.empty() ||
                           !running_seqs_.empty();
                });
            }
            if (!running_.load(std::memory_order_acquire)) break;
        }
        step_once();
    }
}

bool InferenceEngine::step_once() {
    uint32_t budget = cfg_.max_batch_tokens;
    std::vector<std::shared_ptr<SequenceState>> oversized;
    // 1. Prune cancelled sequences & admit new waiting sequences up to token/KV budget
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        for (size_t i = 0; i < running_seqs_.size();) {
            auto& s = running_seqs_[i];
            if (s->cancelled.load(std::memory_order_relaxed) || s->finished) {
                release_sequence(*s);
                active_map_.erase(s->id);
                running_seqs_.erase(running_seqs_.begin() + static_cast<ptrdiff_t>(i));
            } else {
                ++i;
            }
        }

        // Give every decoder a slot before spending the rest on long prompts.
        auto decoding = [](const auto& s) { return s->num_computed_tokens >= s->prompt_tokens.size(); };
        auto first_prompt = std::find_if_not(running_seqs_.begin(), running_seqs_.end(), decoding);
        if (first_prompt != running_seqs_.end())
            first_prompt = std::stable_partition(first_prompt, running_seqs_.end(), decoding);
        uint32_t reserved_tokens = uint32_t(first_prompt - running_seqs_.begin());
        if (reserved_tokens && cfg_.mixed_prefill &&
            (first_prompt != running_seqs_.end() || !waiting_queue_.empty()))
            budget = reserved_tokens + std::min(cfg_.mixed_prefill, budget - reserved_tokens);
        for (auto it = first_prompt; it != running_seqs_.end(); ++it)
            reserved_tokens += std::min(budget - reserved_tokens,
                uint32_t((*it)->prompt_tokens.size()) - (*it)->num_computed_tokens);

        while (running_seqs_.size() < cfg_.max_concurrent_seqs &&
               !waiting_queue_.empty() &&
               reserved_tokens < budget) {
            auto cand = waiting_queue_.front();
            if (cand->cancelled.load(std::memory_order_relaxed)) {
                active_map_.erase(cand->id);
                waiting_queue_.pop_front();
                continue;
            }

            // No amount of eviction can make this prompt fit. Don't let it
            // permanently block the queue, even with a fully cached prefix.
            if (cand->prompt_tokens.size() > kv_token_capacity()) {
                oversized.push_back(cand);
                active_map_.erase(cand->id);
                waiting_queue_.pop_front();
                continue;
            }
            PagedKVCacheManager::PrefixMatchResult pmatch;
            if (cfg_.enable_prefix_cache) {
                pmatch = kv_manager_->match_and_pin_prefix(cand->prompt_tokens);
            }

            uint32_t rem_prompt = static_cast<uint32_t>(cand->prompt_tokens.size()) - pmatch.matched_tokens;
            uint32_t chunk = std::min(rem_prompt, budget - reserved_tokens);
            uint32_t needed_len = pmatch.matched_tokens + chunk;
            uint32_t total_blocks_needed = (needed_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
            uint32_t extra_blocks = total_blocks_needed - static_cast<uint32_t>(pmatch.matched_blocks.size());

            // Keep 1 block headroom per already-running sequence so active decodes don't starve
            uint32_t headroom = static_cast<uint32_t>(running_seqs_.size());
            if (kv_manager_->available_blocks() < extra_blocks + headroom) {
                if (!pmatch.matched_blocks.empty()) {
                    kv_manager_->release_blocks(pmatch.matched_blocks);
                }
                break;
            }

            std::vector<int32_t> new_blocks;
            if (!kv_manager_->allocate_blocks(extra_blocks, new_blocks)) {
                if (!pmatch.matched_blocks.empty()) {
                    kv_manager_->release_blocks(pmatch.matched_blocks);
                }
                break;
            }

            cand->block_table = std::move(pmatch.matched_blocks);
            cand->block_table.insert(cand->block_table.end(), new_blocks.begin(), new_blocks.end());
            cand->num_computed_tokens = pmatch.matched_tokens;
            cand->cached_prefix_tokens = pmatch.matched_tokens;
            cand->last_full_block_hash = pmatch.block_hashes.empty() ? 0 : pmatch.block_hashes.back();

            waiting_queue_.pop_front();
            running_seqs_.push_back(cand);
            reserved_tokens += chunk;
        }
    }
    // Callbacks can enqueue more work and must run outside queue_mu_.
    for (const auto& seq : oversized) emit_token(*seq, -1, now_ms());
    if (running_seqs_.empty()) return !oversized.empty();

    // 2. Construct Ragged Iteration Batch (Decode priority first, then Chunked Prefills!)
    batch_token_ids_.clear();
    batch_positions_.clear();
    batch_kv_slots_.clear();
    batch_seq_meta_.clear();
    batch_block_tables_.clear();
    batch_logit_indices_.clear();

    struct EmittingSeq {
        SequenceState* seq = nullptr;
        uint32_t logit_row = 0;
    };
    std::vector<EmittingSeq> emitting;
    emitting.reserve(running_seqs_.size());

    batch_sampling_.clear();
    const uint32_t vocab = weights_.config.vocab_size;
    const uint32_t max_k = std::min(backend_->max_device_top_k(), vocab);
    bool greedy_only = true, need_ids = false;
    uint32_t remaining_budget = budget;
    uint32_t proposals = 0;
    bool possible_match = false;

    auto get_seq_token_at = [](const SequenceState& s, uint32_t pos) -> int32_t {
        if (pos < s.prompt_tokens.size()) return s.prompt_tokens[pos];
        return s.generated_tokens[pos - s.prompt_tokens.size()];
    };

    for (size_t i = 0; i < running_seqs_.size(); ++i) {
        auto& seq = *running_seqs_[i];
        if (remaining_budget == 0) break;

        const bool is_prefill = (seq.num_computed_tokens < seq.prompt_tokens.size());
        uint32_t q_len = is_prefill
                             ? std::min(static_cast<uint32_t>(seq.prompt_tokens.size()) - seq.num_computed_tokens,
                                        remaining_budget)
                             : 1u;
        if (q_len == 0) continue;

        // Verify a continuation of the longest recent matching suffix. Keep
        // speculative slots inside the current private page, short of sealing it.
        uint32_t source = 0;
        const auto pos = seq.num_computed_tokens;
        const auto& sampling = seq.sampling;
        if (!is_prefill && cfg_.draft_tokens && running_seqs_.size() == 1 &&
            sampling.temperature <= 1e-5f && std::fabs(sampling.repetition_penalty - 1) <= 1e-5f) {
            uint32_t limit = std::min({remaining_budget, cfg_.draft_tokens + 1,
                uint32_t(KV_BLOCK_SIZE - 1 - pos % KV_BLOCK_SIZE),
                sampling.max_tokens - uint32_t(seq.generated_tokens.size()),
                weights_.config.max_seq_len - pos - 1});
            // Only copy from the input. Reusing this answer's own phrases
            // can send greedy decoding down a different, repetitive path.
            const uint32_t prompt_size = uint32_t(seq.prompt_tokens.size());
            // Short stock phrases are weak evidence of copying. Use a full
            // 12-token match, and suspend feedback one step before a possible hit.
            constexpr uint32_t match = 12;
            for (uint32_t end = prompt_size - 1;
                 end >= match - 1 && prompt_size - end <= 4096 && limit > 1; --end) {
                uint32_t len = 0;
                while (len < match && len < end &&
                       seq.prompt_tokens[end - 1 - len] == get_seq_token_at(seq, pos - len)) ++len;
                possible_match |= len >= match - 1;
                if (len != match) continue;
                source = end;
                proposals = std::min(limit - 1, prompt_size - end);
                break;
            }
            q_len += proposals;
            draft_proposed_.fetch_add(proposals, std::memory_order_relaxed);
        }

        uint32_t target_kv_len = seq.num_computed_tokens + q_len;
        uint32_t needed_blocks = (target_kv_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        if (needed_blocks > seq.block_table.size()) {
            uint32_t add_b = needed_blocks - static_cast<uint32_t>(seq.block_table.size());
            if (!kv_manager_->allocate_blocks(add_b, seq.block_table)) {
                // Flush any buffered text even if the pool fills before EOS.
                emit_token(seq, -1, now_ms());
                continue;
            }
        }

        const int32_t q_start = static_cast<int32_t>(batch_token_ids_.size());
        const int32_t bt_offset = static_cast<int32_t>(batch_block_tables_.size());
        batch_block_tables_.insert(batch_block_tables_.end(),
                                   seq.block_table.begin(), seq.block_table.end());

        for (uint32_t t = 0; t < q_len; ++t) {
            uint32_t pos = seq.num_computed_tokens + t;
            int32_t tok = get_seq_token_at(seq, is_prefill || !t ? pos : source + t - 1);
            int32_t phys_block = seq.block_table[pos / KV_BLOCK_SIZE];
            int32_t kv_slot = phys_block * KV_BLOCK_SIZE + static_cast<int32_t>(pos % KV_BLOCK_SIZE);

            batch_token_ids_.push_back(tok);
            batch_positions_.push_back(static_cast<int32_t>(pos));
            batch_kv_slots_.push_back(kv_slot);
        }

        const uint32_t prev_full_blocks = seq.num_computed_tokens / KV_BLOCK_SIZE;
        seq.num_computed_tokens += q_len - proposals;
        const uint32_t new_full_blocks = seq.num_computed_tokens / KV_BLOCK_SIZE;
        remaining_budget -= q_len;

        // Register any newly completed full 16-token blocks in the Prefix Cache!
        if (cfg_.enable_prefix_cache && new_full_blocks > prev_full_blocks) {
            int32_t blk_tokens[KV_BLOCK_SIZE];
            for (uint32_t b = prev_full_blocks; b < new_full_blocks; ++b) {
                // Only register prompt blocks or generated blocks whose token IDs are already known
                uint32_t base_pos = b * KV_BLOCK_SIZE;
                uint32_t total_known = static_cast<uint32_t>(seq.prompt_tokens.size() + seq.generated_tokens.size());
                if (base_pos + KV_BLOCK_SIZE <= total_known) {
                    for (int j = 0; j < KV_BLOCK_SIZE; ++j) {
                        blk_tokens[j] = get_seq_token_at(seq, base_pos + static_cast<uint32_t>(j));
                    }
                    seq.last_full_block_hash =
                        kv_manager_->register_full_block(seq.block_table[b], seq.last_full_block_hash, blk_tokens);
                }
            }
        }

        SequenceAttnMeta meta;
        meta.q_start = q_start;
        meta.q_len = static_cast<int32_t>(q_len);
        meta.kv_len = static_cast<int32_t>(target_kv_len);
        meta.block_table_offset = bt_offset;
        batch_seq_meta_.push_back(meta);

        // Emit logits ONLY if prompt prefill is complete (or already decoding)!
        if (seq.num_computed_tokens >= seq.prompt_tokens.size()) {
            uint32_t logit_row = static_cast<uint32_t>(batch_logit_indices_.size());
            for (uint32_t j = 0; j <= proposals; ++j)
                batch_logit_indices_.push_back(q_start + int32_t(q_len - 1 - proposals + j));
            emitting.push_back({&seq, logit_row});

            const auto& sp = seq.sampling;
            RowSampling row;
            if (std::fabs(sp.repetition_penalty - 1.0f) <= 1e-5f) {
                if (sp.temperature <= 1e-5f) {
                    row.k = 1;
                } else if (max_k) {
                    const bool full = (sp.top_k <= 0 || uint32_t(sp.top_k) >= vocab) &&
                                      sp.top_p >= 0.9999f && sp.min_p <= 0;
                    if (full || (sp.top_k > 0 && uint32_t(sp.top_k) <= max_k)) {
                        row = {full ? RowSampling::full_distribution : uint32_t(sp.top_k),
                               1.0f / sp.temperature, sp.top_p, sp.min_p, next_uniform01(seq.rng_state)};
                    }
                }
            }
            batch_sampling_.push_back(row);
            greedy_only &= row.k == 1;
            need_ids |= row.k != 0;
        }
    }

    if (batch_token_ids_.empty()) return false;

    // 3. Execute Unified Ragged Forward Pass on Backend (Metal 3 GPU or ARM NEON)
    const double step_t0 = now_ms();
    batch_output_ids_.resize(batch_logit_indices_.size());

    RaggedBatchInput inp;
    inp.token_ids = batch_token_ids_.data();
    inp.positions = batch_positions_.data();
    inp.kv_slots = batch_kv_slots_.data();
    inp.total_tokens = static_cast<uint32_t>(batch_token_ids_.size());
    inp.seq_meta = batch_seq_meta_.data();
    inp.num_seqs = static_cast<uint32_t>(batch_seq_meta_.size());
    inp.block_tables = batch_block_tables_.data();
    inp.total_block_table_entries = static_cast<uint32_t>(batch_block_tables_.size());
    inp.logit_token_indices = batch_logit_indices_.data();
    inp.num_logit_tokens = static_cast<uint32_t>(batch_logit_indices_.size());
    inp.greedy_only = greedy_only;

    if (!greedy_only && need_ids) inp.sampling = batch_sampling_.data();
    if (greedy_only && emitting.size() == 1 && inp.total_tokens == 1) {
        const auto& seq = *emitting.front().seq;
        inp.stream_id = seq.id;
        inp.more_decode_steps = !possible_match && seq.generated_tokens.size() + 1 < seq.sampling.max_tokens &&
                                seq.num_computed_tokens + 1 < weights_.config.max_seq_len;
    }
    backend_->forward(inp, need_ids ? batch_output_ids_.data() : nullptr);
    const double step_t1 = now_ms();

    // 4. Sample Tokens & Stream SSE Chunks
    uint32_t emitted_count = 0;
    for (const auto& em : emitting) {
        SequenceState& seq = *em.seq;
        const int32_t next_tok = batch_sampling_[em.logit_row].k != 0
                                     ? batch_output_ids_[em.logit_row]
                                     : sample_token(seq, em.logit_row);

        emit_token(seq, next_tok, step_t1);
        ++emitted_count;
        for (uint32_t j = 1; j <= proposals && !seq.finished && !seq.cancelled.load(); ++j) {
            if (seq.generated_tokens.back() != batch_token_ids_[j]) break;
            ++seq.num_computed_tokens;
            draft_accepted_.fetch_add(1, std::memory_order_relaxed);
            emit_token(seq, batch_output_ids_[j], step_t1);
            ++emitted_count;
        }
    }
    if (emitted_count > 0) {
        total_generated_tokens_.fetch_add(emitted_count, std::memory_order_relaxed);
        engine_active_decode_ms_ += (step_t1 - step_t0);
        recent_window_tokens_ += emitted_count;
        const double window_elapsed = step_t1 - recent_window_start_ms_;
        if (window_elapsed >= 250.0) {
            recent_tok_per_s_.store(static_cast<double>(recent_window_tokens_) * 1000.0 / window_elapsed,
                                    std::memory_order_relaxed);
            recent_window_start_ms_ = step_t1;
            recent_window_tokens_ = 0;
        }
    }

    // Release sequences that finished during this iteration immediately to free KV blocks!
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        for (size_t i = 0; i < running_seqs_.size();) {
            auto& s = running_seqs_[i];
            if (s->finished || s->cancelled.load(std::memory_order_relaxed)) {
                release_sequence(*s);
                active_map_.erase(s->id);
                running_seqs_.erase(running_seqs_.begin() + static_cast<ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }

    return true;
}

void InferenceEngine::emit_token(SequenceState& seq, int32_t next_tok, double time_ms) {
    if (seq.first_token_ms == 0.0) {
        seq.first_token_ms = time_ms;
    }
    const double ttft = seq.first_token_ms - seq.enqueue_ms;

    const bool hit_eos = next_tok >= 0 && (!seq.sampling.ignore_eos) && tokenizer_.is_stop_token(next_tok);
    if (!hit_eos && next_tok >= 0) seq.generated_tokens.push_back(next_tok);
    const bool hit_len = next_tok < 0 || (seq.generated_tokens.size() >= seq.sampling.max_tokens) ||
                         (seq.num_computed_tokens + 1 >= weights_.config.max_seq_len);
    StreamChunk ch;
    ch.token_id = hit_eos ? -1 : next_tok;
    if (ch.token_id >= 0) ch.text_delta = tokenizer_.decode_token(next_tok);
    bool hit_stop_str = false;
    if (!seq.sampling.stop_strings.empty()) {
        // Retain only suffixes which could still become a stop string. A
        // match may begin inside a token or span multiple streaming events.
        std::string& pending = seq.pending_stop;
        pending += ch.text_delta;
        size_t match = std::string::npos;
        size_t hold = 0;
        for (const auto& stop : seq.sampling.stop_strings) {
            if (stop.empty()) continue;
            match = std::min(match, pending.find(stop));
            if (hit_eos || hit_len) continue;
            for (size_t n = std::min(pending.size(), stop.size() - 1); n > hold; --n) {
                if (pending.compare(pending.size() - n, n, stop, 0, n) == 0) {
                    hold = n;
                    break;
                }
            }
        }
        hit_stop_str = match != std::string::npos;
        const auto send = hit_stop_str ? match : pending.size() - hold;
        ch.text_delta.assign(pending, 0, send);
        pending.erase(0, send);
    }
    complete_utf8(ch.text_delta, seq.pending_utf8, hit_eos || hit_len || hit_stop_str);
    ch.prompt_tokens = static_cast<uint32_t>(seq.prompt_tokens.size());
    ch.completion_tokens = static_cast<uint32_t>(seq.generated_tokens.size());
    ch.cached_prefix_tokens = seq.cached_prefix_tokens;
    ch.ttft_ms = ttft;

    if (hit_eos || hit_stop_str || hit_len) {
        ch.finished = true;
        ch.finish_reason = hit_eos || hit_stop_str ? "stop" : "length";
        seq.finished = true;
        completed_requests_.fetch_add(1, std::memory_order_relaxed);
    }

    if (seq.callback) {
        if (!seq.callback(ch)) {
            seq.cancelled.store(true, std::memory_order_relaxed);
        }
    }
}

int32_t InferenceEngine::sample_token(SequenceState& seq, uint32_t logit_row_idx) {
    const uint32_t V = weights_.config.vocab_size;
    backend_->read_logits_row_fp32(logit_row_idx, logits_scratch_.data());
    float* logits = logits_scratch_.data();

    // 1. Repetition penalty over prompt + generated tokens
    const float rep_pen = seq.sampling.repetition_penalty;
    if (std::fabs(rep_pen - 1.0f) > 1e-5f) {
        auto apply_pen = [&](int32_t tid) {
            if (tid >= 0 && static_cast<uint32_t>(tid) < V) {
                float v = logits[tid];
                logits[tid] = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
            }
        };
        // Deduplicate via lightweight scan over recent 256 tokens
        const size_t gen_n = seq.generated_tokens.size();
        const size_t start_g = (gen_n > 256) ? (gen_n - 256) : 0;
        std::vector<int32_t> seen;
        seen.reserve(256);
        for (size_t i = start_g; i < gen_n; ++i) seen.push_back(seq.generated_tokens[i]);
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        for (int32_t tid : seen) apply_pen(tid);
    }

    // 2. Greedy fallback if temperature <= 0
    if (seq.sampling.temperature <= 1e-5f) {
        return static_cast<int32_t>(std::max_element(logits, logits + V) - logits);
    }

    const float inv_temp = 1.0f / seq.sampling.temperature;

    // Top-p needs the mass of every candidate allowed by the caller.
    const int32_t requested = seq.sampling.top_k;
    const uint32_t k = requested > 0 ? std::min(uint32_t(requested), V) : V;

    struct Cand {
        float logit;
        int32_t id;
    };

    if (k == V && seq.sampling.top_p >= 0.9999f && seq.sampling.min_p <= 0.0f) {
        // Direct Gumbel-max / categorical pass without sorting 152K items!
        float max_l = logits[0];
        for (uint32_t i = 1; i < V; ++i) max_l = std::max(max_l, logits[i]);
        float sum = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            logits[i] = std::exp((logits[i] - max_l) * inv_temp);
            sum += logits[i];
        }
        float r = next_uniform01(seq.rng_state) * sum;
        float cdf = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            cdf += logits[i];
            if (r <= cdf) return static_cast<int32_t>(i);
        }
        return static_cast<int32_t>(V - 1);
    }

    std::vector<Cand> cands(V);
    for (uint32_t i = 0; i < V; ++i) {
        cands[i] = {logits[i], static_cast<int32_t>(i)};
    }
    auto cmp = [](const Cand& a, const Cand& b) { return a.logit == b.logit ? a.id < b.id : a.logit > b.logit; };
    if (k < V) {
        std::nth_element(cands.begin(), cands.begin() + k, cands.end(), cmp);
        cands.resize(static_cast<size_t>(k));
    }
    const auto& sampling = seq.sampling;
    const bool nucleus = sampling.top_p < 0.9999f;
    const float peak = std::min_element(cands.begin(), cands.end(), cmp)->logit;
    double total = 0;
    for (auto& c : cands) {
        c.logit = std::exp((c.logit - peak) * inv_temp);
        total += c.logit;
    }
    const double threshold = sampling.top_p * total;

    // Discard a lower half only when the upper half alone already covers
    // the requested mass. Peaked distributions rarely need a full sort.
    while (nucleus && cands.size() > 1024) {
        auto mid = cands.begin() + cands.size()/2;
        std::nth_element(cands.begin(), mid, cands.end(), cmp);
        double mass = 0;
        for (auto it = cands.begin(); it != mid; ++it) mass += it->logit;
        if (mass < threshold) break;
        cands.erase(mid, cands.end());
    }
    std::sort(cands.begin(), cands.end(), cmp);
    double kept_sum = 0;
    size_t keep_n = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i > 0 && cands[i].logit < sampling.min_p) break;
        kept_sum += cands[i].logit;
        keep_n = i + 1;
        if (nucleus && kept_sum >= threshold) break;
    }

    const double r = next_uniform01(seq.rng_state) * kept_sum;
    double cdf = 0;
    for (size_t i = 0; i < keep_n; ++i) {
        cdf += cands[i].logit;
        if (r <= cdf) return cands[i].id;
    }
    return cands[keep_n - 1].id;
}

EngineMetrics InferenceEngine::metrics() const {
    EngineMetrics m;
    const auto mem = get_process_memory();
    m.rss_mb = mem.rss_bytes / 1048576.0;
    m.peak_rss_mb = mem.peak_rss_bytes / 1048576.0;
    m.total_requests = total_requests_.load(std::memory_order_relaxed);
    m.completed_requests = completed_requests_.load(std::memory_order_relaxed);
    m.total_prompt_tokens = total_prompt_tokens_.load(std::memory_order_relaxed);
    m.total_generated_tokens = total_generated_tokens_.load(std::memory_order_relaxed);
    m.draft_proposed = draft_proposed_.load();
    m.draft_accepted = draft_accepted_.load();
    m.prefix_cached_tokens = kv_manager_->prefix_hit_tokens();
    m.kv_cache_mb = backend_->kv_cache_bytes() / 1048576.0;
    m.kv_total_blocks = kv_manager_->total_blocks();
    m.kv_used_blocks = kv_manager_->active_pinned_blocks();

    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        m.active_requests = running_seqs_.size();
        m.queued_requests = waiting_queue_.size();
        m.avg_decode_tok_per_s =
            (engine_active_decode_ms_ > 0.0)
                ? (static_cast<double>(m.total_generated_tokens) * 1000.0 / engine_active_decode_ms_)
                : 0.0;
    }
    m.recent_tok_per_s = recent_tok_per_s_.load(std::memory_order_relaxed);
    if (m.recent_tok_per_s == 0.0) m.recent_tok_per_s = m.avg_decode_tok_per_s;

    const BackendInfo bi = backend_->info();
    m.backend_name = bi.name;
    m.device_name = bi.device_name;
    return m;
}

}  // namespace carbon
