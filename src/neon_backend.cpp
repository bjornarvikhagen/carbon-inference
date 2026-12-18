#include <condition_variable>
#include <thread>

#include "backend.h"
#include <numeric>

namespace carbon {

namespace {

// Lightweight persistent thread pool for parallel ARM NEON matrix projections
class SimpleThreadPool {
public:
    explicit SimpleThreadPool(int nthreads) {
        nthreads = std::max(1, nthreads);
        if (nthreads <= 1) return;
        for (int i = 0; i < nthreads - 1; ++i) {
            workers_.emplace_back([this]() { loop(); });
        }
    }
    ~SimpleThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    template <typename Fn>
    void parallel_for(uint32_t count, const Fn& fn) {
        const uint32_t num_workers = static_cast<uint32_t>(workers_.size()) + 1u;
        if (num_workers == 1u || count <= 1u) {
            for (uint32_t i = 0; i < count; ++i) fn(i);
            return;
        }
        std::atomic<uint32_t> next_idx{0};
        auto task_fn = [&]() {
            while (true) {
                uint32_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                fn(idx);
            }
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            current_task_ = task_fn;
            pending_ = static_cast<int>(workers_.size());
            ++gen_;
        }
        cv_.notify_all();
        task_fn();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() { return pending_ == 0; });
    }

private:
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::function<void()> current_task_;
    uint64_t gen_ = 0;
    int pending_ = 0;
    bool stop_ = false;

    void loop() {
        uint64_t my_gen = 0;
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                task = current_task_;
            }
            if (task) task();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--pending_ == 0) done_cv_.notify_one();
            }
        }
    }
};

// ARM NEON accelerated dot product of FP32 vector x[K] with Q4_G32 row
inline float dot_q4_row(const float* x, const uint8_t* q_row, const uint16_t* s_row, uint32_t K) {
    const uint32_t groups = K >> 5;
    float total = 0.0f;
#if defined(__ARM_NEON)
    float32x4_t acc_v = vdupq_n_f32(0.0f);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int16x8_t zp8 = vdupq_n_s16(8);

    for (uint32_t g = 0; g < groups; ++g) {
        const float d = fp16_to_fp32(s_row[g]);
        const float32x4_t vd = vdupq_n_f32(d);
        const uint8x16_t qs = vld1q_u8(q_row + g * 16);
        const uint8x16_t lo_u8 = vandq_u8(qs, mask_lo);
        const uint8x16_t hi_u8 = vshrq_n_u8(qs, 4);

        const int16x8_t lo0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo_u8))), zp8);
        const int16x8_t lo1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo_u8))), zp8);
        const int16x8_t hi0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi_u8))), zp8);
        const int16x8_t hi1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi_u8))), zp8);

        const float* xg = x + g * 32;
        float32x4_t sum_g = vdupq_n_f32(0.0f);
        sum_g = vfmaq_f32(sum_g, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vld1q_f32(xg + 0));
        sum_g = vfmaq_f32(sum_g, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xg + 4));
        sum_g = vfmaq_f32(sum_g, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vld1q_f32(xg + 8));
        sum_g = vfmaq_f32(sum_g, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xg + 12));

        sum_g = vfmaq_f32(sum_g, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vld1q_f32(xg + 16));
        sum_g = vfmaq_f32(sum_g, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xg + 20));
        sum_g = vfmaq_f32(sum_g, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vld1q_f32(xg + 24));
        sum_g = vfmaq_f32(sum_g, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xg + 28));

        acc_v = vfmaq_f32(acc_v, sum_g, vd);
    }
    total = vaddvq_f32(acc_v);
#else
    for (uint32_t g = 0; g < groups; ++g) {
        const float d = fp16_to_fp32(s_row[g]);
        const uint8_t* qs = q_row + g * 16;
        const float* xg = x + g * 32;
        float s = 0.0f;
        for (int j = 0; j < 16; ++j) {
            s += float((qs[j] & 0x0F) - 8) * xg[j];
            s += float((qs[j] >> 4) - 8) * xg[j + 16];
        }
        total += s * d;
    }
#endif
    return total;
}

inline float dot_fp16_row(const float* x, const uint16_t* w_row, uint32_t K) {
    uint32_t i = 0;
    float sum = 0.0f;
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= K; i += 8) {
        float16x8_t wh = vld1q_f16(reinterpret_cast<const __fp16*>(w_row + i));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(wh)), vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(wh)), vld1q_f32(x + i + 4));
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < K; ++i) {
        sum += fp16_to_fp32(w_row[i]) * x[i];
    }
    return sum;
}

}  // namespace

class NeonBackend final : public ComputeBackend {
public:
    explicit NeonBackend(int num_threads) : num_threads_(std::max(1, num_threads)), pool_(num_threads) {}

    BackendInfo info() const override {
        BackendInfo bi;
        bi.name = "neon";
        bi.device_name = "Apple ARM64 NEON (" + std::to_string(num_threads_) + " threads)";
        bi.recommended_working_set_bytes = 8ULL * 1024 * 1024 * 1024;
        bi.is_gpu = false;
        return bi;
    }

    void init(
        const ModelWeights& weights,
        uint32_t num_kv_blocks,
        uint32_t max_batch_tokens,
        uint32_t max_seqs) override {
        weights_ = &weights;
        cfg_ = weights.config;
        num_kv_blocks_ = num_kv_blocks;
        max_batch_tokens_ = max_batch_tokens;
        max_seqs_ = max_seqs;

        const size_t kv_elems_per_layer =
            static_cast<size_t>(num_kv_blocks) * KV_BLOCK_SIZE * cfg_.kv_dim();
        k_cache_.resize(cfg_.num_layers);
        v_cache_.resize(cfg_.num_layers);
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            k_cache_[l].assign(kv_elems_per_layer, 0);
            v_cache_[l].assign(kv_elems_per_layer, 0);
        }

        act_x_.resize(static_cast<size_t>(max_batch_tokens) * cfg_.hidden_dim);
        act_norm_.resize(static_cast<size_t>(max_batch_tokens) * cfg_.hidden_dim);
        act_qkv_.resize(static_cast<size_t>(max_batch_tokens) * cfg_.qkv_dim());
        act_q_.resize(static_cast<size_t>(max_batch_tokens) * cfg_.q_dim());
        act_attn_out_.resize(static_cast<size_t>(max_batch_tokens) * cfg_.q_dim());
        act_ffn_.resize(static_cast<size_t>(max_batch_tokens) * cfg_.intermediate_dim);
        act_final_norm_.resize(static_cast<size_t>(max_seqs) * cfg_.hidden_dim);
        logits_fp32_.resize(static_cast<size_t>(max_seqs) * cfg_.vocab_size);
    }

    void forward(const RaggedBatchInput& input, int32_t* out_greedy_ids) override {
        const uint32_t M = input.total_tokens;
        if (M == 0) return;
        if (M > max_batch_tokens_ || input.num_logit_tokens > max_seqs_ || input.num_seqs > max_seqs_)
            throw std::runtime_error("NEON batch exceeds initialized capacity");

        const uint32_t H = cfg_.hidden_dim;
        const uint32_t QDim = cfg_.q_dim();
        const uint32_t KVDim = cfg_.kv_dim();
        const uint32_t InterDim = cfg_.intermediate_dim;
        const float* inv_freq = weights_->rope_inv_freq.as<float>();

        // 1. Embedding lookup
        const auto& emb = weights_->tok_embeddings;
        for (uint32_t m = 0; m < M; ++m) {
            int32_t tok = input.token_ids[m];
            float* dst = act_x_.data() + static_cast<size_t>(m) * H;
            if (uses_unpacked_row(emb.dtype)) {
                unpack_weight_row(emb, tok, dst);
            } else if (emb.dtype == WeightDType::FP16) {
                const uint16_t* src = emb.data.as<uint16_t>() + static_cast<size_t>(tok) * H;
                for (uint32_t i = 0; i < H; ++i) dst[i] = fp16_to_fp32(src[i]);
            } else {
                const uint8_t* q_row = emb.data.as<uint8_t>() + static_cast<size_t>(tok) * (H / 2);
                const uint16_t* s_row = emb.scales.as<uint16_t>() + static_cast<size_t>(tok) * (H / 32);
                for (uint32_t g = 0; g < H / 32; ++g) {
                    dequantize_block_q4_32(q_row + g * 16, s_row[g], dst + g * 32);
                }
            }
            // Match Metal FP16 activation quantization boundary
            for (uint32_t i = 0; i < H; ++i) dst[i] = fp16_to_fp32(fp32_to_fp16(dst[i]));
        }

        // 2. Layers
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            const auto& lw = weights_->layers[l];

            rmsnorm_batch(act_x_.data(), lw.attn_norm.as<float>(), act_norm_.data(), M, H, cfg_.rms_norm_eps);
            const float* bias = cfg_.has_qkv_bias ? lw.b_qkv.as<float>() : nullptr;
            uint32_t stride = lw.w_qkv.rows;
            linear_batch(act_norm_.data(), lw.w_qkv, bias, nullptr, act_qkv_.data(), M, stride, H);
            float* separate_v = act_qkv_.data() + size_t(M)*stride;
            if (lw.w_v.rows)
                linear_batch(act_norm_.data(), lw.w_v, bias ? bias+stride : nullptr,
                             nullptr, separate_v, M, KVDim, H);

            // RoPE + optional QK-Norm + Paged KV Scatter
            const float* q_nw = cfg_.has_qk_norm ? lw.q_norm.as<float>() : nullptr;
            const float* k_nw = cfg_.has_qk_norm ? lw.k_norm.as<float>() : nullptr;
            for (uint32_t m = 0; m < M; ++m) {
                const float* qkv_m = act_qkv_.data() + static_cast<size_t>(m) * stride;
                float* q_m = act_q_.data() + static_cast<size_t>(m) * QDim;
                const int32_t slot = input.kv_slots[m];
                const float pos = static_cast<float>(input.positions[m]);

                uint16_t* kc_slot = k_cache_[l].data() + static_cast<size_t>(slot) * KVDim;
                uint16_t* vc_slot = v_cache_[l].data() + static_cast<size_t>(slot) * KVDim;

                // Scatter V
                const float* v_src = lw.w_v.rows ? separate_v + size_t(m)*KVDim : qkv_m + QDim + KVDim;
                for (uint32_t i = 0; i < KVDim; ++i) {
                    vc_slot[i] = fp32_to_fp16(v_src[i]);
                }

                // Q heads
                for (uint32_t h = 0; h < cfg_.num_q_heads; ++h) {
                    apply_qk_rope_head(qkv_m + h * cfg_.head_dim, q_nw, inv_freq, pos,
                                       q_m + h * cfg_.head_dim, nullptr);
                }
                // K heads -> paged FP16 cache
                for (uint32_t kh = 0; kh < cfg_.num_kv_heads; ++kh) {
                    apply_qk_rope_head(qkv_m + QDim + kh * cfg_.head_dim, k_nw, inv_freq, pos,
                                       nullptr, kc_slot + kh * cfg_.head_dim);
                }
            }

            // Paged GQA Causal Attention
            const float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
            const uint32_t gqa_ratio = cfg_.gqa_ratio();
            for (uint32_t s = 0; s < input.num_seqs; ++s) {
                const auto& meta = input.seq_meta[s];
                const int32_t* seq_blocks = input.block_tables + meta.block_table_offset;

                for (int32_t ql = 0; ql < meta.q_len; ++ql) {
                    const uint32_t q_tok = static_cast<uint32_t>(meta.q_start + ql);
                    const uint32_t causal_len = static_cast<uint32_t>(meta.kv_len - meta.q_len + ql + 1);

                    pool_.parallel_for(cfg_.num_q_heads, [&](uint32_t qh) {
                        const uint32_t kvh = qh / gqa_ratio;
                        const float* q_vec = act_q_.data() + static_cast<size_t>(q_tok) * QDim + qh * cfg_.head_dim;
                        float* out_vec = act_attn_out_.data() + static_cast<size_t>(q_tok) * QDim + qh * cfg_.head_dim;

                        float m_i = -INFINITY;
                        float l_i = 0.0f;
                        float acc[256]{};

                        for (uint32_t t = 0; t < causal_len; ++t) {
                            const int32_t pb = seq_blocks[t >> 4];
                            const size_t pslot = static_cast<size_t>(pb * KV_BLOCK_SIZE + (t & 15u));
                            const uint16_t* k_ptr = k_cache_[l].data() + pslot * KVDim + kvh * cfg_.head_dim;
                            const uint16_t* v_ptr = v_cache_[l].data() + pslot * KVDim + kvh * cfg_.head_dim;

                            float score = dot_fp16_row(q_vec, k_ptr, cfg_.head_dim) * scale;
                            float m_new = std::max(m_i, score);
                            float alpha = (m_i == -INFINITY) ? 0.0f : std::exp(m_i - m_new);
                            float beta = std::exp(score - m_new);
                            l_i = l_i * alpha + beta;
                            m_i = m_new;

                            for (uint32_t d = 0; d < cfg_.head_dim; ++d) {
                                acc[d] = acc[d] * alpha + beta * fp16_to_fp32(v_ptr[d]);
                            }
                        }
                        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                        for (uint32_t d = 0; d < cfg_.head_dim; ++d) {
                            out_vec[d] = fp16_to_fp32(fp32_to_fp16(acc[d] * inv_l));
                        }
                    });
                }
            }

            // Wo + Residual
            linear_batch(act_attn_out_.data(), lw.w_o, nullptr, act_x_.data(), act_x_.data(), M, H, QDim);

            // FFN RMSNorm + Fused Gate+Up+SwiGLU + Wdown + Residual
            rmsnorm_batch(act_x_.data(), lw.ffn_norm.as<float>(), act_norm_.data(), M, H, cfg_.rms_norm_eps);
            fused_gate_up_swiglu_batch(act_norm_.data(), lw.w_gate_up, act_ffn_.data(), M, InterDim, H);
            linear_batch(act_ffn_.data(), lw.w_down, nullptr, act_x_.data(), act_x_.data(), M, H, InterDim);
        }

        // 3. Selective Gather + Final RMSNorm + LM Head
        if (input.num_logit_tokens > 0) {
            const uint32_t ML = input.num_logit_tokens;
            for (uint32_t m = 0; m < ML; ++m) {
                const float* src = act_x_.data() + static_cast<size_t>(input.logit_token_indices[m]) * H;
                rmsnorm_batch(src, weights_->final_norm.as<float>(),
                              act_final_norm_.data() + static_cast<size_t>(m) * H, 1, H, cfg_.rms_norm_eps);
            }
            const QuantMatrix& head_w = weights_->lm_head_tied ? weights_->tok_embeddings : weights_->lm_head;
            linear_batch(act_final_norm_.data(), head_w, nullptr, nullptr,
                         logits_fp32_.data(), ML, cfg_.vocab_size, H);

            if ((input.greedy_only || input.sampling) && out_greedy_ids != nullptr) {
                for (uint32_t m = 0; m < ML; ++m) {
                    if (input.sampling && !input.sampling[m].k) continue;
                    const float* row = logits_fp32_.data() + static_cast<size_t>(m) * cfg_.vocab_size;
                    float best_v = row[0];
                    int32_t best_id = 0;
                    for (uint32_t v = 1; v < cfg_.vocab_size; ++v) {
                        if (row[v] > best_v) {
                            best_v = row[v];
                            best_id = static_cast<int32_t>(v);
                        }
                    }
                    out_greedy_ids[m] = best_id;
                }
            }
        }
    }

    void read_logits_row_fp32(uint32_t logit_row_idx, float* dst_vocab) const override {
        std::memcpy(dst_vocab,
                    logits_fp32_.data() + static_cast<size_t>(logit_row_idx) * cfg_.vocab_size,
                    cfg_.vocab_size * sizeof(float));
    }

    size_t kv_cache_bytes() const override {
        return static_cast<size_t>(cfg_.num_layers) * 2 * num_kv_blocks_ * KV_BLOCK_SIZE *
               cfg_.kv_dim() * sizeof(uint16_t);
    }

private:
    int num_threads_ = 1;
    SimpleThreadPool pool_;
    const ModelWeights* weights_ = nullptr;
    ModelConfig cfg_;
    uint32_t num_kv_blocks_ = 0;
    uint32_t max_batch_tokens_ = 0;
    uint32_t max_seqs_ = 0;

    std::vector<std::vector<uint16_t>> k_cache_;
    std::vector<std::vector<uint16_t>> v_cache_;

    std::vector<float> act_x_;
    std::vector<float> act_norm_;
    std::vector<float> act_qkv_;
    std::vector<float> act_q_;
    std::vector<float> act_attn_out_;
    std::vector<float> act_ffn_;
    std::vector<float> act_final_norm_;
    std::vector<float> logits_fp32_;

    void rmsnorm_batch(const float* x, const float* w, float* out, uint32_t M, uint32_t dim, float eps) {
        for (uint32_t m = 0; m < M; ++m) {
            const float* xr = x + static_cast<size_t>(m) * dim;
            float* orow = out + static_cast<size_t>(m) * dim;
            float ss = 0.0f;
            for (uint32_t i = 0; i < dim; ++i) ss += xr[i] * xr[i];
            float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
            for (uint32_t i = 0; i < dim; ++i) {
                orow[i] = fp16_to_fp32(fp32_to_fp16(xr[i] * inv * w[i]));
            }
        }
    }

    void apply_qk_rope_head(
        const float* src,
        const float* norm_w,
        const float* inv_freq,
        float pos,
        float* dst_fp32,
        uint16_t* dst_fp16) {
        const uint32_t D = cfg_.head_dim;
        float scale = 1.0f;
        if (norm_w) {
            float ss = 0.0f;
            for (uint32_t d = 0; d < D; ++d) ss += src[d] * src[d];
            scale = 1.0f / std::sqrt(ss / static_cast<float>(D) + cfg_.rms_norm_eps);
        }
        const uint32_t half_d = D / 2;
        for (uint32_t i = 0; i < half_d; ++i) {
            uint32_t idx0 = cfg_.rope_is_neox ? i : (2 * i);
            uint32_t idx1 = cfg_.rope_is_neox ? (i + half_d) : (2 * i + 1);
            float v0 = src[idx0];
            float v1 = src[idx1];
            if (norm_w) {
                v0 *= scale * norm_w[idx0];
                v1 *= scale * norm_w[idx1];
            }
            float ang = pos * inv_freq[i];
            float c = std::cos(ang);
            float s = std::sin(ang);
            uint16_t h0 = fp32_to_fp16(v0 * c - v1 * s);
            uint16_t h1 = fp32_to_fp16(v0 * s + v1 * c);
            if (dst_fp32) {
                dst_fp32[idx0] = fp16_to_fp32(h0);
                dst_fp32[idx1] = fp16_to_fp32(h1);
            }
            if (dst_fp16) {
                dst_fp16[idx0] = h0;
                dst_fp16[idx1] = h1;
            }
        }
    }

    void linear_batch(
        const float* x,
        const QuantMatrix& w,
        const float* bias,
        const float* residual,
        float* y,
        uint32_t M,
        uint32_t N,
        uint32_t K) {
        // Chunk rows across threads to minimize scheduling overhead
        constexpr uint32_t kChunk = 32;
        const uint32_t num_chunks = (N + kChunk - 1) / kChunk;

        // If y aliases residual, copy residual snapshot only per row element right before overwrite (safe!)
        pool_.parallel_for(num_chunks, [&](uint32_t c) {
            const uint32_t n_start = c * kChunk;
            const uint32_t n_end = std::min(N, n_start + kChunk);
            for (uint32_t n = n_start; n < n_end; ++n) {
                const float b_val = bias ? bias[n] : 0.0f;
                if (uses_unpacked_row(w.dtype)) {
                    thread_local std::vector<float> row;
                    row.resize(K);
                    unpack_weight_row(w, n, row.data());
                    for (uint32_t m = 0; m < M; ++m) {
                        auto idx = size_t(m) * N + n;
                        float v = std::inner_product(row.begin(), row.end(), x + size_t(m) * K, b_val);
                        if (residual) v += residual[idx];
                        y[idx] = fp16_to_fp32(fp32_to_fp16(v));
                    }
                } else if (w.dtype == WeightDType::Q4_G32) {
                    const uint8_t* q_row = w.data.as<uint8_t>() + static_cast<size_t>(n) * (K / 2);
                    const uint16_t* s_row = w.scales.as<uint16_t>() + static_cast<size_t>(n) * (K / 32);
                    for (uint32_t m = 0; m < M; ++m) {
                        float v = dot_q4_row(x + static_cast<size_t>(m) * K, q_row, s_row, K) + b_val;
                        if (residual) v += residual[static_cast<size_t>(m) * N + n];
                        y[static_cast<size_t>(m) * N + n] = fp16_to_fp32(fp32_to_fp16(v));
                    }
                } else {
                    const uint16_t* w_row = w.data.as<uint16_t>() + static_cast<size_t>(n) * K;
                    for (uint32_t m = 0; m < M; ++m) {
                        float v = dot_fp16_row(x + static_cast<size_t>(m) * K, w_row, K) + b_val;
                        if (residual) v += residual[static_cast<size_t>(m) * N + n];
                        y[static_cast<size_t>(m) * N + n] = fp16_to_fp32(fp32_to_fp16(v));
                    }
                }
            }
        });
    }

    void fused_gate_up_swiglu_batch(
        const float* x,
        const QuantMatrix& w_gu,
        float* y,
        uint32_t M,
        uint32_t inter_dim,
        uint32_t K) {
        constexpr uint32_t kChunk = 32;
        const uint32_t num_chunks = (inter_dim + kChunk - 1) / kChunk;
        pool_.parallel_for(num_chunks, [&](uint32_t c) {
            const uint32_t r_start = c * kChunk;
            const uint32_t r_end = std::min(inter_dim, r_start + kChunk);
            for (uint32_t r = r_start; r < r_end; ++r) {
                thread_local std::vector<float> gate, up;
                if (uses_unpacked_row(w_gu.dtype)) {
                    gate.resize(K);
                    up.resize(K);
                    unpack_weight_row(w_gu, r, gate.data());
                    unpack_weight_row(w_gu, r + inter_dim, up.data());
                }
                for (uint32_t m = 0; m < M; ++m) {
                    const float* xm = x + static_cast<size_t>(m) * K;
                    float gv = 0.0f;
                    float uv = 0.0f;
                    if (uses_unpacked_row(w_gu.dtype)) {
                        gv = std::inner_product(gate.begin(), gate.end(), xm, 0.0f);
                        uv = std::inner_product(up.begin(), up.end(), xm, 0.0f);
                    } else if (w_gu.dtype == WeightDType::Q4_G32) {
                        const uint8_t* qg = w_gu.data.as<uint8_t>() + static_cast<size_t>(r) * (K / 2);
                        const uint16_t* sg = w_gu.scales.as<uint16_t>() + static_cast<size_t>(r) * (K / 32);
                        const uint8_t* qu = w_gu.data.as<uint8_t>() + static_cast<size_t>(r + inter_dim) * (K / 2);
                        const uint16_t* su = w_gu.scales.as<uint16_t>() + static_cast<size_t>(r + inter_dim) * (K / 32);
                        gv = dot_q4_row(xm, qg, sg, K);
                        uv = dot_q4_row(xm, qu, su, K);
                    } else {
                        const uint16_t* wg = w_gu.data.as<uint16_t>() + static_cast<size_t>(r) * K;
                        const uint16_t* wu = w_gu.data.as<uint16_t>() + static_cast<size_t>(r + inter_dim) * K;
                        gv = dot_fp16_row(xm, wg, K);
                        uv = dot_fp16_row(xm, wu, K);
                    }
                    float silu = gv / (1.0f + std::exp(-gv));
                    y[static_cast<size_t>(m) * inter_dim + r] = fp16_to_fp32(fp32_to_fp16(silu * uv));
                }
            }
        });
    }
};

std::unique_ptr<ComputeBackend> create_neon_backend(int num_threads) {
    return std::make_unique<NeonBackend>(num_threads);
}

}  // namespace carbon
