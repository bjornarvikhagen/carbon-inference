#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <fstream>
#include <map>
#include <tuple>
#include <sstream>

#include "backend.h"
#include "kernels_embedded.h"

namespace carbon {

namespace {

constexpr uint32_t kMaxSplits = 128;
struct LayerGPUBuffers {
    WeightDType qkv, o, gate_up, down;
    id<MTLBuffer> attn_norm = nil;
    id<MTLBuffer> w_qkv_data = nil;
    id<MTLBuffer> w_qkv_scales = nil;
    id<MTLBuffer> b_qkv = nil;
    id<MTLBuffer> q_norm = nil;
    id<MTLBuffer> k_norm = nil;

    id<MTLBuffer> w_o_data = nil;
    id<MTLBuffer> w_o_scales = nil;

    id<MTLBuffer> ffn_norm = nil;
    id<MTLBuffer> w_gate_up_data = nil;
    id<MTLBuffer> w_gate_up_scales = nil;
    id<MTLBuffer> w_down_data = nil;
    id<MTLBuffer> w_down_scales = nil;

    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;
};

id<MTLBuffer> wrap_aligned_nocopy(id<MTLDevice> dev, const AlignedBuffer& buf) {
    if (!buf.ptr || buf.size_bytes == 0) return nil;
    // These buffers contain immutable model weights. They have no GPU producers.
    // Keep writable activations and KV pages tracked across dispatches.
    const MTLResourceOptions options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> mtl_buf = [dev newBufferWithBytesNoCopy:const_cast<uint8_t*>(buf.ptr)
                                                   length:buf.size_bytes
                                                  options:options
                                              deallocator:nil];
    if (!mtl_buf) {
        // Fallback copy if alignment wasn't accepted by OS
        mtl_buf = [dev newBufferWithBytes:buf.ptr
                                   length:buf.size_bytes
                                  options:options];
    }
    return mtl_buf;
}

}  // namespace

class MetalBackend final : public ComputeBackend {
public:
    MetalBackend(id<MTLDevice> device, id<MTLLibrary> library)
        : device_(device), library_(library) {
        queue_ = [device_ newCommandQueue];
        if (!queue_) {
            throw std::runtime_error("Failed to create Metal command queue");
        }
        compile_pipelines();
    }

    BackendInfo info() const override {
        BackendInfo bi;
        bi.name = "metal";
        bi.device_name = std::string([[device_ name] UTF8String]);
        bi.recommended_working_set_bytes = static_cast<size_t>([device_ recommendedMaxWorkingSetSize]);
        bi.is_gpu = true;
        return bi;
    }

    void init(
        const ModelWeights& weights,
        uint32_t num_kv_blocks,
        uint32_t max_batch_tokens,
        uint32_t max_seqs) override {
        cfg_ = weights.config;
        if (!cfg_.num_q_heads || !cfg_.num_kv_heads || cfg_.num_q_heads % cfg_.num_kv_heads ||
            !cfg_.head_dim || cfg_.head_dim > 256 || cfg_.head_dim % 4 || cfg_.hidden_dim % 32 ||
            cfg_.q_dim() % 32 || cfg_.intermediate_dim % 32)
            throw std::runtime_error("Unsupported Metal attention or matrix dimensions");
        num_kv_blocks_ = num_kv_blocks;
        max_batch_tokens_ = max_batch_tokens;
        max_seqs_ = max_seqs;

        dummy_buf_ = [device_ newBufferWithLength:64 options:MTLResourceStorageModeShared];

        const auto affine = [](const QuantMatrix& w) { return w.dtype == WeightDType::Q4_A64; };
        bool uses_affine = affine(weights.tok_embeddings) || (!weights.lm_head_tied && affine(weights.lm_head));
        for (const auto& l : weights.layers)
            uses_affine |= affine(l.w_qkv) || affine(l.w_o) || affine(l.w_gate_up) || affine(l.w_down);
        register_tiles_ = (uses_affine || cfg_.head_dim == 128) && check_fragment_layout();
        if (uses_affine && !register_tiles_)
            throw std::runtime_error("Unsupported Metal SIMD layout for affine Q4. Use --backend neon.");

        // Zero-copy bind global weights
        emb_dtype_ = weights.tok_embeddings.dtype;
        emb_data_ = wrap_aligned_nocopy(device_, weights.tok_embeddings.data);
        if (emb_dtype_ == WeightDType::Q4_G32 || emb_dtype_ == WeightDType::Q4_A64) {
            emb_scales_ = wrap_aligned_nocopy(device_, weights.tok_embeddings.scales);
        }

        final_norm_ = wrap_aligned_nocopy(device_, weights.final_norm);
        rope_inv_freq_ = wrap_aligned_nocopy(device_, weights.rope_inv_freq);

        if (weights.lm_head_tied) {
            lm_head_dtype_ = emb_dtype_;
            lm_head_data_ = emb_data_;
            lm_head_scales_ = emb_scales_;
        } else {
            lm_head_dtype_ = weights.lm_head.dtype;
            lm_head_data_ = wrap_aligned_nocopy(device_, weights.lm_head.data);
            if (lm_head_dtype_ == WeightDType::Q4_G32 || lm_head_dtype_ == WeightDType::Q4_A64) {
                lm_head_scales_ = wrap_aligned_nocopy(device_, weights.lm_head.scales);
            }
        }

        // Per-layer zero-copy weights + private GPU Paged KV Cache allocation
        layers_.resize(cfg_.num_layers);
        const size_t kv_layer_bytes =
            static_cast<size_t>(num_kv_blocks) * KV_BLOCK_SIZE * cfg_.kv_dim() * sizeof(uint16_t);
        kv_total_bytes_ = 0;

        choices_.clear();

        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            const auto& src = weights.layers[l];
            auto& dst = layers_[l];
            dst.attn_norm = wrap_aligned_nocopy(device_, src.attn_norm);
            dst.qkv = src.w_qkv.dtype;
            dst.w_qkv_data = wrap_aligned_nocopy(device_, src.w_qkv.data);
            dst.w_qkv_scales = wrap_aligned_nocopy(device_, src.w_qkv.scales);
            if (cfg_.has_qkv_bias) {
                dst.b_qkv = wrap_aligned_nocopy(device_, src.b_qkv);
            }
            if (cfg_.has_qk_norm) {
                dst.q_norm = wrap_aligned_nocopy(device_, src.q_norm);
                dst.k_norm = wrap_aligned_nocopy(device_, src.k_norm);
            }
            dst.o = src.w_o.dtype;
            dst.w_o_data = wrap_aligned_nocopy(device_, src.w_o.data);
            dst.w_o_scales = wrap_aligned_nocopy(device_, src.w_o.scales);

            dst.ffn_norm = wrap_aligned_nocopy(device_, src.ffn_norm);
            dst.gate_up = src.w_gate_up.dtype;
            dst.w_gate_up_data = wrap_aligned_nocopy(device_, src.w_gate_up.data);
            dst.w_gate_up_scales = wrap_aligned_nocopy(device_, src.w_gate_up.scales);
            dst.down = src.w_down.dtype;
            dst.w_down_data = wrap_aligned_nocopy(device_, src.w_down.data);
            dst.w_down_scales = wrap_aligned_nocopy(device_, src.w_down.scales);

            dst.k_cache = [device_ newBufferWithLength:kv_layer_bytes options:MTLResourceStorageModePrivate];
            dst.v_cache = [device_ newBufferWithLength:kv_layer_bytes options:MTLResourceStorageModePrivate];
            if (!dst.k_cache || !dst.v_cache) {
                throw std::runtime_error("Failed to allocate Metal Paged KV Cache buffers");
            }
            kv_total_bytes_ += 2 * kv_layer_bytes;
        }

        // Pre-allocate GPU-private intermediate activation workspace
        const size_t max_tok = max_batch_tokens_;
        act_x_ = [device_ newBufferWithLength:max_tok * cfg_.hidden_dim * sizeof(uint16_t)
                                      options:MTLResourceStorageModePrivate];
        act_norm_ = [device_ newBufferWithLength:max_tok * cfg_.hidden_dim * sizeof(uint16_t)
                                         options:MTLResourceStorageModePrivate];
        act_qkv_ = [device_ newBufferWithLength:max_tok * cfg_.qkv_dim() * sizeof(uint16_t)
                                        options:MTLResourceStorageModePrivate];
        act_q_ = [device_ newBufferWithLength:max_tok * cfg_.q_dim() * sizeof(uint16_t)
                                      options:MTLResourceStorageModePrivate];
        act_attn_out_ = [device_ newBufferWithLength:max_tok * cfg_.q_dim() * sizeof(uint16_t)
                                             options:MTLResourceStorageModePrivate];
        act_ffn_ = [device_ newBufferWithLength:max_tok * cfg_.intermediate_dim * sizeof(uint16_t)
                                        options:MTLResourceStorageModePrivate];
        act_final_norm_ = [device_ newBufferWithLength:max_seqs_ * cfg_.hidden_dim * sizeof(uint16_t)
                                               options:MTLResourceStorageModePrivate];

        // Split-K is only dispatched while active sequences * heads < 128.
        const auto split_seqs = std::min(max_seqs_, 127u / cfg_.num_q_heads + 1);
        splitk_ml_ = [device_ newBufferWithLength:static_cast<size_t>(split_seqs) * cfg_.num_q_heads * kMaxSplits * 2 * sizeof(float)
                                          options:MTLResourceStorageModePrivate];
        splitk_acc_ = [device_ newBufferWithLength:static_cast<size_t>(split_seqs) * cfg_.num_q_heads * kMaxSplits * cfg_.head_dim * sizeof(float)
                                           options:MTLResourceStorageModePrivate];

        // Unified CPU/GPU shared I/O buffers
        act_logits_ = [device_ newBufferWithLength:static_cast<size_t>(max_seqs_) * cfg_.vocab_size * sizeof(uint16_t)
                                           options:MTLResourceStorageModeShared];
        buf_tokens_ = [device_ newBufferWithLength:max_tok * sizeof(int32_t) options:MTLResourceStorageModeShared];
        buf_positions_ = [device_ newBufferWithLength:max_tok * sizeof(int32_t) options:MTLResourceStorageModeShared];
        buf_kv_slots_ = [device_ newBufferWithLength:max_tok * sizeof(int32_t) options:MTLResourceStorageModeShared];
        buf_seq_meta_ = [device_ newBufferWithLength:max_seqs_ * sizeof(SequenceAttnMeta) options:MTLResourceStorageModeShared];

        const size_t max_block_table_entries =
            static_cast<size_t>(max_seqs_) * ((cfg_.max_seq_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE + 4);
        max_block_table_entries_ = max_block_table_entries;
        buf_block_tables_ = [device_ newBufferWithLength:max_block_table_entries * sizeof(int32_t)
                                                 options:MTLResourceStorageModeShared];
        buf_logit_indices_ = [device_ newBufferWithLength:max_seqs_ * sizeof(int32_t) options:MTLResourceStorageModeShared];
        buf_greedy_out_ = [device_ newBufferWithLength:max_seqs_ * sizeof(int32_t) options:MTLResourceStorageModeShared];
    }

    void forward(const RaggedBatchInput& input, int32_t* out_greedy_ids) override {
        if (input.total_tokens == 0) return;
        if (input.total_tokens > max_batch_tokens_) {
            throw std::runtime_error("RaggedBatchInput.total_tokens exceeds max_batch_tokens");
        }
        if (input.num_logit_tokens > max_seqs_) throw std::runtime_error("Too many logits rows");
        if (input.num_seqs > max_seqs_) {
            throw std::runtime_error("RaggedBatchInput.num_seqs exceeds max_seqs");
        }
        if (input.total_block_table_entries > max_block_table_entries_) {
            buf_block_tables_ = [device_ newBufferWithLength:input.total_block_table_entries * 2 * sizeof(int32_t)
                                                     options:MTLResourceStorageModeShared];
            max_block_table_entries_ = input.total_block_table_entries * 2;
        }

        // Populate tiny unified-memory step metadata (< 2 microseconds)
        std::memcpy([buf_tokens_ contents], input.token_ids, input.total_tokens * sizeof(int32_t));
        std::memcpy([buf_positions_ contents], input.positions, input.total_tokens * sizeof(int32_t));
        std::memcpy([buf_kv_slots_ contents], input.kv_slots, input.total_tokens * sizeof(int32_t));
        std::memcpy([buf_seq_meta_ contents], input.seq_meta, input.num_seqs * sizeof(SequenceAttnMeta));
        if (input.total_block_table_entries > 0) {
            std::memcpy([buf_block_tables_ contents], input.block_tables,
                        input.total_block_table_entries * sizeof(int32_t));
        }
        if (input.num_logit_tokens > 0) {
            std::memcpy([buf_logit_indices_ contents], input.logit_token_indices,
                        input.num_logit_tokens * sizeof(int32_t));
        }

        // Inspect batch shape once on CPU to choose optimal attention dispatch strategy
        uint32_t max_q_len = 0;
        uint32_t max_kv_len = 0;
        for (uint32_t s = 0; s < input.num_seqs; ++s) {
            max_q_len = std::max(max_q_len, static_cast<uint32_t>(input.seq_meta[s].q_len));
            max_kv_len = std::max(max_kv_len, static_cast<uint32_t>(input.seq_meta[s].kv_len));
        }
        const bool use_splitk_decode =
            (max_q_len == 1) && (max_kv_len >= 128) && (input.num_seqs * cfg_.num_q_heads < 128);
        const uint32_t num_splits = use_splitk_decode
                                        ? std::min(kMaxSplits, (max_kv_len + 63u) / 64u)
                                        : 1u;

        @autoreleasepool {
            // Single Command Buffer + Single Compute Encoder for ENTIRE model forward pass!
            id<MTLCommandBuffer> cmd = [queue_ commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            const uint32_t M = input.total_tokens;
            const uint32_t H = cfg_.hidden_dim;
            const uint32_t QDim = cfg_.q_dim();
            const uint32_t QKVDim = cfg_.qkv_dim();
            const uint32_t InterDim = cfg_.intermediate_dim;
            const float eps = cfg_.rms_norm_eps;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
            const uint32_t rope_flags = (cfg_.rope_is_neox ? 1u : 0u) | (cfg_.has_qk_norm ? 2u : 0u);
            const uint32_t total_qk_heads = cfg_.num_q_heads + cfg_.num_kv_heads;

            // 1. Token Embedding Lookup
            if (is_k_quant(emb_dtype_)) {
                [enc setComputePipelineState:k_pipeline(emb_dtype_, false, Embedding)];
                [enc setBuffer:buf_tokens_ offset:0 atIndex:0];
                [enc setBuffer:emb_data_ offset:0 atIndex:1];
                [enc setBuffer:act_x_ offset:0 atIndex:2];
                [enc setBytes:&H length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((H/16 + 63)/64, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (emb_dtype_ == WeightDType::FP16) {
                [enc setComputePipelineState:pso_emb_fp16_];
                [enc setBuffer:buf_tokens_ offset:0 atIndex:0];
                [enc setBuffer:emb_data_ offset:0 atIndex:1];
                [enc setBuffer:act_x_ offset:0 atIndex:2];
                [enc setBytes:&H length:sizeof(uint32_t) atIndex:3];
                [enc setBytes:&M length:sizeof(uint32_t) atIndex:4];
                uint32_t vec_cols = H >> 2;
                [enc dispatchThreadgroups:MTLSizeMake((vec_cols + 63) / 64, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                bool affine = emb_dtype_ == WeightDType::Q4_A64;
                [enc setComputePipelineState:(affine ? pso_affine_embedding_ : pso_emb_q4_)];
                [enc setBuffer:buf_tokens_ offset:0 atIndex:0];
                [enc setBuffer:emb_data_ offset:0 atIndex:1];
                [enc setBuffer:emb_scales_ offset:0 atIndex:2];
                [enc setBuffer:act_x_ offset:0 atIndex:3];
                [enc setBytes:&H length:sizeof(uint32_t) atIndex:4];
                if (!affine) [enc setBytes:&M length:sizeof(uint32_t) atIndex:5];
                uint32_t chunks = H >> 3;
                [enc dispatchThreadgroups:MTLSizeMake((chunks + 63) / 64, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            // 2. All Transformer Layers in One Continuous Stream
            for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
                const auto& lw = layers_[l];

                // 2a. Pre-Attention RMSNorm
                encode_rmsnorm(enc, act_x_, lw.attn_norm, act_norm_, M, H, eps);

                // 2b. Fused QKV Projection (+ optional Qwen2.5 bias)
                encode_linear(enc, act_norm_, lw.w_qkv_data, lw.w_qkv_scales, lw.qkv,
                              cfg_.has_qkv_bias ? lw.b_qkv : nil, nil,
                              act_qkv_, M, QKVDim, H);

                // 2c. Fused QK-Norm (optional Qwen3) + RoPE + Paged KV Cache Scatter
                [enc setComputePipelineState:pso_rope_kv_];
                [enc setBuffer:act_qkv_ offset:0 atIndex:0];
                [enc setBuffer:buf_positions_ offset:0 atIndex:1];
                [enc setBuffer:buf_kv_slots_ offset:0 atIndex:2];
                [enc setBuffer:rope_inv_freq_ offset:0 atIndex:3];
                [enc setBuffer:(cfg_.has_qk_norm ? lw.q_norm : dummy_buf_) offset:0 atIndex:4];
                [enc setBuffer:(cfg_.has_qk_norm ? lw.k_norm : dummy_buf_) offset:0 atIndex:5];
                [enc setBuffer:act_q_ offset:0 atIndex:6];
                [enc setBuffer:lw.k_cache offset:0 atIndex:7];
                [enc setBuffer:lw.v_cache offset:0 atIndex:8];
                [enc setBytes:&cfg_.num_q_heads length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&cfg_.num_kv_heads length:sizeof(uint32_t) atIndex:10];
                [enc setBytes:&cfg_.head_dim length:sizeof(uint32_t) atIndex:11];
                [enc setBytes:&rope_flags length:sizeof(uint32_t) atIndex:12];
                [enc setBytes:&eps length:sizeof(float) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake((total_qk_heads + 3) / 4, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 2d. Paged FlashAttention / Split-K FlashDecoding
                if (use_splitk_decode && num_splits > 1) {
                    [enc setComputePipelineState:pso_flash_splitk_];
                    [enc setBuffer:act_q_ offset:0 atIndex:0];
                    [enc setBuffer:lw.k_cache offset:0 atIndex:1];
                    [enc setBuffer:lw.v_cache offset:0 atIndex:2];
                    [enc setBuffer:buf_seq_meta_ offset:0 atIndex:3];
                    [enc setBuffer:buf_block_tables_ offset:0 atIndex:4];
                    [enc setBuffer:splitk_ml_ offset:0 atIndex:5];
                    [enc setBuffer:splitk_acc_ offset:0 atIndex:6];
                    [enc setBytes:&cfg_.num_q_heads length:sizeof(uint32_t) atIndex:7];
                    [enc setBytes:&cfg_.num_kv_heads length:sizeof(uint32_t) atIndex:8];
                    [enc setBytes:&cfg_.head_dim length:sizeof(uint32_t) atIndex:9];
                    [enc setBytes:&num_splits length:sizeof(uint32_t) atIndex:10];
                    [enc setBytes:&attn_scale length:sizeof(float) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_q_heads, num_splits, input.num_seqs)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_flash_reduce_];
                    [enc setBuffer:buf_seq_meta_ offset:0 atIndex:0];
                    [enc setBuffer:splitk_ml_ offset:0 atIndex:1];
                    [enc setBuffer:splitk_acc_ offset:0 atIndex:2];
                    [enc setBuffer:act_attn_out_ offset:0 atIndex:3];
                    [enc setBytes:&cfg_.num_q_heads length:sizeof(uint32_t) atIndex:4];
                    [enc setBytes:&cfg_.head_dim length:sizeof(uint32_t) atIndex:5];
                    [enc setBytes:&num_splits length:sizeof(uint32_t) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_q_heads, input.num_seqs, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if (max_q_len >= 8 && cfg_.head_dim <= 128 && (cfg_.head_dim % 8 == 0)) {
                    [enc setComputePipelineState:(register_tiles_ && cfg_.head_dim == 128 ? pso_flash_128_ : pso_flash_prefill_mma_)];
                    [enc setBuffer:act_q_ offset:0 atIndex:0];
                    [enc setBuffer:lw.k_cache offset:0 atIndex:1];
                    [enc setBuffer:lw.v_cache offset:0 atIndex:2];
                    [enc setBuffer:buf_seq_meta_ offset:0 atIndex:3];
                    [enc setBuffer:buf_block_tables_ offset:0 atIndex:4];
                    [enc setBuffer:act_attn_out_ offset:0 atIndex:5];
                    [enc setBytes:&cfg_.num_q_heads length:sizeof(uint32_t) atIndex:6];
                    [enc setBytes:&cfg_.num_kv_heads length:sizeof(uint32_t) atIndex:7];
                    [enc setBytes:&cfg_.head_dim length:sizeof(uint32_t) atIndex:8];
                    [enc setBytes:&attn_scale length:sizeof(float) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_q_heads, (max_q_len + 7) / 8, input.num_seqs)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_flash_ragged_];
                    [enc setBuffer:act_q_ offset:0 atIndex:0];
                    [enc setBuffer:lw.k_cache offset:0 atIndex:1];
                    [enc setBuffer:lw.v_cache offset:0 atIndex:2];
                    [enc setBuffer:buf_seq_meta_ offset:0 atIndex:3];
                    [enc setBuffer:buf_block_tables_ offset:0 atIndex:4];
                    [enc setBuffer:act_attn_out_ offset:0 atIndex:5];
                    [enc setBytes:&cfg_.num_q_heads length:sizeof(uint32_t) atIndex:6];
                    [enc setBytes:&cfg_.num_kv_heads length:sizeof(uint32_t) atIndex:7];
                    [enc setBytes:&cfg_.head_dim length:sizeof(uint32_t) atIndex:8];
                    [enc setBytes:&attn_scale length:sizeof(float) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_q_heads, max_q_len, input.num_seqs)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // 2e. Output Projection + Fused In-Place Residual Add (act_x += Wo @ act_attn_out)
                encode_linear(enc, act_attn_out_, lw.w_o_data, lw.w_o_scales, lw.o,
                              nil, act_x_, act_x_, M, H, QDim);

                // 2f. Pre-FFN RMSNorm
                encode_rmsnorm(enc, act_x_, lw.ffn_norm, act_norm_, M, H, eps);

                // 2g. Fused Gate + Up + SwiGLU Projection
                encode_fused_gate_up_swiglu(enc, act_norm_, lw.w_gate_up_data, lw.w_gate_up_scales,
                                            lw.gate_up, act_ffn_, M, InterDim, H);

                // 2h. Down Projection + Fused In-Place Residual Add (act_x += Wdown @ act_ffn)
                encode_linear(enc, act_ffn_, lw.w_down_data, lw.w_down_scales, lw.down,
                              nil, act_x_, act_x_, M, H, InterDim);
            }

            // 3. Selective Final Gather+RMSNorm + LM Head + Optional On-GPU ArgMax
            if (input.num_logit_tokens > 0) {
                const uint32_t ML = input.num_logit_tokens;
                [enc setComputePipelineState:pso_gather_rmsnorm_];
                [enc setBuffer:act_x_ offset:0 atIndex:0];
                [enc setBuffer:buf_logit_indices_ offset:0 atIndex:1];
                [enc setBuffer:final_norm_ offset:0 atIndex:2];
                [enc setBuffer:act_final_norm_ offset:0 atIndex:3];
                [enc setBytes:&H length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&eps length:sizeof(float) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ML, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_linear(enc, act_final_norm_, lm_head_data_, lm_head_scales_, lm_head_dtype_,
                              nil, nil, act_logits_, ML, cfg_.vocab_size, H);

                if (input.greedy_only && out_greedy_ids != nullptr) {
                    [enc setComputePipelineState:pso_argmax_];
                    [enc setBuffer:act_logits_ offset:0 atIndex:0];
                    [enc setBuffer:buf_greedy_out_ offset:0 atIndex:1];
                    [enc setBytes:&cfg_.vocab_size length:sizeof(uint32_t) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(ML, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            if ([cmd status] == MTLCommandBufferStatusError) {
                std::string err = [[cmd.error localizedDescription] UTF8String];
                throw std::runtime_error("Metal command buffer execution failed: " + err);
            }
        }

        if (input.num_logit_tokens > 0 && input.greedy_only && out_greedy_ids != nullptr) {
            std::memcpy(out_greedy_ids, [buf_greedy_out_ contents],
                        input.num_logit_tokens * sizeof(int32_t));
        }
    }

    const uint16_t* logits_fp16_ptr() const override {
        return static_cast<const uint16_t*>([act_logits_ contents]);
    }

    void read_logits_row_fp32(uint32_t logit_row_idx, float* dst_vocab) const override {
        const uint16_t* row = static_cast<const uint16_t*>([act_logits_ contents]) +
                              static_cast<size_t>(logit_row_idx) * cfg_.vocab_size;
        const uint32_t V = cfg_.vocab_size;
        uint32_t i = 0;
#if defined(__ARM_NEON)
        for (; i + 8 <= V; i += 8) {
            float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(row + i));
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(h));
            float32x4_t hi = vcvt_f32_f16(vget_high_f16(h));
            vst1q_f32(dst_vocab + i, lo);
            vst1q_f32(dst_vocab + i + 4, hi);
        }
#endif
        for (; i < V; ++i) {
            dst_vocab[i] = fp16_to_fp32(row[i]);
        }
    }

    size_t kv_cache_bytes() const override { return kv_total_bytes_; }

private:
    id<MTLDevice> device_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLCommandQueue> queue_ = nil;

    // Compiled Pipeline States
    id<MTLComputePipelineState> pso_emb_fp16_ = nil;
    bool register_tiles_ = false;
    id<MTLComputePipelineState> pso_affine_embedding_ = nil;
    id<MTLComputePipelineState> affine_pipelines_[2][4][3] = {};
    id<MTLComputePipelineState> pso_emb_q4_ = nil;
    id<MTLComputePipelineState> pso_rmsnorm_ = nil;
    id<MTLComputePipelineState> pso_gather_rmsnorm_ = nil;

    id<MTLComputePipelineState> pso_q4_gemv_m1_ = nil;
    id<MTLComputePipelineState> pso_q4_gemv_batched_ = nil;
    id<MTLComputePipelineState> pso_q4_swiglu_gemv_ = nil;
    id<MTLComputePipelineState> pso_q4_gemm_ = nil;
    id<MTLComputePipelineState> pso_q4_swiglu_gemm_ = nil;

    id<MTLComputePipelineState> pso_fp16_gemv_batched_ = nil;
    id<MTLComputePipelineState> pso_fp16_swiglu_gemv_ = nil;
    id<MTLComputePipelineState> pso_fp16_gemm_ = nil;
    id<MTLComputePipelineState> pso_fp16_swiglu_gemm_ = nil;

    id<MTLComputePipelineState> pso_rope_kv_ = nil;
    id<MTLComputePipelineState> pso_flash_ragged_ = nil;
    id<MTLComputePipelineState> pso_flash_prefill_mma_ = nil, pso_flash_128_ = nil;
    id<MTLComputePipelineState> pso_flash_splitk_ = nil;
    id<MTLComputePipelineState> pso_flash_reduce_ = nil;
    id<MTLComputePipelineState> pso_argmax_ = nil;

    ModelConfig cfg_;
    uint32_t num_kv_blocks_ = 0;
    uint32_t max_batch_tokens_ = 0;
    uint32_t max_seqs_ = 0;
    size_t max_block_table_entries_ = 0;
    size_t kv_total_bytes_ = 0;

    WeightDType emb_dtype_ = WeightDType::FP16;

    WeightDType lm_head_dtype_ = WeightDType::Q4_G32;

    id<MTLBuffer> dummy_buf_ = nil;
    id<MTLBuffer> emb_data_ = nil;
    id<MTLBuffer> emb_scales_ = nil;
    id<MTLBuffer> final_norm_ = nil;
    id<MTLBuffer> rope_inv_freq_ = nil;
    id<MTLBuffer> lm_head_data_ = nil;
    id<MTLBuffer> lm_head_scales_ = nil;
    std::vector<LayerGPUBuffers> layers_;

    id<MTLBuffer> act_x_ = nil;
    id<MTLBuffer> act_norm_ = nil;
    id<MTLBuffer> act_qkv_ = nil;
    id<MTLBuffer> act_q_ = nil;
    id<MTLBuffer> act_attn_out_ = nil;
    id<MTLBuffer> act_ffn_ = nil;
    id<MTLBuffer> act_final_norm_ = nil;
    id<MTLBuffer> act_logits_ = nil;

    id<MTLBuffer> splitk_ml_ = nil;
    id<MTLBuffer> splitk_acc_ = nil;

    id<MTLBuffer> buf_tokens_ = nil;
    id<MTLBuffer> buf_positions_ = nil;
    id<MTLBuffer> buf_kv_slots_ = nil;
    id<MTLBuffer> buf_seq_meta_ = nil;
    id<MTLBuffer> buf_block_tables_ = nil;
    id<MTLBuffer> buf_logit_indices_ = nil;
    id<MTLBuffer> buf_greedy_out_ = nil;

    id<MTLComputePipelineState> make_pso(const char* name, MTLFunctionConstantValues* values = nil) {
        NSString* fn_name = [NSString stringWithUTF8String:name];
        NSError* err = nil;
        id<MTLFunction> fn = values ? [library_ newFunctionWithName:fn_name constantValues:values error:&err]
                                    : [library_ newFunctionWithName:fn_name];
        if (!fn) {
            throw std::runtime_error(std::string("Missing Metal kernel function: ") + name +
                (err ? [[err localizedDescription] UTF8String] : ""));
        }
        id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error(std::string("Failed to create pipeline for ") + name + ": " + msg);
        }
        return pso;
    }

    bool check_fragment_layout() {
        @autoreleasepool {
            auto pso = make_pso("check_fragment_layout");
            if (pso.threadExecutionWidth != 32) return false;
            auto buffer = [device_ newBufferWithLength:64 * (sizeof(float) + sizeof(uint16_t))
                                               options:MTLResourceStorageModeShared];
            if (!buffer) return false;
            auto cmd = [queue_ commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buffer offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.error) return false;
            const auto* f = static_cast<const float*>(buffer.contents);
            const auto* h = reinterpret_cast<const uint16_t*>(f + 64);
            for (int i = 0; i < 64; ++i)
                if (f[i] != i || fp16_to_fp32(h[i]) != i) return false;
            return true;
        }
    }

    void compile_pipelines() {
        pso_emb_fp16_ = make_pso("embedding_lookup_fp16");
        pso_affine_embedding_ = make_pso("affine_embedding");
        pso_emb_q4_ = make_pso("embedding_lookup_q4");
        pso_rmsnorm_ = make_pso("rmsnorm_fp16");
        pso_gather_rmsnorm_ = make_pso("gather_rmsnorm_fp16");

        pso_q4_gemv_m1_ = make_pso("q4_gemv_m1");
        pso_q4_gemv_batched_ = make_pso("q4_gemv_batched");
        pso_q4_swiglu_gemv_ = make_pso("q4_fused_gate_up_swiglu_gemv");
        pso_q4_gemm_ = make_pso("q4_gemm_simdgroup");
        pso_q4_swiglu_gemm_ = make_pso("q4_gemm_fused_gate_up_swiglu");

        pso_fp16_gemv_batched_ = make_pso("fp16_gemv_batched");
        pso_fp16_swiglu_gemv_ = make_pso("fp16_fused_gate_up_swiglu_gemv");
        pso_fp16_gemm_ = make_pso("fp16_gemm_simdgroup");
        pso_fp16_swiglu_gemm_ = make_pso("fp16_gemm_fused_gate_up_swiglu");

        pso_rope_kv_ = make_pso("fused_rope_and_paged_kv_write");
        pso_flash_ragged_ = make_pso("paged_flash_attention_ragged");
        pso_flash_prefill_mma_ = make_pso("paged_flash_prefill_mma");
        pso_flash_128_ = make_pso("paged_flash_128");
        pso_flash_splitk_ = make_pso("paged_flash_decoding_splitk");
        pso_flash_reduce_ = make_pso("paged_flash_decoding_reduce");
        pso_argmax_ = make_pso("argmax_fp16");
    }

    void encode_rmsnorm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x,
        id<MTLBuffer> weight,
        id<MTLBuffer> out,
        uint32_t M,
        uint32_t dim,
        float eps) {
        [enc setComputePipelineState:pso_rmsnorm_];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:weight offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&eps length:sizeof(float) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    enum Kernel { Vector, Tile16, Tile64, Embedding, Single, Paired, G32Vector, G32Tile };
    static constexpr const char* names_[] = {"k_gemv",   "k_gemm16", "k_gemm64", "k_embedding",
                                             "k_single", "k_paired", "g32_gemv", "g32_gemm16"};
    using ShapeKey = std::tuple<WeightDType, bool, uint32_t, uint32_t, uint32_t>;
    std::map<ShapeKey, Kernel> choices_;
    id<MTLComputePipelineState> k_pipelines_[3][2][6] = {};

    id<MTLComputePipelineState> k_pipeline(WeightDType dtype, bool fused, Kernel variant) {
        unsigned index = dtype == WeightDType::Q4_G32 ? 2 : (dtype == WeightDType::Q6_K ? 1 : 0);
        auto& p = k_pipelines_[index][fused][variant];
        if (!p) {
            auto* v = [MTLFunctionConstantValues new];
            uint32_t format = uint32_t(dtype);
            if (variant != Paired) [v setConstantValue:&format type:MTLDataTypeUInt atIndex:0];
            if (variant != Embedding) [v setConstantValue:&fused type:MTLDataTypeBool atIndex:1];
            p = make_pso(names_[variant], v);
        }
        return p;
    }

    void encode_quantized(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
                          id<MTLBuffer> scales, WeightDType dtype, id<MTLBuffer> bias, id<MTLBuffer> residual,
                          id<MTLBuffer> y, uint32_t M, uint32_t N, uint32_t K, bool fused) {
        if (dtype == WeightDType::Q4_A64) {
            const char* names[] = {"affine_vector", "affine_8", "affine_32", "affine_64"};
            unsigned v = M == 1 ? 0 : M <= 8 ? 1 : M <= 32 ? 2 : 3;
            unsigned bm = v == 0 ? 1 : v == 1 ? 8 : v == 2 ? 32 : 64;
            // Short batches split the reduction across SIMD groups to expose
            // parallelism. Large vocabulary projections have enough rows already.
            unsigned mode = v < 2 && N < 65536 ? (M == 1 ? 1 : 2) : 0;
            uint32_t parts = 1u << mode;
            auto& p = affine_pipelines_[fused][v][mode];
            if (!p) {
                auto constants = [MTLFunctionConstantValues new];
                [constants setConstantValue:&fused type:MTLDataTypeBool atIndex:1];
                [constants setConstantValue:&parts type:MTLDataTypeUInt atIndex:2];
                p = make_pso(names[v], constants);
            }
            uint32_t shape[] = {M, N, K, (bias ? 1u : 0u) | (residual ? 2u : 0u)};
            [enc setComputePipelineState:p];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w offset:0 atIndex:1];
            [enc setBuffer:(bias ?: dummy_buf_) offset:0 atIndex:2];
            [enc setBuffer:(residual ?: dummy_buf_) offset:0 atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:shape length:sizeof(shape) atIndex:5];
            [enc setBuffer:scales offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(parts == 1 ? (N + 31) / 32 : N / 8, (M + bm - 1) / bm, 1)
                threadsPerThreadgroup:MTLSizeMake(parts == 1 ? 128 : 32 * parts, 1, 1)];
            return;
        }
        auto dispatch = [&](id<MTLComputeCommandEncoder> e, Kernel variant, id<MTLBuffer> input,
                            id<MTLBuffer> output, uint32_t rows) {
            uint32_t shape[] = {rows, N, K, (bias ? 1u : 0u) | (residual ? 2u : 0u)};
            auto skip = residual ? (e == enc ? residual : output) : dummy_buf_;
            if (variant == G32Vector || variant == G32Tile) {
                bool vec = variant == G32Vector, single = vec && rows == 1;
                auto linear = single ? pso_q4_gemv_m1_ : vec ? pso_q4_gemv_batched_ : pso_q4_gemm_;
                auto gate = vec ? pso_q4_swiglu_gemv_ : pso_q4_swiglu_gemm_;
                [e setComputePipelineState:(fused ? gate : linear)];
                [e setBuffer:input offset:0 atIndex:0];
                [e setBuffer:w offset:0 atIndex:1];
                [e setBuffer:scales offset:0 atIndex:2];
                if (!fused) {
                    [e setBuffer:(bias ?: dummy_buf_) offset:0 atIndex:3];
                    [e setBuffer:skip offset:0 atIndex:4];
                }
                [e setBuffer:output offset:0 atIndex:(fused ? 3 : 5)];
                unsigned idx = fused ? 4 : 6;
                if (fused || !single) {
                    [e setBytes:&rows length:4 atIndex:idx];
                    ++idx;
                }
                [e setBytes:&N length:4 atIndex:idx];
                [e setBytes:&K length:4 atIndex:(idx + 1)];
                if (!fused) [e setBytes:&shape[3] length:4 atIndex:(idx + 2)];
                unsigned bn = single ? 32 : vec ? 8 : 64;
                [e dispatchThreadgroups:MTLSizeMake((N + bn - 1) / bn, (rows + 15) / 16, 1)
                    threadsPerThreadgroup:MTLSizeMake(vec ? 256 : 128, 1, 1)];
                return;
            }
            [e setComputePipelineState:k_pipeline(dtype, fused, variant)];
            [e setBuffer:input offset:0 atIndex:0];
            [e setBuffer:w offset:0 atIndex:1];
            [e setBuffer:(bias ?: dummy_buf_) offset:0 atIndex:2];
            [e setBuffer:skip offset:0 atIndex:3];
            [e setBuffer:output offset:0 atIndex:4];
            [e setBytes:shape length:sizeof(shape) atIndex:5];
            [e setBuffer:(scales ?: dummy_buf_) offset:0 atIndex:6];
            uint32_t bm = variant == Tile16 ? 16 : 64;
            MTLSize grid = (variant == Vector || variant == Single || variant == Paired)
                               ? MTLSizeMake((N + 3) / 4, 1, 1)
                               : MTLSizeMake((N + 63) / 64, (rows + bm - 1) / bm, 1);
            [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        // Time the actual projection on first use. Cap probe size and cache cardinality
        // for ragged prompts. Dedicated scratch keeps in-place residuals untouched.
        uint32_t rows = M <= 8 ? M : (M <= 16 ? 16 : (M <= 32 ? 32 : 64));
        ShapeKey key{dtype, fused, rows, N, K};
        if (M == 1 && dtype == WeightDType::Q6_K) {
            dispatch(enc, Single, x, y, M);
            return;
        }
        auto it = choices_.find(key);
        if (it == choices_.end()) {
            @autoreleasepool {
                auto sx = [device_ newBufferWithLength:size_t(rows) * K * 2
                                               options:MTLResourceStorageModeShared];
                auto sy = [device_ newBufferWithLength:size_t(rows) * N * 2
                                               options:MTLResourceStorageModeShared];
                if (!sx || !sy) throw std::runtime_error("No Metal autotune scratch");
                double best = HUGE_VAL;
                const bool g32 = dtype == WeightDType::Q4_G32;
                std::vector<Kernel> candidates;
                if (rows == 1) {
                    candidates = {Single, g32 ? G32Vector : Paired};
                } else {
                    if (rows <= 8) candidates.push_back(g32 ? G32Vector : Vector);
                    candidates.push_back(g32 ? G32Tile : Tile16);
                    candidates.push_back(Tile64);
                }
                auto winner = candidates.front();
                for (auto v : candidates) {
                    auto cmd = [queue_ commandBuffer];
                    auto probe = [cmd computeCommandEncoder];
                    for (int i = 0; i < 3; ++i)
                        dispatch(probe, v, sx, sy, rows);
                    [probe endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    if (cmd.error) throw std::runtime_error([[cmd.error localizedDescription] UTF8String]);
                    double elapsed = cmd.GPUEndTime - cmd.GPUStartTime;
                    if (elapsed < best) {
                        best = elapsed;
                        winner = v;
                    }
                }
                it = choices_.emplace(key, winner).first;
                if (std::getenv("CARBON_TRACE_TUNING"))
                    std::fprintf(stderr, "[tune] %s %s M=%u N=%u K=%u %s\n", weight_dtype_name(dtype),
                                 fused ? "swiglu" : "linear", rows, N, K, names_[winner]);
            }
        }
        dispatch(enc, it->second, x, y, M);
    }

    void encode_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w_data,
                       id<MTLBuffer> w_scales, WeightDType dtype, id<MTLBuffer> bias, id<MTLBuffer> residual,
                       id<MTLBuffer> y, uint32_t M, uint32_t N, uint32_t K) {
        if (is_k_quant(dtype) || dtype == WeightDType::Q4_G32 || dtype == WeightDType::Q4_A64) {
            encode_quantized(enc,x,w_data,w_scales,dtype,bias,residual,y,M,N,K,false);
            return;
        }
        uint32_t flags = (bias != nil ? 1u : 0u) | (residual != nil ? 2u : 0u);
        id<MTLBuffer> b_buf = (bias != nil) ? bias : dummy_buf_;
        id<MTLBuffer> r_buf = (residual != nil) ? residual : dummy_buf_;

        if (M <= 7) {
            [enc setComputePipelineState:pso_fp16_gemv_batched_];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w_data offset:0 atIndex:1];
            [enc setBuffer:b_buf offset:0 atIndex:2];
            [enc setBuffer:r_buf offset:0 atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:&N length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:&K length:sizeof(uint32_t) atIndex:7];
            [enc setBytes:&flags length:sizeof(uint32_t) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_fp16_gemm_];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w_data offset:0 atIndex:1];
            [enc setBuffer:b_buf offset:0 atIndex:2];
            [enc setBuffer:r_buf offset:0 atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:&N length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:&K length:sizeof(uint32_t) atIndex:7];
            [enc setBytes:&flags length:sizeof(uint32_t) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_fused_gate_up_swiglu(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x,
        id<MTLBuffer> w_data,
        id<MTLBuffer> w_scales,
        WeightDType dtype,
        id<MTLBuffer> y,
        uint32_t M,
        uint32_t inter_dim,
        uint32_t K) {
        if (is_k_quant(dtype) || dtype == WeightDType::Q4_G32 || dtype == WeightDType::Q4_A64) {
            encode_quantized(enc,x,w_data,w_scales,dtype,nil,nil,y,M,inter_dim,K,true);
            return;
        }
        if (M <= 7) {
            [enc setComputePipelineState:pso_fp16_swiglu_gemv_];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w_data offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&inter_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&K length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((inter_dim + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_fp16_swiglu_gemm_];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w_data offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&inter_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&K length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((inter_dim + 31) / 32, (M + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
};

std::unique_ptr<ComputeBackend> create_metal_backend(const std::string& metallib_or_shader_path) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            return nullptr;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = nil;

        if (!metallib_or_shader_path.empty() &&
            metallib_or_shader_path.size() > 9 &&
            metallib_or_shader_path.substr(metallib_or_shader_path.size() - 9) == ".metallib") {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_or_shader_path.c_str()]];
            lib = [dev newLibraryWithURL:url error:&err];
        }

        if (!lib) {
            std::string shader_src;
            if (!metallib_or_shader_path.empty()) {
                std::ifstream ifs(metallib_or_shader_path);
                if (ifs) {
                    std::ostringstream ss;
                    ss << ifs.rdbuf();
                    shader_src = ss.str();
                }
            }
            if (shader_src.empty()) {
                shader_src = kEmbeddedMetalKernels;
            }

            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion3_1;
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
            }

            NSString* ns_src = [NSString stringWithUTF8String:shader_src.c_str()];
            lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
            if (!lib) {
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
                throw std::runtime_error("Metal shader compilation failed: " + msg);
            }
        }

        return std::make_unique<MetalBackend>(dev, lib);
    }
}

}  // namespace carbon
