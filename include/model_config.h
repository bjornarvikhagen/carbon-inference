#pragma once

#include "common.h"

namespace carbon {

// ============================================================================
// Transformer Architecture Configuration (Llama 3 / Qwen 2.5 / Qwen 3)
// ============================================================================
struct ModelConfig {
    std::string arch = "llama";         // "llama", "qwen2", "qwen3"
    std::string model_name = "carbon-model";

    uint32_t vocab_size = 32000;
    uint32_t hidden_dim = 2048;
    uint32_t intermediate_dim = 5632;
    uint32_t num_layers = 22;
    uint32_t num_q_heads = 32;
    uint32_t num_kv_heads = 8;
    uint32_t head_dim = 64;             // Explicit head_dim (supports Qwen3 where q_dim != hidden_dim)
    uint32_t max_seq_len = 8192;

    float rms_norm_eps = 1e-5f;
    float rope_theta = 500000.0f;
    bool rope_is_neox = true;           // false: GGUF llama adjacent pairs; true: HF & Qwen half-split
    bool has_qkv_bias = false;          // true for Qwen 2 / Qwen 2.5
    bool has_qk_norm = false;           // true for Qwen 3 (per-head RMSNorm on Q and K)
    bool tie_word_embeddings = false;

    // Optional Llama-3 smooth RoPE scaling parameters
    bool has_llama3_rope_scaling = false;
    float rope_scale_factor = 1.0f;
    float rope_low_freq_factor = 1.0f;
    float rope_high_freq_factor = 4.0f;
    uint32_t rope_orig_max_pos = 8192;

    int32_t bos_token_id = 1;
    int32_t eos_token_id = 2;
    std::vector<int32_t> stop_token_ids;

    uint32_t q_dim() const { return num_q_heads * head_dim; }
    uint32_t kv_dim() const { return num_kv_heads * head_dim; }
    uint32_t qkv_dim() const { return q_dim() + 2 * kv_dim(); }
    uint32_t gqa_ratio() const { return num_q_heads / std::max(1u, num_kv_heads); }

    // Precompute inverse frequencies [head_dim / 2] incorporating Llama-3 scaling if configured
    std::vector<float> compute_rope_inv_freq() const {
        const uint32_t half_dim = head_dim / 2;
        std::vector<float> inv_freq(half_dim);
        const float two_pi = 6.28318530717958647692f;
        for (uint32_t i = 0; i < half_dim; ++i) {
            float freq = 1.0f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            if (has_llama3_rope_scaling && rope_scale_factor > 1.0f) {
                float wavelen = two_pi / freq;
                float low_freq_wavelen = static_cast<float>(rope_orig_max_pos) / rope_low_freq_factor;
                float high_freq_wavelen = static_cast<float>(rope_orig_max_pos) / rope_high_freq_factor;
                if (wavelen > low_freq_wavelen) {
                    freq /= rope_scale_factor;
                } else if (wavelen > high_freq_wavelen) {
                    float smooth = (static_cast<float>(rope_orig_max_pos) / wavelen - rope_low_freq_factor) /
                                   (rope_high_freq_factor - rope_low_freq_factor);
                    freq = (1.0f - smooth) * (freq / rope_scale_factor) + smooth * freq;
                }
            }
            inv_freq[i] = freq;
        }
        return inv_freq;
    }
};

// ============================================================================
// Hardware-Ready Packed Matrix Storage (Host Unified Memory -> Zero-Copy MTLBuffer)
// ============================================================================
// Allocated with page alignment (16384 bytes on Apple Silicon) so Metal can wrap
// it directly via newBufferWithBytesNoCopy:length:options:deallocator: with ZERO copy!
struct AlignedBuffer {
    uint8_t* ptr = nullptr;
    size_t size_bytes = 0;

    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t nbytes) { allocate(nbytes); }
    ~AlignedBuffer() { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept : ptr(other.ptr), size_bytes(other.size_bytes) {
        other.ptr = nullptr;
        other.size_bytes = 0;
    }
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr = other.ptr;
            size_bytes = other.size_bytes;
            other.ptr = nullptr;
            other.size_bytes = 0;
        }
        return *this;
    }

    void allocate(size_t nbytes) {
        reset();
        if (nbytes == 0) return;
        // Apple Silicon page size is 16384 bytes; round up for newBufferWithBytesNoCopy
        constexpr size_t kPageSize = 16384;
        size_t aligned_size = ((nbytes + kPageSize - 1) / kPageSize) * kPageSize;
        void* p = nullptr;
        if (posix_memalign(&p, kPageSize, aligned_size) != 0 || !p) {
            throw std::runtime_error("posix_memalign failed for " + std::to_string(aligned_size) + " bytes");
        }
        std::memset(p, 0, aligned_size);
        ptr = static_cast<uint8_t*>(p);
        size_bytes = aligned_size;
    }

    void reset() {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
            size_bytes = 0;
        }
    }

    template <typename T>
    T* as() { return reinterpret_cast<T*>(ptr); }
    template <typename T>
    const T* as() const { return reinterpret_cast<const T*>(ptr); }
};

// Linear weight matrix [rows, cols] in FP16, group-32 or raw GGML K blocks
struct QuantMatrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    WeightDType dtype = WeightDType::Q4_G32;

    // If dtype == FP16: fp16_data holds [rows * cols] uint16_t
    // If dtype == Q4_G32: q4_quants holds [rows * (cols / 2)] uint8_t,
    //                     q4_scales holds [rows * (cols / 32)] uint16_t (FP16)
    AlignedBuffer data;    // Dense, packed nibbles or raw GGML blocks
    AlignedBuffer scales;  // FP16 scale or interleaved FP16 (scale,bias) for Q4_A64

    size_t memory_bytes() const {
        if (rows == 0 || cols == 0) return 0;
        if (is_k_quant(dtype)) return size_t(rows) * (cols / 256) * (dtype == WeightDType::Q4_K ? 144 : 210);
        if (dtype == WeightDType::FP16) {
            return static_cast<size_t>(rows) * cols * sizeof(uint16_t);
        } else if (dtype == WeightDType::Q8_G32) {
            return static_cast<size_t>(rows) * cols +
                   (static_cast<size_t>(rows) * (cols / Q4_GROUP_SIZE)) * sizeof(uint16_t);
        } else if (dtype == WeightDType::Q4_A32) {
            return (static_cast<size_t>(rows) * cols) / 2 +
                   (static_cast<size_t>(rows) * (cols / Q4_GROUP_SIZE)) * sizeof(uint32_t);
        }
        return (static_cast<size_t>(rows) * cols) / 2 +
               (static_cast<size_t>(rows) * (cols / Q4_GROUP_SIZE)) * sizeof(uint16_t);
    }
};

// Each 8x64 tile has 32 pairs of uint32 words. A pair holds two output
// rows at k, k+8, ... k+56 in increasing nibble order. Adjacent lanes
// consume adjacent pairs for a transposed 8x8 Metal matrix fragment.
inline size_t affine_word_index(uint32_t row, uint32_t col, uint32_t width) {
    size_t tile = size_t(row / 8) * (width / 64) + col / 64;
    uint32_t lane = ((col & 4) << 2) | ((row & 4) << 1) | ((col & 3) << 1) | ((row & 2) >> 1);
    return tile * 64 + lane * 2 + (row & 1);
}

inline size_t affine_scale_index(uint32_t row, uint32_t col, uint32_t width) {
    return (size_t(row / 8) * (width / 64) + col / 64) * 8 + row % 8;
}

inline bool uses_unpacked_row(WeightDType dtype) {
    return is_k_quant(dtype) || dtype == WeightDType::Q4_A64;
}

void unpack_weight_row(const QuantMatrix& w, uint32_t row, float* dst);

struct LayerWeights {
    AlignedBuffer attn_norm;       // [hidden_dim] float32 (or fp16; float32 for exact norm scale)
    QuantMatrix w_qkv;             // Fused [q_dim + 2*kv_dim, hidden_dim] or [q_dim + kv_dim, hidden_dim] if w_v separate
    QuantMatrix w_v;               // Optional separate [kv_dim, hidden_dim] when Wv precision differs (e.g. Q4_K_M)
    AlignedBuffer b_qkv;           // Optional [q_dim + 2*kv_dim] float32 (Qwen2.5)
    AlignedBuffer q_norm;          // Optional [head_dim] float32 (Qwen3)
    AlignedBuffer k_norm;          // Optional [head_dim] float32 (Qwen3)
    QuantMatrix w_o;               // [hidden_dim, q_dim]

    AlignedBuffer ffn_norm;        // [hidden_dim] float32
    // Fused Gate + Up: rows [0 .. inter_dim-1] = W_gate, rows [inter_dim .. 2*inter_dim-1] = W_up
    // Allows single kernel launch that reads both gate[i] and up[i] and emits SiLU(gate[i])*up[i]!
    QuantMatrix w_gate_up;         // [2 * intermediate_dim, hidden_dim]
    QuantMatrix w_down;            // [hidden_dim, intermediate_dim]
};

struct ModelWeights {
    ModelConfig config;
    QuantMatrix tok_embeddings;    // [vocab_size, hidden_dim] (FP16, Q4_G32, Q4_A32, or Q8_G32)
    std::vector<LayerWeights> layers;
    AlignedBuffer final_norm;      // [hidden_dim] float32
    QuantMatrix lm_head;           // [vocab_size, hidden_dim] (if tied, shares/aliases tok_embeddings)
    bool lm_head_tied = false;
    AlignedBuffer rope_inv_freq;   // [head_dim / 2] float32

    // Memory telemetry captured during load
    size_t load_peak_rss_bytes = 0;
    size_t load_steady_rss_bytes = 0;

    size_t total_weight_bytes() const {
        size_t total = tok_embeddings.memory_bytes() + size_t(config.hidden_dim) * sizeof(float);
        if (!lm_head_tied) total += lm_head.memory_bytes();
        for (const auto& l : layers) {
            total += l.w_qkv.memory_bytes() + l.w_v.memory_bytes() + l.w_o.memory_bytes() +
                     l.w_gate_up.memory_bytes() + l.w_down.memory_bytes() +
                     sizeof(float) * (size_t(config.hidden_dim) * 2 +
                         (l.b_qkv.ptr ? config.qkv_dim() : 0) + (l.q_norm.ptr ? 2 * config.head_dim : 0));
        }
        return total;
    }
};

}  // namespace carbon
