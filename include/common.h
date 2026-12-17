#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace carbon {

// ============================================================================
// Timing utilities
// ============================================================================
inline double now_ms() {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

inline uint64_t now_us() {
    using Clock = std::chrono::steady_clock;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count());
}

// ============================================================================
// Precision & Quantization Helpers (IEEE FP16, BF16, Group-32 INT4)
// ============================================================================
// On arm64 Apple Silicon, __fp16 provides hardware single-instruction fcvt.
inline uint16_t fp32_to_fp16(float f) {
#if defined(__ARM_NEON)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | (mant >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
#endif
}

inline float fp16_to_fp32(uint16_t bits) {
#if defined(__ARM_NEON)
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
#else
    uint32_t sign = (bits & 0x8000u) << 16;
    uint32_t exp = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
#endif
}

inline float bf16_to_fp32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t bf16_to_fp16(uint16_t bf16_bits) {
    return fp32_to_fp16(bf16_to_fp32(bf16_bits));
}

// ============================================================================
// Data Types & Hardware-Aligned Group-32 Q4 Layout (SoA)
// ============================================================================
// For maximum Metal memory bandwidth (128-bit uint4 coalesced loads),
// Q4_G32 stores a [rows, cols] matrix (cols % 32 == 0) in two 16-byte-aligned arrays:
//   - quants: [rows, cols / 2] uint8_t (16 bytes per 32 weights -> exact uint4!)
//             For block g (offset g*16 bytes), byte j in 0..15 packs:
//               low nibble  (qs[j] & 0x0F): weight[g*32 + j]      in [0..15], zero-point = 8
//               high nibble (qs[j] >> 4)  : weight[g*32 + j + 16] in [0..15], zero-point = 8
//             Matches GGUF Q4_0 nibble order so loading Q4_0 requires ZERO nibble repacking!
//   - scales: [rows, cols / 32] uint16_t (FP16 group scales d, where w_i = d * (nibble_i - 8))
enum class WeightDType : uint8_t {
    FP16 = 0,
    Q4_G32 = 1,
    FP32 = 2,
};

enum class KVDType : uint8_t {
    FP16 = 0,
    INT8 = 1,  // Symmetric INT8 per-head-token or FP16; FP16 default, INT8 2x KV capacity
};

constexpr int Q4_GROUP_SIZE = 32;
constexpr int KV_BLOCK_SIZE = 16;  // 16 tokens per paged KV physical block

// Quantize 32 float weights into 16 packed Q4_0-compatible bytes + 1 FP16 scale
inline void quantize_block_q4_32(const float* src32, uint8_t* dst_qs16, uint16_t* dst_scale_fp16) {
    float amax = 0.0f;
    float max_val = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float av = std::fabs(src32[i]);
        if (av > amax) {
            amax = av;
            max_val = src32[i];
        }
    }
    const float d = max_val / -8.0f;
    *dst_scale_fp16 = fp32_to_fp16(d);
    const float d_round = fp16_to_fp32(*dst_scale_fp16);
    const float id_round = (d_round != 0.0f) ? (1.0f / d_round) : 0.0f;

    for (int j = 0; j < 16; ++j) {
        float x0 = src32[j] * id_round;
        float x1 = src32[j + 16] * id_round;
        int xi0 = std::clamp(static_cast<int>(std::round(x0)) + 8, 0, 15);
        int xi1 = std::clamp(static_cast<int>(std::round(x1)) + 8, 0, 15);
        dst_qs16[j] = static_cast<uint8_t>((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
    }
}

inline void dequantize_block_q4_32(const uint8_t* qs16, uint16_t scale_fp16, float* dst32) {
    const float d = fp16_to_fp32(scale_fp16);
    for (int j = 0; j < 16; ++j) {
        const int v0 = (qs16[j] & 0x0F) - 8;
        const int v1 = (qs16[j] >> 4) - 8;
        dst32[j] = static_cast<float>(v0) * d;
        dst32[j + 16] = static_cast<float>(v1) * d;
    }
}

// ============================================================================
// Minimal Fast JSON Value / Parser / Serializer (for Safetensors, HF Config, OpenAI API)
// ============================================================================
struct JsonValue {
    enum Type { NUL, BOOL, NUMBER, STRING, ARRAY, OBJECT } type = NUL;
    bool b_val = false;
    double n_val = 0.0;
    int64_t i_val = 0;
    bool is_int = false;
    std::string s_val;
    std::vector<JsonValue> arr_val;
    std::unordered_map<std::string, JsonValue> obj_val;

    bool is_null() const { return type == NUL; }
    bool is_bool() const { return type == BOOL; }
    bool is_number() const { return type == NUMBER; }
    bool is_string() const { return type == STRING; }
    bool is_array() const { return type == ARRAY; }
    bool is_object() const { return type == OBJECT; }

    bool has(const std::string& k) const {
        return type == OBJECT && obj_val.find(k) != obj_val.end();
    }

    const JsonValue& operator[](const std::string& k) const {
        static const JsonValue kNull;
        if (type != OBJECT) return kNull;
        auto it = obj_val.find(k);
        return (it != obj_val.end()) ? it->second : kNull;
    }

    const JsonValue& operator[](size_t idx) const {
        static const JsonValue kNull;
        if (type != ARRAY || idx >= arr_val.size()) return kNull;
        return arr_val[idx];
    }

    size_t size() const {
        if (type == ARRAY) return arr_val.size();
        if (type == OBJECT) return obj_val.size();
        return 0;
    }

    std::string as_string(const std::string& def = "") const {
        return (type == STRING) ? s_val : def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (type == NUMBER) return is_int ? i_val : static_cast<int64_t>(n_val);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type == NUMBER) return n_val;
        return def;
    }
    bool as_bool(bool def = false) const {
        return (type == BOOL) ? b_val : def;
    }
};

JsonValue parse_json(std::string_view src);
std::string json_escape(std::string_view s);

}  // namespace carbon
