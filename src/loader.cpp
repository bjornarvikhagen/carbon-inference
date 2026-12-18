#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <fstream>
#include <random>
#include <sstream>
#include <thread>

#include "loader.h"

namespace carbon {

namespace {

struct MmapFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
    int fd = -1;

    MmapFile() = default;
    explicit MmapFile(const std::string& path) { open_file(path); }
    ~MmapFile() { close_file(); }

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;
    MmapFile(MmapFile&& o) noexcept : data(o.data), size(o.size), fd(o.fd) {
        o.data = nullptr;
        o.size = 0;
        o.fd = -1;
    }

    void open_file(const std::string& path) {
        close_file();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Failed to open model file: " + path);
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            fd = -1;
            throw std::runtime_error("Invalid or empty file: " + path);
        }
        size = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            fd = -1;
            throw std::runtime_error("mmap failed for file: " + path);
        }
        data = static_cast<const uint8_t*>(p);
    }

    void close_file() {
        if (data && size > 0) {
            ::munmap(const_cast<uint8_t*>(data), size);
        }
        if (fd >= 0) {
            ::close(fd);
        }
        data = nullptr;
        size = 0;
        fd = -1;
    }
};

// Parallel row worker utility
template <typename Fn>
void parallel_rows(uint32_t total_rows, int num_threads, const Fn& fn) {
    int nt = std::max(1, std::min(num_threads, static_cast<int>(total_rows)));
    if (nt <= 1) {
        for (uint32_t r = 0; r < total_rows; ++r) fn(r);
        return;
    }
    std::atomic<uint32_t> next_r{0};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        threads.emplace_back([&]() {
            while (true) {
                uint32_t r = next_r.fetch_add(16, std::memory_order_relaxed);
                if (r >= total_rows) break;
                uint32_t r_end = std::min(total_rows, r + 16);
                for (uint32_t i = r; i < r_end; ++i) fn(i);
            }
        });
    }
    for (auto& th : threads) th.join();
}

// ============================================================================
// GGML Tensor Types & Dequantization Helpers (F32, F16, Q4_0, Q8_0, Q4_K, Q6_K, BF16)
// ============================================================================
enum GGMLType : uint32_t {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_BF16 = 30,
};

size_t ggml_row_bytes(GGMLType type, uint32_t cols) {
    if (!cols || ((type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) && cols % 256) ||
        ((type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) && cols % 32))
        throw std::runtime_error("Invalid GGML row width for block type");
    switch (type) {
        case GGML_TYPE_F32: return static_cast<size_t>(cols) * 4;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16: return static_cast<size_t>(cols) * 2;
        case GGML_TYPE_Q4_0: return (static_cast<size_t>(cols) / 32) * 18;
        case GGML_TYPE_Q8_0: return (static_cast<size_t>(cols) / 32) * 34;
        case GGML_TYPE_Q4_K: return (static_cast<size_t>(cols) / 256) * 144;
        case GGML_TYPE_Q6_K: return (static_cast<size_t>(cols) / 256) * 210;
        default:
            throw std::runtime_error("Unsupported GGML quantization type id: " +
                                     std::to_string(static_cast<uint32_t>(type)));
    }
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

void dequantize_ggml_row_to_fp32(const uint8_t* src, GGMLType type, uint32_t cols, float* dst) {
    switch (type) {
        case GGML_TYPE_F32: {
            std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
            break;
        }
        case GGML_TYPE_F16: {
            for (uint32_t i = 0; i < cols; ++i) {
                uint16_t h;
                std::memcpy(&h, src+2*i, sizeof(h));
                dst[i] = fp16_to_fp32(h);
            }
            break;
        }
        case GGML_TYPE_BF16: {
            for (uint32_t i = 0; i < cols; ++i) {
                uint16_t b;
                std::memcpy(&b, src+2*i, sizeof(b));
                dst[i] = bf16_to_fp32(b);
            }
            break;
        }
        case GGML_TYPE_Q4_0: {
            const uint32_t nb = cols / 32;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 18;
                uint16_t d_bits;
                std::memcpy(&d_bits, blk, 2);
                dequantize_block_q4_32(blk + 2, d_bits, dst + b * 32);
            }
            break;
        }
        case GGML_TYPE_Q8_0: {
            const uint32_t nb = cols / 32;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 34;
                uint16_t d_bits;
                std::memcpy(&d_bits, blk, 2);
                float d = fp16_to_fp32(d_bits);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) {
                    dst[b * 32 + j] = static_cast<float>(qs[j]) * d;
                }
            }
            break;
        }
        case GGML_TYPE_Q4_K: {
            const uint32_t nb = cols / 256;
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + i * 144;
                uint16_t d_bits, dmin_bits;
                std::memcpy(&d_bits, blk, 2);
                std::memcpy(&dmin_bits, blk + 2, 2);
                const float d = fp16_to_fp32(d_bits);
                const float min = fp16_to_fp32(dmin_bits);
                const uint8_t* scales = blk + 4;
                const uint8_t* q = blk + 16;
                float* y = dst + i * 256;

                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc;
                    const float m1 = min * m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc;
                    const float m2 = min * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            break;
        }
        case GGML_TYPE_Q6_K: {
            const uint32_t nb = cols / 256;
            for (uint32_t i = 0; i < nb; ++i) {
                const uint8_t* blk = src + i * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t d_bits;
                std::memcpy(&d_bits, blk + 208, 2);
                const float d = fp16_to_fp32(d_bits);
                float* y = dst + i * 256;

                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l + 0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            break;
        }
    }
}

void allocate_quant_matrix(QuantMatrix& m, uint32_t rows, uint32_t cols, WeightDType dtype) {
    if (!rows || !cols) throw std::runtime_error("Empty weight matrix");
    if (dtype == WeightDType::AUTO) dtype = WeightDType::FP16;
    m.rows = rows;
    m.cols = cols;
    m.dtype = dtype;
    if (dtype == WeightDType::Q4_A64) {
        if (rows % 8 || cols % 64) throw std::runtime_error("Affine Q4 needs complete 8x64 tiles");
        m.data.allocate(size_t(rows) * cols / 2);
        m.scales.allocate(size_t(rows) * cols / 64 * 4);
    } else if (is_k_quant(dtype)) {
        if (cols % 256) throw std::runtime_error("K quant requires complete blocks of 256");
        m.data.allocate(m.memory_bytes());
        m.scales.reset();
    } else if (dtype == WeightDType::FP16) {
        m.data.allocate(static_cast<size_t>(rows) * cols * sizeof(uint16_t));
        m.scales.reset();
    } else {
        if (dtype != WeightDType::Q4_G32) throw std::runtime_error("Unsupported weight format");
        if (cols % 32 != 0) {
            throw std::runtime_error("Q4_G32 requires cols % 32 == 0, got cols=" + std::to_string(cols));
        }
        m.data.allocate((static_cast<size_t>(rows) * cols) / 2);
        m.scales.allocate(static_cast<size_t>(rows) * (cols / 32) * sizeof(uint16_t));
    }
}

// Pack a slice of rows [dst_row_offset .. dst_row_offset + rows) into an already-allocated QuantMatrix
void pack_ggml_into_quant_matrix(
    QuantMatrix& dst,
    uint32_t dst_row_offset,
    const uint8_t* src_bytes,
    GGMLType src_type,
    uint32_t rows,
    uint32_t cols,
    int num_threads) {
    const size_t src_stride = ggml_row_bytes(src_type, cols);

    if (is_k_quant(dst.dtype)) {
        if (uint32_t(src_type) != uint32_t(dst.dtype)) throw std::runtime_error("Incompatible K block");
        std::memcpy(dst.data.ptr + dst_row_offset * src_stride, src_bytes, rows * src_stride);
        return;
    }

    // Zero-repack ultra-fast path when loading Q4_0 directly into Q4_G32!
    if (src_type == GGML_TYPE_Q4_0 && dst.dtype == WeightDType::Q4_G32) {
        const uint32_t nb = cols / 32;
        parallel_rows(rows, num_threads, [&](uint32_t r) {
            const uint8_t* srow = src_bytes + static_cast<size_t>(r) * src_stride;
            uint8_t* q_dst = dst.data.as<uint8_t>() + static_cast<size_t>(dst_row_offset + r) * (cols / 2);
            uint16_t* d_dst = dst.scales.as<uint16_t>() + static_cast<size_t>(dst_row_offset + r) * nb;
            for (uint32_t b = 0; b < nb; ++b) {
                std::memcpy(&d_dst[b], srow + b * 18, 2);
                std::memcpy(q_dst + b * 16, srow + b * 18 + 2, 16);
            }
        });
        return;
    }

    // Fast path for F16 -> FP16
    if (src_type == GGML_TYPE_F16 && dst.dtype == WeightDType::FP16) {
        std::memcpy(dst.data.as<uint16_t>() + static_cast<size_t>(dst_row_offset) * cols,
                    src_bytes, static_cast<size_t>(rows) * cols * sizeof(uint16_t));
        return;
    }

    parallel_rows(rows, num_threads, [&](uint32_t r) {
        std::vector<float> tmp(cols);
        const uint8_t* srow = src_bytes + static_cast<size_t>(r) * src_stride;
        dequantize_ggml_row_to_fp32(srow, src_type, cols, tmp.data());

        const uint32_t dr = dst_row_offset + r;
        if (dst.dtype == WeightDType::FP16) {
            uint16_t* h_dst = dst.data.as<uint16_t>() + static_cast<size_t>(dr) * cols;
            for (uint32_t c = 0; c < cols; ++c) h_dst[c] = fp32_to_fp16(tmp[c]);
        } else {
            const uint32_t nb = cols / 32;
            uint8_t* q_dst = dst.data.as<uint8_t>() + static_cast<size_t>(dr) * (cols / 2);
            uint16_t* d_dst = dst.scales.as<uint16_t>() + static_cast<size_t>(dr) * nb;
            for (uint32_t b = 0; b < nb; ++b) {
                quantize_block_q4_32(tmp.data() + b * 32, q_dst + b * 16, &d_dst[b]);
            }
        }
    });
}

// ============================================================================
// GGUF v2/v3 Binary Reader
// ============================================================================
enum GGUFValueType : uint32_t {
    GGUF_VAL_UINT8 = 0,
    GGUF_VAL_INT8 = 1,
    GGUF_VAL_UINT16 = 2,
    GGUF_VAL_INT16 = 3,
    GGUF_VAL_UINT32 = 4,
    GGUF_VAL_INT32 = 5,
    GGUF_VAL_FLOAT32 = 6,
    GGUF_VAL_BOOL = 7,
    GGUF_VAL_STRING = 8,
    GGUF_VAL_ARRAY = 9,
    GGUF_VAL_UINT64 = 10,
    GGUF_VAL_INT64 = 11,
    GGUF_VAL_FLOAT64 = 12,
};

struct GGUFMetaVal {
    GGUFValueType type = GGUF_VAL_UINT32;
    int64_t i_val = 0;
    double f_val = 0.0;
    std::string s_val;
    std::vector<std::string> s_arr;
    std::vector<float> f_arr;
    std::vector<int64_t> i_arr;
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4]{1, 1, 1, 1};
    GGMLType type = GGML_TYPE_F16;
    uint64_t offset = 0;
};

class BinaryCursor {
public:
    BinaryCursor(const uint8_t* p, size_t len) : base_(p), len_(len) {}

    template <typename T>
    T read() {
        if (pos_ + sizeof(T) > len_) throw std::runtime_error("GGUF truncated read");
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::string read_string() {
        uint64_t slen = read<uint64_t>();
        if (pos_ + slen > len_) throw std::runtime_error("GGUF string out of bounds");
        std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(slen));
        pos_ += static_cast<size_t>(slen);
        return s;
    }

    GGUFMetaVal read_meta_val(GGUFValueType t) {
        GGUFMetaVal v;
        v.type = t;
        switch (t) {
            case GGUF_VAL_UINT8: v.i_val = read<uint8_t>(); v.f_val = static_cast<double>(v.i_val); break;
            case GGUF_VAL_INT8: v.i_val = read<int8_t>(); v.f_val = static_cast<double>(v.i_val); break;
            case GGUF_VAL_UINT16: v.i_val = read<uint16_t>(); v.f_val = static_cast<double>(v.i_val); break;
            case GGUF_VAL_INT16: v.i_val = read<int16_t>(); v.f_val = static_cast<double>(v.i_val); break;
            case GGUF_VAL_UINT32: v.i_val = read<uint32_t>(); v.f_val = static_cast<double>(v.i_val); break;
            case GGUF_VAL_INT32: v.i_val = read<int32_t>(); v.f_val = static_cast<double>(v.i_val); break;
            case GGUF_VAL_UINT64: v.i_val = static_cast<int64_t>(read<uint64_t>()); v.f_val = static_cast<double>(v.i_val); break;
            case GGUF_VAL_INT64: v.i_val = read<int64_t>(); v.f_val = static_cast<double>(v.i_val); break;
            case GGUF_VAL_FLOAT32: v.f_val = read<float>(); v.i_val = static_cast<int64_t>(v.f_val); break;
            case GGUF_VAL_FLOAT64: v.f_val = read<double>(); v.i_val = static_cast<int64_t>(v.f_val); break;
            case GGUF_VAL_BOOL: v.i_val = read<uint8_t>() ? 1 : 0; break;
            case GGUF_VAL_STRING: v.s_val = read_string(); break;
            case GGUF_VAL_ARRAY: {
                auto elem_t = static_cast<GGUFValueType>(read<uint32_t>());
                uint64_t count = read<uint64_t>();
                if (elem_t == GGUF_VAL_STRING) {
                    v.s_arr.reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) v.s_arr.push_back(read_string());
                } else if (elem_t == GGUF_VAL_FLOAT32 || elem_t == GGUF_VAL_FLOAT64) {
                    v.f_arr.reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) {
                        v.f_arr.push_back(static_cast<float>(read_meta_val(elem_t).f_val));
                    }
                } else {
                    v.i_arr.reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) {
                        v.i_arr.push_back(read_meta_val(elem_t).i_val);
                    }
                }
                break;
            }
            default:
                throw std::runtime_error("Unknown GGUF KV value type: " + std::to_string(static_cast<uint32_t>(t)));
        }
        return v;
    }

    size_t pos() const { return pos_; }

private:
    const uint8_t* base_ = nullptr;
    size_t len_ = 0;
    size_t pos_ = 0;
};

}  // namespace

void unpack_weight_row(const QuantMatrix& w, uint32_t row, float* dst) {
    if (w.dtype == WeightDType::Q4_A64 && row < w.rows) {
        for (uint32_t k = 0; k < w.cols; ++k) {
            auto affine = w.scales.as<uint16_t>() + 2 * affine_scale_index(row,k,w.cols);
            uint32_t packed = w.data.as<uint32_t>()[affine_word_index(row,k,w.cols)];
            float q = (packed >> (4 * ((k / 8) % 8))) & 15;
            dst[k] = q * fp16_to_fp32(affine[0]) + fp16_to_fp32(affine[1]);
        }
        return;
    }
    if (!is_k_quant(w.dtype) || row >= w.rows) throw std::runtime_error("Invalid K block row");
    auto type = static_cast<GGMLType>(w.dtype);
    dequantize_ggml_row_to_fp32(w.data.ptr + row * ggml_row_bytes(type, w.cols), type, w.cols, dst);
}

void ModelLoader::load(
    const std::string& model_path,
    ModelWeights& out_weights,
    Tokenizer& out_tokenizer,
    const LoadOptions& opts) {
    struct stat st{};
    if (::stat(model_path.c_str(), &st) != 0) {
        throw std::runtime_error("Model path does not exist: " + model_path);
    }
    if (S_ISDIR(st.st_mode)) {
        load_safetensors_dir(model_path, out_weights, out_tokenizer, opts);
    } else {
        load_gguf(model_path, out_weights, out_tokenizer, opts);
    }
    const auto mem = get_process_memory();
    out_weights.load_peak_rss_bytes = mem.peak_rss_bytes;
    out_weights.load_steady_rss_bytes = mem.rss_bytes;
}

void ModelLoader::load_gguf(
    const std::string& gguf_path,
    ModelWeights& out_weights,
    Tokenizer& out_tokenizer,
    const LoadOptions& opts) {
    const double t0 = now_ms();
    MmapFile mf(gguf_path);
    BinaryCursor cur(mf.data, mf.size);

    uint32_t magic = cur.read<uint32_t>();
    if (magic != 0x46554747u) { // "GGUF" little-endian
        throw std::runtime_error("Invalid GGUF magic header in: " + gguf_path);
    }
    uint32_t version = cur.read<uint32_t>();
    if (version < 2 || version > 3) {
        throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version));
    }
    uint64_t n_tensors = cur.read<uint64_t>();
    uint64_t n_kv = cur.read<uint64_t>();

    std::unordered_map<std::string, GGUFMetaVal> kv;
    kv.reserve(static_cast<size_t>(n_kv));
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = cur.read_string();
        auto vt = static_cast<GGUFValueType>(cur.read<uint32_t>());
        kv.emplace(std::move(key), cur.read_meta_val(vt));
    }

    std::unordered_map<std::string, GGUFTensorInfo> tensors;
    tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GGUFTensorInfo ti;
        ti.name = cur.read_string();
        ti.n_dims = cur.read<uint32_t>();
        if (!ti.n_dims || ti.n_dims > 4) throw std::runtime_error("Invalid GGUF tensor rank");
        for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) {
            ti.ne[d] = cur.read<uint64_t>();
        }
        ti.type = static_cast<GGMLType>(cur.read<uint32_t>());
        ti.offset = cur.read<uint64_t>();
        tensors.emplace(ti.name, ti);
    }

    size_t alignment = 32;
    if (auto it = kv.find("general.alignment"); it != kv.end() && it->second.i_val > 0) {
        alignment = static_cast<size_t>(it->second.i_val);
    }
    const size_t data_base = ((cur.pos() + alignment - 1) / alignment) * alignment;

    // Extract ModelConfig
    ModelConfig& cfg = out_weights.config;
    cfg.arch = kv.count("general.architecture") ? kv["general.architecture"].s_val : "llama";
    cfg.model_name = kv.count("general.name") ? kv["general.name"].s_val : gguf_path;
    const std::string pfx = cfg.arch + ".";

    auto get_u32 = [&](const std::string& suffix, uint32_t def) -> uint32_t {
        auto it = kv.find(pfx + suffix);
        return (it != kv.end()) ? static_cast<uint32_t>(it->second.i_val) : def;
    };
    auto get_f32 = [&](const std::string& suffix, float def) -> float {
        auto it = kv.find(pfx + suffix);
        return (it != kv.end()) ? static_cast<float>(it->second.f_val) : def;
    };

    cfg.hidden_dim = get_u32("embedding_length", 2048);
    cfg.intermediate_dim = get_u32("feed_forward_length", 5632);
    cfg.num_layers = get_u32("block_count", 22);
    cfg.num_q_heads = get_u32("attention.head_count", 32);
    cfg.num_kv_heads = get_u32("attention.head_count_kv", cfg.num_q_heads);
    if (!cfg.num_q_heads || !cfg.num_kv_heads || cfg.num_q_heads % cfg.num_kv_heads)
        throw std::runtime_error("Invalid GGUF attention head counts");
    cfg.head_dim = get_u32("attention.key_length", cfg.hidden_dim / std::max(1u, cfg.num_q_heads));
    cfg.max_seq_len = get_u32("context_length", 8192);
    if (opts.max_seq_len_override > 0) cfg.max_seq_len = opts.max_seq_len_override;
    cfg.rms_norm_eps = get_f32("attention.layer_norm_rms_epsilon", 1e-5f);
    cfg.rope_theta = get_f32("rope.freq_base", (cfg.arch.find("qwen") != std::string::npos) ? 1000000.0f : 500000.0f);

    // GGUF Llama uses interleaved RoPE pairs; GGUF Qwen2/Qwen3 uses NeoX half-split RoPE!
    cfg.rope_is_neox = (cfg.arch.find("qwen") != std::string::npos);

    const auto& emb_ti = tensors.at("token_embd.weight");
    cfg.vocab_size = static_cast<uint32_t>(emb_ti.ne[1]);
    // Verify head_dim against blk.0.attn_q.weight in case key_length metadata was omitted
    if (tensors.count("blk.0.attn_q.weight")) {
        uint32_t q_rows = static_cast<uint32_t>(tensors.at("blk.0.attn_q.weight").ne[1]);
        cfg.head_dim = q_rows / cfg.num_q_heads;
    }
    cfg.has_qkv_bias = tensors.count("blk.0.attn_q.bias") > 0;
    cfg.has_qk_norm = tensors.count("blk.0.attn_q_norm.weight") > 0;
    cfg.tie_word_embeddings = (tensors.count("output.weight") == 0);

    // Tokenizer from GGUF metadata
    int32_t bos_id = kv.count("tokenizer.ggml.bos_token_id")
                         ? static_cast<int32_t>(kv["tokenizer.ggml.bos_token_id"].i_val)
                         : 1;
    int32_t eos_id = kv.count("tokenizer.ggml.eos_token_id")
                         ? static_cast<int32_t>(kv["tokenizer.ggml.eos_token_id"].i_val)
                         : 2;
    cfg.bos_token_id = bos_id;
    cfg.eos_token_id = eos_id;

    if (kv.count("tokenizer.ggml.tokens") && !kv["tokenizer.ggml.tokens"].s_arr.empty()) {
        std::string tok_model = kv.count("tokenizer.ggml.model") ? kv["tokenizer.ggml.model"].s_val : "gpt2";
        bool is_gpt2 = (tok_model == "gpt2");
        std::string chat_tmpl = kv.count("tokenizer.chat_template") ? kv["tokenizer.chat_template"].s_val : "";
        std::string pre_tok = kv.count("tokenizer.ggml.pre") ? kv["tokenizer.ggml.pre"].s_val : "";
        bool add_bos = kv.count("tokenizer.ggml.add_bos_token")
                           ? (kv["tokenizer.ggml.add_bos_token"].i_val != 0)
                           : (cfg.arch.find("qwen") == std::string::npos);
        std::vector<int32_t> tok_types;
        if (kv.count("tokenizer.ggml.token_type")) {
            const auto& arr = kv["tokenizer.ggml.token_type"].i_arr;
            tok_types.reserve(arr.size());
            for (int64_t t : arr) tok_types.push_back(static_cast<int32_t>(t));
        }
        out_tokenizer.init_from_vocab(
            kv["tokenizer.ggml.tokens"].s_arr,
            kv.count("tokenizer.ggml.scores") ? kv["tokenizer.ggml.scores"].f_arr : std::vector<float>{},
            kv.count("tokenizer.ggml.merges") ? kv["tokenizer.ggml.merges"].s_arr : std::vector<std::string>{},
            bos_id,
            eos_id,
            is_gpt2,
            chat_tmpl,
            std::move(tok_types),
            pre_tok,
            add_bos);
    } else {
        out_tokenizer.init_synthetic(cfg.vocab_size);
    }

    auto format = [&](std::initializer_list<GGMLType> types) {
        if (opts.target_dtype != WeightDType::AUTO) {
            if (opts.target_dtype != WeightDType::Q4_G32 && opts.target_dtype != WeightDType::FP16)
                throw std::runtime_error("Use AUTO for native K blocks");
            return opts.target_dtype;
        }
        // A fused projection has a single row stride. Never down-quantize its higher precision rows.
        for (auto t : types) if (t != *types.begin()) return WeightDType::FP16;
        switch (*types.begin()) {
            case GGML_TYPE_Q4_0: return WeightDType::Q4_G32;
            case GGML_TYPE_Q4_K: return WeightDType::Q4_K;
            case GGML_TYPE_Q6_K: return WeightDType::Q6_K;
            default: return WeightDType::FP16;
        }
    };
    auto tensor_ptr = [&](const GGUFTensorInfo& ti, uint32_t cols, uint32_t rows = 1) {
        auto stride = ggml_row_bytes(ti.type, cols);
        if (ti.ne[0] != cols || ti.ne[1] != rows || ti.n_dims > 2 ||
            data_base > mf.size || ti.offset > mf.size - data_base ||
            rows > (mf.size - data_base - ti.offset) / stride)
            throw std::runtime_error("Invalid GGUF shape or extent: " + ti.name);
        return mf.data + data_base + ti.offset;
    };

    auto load_1d_fp32 = [&](const std::string& name, AlignedBuffer& dst, uint32_t expected_len) {
        const auto& ti = tensors.at(name);
        dst.allocate(static_cast<size_t>(expected_len) * sizeof(float));
        dequantize_ggml_row_to_fp32(tensor_ptr(ti, expected_len), ti.type, expected_len, dst.as<float>());
    };

    // RoPE inv_freq
    auto inv_freq_vec = cfg.compute_rope_inv_freq();
    out_weights.rope_inv_freq.allocate(inv_freq_vec.size() * sizeof(float));
    std::memcpy(out_weights.rope_inv_freq.ptr, inv_freq_vec.data(), inv_freq_vec.size() * sizeof(float));

    // Global weights
    allocate_quant_matrix(out_weights.tok_embeddings, cfg.vocab_size, cfg.hidden_dim, format({emb_ti.type}));
    pack_ggml_into_quant_matrix(out_weights.tok_embeddings, 0, tensor_ptr(emb_ti, cfg.hidden_dim, cfg.vocab_size), emb_ti.type,
                                cfg.vocab_size, cfg.hidden_dim, opts.num_threads);

    load_1d_fp32("output_norm.weight", out_weights.final_norm, cfg.hidden_dim);

    if (cfg.tie_word_embeddings) {
        out_weights.lm_head_tied = true;
    } else {
        out_weights.lm_head_tied = false;
        const auto& out_ti = tensors.at("output.weight");
        allocate_quant_matrix(out_weights.lm_head, cfg.vocab_size, cfg.hidden_dim, format({out_ti.type}));
        pack_ggml_into_quant_matrix(out_weights.lm_head, 0, tensor_ptr(out_ti, cfg.hidden_dim, cfg.vocab_size), out_ti.type,
                                    cfg.vocab_size, cfg.hidden_dim, opts.num_threads);
    }

    // Per-layer weights with automatic QKV & Gate+Up fusion
    out_weights.layers.clear();
    out_weights.layers.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        auto& lw = out_weights.layers[l];
        const std::string lp = "blk." + std::to_string(l) + ".";

        load_1d_fp32(lp + "attn_norm.weight", lw.attn_norm, cfg.hidden_dim);
        load_1d_fp32(lp + "ffn_norm.weight", lw.ffn_norm, cfg.hidden_dim);

        // Fuse [Wq; Wk; Wv] -> w_qkv [q_dim + 2*kv_dim, hidden_dim]
        const auto& tq = tensors.at(lp + "attn_q.weight");
        const auto& tk = tensors.at(lp + "attn_k.weight");
        const auto& tv = tensors.at(lp + "attn_v.weight");
        // Q4_K_M often promotes only V to Q6_K. Preserve the original
        // blocks instead of expanding the whole QKV matrix to FP16.
        const bool split_v = opts.target_dtype == WeightDType::AUTO && tq.type == tk.type &&
                             tq.type == GGML_TYPE_Q4_K && tv.type == GGML_TYPE_Q6_K;
        allocate_quant_matrix(lw.w_qkv, split_v ? cfg.q_dim()+cfg.kv_dim() : cfg.qkv_dim(),
                              cfg.hidden_dim, split_v ? WeightDType::Q4_K : format({tq.type, tk.type, tv.type}));
        pack_ggml_into_quant_matrix(lw.w_qkv, 0, tensor_ptr(tq, cfg.hidden_dim, cfg.q_dim()), tq.type, cfg.q_dim(), cfg.hidden_dim, opts.num_threads);
        pack_ggml_into_quant_matrix(lw.w_qkv, cfg.q_dim(), tensor_ptr(tk, cfg.hidden_dim, cfg.kv_dim()), tk.type, cfg.kv_dim(), cfg.hidden_dim, opts.num_threads);
        if (split_v) allocate_quant_matrix(lw.w_v, cfg.kv_dim(), cfg.hidden_dim, WeightDType::Q6_K);
        pack_ggml_into_quant_matrix(split_v ? lw.w_v : lw.w_qkv, split_v ? 0 : cfg.q_dim()+cfg.kv_dim(),
                                   tensor_ptr(tv, cfg.hidden_dim, cfg.kv_dim()), tv.type, cfg.kv_dim(),
                                   cfg.hidden_dim, opts.num_threads);

        if (cfg.has_qkv_bias) {
            lw.b_qkv.allocate(static_cast<size_t>(cfg.qkv_dim()) * sizeof(float));
            float* bp = lw.b_qkv.as<float>();
            const auto& bq = tensors.at(lp + "attn_q.bias");
            const auto& bk = tensors.at(lp + "attn_k.bias");
            const auto& bv = tensors.at(lp + "attn_v.bias");
            dequantize_ggml_row_to_fp32(tensor_ptr(bq, cfg.q_dim()), bq.type, cfg.q_dim(), bp);
            dequantize_ggml_row_to_fp32(tensor_ptr(bk, cfg.kv_dim()), bk.type, cfg.kv_dim(), bp + cfg.q_dim());
            dequantize_ggml_row_to_fp32(tensor_ptr(bv, cfg.kv_dim()), bv.type, cfg.kv_dim(), bp + cfg.q_dim() + cfg.kv_dim());
        }

        if (cfg.has_qk_norm) {
            load_1d_fp32(lp + "attn_q_norm.weight", lw.q_norm, cfg.head_dim);
            load_1d_fp32(lp + "attn_k_norm.weight", lw.k_norm, cfg.head_dim);
        }

        const auto& to = tensors.at(lp + "attn_output.weight");
        allocate_quant_matrix(lw.w_o, cfg.hidden_dim, cfg.q_dim(), format({to.type}));
        pack_ggml_into_quant_matrix(lw.w_o, 0, tensor_ptr(to, cfg.q_dim(), cfg.hidden_dim), to.type, cfg.hidden_dim, cfg.q_dim(), opts.num_threads);

        // Fuse [Wgate; Wup] -> w_gate_up [2 * inter_dim, hidden_dim]
        const auto& tg = tensors.at(lp + "ffn_gate.weight");
        const auto& tu = tensors.at(lp + "ffn_up.weight");
        allocate_quant_matrix(lw.w_gate_up, 2 * cfg.intermediate_dim, cfg.hidden_dim, format({tg.type, tu.type}));
        pack_ggml_into_quant_matrix(lw.w_gate_up, 0, tensor_ptr(tg, cfg.hidden_dim, cfg.intermediate_dim), tg.type, cfg.intermediate_dim, cfg.hidden_dim, opts.num_threads);
        pack_ggml_into_quant_matrix(lw.w_gate_up, cfg.intermediate_dim, tensor_ptr(tu, cfg.hidden_dim, cfg.intermediate_dim), tu.type, cfg.intermediate_dim, cfg.hidden_dim, opts.num_threads);

        const auto& td = tensors.at(lp + "ffn_down.weight");
        allocate_quant_matrix(lw.w_down, cfg.hidden_dim, cfg.intermediate_dim, format({td.type}));
        pack_ggml_into_quant_matrix(lw.w_down, 0, tensor_ptr(td, cfg.intermediate_dim, cfg.hidden_dim), td.type, cfg.hidden_dim, cfg.intermediate_dim, opts.num_threads);
    }

    if (opts.verbose) {
        std::fprintf(stderr,
                     "[Loader] Loaded GGUF '%s' (%s, %u layers, hidden=%u, heads=%u/%u, vocab=%u, %.1f MB) in %.1f ms\n",
                     gguf_path.c_str(), cfg.arch.c_str(), cfg.num_layers, cfg.hidden_dim,
                     cfg.num_q_heads, cfg.num_kv_heads, cfg.vocab_size,
                     static_cast<double>(out_weights.total_weight_bytes()) / (1024.0 * 1024.0),
                     now_ms() - t0);
    }
}

// ============================================================================
// HuggingFace Safetensors Directory Loader
// ============================================================================
void ModelLoader::load_safetensors_dir(
    const std::string& dir_path,
    ModelWeights& out_weights,
    Tokenizer& out_tokenizer,
    const LoadOptions& opts) {
    if (opts.target_dtype != WeightDType::AUTO && opts.target_dtype != WeightDType::FP16 &&
        opts.target_dtype != WeightDType::Q4_G32)
        throw std::runtime_error("Safetensors supports AUTO, FP16 or Q4_G32");
    const double t0 = now_ms();
    const std::string base = (!dir_path.empty() && dir_path.back() == '/')
                                 ? dir_path.substr(0, dir_path.size() - 1)
                                 : dir_path;

    std::ifstream cfg_ifs(base + "/config.json");
    if (!cfg_ifs) {
        throw std::runtime_error("Missing config.json in HuggingFace directory: " + base);
    }
    std::ostringstream cfg_ss;
    cfg_ss << cfg_ifs.rdbuf();
    JsonValue jcfg = parse_json(cfg_ss.str());

    ModelConfig& cfg = out_weights.config;
    cfg.arch = jcfg["model_type"].as_string("llama");
    cfg.model_name = base;
    cfg.vocab_size = static_cast<uint32_t>(jcfg["vocab_size"].as_int(32000));
    cfg.hidden_dim = static_cast<uint32_t>(jcfg["hidden_size"].as_int(2048));
    cfg.intermediate_dim = static_cast<uint32_t>(jcfg["intermediate_size"].as_int(5632));
    cfg.num_layers = static_cast<uint32_t>(jcfg["num_hidden_layers"].as_int(22));
    cfg.num_q_heads = static_cast<uint32_t>(jcfg["num_attention_heads"].as_int(32));
    cfg.num_kv_heads = static_cast<uint32_t>(jcfg["num_key_value_heads"].as_int(cfg.num_q_heads));
    if (!cfg.num_q_heads || !cfg.num_kv_heads || cfg.num_q_heads % cfg.num_kv_heads)
        throw std::runtime_error("Invalid Safetensors attention head counts");
    cfg.head_dim = static_cast<uint32_t>(jcfg["head_dim"].as_int(cfg.hidden_dim / cfg.num_q_heads));
    cfg.max_seq_len = static_cast<uint32_t>(jcfg["max_position_embeddings"].as_int(8192));
    if (opts.max_seq_len_override > 0) cfg.max_seq_len = opts.max_seq_len_override;
    cfg.rms_norm_eps = static_cast<float>(jcfg["rms_norm_eps"].as_double(1e-5));
    cfg.rope_theta = static_cast<float>(jcfg["rope_theta"].as_double(500000.0));
    cfg.rope_is_neox = true; // All HF Llama/Qwen Safetensors use NeoX rotate_half!
    cfg.tie_word_embeddings = jcfg["tie_word_embeddings"].as_bool(false);

    if (jcfg["rope_scaling"].is_object() &&
        jcfg["rope_scaling"]["rope_type"].as_string() == "llama3") {
        cfg.has_llama3_rope_scaling = true;
        cfg.rope_scale_factor = static_cast<float>(jcfg["rope_scaling"]["factor"].as_double(8.0));
        cfg.rope_low_freq_factor = static_cast<float>(jcfg["rope_scaling"]["low_freq_factor"].as_double(1.0));
        cfg.rope_high_freq_factor = static_cast<float>(jcfg["rope_scaling"]["high_freq_factor"].as_double(4.0));
        cfg.rope_orig_max_pos = static_cast<uint32_t>(
            jcfg["rope_scaling"]["original_max_position_embeddings"].as_int(8192));
    }

    if (!out_tokenizer.load_hf_json(base + "/tokenizer.json")) {
        out_tokenizer.init_synthetic(cfg.vocab_size);
    }

    const auto& quant = jcfg["quantization"];
    const bool affine = quant.is_object();
    if (affine && (quant["bits"].as_int() != 4 || quant["group_size"].as_int() != 64 ||
                   quant["mode"].as_string("affine") != "affine" || opts.target_dtype != WeightDType::AUTO))
        throw std::runtime_error("Quantized Safetensors require affine 4-bit group 64 and --dtype auto");

    // Discover single or sharded .safetensors files
    std::vector<std::string> shard_files;
    std::ifstream idx_ifs(base + "/model.safetensors.index.json");
    if (idx_ifs) {
        std::ostringstream idx_ss;
        idx_ss << idx_ifs.rdbuf();
        JsonValue jidx = parse_json(idx_ss.str());
        std::map<std::string, bool> seen;
        for (const auto& [tname, fname] : jidx["weight_map"].obj_val) {
            seen[fname.as_string()] = true;
        }
        for (const auto& [fname, _] : seen) {
            shard_files.push_back(base + "/" + fname);
        }
    } else {
        shard_files.push_back(base + "/model.safetensors");
    }

    struct SafeTensorRef {
        size_t bytes = 0;
        bool packed = false;
        const uint8_t* ptr = nullptr;
        GGMLType dtype = GGML_TYPE_F16;
        std::vector<uint64_t> shape;
    };

    std::vector<MmapFile> mmaps;
    mmaps.reserve(shard_files.size());
    std::unordered_map<std::string, SafeTensorRef> st_map;

    for (size_t s = 0; s < shard_files.size(); ++s) {
        mmaps.emplace_back(shard_files[s]);
        const auto& mf = mmaps.back();
        if (mf.size < 8) throw std::runtime_error("Corrupt safetensors file: " + shard_files[s]);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, mf.data, 8);
        if (hdr_len > mf.size - 8) throw std::runtime_error("Safetensors header out of bounds");

        std::string_view hdr_sv(reinterpret_cast<const char*>(mf.data + 8), static_cast<size_t>(hdr_len));
        JsonValue jhdr = parse_json(hdr_sv);
        const uint8_t* data_start = mf.data + 8 + hdr_len;

        for (const auto& [k, v] : jhdr.obj_val) {
            if (k == "__metadata__" || !v.is_object()) continue;
            SafeTensorRef ref;
            std::string dt = v["dtype"].as_string();
            if (dt == "U32" && affine) ref.packed = true;
            else if (dt == "BF16") ref.dtype = GGML_TYPE_BF16;
            else if (dt == "F16") ref.dtype = GGML_TYPE_F16;
            else if (dt == "F32") ref.dtype = GGML_TYPE_F32;
            else continue;

            uint64_t off0 = static_cast<uint64_t>(v["data_offsets"][0].as_int(0));
            uint64_t off1 = static_cast<uint64_t>(v["data_offsets"][1].as_int(0));
            if (off1 < off0 || off1 > mf.size - 8 - hdr_len)
                throw std::runtime_error("Safetensors extent out of range: " + k);
            ref.bytes = off1 - off0;
            ref.ptr = data_start + off0;
            for (size_t d = 0; d < v["shape"].size(); ++d) {
                ref.shape.push_back(static_cast<uint64_t>(v["shape"][d].as_int(1)));
            }
            st_map.emplace(k, std::move(ref));
        }
    }

    cfg.has_qkv_bias = st_map.count("model.layers.0.self_attn.q_proj.bias") > 0;
    cfg.has_qk_norm = st_map.count("model.layers.0.self_attn.q_norm.weight") > 0;
    if (st_map.count("lm_head.weight") == 0) cfg.tie_word_embeddings = true;

    auto inv_freq_vec = cfg.compute_rope_inv_freq();
    out_weights.rope_inv_freq.allocate(inv_freq_vec.size() * sizeof(float));
    std::memcpy(out_weights.rope_inv_freq.ptr, inv_freq_vec.data(), inv_freq_vec.size() * sizeof(float));

    auto dense = [&](const std::string& name, uint32_t len, float* dst) {
        const auto& r = st_map.at(name);
        if (r.packed || r.shape != std::vector<uint64_t>{len} || r.bytes != ggml_row_bytes(r.dtype, len))
            throw std::runtime_error("Invalid vector: " + name);
        dequantize_ggml_row_to_fp32(r.ptr, r.dtype, len, dst);
    };
    auto load_1d = [&](const std::string& name, AlignedBuffer& dst, uint32_t len) {
        dst.allocate(size_t(len) * sizeof(float));
        dense(name, len, dst.as<float>());
    };

    // Validate every slice before copying. MLX stores eight adjacent low-to-high
    // nibbles per uint32. Transpose only those nibbles, preserving all group
    // parameters and integer codes without an intermediate quantization.
    using Slice = std::pair<std::string, uint32_t>;
    auto matrix = [&](QuantMatrix& dst, uint32_t cols, std::initializer_list<Slice> slices) {
        bool packed = st_map.at(slices.begin()->first + ".weight").packed;
        uint32_t rows = 0;
        for (const auto& [name, count] : slices) {
            const auto& w = st_map.at(name + ".weight");
            auto stride = packed ? size_t(cols) / 2 : ggml_row_bytes(w.dtype, cols);
            if (!count || !cols || count > UINT32_MAX - rows || packed != w.packed ||
                w.shape != std::vector<uint64_t>{count, packed ? cols / 8 : cols} ||
                w.bytes != count * stride || (packed && (count % 8 || cols % 64)))
                throw std::runtime_error("Invalid projection: " + name);
            rows += count;
        }
        allocate_quant_matrix(dst, rows, cols, packed ? WeightDType::Q4_A64 : opts.target_dtype);
        uint32_t offset = 0;
        for (const auto& [name, count] : slices) {
            const auto& w = st_map.at(name + ".weight");
            if (!packed) {
                pack_ggml_into_quant_matrix(dst, offset, w.ptr, w.dtype, count, cols, opts.num_threads);
            } else {
                auto params = [&](const char* suffix) {
                    const auto& r = st_map.at(name + suffix);
                    if (r.packed || r.dtype != GGML_TYPE_F16 ||
                        r.shape != std::vector<uint64_t>{count, cols / 64} ||
                        r.bytes != size_t(count) * cols / 32)
                        throw std::runtime_error("Expected FP16 group parameters for " + name + suffix);
                    return r.ptr;
                };
                const auto* scales = params(".scales");
                const auto* biases = params(".biases");
                parallel_rows(count / 8, opts.num_threads, [&](uint32_t tile) {
                    for (uint32_t k = 0; k < cols; k += 64) {
                        for (uint32_t r = tile * 8; r < tile * 8 + 8; ++r) {
                            size_t g = size_t(r) * (cols / 64) + k / 64;
                            auto* dm = dst.scales.as<uint16_t>() + 2 * affine_scale_index(offset + r, k, cols);
                            // The Safetensors JSON header need not be word-aligned.
                            std::memcpy(dm, scales + 2 * g, 2);
                            std::memcpy(dm + 1, biases + 2 * g, 2);
                            uint32_t src[8];
                            std::memcpy(src, w.ptr + 32 * g, 32);
                            for (uint32_t i = 0; i < 8; ++i) {
                                uint32_t word = 0;
                                for (uint32_t j = 0; j < 8; ++j)
                                    word |= ((src[j] >> (i * 4)) & 15u) << (j * 4);
                                dst.data.as<uint32_t>()[affine_word_index(offset + r, k + i, cols)] = word;
                            }
                        }
                    }
                });
            }
            offset += count;
        }
    };
    matrix(out_weights.tok_embeddings, cfg.hidden_dim, {{"model.embed_tokens", cfg.vocab_size}});
    load_1d("model.norm.weight", out_weights.final_norm, cfg.hidden_dim);
    out_weights.lm_head_tied = cfg.tie_word_embeddings;
    if (!cfg.tie_word_embeddings) matrix(out_weights.lm_head, cfg.hidden_dim, {{"lm_head", cfg.vocab_size}});

    out_weights.layers.clear();
    out_weights.layers.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        auto& lw = out_weights.layers[l];
        const auto lp = "model.layers." + std::to_string(l) + ".";
        const auto attn = lp + "self_attn.";
        const auto mlp = lp + "mlp.";
        load_1d(lp + "input_layernorm.weight", lw.attn_norm, cfg.hidden_dim);
        load_1d(lp + "post_attention_layernorm.weight", lw.ffn_norm, cfg.hidden_dim);
        matrix(
            lw.w_qkv, cfg.hidden_dim,
            {{attn + "q_proj", cfg.q_dim()}, {attn + "k_proj", cfg.kv_dim()}, {attn + "v_proj", cfg.kv_dim()}});
        if (cfg.has_qkv_bias) {
            lw.b_qkv.allocate(size_t(cfg.qkv_dim()) * sizeof(float));
            float* bp = lw.b_qkv.as<float>();
            dense(attn + "q_proj.bias", cfg.q_dim(), bp);
            dense(attn + "k_proj.bias", cfg.kv_dim(), bp + cfg.q_dim());
            dense(attn + "v_proj.bias", cfg.kv_dim(), bp + cfg.q_dim() + cfg.kv_dim());
        }
        if (cfg.has_qk_norm) {
            load_1d(attn+"q_norm.weight", lw.q_norm, cfg.head_dim);
            load_1d(attn+"k_norm.weight", lw.k_norm, cfg.head_dim);
        }
        matrix(lw.w_o, cfg.q_dim(), {{attn+"o_proj",cfg.hidden_dim}});
        matrix(lw.w_gate_up, cfg.hidden_dim, {{mlp+"gate_proj",cfg.intermediate_dim},
                                               {mlp+"up_proj",cfg.intermediate_dim}});
        matrix(lw.w_down, cfg.intermediate_dim, {{mlp+"down_proj",cfg.hidden_dim}});
    }

    if (opts.verbose) {
        std::fprintf(stderr,
                     "[Loader] Loaded HF Safetensors '%s' (%s, %u layers, hidden=%u, %.1f MB) in %.1f ms\n",
                     base.c_str(), cfg.arch.c_str(), cfg.num_layers, cfg.hidden_dim,
                     static_cast<double>(out_weights.total_weight_bytes()) / (1024.0 * 1024.0),
                     now_ms() - t0);
    }
}

// ============================================================================
// Synthetic Realistic Model Builder & GGUF Exporter (For Instant Hardware Benchmarks & Tests)
// ============================================================================
void ModelLoader::build_synthetic_model(
    const std::string& preset,
    ModelWeights& out_weights,
    Tokenizer& out_tokenizer,
    WeightDType dtype,
    uint64_t seed) {
    ModelConfig& cfg = out_weights.config;
    if (dtype == WeightDType::AUTO) dtype = WeightDType::Q4_G32;
    if (dtype != WeightDType::FP16 && dtype != WeightDType::Q4_G32)
        throw std::runtime_error("Synthetic models support FP16 or Q4_G32");
    cfg.model_name = "carbon-" + preset;
    cfg.arch = "qwen2";
    cfg.rope_is_neox = true;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.tie_word_embeddings = true;

    if (preset == "tiny") {
        cfg.num_layers = 4;
        cfg.hidden_dim = 256;
        cfg.intermediate_dim = 512;
        cfg.num_q_heads = 8;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 32;
        cfg.vocab_size = 1024;
        cfg.max_seq_len = 2048;
    } else if (preset == "0.5b") {
        // Exact Qwen2.5-0.5B Transformer dimensions (full 151936 vocab)
        cfg.num_layers = 24;
        cfg.hidden_dim = 896;
        cfg.intermediate_dim = 4864;
        cfg.num_q_heads = 14;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 64;
        cfg.vocab_size = 151936;
        cfg.max_seq_len = 8192;
    } else if (preset == "1.5b") {
        // Exact Qwen2.5-1.5B Transformer dimensions (full 151936 vocab)
        cfg.num_layers = 28;
        cfg.hidden_dim = 1536;
        cfg.intermediate_dim = 8960;
        cfg.num_q_heads = 12;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 128;
        cfg.vocab_size = 151936;
        cfg.max_seq_len = 8192;
    } else if (preset == "3b") {
        // Exact Llama-3.2-3B architecture dimensions
        cfg.arch = "llama";
        cfg.num_layers = 28;
        cfg.hidden_dim = 3072;
        cfg.intermediate_dim = 8192;
        cfg.num_q_heads = 24;
        cfg.num_kv_heads = 8;
        cfg.head_dim = 128;
        cfg.vocab_size = 128256;
        cfg.max_seq_len = 8192;
    } else if (preset == "8b") {
        // Exact Llama-3.1-8B architecture dimensions
        cfg.arch = "llama";
        cfg.num_layers = 32;
        cfg.hidden_dim = 4096;
        cfg.intermediate_dim = 14336;
        cfg.num_q_heads = 32;
        cfg.num_kv_heads = 8;
        cfg.head_dim = 128;
        cfg.vocab_size = 128256;
        cfg.max_seq_len = 8192;
        cfg.tie_word_embeddings = false;
    } else {
        throw std::runtime_error("Unknown synthetic preset '" + preset + "' (expected tiny, 0.5b, 1.5b, 3b, 8b)");
    }

    out_tokenizer.init_synthetic(cfg.vocab_size);
    cfg.bos_token_id = out_tokenizer.bos_id();
    cfg.eos_token_id = out_tokenizer.eos_id();

    auto inv_freq_vec = cfg.compute_rope_inv_freq();
    out_weights.rope_inv_freq.allocate(inv_freq_vec.size() * sizeof(float));
    std::memcpy(out_weights.rope_inv_freq.ptr, inv_freq_vec.data(), inv_freq_vec.size() * sizeof(float));

    // Fast parallel SplitMix64 initialization so even 3B/8B initializes in < 0.4s!
    auto fill_norm = [](AlignedBuffer& buf, uint32_t dim) {
        buf.allocate(static_cast<size_t>(dim) * sizeof(float));
        float* p = buf.as<float>();
        for (uint32_t i = 0; i < dim; ++i) p[i] = 1.0f;
    };

    auto fill_quant_matrix = [&](QuantMatrix& m, uint32_t rows, uint32_t cols, uint64_t salt) {
        allocate_quant_matrix(m, rows, cols, dtype);
        const float scale = 1.0f / std::sqrt(static_cast<float>(cols));
        parallel_rows(rows, 8, [&](uint32_t r) {
            uint64_t st = seed ^ (salt * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(r) * 0xBF58476D1CE4E5B9ULL);
            auto next_f = [&]() -> float {
                st += 0x9E3779B97F4A7C15ULL;
                uint64_t z = st;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z = z ^ (z >> 31);
                float u = static_cast<float>(static_cast<int32_t>(z & 0xFFFFu) - 32768) / 32768.0f;
                return u * scale;
            };

            if (dtype == WeightDType::FP16) {
                uint16_t* dst = m.data.as<uint16_t>() + static_cast<size_t>(r) * cols;
                for (uint32_t c = 0; c < cols; ++c) dst[c] = fp32_to_fp16(next_f());
            } else {
                const uint32_t nb = cols / 32;
                uint8_t* q_dst = m.data.as<uint8_t>() + static_cast<size_t>(r) * (cols / 2);
                uint16_t* s_dst = m.scales.as<uint16_t>() + static_cast<size_t>(r) * nb;
                uint16_t scale_h = fp32_to_fp16(scale / 8.0f);
                for (uint32_t b = 0; b < nb; ++b) {
                    s_dst[b] = scale_h;
                    st += 0x9E3779B97F4A7C15ULL;
                    uint64_t z0 = (st ^ (st >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    uint64_t z1 = (z0 ^ (z0 >> 27)) * 0x94D049BB133111EBULL;
                    std::memcpy(q_dst + b * 16, &z0, 8);
                    std::memcpy(q_dst + b * 16 + 8, &z1, 8);
                }
            }
        });
    };

    fill_quant_matrix(out_weights.tok_embeddings, cfg.vocab_size, cfg.hidden_dim, 1);
    fill_norm(out_weights.final_norm, cfg.hidden_dim);
    out_weights.lm_head_tied = cfg.tie_word_embeddings;
    if (!cfg.tie_word_embeddings) {
        fill_quant_matrix(out_weights.lm_head, cfg.vocab_size, cfg.hidden_dim, 2);
    }

    out_weights.layers.clear();
    out_weights.layers.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        auto& lw = out_weights.layers[l];
        fill_norm(lw.attn_norm, cfg.hidden_dim);
        fill_norm(lw.ffn_norm, cfg.hidden_dim);
        if (cfg.has_qkv_bias) {
            lw.b_qkv.allocate(static_cast<size_t>(cfg.qkv_dim()) * sizeof(float));
        }
        if (cfg.has_qk_norm) {
            fill_norm(lw.q_norm, cfg.head_dim);
            fill_norm(lw.k_norm, cfg.head_dim);
        }
        fill_quant_matrix(lw.w_qkv, cfg.qkv_dim(), cfg.hidden_dim, 100 + l * 10 + 1);
        fill_quant_matrix(lw.w_o, cfg.hidden_dim, cfg.q_dim(), 100 + l * 10 + 2);
        fill_quant_matrix(lw.w_gate_up, 2 * cfg.intermediate_dim, cfg.hidden_dim, 100 + l * 10 + 3);
        fill_quant_matrix(lw.w_down, cfg.hidden_dim, cfg.intermediate_dim, 100 + l * 10 + 4);
    }
}

void ModelLoader::save_gguf(
    const std::string& out_path,
    const ModelWeights& weights,
    const Tokenizer& tokenizer) {
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open output GGUF path: " + out_path);

    auto write_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    auto write_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
    auto write_f32 = [&](float v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    auto write_str = [&](const std::string& s) {
        write_u64(s.size());
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    };

    const auto& cfg = weights.config;
    const std::string pfx = cfg.arch + ".";

    struct OutTensor {
        std::string name;
        uint32_t rows;
        uint32_t cols;
        uint32_t n_dims;
        GGMLType ggml_type;
        std::vector<uint8_t> payload;
    };
    std::vector<OutTensor> out_tensors;

    auto add_1d_f32 = [&](const std::string& name, const AlignedBuffer& buf, uint32_t len) {
        OutTensor t;
        t.name = name;
        t.rows = 1;
        t.cols = len;
        t.n_dims = 1;
        t.ggml_type = GGML_TYPE_F32;
        t.payload.resize(static_cast<size_t>(len) * 4);
        std::memcpy(t.payload.data(), buf.ptr, t.payload.size());
        out_tensors.push_back(std::move(t));
    };

    auto add_quant_slice = [&](const std::string& name, const QuantMatrix& m, uint32_t row_off, uint32_t rows) {
        OutTensor t;
        t.name = name;
        t.rows = rows;
        t.cols = m.cols;
        t.n_dims = 2;
        if (m.dtype == WeightDType::Q4_A64)
            throw std::runtime_error("GGUF export does not support MLX affine Q4");
        if (is_k_quant(m.dtype)) {
            t.ggml_type = static_cast<GGMLType>(m.dtype);
            const size_t stride = ggml_row_bytes(t.ggml_type, m.cols);
            const auto* begin = m.data.ptr + row_off * stride;
            t.payload.assign(begin, begin + rows * stride);
        } else if (m.dtype == WeightDType::FP16) {
            t.ggml_type = GGML_TYPE_F16;
            t.payload.resize(static_cast<size_t>(rows) * m.cols * 2);
            std::memcpy(t.payload.data(),
                        m.data.as<uint16_t>() + static_cast<size_t>(row_off) * m.cols,
                        t.payload.size());
        } else {
            t.ggml_type = GGML_TYPE_Q4_0;
            const uint32_t nb = m.cols / 32;
            t.payload.resize(static_cast<size_t>(rows) * nb * 18);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t* qs = m.data.as<uint8_t>() + static_cast<size_t>(row_off + r) * (m.cols / 2);
                const uint16_t* sc = m.scales.as<uint16_t>() + static_cast<size_t>(row_off + r) * nb;
                uint8_t* dst = t.payload.data() + static_cast<size_t>(r) * nb * 18;
                for (uint32_t b = 0; b < nb; ++b) {
                    std::memcpy(dst + b * 18, &sc[b], 2);
                    std::memcpy(dst + b * 18 + 2, qs + b * 16, 16);
                }
            }
        }
        out_tensors.push_back(std::move(t));
    };

    add_quant_slice("token_embd.weight", weights.tok_embeddings, 0, cfg.vocab_size);
    add_1d_f32("output_norm.weight", weights.final_norm, cfg.hidden_dim);
    if (!weights.lm_head_tied) {
        add_quant_slice("output.weight", weights.lm_head, 0, cfg.vocab_size);
    }

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = weights.layers[l];
        const std::string lp = "blk." + std::to_string(l) + ".";
        add_1d_f32(lp + "attn_norm.weight", lw.attn_norm, cfg.hidden_dim);
        add_1d_f32(lp + "ffn_norm.weight", lw.ffn_norm, cfg.hidden_dim);
        add_quant_slice(lp + "attn_q.weight", lw.w_qkv, 0, cfg.q_dim());
        add_quant_slice(lp + "attn_k.weight", lw.w_qkv, cfg.q_dim(), cfg.kv_dim());
        if (lw.w_v.rows) add_quant_slice(lp + "attn_v.weight", lw.w_v, 0, cfg.kv_dim());
        else add_quant_slice(lp + "attn_v.weight", lw.w_qkv, cfg.q_dim() + cfg.kv_dim(), cfg.kv_dim());
        add_quant_slice(lp + "attn_output.weight", lw.w_o, 0, cfg.hidden_dim);
        add_quant_slice(lp + "ffn_gate.weight", lw.w_gate_up, 0, cfg.intermediate_dim);
        add_quant_slice(lp + "ffn_up.weight", lw.w_gate_up, cfg.intermediate_dim, cfg.intermediate_dim);
        add_quant_slice(lp + "ffn_down.weight", lw.w_down, 0, cfg.hidden_dim);
    }

    // Header: GGUF v3
    write_u32(0x46554747u);
    write_u32(3);
    write_u64(out_tensors.size());
    write_u64(12); // KV count

    auto kv_str = [&](const std::string& k, const std::string& v) {
        write_str(k); write_u32(GGUF_VAL_STRING); write_str(v);
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
        write_str(k); write_u32(GGUF_VAL_UINT32); write_u32(v);
    };
    auto kv_f32 = [&](const std::string& k, float v) {
        write_str(k); write_u32(GGUF_VAL_FLOAT32); write_f32(v);
    };

    kv_str("general.architecture", cfg.arch);
    kv_str("general.name", cfg.model_name);
    kv_u32(pfx + "embedding_length", cfg.hidden_dim);
    kv_u32(pfx + "feed_forward_length", cfg.intermediate_dim);
    kv_u32(pfx + "block_count", cfg.num_layers);
    kv_u32(pfx + "attention.head_count", cfg.num_q_heads);
    kv_u32(pfx + "attention.head_count_kv", cfg.num_kv_heads);
    kv_u32(pfx + "attention.key_length", cfg.head_dim);
    kv_u32(pfx + "context_length", cfg.max_seq_len);
    kv_f32(pfx + "attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
    kv_f32(pfx + "rope.freq_base", cfg.rope_theta);
    kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(tokenizer.bos_id()));

    // Tensor info table with 32-byte aligned offsets
    uint64_t running_off = 0;
    for (const auto& t : out_tensors) {
        running_off = ((running_off + 31) / 32) * 32;
        write_str(t.name);
        write_u32(t.n_dims);
        write_u64(t.cols);
        if (t.n_dims == 2) write_u64(t.rows);
        write_u32(static_cast<uint32_t>(t.ggml_type));
        write_u64(running_off);
        running_off += t.payload.size();
    }

    auto pad32 = [&]() {
        auto pos = static_cast<size_t>(ofs.tellp());
        size_t padded = ((pos + 31) / 32) * 32;
        while (pos < padded) {
            char z = 0;
            ofs.write(&z, 1);
            ++pos;
        }
    };

    pad32();
    for (const auto& t : out_tensors) {
        pad32();
        ofs.write(reinterpret_cast<const char*>(t.payload.data()),
                  static_cast<std::streamsize>(t.payload.size()));
    }
}

}  // namespace carbon
