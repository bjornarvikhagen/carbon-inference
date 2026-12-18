#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// Constants & Shared Metadata Structs (Must match C++ include/backend.h)
// ============================================================================
constant constexpr int Q4_GROUP_SIZE = 32;
constant constexpr int KV_BLOCK_SIZE = 16;

struct SequenceAttnMetaGPU {
    int q_start;
    int q_len;
    int kv_len;
    int block_table_offset;
};

// ============================================================================
// 1. Embedding Lookup (FP16 and Q4_G32 On-GPU Dequantize)
// ============================================================================
kernel void embedding_lookup_fp16(
    device const int* token_ids      [[buffer(0)]],
    device const half* weight        [[buffer(1)]],
    device half* out                 [[buffer(2)]],
    constant uint& hidden_dim        [[buffer(3)]],
    constant uint& total_tokens      [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint col4 = gid.x;
    uint m = gid.y;
    uint vec_cols = hidden_dim >> 2;
    if (m >= total_tokens || col4 >= vec_cols) return;

    int tok = token_ids[m];
    device const half4* src_row = reinterpret_cast<device const half4*>(weight + ulong(tok) * hidden_dim);
    device half4* dst_row = reinterpret_cast<device half4*>(out + ulong(m) * hidden_dim);
    dst_row[col4] = src_row[col4];
}

kernel void embedding_lookup_q4(
    device const int* token_ids      [[buffer(0)]],
    device const uchar* quants       [[buffer(1)]],
    device const half* scales        [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant uint& hidden_dim        [[buffer(4)]],
    constant uint& total_tokens      [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    // Each thread unpacks 8 weights (4 bytes = 1 uint) of a 32-weight group
    uint chunk_idx = gid.x;  // 0 .. (hidden_dim / 8) - 1
    uint m = gid.y;
    uint num_chunks = hidden_dim >> 3;
    if (m >= total_tokens || chunk_idx >= num_chunks) return;

    int tok = token_ids[m];
    uint group_idx = chunk_idx >> 2;
    uint sub_idx = chunk_idx & 3u;
    uint groups_per_row = hidden_dim >> 5;

    device const uint* row_q_u32 = reinterpret_cast<device const uint*>(
        quants + ulong(tok) * (hidden_dim >> 1));
    uint packed = row_q_u32[chunk_idx];
    float d = float(scales[ulong(tok) * groups_per_row + group_idx]);

    uchar4 q_lo = as_type<uchar4>(packed & 0x0F0F0F0Fu);
    uchar4 q_hi = as_type<uchar4>((packed >> 4) & 0x0F0F0F0Fu);

    half4 w_lo = half4((float4(q_lo) - 8.0f) * d);
    half4 w_hi = half4((float4(q_hi) - 8.0f) * d);

    uint base_col = (group_idx << 5) + (sub_idx << 2);
    device half* dst_row = out + ulong(m) * hidden_dim;
    *reinterpret_cast<device half4*>(dst_row + base_col) = w_lo;
    *reinterpret_cast<device half4*>(dst_row + base_col + 16) = w_hi;
}

// ============================================================================
// 2. Fused Vectorized RMSNorm & Selective Gather+RMSNorm (for LM Head)
// ============================================================================
kernel void rmsnorm_fp16(
    device const half* x             [[buffer(0)]],
    device const float* weight       [[buffer(1)]],
    device half* out                 [[buffer(2)]],
    constant uint& dim               [[buffer(3)]],
    constant float& eps              [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    // 1 threadgroup (256 threads = 8 simdgroups) per token row `tgid`
    device const half* x_row = x + ulong(tgid) * dim;
    device half* out_row = out + ulong(tgid) * dim;

    float sum_sq = 0.0f;
    uint vec_dim = dim >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
    device const float4* w4 = reinterpret_cast<device const float4*>(weight);
    device half4* out4 = reinterpret_cast<device half4*>(out_row);

    for (uint i = tid; i < vec_dim; i += 256) {
        float4 v = float4(x4[i]);
        sum_sq += dot(v, v);
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    if (lane == 0) {
        sg_sums[sg_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms_shared;
    if (sg_id == 0) {
        float partial = (lane < 8) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(partial);
        if (lane == 0) {
            inv_rms_shared = rsqrt(total / float(dim) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = inv_rms_shared;
    for (uint i = tid; i < vec_dim; i += 256) {
        float4 v = float4(x4[i]) * scale;
        out4[i] = half4(v * w4[i]);
    }
}

kernel void gather_rmsnorm_fp16(
    device const half* x             [[buffer(0)]],
    device const int* indices        [[buffer(1)]],
    device const float* weight       [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant uint& dim               [[buffer(4)]],
    constant float& eps              [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    int src_idx = indices[tgid];
    device const half* x_row = x + ulong(src_idx) * dim;
    device half* out_row = out + ulong(tgid) * dim;

    float sum_sq = 0.0f;
    uint vec_dim = dim >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
    device const float4* w4 = reinterpret_cast<device const float4*>(weight);
    device half4* out4 = reinterpret_cast<device half4*>(out_row);

    for (uint i = tid; i < vec_dim; i += 256) {
        float4 v = float4(x4[i]);
        sum_sq += dot(v, v);
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    if (lane == 0) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms_shared;
    if (sg_id == 0) {
        float partial = (lane < 8) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(partial);
        if (lane == 0) inv_rms_shared = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = inv_rms_shared;
    for (uint i = tid; i < vec_dim; i += 256) {
        float4 v = float4(x4[i]) * scale;
        out4[i] = half4(v * w4[i]);
    }
}

// ============================================================================
// 3. Memory-Bandwidth-Optimal Q4_G32 & FP16 Multi-Row / Batched GEMV (M = 1..8)
// ============================================================================
// Single-token M=1 ultra-fast SRAM-cached 8-lane sub-warp kernel:
// - 256 threads (8 simdgroups) per threadgroup; each 8-lane sub-warp computes 1 output row
//   -> 32 output rows per threadgroup!
// - Input activation vector `x` and per-block `8 * sum(x[g*32..g*32+31])` are cooperatively
//   cached in fast on-chip threadgroup SRAM (tiled in TILE_K=2048 chunks -> only 4.25 KB SRAM,
//   maximizing concurrent threadgroups per Apple M3 GPU core and cutting DRAM x reads by 32x!).
// - 8 lanes per row load 8 contiguous `uint2` (64 bytes = 4 full Q4 blocks = 128 weights per step!),
//   giving 100% active lanes for every Llama/Qwen dimension (including 896, 1536, 3072, 4096, 4864, 8960, 14336)!
kernel void q4_gemv_m1(
    device const half* x             [[buffer(0)]],
    device const uchar* quants       [[buffer(1)]],
    device const half* scales        [[buffer(2)]],
    device const float* bias         [[buffer(3)]],
    device const half* residual      [[buffer(4)]],
    device half* y                   [[buffer(5)]],
    constant uint& N                 [[buffer(6)]],
    constant uint& K                 [[buffer(7)]],
    constant uint& flags             [[buffer(8)]], // bit 0: has_bias, bit 1: has_residual
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half4 shared_x4[512];   // 2048 halfs = 4 KB
    alignas(16) threadgroup float shared_8sum[64];  // 64 groups = 256 B

    uint row_in_sg = lane >> 3;      // 0..3
    uint sub = lane & 7u;            // 0..7 (8 lanes per output row)
    uint half_b = sub & 1u;          // 0 (bytes 0..7) or 1 (bytes 8..15)
    uint row = tgid * 32u + sg_id * 4u + row_in_sg;
    bool valid_row = (row < N);

    uint groups_per_row = K >> 5;
    ulong row_bytes = ulong(K >> 1);
    device const uint2* q_row_u2 = valid_row
        ? reinterpret_cast<device const uint2*>(quants + ulong(row) * row_bytes)
        : nullptr;
    device const half* s_row = valid_row
        ? (scales + ulong(row) * groups_per_row)
        : nullptr;
    device const half4* x4_global = reinterpret_cast<device const half4*>(x);

    float acc = 0.0f;

    for (uint k_tile = 0; k_tile < K; k_tile += 2048u) {
        uint cur_k = min(2048u, K - k_tile);
        uint cur_vec4 = cur_k >> 2;
        uint cur_groups = cur_k >> 5;

        for (uint i = tid; i < cur_vec4; i += 256u) {
            shared_x4[i] = x4_global[(k_tile >> 2) + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < cur_groups) {
            float s = 0.0f;
            uint base4 = tid << 3;
            for (uint j = 0; j < 8u; ++j) {
                float4 v = float4(shared_x4[base4 + j]);
                s += (v.x + v.y) + (v.z + v.w);
            }
            shared_8sum[tid] = 8.0f * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_row) {
            uint global_u2_off = k_tile >> 4;
            uint global_g_off = k_tile >> 5;

            for (uint g_base = 0; g_base < cur_groups; g_base += 4u) {
                uint g_local = g_base + (sub >> 1);
                if (g_local < cur_groups) {
                    uint2 p = q_row_u2[global_u2_off + (g_local << 1) + half_b];
                    float d = float(s_row[global_g_off + g_local]);

                    uint x_lo_idx = (g_local << 3) + (half_b << 1);
                    uint x_hi_idx = x_lo_idx + 4u;

                    float4 xl0 = float4(shared_x4[x_lo_idx + 0u]);
                    float4 xl1 = float4(shared_x4[x_lo_idx + 1u]);
                    float4 xh0 = float4(shared_x4[x_hi_idx + 0u]);
                    float4 xh1 = float4(shared_x4[x_hi_idx + 1u]);

                    float dot_q = dot(float4(as_type<uchar4>(p.x & 0x0F0F0F0Fu)), xl0) +
                                  dot(float4(as_type<uchar4>(p.y & 0x0F0F0F0Fu)), xl1) +
                                  dot(float4(as_type<uchar4>((p.x >> 4) & 0x0F0F0F0Fu)), xh0) +
                                  dot(float4(as_type<uchar4>((p.y >> 4) & 0x0F0F0F0Fu)), xh1);

                    float corr = (half_b == 0u) ? shared_8sum[g_local] : 0.0f;
                    acc = fma(d, dot_q - corr, acc);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (sub == 0u && valid_row) {
        if (flags & 1u) acc += bias[row];
        if (flags & 2u) acc += float(residual[row]);
        y[row] = half(acc);
    }
}

// Batched Q4 GEMV for M = 2..8 concurrent decode tokens!
// Reads weight matrix ONCE from DRAM and projects all M tokens simultaneously in registers!
kernel void q4_gemv_batched(
    device const half* x             [[buffer(0)]],
    device const uchar* quants       [[buffer(1)]],
    device const half* scales        [[buffer(2)]],
    device const float* bias         [[buffer(3)]],
    device const half* residual      [[buffer(4)]],
    device half* y                   [[buffer(5)]],
    constant uint& M                 [[buffer(6)]],
    constant uint& N                 [[buffer(7)]],
    constant uint& K                 [[buffer(8)]],
    constant uint& flags             [[buffer(9)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    // 8 simdgroups per threadgroup -> 8 output rows per threadgroup
    uint row = tgid * 8u + sg_id;
    if (row >= N) return;

    uint num_chunks = K >> 3;
    uint groups_per_row = K >> 5;
    uint vec4_per_token = K >> 2;
    ulong row_bytes = ulong(K >> 1);

    device const uint* q_row = reinterpret_cast<device const uint*>(quants + ulong(row) * row_bytes);
    device const half* s_row = scales + ulong(row) * groups_per_row;
    device const half4* x4_all = reinterpret_cast<device const half4*>(x);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint c = lane; c < num_chunks; c += 32u) {
        uint g = c >> 2;
        uint sub = c & 3u;
        uint x4_off = (g << 3) + sub;

        uint p = q_row[c];
        float d = float(s_row[g]);
        float4 q_lo = float4(as_type<uchar4>(p & 0x0F0F0F0Fu)) - 8.0f;
        float4 q_hi = float4(as_type<uchar4>((p >> 4) & 0x0F0F0F0Fu)) - 8.0f;

        for (uint m = 0; m < M; ++m) {
            device const half4* xm = x4_all + ulong(m) * vec4_per_token;
            float4 xl = float4(xm[x4_off]);
            float4 xh = float4(xm[x4_off + 4u]);
            acc[m] = fma(d, dot(q_lo, xl) + dot(q_hi, xh), acc[m]);
        }
    }

    float b_val = (flags & 1u) ? bias[row] : 0.0f;
    for (uint m = 0; m < M; ++m) {
        float sum_m = simd_sum(acc[m]);
        if (lane == 0) {
            float val = sum_m + b_val;
            if (flags & 2u) val += float(residual[ulong(m) * N + row]);
            y[ulong(m) * N + row] = half(val);
        }
    }
}

// Fused Gate + Up + SwiGLU for M = 1 (SRAM-cached 8-lane sub-warp!) & M = 2..8 (Q4_G32)
kernel void q4_fused_gate_up_swiglu_gemv(
    device const half* x             [[buffer(0)]],
    device const uchar* quants       [[buffer(1)]],
    device const half* scales        [[buffer(2)]],
    device half* y                   [[buffer(3)]],
    constant uint& M                 [[buffer(4)]],
    constant uint& inter_dim         [[buffer(5)]],
    constant uint& K                 [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint groups_per_row = K >> 5;
    ulong row_bytes = ulong(K >> 1);
    device const half4* x4_all = reinterpret_cast<device const half4*>(x);

    if (M == 1u) {
        alignas(16) threadgroup half4 shared_x4[512];
        alignas(16) threadgroup float shared_8sum[64];

        uint row_in_sg = lane >> 3;
        uint sub = lane & 7u;
        uint half_b = sub & 1u;
        uint r = tgid * 32u + sg_id * 4u + row_in_sg;
        bool valid_r = (r < inter_dim);

        device const uint2* qg_u2 = valid_r
            ? reinterpret_cast<device const uint2*>(quants + ulong(r) * row_bytes)
            : nullptr;
        device const uint2* qu_u2 = valid_r
            ? reinterpret_cast<device const uint2*>(quants + ulong(r + inter_dim) * row_bytes)
            : nullptr;
        device const half* sg_ptr = valid_r ? (scales + ulong(r) * groups_per_row) : nullptr;
        device const half* su_ptr = valid_r ? (scales + ulong(r + inter_dim) * groups_per_row) : nullptr;

        float acc_g = 0.0f;
        float acc_u = 0.0f;

        for (uint k_tile = 0; k_tile < K; k_tile += 2048u) {
            uint cur_k = min(2048u, K - k_tile);
            uint cur_vec4 = cur_k >> 2;
            uint cur_groups = cur_k >> 5;

            for (uint i = tid; i < cur_vec4; i += 256u) {
                shared_x4[i] = x4_all[(k_tile >> 2) + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < cur_groups) {
                float s = 0.0f;
                uint base4 = tid << 3;
                for (uint j = 0; j < 8u; ++j) {
                    float4 v = float4(shared_x4[base4 + j]);
                    s += (v.x + v.y) + (v.z + v.w);
                }
                shared_8sum[tid] = 8.0f * s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_r) {
                uint global_u2_off = k_tile >> 4;
                uint global_g_off = k_tile >> 5;

                for (uint g_base = 0; g_base < cur_groups; g_base += 4u) {
                    uint g_local = g_base + (sub >> 1);
                    if (g_local < cur_groups) {
                        uint x_lo_idx = (g_local << 3) + (half_b << 1);
                        uint x_hi_idx = x_lo_idx + 4u;

                        float4 xl0 = float4(shared_x4[x_lo_idx + 0u]);
                        float4 xl1 = float4(shared_x4[x_lo_idx + 1u]);
                        float4 xh0 = float4(shared_x4[x_hi_idx + 0u]);
                        float4 xh1 = float4(shared_x4[x_hi_idx + 1u]);
                        float corr = (half_b == 0u) ? shared_8sum[g_local] : 0.0f;

                        uint2 pg = qg_u2[global_u2_off + (g_local << 1) + half_b];
                        float dg = float(sg_ptr[global_g_off + g_local]);
                        float dot_g = dot(float4(as_type<uchar4>(pg.x & 0x0F0F0F0Fu)), xl0) +
                                      dot(float4(as_type<uchar4>(pg.y & 0x0F0F0F0Fu)), xl1) +
                                      dot(float4(as_type<uchar4>((pg.x >> 4) & 0x0F0F0F0Fu)), xh0) +
                                      dot(float4(as_type<uchar4>((pg.y >> 4) & 0x0F0F0F0Fu)), xh1);
                        acc_g = fma(dg, dot_g - corr, acc_g);

                        uint2 pu = qu_u2[global_u2_off + (g_local << 1) + half_b];
                        float du = float(su_ptr[global_g_off + g_local]);
                        float dot_u = dot(float4(as_type<uchar4>(pu.x & 0x0F0F0F0Fu)), xl0) +
                                      dot(float4(as_type<uchar4>(pu.y & 0x0F0F0F0Fu)), xl1) +
                                      dot(float4(as_type<uchar4>((pu.x >> 4) & 0x0F0F0F0Fu)), xh0) +
                                      dot(float4(as_type<uchar4>((pu.y >> 4) & 0x0F0F0F0Fu)), xh1);
                        acc_u = fma(du, dot_u - corr, acc_u);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        acc_g += simd_shuffle_xor(acc_g, 4);
        acc_g += simd_shuffle_xor(acc_g, 2);
        acc_g += simd_shuffle_xor(acc_g, 1);

        acc_u += simd_shuffle_xor(acc_u, 4);
        acc_u += simd_shuffle_xor(acc_u, 2);
        acc_u += simd_shuffle_xor(acc_u, 1);

        if (sub == 0u && valid_r) {
            float silu = acc_g / (1.0f + exp(-acc_g));
            y[r] = half(silu * acc_u);
        }
    } else {
        uint r = tgid * 8u + sg_id;
        if (r >= inter_dim) return;
        uint num_chunks = K >> 3;
        uint vec4_per_token = K >> 2;
        device const uint* q_gate = reinterpret_cast<device const uint*>(quants + ulong(r) * row_bytes);
        device const uint* q_up = reinterpret_cast<device const uint*>(quants + ulong(r + inter_dim) * row_bytes);
        device const half* s_gate = scales + ulong(r) * groups_per_row;
        device const half* s_up = scales + ulong(r + inter_dim) * groups_per_row;

        float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint c = lane; c < num_chunks; c += 32u) {
            uint g = c >> 2;
            uint sub = c & 3u;
            uint x4_off = (g << 3) + sub;

            uint pg = q_gate[c];
            float dg = float(s_gate[g]);
            float4 gl = float4(as_type<uchar4>(pg & 0x0F0F0F0Fu)) - 8.0f;
            float4 gh = float4(as_type<uchar4>((pg >> 4) & 0x0F0F0F0Fu)) - 8.0f;

            uint pu = q_up[c];
            float du = float(s_up[g]);
            float4 ul = float4(as_type<uchar4>(pu & 0x0F0F0F0Fu)) - 8.0f;
            float4 uh = float4(as_type<uchar4>((pu >> 4) & 0x0F0F0F0Fu)) - 8.0f;

            for (uint m = 0; m < M; ++m) {
                device const half4* xm = x4_all + ulong(m) * vec4_per_token;
                float4 xl = float4(xm[x4_off]);
                float4 xh = float4(xm[x4_off + 4u]);
                acc_g[m] = fma(dg, dot(gl, xl) + dot(gh, xh), acc_g[m]);
                acc_u[m] = fma(du, dot(ul, xl) + dot(uh, xh), acc_u[m]);
            }
        }
        for (uint m = 0; m < M; ++m) {
            float gv = simd_sum(acc_g[m]);
            float uv = simd_sum(acc_u[m]);
            if (lane == 0) {
                float silu = gv / (1.0f + exp(-gv));
                y[ulong(m) * inter_dim + r] = half(silu * uv);
            }
        }
    }
}

// FP16 Batched Multi-Row GEMV (M = 1..7)
kernel void fp16_gemv_batched(
    device const half* x             [[buffer(0)]],
    device const half* w             [[buffer(1)]],
    device const float* bias         [[buffer(2)]],
    device const half* residual      [[buffer(3)]],
    device half* y                   [[buffer(4)]],
    constant uint& M                 [[buffer(5)]],
    constant uint& N                 [[buffer(6)]],
    constant uint& K                 [[buffer(7)]],
    constant uint& flags             [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row = tgid * 8u + sg_id;
    if (row >= N) return;

    uint vec_k = K >> 2;
    device const half4* w4 = reinterpret_cast<device const half4*>(w + ulong(row) * K);
    device const half4* x4_all = reinterpret_cast<device const half4*>(x);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint c = lane; c < vec_k; c += 32u) {
        float4 wv = float4(w4[c]);
        for (uint m = 0; m < M; ++m) {
            float4 xv = float4(x4_all[ulong(m) * vec_k + c]);
            acc[m] += dot(wv, xv);
        }
    }

    float b_val = (flags & 1u) ? bias[row] : 0.0f;
    for (uint m = 0; m < M; ++m) {
        float sum_m = simd_sum(acc[m]);
        if (lane == 0) {
            float val = sum_m + b_val;
            if (flags & 2u) val += float(residual[ulong(m) * N + row]);
            y[ulong(m) * N + row] = half(val);
        }
    }
}

kernel void fp16_fused_gate_up_swiglu_gemv(
    device const half* x             [[buffer(0)]],
    device const half* w             [[buffer(1)]],
    device half* y                   [[buffer(2)]],
    constant uint& M                 [[buffer(3)]],
    constant uint& inter_dim         [[buffer(4)]],
    constant uint& K                 [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint r = tgid * 8u + sg_id;
    if (r >= inter_dim) return;

    uint vec_k = K >> 2;
    device const half4* wg4 = reinterpret_cast<device const half4*>(w + ulong(r) * K);
    device const half4* wu4 = reinterpret_cast<device const half4*>(w + ulong(r + inter_dim) * K);
    device const half4* x4_all = reinterpret_cast<device const half4*>(x);

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint c = lane; c < vec_k; c += 32u) {
        float4 wgv = float4(wg4[c]);
        float4 wuv = float4(wu4[c]);
        for (uint m = 0; m < M; ++m) {
            float4 xv = float4(x4_all[ulong(m) * vec_k + c]);
            acc_g[m] += dot(wgv, xv);
            acc_u[m] += dot(wuv, xv);
        }
    }

    for (uint m = 0; m < M; ++m) {
        float gv = simd_sum(acc_g[m]);
        float uv = simd_sum(acc_u[m]);
        if (lane == 0) {
            float silu = gv / (1.0f + exp(-gv));
            y[ulong(m) * inter_dim + r] = half(silu * uv);
        }
    }
}

// ============================================================================
// 4. Hardware Matrix-Core Tiled GEMM (simdgroup_matrix<half, 8, 8>, M >= 9)
// ============================================================================
// Tile: BM = 16, BN = 64, BK = 32, 128 threads (4 simdgroups in 1x4 N-grid).
// Ws[64][40] is stored row-major [n][k] for zero-bank-conflict half4 vector stores
// and loaded via hardware `simdgroup_load(..., transpose=true)`!
kernel void q4_gemm_simdgroup(
    device const half* x             [[buffer(0)]],
    device const uchar* quants       [[buffer(1)]],
    device const half* scales        [[buffer(2)]],
    device const float* bias         [[buffer(3)]],
    device const half* residual      [[buffer(4)]],
    device half* y                   [[buffer(5)]],
    constant uint& M                 [[buffer(6)]],
    constant uint& N                 [[buffer(7)]],
    constant uint& K                 [[buffer(8)]],
    constant uint& flags             [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]])
{
    uint m_base = tgid.y * 16u;
    uint n_base = tgid.x * 64u;
    if (m_base >= M || n_base >= N) return;

    alignas(16) threadgroup half Xs[16][40];
    alignas(16) threadgroup half Ws[64][40]; // Row-major [n_local][k_local]!
    alignas(16) threadgroup float Cs[16][68];

    uint sg_n = sg_id * 16u; // 0, 16, 32, 48

    simdgroup_matrix<float, 8, 8> acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint groups_per_row = K >> 5;
    ulong row_bytes = ulong(K >> 1);

    // 128 threads load Xs[16][32] = 512 halfs -> 1 half4 per thread!
    uint xm_local = tid >> 3;             // 0..15
    uint xk_local_base = (tid & 7u) * 4u; // 0, 4, ..., 28

    // 128 threads load & dequantize Ws[64][32] = 2048 weights -> 2 threads per N-row (16 weights/thread)!
    uint wn_local = tid >> 1;             // 0..63
    uint ws_half = tid & 1u;              // 0 or 1

    for (uint g = 0; g < groups_per_row; ++g) {
        uint k_base = g << 5;

        uint gm = m_base + xm_local;
        if (gm < M) {
            *reinterpret_cast<threadgroup half4*>(&Xs[xm_local][xk_local_base]) =
                *reinterpret_cast<device const half4*>(x + ulong(gm) * K + k_base + xk_local_base);
        } else {
            *reinterpret_cast<threadgroup half4*>(&Xs[xm_local][xk_local_base]) = half4(0.0h);
        }

        uint gn = n_base + wn_local;
        uint k_lo = ws_half * 8u;
        uint k_hi = 16u + k_lo;
        if (gn < N) {
            device const uint2* q_u2 = reinterpret_cast<device const uint2*>(
                quants + ulong(gn) * row_bytes);
            uint2 packed = q_u2[(g << 1) + ws_half];
            float d = float(scales[ulong(gn) * groups_per_row + g]);

            half4 wl0 = half4((float4(as_type<uchar4>(packed.x & 0x0F0F0F0Fu)) - 8.0f) * d);
            half4 wl1 = half4((float4(as_type<uchar4>(packed.y & 0x0F0F0F0Fu)) - 8.0f) * d);
            half4 wh0 = half4((float4(as_type<uchar4>((packed.x >> 4) & 0x0F0F0F0Fu)) - 8.0f) * d);
            half4 wh1 = half4((float4(as_type<uchar4>((packed.y >> 4) & 0x0F0F0F0Fu)) - 8.0f) * d);

            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_lo + 0u]) = wl0;
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_lo + 4u]) = wl1;
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_hi + 0u]) = wh0;
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_hi + 4u]) = wh1;
        } else {
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_lo + 0u]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_lo + 4u]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_hi + 0u]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_hi + 4u]) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kt = 0; kt < 32u; kt += 8u) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, &Xs[0u][kt], 40);
            simdgroup_load(a1, &Xs[8u][kt], 40);
            simdgroup_load(b0, &Ws[sg_n + 0u][kt], 40, ulong2(0), true);
            simdgroup_load(b1, &Ws[sg_n + 8u][kt], 40, ulong2(0), true);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &Cs[0u][sg_n + 0u], 68);
    simdgroup_store(acc[0][1], &Cs[0u][sg_n + 8u], 68);
    simdgroup_store(acc[1][0], &Cs[8u][sg_n + 0u], 68);
    simdgroup_store(acc[1][1], &Cs[8u][sg_n + 8u], 68);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint lm = idx >> 6;
        uint ln = idx & 63u;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < M && gn < N) {
            float val = Cs[lm][ln];
            if (flags & 1u) val += bias[gn];
            if (flags & 2u) val += float(residual[ulong(gm) * N + gn]);
            y[ulong(gm) * N + gn] = half(val);
        }
    }
}

// Fused Gate + Up + SwiGLU Hardware Matrix-Core GEMM (Q4_G32, BM=16, BN=64)
kernel void q4_gemm_fused_gate_up_swiglu(
    device const half* x             [[buffer(0)]],
    device const uchar* quants       [[buffer(1)]],
    device const half* scales        [[buffer(2)]],
    device half* y                   [[buffer(3)]],
    constant uint& M                 [[buffer(4)]],
    constant uint& inter_dim         [[buffer(5)]],
    constant uint& K                 [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]])
{
    uint m_base = tgid.y * 16u;
    uint n_base = tgid.x * 64u;
    if (m_base >= M || n_base >= inter_dim) return;

    alignas(16) threadgroup half Xs[16][40];
    alignas(16) threadgroup half Ws[64][40];
    alignas(16) threadgroup float Cs_g[16][68];
    alignas(16) threadgroup float Cs_u[16][68];

    uint sg_n = sg_id * 16u;

    simdgroup_matrix<float, 8, 8> acc_g[2][2];
    simdgroup_matrix<float, 8, 8> acc_u[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint groups_per_row = K >> 5;
    ulong row_bytes = ulong(K >> 1);
    uint xm_local = tid >> 3;
    uint xk_local_base = (tid & 7u) * 4u;
    uint wn_local = tid >> 1;
    uint ws_half = tid & 1u;

    for (uint g = 0; g < groups_per_row; ++g) {
        uint k_base = g << 5;
        uint gm = m_base + xm_local;
        if (gm < M) {
            *reinterpret_cast<threadgroup half4*>(&Xs[xm_local][xk_local_base]) =
                *reinterpret_cast<device const half4*>(x + ulong(gm) * K + k_base + xk_local_base);
        } else {
            *reinterpret_cast<threadgroup half4*>(&Xs[xm_local][xk_local_base]) = half4(0.0h);
        }

        uint gn = n_base + wn_local;
        uint k_lo = ws_half * 8u;
        uint k_hi = 16u + k_lo;
        if (gn < inter_dim) {
            device const uint2* q_u2 = reinterpret_cast<device const uint2*>(quants + ulong(gn) * row_bytes);
            uint2 packed = q_u2[(g << 1) + ws_half];
            float d = float(scales[ulong(gn) * groups_per_row + g]);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_lo + 0u]) =
                half4((float4(as_type<uchar4>(packed.x & 0x0F0F0F0Fu)) - 8.0f) * d);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_lo + 4u]) =
                half4((float4(as_type<uchar4>(packed.y & 0x0F0F0F0Fu)) - 8.0f) * d);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_hi + 0u]) =
                half4((float4(as_type<uchar4>((packed.x >> 4) & 0x0F0F0F0Fu)) - 8.0f) * d);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_hi + 4u]) =
                half4((float4(as_type<uchar4>((packed.y >> 4) & 0x0F0F0F0Fu)) - 8.0f) * d);
        } else {
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_lo + 0u]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_lo + 4u]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_hi + 0u]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_hi + 4u]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<half, 8, 8> a0[4], a1[4];
        for (uint s = 0; s < 4u; ++s) {
            uint kt = s * 8u;
            simdgroup_load(a0[s], &Xs[0u][kt], 40);
            simdgroup_load(a1[s], &Xs[8u][kt], 40);
            simdgroup_matrix<half, 8, 8> b0, b1;
            simdgroup_load(b0, &Ws[sg_n + 0u][kt], 40, ulong2(0), true);
            simdgroup_load(b1, &Ws[sg_n + 8u][kt], 40, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_g[0][0], a0[s], b0, acc_g[0][0]);
            simdgroup_multiply_accumulate(acc_g[0][1], a0[s], b1, acc_g[0][1]);
            simdgroup_multiply_accumulate(acc_g[1][0], a1[s], b0, acc_g[1][0]);
            simdgroup_multiply_accumulate(acc_g[1][1], a1[s], b1, acc_g[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gn < inter_dim) {
            uint gn_up = gn + inter_dim;
            device const uint2* q_u2 = reinterpret_cast<device const uint2*>(quants + ulong(gn_up) * row_bytes);
            uint2 packed = q_u2[(g << 1) + ws_half];
            float d = float(scales[ulong(gn_up) * groups_per_row + g]);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_lo + 0u]) =
                half4((float4(as_type<uchar4>(packed.x & 0x0F0F0F0Fu)) - 8.0f) * d);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_lo + 4u]) =
                half4((float4(as_type<uchar4>(packed.y & 0x0F0F0F0Fu)) - 8.0f) * d);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_hi + 0u]) =
                half4((float4(as_type<uchar4>((packed.x >> 4) & 0x0F0F0F0Fu)) - 8.0f) * d);
            *reinterpret_cast<threadgroup half4*>(&Ws[wn_local][k_hi + 4u]) =
                half4((float4(as_type<uchar4>((packed.y >> 4) & 0x0F0F0F0Fu)) - 8.0f) * d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0; s < 4u; ++s) {
            uint kt = s * 8u;
            simdgroup_matrix<half, 8, 8> b0, b1;
            simdgroup_load(b0, &Ws[sg_n + 0u][kt], 40, ulong2(0), true);
            simdgroup_load(b1, &Ws[sg_n + 8u][kt], 40, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_u[0][0], a0[s], b0, acc_u[0][0]);
            simdgroup_multiply_accumulate(acc_u[0][1], a0[s], b1, acc_u[0][1]);
            simdgroup_multiply_accumulate(acc_u[1][0], a1[s], b0, acc_u[1][0]);
            simdgroup_multiply_accumulate(acc_u[1][1], a1[s], b1, acc_u[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc_g[0][0], &Cs_g[0u][sg_n + 0u], 68);
    simdgroup_store(acc_g[0][1], &Cs_g[0u][sg_n + 8u], 68);
    simdgroup_store(acc_g[1][0], &Cs_g[8u][sg_n + 0u], 68);
    simdgroup_store(acc_g[1][1], &Cs_g[8u][sg_n + 8u], 68);

    simdgroup_store(acc_u[0][0], &Cs_u[0u][sg_n + 0u], 68);
    simdgroup_store(acc_u[0][1], &Cs_u[0u][sg_n + 8u], 68);
    simdgroup_store(acc_u[1][0], &Cs_u[8u][sg_n + 0u], 68);
    simdgroup_store(acc_u[1][1], &Cs_u[8u][sg_n + 8u], 68);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint lm = idx >> 6;
        uint ln = idx & 63u;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < M && gn < inter_dim) {
            float gv = Cs_g[lm][ln];
            float uv = Cs_u[lm][ln];
            float silu = gv / (1.0f + exp(-gv));
            y[ulong(gm) * inter_dim + gn] = half(silu * uv);
        }
    }
}

// FP16 Hardware Matrix-Core GEMM (M >= 8)
kernel void fp16_gemm_simdgroup(
    device const half* x             [[buffer(0)]],
    device const half* w             [[buffer(1)]],
    device const float* bias         [[buffer(2)]],
    device const half* residual      [[buffer(3)]],
    device half* y                   [[buffer(4)]],
    constant uint& M                 [[buffer(5)]],
    constant uint& N                 [[buffer(6)]],
    constant uint& K                 [[buffer(7)]],
    constant uint& flags             [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]])
{
    uint m_base = tgid.y * 32u;
    uint n_base = tgid.x * 32u;
    if (m_base >= M || n_base >= N) return;

    alignas(16) threadgroup half Xs[32][40];
    alignas(16) threadgroup half Ws[32][40];
    alignas(16) threadgroup float Cs[32][36];

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 2;
    uint col_local = (tid & 3u) * 8u;

    for (uint k_base = 0; k_base < K; k_base += 32u) {
        uint gm = m_base + row_local;
        if (gm < M) {
            device const half4* src_x4 = reinterpret_cast<device const half4*>(
                x + ulong(gm) * K + k_base + col_local);
            *reinterpret_cast<threadgroup half4*>(&Xs[row_local][col_local]) = src_x4[0];
            *reinterpret_cast<threadgroup half4*>(&Xs[row_local][col_local + 4u]) = src_x4[1];
        } else {
            *reinterpret_cast<threadgroup half4*>(&Xs[row_local][col_local]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&Xs[row_local][col_local + 4u]) = half4(0.0h);
        }

        uint gn = n_base + row_local;
        if (gn < N) {
            device const half* src_w = w + ulong(gn) * K + k_base + col_local;
            for (uint j = 0; j < 8u; ++j) {
                Ws[col_local + j][row_local] = src_w[j];
            }
        } else {
            for (uint j = 0; j < 8u; ++j) {
                Ws[col_local + j][row_local] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kt = 0; kt < 32u; kt += 8u) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, &Xs[sg_m + 0u][kt], 40);
            simdgroup_load(a1, &Xs[sg_m + 8u][kt], 40);
            simdgroup_load(b0, &Ws[kt][sg_n + 0u], 40);
            simdgroup_load(b1, &Ws[kt][sg_n + 8u], 40);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &Cs[sg_m + 0u][sg_n + 0u], 36);
    simdgroup_store(acc[0][1], &Cs[sg_m + 0u][sg_n + 8u], 36);
    simdgroup_store(acc[1][0], &Cs[sg_m + 8u][sg_n + 0u], 36);
    simdgroup_store(acc[1][1], &Cs[sg_m + 8u][sg_n + 8u], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint lm = idx >> 5;
        uint ln = idx & 31u;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < M && gn < N) {
            float val = Cs[lm][ln];
            if (flags & 1u) val += bias[gn];
            if (flags & 2u) val += float(residual[ulong(gm) * N + gn]);
            y[ulong(gm) * N + gn] = half(val);
        }
    }
}

kernel void fp16_gemm_fused_gate_up_swiglu(
    device const half* x             [[buffer(0)]],
    device const half* w             [[buffer(1)]],
    device half* y                   [[buffer(2)]],
    constant uint& M                 [[buffer(3)]],
    constant uint& inter_dim         [[buffer(4)]],
    constant uint& K                 [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]])
{
    uint m_base = tgid.y * 32u;
    uint n_base = tgid.x * 32u;
    if (m_base >= M || n_base >= inter_dim) return;

    alignas(16) threadgroup half Xs[32][40];
    alignas(16) threadgroup half Ws[32][40];
    alignas(16) threadgroup float Cs_g[32][36];
    alignas(16) threadgroup float Cs_u[32][36];

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> acc_g[2][2];
    simdgroup_matrix<float, 8, 8> acc_u[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint row_local = tid >> 2;
    uint col_local = (tid & 3u) * 8u;

    for (uint k_base = 0; k_base < K; k_base += 32u) {
        uint gm = m_base + row_local;
        if (gm < M) {
            device const half4* src_x4 = reinterpret_cast<device const half4*>(
                x + ulong(gm) * K + k_base + col_local);
            *reinterpret_cast<threadgroup half4*>(&Xs[row_local][col_local]) = src_x4[0];
            *reinterpret_cast<threadgroup half4*>(&Xs[row_local][col_local + 4u]) = src_x4[1];
        } else {
            *reinterpret_cast<threadgroup half4*>(&Xs[row_local][col_local]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&Xs[row_local][col_local + 4u]) = half4(0.0h);
        }

        uint gn = n_base + row_local;
        if (gn < inter_dim) {
            device const half* src_wg = w + ulong(gn) * K + k_base + col_local;
            for (uint j = 0; j < 8u; ++j) Ws[col_local + j][row_local] = src_wg[j];
        } else {
            for (uint j = 0; j < 8u; ++j) Ws[col_local + j][row_local] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<half, 8, 8> a0[4], a1[4];
        for (uint s = 0; s < 4u; ++s) {
            uint kt = s * 8u;
            simdgroup_load(a0[s], &Xs[sg_m + 0u][kt], 40);
            simdgroup_load(a1[s], &Xs[sg_m + 8u][kt], 40);
            simdgroup_matrix<half, 8, 8> b0, b1;
            simdgroup_load(b0, &Ws[kt][sg_n + 0u], 40);
            simdgroup_load(b1, &Ws[kt][sg_n + 8u], 40);
            simdgroup_multiply_accumulate(acc_g[0][0], a0[s], b0, acc_g[0][0]);
            simdgroup_multiply_accumulate(acc_g[0][1], a0[s], b1, acc_g[0][1]);
            simdgroup_multiply_accumulate(acc_g[1][0], a1[s], b0, acc_g[1][0]);
            simdgroup_multiply_accumulate(acc_g[1][1], a1[s], b1, acc_g[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gn < inter_dim) {
            device const half* src_wu = w + ulong(gn + inter_dim) * K + k_base + col_local;
            for (uint j = 0; j < 8u; ++j) Ws[col_local + j][row_local] = src_wu[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0; s < 4u; ++s) {
            uint kt = s * 8u;
            simdgroup_matrix<half, 8, 8> b0, b1;
            simdgroup_load(b0, &Ws[kt][sg_n + 0u], 40);
            simdgroup_load(b1, &Ws[kt][sg_n + 8u], 40);
            simdgroup_multiply_accumulate(acc_u[0][0], a0[s], b0, acc_u[0][0]);
            simdgroup_multiply_accumulate(acc_u[0][1], a0[s], b1, acc_u[0][1]);
            simdgroup_multiply_accumulate(acc_u[1][0], a1[s], b0, acc_u[1][0]);
            simdgroup_multiply_accumulate(acc_u[1][1], a1[s], b1, acc_u[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc_g[0][0], &Cs_g[sg_m + 0u][sg_n + 0u], 36);
    simdgroup_store(acc_g[0][1], &Cs_g[sg_m + 0u][sg_n + 8u], 36);
    simdgroup_store(acc_g[1][0], &Cs_g[sg_m + 8u][sg_n + 0u], 36);
    simdgroup_store(acc_g[1][1], &Cs_g[sg_m + 8u][sg_n + 8u], 36);

    simdgroup_store(acc_u[0][0], &Cs_u[sg_m + 0u][sg_n + 0u], 36);
    simdgroup_store(acc_u[0][1], &Cs_u[sg_m + 0u][sg_n + 8u], 36);
    simdgroup_store(acc_u[1][0], &Cs_u[sg_m + 8u][sg_n + 0u], 36);
    simdgroup_store(acc_u[1][1], &Cs_u[sg_m + 8u][sg_n + 8u], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint lm = idx >> 5;
        uint ln = idx & 31u;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < M && gn < inter_dim) {
            float gv = Cs_g[lm][ln];
            float uv = Cs_u[lm][ln];
            float silu = gv / (1.0f + exp(-gv));
            y[ulong(gm) * inter_dim + gn] = half(silu * uv);
        }
    }
}

// ============================================================================
// 5. Fused QK-Norm (Optional Qwen3) + RoPE (NeoX & Interleaved) + Paged KV Scatter
// ============================================================================
// Grid: threadgroups = (ceil((num_q_heads + num_kv_heads) / 4), total_tokens, 1),
//       threads_per_threadgroup = (128, 1, 1) -> 4 simdgroups, 1 head per simdgroup!
kernel void fused_rope_and_paged_kv_write(
    device const half* qkv           [[buffer(0)]],
    device const int* positions      [[buffer(1)]],
    device const int* kv_slots       [[buffer(2)]],
    device const float* inv_freq     [[buffer(3)]],
    device const float* q_norm_w     [[buffer(4)]],
    device const float* k_norm_w     [[buffer(5)]],
    device half* q_out               [[buffer(6)]],
    device half* k_cache             [[buffer(7)]],
    device half* v_cache             [[buffer(8)]],
    constant uint& num_q_heads       [[buffer(9)]],
    constant uint& num_kv_heads      [[buffer(10)]],
    constant uint& head_dim          [[buffer(11)]],
    constant uint& flags             [[buffer(12)]], // bit 0: rope_is_neox, bit 1: has_qk_norm
    constant float& norm_eps         [[buffer(13)]],
    device const half* separate_v    [[buffer(14)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint head_idx = tgid.x * 4u + sg_id;
    uint tok_idx = tgid.y;
    uint total_qk_heads = num_q_heads + num_kv_heads;
    if (head_idx >= total_qk_heads) return;

    uint q_dim = num_q_heads * head_dim;
    uint kv_dim = num_kv_heads * head_dim;
    bool split_v = (flags & 4u) != 0;
    uint qkv_stride = q_dim + (split_v ? 1u : 2u) * kv_dim;
    bool is_q = (head_idx < num_q_heads);
    uint kv_h = is_q ? 0u : (head_idx - num_q_heads);

    device const half* token_qkv = qkv + ulong(tok_idx) * qkv_stride;
    device const half* src_head = is_q
        ? (token_qkv + head_idx * head_dim)
        : (token_qkv + q_dim + kv_h * head_dim);

#ifdef CARBON_KV_Q8
    int kv_slot = tok_idx; // Compact staging, pack_kv8 scatters to physical pages.
#else
    int kv_slot = kv_slots[tok_idx];
#endif

    // If this is a K head, also scatter-copy the matching V head directly into paged V cache!
    if (!is_q) {
        device const half* src_v = (split_v ? separate_v + ulong(tok_idx)*kv_dim
                                            : token_qkv + q_dim + kv_dim) + kv_h*head_dim;
        device half* dst_v = v_cache + ulong(kv_slot) * kv_dim + kv_h * head_dim;
        for (uint d = lane; d < head_dim; d += 32u) {
            dst_v[d] = src_v[d];
        }
    }

    float head_scale = 1.0f;
    bool has_qk_norm = (flags & 2u) != 0u;
    if (has_qk_norm) {
        float sum_sq = 0.0f;
        for (uint d = lane; d < head_dim; d += 32u) {
            float v = float(src_head[d]);
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        head_scale = rsqrt(sum_sq / float(head_dim) + norm_eps);
    }

    device half* dst_head = is_q
        ? (q_out + ulong(tok_idx) * q_dim + head_idx * head_dim)
        : (k_cache + ulong(kv_slot) * kv_dim + kv_h * head_dim);
    device const float* norm_w = is_q ? q_norm_w : k_norm_w;

    float pos = float(positions[tok_idx]);
    uint half_dim = head_dim >> 1;
    bool is_neox = (flags & 1u) != 0u;

    for (uint i = lane; i < half_dim; i += 32u) {
        uint idx0 = is_neox ? i : (2u * i);
        uint idx1 = is_neox ? (i + half_dim) : (2u * i + 1u);

        float v0 = float(src_head[idx0]);
        float v1 = float(src_head[idx1]);
        if (has_qk_norm) {
            v0 *= head_scale * norm_w[idx0];
            v1 *= head_scale * norm_w[idx1];
        }

        float angle = pos * inv_freq[i];
        float c = cos(angle);
        float s = sin(angle);

        dst_head[idx0] = half(v0 * c - v1 * s);
        dst_head[idx1] = half(v0 * s + v1 * c);
    }
}

// ============================================================================
// 6. Paged FlashAttention-2 & Split-K FlashDecoding (GQA, Online Softmax)
// ============================================================================
// One signed byte per channel and one FP32 scale per 32 channels.
// The index is in logical FP16 elements, independent of storage format.
struct KVGroup8 { char4 codes[8]; float scale; };

inline half4 kv_read4(device const half* cache, ulong offset, uint lane) {
#ifdef CARBON_KV_Q8
    ulong i = offset/4 + lane;
    device const KVGroup8& block = reinterpret_cast<device const KVGroup8*>(cache)[i/8];
    return half4(float4(block.codes[i%8])*block.scale);
#else
    return reinterpret_cast<device const half4*>(cache+offset)[lane];
#endif
}

#ifdef CARBON_KV_Q8
kernel void pack_kv8(device const half* keys [[buffer(0)]],
                     device const half* values [[buffer(1)]],
                     device const int* slots [[buffer(2)]],
                     device KVGroup8* packed_k [[buffer(3)]],
                     device KVGroup8* packed_v [[buffer(4)]],
                     constant uint& groups [[buffer(5)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    ulong src = (ulong(group.y)*groups + group.x)*32 + lane;
    ulong dst = ulong(slots[group.y])*groups + group.x;
    for (uint i=0; i<2; ++i) {
        float value = float(i ? values[src] : keys[src]);
        float scale = max(simd_max(abs(value))/127.0f, 1e-20f);
        device KVGroup8& out = i ? packed_v[dst] : packed_k[dst];
        if (!lane) out.scale = scale;
        reinterpret_cast<device char*>(out.codes)[lane] = char(clamp(rint(value/scale), -127.0f, 127.0f));
    }
}
#endif

// Kernel 6A: Ragged Paged Causal FlashAttention (handles arbitrary mix of prefill & decode!)
// Grid: threadgroups = (num_q_heads, max_q_len_across_seqs, num_seqs),
//       threads_per_threadgroup = (128, 1, 1) -> 4 simdgroups cooperatively scan KV positions!
// Each lane in a 32-wide simdgroup holds up to two float4 chunks (supports head_dim up to 256, multiple of 4).
kernel void paged_flash_attention_ragged(
    device const half* q             [[buffer(0)]],
    device const half* k_cache       [[buffer(1)]],
    device const half* v_cache       [[buffer(2)]],
    device const SequenceAttnMetaGPU* seq_meta [[buffer(3)]],
    device const int* block_tables   [[buffer(4)]],
    device half* attn_out            [[buffer(5)]],
    constant uint& num_q_heads       [[buffer(6)]],
    constant uint& num_kv_heads      [[buffer(7)]],
    constant uint& head_dim          [[buffer(8)]],
    constant float& scale            [[buffer(9)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint q_head = tgid.x;
    uint q_local = tgid.y;
    uint seq_idx = tgid.z;

    SequenceAttnMetaGPU meta = seq_meta[seq_idx];
    if (int(q_local) >= meta.q_len) return;

    uint q_tok = uint(meta.q_start) + q_local;
    uint causal_kv_len = uint(meta.kv_len - meta.q_len) + q_local + 1u;
    uint gqa_ratio = num_q_heads / num_kv_heads;
    uint kv_head = q_head / gqa_ratio;

    uint q_dim = num_q_heads * head_dim;
    uint kv_dim = num_kv_heads * head_dim;
    uint vec4_dim = head_dim >> 2;  // e.g. 16 for head_dim=64, 32 for head_dim=128, 64 for head_dim=256

    device const half4* q_vec_ptr = reinterpret_cast<device const half4*>(
        q + ulong(q_tok) * q_dim + q_head * head_dim);
    device const int* seq_blocks = block_tables + meta.block_table_offset;

    // Register cache for query head (supports head_dim <= 256 -> at most 2 float4s per lane)
    float4 q_reg0 = (lane < vec4_dim) ? float4(q_vec_ptr[lane]) : float4(0.0f);
    float4 q_reg1 = (lane + 32u < vec4_dim) ? float4(q_vec_ptr[lane + 32u]) : float4(0.0f);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    // 4 simdgroups stride across causal KV history: t = sg_id, sg_id + 4, ...
    for (uint t = sg_id; t < causal_kv_len; t += 4u) {
        int phys_block = seq_blocks[t >> 4];
        ulong phys_slot = ulong(phys_block * KV_BLOCK_SIZE) + ulong(t & 15u);

        ulong offset = phys_slot * kv_dim + kv_head * head_dim;

        float qk = 0.0f;
        if (lane < vec4_dim) {
            qk += dot(q_reg0, float4(kv_read4(k_cache, offset, lane)));
        }
        if (lane + 32u < vec4_dim) {
            qk += dot(q_reg1, float4(kv_read4(k_cache, offset, lane + 32u)));
        }
        float score = simd_sum(qk) * scale;

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float beta = exp(score - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;

        if (lane < vec4_dim) {
            acc0 = acc0 * alpha + beta * float4(kv_read4(v_cache, offset, lane));
        }
        if (lane + 32u < vec4_dim) {
            acc1 = acc1 * alpha + beta * float4(kv_read4(v_cache, offset, lane + 32u));
        }
    }

    // Merge online softmax across the 4 simdgroups via threadgroup shared memory
    threadgroup float shared_m[4];
    threadgroup float shared_l[4];
    threadgroup float4 shared_acc[4][64]; // Up to 64 float4s = head_dim 256

    if (lane == 0) {
        shared_m[sg_id] = m_i;
        shared_l[sg_id] = l_i;
    }
    if (lane < vec4_dim) {
        shared_acc[sg_id][lane] = acc0;
    }
    if (lane + 32u < vec4_dim) {
        shared_acc[sg_id][lane + 32u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float m_max = -INFINITY;
        for (uint s = 0; s < 4u; ++s) {
            if (shared_l[s] > 0.0f) m_max = max(m_max, shared_m[s]);
        }
        float l_sum = 0.0f;
        float w[4];
        for (uint s = 0; s < 4u; ++s) {
            if (shared_l[s] > 0.0f) {
                w[s] = exp(shared_m[s] - m_max);
                l_sum += shared_l[s] * w[s];
            } else {
                w[s] = 0.0f;
            }
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

        device half4* out_ptr = reinterpret_cast<device half4*>(
            attn_out + ulong(q_tok) * q_dim + q_head * head_dim);

        if (lane < vec4_dim) {
            float4 sum_v = shared_acc[0][lane] * w[0] +
                           shared_acc[1][lane] * w[1] +
                           shared_acc[2][lane] * w[2] +
                           shared_acc[3][lane] * w[3];
            out_ptr[lane] = half4(sum_v * inv_l);
        }
        if (lane + 32u < vec4_dim) {
            uint idx = lane + 32u;
            float4 sum_v = shared_acc[0][idx] * w[0] +
                           shared_acc[1][idx] * w[1] +
                           shared_acc[2][idx] * w[2] +
                           shared_acc[3][idx] * w[3];
            out_ptr[idx] = half4(sum_v * inv_l);
        }
    }
}

// Kernel 6B: Split-K FlashDecoding for Long-Context Low-Batch Decode (Saturates All GPU Cores!)
// Grid: (num_q_heads, num_splits, num_seqs), threads = 128 (4 simdgroups)
kernel void paged_flash_decoding_splitk(
    device const half* q             [[buffer(0)]],
    device const half* k_cache       [[buffer(1)]],
    device const half* v_cache       [[buffer(2)]],
    device const SequenceAttnMetaGPU* seq_meta [[buffer(3)]],
    device const int* block_tables   [[buffer(4)]],
    device float* partial_ml         [[buffer(5)]], // [num_seqs, num_q_heads, num_splits, 2]
    device float* partial_acc        [[buffer(6)]], // [num_seqs, num_q_heads, num_splits, head_dim]
    constant uint& num_q_heads       [[buffer(7)]],
    constant uint& num_kv_heads      [[buffer(8)]],
    constant uint& head_dim          [[buffer(9)]],
    constant uint& num_splits        [[buffer(10)]],
    constant float& scale            [[buffer(11)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint q_head = tgid.x;
    uint split_id = tgid.y;
    uint seq_idx = tgid.z;

    SequenceAttnMetaGPU meta = seq_meta[seq_idx];
    uint kv_len = uint(meta.kv_len);
    uint chunk_len = (kv_len + num_splits - 1u) / num_splits;
    uint t_start = split_id * chunk_len;
    uint t_end = min(kv_len, t_start + chunk_len);

    ulong ml_idx = ((ulong(seq_idx) * num_q_heads + q_head) * num_splits + split_id) * 2ul;
    ulong acc_base = ((ulong(seq_idx) * num_q_heads + q_head) * num_splits + split_id) * head_dim;

    if (t_start >= t_end) {
        if (sg_id == 0 && lane == 0) {
            partial_ml[ml_idx + 0] = -INFINITY;
            partial_ml[ml_idx + 1] = 0.0f;
        }
        return;
    }

    uint q_tok = uint(meta.q_start);
    uint gqa_ratio = num_q_heads / num_kv_heads;
    uint kv_head = q_head / gqa_ratio;
    uint q_dim = num_q_heads * head_dim;
    uint kv_dim = num_kv_heads * head_dim;
    uint vec4_dim = head_dim >> 2;

    device const half4* q_vec_ptr = reinterpret_cast<device const half4*>(
        q + ulong(q_tok) * q_dim + q_head * head_dim);
    device const int* seq_blocks = block_tables + meta.block_table_offset;

    float4 q_reg0 = (lane < vec4_dim) ? float4(q_vec_ptr[lane]) : float4(0.0f);
    float4 q_reg1 = (lane + 32u < vec4_dim) ? float4(q_vec_ptr[lane + 32u]) : float4(0.0f);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint t = t_start + sg_id; t < t_end; t += 4u) {
        int phys_block = seq_blocks[t >> 4];
        ulong phys_slot = ulong(phys_block * KV_BLOCK_SIZE) + ulong(t & 15u);

        ulong offset = phys_slot * kv_dim + kv_head * head_dim;

        float qk = 0.0f;
        if (lane < vec4_dim) qk += dot(q_reg0, float4(kv_read4(k_cache, offset, lane)));
        if (lane + 32u < vec4_dim) qk += dot(q_reg1, float4(kv_read4(k_cache, offset, lane + 32u)));
        float score = simd_sum(qk) * scale;

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float beta = exp(score - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;

        if (lane < vec4_dim) acc0 = acc0 * alpha + beta * float4(kv_read4(v_cache, offset, lane));
        if (lane + 32u < vec4_dim) acc1 = acc1 * alpha + beta * float4(kv_read4(v_cache, offset, lane + 32u));
    }

    threadgroup float shared_m[4];
    threadgroup float shared_l[4];
    threadgroup float4 shared_acc[4][64];

    if (lane == 0) {
        shared_m[sg_id] = m_i;
        shared_l[sg_id] = l_i;
    }
    if (lane < vec4_dim) shared_acc[sg_id][lane] = acc0;
    if (lane + 32u < vec4_dim) shared_acc[sg_id][lane + 32u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float m_max = -INFINITY;
        for (uint s = 0; s < 4u; ++s) {
            if (shared_l[s] > 0.0f) m_max = max(m_max, shared_m[s]);
        }
        float l_sum = 0.0f;
        float w[4];
        for (uint s = 0; s < 4u; ++s) {
            if (shared_l[s] > 0.0f) {
                w[s] = exp(shared_m[s] - m_max);
                l_sum += shared_l[s] * w[s];
            } else {
                w[s] = 0.0f;
            }
        }
        if (lane == 0) {
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
        device float4* dst_acc4 = reinterpret_cast<device float4*>(partial_acc + acc_base);
        if (lane < vec4_dim) {
            dst_acc4[lane] = shared_acc[0][lane] * w[0] + shared_acc[1][lane] * w[1] +
                             shared_acc[2][lane] * w[2] + shared_acc[3][lane] * w[3];
        }
        if (lane + 32u < vec4_dim) {
            uint idx = lane + 32u;
            dst_acc4[idx] = shared_acc[0][idx] * w[0] + shared_acc[1][idx] * w[1] +
                            shared_acc[2][idx] * w[2] + shared_acc[3][idx] * w[3];
        }
    }
}

kernel void paged_flash_decoding_reduce(
    device const SequenceAttnMetaGPU* seq_meta [[buffer(0)]],
    device const float* partial_ml   [[buffer(1)]],
    device const float* partial_acc  [[buffer(2)]],
    device half* attn_out            [[buffer(3)]],
    constant uint& num_q_heads       [[buffer(4)]],
    constant uint& head_dim          [[buffer(5)]],
    constant uint& num_splits        [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    // 1 simdgroup (32 threads) per (q_head, seq_idx)
    uint q_head = tgid.x;
    uint seq_idx = tgid.y;
    uint q_tok = uint(seq_meta[seq_idx].q_start);
    uint q_dim = num_q_heads * head_dim;
    uint vec4_dim = head_dim >> 2;

    ulong base_split = (ulong(seq_idx) * num_q_heads + q_head) * num_splits;

    float m_max = -INFINITY;
    for (uint s = 0; s < num_splits; ++s) {
        float l_s = partial_ml[(base_split + s) * 2ul + 1ul];
        if (l_s > 0.0f) {
            m_max = max(m_max, partial_ml[(base_split + s) * 2ul + 0ul]);
        }
    }

    float l_sum = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint s = 0; s < num_splits; ++s) {
        float m_s = partial_ml[(base_split + s) * 2ul + 0ul];
        float l_s = partial_ml[(base_split + s) * 2ul + 1ul];
        if (l_s <= 0.0f) continue;
        float w = exp(m_s - m_max);
        l_sum += l_s * w;

        device const float4* src4 = reinterpret_cast<device const float4*>(
            partial_acc + (base_split + s) * head_dim);
        if (lane < vec4_dim) acc0 += src4[lane] * w;
        if (lane + 32u < vec4_dim) acc1 += src4[lane + 32u] * w;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device half4* out4 = reinterpret_cast<device half4*>(
        attn_out + ulong(q_tok) * q_dim + q_head * head_dim);
    if (lane < vec4_dim) out4[lane] = half4(acc0 * inv_l);
    if (lane + 32u < vec4_dim) out4[lane + 32u] = half4(acc1 * inv_l);
}

// Kernel 6C: Hardware Matrix-Core Causal FlashAttention-2 Prefill (simdgroup_matrix, BQ=8, BKV=16)
// Aligns BKV=16 1-for-1 with Paged KV physical blocks (KV_BLOCK_SIZE=16) and runs both Q@K^T and P@V
// on Apple M3 Pro hardware matrix units while skipping 100% of upper-triangular future KV blocks!
// Grid: (num_q_heads, ceil(max_q_len / 8), num_seqs), threadsPerThreadgroup = (32, 1, 1) (1 simdgroup)
kernel void paged_flash_prefill_mma(
    device const half* q             [[buffer(0)]],
    device const half* k_cache       [[buffer(1)]],
    device const half* v_cache       [[buffer(2)]],
    device const SequenceAttnMetaGPU* seq_meta [[buffer(3)]],
    device const int* block_tables   [[buffer(4)]],
    device half* attn_out            [[buffer(5)]],
    constant uint& num_q_heads       [[buffer(6)]],
    constant uint& num_kv_heads      [[buffer(7)]],
    constant uint& head_dim          [[buffer(8)]],
    constant float& scale            [[buffer(9)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint q_head = tgid.x;
    uint q_local_base = tgid.y * 8u;
    uint seq_idx = tgid.z;

    SequenceAttnMetaGPU meta = seq_meta[seq_idx];
    if (int(q_local_base) >= meta.q_len) return;

    uint valid_rows = min(8u, uint(meta.q_len) - q_local_base);
    uint q_start_pos = uint(meta.kv_len - meta.q_len);
    uint max_causal_kv = q_start_pos + q_local_base + valid_rows;

    uint gqa_ratio = num_q_heads / num_kv_heads;
    uint kv_head = q_head / gqa_ratio;
    uint q_dim = num_q_heads * head_dim;
    uint kv_dim = num_kv_heads * head_dim;
    uint vec4_dim = head_dim >> 2;

    device const int* seq_blocks = block_tables + meta.block_table_offset;

    alignas(16) threadgroup half Qs[8][136];    // head_dim <= 128 (+8 stride)
    alignas(16) threadgroup half KVs[16][136];  // Reused for K[16][D] and V[16][D]
    alignas(16) threadgroup float Ss[8][24];    // Scores [8][16]
    alignas(16) threadgroup half Ps[8][24];     // Softmax probs [8][16]
    alignas(16) threadgroup float Os[8][136];   // Output accumulators [8][D]
    threadgroup float row_m[8];
    threadgroup float row_l[8];

    if (lane < 8u) {
        row_m[lane] = -INFINITY;
        row_l[lane] = 0.0f;
    }

    // Load Qs[8][head_dim] and zero Os[8][head_dim]
    uint total_q_vec4 = 8u * vec4_dim;
    for (uint idx = lane; idx < total_q_vec4; idx += 32u) {
        uint r = idx / vec4_dim;
        uint c4 = idx % vec4_dim;
        *reinterpret_cast<threadgroup float4*>(&Os[r][c4 << 2]) = float4(0.0f);
        if (r < valid_rows) {
            uint q_tok = uint(meta.q_start) + q_local_base + r;
            device const half4* q_src4 = reinterpret_cast<device const half4*>(
                q + ulong(q_tok) * q_dim + q_head * head_dim);
            *reinterpret_cast<threadgroup half4*>(&Qs[r][c4 << 2]) = q_src4[c4];
        } else {
            *reinterpret_cast<threadgroup half4*>(&Qs[r][c4 << 2]) = half4(0.0h);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint r_lane = lane >> 2;   // 0..7 (4 lanes per query row)
    uint c_sub = lane & 3u;    // 0..3
    uint total_kv_vec4 = 16u * vec4_dim;

    for (uint t_base = 0; t_base < max_causal_kv; t_base += 16u) {
        int phys_block = seq_blocks[t_base >> 4];
        ulong block_slot_base = ulong(phys_block * KV_BLOCK_SIZE);
        uint valid_kv = min(16u, max_causal_kv - t_base);

        // 1. Load K[16][head_dim] from single physical KV page!
        for (uint idx = lane; idx < total_kv_vec4; idx += 32u) {
            uint kr = idx / vec4_dim;
            uint kc4 = idx % vec4_dim;
            if (kr < valid_kv) {
                ulong offset = (block_slot_base + kr) * kv_dim + kv_head * head_dim;
                *reinterpret_cast<threadgroup half4*>(&KVs[kr][kc4 << 2]) = kv_read4(k_cache, offset, kc4);
            } else {
                *reinterpret_cast<threadgroup half4*>(&KVs[kr][kc4 << 2]) = half4(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Hardware MMA: S[8, 16] = Qs[8, D] @ K[16, D]^T
        simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < head_dim; d += 8u) {
            simdgroup_matrix<half, 8, 8> q_mat, k0_mat, k1_mat;
            simdgroup_load(q_mat, &Qs[0][d], 136);
            simdgroup_load(k0_mat, &KVs[0][d], 136, ulong2(0), true);
            simdgroup_load(k1_mat, &KVs[8][d], 136, ulong2(0), true);
            simdgroup_multiply_accumulate(s0, q_mat, k0_mat, s0);
            simdgroup_multiply_accumulate(s1, q_mat, k1_mat, s1);
        }
        simdgroup_store(s0, &Ss[0][0], 24);
        simdgroup_store(s1, &Ss[0][8], 24);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Causal mask + Online Softmax row update (4 lanes per row `r_lane`)
        uint q_pos = q_start_pos + q_local_base + r_lane;
        float local_max = -INFINITY;
        for (uint c = c_sub; c < 16u; c += 4u) {
            uint kv_pos = t_base + c;
            float sc = (r_lane < valid_rows && c < valid_kv && kv_pos <= q_pos)
                           ? (Ss[r_lane][c] * scale)
                           : -INFINITY;
            Ss[r_lane][c] = sc;
            local_max = max(local_max, sc);
        }
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 1));

        float m_prev = row_m[r_lane];
        float m_new = max(m_prev, local_max);
        float alpha = (m_prev == -INFINITY) ? 0.0f : exp(m_prev - m_new);

        float local_sum = 0.0f;
        for (uint c = c_sub; c < 16u; c += 4u) {
            float sc = Ss[r_lane][c];
            float p = (sc == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(sc - m_new);
            Ps[r_lane][c] = half(p);
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 1);

        if (c_sub == 0u) {
            row_m[r_lane] = m_new;
            row_l[r_lane] = row_l[r_lane] * alpha + local_sum;
        }

        // Rescale Os[r_lane][0..D-1] *= alpha
        for (uint c4 = c_sub; c4 < vec4_dim; c4 += 4u) {
            *reinterpret_cast<threadgroup float4*>(&Os[r_lane][c4 << 2]) *= alpha;
        }

        // 4. Load V[16][head_dim] from single physical KV page!
        for (uint idx = lane; idx < total_kv_vec4; idx += 32u) {
            uint vr = idx / vec4_dim;
            uint vc4 = idx % vec4_dim;
            if (vr < valid_kv) {
                ulong offset = (block_slot_base + vr) * kv_dim + kv_head * head_dim;
                *reinterpret_cast<threadgroup half4*>(&KVs[vr][vc4 << 2]) = kv_read4(v_cache, offset, vc4);
            } else {
                *reinterpret_cast<threadgroup half4*>(&KVs[vr][vc4 << 2]) = half4(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Hardware MMA: Os[8, D] += Ps[8, 16] @ V[16, D]
        simdgroup_matrix<half, 8, 8> p0_mat, p1_mat;
        simdgroup_load(p0_mat, &Ps[0][0], 24);
        simdgroup_load(p1_mat, &Ps[0][8], 24);
        for (uint d = 0; d < head_dim; d += 8u) {
            simdgroup_matrix<float, 8, 8> o_mat;
            simdgroup_matrix<half, 8, 8> v0_mat, v1_mat;
            simdgroup_load(o_mat, &Os[0][d], 136);
            simdgroup_load(v0_mat, &KVs[0][d], 136);
            simdgroup_load(v1_mat, &KVs[8][d], 136);
            simdgroup_multiply_accumulate(o_mat, p0_mat, v0_mat, o_mat);
            simdgroup_multiply_accumulate(o_mat, p1_mat, v1_mat, o_mat);
            simdgroup_store(o_mat, &Os[0][d], 136);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Normalize Os by 1 / row_l and store half4 to attn_out
    for (uint idx = lane; idx < total_q_vec4; idx += 32u) {
        uint r = idx / vec4_dim;
        uint c4 = idx % vec4_dim;
        if (r < valid_rows) {
            float l_val = row_l[r];
            float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            uint q_tok = uint(meta.q_start) + q_local_base + r;
            device half4* dst4 = reinterpret_cast<device half4*>(
                attn_out + ulong(q_tok) * q_dim + q_head * head_dim);
            float4 oval = *reinterpret_cast<threadgroup float4*>(&Os[r][c4 << 2]);
            dst4[c4] = half4(oval * inv_l);
        }
    }
}

// ============================================================================
// 7. On-GPU Parallel ArgMax (Eliminates 256 KB/token Logits Readback on Greedy!)
// ============================================================================
kernel void argmax_fp16(
    device const half* logits        [[buffer(0)]],
    device int* out_ids              [[buffer(1)]],
    constant uint& vocab_size        [[buffer(2)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    device const half* row = logits + ulong(tgid) * vocab_size;

    float best_val = -INFINITY;
    int best_idx = 0;

    for (uint i = tid; i < vocab_size; i += 256u) {
        float v = float(row[i]);
        if (v > best_val || (v == best_val && int(i) < best_idx)) {
            best_val = v;
            best_idx = int(i);
        }
    }

    // Intra-simdgroup tournament reduction
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float other_val = simd_shuffle_xor(best_val, offset);
        int other_idx = simd_shuffle_xor(best_idx, offset);
        if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    threadgroup float sg_vals[8];
    threadgroup int sg_idxs[8];
    if (lane == 0) {
        sg_vals[sg_id] = best_val;
        sg_idxs[sg_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float v = (lane < 8u) ? sg_vals[lane] : -INFINITY;
        int idx = (lane < 8u) ? sg_idxs[lane] : 0x7fffffff;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_xor(v, offset);
            int oi = simd_shuffle_xor(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            out_ids[tgid] = idx;
        }
    }
}

// Exact top-k selection. Each SIMD group first reduces 256 contiguous logits.
// The merge only needs to revisit the block containing the previous winner.
struct RowSampling {
    uint k;
    float inv_temp, top_p, min_p, uniform;
};
struct Candidate { float score; uint id; };
struct SampleBlock { Candidate best; float mass; };
constant uint kFullDistribution = 0xffffffffu;

inline bool better(Candidate a, Candidate b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

inline Candidate simd_best(Candidate a) {
    float score = simd_max(a.score);
    uint id = simd_min(a.score == score ? a.id : 0xffffffffu);
    return {score, id};
}

inline Candidate block_best(device const half* row, uint vocab, uint block, uint lane,
                            Candidate previous) {
    Candidate best = {-INFINITY, 0xffffffffu};
    for (uint i = block*256 + lane; i < min(vocab, (block+1)*256); i += 32) {
        Candidate item = {float(row[i]), i};
        if (better(previous, item) && better(item, best)) best = item;
    }
    return simd_best(best);
}

kernel void sample_blocks(device const half* logits [[buffer(0)]],
                          device SampleBlock* blocks [[buffer(1)]],
                          constant uint& vocab [[buffer(2)]],
                          device const RowSampling* params [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    RowSampling p = params[group.y];
    if (!p.k) return;
    Candidate best = block_best(logits + ulong(group.y)*vocab, vocab, group.x, lane,
                                {INFINITY, 0u});
    float mass = 0;
    if (p.k == kFullDistribution) {
        device const half* row = logits + ulong(group.y)*vocab;
        for (uint i=group.x*256+lane; i<min(vocab,(group.x+1)*256); i+=32)
            mass += exp((float(row[i])-best.score)*p.inv_temp);
        mass = simd_sum(mass);
    }
    if (lane == 0) blocks[group.y*((vocab+255)/256)+group.x] = {best, mass};
}

// One SIMD group per row. Logit ties use the lowest token ID, as on CPU.
kernel void sample_rows(device const half* logits [[buffer(0)]],
                        device const SampleBlock* blocks [[buffer(1)]],
                        constant uint& vocab [[buffer(2)]],
                        device const RowSampling* params [[buffer(3)]],
                        device int* ids [[buffer(4)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    RowSampling p = params[row];
    if (!p.k) return;
    uint count = (vocab+255)/256;
    threadgroup Candidate heads[1024];
    threadgroup Candidate sorted[64];
    blocks += row*count;
    // Unrestricted temperature sampling uses a two-level CDF in token-ID
    // order. Normalize the block totals to a common peak before drawing.
    if (p.k == kFullDistribution) {
        float peak = -INFINITY;
        for (uint b=lane; b<count; b+=32) peak = max(peak,blocks[b].best.score);
        peak = simd_max(peak);
        for (uint b=lane; b<count; b+=32)
            heads[b].score = blocks[b].mass * exp((blocks[b].best.score-peak)*p.inv_temp);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane != 0) return;
        float total = 0;
        for (uint b=0; b<count; ++b) total += heads[b].score;
        float target = p.uniform*total, prefix = 0;
        uint b = 0;
        while (b+1 < count && prefix+heads[b].score < target) prefix += heads[b++].score;
        uint end = min(vocab,(b+1)*256);
        device const half* values = logits + ulong(row)*vocab;
        float cdf = 0;
        for (uint i=b*256; i<end; ++i) {
            cdf += exp((float(values[i])-peak)*p.inv_temp);
            if (cdf >= target-prefix || i+1 == end) {
                ids[row] = i;
                return;
            }
        }
        return;
    }
    for (uint b=lane; b<count; b+=32) heads[b] = blocks[b].best;
    for (uint i=0; i<p.k; ++i) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Candidate best = {-INFINITY, 0xffffffffu};
        for (uint b=lane; b<count; b+=32)
            if (better(heads[b],best)) best = heads[b];
        best = simd_best(best);
        if (best.id >= vocab) {
            if (lane == 0) ids[row] = i ? sorted[0].id : 0;
            return;
        }
        if (lane == 0) sorted[i] = best;
        if (i+1 < p.k) {
            uint b = best.id/256;
            Candidate next = block_best(logits + ulong(row)*vocab, vocab, b, lane, best);
            if (lane == 0) heads[b] = next;
        }
    }
    if (lane != 0) return;
    if (p.k == 1) {
        ids[row] = sorted[0].id;
        return;
    }
    float peak = sorted[0].score, sum = 0;
    for (uint i=0; i<p.k; ++i) {
        sorted[i].score = exp((sorted[i].score-peak)*p.inv_temp);
        sum += sorted[i].score;
    }
    float kept = 0;
    uint n = 0;
    for (uint i=0; i<p.k; ++i) {
        if (i && sorted[i].score < p.min_p) break;
        kept += sorted[i].score;
        n = i+1;
        if (p.top_p < 0.9999f && kept >= p.top_p*sum) break;
    }
    float target = p.uniform*kept, cdf = 0;
    for (uint i=0; i<n; ++i) {
        cdf += sorted[i].score;
        if (target <= cdf || i+1 == n) {
            ids[row] = sorted[i].id;
            return;
        }
    }
}

// GGML K blocks. A lane reads 16 contiguous weights, the smallest Q6_K scale
// group. Keep the block scales in float until the FP16 activation boundary.
constant uint kFormat [[function_constant(0)]];
constant bool kSwiGLU [[function_constant(1)]];
struct KValues { half4 v[4]; };

// Each Q4_K block packs eight 6-bit scale/minimum pairs in 12 bytes.
inline float2 q4_k_factors(device const uchar* block, uint g) {
    device const uchar* s = block + 4;
    uint scale = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
    uint minimum = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
    return float2(*reinterpret_cast<device const half2*>(block)) * float2(scale, minimum);
}

inline KValues read_k16(device const uchar* data, device const half* scales, uint row, uint K, uint k) {
    ulong block = (ulong(row) * K + k) >> 8;
    uint i = k & 255;
    KValues result;
    if (kFormat == 1) {
        ulong group = (ulong(row) * K + k) / 32;
        device const uchar4* q = reinterpret_cast<device const uchar4*>(data + group*16);
        float d = float(scales[group]);
        for (uint j=0; j<4; ++j)
            result.v[j] = half4((float4((q[j] >> ((k&16)/4)) & 15) - 8.0f) * d);
    } else if (kFormat == 12) {
        device const uchar* b = data + block * 144;
        uint g = i >> 5;
        float2 factors = q4_k_factors(b, g);
        device const uchar4* q = reinterpret_cast<device const uchar4*>(b + 16 + (g/2)*32 + (i&31));
        for (uint j=0; j<4; ++j)
            result.v[j] = half4(float4((q[j] >> ((g&1)*4)) & 15) * factors.x - factors.y);
    } else {
        // Q6_K has a 210-byte stride. Only two-byte alignment is guaranteed.
        device const uchar* b = data + block * 210;
        uint h = i >> 7, g = (i >> 5) & 3;
        float d = float(*reinterpret_cast<device const half*>(b+208)) * float(as_type<char>(b[192+i/16]));
        device const packed_ushort2* lo = reinterpret_cast<device const packed_ushort2*>(b + h*64 + (g&1)*32 + (i&31));
        device const packed_ushort2* hi = reinterpret_cast<device const packed_ushort2*>(b + 128 + h*32 + (i&31));
        for (uint j=0; j<4; ++j) {
            uchar4 l = (as_type<uchar4>(lo[j]) >> ((g/2)*4)) & 15;
            uchar4 u = (as_type<uchar4>(hi[j]) >> (g*2)) & 3;
            result.v[j] = half4((float4(l | (u << 4)) - 32.0f) * d);
        }
    }
    return result;
}

kernel void k_embedding(device const int* ids [[buffer(0)]],
                        device const uchar* data [[buffer(1)]],
                        device half4* out [[buffer(2)]],
                        constant uint& K [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x * 16 >= K) return;
    KValues w = read_k16(data, nullptr, ids[gid.y], K, gid.x*16);
    for (uint j=0; j<4; ++j) out[gid.y*(K/4) + gid.x*4 + j] = w.v[j];
}

struct KShape { uint M, N, K, flags; };
#define K_LINEAR_ARGS \
    device const half4* x [[buffer(0)]], device const uchar* data [[buffer(1)]], \
    device const float* bias [[buffer(2)]], device const half* residual [[buffer(3)]], \
    device half* y [[buffer(4)]], constant KShape& shape [[buffer(5)]], \
    device const half* scales [[buffer(6)]], \
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

inline void k_store(float a, float u, uint m, uint n, constant KShape& shape,
                    device const float* bias, device const half* residual, device half* y) {
    uint idx = m * shape.N + n;
    if (kSwiGLU) a = (a / (1.0f + exp(-a))) * u;
    if (shape.flags & 1) a += bias[n];
    if (shape.flags & 2) a += float(residual[idx]);
    y[idx] = half(a);
}

// No threadgroup cache or barriers in the decode path.
// Process each Q4_K byte once, sharing input sums across gate and up.
// Eight lanes span a 256-weight block, two per pair of scale groups.
inline float k4_wide(device const uchar* data, uint row, uint K, uint t,
                     thread const float4* x, float2 sums) {
    device const uchar* b = data + (ulong(row)*(K/256) + t/8)*144;
    uint g=(t%8)&6;
    float2 lo=q4_k_factors(b,g), hi=q4_k_factors(b,g+1);
    uint4 words = reinterpret_cast<device const uint4*>(b+16)[t%8];
    float4 a(0), u(0);
    #pragma clang loop unroll(full)
    for (uint j=0; j<4; ++j) {
        uchar4 q=as_type<uchar4>(words[j]);
        a+=x[j]*float4(q&15);
        u+=x[j+4]*float4(q>>4);
    }
    return dot(a,float4(lo.x))+dot(u,float4(hi.x))-dot(sums,float2(lo.y,hi.y));
}

// A Q6_K lane consumes eight positions in all four 32-weight groups
// sharing the same high bits. Only 2-byte alignment is guaranteed.
inline float k6_wide(device const uchar* data, uint row, uint K, uint t,
                     thread const float4* x) {
    device const uchar* b = data + (ulong(row)*(K/256) + t/8)*210;
    uint h=(t/4)%2, off=(t%4)*8;
    device const packed_ushort2* lo = reinterpret_cast<device const packed_ushort2*>(b+h*64+off);
    device const packed_ushort2* hi = reinterpret_cast<device const packed_ushort2*>(b+128+h*32+off);
    float d=float(*reinterpret_cast<device const half*>(b+208));
    float acc=0;
    #pragma clang loop unroll(full)
    for (uint g=0; g<4; ++g) {
        float scale=float(as_type<char>(b[192+h*8+2*g+off/16]));
        float4 prod(0);
        for (uint j=0; j<2; ++j) {
            uchar4 low=(as_type<uchar4>(lo[(g%2)*8+j])>>((g/2)*4))&15;
            uchar4 high=(as_type<uchar4>(hi[j])>>(2*g))&3;
            prod+=x[g*2+j]*(float4(low | (high<<4))-32.0f);
        }
        acc+=dot(prod,float4(scale));
    }
    return acc*d;
}

kernel void k_paired(K_LINEAR_ARGS) {
    uint n=group.x*4+tid/32, lane=tid%32;
    if (n>=shape.N) return;
    float a=0, u=0;
    for (uint t=lane; t<shape.K/32; t+=32) {
        float4 v[8];
        if (kFormat == 14) {
            uint p=(t/4)*32+(t%4)*2;
            for (uint g=0; g<4; ++g) {
                v[2*g]=float4(x[p+8*g]);
                v[2*g+1]=float4(x[p+8*g+1]);
            }
            a+=k6_wide(data,n,shape.K,t,v);
            if (kSwiGLU) u+=k6_wide(data,n+shape.N,shape.K,t,v);
        } else {
            uint p=(t/2)*16+(t%2)*4;
            float2 sums(0);
            for (uint j=0; j<4; ++j) {
                v[j]=float4(x[p+j]);
                v[j+4]=float4(x[p+j+8]);
                sums+=float2(dot(v[j],float4(1)),dot(v[j+4],float4(1)));
            }
            a+=k4_wide(data,n,shape.K,t,v,sums);
            if (kSwiGLU) u+=k4_wide(data,n+shape.N,shape.K,t,v,sums);
        }
    }
    float g=simd_sum(a), v=kSwiGLU ? simd_sum(u) : 0;
    if (lane==0) k_store(g,v,0,n,shape,bias,residual,y);
}

kernel void k_single(K_LINEAR_ARGS) {
    uint n = group.x*4 + tid/32, lane = tid%32;
    if (n >= shape.N) return;
    float4 a(0), u(0);
    for (uint k=lane*16; k<shape.K; k+=512) {
        KValues w = read_k16(data,scales,n,shape.K,k), up;
        if (kSwiGLU) up = read_k16(data,scales,n+shape.N,shape.K,k);
        for (uint j=0; j<4; ++j) {
            float4 v = float4(x[k/4+j]);
            a += v * float4(w.v[j]);
            if (kSwiGLU) u += v * float4(up.v[j]);
        }
    }
    float g = simd_sum(dot(a,float4(1))), v = kSwiGLU ? simd_sum(dot(u,float4(1))) : 0;
    if (lane == 0) k_store(g,v,0,n,shape,bias,residual,y);
}

kernel void k_gemv(K_LINEAR_ARGS) {
    uint n = group.x*4 + tid/32, lane = tid%32;
    if (n >= shape.N) return;
    float a[8] = {}, u[8] = {};
    for (uint k=lane*16; k<shape.K; k+=512) {
        KValues w = read_k16(data,scales,n,shape.K,k), up;
        if (kSwiGLU) up = read_k16(data,scales,n+shape.N,shape.K,k);
        for (uint m=0; m<8; ++m) {
            if (m>=shape.M) break;
            for (uint j=0; j<4; ++j) {
                float4 v = float4(x[(m*shape.K+k)/4+j]);
                a[m] += dot(v,float4(w.v[j]));
                if (kSwiGLU) u[m] += dot(v,float4(up.v[j]));
            }
        }
    }
    for (uint m=0; m<shape.M; ++m) {
        float g = simd_sum(a[m]), v = kSwiGLU ? simd_sum(u[m]) : 0;
        if (lane == 0) k_store(g,v,m,n,shape,bias,residual,y);
    }
}

// Four SIMD groups cover a 16x64 or 64x64 tile. Scratch for the epilogue
// holds just one 8x8 fragment per SIMD group, including in the fused path.
template<uint BM>
kernel void k_gemm(K_LINEAR_ARGS) {
    constexpr uint R = BM == 16 ? 2 : 4;
    constexpr uint C = BM == 16 ? 2 : 4;
    alignas(16) threadgroup half xs[BM][40], ws[64][40], us[64][40];
    alignas(16) threadgroup float ga[256], ua[256];
    uint sg = tid/32, lane = tid%32;
    uint m0 = group.y*BM, n0 = group.x*64;
    uint sm = BM == 16 ? 0 : (sg/2)*32, sn = BM == 16 ? sg*16 : (sg%2)*32;
    simdgroup_matrix<float,8,8> a[R][C], u[R][C];
    for (uint r=0;r<R;++r) for (uint c=0;c<C;++c) {
        a[r][c] = make_filled_simdgroup_matrix<float,8,8>(0);
        if (kSwiGLU) u[r][c] = make_filled_simdgroup_matrix<float,8,8>(0);
    }
    for (uint k=0;k<shape.K;k+=32) {
        for (uint t=tid;t<BM*8;t+=128) {
            uint m=m0+t/8;
            *reinterpret_cast<threadgroup half4*>(&xs[t/8][(t%8)*4]) =
                m<shape.M ? x[(m*shape.K+k)/4+t%8] : half4(0);
        }
        uint n=n0+tid/2, off=(tid%2)*16;
        KValues w={}, up={};
        if (n<shape.N) {
            w=read_k16(data,scales,n,shape.K,k+off);
            if (kSwiGLU) up=read_k16(data,scales,n+shape.N,shape.K,k+off);
        }
        for (uint j=0;j<4;++j) {
            *reinterpret_cast<threadgroup half4*>(&ws[tid/2][off+j*4]) = w.v[j];
            if (kSwiGLU) *reinterpret_cast<threadgroup half4*>(&us[tid/2][off+j*4]) = up.v[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk=0;kk<32;kk+=8) {
            simdgroup_matrix<half,8,8> v[R], b;
            for (uint r=0;r<R;++r) simdgroup_load(v[r],&xs[sm+r*8][kk],40);
            for (uint c=0;c<C;++c) {
                simdgroup_load(b,&ws[sn+c*8][kk],40,ulong2(0),true);
                for (uint r=0;r<R;++r) simdgroup_multiply_accumulate(a[r][c],v[r],b,a[r][c]);
                if (kSwiGLU) {
                    simdgroup_load(b,&us[sn+c*8][kk],40,ulong2(0),true);
                    for (uint r=0;r<R;++r) simdgroup_multiply_accumulate(u[r][c],v[r],b,u[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r=0;r<R;++r) for (uint c=0;c<C;++c) {
        simdgroup_store(a[r][c],ga+64*sg,8);
        if (kSwiGLU) simdgroup_store(u[r][c],ua+64*sg,8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t=lane;t<64;t+=32) {
            uint m=m0+sm+r*8+t/8, n=n0+sn+c*8+t%8;
            if (m<shape.M && n<shape.N)
                k_store(ga[64*sg+t],kSwiGLU?ua[64*sg+t]:0,m,n,shape,bias,residual,y);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("k_gemm16")]] kernel void k_gemm<16>(K_LINEAR_ARGS);
template [[host_name("k_gemm64")]] kernel void k_gemm<64>(K_LINEAR_ARGS);
#undef K_LINEAR_ARGS

// Affine Q4. One SIMD group consumes a contiguous 8x64 tile. Each
// lane holds the same two columns in all eight 8x8 weight fragments.
// See affine_word_index in model_config.h for the matching CPU layout.
inline uint fragment_row(uint lane) { return ((lane >> 1) & 3) | ((lane >> 2) & 4); }
inline uint fragment_col(uint lane) { return ((lane & 1) << 1) | ((lane >> 1) & 4); }

kernel void affine_embedding(device const int* ids [[buffer(0)]],
                             device const uint* w [[buffer(1)]],
                             device const half2* params [[buffer(2)]],
                             device half* y [[buffer(3)]],
                             constant uint& K [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint k=gid.x*8;
    if (k>=K) return;
    uint row=ids[gid.y];
    uint tile=(row/8)*(K/64)+k/64;
    uint lane=((gid.x&4)<<2) | ((row&4)<<1) | ((gid.x&3)<<1) | ((row&2)>>1);
    uint q=w[tile*64+lane*2+(row&1)];
    half2 dm=params[tile*8+(row&7)];
    for (uint j=0; j<8; ++j)
        y[gid.y*K+(k/64)*64+(gid.x&7)+j*8]=fma(half((q>>(4*j))&15),dm.x,dm.y);
}

#define TILE_ARGS \
    device const half* x [[buffer(0)]], device const uint2* w [[buffer(1)]], \
    device const float* bias [[buffer(2)]], device const half* residual [[buffer(3)]], \
    device half* y [[buffer(4)]], constant KShape& shape [[buffer(5)]], \
    device const half4* params [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

inline float2 affine_dot(uint2 q, half4 dm, thread const float* a, float sum) {
    float2 dotq(0);
    #pragma clang loop unroll(full)
    for (uint i=0; i<8; ++i) dotq += a[i]*float2((q>>(4*i))&15);
    return dotq*float2(dm.xz)+sum*float2(dm.yw);
}

constant uint kPartitions [[function_constant(2)]];
inline float4 reduce_parts(float4 v, uint sg, uint id, uint count, threadgroup float4* shared) {
    if (kPartitions==1) return v;
    shared[sg*count+id]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg==0) for (uint i=1; i<kPartitions; ++i) v+=shared[i*count+id];
    return v;
}

kernel void affine_vector(TILE_ARGS) {
    uint t=kPartitions==1 ? group.x*4+sg : group.x;
    if (t*8>=shape.N) return;
    uint r=fragment_row(lane), c=fragment_col(lane);
    uint stride=shape.K/64, delta=(shape.N/8)*stride;
    float2 acc(0), up(0);
    for (uint b=kPartitions==1 ? 0 : sg; b<stride; b+=kPartitions) {
        uint tile=t*stride+b;
        float a[8], sum=0;
        #pragma clang loop unroll(full)
        for (uint i=0; i<8; ++i) {
            a[i]=float(x[b*64+r+i*8]);
            sum+=a[i];
        }
        acc+=affine_dot(w[tile*32+lane],params[tile*4+c/2],a,sum);
        if (kSwiGLU) up+=affine_dot(w[(tile+delta)*32+lane],params[(tile+delta)*4+c/2],a,sum);
    }
    for (ushort i=0; i<3; ++i) {
        ushort mask=i==0 ? 2 : i==1 ? 4 : 16;
        acc+=simd_shuffle_xor(acc,mask);
        if (kSwiGLU) up+=simd_shuffle_xor(up,mask);
    }
    threadgroup float4 partial[8*4];
    if (kPartitions>1) {
        if (r==0) partial[sg*4+c/2]=float4(acc,up);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg!=0) return;
        for (uint i=1; i<kPartitions; ++i) {
            float4 v=partial[i*4+c/2];
            acc+=v.xy;
            if (kSwiGLU) up+=v.zw;
        }
    }
    if (r==0) {
        k_store(acc.x,up.x,0,t*8+c,shape,bias,residual,y);
        k_store(acc.y,up.y,0,t*8+c+1,shape,bias,residual,y);
    }
}

// Each lane supplies two output columns at eight K positions spaced
// eight apart. Read native GGML blocks directly into the same register
// layout as affine Q4, rounding to half only after dequantization.
struct WeightTile { half2 values[8]; };

inline WeightTile load_tile(device const uint2* w, device const half4* params,
                            uint t, uint b, uint stride, uint lane, uint r, uint c) {
    WeightTile out;
    if (kFormat == 5) {
        uint tile=t*stride+b;
        uint2 q=w[tile*32+lane];
        half4 dm=params[tile*4+c/2];
        #pragma clang loop unroll(full)
        for (uint i=0; i<8; ++i)
            out.values[i]=fma(half2((q>>(4*i))&15),dm.xz,dm.yw);
        return out;
    }

    device const uchar* data=reinterpret_cast<device const uchar*>(w);
    #pragma clang loop unroll(full)
    for (uint j=0; j<2; ++j) {
        ulong index=ulong(t*8+c+j)*(stride/4)+b/4;
        if (kFormat == 12) {
            // A byte spans two adjacent 32-weight groups.
            device const uchar* block=data+index*144;
            device const uchar* q=block+16+(b%4)*32+r;
            for (uint h=0; h<2; ++h) {
                uint g=(b%4)*2+h;
                float2 f=q4_k_factors(block,g);
                for (uint i=0; i<4; ++i)
                    out.values[h*4+i][j]=half(float((q[i*8]>>(4*h))&15)*f.x-f.y);
            }
        } else {
            // Q6_K uses a signed scale every 16 weights. The low and
            // high bits are packed separately in each 128-weight half.
            device const uchar* block=data+index*210;
            device const uchar* lo=block+((b/2)%2)*64+r;
            device const uchar* hi=block+128+((b/2)%2)*32+r;
            float d=float(*reinterpret_cast<device const half*>(block+208));
            for (uint i=0; i<8; ++i) {
                uint shift=(b%2)*4;
                uint low=(lo[i*8]>>shift)&15;
                uint high=(hi[(i%4)*8]>>(shift+(i/4)*2))&3;
                float scale=d*float(as_type<char>(block[192+(b%4)*4+i/2]));
                out.values[i][j]=half((float(low | (high<<4))-32.0f)*scale);
            }
        }
    }
    return out;
}

inline simdgroup_matrix<half,8,8> weight_fragment(half2 v) {
    simdgroup_matrix<half,8,8> frag;
    frag.thread_elements()[0]=v.x;
    frag.thread_elements()[1]=v.y;
    return frag;
}

// Keep activations, weights and partial sums in registers, including
// the SwiGLU epilogue. No padded reads on the final query tile.
template<uint R>
kernel void quantized_matmul(TILE_ARGS) {
    uint t=kPartitions==1 ? group.x*4+sg : group.x;
    if (t*8>=shape.N) return;
    uint m0=group.y*(R*8), c=fragment_col(lane), r=fragment_row(lane);
    uint stride=shape.K/64;
    simdgroup_matrix<float,8,8> acc[R], up[R];
    for (uint j=0;j<R;++j) {
        acc[j]=make_filled_simdgroup_matrix<float,8,8>(0);
        if (kSwiGLU) up[j]=make_filled_simdgroup_matrix<float,8,8>(0);
    }
    for (uint b=kPartitions==1 ? 0 : sg;b<stride;b+=kPartitions) {
        WeightTile gate=load_tile(w,params,t,b,stride,lane,r,c), other;
        if (kSwiGLU) other=load_tile(w,params,t+shape.N/8,b,stride,lane,r,c);
        #pragma clang loop unroll(full)
        for (uint i=0;i<8;++i) {
            auto weight=weight_fragment(gate.values[i]);
            simdgroup_matrix<half,8,8> u;
            if (kSwiGLU) u=weight_fragment(other.values[i]);
            for (uint j=0;j<R;++j) {
                simdgroup_matrix<half,8,8> a;
                uint m=min(m0+j*8+r,shape.M-1);
                half2 v=*reinterpret_cast<device const half2*>(x+m*shape.K+b*64+i*8+c);
                a.thread_elements()[0]=v.x;
                a.thread_elements()[1]=v.y;
                simdgroup_multiply_accumulate(acc[j],a,weight,acc[j]);
                if (kSwiGLU) simdgroup_multiply_accumulate(up[j],a,u,up[j]);
            }
        }
    }
    threadgroup float4 partial[8*32];
    if (kPartitions>1) {
        // Split only the one-fragment (8-row) kernel.
        float4 v=float4(acc[0].thread_elements()[0],acc[0].thread_elements()[1],0,0);
        if (kSwiGLU) v.zw=float2(up[0].thread_elements()[0],up[0].thread_elements()[1]);
        v=reduce_parts(v,sg,lane,32,partial);
        if (sg!=0) return;
        acc[0].thread_elements()[0]=v.x;
        acc[0].thread_elements()[1]=v.y;
        if (kSwiGLU) {
            up[0].thread_elements()[0]=v.z;
            up[0].thread_elements()[1]=v.w;
        }
    }
    for (uint j=0;j<R;++j) {
        uint m=m0+j*8+r;
        if (m<shape.M) for (uint i=0;i<2;++i)
            k_store(acc[j].thread_elements()[i],kSwiGLU ? up[j].thread_elements()[i] : 0,
                    m,t*8+c+i,shape,bias,residual,y);
    }
}
template [[host_name("quantized_8")]] kernel void quantized_matmul<1>(TILE_ARGS);
template [[host_name("quantized_16")]] kernel void quantized_matmul<2>(TILE_ARGS);
template [[host_name("quantized_32")]] kernel void quantized_matmul<4>(TILE_ARGS);
template [[host_name("quantized_64")]] kernel void quantized_matmul<8>(TILE_ARGS);
#undef TILE_ARGS

// Head width 128. Retain each query and its online softmax numerator in
// registers throughout the causal scan. Each group visits one KV page at a time.
kernel void paged_flash_128(
    device const half* q [[buffer(0)]],
    device const half* keys [[buffer(1)]],
    device const half* values [[buffer(2)]],
    device const SequenceAttnMetaGPU* seq [[buffer(3)]],
    device const int* tables [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant uint& heads [[buffer(6)]],
    constant uint& kv_heads [[buffer(7)]],
    constant uint& width [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    SequenceAttnMetaGPU meta=seq[group.z];
    uint start=group.y*8, head=group.x;
    if (start>=uint(meta.q_len)) return;
    uint n=min(8u,uint(meta.q_len)-start);
    uint r=fragment_row(lane), c=fragment_col(lane);
    uint token=uint(meta.q_start)+start+min(r,n-1);
    uint qpos=uint(meta.kv_len-meta.q_len)+start;
    uint kvhead=head/(heads/kv_heads), kvstride=kv_heads*128;
    ulong qbase=(ulong(token)*heads+head)*128;
    using H=simdgroup_matrix<half,8,8>;
    using F=simdgroup_matrix<float,8,8>;
    H query[16];
    F acc[16];
    for (uint d=0;d<16;++d) {
        half2 v=*reinterpret_cast<device const half2*>(q+qbase+8*d+c);
        query[d].thread_elements()[0]=v.x;
        query[d].thread_elements()[1]=v.y;
        acc[d]=make_filled_simdgroup_matrix<float,8,8>(0);
    }
    float peak=-INFINITY, denom=0;
    for (uint t=0;t<qpos+n;t+=16) {
        uint block=tables[meta.block_table_offset+t/16];
        ulong base=ulong(block)*16*kvstride+kvhead*128;
        F logits[2];
        for (uint h=0;h<2;++h) logits[h]=make_filled_simdgroup_matrix<float,8,8>(0);
        for (uint d=0;d<16;++d) {
            for (uint h=0;h<2;++h) {
                H k;
                // Every physical page has 16 slots. Mask scores outside
                // the query's causal prefix before the softmax.
                simdgroup_load(k,keys+base+h*8*kvstride+8*d,kvstride,ulong2(0),true);
                simdgroup_multiply_accumulate(logits[h],query[d],k,logits[h]);
            }
        }
        float4 scores;
        for (uint j=0;j<4;++j) {
            uint col=t+(j/2)*8+c+j%2;
            scores[j]=col<=qpos+min(r,n-1) ? logits[j/2].thread_elements()[j%2]*scale : -INFINITY;
        }
        float best=max(max(scores.x,scores.y),max(scores.z,scores.w));
        best=max(best,simd_shuffle_xor(best,1));
        best=max(best,simd_shuffle_xor(best,8));
        best=max(best,peak);
        float alpha=exp(peak-best);
        peak=best;
        float4 prob=exp(scores-best);
        float sum=dot(prob,float4(1));
        sum+=simd_shuffle_xor(sum,1);
        sum+=simd_shuffle_xor(sum,8);
        denom=denom*alpha+sum;
        H p[2];
        for (uint j=0;j<4;++j) p[j/2].thread_elements()[j%2]=half(prob[j]);
        for (uint d=0;d<16;++d) {
            acc[d].thread_elements()[0]*=alpha;
            acc[d].thread_elements()[1]*=alpha;
            for (uint h=0;h<2;++h) {
                H v;
                // Never multiply a masked zero by a stale NaN in a partial page.
                uint vr=min(h*8+r,qpos+n-t-1);
                half2 pair=*reinterpret_cast<device const half2*>(values+base+vr*kvstride+d*8+c);
                v.thread_elements()[0]=pair.x;
                v.thread_elements()[1]=pair.y;
                simdgroup_multiply_accumulate(acc[d],p[h],v,acc[d]);
            }
        }
    }
    if (r<n) for (uint d=0;d<16;++d) {
        float2 v=float2(acc[d].thread_elements()[0],acc[d].thread_elements()[1]);
        *reinterpret_cast<device half2*>(out+qbase+d*8+c)=half2(v/denom);
    }
}

// A different fragment layout would silently permute logits. Check the actual
// SIMD mapping once on the device before enabling register-tiled kernels.
kernel void check_fragment_layout(device float* result [[buffer(0)]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_matrix<half,8,8> h;
    simdgroup_matrix<float,8,8> f;
    for (uint i=0; i<2; ++i) {
        uint idx=fragment_row(lane)*8+fragment_col(lane)+i;
        h.thread_elements()[i]=half(idx);
        f.thread_elements()[i]=float(idx);
    }
    simdgroup_store(f,result,8);
    simdgroup_store(h,reinterpret_cast<device half*>(result+64),8);
}
