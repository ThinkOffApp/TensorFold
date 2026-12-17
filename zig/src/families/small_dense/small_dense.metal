// Small dense resident 4-bit Metal kernels for Llama (MiniCPM5-2B) and LFM3 (LFM3-1.7B).
// Pure Metal 3.1 (compatible with all Apple Silicon Macs and iPhones).
#include <metal_stdlib>
using namespace metal;

static inline float bf_to_f32(uint16_t h) {
    return as_type<float>(uint32_t(h) << 16);
}

static inline uint16_t f32_to_bf(float x) {
    uint32_t u = as_type<uint32_t>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(r >> 16);
}

static inline float bf_cut(float x) {
    return bf_to_f32(f32_to_bf(x));
}

static inline float dn_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float dn_silu(float x) {
    return x / (1.0f + exp(-x));
}

// -----------------------------------------------------------------------------
// 1. 4-bit group-G (64/32/16) affine GEMV (1 token): y[n] = bf16(sum_k (q * s + b) * x[k])
// Packing: q_words[n * (k/8) + w] holds 8 nibbles (little-endian),
//          scales[n * (k/gs) + g], biases[n * (k/gs) + g] in bf16.
// Dispatch: ((n + 3) / 4, 1, 1) with 128 threads/tg (4 simdgroups, 1 row/sg).
// -----------------------------------------------------------------------------
struct Q4GemvParams {
    uint32_t n;
    uint32_t k;
    uint32_t gs;
};

kernel void dn_q4_gemv(
    device const uint32_t* q_words [[buffer(0)]],
    device const uint16_t* scales  [[buffer(1)]],
    device const uint16_t* biases  [[buffer(2)]],
    device const uint16_t* x       [[buffer(3)]],
    device uint16_t*       y       [[buffer(4)]],
    constant Q4GemvParams& p       [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + sg_id;
    if (row >= p.n) return;

    uint wpg = p.gs >> 3; // words per group: 8 (gs=64), 4 (gs=32), 2 (gs=16)
    uint n_groups = p.k / p.gs;
    uint q_row_base = row * (p.k >> 3);
    uint sb_row_base = row * n_groups;

    float acc = 0.0f;
    for (uint g = lane; g < n_groups; g += 32u) {
        float sc = bf_to_f32(scales[sb_row_base + g]);
        float bi = bf_to_f32(biases[sb_row_base + g]);
        uint q_base = q_row_base + g * wpg;
        uint x_base = g * p.gs;
        float sum_qx = 0.0f;
        float sum_x  = 0.0f;
        for (uint w = 0u; w < wpg; ++w) {
            uint32_t packed = q_words[q_base + w];
            uint xb = x_base + (w << 3);
            float x0 = bf_to_f32(x[xb + 0u]);
            float x1 = bf_to_f32(x[xb + 1u]);
            float x2 = bf_to_f32(x[xb + 2u]);
            float x3 = bf_to_f32(x[xb + 3u]);
            float x4 = bf_to_f32(x[xb + 4u]);
            float x5 = bf_to_f32(x[xb + 5u]);
            float x6 = bf_to_f32(x[xb + 6u]);
            float x7 = bf_to_f32(x[xb + 7u]);

            sum_qx = fma(float((packed >>  0u) & 0xFu), x0, sum_qx);
            sum_qx = fma(float((packed >>  4u) & 0xFu), x1, sum_qx);
            sum_qx = fma(float((packed >>  8u) & 0xFu), x2, sum_qx);
            sum_qx = fma(float((packed >> 12u) & 0xFu), x3, sum_qx);
            sum_qx = fma(float((packed >> 16u) & 0xFu), x4, sum_qx);
            sum_qx = fma(float((packed >> 20u) & 0xFu), x5, sum_qx);
            sum_qx = fma(float((packed >> 24u) & 0xFu), x6, sum_qx);
            sum_qx = fma(float((packed >> 28u) & 0xFu), x7, sum_qx);

            sum_x += (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        }
        acc = fma(sc, sum_qx, fma(bi, sum_x, acc));
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        y[row] = f32_to_bf(total);
    }
}

// -----------------------------------------------------------------------------
// 2. 4-bit group-G (64/32/16) affine tiled GEMM (prefill, 32x32 simdgroup_matrix)
// Dispatch: ((n + 31) / 32, (n_tok + 31) / 32, 1) with 128 threads/tg (4 simdgroups).
// -----------------------------------------------------------------------------
struct Q4GemmParams {
    uint32_t n;
    uint32_t k;
    uint32_t n_tok;
    uint32_t y_stride;
    uint32_t gs;
};

kernel void dn_q4_gemm(
    device const uint32_t* q_words [[buffer(0)]],
    device const uint16_t* scales  [[buffer(1)]],
    device const uint16_t* biases  [[buffer(2)]],
    device const uint16_t* x       [[buffer(3)]],
    device uint16_t*       y       [[buffer(4)]],
    constant Q4GemmParams& p       [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u, STRIDE = 36u;
    threadgroup float s_x[BM * STRIDE];
    threadgroup float s_w[BN * STRIDE];

    uint n0 = tg_id.x * BN;
    uint t0 = tg_id.y * BM;
    if (n0 >= p.n || t0 >= p.n_tok) return;

    uint sg_m = (sg_id >> 1u) * 16u; // 0 or 16
    uint sg_n = (sg_id & 1u) * 16u;  // 0 or 16

    simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

    uint row_local = tid >> 2u;       // 0..31
    uint chunk_k = (tid & 3u) * 8u;   // 0, 8, 16, 24
    uint n_groups = p.k / p.gs;
    uint w_row = n0 + row_local;
    bool valid_w = (w_row < p.n);
    uint q_row_base = w_row * (p.k >> 3u);
    uint sb_row_base = w_row * n_groups;
    uint x_tok = t0 + row_local;
    bool valid_x = (x_tok < p.n_tok);

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        // Load X tile [32, 32]
        uint x_dst = row_local * STRIDE + chunk_k;
        if (valid_x) {
            uint xb = x_tok * p.k + k0 + chunk_k;
            for (uint i = 0u; i < 8u; ++i) s_x[x_dst + i] = bf_to_f32(x[xb + i]);
        } else {
            for (uint i = 0u; i < 8u; ++i) s_x[x_dst + i] = 0.0f;
        }

        // Dequantize W tile [32, 32]
        uint w_dst = row_local * STRIDE + chunk_k;
        if (valid_w) {
            uint g = (k0 + chunk_k) / p.gs;
            float sc = bf_to_f32(scales[sb_row_base + g]);
            float bi = bf_to_f32(biases[sb_row_base + g]);
            uint32_t packed = q_words[q_row_base + ((k0 + chunk_k) >> 3u)];
            for (uint i = 0u; i < 8u; ++i) {
                s_w[w_dst + i] = fma(float((packed >> (i * 4u)) & 0xFu), sc, bi);
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) s_w[w_dst + i] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, s_x + (sg_m + 0u) * STRIDE + kk, STRIDE);
            simdgroup_load(a1, s_x + (sg_m + 8u) * STRIDE + kk, STRIDE);
            simdgroup_load(b0, s_w + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0), true);
            simdgroup_load(b1, s_w + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, s_x + (sg_m + 0u) * STRIDE + (sg_n + 0u), STRIDE);
    simdgroup_store(acc01, s_x + (sg_m + 0u) * STRIDE + (sg_n + 8u), STRIDE);
    simdgroup_store(acc10, s_x + (sg_m + 8u) * STRIDE + (sg_n + 0u), STRIDE);
    simdgroup_store(acc11, s_x + (sg_m + 8u) * STRIDE + (sg_n + 8u), STRIDE);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        uint out_base = x_tok * p.y_stride + n0 + chunk_k;
        uint src_base = row_local * STRIDE + chunk_k;
        for (uint i = 0u; i < 8u; ++i) {
            if (n0 + chunk_k + i < p.n) {
                y[out_base + i] = f32_to_bf(s_x[src_base + i]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2b. 8-bit group-64 affine GEMV (1 token): coalesced uint4 loads, 2 rows/simdgroup
// Dispatch: ((n + 7) / 8, 1, 1) with 128 threads/tg (4 simdgroups, 2 rows/sg).
// -----------------------------------------------------------------------------
kernel void dn_q8_gemv(
    device const uint32_t* q_words [[buffer(0)]],
    device const uint16_t* scales  [[buffer(1)]],
    device const uint16_t* biases  [[buffer(2)]],
    device const uint16_t* x       [[buffer(3)]],
    device uint16_t*       y       [[buffer(4)]],
    constant Q4GemvParams& p       [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id * 8u + sg_id * 2u;
    if (row0 >= p.n) return;
    bool has1 = (row0 + 1u) < p.n;
    uint row1 = has1 ? (row0 + 1u) : row0;

    uint n_groups = p.k / p.gs;
    uint k4 = p.k >> 2u;

    if (p.gs == 64u) {
        device const uint4* q4 = (device const uint4*)q_words;
        device const uint4* x4 = (device const uint4*)x;
        uint k16 = p.k >> 4u; // uint4s per row of q_words
        uint q_base0 = row0 * k16;
        uint q_base1 = row1 * k16;
        uint sb_base0 = row0 * n_groups;
        uint sb_base1 = row1 * n_groups;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint g_local = lane >> 2u; // 0..7 (8 groups = 512 weights per step)

        for (uint k0 = 0u; k0 < p.k; k0 += 512u) {
            uint col = k0 + lane * 16u;
            if (col < p.k) {
                uint g = (k0 >> 6u) + g_local;
                // Coalesced 32-byte load of 16 bf16 activations
                uint4 xa = x4[(col >> 3u) + 0u];
                uint4 xb = x4[(col >> 3u) + 1u];
                float v0  = bf_to_f32(uint16_t(xa.x & 0xFFFFu));
                float v1  = bf_to_f32(uint16_t(xa.x >> 16u));
                float v2  = bf_to_f32(uint16_t(xa.y & 0xFFFFu));
                float v3  = bf_to_f32(uint16_t(xa.y >> 16u));
                float v4  = bf_to_f32(uint16_t(xa.z & 0xFFFFu));
                float v5  = bf_to_f32(uint16_t(xa.z >> 16u));
                float v6  = bf_to_f32(uint16_t(xa.w & 0xFFFFu));
                float v7  = bf_to_f32(uint16_t(xa.w >> 16u));
                float v8  = bf_to_f32(uint16_t(xb.x & 0xFFFFu));
                float v9  = bf_to_f32(uint16_t(xb.x >> 16u));
                float v10 = bf_to_f32(uint16_t(xb.y & 0xFFFFu));
                float v11 = bf_to_f32(uint16_t(xb.y >> 16u));
                float v12 = bf_to_f32(uint16_t(xb.z & 0xFFFFu));
                float v13 = bf_to_f32(uint16_t(xb.z >> 16u));
                float v14 = bf_to_f32(uint16_t(xb.w & 0xFFFFu));
                float v15 = bf_to_f32(uint16_t(xb.w >> 16u));
                float sx = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)) +
                           ((v8 + v9) + (v10 + v11)) + ((v12 + v13) + (v14 + v15));

                uint qidx = col >> 4u;
                // Row 0: coalesced 16-byte load of 16 uint8 weights
                {
                    uint4 w = q4[q_base0 + qidx];
                    float sc = bf_to_f32(scales[sb_base0 + g]);
                    float bi = bf_to_f32(biases[sb_base0 + g]);
                    float sq = 0.0f;
                    sq = fma(float((w.x >>  0u) & 0xFFu), v0,  sq);
                    sq = fma(float((w.x >>  8u) & 0xFFu), v1,  sq);
                    sq = fma(float((w.x >> 16u) & 0xFFu), v2,  sq);
                    sq = fma(float((w.x >> 24u) & 0xFFu), v3,  sq);
                    sq = fma(float((w.y >>  0u) & 0xFFu), v4,  sq);
                    sq = fma(float((w.y >>  8u) & 0xFFu), v5,  sq);
                    sq = fma(float((w.y >> 16u) & 0xFFu), v6,  sq);
                    sq = fma(float((w.y >> 24u) & 0xFFu), v7,  sq);
                    sq = fma(float((w.z >>  0u) & 0xFFu), v8,  sq);
                    sq = fma(float((w.z >>  8u) & 0xFFu), v9,  sq);
                    sq = fma(float((w.z >> 16u) & 0xFFu), v10, sq);
                    sq = fma(float((w.z >> 24u) & 0xFFu), v11, sq);
                    sq = fma(float((w.w >>  0u) & 0xFFu), v12, sq);
                    sq = fma(float((w.w >>  8u) & 0xFFu), v13, sq);
                    sq = fma(float((w.w >> 16u) & 0xFFu), v14, sq);
                    sq = fma(float((w.w >> 24u) & 0xFFu), v15, sq);
                    acc0 = fma(sc, sq, fma(bi, sx, acc0));
                }
                // Row 1: coalesced 16-byte load reusing v0..v15 and sx
                if (has1) {
                    uint4 w = q4[q_base1 + qidx];
                    float sc = bf_to_f32(scales[sb_base1 + g]);
                    float bi = bf_to_f32(biases[sb_base1 + g]);
                    float sq = 0.0f;
                    sq = fma(float((w.x >>  0u) & 0xFFu), v0,  sq);
                    sq = fma(float((w.x >>  8u) & 0xFFu), v1,  sq);
                    sq = fma(float((w.x >> 16u) & 0xFFu), v2,  sq);
                    sq = fma(float((w.x >> 24u) & 0xFFu), v3,  sq);
                    sq = fma(float((w.y >>  0u) & 0xFFu), v4,  sq);
                    sq = fma(float((w.y >>  8u) & 0xFFu), v5,  sq);
                    sq = fma(float((w.y >> 16u) & 0xFFu), v6,  sq);
                    sq = fma(float((w.y >> 24u) & 0xFFu), v7,  sq);
                    sq = fma(float((w.z >>  0u) & 0xFFu), v8,  sq);
                    sq = fma(float((w.z >>  8u) & 0xFFu), v9,  sq);
                    sq = fma(float((w.z >> 16u) & 0xFFu), v10, sq);
                    sq = fma(float((w.z >> 24u) & 0xFFu), v11, sq);
                    sq = fma(float((w.w >>  0u) & 0xFFu), v12, sq);
                    sq = fma(float((w.w >>  8u) & 0xFFu), v13, sq);
                    sq = fma(float((w.w >> 16u) & 0xFFu), v14, sq);
                    sq = fma(float((w.w >> 24u) & 0xFFu), v15, sq);
                    acc1 = fma(sc, sq, fma(bi, sx, acc1));
                }
            }
        }
        float tot0 = simd_sum(acc0);
        float tot1 = has1 ? simd_sum(acc1) : 0.0f;
        if (lane == 0u) {
            y[row0] = f32_to_bf(tot0);
            if (has1) y[row1] = f32_to_bf(tot1);
        }
        return;
    }

    // Generic fallback for gs != 64
    uint wpg = p.gs >> 2;
    for (uint r = 0u; r < (has1 ? 2u : 1u); ++r) {
        uint row = row0 + r;
        uint q_row_base = row * k4;
        uint sb_row_base = row * n_groups;
        float acc = 0.0f;
        for (uint g = lane; g < n_groups; g += 32u) {
            float sc = bf_to_f32(scales[sb_row_base + g]);
            float bi = bf_to_f32(biases[sb_row_base + g]);
            uint q_base = q_row_base + g * wpg;
            uint x_base = g * p.gs;
            float sum_qx = 0.0f, sum_x = 0.0f;
            for (uint w = 0u; w < wpg; ++w) {
                uint32_t packed = q_words[q_base + w];
                uint xb = x_base + (w << 2);
                float x0 = bf_to_f32(x[xb + 0u]), x1 = bf_to_f32(x[xb + 1u]);
                float x2 = bf_to_f32(x[xb + 2u]), x3 = bf_to_f32(x[xb + 3u]);
                sum_qx = fma(float((packed >>  0u) & 0xFFu), x0, sum_qx);
                sum_qx = fma(float((packed >>  8u) & 0xFFu), x1, sum_qx);
                sum_qx = fma(float((packed >> 16u) & 0xFFu), x2, sum_qx);
                sum_qx = fma(float((packed >> 24u) & 0xFFu), x3, sum_qx);
                sum_x += (x0 + x1) + (x2 + x3);
            }
            acc = fma(sc, sum_qx, fma(bi, sum_x, acc));
        }
        float total = simd_sum(acc);
        if (lane == 0u) y[row] = f32_to_bf(total);
    }
}

// -----------------------------------------------------------------------------
// 2c. 8-bit group-64 affine tiled GEMM (prefill, 32x32 simdgroup_matrix)
// Dispatch: ((n + 31) / 32, (n_tok + 31) / 32, 1) with 128 threads/tg (4 simdgroups).
// -----------------------------------------------------------------------------
kernel void dn_q8_gemm(
    device const uint32_t* q_words [[buffer(0)]],
    device const uint16_t* scales  [[buffer(1)]],
    device const uint16_t* biases  [[buffer(2)]],
    device const uint16_t* x       [[buffer(3)]],
    device uint16_t*       y       [[buffer(4)]],
    constant Q4GemmParams& p       [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u, STRIDE = 36u;
    threadgroup float s_x[BM * STRIDE];
    threadgroup float s_w[BN * STRIDE];

    uint n0 = tg_id.x * BN;
    uint t0 = tg_id.y * BM;
    if (n0 >= p.n || t0 >= p.n_tok) return;

    uint sg_m = (sg_id >> 1u) * 16u;
    uint sg_n = (sg_id & 1u) * 16u;

    simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

    uint row_local = tid >> 2u;       // 0..31
    uint chunk_k = (tid & 3u) * 8u;   // 0, 8, 16, 24
    uint n_groups = p.k / p.gs;
    uint w_row = n0 + row_local;
    bool valid_w = (w_row < p.n);
    uint q_row_base = w_row * (p.k >> 2u);
    uint sb_row_base = w_row * n_groups;
    uint x_tok = t0 + row_local;
    bool valid_x = (x_tok < p.n_tok);

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        // Load X tile [32, 32]
        uint x_dst = row_local * STRIDE + chunk_k;
        if (valid_x) {
            uint xb = x_tok * p.k + k0 + chunk_k;
            for (uint i = 0u; i < 8u; ++i) s_x[x_dst + i] = bf_to_f32(x[xb + i]);
        } else {
            for (uint i = 0u; i < 8u; ++i) s_x[x_dst + i] = 0.0f;
        }

        // Dequantize W tile [32, 32] (8 bytes = 2 uint32 words per thread)
        uint w_dst = row_local * STRIDE + chunk_k;
        if (valid_w) {
            uint g = (k0 + chunk_k) / p.gs;
            float sc = bf_to_f32(scales[sb_row_base + g]);
            float bi = bf_to_f32(biases[sb_row_base + g]);
            uint qw_idx = q_row_base + ((k0 + chunk_k) >> 2u);
            uint32_t p0 = q_words[qw_idx];
            uint32_t p1 = q_words[qw_idx + 1u];
            s_w[w_dst + 0u] = fma(float((p0 >>  0u) & 0xFFu), sc, bi);
            s_w[w_dst + 1u] = fma(float((p0 >>  8u) & 0xFFu), sc, bi);
            s_w[w_dst + 2u] = fma(float((p0 >> 16u) & 0xFFu), sc, bi);
            s_w[w_dst + 3u] = fma(float((p0 >> 24u) & 0xFFu), sc, bi);
            s_w[w_dst + 4u] = fma(float((p1 >>  0u) & 0xFFu), sc, bi);
            s_w[w_dst + 5u] = fma(float((p1 >>  8u) & 0xFFu), sc, bi);
            s_w[w_dst + 6u] = fma(float((p1 >> 16u) & 0xFFu), sc, bi);
            s_w[w_dst + 7u] = fma(float((p1 >> 24u) & 0xFFu), sc, bi);
        } else {
            for (uint i = 0u; i < 8u; ++i) s_w[w_dst + i] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, s_x + (sg_m + 0u) * STRIDE + kk, STRIDE);
            simdgroup_load(a1, s_x + (sg_m + 8u) * STRIDE + kk, STRIDE);
            simdgroup_load(b0, s_w + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0), true);
            simdgroup_load(b1, s_w + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, s_x + (sg_m + 0u) * STRIDE + (sg_n + 0u), STRIDE);
    simdgroup_store(acc01, s_x + (sg_m + 0u) * STRIDE + (sg_n + 8u), STRIDE);
    simdgroup_store(acc10, s_x + (sg_m + 8u) * STRIDE + (sg_n + 0u), STRIDE);
    simdgroup_store(acc11, s_x + (sg_m + 8u) * STRIDE + (sg_n + 8u), STRIDE);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        uint out_base = x_tok * p.y_stride + n0 + chunk_k;
        uint src_base = row_local * STRIDE + chunk_k;
        for (uint i = 0u; i < 8u; ++i) {
            if (n0 + chunk_k + i < p.n) {
                y[out_base + i] = f32_to_bf(s_x[src_base + i]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. RMSNorm: f32 residual R[(in_tok + t) * n] -> bf16 Y[t * n]
// Dispatch: (n_tok, 1, 1) with 256 threads/tg.
// -----------------------------------------------------------------------------
struct NormParams {
    uint32_t n;
    float    eps;
    uint32_t in_tok;
};

kernel void dn_norm(
    device const float*  R [[buffer(0)]],
    device const float*  W [[buffer(1)]],
    device uint16_t*     Y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint t     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    uint rb = (p.in_tok + t) * p.n;
    uint yb = t * p.n;

    float s = 0.0f;
    for (uint i = tid; i < p.n; i += 256u) {
        float v = R[rb + i];
        s = fma(v, v, s);
    }
    s = simd_sum(s);
    if (lane == 0u) sg_sums[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < 8u) ? sg_sums[tid] : 0.0f;
    if (sg_id == 0u) {
        total = simd_sum(total);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_sums[0];

    for (uint i = tid; i < p.n; i += 256u) {
        Y[yb + i] = f32_to_bf(W[i] * bf_cut(R[rb + i] * inv));
    }
}

// -----------------------------------------------------------------------------
// 4. Residual add (mode 0: R += Y; mode 1: LFM3 sandwich norm R += bf16(W*norm(Y)))
// Dispatch: (n_tok, 1, 1) with 256 threads/tg.
// -----------------------------------------------------------------------------
struct ResidParams {
    uint32_t n;
    float    eps;
    uint32_t mode;
};

kernel void dn_resid(
    device const uint16_t* Y [[buffer(0)]],
    device const float*    W [[buffer(1)]],
    device float*          R [[buffer(2)]],
    constant ResidParams&  p [[buffer(3)]],
    uint t     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint b = t * p.n;
    if (p.mode == 0u) {
        for (uint i = tid; i < p.n; i += 256u) {
            R[b + i] += bf_to_f32(Y[b + i]);
        }
        return;
    }

    threadgroup float sg_sums[8];
    float s = 0.0f;
    for (uint i = tid; i < p.n; i += 256u) {
        float v = bf_to_f32(Y[b + i]);
        s = fma(v, v, s);
    }
    s = simd_sum(s);
    if (lane == 0u) sg_sums[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < 8u) ? sg_sums[tid] : 0.0f;
    if (sg_id == 0u) {
        total = simd_sum(total);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_sums[0];

    for (uint i = tid; i < p.n; i += 256u) {
        R[b + i] += bf_cut(W[i] * bf_cut(bf_to_f32(Y[b + i]) * inv));
    }
}

// -----------------------------------------------------------------------------
// 5. Attention prep: optional per-head qk_norm, rotate-half RoPE, KV cache write
// Dispatch: (nh + nkv, n_tok, 1) with 64 threads/tg; D = 128.
// -----------------------------------------------------------------------------
struct PrepParams {
    uint32_t nh;
    uint32_t nkv;
    uint32_t qkv_stride;
    uint32_t pos0;
    uint32_t qk_norm;
    float    eps;
};

kernel void dn_prep(
    device const uint16_t* QKV [[buffer(0)]],
    device float*          Q   [[buffer(1)]],
    device uint16_t*       KC  [[buffer(2)]],
    device uint16_t*       VC  [[buffer(3)]],
    device const float*    CS  [[buffer(4)]],
    device const float*    NW  [[buffer(5)]],
    constant PrepParams&   p   [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint i      [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint D = 128u;
    constexpr uint H2 = 64u;
    threadgroup float sg_sums[2];

    uint head = tg_id.x;
    uint t = tg_id.y;
    uint pos = p.pos0 + t;
    uint row = t * p.qkv_stride;
    bool is_q = head < p.nh;
    uint kvh = head - p.nh;
    uint src = is_q ? (row + head * D) : (row + p.nh * D + kvh * D);

    float a = bf_to_f32(QKV[src + i]);
    float b = bf_to_f32(QKV[src + i + H2]);

    if (p.qk_norm != 0u) {
        float s = simd_sum(a * a + b * b);
        if (lane == 0u) sg_sums[sg_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((sg_sums[0] + sg_sums[1]) / float(D) + p.eps);
        uint nb = is_q ? 0u : D;
        a = bf_cut(NW[nb + i] * bf_cut(a * inv));
        b = bf_cut(NW[nb + i + H2] * bf_cut(b * inv));
    }

    float cs = CS[(pos * H2 + i) * 2u];
    float sn = CS[(pos * H2 + i) * 2u + 1u];
    float ra = a * cs - b * sn;
    float rb = b * cs + a * sn;

    if (is_q) {
        uint qb = (t * p.nh + head) * D;
        Q[qb + i]      = bf_cut(ra);
        Q[qb + i + H2] = bf_cut(rb);
    } else {
        uint kvd = p.nkv * D;
        uint cb = pos * kvd + kvh * D;
        KC[cb + i]      = f32_to_bf(ra);
        KC[cb + i + H2] = f32_to_bf(rb);
        uint vs = row + p.nh * D + kvd + kvh * D;
        VC[cb + i]      = QKV[vs + i];
        VC[cb + i + H2] = QKV[vs + i + H2];
    }
}

// -----------------------------------------------------------------------------
// 6. Causal GQA attention (tiled online softmax, arbitrary context, sliding window,
//    optional LFM3 per-head output gate).
// Dispatch: (nh, n_tok, 1) with 128 threads/tg; D = 128.
// -----------------------------------------------------------------------------
struct AttnParams {
    uint32_t nh;
    uint32_t nkv;
    uint32_t pos0;
    uint32_t window;
    float    scale;
    uint32_t qkv_stride;
    uint32_t gate_off;
};

kernel void dn_attn(
    device const float*    Q   [[buffer(0)]],
    device const uint16_t* KC  [[buffer(1)]],
    device const uint16_t* VC  [[buffer(2)]],
    device const uint16_t* QKV [[buffer(3)]],
    device uint16_t*       O   [[buffer(4)]],
    constant AttnParams&   p   [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint D = 128u;
    constexpr uint TILE = 256u;
    threadgroup float s_q[D];
    threadgroup float s_p[TILE];
    threadgroup float sg_red[4];

    uint head = tg_id.x;
    uint t = tg_id.y;
    uint pos = p.pos0 + t;
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    uint nk = pos + 1u - lo;
    uint kvh = head / (p.nh / p.nkv);
    uint kvd = p.nkv * D;

    s_q[tid] = Q[(t * p.nh + head) * D + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -3.0e38f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint tile = 0u; tile < nk; tile += TILE) {
        uint tlen = min(TILE, nk - tile);

        float local_m = -3.0e38f;
        for (uint k = tid; k < tlen; k += 128u) {
            uint kb = (lo + tile + k) * kvd + kvh * D;
            float s = 0.0f;
            for (uint d = 0u; d < D; d += 4u) {
                s = fma(s_q[d + 0u], bf_to_f32(KC[kb + d + 0u]), s);
                s = fma(s_q[d + 1u], bf_to_f32(KC[kb + d + 1u]), s);
                s = fma(s_q[d + 2u], bf_to_f32(KC[kb + d + 2u]), s);
                s = fma(s_q[d + 3u], bf_to_f32(KC[kb + d + 3u]), s);
            }
            s *= p.scale;
            s_p[k] = s;
            local_m = max(local_m, s);
        }

        float sg_m = simd_max(local_m);
        if (lane == 0u) sg_red[sg_id] = sg_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_m = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));
        float m_new = max(m, tile_m);
        float alpha = (l > 0.0f) ? exp(m - m_new) : 0.0f;

        float local_l = 0.0f;
        for (uint k = tid; k < tlen; k += 128u) {
            float e = exp(s_p[k] - m_new);
            s_p[k] = e;
            local_l += e;
        }
        float sg_l = simd_sum(local_l);
        if (lane == 0u) sg_red[sg_id] = sg_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_l = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);

        acc *= alpha;
        l = l * alpha + tile_l;
        m = m_new;

        uint vb = (lo + tile) * kvd + kvh * D + tid;
        for (uint k = 0u; k < tlen; ++k) {
            acc = fma(s_p[k], bf_to_f32(VC[vb]), acc);
            vb += kvd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float o = bf_cut(acc / l);
    if (p.gate_off != 0xffffffffu) {
        o = o * bf_cut(dn_sigmoid(bf_to_f32(QKV[t * p.qkv_stride + p.gate_off + head])));
    }
    O[(t * p.nh + head) * D + tid] = f32_to_bf(o);
}

// -----------------------------------------------------------------------------
// 7. SwiGLU over fused [gate | up]: A[t, i] = bf16(bf16(silu(G[t, i])) * U[t, i])
// Dispatch: ((inter + 255) / 256, n_tok, 1) with 256 threads/tg.
// -----------------------------------------------------------------------------
struct SwigluParams {
    uint32_t inter;
};

kernel void dn_swiglu(
    device const uint16_t* GU [[buffer(0)]],
    device uint16_t*       A  [[buffer(1)]],
    constant SwigluParams& p  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint t = gid.y;
    if (i >= p.inter) return;
    uint g = t * 2u * p.inter + i;
    A[t * p.inter + i] = f32_to_bf(bf_cut(dn_silu(bf_to_f32(GU[g]))) * bf_to_f32(GU[g + p.inter]));
}

// -----------------------------------------------------------------------------
// 8. LFM3 gated short causal depthwise conv (L <= 8)
// Dispatch: ((h + 63) / 64, 1, 1) with 64 threads/tg.
// -----------------------------------------------------------------------------
struct ConvParams {
    uint32_t h;
    uint32_t n_tok;
    uint32_t L;
};

kernel void dn_conv(
    device const uint16_t* BCX [[buffer(0)]],
    device const float*    W   [[buffer(1)]],
    device float*          ST  [[buffer(2)]],
    device uint16_t*       Y   [[buffer(3)]],
    constant ConvParams&   p   [[buffer(4)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.h) return;
    uint L = p.L;
    float win[8];
    float w[8];
    for (uint k = 0u; k < 8u; ++k) { win[k] = 0.0f; w[k] = 0.0f; }
    for (uint k = 0u; k < L; ++k) w[k] = W[ch * L + k];
    for (uint k = 0u; k + 1u < L; ++k) win[k] = ST[ch * (L - 1u) + k];

    uint stride = 3u * p.h;
    for (uint t = 0u; t < p.n_tok; ++t) {
        uint rb = t * stride;
        float bx = bf_cut(bf_to_f32(BCX[rb + ch]) * bf_to_f32(BCX[rb + 2u * p.h + ch]));
        win[L - 1u] = bx;
        float y = 0.0f;
        for (uint k = 0u; k < L; ++k) y = fma(w[k], win[k], y);
        Y[t * p.h + ch] = f32_to_bf(bf_to_f32(BCX[rb + p.h + ch]) * bf_cut(y));
        for (uint k = 0u; k + 1u < L; ++k) win[k] = win[k + 1u];
    }
    for (uint k = 0u; k + 1u < L; ++k) ST[ch * (L - 1u) + k] = win[k];
}
