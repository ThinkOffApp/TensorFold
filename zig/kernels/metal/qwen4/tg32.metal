// Qwen4 projections on threadgroups of one simdgroup (TF_QWEN4_TG32): the maintained kernels' values, every one
// computed by the same expressions in the same order on the same lanes, with 32 threads a threadgroup instead of
// 128. An A18 Pro runs tf_wo_mlx8_gemv_wide's arithmetic a third faster in this shape (TF_QWEN4_GPU_BW_STATE=a).
//  - qwen4_mlx8_gemv_tg32: tf_wo_mlx8_gemv_wide. A threadgroup is that kernel's simdgroup: output columns
//    4 x .. 4 x + 3 of row y. Per 64-group and column: lane l's two chained FMAs of fma(code, scale, bias) on inputs
//    l and l + 32, the xor-shuffle sum (16, 8, 4, 2, 1), then the group sums added in ascending order from 0.0f and
//    the BF16 rounding. n % 4 == 0 and k % 64 == 0 (the encoder falls back to the maintained kernel otherwise).
//  - qwen4_mlx8_gemv_tg32_r2: the same for exactly two input rows (a decode token and the token drafted after it,
//    TF_QWEN4_MTP). A threadgroup computes its four columns of both rows: each weight is read and scaled once and
//    enters each row's FMAs, shuffle sums and group sums as it does in the one-row kernel, so both rows' values are
//    that kernel's.
//  - qwen4_mlx4_gemv_tg32 and qwen4_mlx4_gemv_tg32_r2: the two above for 4-bit codes.
#include <metal_stdlib>
using namespace metal;
#define TF_INLINE inline
#define TF_DATA device
#define TF_INDEX ulong
#define TF_FROM_BITS as_type<float>
#define TF_TO_BITS as_type<uint>
#define TF_LDEXP ldexp
#define TF_FMA fma
#define TF_HALF(bits) float(as_type<half>(ushort(bits)))
// TF_WEIGHT_ONLY_HEADER

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void qwen4_mlx8_gemv_tg32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4, row = group.y;
    if (col0 >= N || row >= uint(p.rows)) return;
    const device ushort* xr = x + ulong(row) * ulong(K);
    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]), a1 = tf_wo_bf(xr[k1]);
        float part[4];
        for (uint j = 0; j < 4; ++j) {
            const device uchar* wc = w + ulong(col0 + j) * ulong(K);
            const ulong gi = ulong(col0 + j) * ulong(G) + ulong(g);
            const float scale = tf_wo_bf(sc[gi]), bias = tf_wo_bf(bi[gi]);
            const float w0 = fma(float(wc[k0]), scale, bias), w1 = fma(float(wc[k1]), scale, bias);
            part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
        for (uint j = 0; j < 4; ++j) t[j] += part[j];
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        for (uint j = 0; j < 4; ++j) dst[j] = tf_wo_round(t[j]);
    }
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void qwen4_mlx8_gemv_tg32_r2(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4;
    if (col0 >= N) return;
    const device ushort* xa = x;
    const device ushort* xb = x + ulong(K);
    float ta[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xa[k0]), a1 = tf_wo_bf(xa[k1]);
        const float b0 = tf_wo_bf(xb[k0]), b1 = tf_wo_bf(xb[k1]);
        float pa[4], pb[4];
        for (uint j = 0; j < 4; ++j) {
            const device uchar* wc = w + ulong(col0 + j) * ulong(K);
            const ulong gi = ulong(col0 + j) * ulong(G) + ulong(g);
            const float scale = tf_wo_bf(sc[gi]), bias = tf_wo_bf(bi[gi]);
            const float w0 = fma(float(wc[k0]), scale, bias), w1 = fma(float(wc[k1]), scale, bias);
            pa[j] = fma(a1, w1, fma(a0, w0, 0.0f));
            pb[j] = fma(b1, w1, fma(b0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) {
                pa[j] += simd_shuffle_xor(pa[j], off);
                pb[j] += simd_shuffle_xor(pb[j], off);
            }
        for (uint j = 0; j < 4; ++j) {
            ta[j] += pa[j];
            tb[j] += pb[j];
        }
    }
    if (lane == 0) {
        device ushort* da = out + ulong(col0);
        device ushort* db = out + ulong(N) + ulong(col0);
        for (uint j = 0; j < 4; ++j) {
            da[j] = tf_wo_round(ta[j]);
            db[j] = tf_wo_round(tb[j]);
        }
    }
}

// The same two kernels for 4-bit codes (mlx4, TF_QWEN4_RESIDENT_Q4): two codes a byte, the first in the low half.
// Everything after the code is read is the 8-bit kernels' arithmetic.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void qwen4_mlx4_gemv_tg32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4, row = group.y;
    if (col0 >= N || row >= uint(p.rows)) return;
    const device ushort* xr = x + ulong(row) * ulong(K);
    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]), a1 = tf_wo_bf(xr[k1]);
        float part[4];
        for (uint j = 0; j < 4; ++j) {
            const device uchar* wc = w + ulong(col0 + j) * ulong(K / 2);
            const ulong gi = ulong(col0 + j) * ulong(G) + ulong(g);
            const float scale = tf_wo_bf(sc[gi]), bias = tf_wo_bf(bi[gi]);
            const float w0 = fma(float((wc[k0 >> 1] >> ((k0 & 1u) * 4u)) & 15u), scale, bias), w1 = fma(float((wc[k1 >> 1] >> ((k1 & 1u) * 4u)) & 15u), scale, bias);
            part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
        for (uint j = 0; j < 4; ++j) t[j] += part[j];
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        for (uint j = 0; j < 4; ++j) dst[j] = tf_wo_round(t[j]);
    }
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void qwen4_mlx4_gemv_tg32_r2(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4;
    if (col0 >= N) return;
    const device ushort* xa = x;
    const device ushort* xb = x + ulong(K);
    float ta[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xa[k0]), a1 = tf_wo_bf(xa[k1]);
        const float b0 = tf_wo_bf(xb[k0]), b1 = tf_wo_bf(xb[k1]);
        float pa[4], pb[4];
        for (uint j = 0; j < 4; ++j) {
            const device uchar* wc = w + ulong(col0 + j) * ulong(K / 2);
            const ulong gi = ulong(col0 + j) * ulong(G) + ulong(g);
            const float scale = tf_wo_bf(sc[gi]), bias = tf_wo_bf(bi[gi]);
            const float w0 = fma(float((wc[k0 >> 1] >> ((k0 & 1u) * 4u)) & 15u), scale, bias), w1 = fma(float((wc[k1 >> 1] >> ((k1 & 1u) * 4u)) & 15u), scale, bias);
            pa[j] = fma(a1, w1, fma(a0, w0, 0.0f));
            pb[j] = fma(b1, w1, fma(b0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) {
                pa[j] += simd_shuffle_xor(pa[j], off);
                pb[j] += simd_shuffle_xor(pb[j], off);
            }
        for (uint j = 0; j < 4; ++j) {
            ta[j] += pa[j];
            tb[j] += pb[j];
        }
    }
    if (lane == 0) {
        device ushort* da = out + ulong(col0);
        device ushort* db = out + ulong(N) + ulong(col0);
        for (uint j = 0; j < 4; ++j) {
            da[j] = tf_wo_round(ta[j]);
            db[j] = tf_wo_round(tb[j]);
        }
    }
}
