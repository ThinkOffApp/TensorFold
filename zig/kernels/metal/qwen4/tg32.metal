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

// qwen4_mlx4_gemv_lanes4 / _lanes8 / _lanes32 (TF_QWEN4_GEMV4_LANES): qwen4_mlx4_gemv_tg32's values, bit for bit, with a
// column's 64-group on one lane instead of across 32. Lane l of that kernel forms fma(x[k + 32], w(k + 32),
// fma(x[k], w(k), 0.0f)) for k = 64 g + l, w = fma(code, scale, bias), and the xor-shuffle sums the 32 values in
// pairs (16, 8, 4, 2, 1); here one thread forms the same 32 values from two 16-byte code loads, one scale and one
// bias, and adds them in the same pairs. The group sums are then added in ascending order from 0.0f through
// simd_shuffle by the column's lanes (L of them: lane j of a column takes groups j, j + L, ...). A simdgroup holds
// 32 / L columns, a threadgroup 4 simdgroups. Rows: 1. n % (128 / L) == 0, k % 64 == 0, k / 64 % L == 0 (or the
// encoder keeps qwen4_mlx4_gemv_tg32); the codes 16-byte aligned (a row is k / 2 bytes).
template <uint L>
inline void qwen4_mlx4_lanes(device const ushort* x, device const uchar* w, device const ushort* sc,
                             device const ushort* bi, device ushort* out, constant TfWeightOnly& p, uint tid,
                             uint2 group) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint lane = tid & 31u, sub = lane % L;
    const uint col = group.x * (128u / L) + tid / L;
    if (col >= N) return;
    const device uint4* wc = (const device uint4*)(w + ulong(col) * ulong(K / 2));
    const device ushort* sr = sc + ulong(col) * ulong(G);
    const device ushort* br = bi + ulong(col) * ulong(G);
    const device uint4* xv = (const device uint4*)x;
    float total = 0.0f;
    for (uint base = 0; base < G; base += L) {
        const uint g = base + sub;
        const float scale = tf_wo_bf(sr[g]), bias = tf_wo_bf(br[g]);
        // codes 0 .. 31 (k = 64 g + 0 .. 31) and 32 .. 63; a byte holds two, the first in the low half
        const uint4 c0 = wc[2u * g], c1 = wc[2u * g + 1u];
        const uint lo[4] = {c0.x, c0.y, c0.z, c0.w};
        const uint hi[4] = {c1.x, c1.y, c1.z, c1.w};
        float m[32];
        for (uint q = 0; q < 4u; ++q) {
            const uint4 xa = xv[(g * 64u + q * 8u) / 8u], xb = xv[(g * 64u + 32u + q * 8u) / 8u];
            const uint xa_[4] = {xa.x, xa.y, xa.z, xa.w};
            const uint xb_[4] = {xb.x, xb.y, xb.z, xb.w};
            for (uint i = 0; i < 8u; ++i) {
                const uint l = q * 8u + i;
                const float a0 = as_type<float>((xa_[i >> 1] << (16u * (1u - (i & 1u)))) & 0xffff0000u);
                const float a1 = as_type<float>((xb_[i >> 1] << (16u * (1u - (i & 1u)))) & 0xffff0000u);
                const float w0 = fma(float((lo[q] >> (4u * i)) & 15u), scale, bias);
                const float w1 = fma(float((hi[q] >> (4u * i)) & 15u), scale, bias);
                m[l] = fma(a1, w1, fma(a0, w0, 0.0f));
            }
        }
        for (uint i = 0; i < 16u; ++i) m[i] = m[i] + m[i ^ 16u];
        for (uint i = 0; i < 8u; ++i) m[i] = m[i] + m[i ^ 8u];
        for (uint i = 0; i < 4u; ++i) m[i] = m[i] + m[i ^ 4u];
        for (uint i = 0; i < 2u; ++i) m[i] = m[i] + m[i ^ 2u];
        const float v = m[0] + m[1];
        const uint first = lane - sub;
        for (uint j = 0; j < L; ++j) total += simd_shuffle(v, ushort(first + j));
    }
    if (sub == 0u) out[col] = tf_wo_round(total);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_mlx4_gemv_lanes8(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    qwen4_mlx4_lanes<8>(x, w, sc, bi, out, p, tid, group);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_mlx4_gemv_lanes32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    qwen4_mlx4_lanes<32>(x, w, sc, bi, out, p, tid, group);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_mlx4_gemv_lanes4(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    qwen4_mlx4_lanes<4>(x, w, sc, bi, out, p, tid, group);
}

// Multi-row (2..8 rows) bit-exact variant of qwen4_mlx4_lanes: loads each 16-byte weight pair, scale, and bias ONCE
// per group and applies them to all R verify rows in registers.
template <uint L>
inline void qwen4_mlx4_lanes_mr(device const ushort* x, device const uchar* w, device const ushort* sc,
                                device const ushort* bi, device ushort* out, constant TfWeightOnly& p, uint tid,
                                uint2 group) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64u, R = uint(p.rows);
    const uint lane = tid & 31u, sub = lane % L;
    const uint col = group.x * (128u / L) + tid / L;
    if (col >= N) return;
    const device uint4* wc = (const device uint4*)(w + ulong(col) * ulong(K / 2));
    const device ushort* sr = sc + ulong(col) * ulong(G);
    const device ushort* br = bi + ulong(col) * ulong(G);
    const uint x_stride = K / 8u;
    float total[8];
    for (uint r = 0; r < R; ++r) total[r] = 0.0f;
    for (uint base = 0; base < G; base += L) {
        const uint g = base + sub;
        const float scale = tf_wo_bf(sr[g]), bias = tf_wo_bf(br[g]);
        const uint4 c0 = wc[2u * g], c1 = wc[2u * g + 1u];
        const uint lo[4] = {c0.x, c0.y, c0.z, c0.w};
        const uint hi[4] = {c1.x, c1.y, c1.z, c1.w};
        float w_lo[32], w_hi[32];
        for (uint q = 0; q < 4u; ++q) {
            for (uint i = 0; i < 8u; ++i) {
                const uint l = q * 8u + i;
                w_lo[l] = fma(float((lo[q] >> (4u * i)) & 15u), scale, bias);
                w_hi[l] = fma(float((hi[q] >> (4u * i)) & 15u), scale, bias);
            }
        }
        const uint first = lane - sub;
        for (uint r = 0; r < R; ++r) {
            const device uint4* xv = (const device uint4*)x + ulong(r) * ulong(x_stride);
            float m[32];
            for (uint q = 0; q < 4u; ++q) {
                const uint4 xa = xv[(g * 64u + q * 8u) / 8u], xb = xv[(g * 64u + 32u + q * 8u) / 8u];
                const uint xa_[4] = {xa.x, xa.y, xa.z, xa.w};
                const uint xb_[4] = {xb.x, xb.y, xb.z, xb.w};
                for (uint i = 0; i < 8u; ++i) {
                    const uint l = q * 8u + i;
                    const float a0 = as_type<float>((xa_[i >> 1] << (16u * (1u - (i & 1u)))) & 0xffff0000u);
                    const float a1 = as_type<float>((xb_[i >> 1] << (16u * (1u - (i & 1u)))) & 0xffff0000u);
                    m[l] = fma(a1, w_hi[l], fma(a0, w_lo[l], 0.0f));
                }
            }
            for (uint i = 0; i < 16u; ++i) m[i] = m[i] + m[i ^ 16u];
            for (uint i = 0; i < 8u; ++i) m[i] = m[i] + m[i ^ 8u];
            for (uint i = 0; i < 4u; ++i) m[i] = m[i] + m[i ^ 4u];
            for (uint i = 0; i < 2u; ++i) m[i] = m[i] + m[i ^ 2u];
            const float v = m[0] + m[1];
            for (uint j = 0; j < L; ++j) total[r] += simd_shuffle(v, ushort(first + j));
        }
    }
    if (sub == 0u) {
        for (uint r = 0; r < R; ++r) out[ulong(r) * ulong(N) + ulong(col)] = tf_wo_round(total[r]);
    }
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_mlx4_gemv_lanes32_mr(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    qwen4_mlx4_lanes_mr<32>(x, w, sc, bi, out, p, tid, group);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_mlx4_gemv_lanes8_mr(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    qwen4_mlx4_lanes_mr<8>(x, w, sc, bi, out, p, tid, group);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_mlx4_gemv_lanes4_mr(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    qwen4_mlx4_lanes_mr<4>(x, w, sc, bi, out, p, tid, group);
}
