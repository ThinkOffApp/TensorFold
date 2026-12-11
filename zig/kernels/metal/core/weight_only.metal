// The build prefixes the shared weight-only header under these Metal scalar and pointer definitions.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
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

#define TF_WO_METAL(NAME, CONTROL) \
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void NAME( \
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]], \
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]], \
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]], \
    uint2 group [[threadgroup_position_in_grid]]) { \
    const int lane = lid & 31, col = int(group.x) * 4 + int(lid >> 5), row = int(group.y); \
    if (col >= p.n || row >= p.rows) return; \
    float total = 0.0f; \
    for (int first = 0; first < p.k; first += p.group) { \
        float partial = tf_wo_partial(x, w, s, b, p, row, col, first, lane, CONTROL); \
        for (int offset = 16; offset; offset >>= 1) { \
            partial += simd_shuffle_xor(partial, offset); \
            if (CONTROL == 4) partial = tf_wo_bf(tf_wo_round(partial)); \
        } \
        total += partial; if (CONTROL == 4) total = tf_wo_bf(tf_wo_round(total)); \
    } \
    if (CONTROL == 1 && isnan(total)) total = 0.0f; \
    if (CONTROL == 2) total += float(repetition); \
    if (lane == 0) out[ulong(row) * p.n + col] = tf_wo_round(total); \
}
TF_WO_METAL(tf_weight_only_projection, 0)

// Bit-exact fast BF16 GEMV for wide-N (e.g. hc input_mix_weight_up [8192, 256]), rows=1..8, group=64, K%64==0.
// 4 simdgroups/TG, 4 output cols/simdgroup (16 cols/TG): loads x once per 64-group and reuses across 4 cols
// using aligned 16-bit loads, preserving tf_wo_partial's exact lane FMA + xor-shuffle(16,8,4,2,1) + group sum order.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_bf16_gemv_wide(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)s; (void)b; (void)repetition;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int row = int(group.y);
    if (col0 >= p.n || row >= p.rows) return;

    const int K = p.k;
    const int N = p.n;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;
    const device ushort* w0 = w + ulong(col0) * ulong(K);
    const device ushort* w1 = v1 ? (w + ulong(col0 + 1) * ulong(K)) : w0;
    const device ushort* w2 = v2 ? (w + ulong(col0 + 2) * ulong(K)) : w0;
    const device ushort* w3 = v3 ? (w + ulong(col0 + 3) * ulong(K)) : w0;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int first = 0; first < K; first += 64) {
        const int k0 = first + lane;
        const int k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]);
        const float a1 = tf_wo_bf(xr[k1]);

        float p0 = fma(a0, tf_wo_bf(w0[k0]), 0.0f);
        p0 = fma(a1, tf_wo_bf(w0[k1]), p0);
        float p1 = v1 ? fma(a1, tf_wo_bf(w1[k1]), fma(a0, tf_wo_bf(w1[k0]), 0.0f)) : 0.0f;
        float p2 = v2 ? fma(a1, tf_wo_bf(w2[k1]), fma(a0, tf_wo_bf(w2[k0]), 0.0f)) : 0.0f;
        float p3 = v3 ? fma(a1, tf_wo_bf(w3[k1]), fma(a0, tf_wo_bf(w3[k0]), 0.0f)) : 0.0f;

        for (ushort off = 16; off > 0; off >>= 1) {
            p0 += simd_shuffle_xor(p0, off);
            p1 += simd_shuffle_xor(p1, off);
            p2 += simd_shuffle_xor(p2, off);
            p3 += simd_shuffle_xor(p3, off);
        }
        t0 += p0;
        t1 += p1;
        t2 += p2;
        t3 += p3;
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        dst[0] = tf_wo_round(t0);
        if (v1) dst[1] = tf_wo_round(t1);
        if (v2) dst[2] = tf_wo_round(t2);
        if (v3) dst[3] = tf_wo_round(t3);
    }
}

// Bit-exact fast BF16 GEMV for deep-K / narrow-N (e.g. hc_down [256, 8192] and block_inject [4, 8192]),
// rows=1..8, group=64, K%64==0, K<=16384 (NG<=256).
// 8 simdgroups/TG cooperate across K-groups for 1 output col/TG, writing each group's exact xor-shuffle
// partial to threadgroup memory, then summing grp_sum[0..NG-1] in exact ascending order (0 ULP vs tf_wo_partial).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_bf16_gemv_deepk(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)s; (void)b; (void)repetition;
    const int col = int(group.x);
    const int row = int(group.y);
    if (col >= p.n || row >= p.rows) return;

    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int K = p.k;
    const int NG = K >> 6;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const device ushort* wc = w + ulong(col) * ulong(K);

    threadgroup float grp_sum[256];
    for (int g = sg; g < NG; g += 8) {
        const int k0 = (g << 6) + lane;
        const int k1 = k0 + 32;
        float partial = fma(tf_wo_bf(xr[k0]), tf_wo_bf(wc[k0]), 0.0f);
        partial = fma(tf_wo_bf(xr[k1]), tf_wo_bf(wc[k1]), partial);
        for (ushort off = 16; off > 0; off >>= 1) {
            partial += simd_shuffle_xor(partial, off);
        }
        if (lane == 0) grp_sum[g] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (int g = 0; g < NG; ++g) total += grp_sum[g];
        out[ulong(row) * ulong(p.n) + ulong(col)] = tf_wo_round(total);
    }
}

// Bit-exact tiled multi-row BF16 GEMM for wide-N (e.g. hc_up [8192, 256]), rows>=2, group=64, K%64==0.
// 4 simdgroups/TG, 4 cols/simdgroup (16 cols/TG), up to 4 rows/TG: reads weights ONCE per 4 rows (4x DRAM reduction).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_bf16_gemm_wide_4r(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)s; (void)b; (void)repetition;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int row0 = int(group.y) * 4;
    if (col0 >= p.n || row0 >= p.rows) return;

    const int K = p.k;
    const int N = p.n;
    const int cnt = min(4, p.rows - row0);
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;
    const device ushort* w0 = w + ulong(col0) * ulong(K);
    const device ushort* w1 = v1 ? (w + ulong(col0 + 1) * ulong(K)) : w0;
    const device ushort* w2 = v2 ? (w + ulong(col0 + 2) * ulong(K)) : w0;
    const device ushort* w3 = v3 ? (w + ulong(col0 + 3) * ulong(K)) : w0;

    const device ushort* xr0 = x + ulong(row0) * ulong(K);
    const device ushort* xr1 = (cnt > 1) ? (xr0 + ulong(K)) : xr0;
    const device ushort* xr2 = (cnt > 2) ? (xr0 + 2 * ulong(K)) : xr0;
    const device ushort* xr3 = (cnt > 3) ? (xr0 + 3 * ulong(K)) : xr0;

    float t0_0 = 0.0f, t1_0 = 0.0f, t2_0 = 0.0f, t3_0 = 0.0f;
    float t0_1 = 0.0f, t1_1 = 0.0f, t2_1 = 0.0f, t3_1 = 0.0f;
    float t0_2 = 0.0f, t1_2 = 0.0f, t2_2 = 0.0f, t3_2 = 0.0f;
    float t0_3 = 0.0f, t1_3 = 0.0f, t2_3 = 0.0f, t3_3 = 0.0f;

#define TF_BF16_WIDE_ACC(XR, T0, T1, T2, T3) \
    do { \
        const float a0 = tf_wo_bf((XR)[k0]); \
        const float a1 = tf_wo_bf((XR)[k1]); \
        float p0 = fma(a1, w0_1, fma(a0, w0_0, 0.0f)); \
        float p1 = v1 ? fma(a1, w1_1, fma(a0, w1_0, 0.0f)) : 0.0f; \
        float p2 = v2 ? fma(a1, w2_1, fma(a0, w2_0, 0.0f)) : 0.0f; \
        float p3 = v3 ? fma(a1, w3_1, fma(a0, w3_0, 0.0f)) : 0.0f; \
        for (ushort off = 16; off > 0; off >>= 1) { \
            p0 += simd_shuffle_xor(p0, off); \
            p1 += simd_shuffle_xor(p1, off); \
            p2 += simd_shuffle_xor(p2, off); \
            p3 += simd_shuffle_xor(p3, off); \
        } \
        (T0) += p0; (T1) += p1; (T2) += p2; (T3) += p3; \
    } while (0)

    for (int first = 0; first < K; first += 64) {
        const int k0 = first + lane;
        const int k1 = k0 + 32;
        const float w0_0 = tf_wo_bf(w0[k0]), w0_1 = tf_wo_bf(w0[k1]);
        const float w1_0 = v1 ? tf_wo_bf(w1[k0]) : 0.0f, w1_1 = v1 ? tf_wo_bf(w1[k1]) : 0.0f;
        const float w2_0 = v2 ? tf_wo_bf(w2[k0]) : 0.0f, w2_1 = v2 ? tf_wo_bf(w2[k1]) : 0.0f;
        const float w3_0 = v3 ? tf_wo_bf(w3[k0]) : 0.0f, w3_1 = v3 ? tf_wo_bf(w3[k1]) : 0.0f;

        TF_BF16_WIDE_ACC(xr0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1) TF_BF16_WIDE_ACC(xr1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2) TF_BF16_WIDE_ACC(xr2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3) TF_BF16_WIDE_ACC(xr3, t0_3, t1_3, t2_3, t3_3);
    }
#undef TF_BF16_WIDE_ACC

    if (lane == 0) {
#define TF_BF16_WIDE_ST(R, T0, T1, T2, T3) \
        do { \
            device ushort* dst = out + ulong(row0 + (R)) * ulong(N) + ulong(col0); \
            dst[0] = tf_wo_round((T0)); \
            if (v1) dst[1] = tf_wo_round((T1)); \
            if (v2) dst[2] = tf_wo_round((T2)); \
            if (v3) dst[3] = tf_wo_round((T3)); \
        } while (0)
        TF_BF16_WIDE_ST(0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1) TF_BF16_WIDE_ST(1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2) TF_BF16_WIDE_ST(2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3) TF_BF16_WIDE_ST(3, t0_3, t1_3, t2_3, t3_3);
#undef TF_BF16_WIDE_ST
    }
}

// Bit-exact tiled multi-row BF16 GEMM for deep-K / narrow-N (e.g. hc_down [256, 8192]),
// rows>=2, group=64, K%64==0, K<=16384 (NG<=256), N>=64.
// 8 simdgroups/TG cooperate across K-groups for 1 col and up to 4 rows: reads weights ONCE per 4 rows (4x DRAM reduction,
// 4 KB TG mem for full occupancy), then threads lid=0..cnt-1 sum grp_sum[lid][0..NG-1] in exact ascending order.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_bf16_gemm_deepk_4r(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)s; (void)b; (void)repetition;
    const int col = int(group.x);
    const int row0 = int(group.y) * 4;
    if (col >= p.n || row0 >= p.rows) return;

    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int K = p.k;
    const int NG = K >> 6;
    const int cnt = min(4, p.rows - row0);
    const device ushort* wc = w + ulong(col) * ulong(K);
    const device ushort* xr0 = x + ulong(row0) * ulong(K);
    const device ushort* xr1 = (cnt > 1) ? (xr0 + ulong(K)) : xr0;
    const device ushort* xr2 = (cnt > 2) ? (xr0 + 2 * ulong(K)) : xr0;
    const device ushort* xr3 = (cnt > 3) ? (xr0 + 3 * ulong(K)) : xr0;

    threadgroup float grp_sum[4][256];
    for (int g = sg; g < NG; g += 8) {
        const int k0 = (g << 6) + lane;
        const int k1 = k0 + 32;
        const float w0 = tf_wo_bf(wc[k0]);
        const float w1 = tf_wo_bf(wc[k1]);

        float p0 = fma(tf_wo_bf(xr0[k1]), w1, fma(tf_wo_bf(xr0[k0]), w0, 0.0f));
        float p1 = (cnt > 1) ? fma(tf_wo_bf(xr1[k1]), w1, fma(tf_wo_bf(xr1[k0]), w0, 0.0f)) : 0.0f;
        float p2 = (cnt > 2) ? fma(tf_wo_bf(xr2[k1]), w1, fma(tf_wo_bf(xr2[k0]), w0, 0.0f)) : 0.0f;
        float p3 = (cnt > 3) ? fma(tf_wo_bf(xr3[k1]), w1, fma(tf_wo_bf(xr3[k0]), w0, 0.0f)) : 0.0f;
        for (ushort off = 16; off > 0; off >>= 1) {
            p0 += simd_shuffle_xor(p0, off);
            p1 += simd_shuffle_xor(p1, off);
            p2 += simd_shuffle_xor(p2, off);
            p3 += simd_shuffle_xor(p3, off);
        }
        if (lane == 0) {
            grp_sum[0][g] = p0;
            if (cnt > 1) grp_sum[1][g] = p1;
            if (cnt > 2) grp_sum[2][g] = p2;
            if (cnt > 3) grp_sum[3][g] = p3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(lid) < cnt) {
        const int r = int(lid);
        float total = 0.0f;
        for (int g = 0; g < NG; ++g) total += grp_sum[r][g];
        out[ulong(row0 + r) * ulong(p.n) + ulong(col)] = tf_wo_round(total);
    }
}
// Fast 8-bit affine (mlx8, group 64, BF16 scale and bias) GEMV, any row count (one row per grid y), K%64==0: the same arithmetic as
// tf_wo_partial for format 2 (per 64-group: two lane FMAs of fma(code, scale, bias), xor-shuffle 16..1, then the
// group sum), so it matches tf_weight_only_projection bit for bit. 4 simdgroups/TG x 4 output cols/simdgroup share
// each x load. Used by Qwen4's opt-in TF_QWEN4_RESIDENT_Q8 matrices.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx8_gemv_wide(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int row = int(group.y);
    if (col0 >= p.n || row >= p.rows) return;
    const int K = p.k;
    const int N = p.n;
    const int G = K / 64;
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const device uchar* w0 = w + ulong(col0) * ulong(K);
    const device uchar* w1 = v1 ? (w + ulong(col0 + 1) * ulong(K)) : w0;
    const device uchar* w2 = v2 ? (w + ulong(col0 + 2) * ulong(K)) : w0;
    const device uchar* w3 = v3 ? (w + ulong(col0 + 3) * ulong(K)) : w0;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;
    const device ushort* s0 = sc + ulong(col0) * ulong(G);
    const device ushort* s1 = v1 ? (sc + ulong(col0 + 1) * ulong(G)) : s0;
    const device ushort* s2 = v2 ? (sc + ulong(col0 + 2) * ulong(G)) : s0;
    const device ushort* s3 = v3 ? (sc + ulong(col0 + 3) * ulong(G)) : s0;
    const device ushort* b0 = bi + ulong(col0) * ulong(G);
    const device ushort* b1 = v1 ? (bi + ulong(col0 + 1) * ulong(G)) : b0;
    const device ushort* b2 = v2 ? (bi + ulong(col0 + 2) * ulong(G)) : b0;
    const device ushort* b3 = v3 ? (bi + ulong(col0 + 3) * ulong(G)) : b0;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int g = 0; g < G; ++g) {
        const int k0 = g * 64 + lane;
        const int k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]);
        const float a1 = tf_wo_bf(xr[k1]);

        const float sc0 = simd_broadcast(lane == 0 ? tf_wo_bf(s0[g]) : 0.0f, 0);
        const float bi0 = simd_broadcast(lane == 0 ? tf_wo_bf(b0[g]) : 0.0f, 0);
        float p0 = fma(a1, fma(float(w0[k1]), sc0, bi0), fma(a0, fma(float(w0[k0]), sc0, bi0), 0.0f));

        float p1 = 0.0f;
        if (v1) {
            const float sc1 = simd_broadcast(lane == 0 ? tf_wo_bf(s1[g]) : 0.0f, 0);
            const float bi1 = simd_broadcast(lane == 0 ? tf_wo_bf(b1[g]) : 0.0f, 0);
            p1 = fma(a1, fma(float(w1[k1]), sc1, bi1), fma(a0, fma(float(w1[k0]), sc1, bi1), 0.0f));
        }
        float p2 = 0.0f;
        if (v2) {
            const float sc2 = simd_broadcast(lane == 0 ? tf_wo_bf(s2[g]) : 0.0f, 0);
            const float bi2 = simd_broadcast(lane == 0 ? tf_wo_bf(b2[g]) : 0.0f, 0);
            p2 = fma(a1, fma(float(w2[k1]), sc2, bi2), fma(a0, fma(float(w2[k0]), sc2, bi2), 0.0f));
        }
        float p3 = 0.0f;
        if (v3) {
            const float sc3 = simd_broadcast(lane == 0 ? tf_wo_bf(s3[g]) : 0.0f, 0);
            const float bi3 = simd_broadcast(lane == 0 ? tf_wo_bf(b3[g]) : 0.0f, 0);
            p3 = fma(a1, fma(float(w3[k1]), sc3, bi3), fma(a0, fma(float(w3[k0]), sc3, bi3), 0.0f));
        }

        for (ushort off = 16; off > 0; off >>= 1) {
            p0 += simd_shuffle_xor(p0, off);
            p1 += simd_shuffle_xor(p1, off);
            p2 += simd_shuffle_xor(p2, off);
            p3 += simd_shuffle_xor(p3, off);
        }
        t0 += p0; t1 += p1; t2 += p2; t3 += p3;
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        dst[0] = tf_wo_round(t0);
        if (v1) dst[1] = tf_wo_round(t1);
        if (v2) dst[2] = tf_wo_round(t2);
        if (v3) dst[3] = tf_wo_round(t3);
    }
}

// Bit-exact fast 8-bit affine (mlx8, group 64, BF16 scale/bias) GEMV for narrow-N / deep-K (e.g. hc_down [256, 8192]),
// rows=1, K%64==0, K<=16384 (NG<=256). 8 simdgroups/TG cooperate across K-groups for 1 output col/TG, summing
// grp_sum[0..NG-1] in exact ascending order (0 ULP vs tf_weight_only_projection).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_mlx8_gemv_deepk(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int col = int(group.x);
    const int row = int(group.y);
    if (col >= p.n || row >= p.rows) return;

    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int K = p.k;
    const int NG = K >> 6;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const device uchar* wc = w + ulong(col) * ulong(K);
    const device ushort* sc = (const device ushort*)s + ulong(col) * ulong(NG);
    const device ushort* bi = (const device ushort*)b + ulong(col) * ulong(NG);

    threadgroup float grp_sum[256];
    for (int g = sg; g < NG; g += 8) {
        const int k0 = (g << 6) + lane;
        const int k1 = k0 + 32;
        const float scale = simd_broadcast(lane == 0 ? tf_wo_bf(sc[g]) : 0.0f, 0);
        const float bias = simd_broadcast(lane == 0 ? tf_wo_bf(bi[g]) : 0.0f, 0);
        const float w0 = fma(float(wc[k0]), scale, bias);
        const float w1 = fma(float(wc[k1]), scale, bias);
        float partial = fma(tf_wo_bf(xr[k1]), w1, fma(tf_wo_bf(xr[k0]), w0, 0.0f));
        for (ushort off = 16; off > 0; off >>= 1) {
            partial += simd_shuffle_xor(partial, off);
        }
        if (lane == 0) grp_sum[g] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (int g = 0; g < NG; ++g) total += grp_sum[g];
        out[ulong(row) * ulong(p.n) + ulong(col)] = tf_wo_round(total);
    }
}

// Bit-exact tiled multi-row 8-bit affine (mlx8, group 64, BF16 scale/bias) GEMM for wide-N, rows>=2, K%64==0.
// 4 simdgroups/TG, 4 cols/simdgroup (16 cols/TG), up to 4 rows/TG: reads and dequantizes weights ONCE per 4 rows
// (4x DRAM reduction during prefill), preserving tf_wo_mlx8_gemv_wide's exact FMA + xor-shuffle + ascending group sum.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx8_gemm_wide_4r(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int row0 = int(group.y) * 4;
    if (col0 >= p.n || row0 >= p.rows) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K / 64;
    const int cnt = min(4, p.rows - row0);
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;

    const device uchar* w0 = w + ulong(col0) * ulong(K);
    const device uchar* w1 = v1 ? (w + ulong(col0 + 1) * ulong(K)) : w0;
    const device uchar* w2 = v2 ? (w + ulong(col0 + 2) * ulong(K)) : w0;
    const device uchar* w3 = v3 ? (w + ulong(col0 + 3) * ulong(K)) : w0;

    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;
    const device ushort* s0 = sc + ulong(col0) * ulong(G);
    const device ushort* s1 = v1 ? (sc + ulong(col0 + 1) * ulong(G)) : s0;
    const device ushort* s2 = v2 ? (sc + ulong(col0 + 2) * ulong(G)) : s0;
    const device ushort* s3 = v3 ? (sc + ulong(col0 + 3) * ulong(G)) : s0;
    const device ushort* b0 = bi + ulong(col0) * ulong(G);
    const device ushort* b1 = v1 ? (bi + ulong(col0 + 1) * ulong(G)) : b0;
    const device ushort* b2 = v2 ? (bi + ulong(col0 + 2) * ulong(G)) : b0;
    const device ushort* b3 = v3 ? (bi + ulong(col0 + 3) * ulong(G)) : b0;

    const device ushort* xr0 = x + ulong(row0) * ulong(K);
    const device ushort* xr1 = (cnt > 1) ? (xr0 + ulong(K)) : xr0;
    const device ushort* xr2 = (cnt > 2) ? (xr0 + 2 * ulong(K)) : xr0;
    const device ushort* xr3 = (cnt > 3) ? (xr0 + 3 * ulong(K)) : xr0;

    float t0_0 = 0.0f, t1_0 = 0.0f, t2_0 = 0.0f, t3_0 = 0.0f;
    float t0_1 = 0.0f, t1_1 = 0.0f, t2_1 = 0.0f, t3_1 = 0.0f;
    float t0_2 = 0.0f, t1_2 = 0.0f, t2_2 = 0.0f, t3_2 = 0.0f;
    float t0_3 = 0.0f, t1_3 = 0.0f, t2_3 = 0.0f, t3_3 = 0.0f;

#define TF_MLX8_WIDE_ACC(XR, T0, T1, T2, T3) \
    do { \
        const float a0 = tf_wo_bf((XR)[k0]); \
        const float a1 = tf_wo_bf((XR)[k1]); \
        float p0 = fma(a1, w0_1, fma(a0, w0_0, 0.0f)); \
        float p1 = v1 ? fma(a1, w1_1, fma(a0, w1_0, 0.0f)) : 0.0f; \
        float p2 = v2 ? fma(a1, w2_1, fma(a0, w2_0, 0.0f)) : 0.0f; \
        float p3 = v3 ? fma(a1, w3_1, fma(a0, w3_0, 0.0f)) : 0.0f; \
        for (ushort off = 16; off > 0; off >>= 1) { \
            p0 += simd_shuffle_xor(p0, off); \
            p1 += simd_shuffle_xor(p1, off); \
            p2 += simd_shuffle_xor(p2, off); \
            p3 += simd_shuffle_xor(p3, off); \
        } \
        (T0) += p0; (T1) += p1; (T2) += p2; (T3) += p3; \
    } while (0)

    for (int g = 0; g < G; ++g) {
        const int k0 = g * 64 + lane;
        const int k1 = k0 + 32;

        const float sc0 = simd_broadcast(lane == 0 ? tf_wo_bf(s0[g]) : 0.0f, 0);
        const float bi0 = simd_broadcast(lane == 0 ? tf_wo_bf(b0[g]) : 0.0f, 0);
        const float w0_0 = fma(float(w0[k0]), sc0, bi0);
        const float w0_1 = fma(float(w0[k1]), sc0, bi0);

        float w1_0 = 0.0f, w1_1 = 0.0f;
        if (v1) {
            const float sc1 = simd_broadcast(lane == 0 ? tf_wo_bf(s1[g]) : 0.0f, 0);
            const float bi1 = simd_broadcast(lane == 0 ? tf_wo_bf(b1[g]) : 0.0f, 0);
            w1_0 = fma(float(w1[k0]), sc1, bi1);
            w1_1 = fma(float(w1[k1]), sc1, bi1);
        }
        float w2_0 = 0.0f, w2_1 = 0.0f;
        if (v2) {
            const float sc2 = simd_broadcast(lane == 0 ? tf_wo_bf(s2[g]) : 0.0f, 0);
            const float bi2 = simd_broadcast(lane == 0 ? tf_wo_bf(b2[g]) : 0.0f, 0);
            w2_0 = fma(float(w2[k0]), sc2, bi2);
            w2_1 = fma(float(w2[k1]), sc2, bi2);
        }
        float w3_0 = 0.0f, w3_1 = 0.0f;
        if (v3) {
            const float sc3 = simd_broadcast(lane == 0 ? tf_wo_bf(s3[g]) : 0.0f, 0);
            const float bi3 = simd_broadcast(lane == 0 ? tf_wo_bf(b3[g]) : 0.0f, 0);
            w3_0 = fma(float(w3[k0]), sc3, bi3);
            w3_1 = fma(float(w3[k1]), sc3, bi3);
        }

        TF_MLX8_WIDE_ACC(xr0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1) TF_MLX8_WIDE_ACC(xr1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2) TF_MLX8_WIDE_ACC(xr2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3) TF_MLX8_WIDE_ACC(xr3, t0_3, t1_3, t2_3, t3_3);
    }
#undef TF_MLX8_WIDE_ACC

    if (lane == 0) {
#define TF_MLX8_WIDE_ST(R, T0, T1, T2, T3) \
        do { \
            device ushort* dst = out + ulong(row0 + (R)) * ulong(N) + ulong(col0); \
            dst[0] = tf_wo_round((T0)); \
            if (v1) dst[1] = tf_wo_round((T1)); \
            if (v2) dst[2] = tf_wo_round((T2)); \
            if (v3) dst[3] = tf_wo_round((T3)); \
        } while (0)
        TF_MLX8_WIDE_ST(0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1) TF_MLX8_WIDE_ST(1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2) TF_MLX8_WIDE_ST(2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3) TF_MLX8_WIDE_ST(3, t0_3, t1_3, t2_3, t3_3);
#undef TF_MLX8_WIDE_ST
    }
}

// Metal 3 simdgroup_matrix tiled BF16 GEMM for prefill (rows >= 16, K % 32 == 0).
// Tile: BM=16, BN=64, BK=32, 4 simdgroups/TG (128 threads), FP16 inputs -> FP32 simdgroup_float8x8 accum -> BF16 out.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_bf16_gemm_sg(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)s; (void)b; (void)repetition;
    const int sg = int(lid >> 5);
    const int row0 = int(group.y) * 16;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const device ushort* wb = (const device ushort*)w;

    threadgroup half As[16][40];
    threadgroup half Bs[32][72];
    threadgroup float Cs[16][64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row = int(lid >> 3);
    const int a_col = int(lid & 7u) * 4;
    const int b_n   = int(lid & 63u);
    const int b_kh  = int(lid >> 6) * 16;
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;
    const bool row_valid = (row0 + a_row) < p.rows;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (row_valid) {
            const device ushort* xp = x + ulong(row0 + a_row) * ulong(K) + ulong(k0 + a_col);
            As[a_row][a_col + 0] = half(tf_wo_bf(xp[0]));
            As[a_row][a_col + 1] = half(tf_wo_bf(xp[1]));
            As[a_row][a_col + 2] = half(tf_wo_bf(xp[2]));
            As[a_row][a_col + 3] = half(tf_wo_bf(xp[3]));
        } else {
            As[a_row][a_col + 0] = half(0.0f);
            As[a_row][a_col + 1] = half(0.0f);
            As[a_row][a_col + 2] = half(0.0f);
            As[a_row][a_col + 3] = half(0.0f);
        }

        if (col_valid) {
            const device ushort* wp = wb + ulong(col_b) * ulong(K) + ulong(k0 + b_kh);
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                Bs[b_kh + kk][b_n] = half(tf_wo_bf(wp[kk]));
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                Bs[b_kh + kk][b_n] = half(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int n_off = sg * 16;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[0][ks], 40);
            simdgroup_load(a1, &As[8][ks], 40);
            simdgroup_load(b0, &Bs[ks][n_off + 0], 72);
            simdgroup_load(b1, &Bs[ks][n_off + 8], 72);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_off = sg * 16;
    simdgroup_store(acc00, &Cs[0][n_off + 0], 64);
    simdgroup_store(acc01, &Cs[0][n_off + 8], 64);
    simdgroup_store(acc10, &Cs[8][n_off + 0], 64);
    simdgroup_store(acc11, &Cs[8][n_off + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int out_row = int(lid >> 3);
    const int out_col = int(lid & 7u) * 8;
    if (row0 + out_row < p.rows) {
        device ushort* dst = out + ulong(row0 + out_row) * ulong(N) + ulong(col0 + out_col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (col0 + out_col + j < N) {
                dst[j] = tf_wo_round(Cs[out_row][out_col + j]);
            }
        }
    }
}

// Metal 3 simdgroup_matrix BM=32, BN=64, BK=32 tiled 8-bit affine (mlx8) GEMM for rows >= 32.
// Reads each Q8 weight byte ONCE per 32 rows (2x less DRAM than BM=16, 8x less than wide_4r).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx8_gemm_sg32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int sg = int(lid >> 5);
    const int sg_m = (sg >> 1) * 16; // 0 or 16
    const int sg_n = (sg & 1) * 32;  // 0 or 32
    const int row0 = int(group.y) * 32;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K >> 6;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;

    threadgroup half As[32][40];
    threadgroup half Bs[32][72];
    threadgroup float Cs[32][64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row0 = int(lid >> 2);       // 0..31
    const int a_col0 = int(lid & 3u) * 8;   // 0, 8, 16, 24
    const bool a_valid = (row0 + a_row0) < p.rows;

    const int b_n  = int(lid & 63u);        // 0..63
    const int b_kh = int(lid >> 6) * 16;    // 0 or 16
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (a_valid) {
            const device ushort* xp = x + ulong(row0 + a_row0) * ulong(K) + ulong(k0 + a_col0);
            #pragma unroll
            for (int j = 0; j < 8; ++j) As[a_row0][a_col0 + j] = half(tf_wo_bf(xp[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) As[a_row0][a_col0 + j] = half(0.0f);
        }

        if (col_valid) {
            const int g = k0 >> 6;
            const float sv = tf_wo_bf(sc[ulong(col_b) * ulong(G) + ulong(g)]);
            const float bv = tf_wo_bf(bi[ulong(col_b) * ulong(G) + ulong(g)]);
            const device uchar* wp = w + ulong(col_b) * ulong(K) + ulong(k0 + b_kh);
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) Bs[b_kh + kk][b_n] = half(fma(float(wp[kk]), sv, bv));
        } else {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) Bs[b_kh + kk][b_n] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &As[sg_m + 0][ks], 40);
            simdgroup_load(a1, &As[sg_m + 8][ks], 40);
            simdgroup_load(b0, &Bs[ks][sg_n + 0], 72);
            simdgroup_load(b1, &Bs[ks][sg_n + 8], 72);
            simdgroup_load(b2, &Bs[ks][sg_n + 16], 72);
            simdgroup_load(b3, &Bs[ks][sg_n + 24], 72);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &Cs[sg_m + 0][sg_n + 0], 64);
    simdgroup_store(acc01, &Cs[sg_m + 0][sg_n + 8], 64);
    simdgroup_store(acc02, &Cs[sg_m + 0][sg_n + 16], 64);
    simdgroup_store(acc03, &Cs[sg_m + 0][sg_n + 24], 64);
    simdgroup_store(acc10, &Cs[sg_m + 8][sg_n + 0], 64);
    simdgroup_store(acc11, &Cs[sg_m + 8][sg_n + 8], 64);
    simdgroup_store(acc12, &Cs[sg_m + 8][sg_n + 16], 64);
    simdgroup_store(acc13, &Cs[sg_m + 8][sg_n + 24], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write [32, 64] = 2048 elements across 128 threads (16 elements/thread).
    const int out_row = int(lid >> 2);      // 0..31
    const int out_col = int(lid & 3u) * 16; // 0, 16, 32, 48
    if (row0 + out_row < p.rows) {
        device ushort* dst = out + ulong(row0 + out_row) * ulong(N) + ulong(col0 + out_col);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (col0 + out_col + j < N) dst[j] = tf_wo_round(Cs[out_row][out_col + j]);
        }
    }
}

// Metal 3 simdgroup_matrix BM=64, BN=64, BK=32 tiled 8-bit affine (mlx8) GEMM for rows >= 64.
// 256 threads (8 simdgroups, 4x2 of 16x32). Coalesced 8-byte K-contiguous weight loads into Bs[64][40]
// with hardware transpose on simdgroup_load, and union-aliased 10.2 KB threadgroup memory.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_mlx8_gemm_sg64(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int sg = int(lid >> 5);
    const int sg_m = (sg >> 1) * 16; // 0, 16, 32, 48
    const int sg_n = (sg & 1) * 32;  // 0 or 32
    const int row0 = int(group.y) * 64;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K >> 6;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;

    threadgroup union {
        struct {
            half As[64][40];
            half Bs[64][40];
        } ab;
        float Cs[32][64];
    } tg;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row = int(lid >> 2);      // 0..63
    const int a_col = int(lid & 3u) * 8;  // 0, 8, 16, 24
    const bool a_valid = (row0 + a_row) < p.rows;

    const int b_n = int(lid >> 2);        // 0..63
    const int b_k = int(lid & 3u) * 8;    // 0, 8, 16, 24
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (a_valid) {
            const device ushort* xp = x + ulong(row0 + a_row) * ulong(K) + ulong(k0 + a_col);
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.As[a_row][a_col + j] = half(tf_wo_bf(xp[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.As[a_row][a_col + j] = half(0.0f);
        }

        if (col_valid) {
            const int g = k0 >> 6;
            const float sv = tf_wo_bf(sc[ulong(col_b) * ulong(G) + ulong(g)]);
            const float bv = tf_wo_bf(bi[ulong(col_b) * ulong(G) + ulong(g)]);
            const device uchar* wp = w + ulong(col_b) * ulong(K) + ulong(k0 + b_k);
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.Bs[b_n][b_k + j] = half(fma(float(wp[j]), sv, bv));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.Bs[b_n][b_k + j] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &tg.ab.As[sg_m + 0][ks], 40);
            simdgroup_load(a1, &tg.ab.As[sg_m + 8][ks], 40);
            simdgroup_load(b0, &tg.ab.Bs[sg_n + 0][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &tg.ab.Bs[sg_n + 8][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b2, &tg.ab.Bs[sg_n + 16][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b3, &tg.ab.Bs[sg_n + 24][ks], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int out_r = int(lid >> 3);      // 0..31
    const int out_c = int(lid & 7u) * 8;  // 0, 8, ..., 56

    // Epilogue pass 0: rows 0..31 (simdgroups 0..3).
    if (sg < 4) {
        simdgroup_store(acc00, &tg.Cs[sg_m + 0][sg_n + 0], 64);
        simdgroup_store(acc01, &tg.Cs[sg_m + 0][sg_n + 8], 64);
        simdgroup_store(acc02, &tg.Cs[sg_m + 0][sg_n + 16], 64);
        simdgroup_store(acc03, &tg.Cs[sg_m + 0][sg_n + 24], 64);
        simdgroup_store(acc10, &tg.Cs[sg_m + 8][sg_n + 0], 64);
        simdgroup_store(acc11, &tg.Cs[sg_m + 8][sg_n + 8], 64);
        simdgroup_store(acc12, &tg.Cs[sg_m + 8][sg_n + 16], 64);
        simdgroup_store(acc13, &tg.Cs[sg_m + 8][sg_n + 24], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + out_r < p.rows) {
        device ushort* dst = out + ulong(row0 + out_r) * ulong(N) + ulong(col0 + out_c);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (col0 + out_c + j < N) dst[j] = tf_wo_round(tg.Cs[out_r][out_c + j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Epilogue pass 1: rows 32..63 (simdgroups 4..7).
    if (sg >= 4) {
        simdgroup_store(acc00, &tg.Cs[sg_m - 32 + 0][sg_n + 0], 64);
        simdgroup_store(acc01, &tg.Cs[sg_m - 32 + 0][sg_n + 8], 64);
        simdgroup_store(acc02, &tg.Cs[sg_m - 32 + 0][sg_n + 16], 64);
        simdgroup_store(acc03, &tg.Cs[sg_m - 32 + 0][sg_n + 24], 64);
        simdgroup_store(acc10, &tg.Cs[sg_m - 32 + 8][sg_n + 0], 64);
        simdgroup_store(acc11, &tg.Cs[sg_m - 32 + 8][sg_n + 8], 64);
        simdgroup_store(acc12, &tg.Cs[sg_m - 32 + 8][sg_n + 16], 64);
        simdgroup_store(acc13, &tg.Cs[sg_m - 32 + 8][sg_n + 24], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + 32 + out_r < p.rows) {
        device ushort* dst = out + ulong(row0 + 32 + out_r) * ulong(N) + ulong(col0 + out_c);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (col0 + out_c + j < N) dst[j] = tf_wo_round(tg.Cs[out_r][out_c + j]);
    }
}

// Metal 3 simdgroup_matrix BM=32, BN=64, BK=32 tiled BF16 GEMM for rows >= 32.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_bf16_gemm_sg32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)s; (void)b; (void)repetition;
    const int sg = int(lid >> 5);
    const int sg_m = (sg >> 1) * 16;
    const int sg_n = (sg & 1) * 32;
    const int row0 = int(group.y) * 32;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const device ushort* wb = (const device ushort*)w;

    threadgroup half As[32][40];
    threadgroup half Bs[32][72];
    threadgroup float Cs[32][64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row0 = int(lid >> 2);
    const int a_col0 = int(lid & 3u) * 8;
    const bool a_valid = (row0 + a_row0) < p.rows;

    const int b_n  = int(lid & 63u);
    const int b_kh = int(lid >> 6) * 16;
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (a_valid) {
            const device ushort* xp = x + ulong(row0 + a_row0) * ulong(K) + ulong(k0 + a_col0);
            #pragma unroll
            for (int j = 0; j < 8; ++j) As[a_row0][a_col0 + j] = half(tf_wo_bf(xp[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) As[a_row0][a_col0 + j] = half(0.0f);
        }

        if (col_valid) {
            const device ushort* wp = wb + ulong(col_b) * ulong(K) + ulong(k0 + b_kh);
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) Bs[b_kh + kk][b_n] = half(tf_wo_bf(wp[kk]));
        } else {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) Bs[b_kh + kk][b_n] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &As[sg_m + 0][ks], 40);
            simdgroup_load(a1, &As[sg_m + 8][ks], 40);
            simdgroup_load(b0, &Bs[ks][sg_n + 0], 72);
            simdgroup_load(b1, &Bs[ks][sg_n + 8], 72);
            simdgroup_load(b2, &Bs[ks][sg_n + 16], 72);
            simdgroup_load(b3, &Bs[ks][sg_n + 24], 72);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &Cs[sg_m + 0][sg_n + 0], 64);
    simdgroup_store(acc01, &Cs[sg_m + 0][sg_n + 8], 64);
    simdgroup_store(acc02, &Cs[sg_m + 0][sg_n + 16], 64);
    simdgroup_store(acc03, &Cs[sg_m + 0][sg_n + 24], 64);
    simdgroup_store(acc10, &Cs[sg_m + 8][sg_n + 0], 64);
    simdgroup_store(acc11, &Cs[sg_m + 8][sg_n + 8], 64);
    simdgroup_store(acc12, &Cs[sg_m + 8][sg_n + 16], 64);
    simdgroup_store(acc13, &Cs[sg_m + 8][sg_n + 24], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int out_row = int(lid >> 2);
    const int out_col = int(lid & 3u) * 16;
    if (row0 + out_row < p.rows) {
        device ushort* dst = out + ulong(row0 + out_row) * ulong(N) + ulong(col0 + out_col);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (col0 + out_col + j < N) dst[j] = tf_wo_round(Cs[out_row][out_col + j]);
        }
    }
}

// Metal 3 simdgroup_matrix tiled 8-bit affine (mlx8, group 64, BF16 scale/bias) GEMM for prefill (rows >= 16).
// Tile: BM=16, BN=64, BK=32, 4 simdgroups/TG (128 threads), FP16 inputs -> FP32 simdgroup_float8x8 accum -> BF16 out.
// Reads each Q8 weight byte ONCE per 16 rows (4x less DRAM than wide_4r) and runs on Apple GPU matrix units.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx8_gemm_sg(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int sg = int(lid >> 5);
    const int row0 = int(group.y) * 16;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K >> 6;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;

    threadgroup half As[16][40];
    threadgroup half Bs[32][72];
    threadgroup float Cs[16][64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row = int(lid >> 3);        // 0..15
    const int a_col = int(lid & 7u) * 4;    // 0, 4, ..., 28
    const int b_n   = int(lid & 63u);       // 0..63
    const int b_kh  = int(lid >> 6) * 16;   // 0 or 16
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;
    const bool row_valid = (row0 + a_row) < p.rows;

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Load A tile [16, 32] (4 BF16 -> half per thread).
        if (row_valid) {
            const device ushort* xp = x + ulong(row0 + a_row) * ulong(K) + ulong(k0 + a_col);
            As[a_row][a_col + 0] = half(tf_wo_bf(xp[0]));
            As[a_row][a_col + 1] = half(tf_wo_bf(xp[1]));
            As[a_row][a_col + 2] = half(tf_wo_bf(xp[2]));
            As[a_row][a_col + 3] = half(tf_wo_bf(xp[3]));
        } else {
            As[a_row][a_col + 0] = half(0.0f);
            As[a_row][a_col + 1] = half(0.0f);
            As[a_row][a_col + 2] = half(0.0f);
            As[a_row][a_col + 3] = half(0.0f);
        }

        // Load & dequantize B tile [32, 64] (16 uint8 -> half per thread, 1 scale/bias per group=64).
        if (col_valid) {
            const int g = k0 >> 6;
            const float sv = tf_wo_bf(sc[ulong(col_b) * ulong(G) + ulong(g)]);
            const float bv = tf_wo_bf(bi[ulong(col_b) * ulong(G) + ulong(g)]);
            const device uchar* wp = w + ulong(col_b) * ulong(K) + ulong(k0 + b_kh);
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                Bs[b_kh + kk][b_n] = half(fma(float(wp[kk]), sv, bv));
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                Bs[b_kh + kk][b_n] = half(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int n_off = sg * 16;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[0][ks], 40);
            simdgroup_load(a1, &As[8][ks], 40);
            simdgroup_load(b0, &Bs[ks][n_off + 0], 72);
            simdgroup_load(b1, &Bs[ks][n_off + 8], 72);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_off = sg * 16;
    simdgroup_store(acc00, &Cs[0][n_off + 0], 64);
    simdgroup_store(acc01, &Cs[0][n_off + 8], 64);
    simdgroup_store(acc10, &Cs[8][n_off + 0], 64);
    simdgroup_store(acc11, &Cs[8][n_off + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write out [16, 64] = 1024 elements across 128 threads (8 elements/thread).
    const int out_row = int(lid >> 3);     // 0..15
    const int out_col = int(lid & 7u) * 8; // 0, 8, ..., 56
    if (row0 + out_row < p.rows) {
        device ushort* dst = out + ulong(row0 + out_row) * ulong(N) + ulong(col0 + out_col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (col0 + out_col + j < N) {
                dst[j] = tf_wo_round(Cs[out_row][out_col + j]);
            }
        }
    }
}

// The three kernels above again for 4-bit codes (mlx4: two codes a byte, low nibble first, the same BF16 scale and bias
// per 64 codes): the arithmetic and its order are unchanged, only where a code is read from.
#define TF_MLX4_CODE(W, K) float(((W)[(K) >> 1] >> (((K) & 1) * 4)) & 15)
// Fast 4-bit affine (mlx4, group 64, BF16 scale and bias) GEMV, any row count (one row per grid y), K%64==0: the same arithmetic as
// tf_wo_partial for format 2 (per 64-group: two lane FMAs of fma(code, scale, bias), xor-shuffle 16..1, then the
// group sum), so it matches tf_weight_only_projection bit for bit. 4 simdgroups/TG x 4 output cols/simdgroup share
// each x load. Used by Qwen4's opt-in TF_QWEN4_RESIDENT_Q8 matrices.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx4_gemv_wide(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int row = int(group.y);
    if (col0 >= p.n || row >= p.rows) return;
    const int K = p.k;
    const int N = p.n;
    const int G = K / 64;
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const device uchar* w0 = w + ulong(col0) * ulong(K / 2);
    const device uchar* w1 = v1 ? (w + ulong(col0 + 1) * ulong(K / 2)) : w0;
    const device uchar* w2 = v2 ? (w + ulong(col0 + 2) * ulong(K / 2)) : w0;
    const device uchar* w3 = v3 ? (w + ulong(col0 + 3) * ulong(K / 2)) : w0;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;
    const device ushort* s0 = sc + ulong(col0) * ulong(G);
    const device ushort* s1 = v1 ? (sc + ulong(col0 + 1) * ulong(G)) : s0;
    const device ushort* s2 = v2 ? (sc + ulong(col0 + 2) * ulong(G)) : s0;
    const device ushort* s3 = v3 ? (sc + ulong(col0 + 3) * ulong(G)) : s0;
    const device ushort* b0 = bi + ulong(col0) * ulong(G);
    const device ushort* b1 = v1 ? (bi + ulong(col0 + 1) * ulong(G)) : b0;
    const device ushort* b2 = v2 ? (bi + ulong(col0 + 2) * ulong(G)) : b0;
    const device ushort* b3 = v3 ? (bi + ulong(col0 + 3) * ulong(G)) : b0;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int g = 0; g < G; ++g) {
        const int k0 = g * 64 + lane;
        const int k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]);
        const float a1 = tf_wo_bf(xr[k1]);

        const float sc0 = simd_broadcast(lane == 0 ? tf_wo_bf(s0[g]) : 0.0f, 0);
        const float bi0 = simd_broadcast(lane == 0 ? tf_wo_bf(b0[g]) : 0.0f, 0);
        float p0 = fma(a1, fma(TF_MLX4_CODE(w0, k1), sc0, bi0), fma(a0, fma(TF_MLX4_CODE(w0, k0), sc0, bi0), 0.0f));

        float p1 = 0.0f;
        if (v1) {
            const float sc1 = simd_broadcast(lane == 0 ? tf_wo_bf(s1[g]) : 0.0f, 0);
            const float bi1 = simd_broadcast(lane == 0 ? tf_wo_bf(b1[g]) : 0.0f, 0);
            p1 = fma(a1, fma(TF_MLX4_CODE(w1, k1), sc1, bi1), fma(a0, fma(TF_MLX4_CODE(w1, k0), sc1, bi1), 0.0f));
        }
        float p2 = 0.0f;
        if (v2) {
            const float sc2 = simd_broadcast(lane == 0 ? tf_wo_bf(s2[g]) : 0.0f, 0);
            const float bi2 = simd_broadcast(lane == 0 ? tf_wo_bf(b2[g]) : 0.0f, 0);
            p2 = fma(a1, fma(TF_MLX4_CODE(w2, k1), sc2, bi2), fma(a0, fma(TF_MLX4_CODE(w2, k0), sc2, bi2), 0.0f));
        }
        float p3 = 0.0f;
        if (v3) {
            const float sc3 = simd_broadcast(lane == 0 ? tf_wo_bf(s3[g]) : 0.0f, 0);
            const float bi3 = simd_broadcast(lane == 0 ? tf_wo_bf(b3[g]) : 0.0f, 0);
            p3 = fma(a1, fma(TF_MLX4_CODE(w3, k1), sc3, bi3), fma(a0, fma(TF_MLX4_CODE(w3, k0), sc3, bi3), 0.0f));
        }

        for (ushort off = 16; off > 0; off >>= 1) {
            p0 += simd_shuffle_xor(p0, off);
            p1 += simd_shuffle_xor(p1, off);
            p2 += simd_shuffle_xor(p2, off);
            p3 += simd_shuffle_xor(p3, off);
        }
        t0 += p0; t1 += p1; t2 += p2; t3 += p3;
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        dst[0] = tf_wo_round(t0);
        if (v1) dst[1] = tf_wo_round(t1);
        if (v2) dst[2] = tf_wo_round(t2);
        if (v3) dst[3] = tf_wo_round(t3);
    }
}

// Bit-exact fast 4-bit affine (mlx4, group 64, BF16 scale/bias) GEMV for narrow-N / deep-K (e.g. hc_down [256, 8192]),
// rows=1, K%64==0, K<=16384 (NG<=256). 8 simdgroups/TG cooperate across K-groups for 1 output col/TG, summing
// grp_sum[0..NG-1] in exact ascending order (0 ULP vs tf_weight_only_projection).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_mlx4_gemv_deepk(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int col = int(group.x);
    const int row = int(group.y);
    if (col >= p.n || row >= p.rows) return;

    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int K = p.k;
    const int NG = K >> 6;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const device uchar* wc = w + ulong(col) * ulong(K / 2);
    const device ushort* sc = (const device ushort*)s + ulong(col) * ulong(NG);
    const device ushort* bi = (const device ushort*)b + ulong(col) * ulong(NG);

    threadgroup float grp_sum[256];
    for (int g = sg; g < NG; g += 8) {
        const int k0 = (g << 6) + lane;
        const int k1 = k0 + 32;
        const float scale = simd_broadcast(lane == 0 ? tf_wo_bf(sc[g]) : 0.0f, 0);
        const float bias = simd_broadcast(lane == 0 ? tf_wo_bf(bi[g]) : 0.0f, 0);
        const float w0 = fma(TF_MLX4_CODE(wc, k0), scale, bias);
        const float w1 = fma(TF_MLX4_CODE(wc, k1), scale, bias);
        float partial = fma(tf_wo_bf(xr[k1]), w1, fma(tf_wo_bf(xr[k0]), w0, 0.0f));
        for (ushort off = 16; off > 0; off >>= 1) {
            partial += simd_shuffle_xor(partial, off);
        }
        if (lane == 0) grp_sum[g] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (int g = 0; g < NG; ++g) total += grp_sum[g];
        out[ulong(row) * ulong(p.n) + ulong(col)] = tf_wo_round(total);
    }
}

// Bit-exact tiled multi-row 4-bit affine (mlx4, group 64, BF16 scale/bias) GEMM for wide-N, rows>=2, K%64==0.
// 4 simdgroups/TG, 4 cols/simdgroup (16 cols/TG), up to 4 rows/TG: reads and dequantizes weights ONCE per 4 rows
// (4x DRAM reduction during prefill), preserving tf_wo_mlx4_gemv_wide's exact FMA + xor-shuffle + ascending group sum.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx4_gemm_wide_4r(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int row0 = int(group.y) * 4;
    if (col0 >= p.n || row0 >= p.rows) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K / 64;
    const int cnt = min(4, p.rows - row0);
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;

    const device uchar* w0 = w + ulong(col0) * ulong(K / 2);
    const device uchar* w1 = v1 ? (w + ulong(col0 + 1) * ulong(K / 2)) : w0;
    const device uchar* w2 = v2 ? (w + ulong(col0 + 2) * ulong(K / 2)) : w0;
    const device uchar* w3 = v3 ? (w + ulong(col0 + 3) * ulong(K / 2)) : w0;

    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;
    const device ushort* s0 = sc + ulong(col0) * ulong(G);
    const device ushort* s1 = v1 ? (sc + ulong(col0 + 1) * ulong(G)) : s0;
    const device ushort* s2 = v2 ? (sc + ulong(col0 + 2) * ulong(G)) : s0;
    const device ushort* s3 = v3 ? (sc + ulong(col0 + 3) * ulong(G)) : s0;
    const device ushort* b0 = bi + ulong(col0) * ulong(G);
    const device ushort* b1 = v1 ? (bi + ulong(col0 + 1) * ulong(G)) : b0;
    const device ushort* b2 = v2 ? (bi + ulong(col0 + 2) * ulong(G)) : b0;
    const device ushort* b3 = v3 ? (bi + ulong(col0 + 3) * ulong(G)) : b0;

    const device ushort* xr0 = x + ulong(row0) * ulong(K);
    const device ushort* xr1 = (cnt > 1) ? (xr0 + ulong(K)) : xr0;
    const device ushort* xr2 = (cnt > 2) ? (xr0 + 2 * ulong(K)) : xr0;
    const device ushort* xr3 = (cnt > 3) ? (xr0 + 3 * ulong(K)) : xr0;

    float t0_0 = 0.0f, t1_0 = 0.0f, t2_0 = 0.0f, t3_0 = 0.0f;
    float t0_1 = 0.0f, t1_1 = 0.0f, t2_1 = 0.0f, t3_1 = 0.0f;
    float t0_2 = 0.0f, t1_2 = 0.0f, t2_2 = 0.0f, t3_2 = 0.0f;
    float t0_3 = 0.0f, t1_3 = 0.0f, t2_3 = 0.0f, t3_3 = 0.0f;

#define TF_MLX4_WIDE_ACC(XR, T0, T1, T2, T3) \
    do { \
        const float a0 = tf_wo_bf((XR)[k0]); \
        const float a1 = tf_wo_bf((XR)[k1]); \
        float p0 = fma(a1, w0_1, fma(a0, w0_0, 0.0f)); \
        float p1 = v1 ? fma(a1, w1_1, fma(a0, w1_0, 0.0f)) : 0.0f; \
        float p2 = v2 ? fma(a1, w2_1, fma(a0, w2_0, 0.0f)) : 0.0f; \
        float p3 = v3 ? fma(a1, w3_1, fma(a0, w3_0, 0.0f)) : 0.0f; \
        for (ushort off = 16; off > 0; off >>= 1) { \
            p0 += simd_shuffle_xor(p0, off); \
            p1 += simd_shuffle_xor(p1, off); \
            p2 += simd_shuffle_xor(p2, off); \
            p3 += simd_shuffle_xor(p3, off); \
        } \
        (T0) += p0; (T1) += p1; (T2) += p2; (T3) += p3; \
    } while (0)

    for (int g = 0; g < G; ++g) {
        const int k0 = g * 64 + lane;
        const int k1 = k0 + 32;

        const float sc0 = simd_broadcast(lane == 0 ? tf_wo_bf(s0[g]) : 0.0f, 0);
        const float bi0 = simd_broadcast(lane == 0 ? tf_wo_bf(b0[g]) : 0.0f, 0);
        const float w0_0 = fma(TF_MLX4_CODE(w0, k0), sc0, bi0);
        const float w0_1 = fma(TF_MLX4_CODE(w0, k1), sc0, bi0);

        float w1_0 = 0.0f, w1_1 = 0.0f;
        if (v1) {
            const float sc1 = simd_broadcast(lane == 0 ? tf_wo_bf(s1[g]) : 0.0f, 0);
            const float bi1 = simd_broadcast(lane == 0 ? tf_wo_bf(b1[g]) : 0.0f, 0);
            w1_0 = fma(TF_MLX4_CODE(w1, k0), sc1, bi1);
            w1_1 = fma(TF_MLX4_CODE(w1, k1), sc1, bi1);
        }
        float w2_0 = 0.0f, w2_1 = 0.0f;
        if (v2) {
            const float sc2 = simd_broadcast(lane == 0 ? tf_wo_bf(s2[g]) : 0.0f, 0);
            const float bi2 = simd_broadcast(lane == 0 ? tf_wo_bf(b2[g]) : 0.0f, 0);
            w2_0 = fma(TF_MLX4_CODE(w2, k0), sc2, bi2);
            w2_1 = fma(TF_MLX4_CODE(w2, k1), sc2, bi2);
        }
        float w3_0 = 0.0f, w3_1 = 0.0f;
        if (v3) {
            const float sc3 = simd_broadcast(lane == 0 ? tf_wo_bf(s3[g]) : 0.0f, 0);
            const float bi3 = simd_broadcast(lane == 0 ? tf_wo_bf(b3[g]) : 0.0f, 0);
            w3_0 = fma(TF_MLX4_CODE(w3, k0), sc3, bi3);
            w3_1 = fma(TF_MLX4_CODE(w3, k1), sc3, bi3);
        }

        TF_MLX4_WIDE_ACC(xr0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1) TF_MLX4_WIDE_ACC(xr1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2) TF_MLX4_WIDE_ACC(xr2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3) TF_MLX4_WIDE_ACC(xr3, t0_3, t1_3, t2_3, t3_3);
    }
#undef TF_MLX4_WIDE_ACC

    if (lane == 0) {
#define TF_MLX4_WIDE_ST(R, T0, T1, T2, T3) \
        do { \
            device ushort* dst = out + ulong(row0 + (R)) * ulong(N) + ulong(col0); \
            dst[0] = tf_wo_round((T0)); \
            if (v1) dst[1] = tf_wo_round((T1)); \
            if (v2) dst[2] = tf_wo_round((T2)); \
            if (v3) dst[3] = tf_wo_round((T3)); \
        } while (0)
        TF_MLX4_WIDE_ST(0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1) TF_MLX4_WIDE_ST(1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2) TF_MLX4_WIDE_ST(2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3) TF_MLX4_WIDE_ST(3, t0_3, t1_3, t2_3, t3_3);
#undef TF_MLX4_WIDE_ST
    }
}

// Metal 3 simdgroup_matrix BM=16, BN=64, BK=32 tiled 4-bit affine (mlx4) GEMM for Fast Mode prefill (rows >= 16).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx4_gemm_sg(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int sg = int(lid >> 5);
    const int row0 = int(group.y) * 16;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K >> 6;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;

    threadgroup half As[16][40];
    threadgroup half Bs[32][72];
    threadgroup float Cs[16][64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row = int(lid >> 3);
    const int a_col = int(lid & 7u) * 4;
    const int b_n   = int(lid & 63u);
    const int b_kh  = int(lid >> 6) * 16;
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;
    const bool row_valid = (row0 + a_row) < p.rows;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (row_valid) {
            const device ushort* xp = x + ulong(row0 + a_row) * ulong(K) + ulong(k0 + a_col);
            As[a_row][a_col + 0] = half(tf_wo_bf(xp[0]));
            As[a_row][a_col + 1] = half(tf_wo_bf(xp[1]));
            As[a_row][a_col + 2] = half(tf_wo_bf(xp[2]));
            As[a_row][a_col + 3] = half(tf_wo_bf(xp[3]));
        } else {
            As[a_row][a_col + 0] = half(0.0f);
            As[a_row][a_col + 1] = half(0.0f);
            As[a_row][a_col + 2] = half(0.0f);
            As[a_row][a_col + 3] = half(0.0f);
        }

        if (col_valid) {
            const int g = k0 >> 6;
            const float sv = tf_wo_bf(sc[ulong(col_b) * ulong(G) + ulong(g)]);
            const float bv = tf_wo_bf(bi[ulong(col_b) * ulong(G) + ulong(g)]);
            const device uchar* wp = w + ulong(col_b) * ulong(K >> 1) + ulong((k0 + b_kh) >> 1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uchar byte = wp[j];
                Bs[b_kh + j * 2 + 0][b_n] = half(fma(float(byte & 15u), sv, bv));
                Bs[b_kh + j * 2 + 1][b_n] = half(fma(float(byte >> 4), sv, bv));
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) Bs[b_kh + kk][b_n] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int n_off = sg * 16;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[0][ks], 40);
            simdgroup_load(a1, &As[8][ks], 40);
            simdgroup_load(b0, &Bs[ks][n_off + 0], 72);
            simdgroup_load(b1, &Bs[ks][n_off + 8], 72);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_off = sg * 16;
    simdgroup_store(acc00, &Cs[0][n_off + 0], 64);
    simdgroup_store(acc01, &Cs[0][n_off + 8], 64);
    simdgroup_store(acc10, &Cs[8][n_off + 0], 64);
    simdgroup_store(acc11, &Cs[8][n_off + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int out_row = int(lid >> 3);
    const int out_col = int(lid & 7u) * 8;
    if (row0 + out_row < p.rows) {
        device ushort* dst = out + ulong(row0 + out_row) * ulong(N) + ulong(col0 + out_col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (col0 + out_col + j < N) dst[j] = tf_wo_round(Cs[out_row][out_col + j]);
    }
}

// Metal 3 simdgroup_matrix BM=32, BN=64, BK=32 tiled 4-bit affine (mlx4) GEMM for Fast Mode prefill (rows >= 32).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx4_gemm_sg32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int sg = int(lid >> 5);
    const int sg_m = (sg >> 1) * 16;
    const int sg_n = (sg & 1) * 32;
    const int row0 = int(group.y) * 32;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K >> 6;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;

    threadgroup half As[32][40];
    threadgroup half Bs[32][72];
    threadgroup float Cs[32][64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row0 = int(lid >> 2);
    const int a_col0 = int(lid & 3u) * 8;
    const bool a_valid = (row0 + a_row0) < p.rows;

    const int b_n  = int(lid & 63u);
    const int b_kh = int(lid >> 6) * 16;
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (a_valid) {
            const device ushort* xp = x + ulong(row0 + a_row0) * ulong(K) + ulong(k0 + a_col0);
            #pragma unroll
            for (int j = 0; j < 8; ++j) As[a_row0][a_col0 + j] = half(tf_wo_bf(xp[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) As[a_row0][a_col0 + j] = half(0.0f);
        }

        if (col_valid) {
            const int g = k0 >> 6;
            const float sv = tf_wo_bf(sc[ulong(col_b) * ulong(G) + ulong(g)]);
            const float bv = tf_wo_bf(bi[ulong(col_b) * ulong(G) + ulong(g)]);
            const device uchar* wp = w + ulong(col_b) * ulong(K >> 1) + ulong((k0 + b_kh) >> 1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uchar byte = wp[j];
                Bs[b_kh + j * 2 + 0][b_n] = half(fma(float(byte & 15u), sv, bv));
                Bs[b_kh + j * 2 + 1][b_n] = half(fma(float(byte >> 4), sv, bv));
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) Bs[b_kh + kk][b_n] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &As[sg_m + 0][ks], 40);
            simdgroup_load(a1, &As[sg_m + 8][ks], 40);
            simdgroup_load(b0, &Bs[ks][sg_n + 0], 72);
            simdgroup_load(b1, &Bs[ks][sg_n + 8], 72);
            simdgroup_load(b2, &Bs[ks][sg_n + 16], 72);
            simdgroup_load(b3, &Bs[ks][sg_n + 24], 72);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &Cs[sg_m + 0][sg_n + 0], 64);
    simdgroup_store(acc01, &Cs[sg_m + 0][sg_n + 8], 64);
    simdgroup_store(acc02, &Cs[sg_m + 0][sg_n + 16], 64);
    simdgroup_store(acc03, &Cs[sg_m + 0][sg_n + 24], 64);
    simdgroup_store(acc10, &Cs[sg_m + 8][sg_n + 0], 64);
    simdgroup_store(acc11, &Cs[sg_m + 8][sg_n + 8], 64);
    simdgroup_store(acc12, &Cs[sg_m + 8][sg_n + 16], 64);
    simdgroup_store(acc13, &Cs[sg_m + 8][sg_n + 24], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int out_row = int(lid >> 2);
    const int out_col = int(lid & 3u) * 16;
    if (row0 + out_row < p.rows) {
        device ushort* dst = out + ulong(row0 + out_row) * ulong(N) + ulong(col0 + out_col);
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (col0 + out_col + j < N) dst[j] = tf_wo_round(Cs[out_row][out_col + j]);
    }
}

// Metal 3 simdgroup_matrix BM=64, BN=64, BK=32 tiled 4-bit affine (mlx4) GEMM for rows >= 64.
// 256 threads (8 simdgroups), coalesced 4-byte K-contiguous weight loads + hardware transpose.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_mlx4_gemm_sg64(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int sg = int(lid >> 5);
    const int sg_m = (sg >> 1) * 16;
    const int sg_n = (sg & 1) * 32;
    const int row0 = int(group.y) * 64;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K >> 6;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;

    threadgroup union {
        struct {
            half As[64][40];
            half Bs[64][40];
        } ab;
        float Cs[32][64];
    } tg;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row = int(lid >> 2);
    const int a_col = int(lid & 3u) * 8;
    const bool a_valid = (row0 + a_row) < p.rows;

    const int b_n = int(lid >> 2);
    const int b_k = int(lid & 3u) * 8;
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (a_valid) {
            const device ushort* xp = x + ulong(row0 + a_row) * ulong(K) + ulong(k0 + a_col);
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.As[a_row][a_col + j] = half(tf_wo_bf(xp[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.As[a_row][a_col + j] = half(0.0f);
        }

        if (col_valid) {
            const int g = k0 >> 6;
            const float sv = tf_wo_bf(sc[ulong(col_b) * ulong(G) + ulong(g)]);
            const float bv = tf_wo_bf(bi[ulong(col_b) * ulong(G) + ulong(g)]);
            const device uchar* wp = w + ulong(col_b) * ulong(K >> 1) + ulong((k0 + b_k) >> 1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uchar byte = wp[j];
                tg.ab.Bs[b_n][b_k + j * 2 + 0] = half(fma(float(byte & 15u), sv, bv));
                tg.ab.Bs[b_n][b_k + j * 2 + 1] = half(fma(float(byte >> 4), sv, bv));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.Bs[b_n][b_k + j] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &tg.ab.As[sg_m + 0][ks], 40);
            simdgroup_load(a1, &tg.ab.As[sg_m + 8][ks], 40);
            simdgroup_load(b0, &tg.ab.Bs[sg_n + 0][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &tg.ab.Bs[sg_n + 8][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b2, &tg.ab.Bs[sg_n + 16][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b3, &tg.ab.Bs[sg_n + 24][ks], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int out_r = int(lid >> 3);
    const int out_c = int(lid & 7u) * 8;

    if (sg < 4) {
        simdgroup_store(acc00, &tg.Cs[sg_m + 0][sg_n + 0], 64);
        simdgroup_store(acc01, &tg.Cs[sg_m + 0][sg_n + 8], 64);
        simdgroup_store(acc02, &tg.Cs[sg_m + 0][sg_n + 16], 64);
        simdgroup_store(acc03, &tg.Cs[sg_m + 0][sg_n + 24], 64);
        simdgroup_store(acc10, &tg.Cs[sg_m + 8][sg_n + 0], 64);
        simdgroup_store(acc11, &tg.Cs[sg_m + 8][sg_n + 8], 64);
        simdgroup_store(acc12, &tg.Cs[sg_m + 8][sg_n + 16], 64);
        simdgroup_store(acc13, &tg.Cs[sg_m + 8][sg_n + 24], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + out_r < p.rows) {
        device ushort* dst = out + ulong(row0 + out_r) * ulong(N) + ulong(col0 + out_c);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (col0 + out_c + j < N) dst[j] = tf_wo_round(tg.Cs[out_r][out_c + j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg >= 4) {
        simdgroup_store(acc00, &tg.Cs[sg_m - 32 + 0][sg_n + 0], 64);
        simdgroup_store(acc01, &tg.Cs[sg_m - 32 + 0][sg_n + 8], 64);
        simdgroup_store(acc02, &tg.Cs[sg_m - 32 + 0][sg_n + 16], 64);
        simdgroup_store(acc03, &tg.Cs[sg_m - 32 + 0][sg_n + 24], 64);
        simdgroup_store(acc10, &tg.Cs[sg_m - 32 + 8][sg_n + 0], 64);
        simdgroup_store(acc11, &tg.Cs[sg_m - 32 + 8][sg_n + 8], 64);
        simdgroup_store(acc12, &tg.Cs[sg_m - 32 + 8][sg_n + 16], 64);
        simdgroup_store(acc13, &tg.Cs[sg_m - 32 + 8][sg_n + 24], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + 32 + out_r < p.rows) {
        device ushort* dst = out + ulong(row0 + 32 + out_r) * ulong(N) + ulong(col0 + out_c);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (col0 + out_c + j < N) dst[j] = tf_wo_round(tg.Cs[out_r][out_c + j]);
    }
}

#undef TF_MLX4_CODE

#ifdef TF_KERNEL_CONTRACT
TF_WO_METAL(tf_weight_only_projection_bad_nan, 1)
TF_WO_METAL(tf_weight_only_projection_bad_repeat, 2)
TF_WO_METAL(tf_weight_only_projection_bad_tail, 3)
TF_WO_METAL(tf_weight_only_projection_bad_sums, 4)
#endif
