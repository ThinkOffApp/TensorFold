// MiniCPM5-15B-A2.5B Metal kernels for iPhone (Apple Silicon GPU):
//   1. minicpm5_route: top-16 sigmoid + e_score_correction_bias selection, normalize*routed_scaling_factor (3.66), un-gated shared expert.
//   2. minicpm5_attn_prep: full RoPE (head_dim=128, no Q/K norm) on Q (32 heads) and K (2 KV heads), plus K/V token-major cache store.
//   3. minicpm5_attn_decode_fused: single-pass GQA decode + fused sigmoid output gate (short/medium ctx).
//   4. minicpm5_attn_decode_parts + minicpm5_attn_decode_merge_gate: split-KV (16 parts) GQA decode + fused sigmoid output gate (long ctx).
//   5. minicpm5_attn_prefill_flash16_sg: 128-thread simdgroup_matrix FlashAttention (BM=16, BN=16, D=128) + fused sigmoid output gate.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float minicpm5_sigmoid(float x) {
    return 1.0f / (1.0f + precise::exp(-x));
}

inline float minicpm5_bf16_round(float x) {
    return float(bfloat(x));
}

// ---------------------------------------------------------------------------
// 1. Router: sigmoid + bias top-k selection, normalize unbiased sigmoid scores, scale by 3.66.
// Dispatch: grid = (rows, 1, 1), tg = (256, 1, 1) (supports experts <= 256, topk <= 16).
// ---------------------------------------------------------------------------
struct MiniCpm5RouteArgs {
    int experts;                // 160
    int topk;                   // 16
    int ld;                     // stride of logits (>= experts)
    int round_bf16;             // 1: round routed weights to bf16 (matches qwen4), 0: keep fp32
    float routed_scaling_factor;// 3.66f
    float eps;                  // 1e-20f
};

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void minicpm5_route(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* pick [[buffer(2)]],
    device float* weight [[buffer(3)]],
    constant MiniCpm5RouteArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float best_v[32];
    threadgroup int best_i[32];
    threadgroup int sel[16];
    threadgroup float sel_s[16];

    device const float* z = logits + ulong(r) * ulong(a.ld);
    const bool mine = int(t) < a.experts;
    const float raw_s = mine ? minicpm5_sigmoid(z[t]) : 0.0f;
    float key = mine ? (raw_s + bias[t]) : -INFINITY;

    for (int k = 0; k < a.topk; ++k) {
        float v = key;
        int id = mine ? int(t) : 0x7fffffff;
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(v, o);
            const int oi = simd_shuffle_down(id, o);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            best_v[sg] = v;
            best_i[sg] = id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float bv = best_v[0];
            int bi = best_i[0];
            for (uint g = 1; g < nsg; ++g) {
                if (best_v[g] > bv || (best_v[g] == bv && best_i[g] < bi)) {
                    bv = best_v[g];
                    bi = best_i[g];
                }
            }
            sel[k] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(t) == sel[k]) {
            sel_s[k] = raw_s;
            key = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t == 0) {
        float sum = 0.0f;
        for (int k = 0; k < a.topk; ++k) sum += sel_s[k];
        const float denom = sum + a.eps;
        const ulong pbase = ulong(r) * ulong(a.topk);
        const ulong wbase = ulong(r) * ulong(a.topk + 1);
        for (int k = 0; k < a.topk; ++k) {
            pick[pbase + k] = uint(sel[k]);
            const float w = (sel_s[k] / denom) * a.routed_scaling_factor;
            weight[wbase + k] = a.round_bf16 ? minicpm5_bf16_round(w) : w;
        }
        // Un-gated shared expert slot in weight buffer (for qwen4_combine)
        weight[wbase + a.topk] = 1.0f;
    }
}

// ---------------------------------------------------------------------------
// 2. Attention Prep: Full RoPE (D=128, HALF=64, no Q/K norm) + KV cache store.
// Packed projection P layout per row [PW]:
//   [0 .. NQ*2*D): interleaved per Q head: [q_h(128), gate_h(128)]
//   [NQ*2*D .. NQ*2*D + NKV*D): K heads
//   [NQ*2*D + NKV*D .. PW): V heads
// Dispatch: grid = (NQ + NKV, rows, 1), tg = (128, 1, 1).
// ---------------------------------------------------------------------------
struct MiniCpm5PrepArgs {
    uint nq;    // 32
    uint nkv;   // 2
    uint hd;    // 128
    uint start; // starting token position
    uint rows;  // batch rows
    uint pw;    // nq*2*hd + 2*nkv*hd (8704)
};

[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void minicpm5_attn_prep(
    device const bfloat* P [[buffer(0)]],
    device const float* inv_freq [[buffer(1)]],
    device bfloat* Q [[buffer(2)]],
    device bfloat* K_cache [[buffer(3)]],
    device bfloat* V_cache [[buffer(4)]],
    constant MiniCpm5PrepArgs& a [[buffer(5)]],
    uint d [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint head = group.x;
    const uint r = group.y;
    if (r >= a.rows || head >= a.nq + a.nkv || d >= a.hd) return;

    threadgroup float sh[128];
    const ulong row_base = ulong(r) * ulong(a.pw);
    const bool is_q = head < a.nq;
    const ulong src = is_q
        ? (row_base + ulong(head) * ulong(2u * a.hd) + ulong(d))
        : (row_base + ulong(a.nq * 2u * a.hd) + ulong(head - a.nq) * ulong(a.hd) + ulong(d));

    sh[d] = float(P[src]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_d = a.hd >> 1u;
    const uint i = d < half_d ? d : (d - half_d);
    const float angle = float(a.start + r) * inv_freq[i];
    const float co = precise::cos(angle);
    const float si = precise::sin(angle);
    const float rot = (d < half_d)
        ? (sh[d] * co - sh[d + half_d] * si)
        : (sh[d - half_d] * si + sh[d] * co);

    if (is_q) {
        Q[(ulong(r) * ulong(a.nq) + ulong(head)) * ulong(a.hd) + ulong(d)] = bfloat(rot);
    } else {
        const uint kvh = head - a.nq;
        const ulong dst = (ulong(a.start + r) * ulong(a.nkv) + ulong(kvh)) * ulong(a.hd) + ulong(d);
        K_cache[dst] = bfloat(rot);
        const ulong v_src = row_base + ulong(a.nq * 2u * a.hd + a.nkv * a.hd) + ulong(kvh) * ulong(a.hd) + ulong(d);
        V_cache[dst] = P[v_src];
    }
}

// ---------------------------------------------------------------------------
// 3. Single-pass GQA Decode + Fused Sigmoid Output Gate (D=128).
// Dispatch: grid = (NQ, rows, 1), tg = (128, 1, 1).
// ---------------------------------------------------------------------------
struct MiniCpm5AttnArgs {
    uint nq;    // 32
    uint nkv;   // 2
    uint hd;    // 128
    uint start; // starting token position (row r attends to 0 .. start + r)
    uint rows;  // batch rows
    uint pw;    // packed projection width (8704)
    uint parts; // split-KV parts (unused in fused, 16 in split)
    float scale;// 1 / sqrt(128)
};

[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void minicpm5_attn_decode_fused(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* P [[buffer(1)]],
    device const bfloat* K_cache [[buffer(2)]],
    device const bfloat* V_cache [[buffer(3)]],
    device bfloat* OUT [[buffer(4)]],
    constant MiniCpm5AttnArgs& a [[buffer(5)]],
    uint d [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint h = group.x;
    const uint r = group.y;
    if (r >= a.rows || h >= a.nq || d >= a.hd) return;

    const uint gqa = a.nq / a.nkv;
    const uint kvh = h / gqa;
    const uint ntok = a.start + r + 1u;

    const float qv = float(Q[(ulong(r) * ulong(a.nq) + ulong(h)) * ulong(a.hd) + ulong(d)]);
    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    threadgroup float sg_sum[4];

    for (uint t = 0; t < ntok; ++t) {
        const ulong kv_idx = (ulong(t) * ulong(a.nkv) + ulong(kvh)) * ulong(a.hd) + ulong(d);
        const float kv = float(K_cache[kv_idx]);
        const float s_part = simd_sum(qv * kv);
        if (lane == 0) sg_sum[sg] = s_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float dot = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = dot * a.scale;

        const float m_new = max(m, score);
        const float alpha = (l > 0.0f) ? precise::exp(m - m_new) : 0.0f;
        const float p = precise::exp(score - m_new);
        const float vv = float(V_cache[kv_idx]);
        acc = fma(acc, alpha, p * vv);
        l = fma(l, alpha, p);
        m = m_new;
    }

    const float o = minicpm5_bf16_round(acc / l);
    const float g = float(P[ulong(r) * ulong(a.pw) + ulong(h) * ulong(2u * a.hd) + ulong(a.hd) + ulong(d)]);
    const float g_sig = minicpm5_bf16_round(minicpm5_sigmoid(g));
    OUT[(ulong(r) * ulong(a.nq) + ulong(h)) * ulong(a.hd) + ulong(d)] = bfloat(o * g_sig);
}

// ---------------------------------------------------------------------------
// 4a. Split-KV GQA Decode Parts (D=128).
// Dispatch: grid = (PARTS, NQ, rows), tg = (128, 1, 1).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void minicpm5_attn_decode_parts(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* K_cache [[buffer(1)]],
    device const bfloat* V_cache [[buffer(2)]],
    device float* part_out [[buffer(3)]],  // [rows, NQ, PARTS, 128]
    device float2* part_ml [[buffer(4)]],  // [rows, NQ, PARTS] -> (m, l)
    constant MiniCpm5AttnArgs& a [[buffer(5)]],
    uint d [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
    const uint part = group.x;
    const uint h = group.y;
    const uint r = group.z;
    if (r >= a.rows || h >= a.nq || part >= a.parts || d >= a.hd) return;

    const uint ntok = a.start + r + 1u;
    const uint chunk = (ntok + a.parts - 1u) / a.parts;
    const uint t0 = part * chunk;
    const uint t1 = min(ntok, t0 + chunk);

    const ulong out_slot = ((ulong(r) * ulong(a.nq) + ulong(h)) * ulong(a.parts) + ulong(part));
    if (t0 >= t1) {
        part_out[out_slot * ulong(a.hd) + ulong(d)] = 0.0f;
        if (d == 0) part_ml[out_slot] = float2(-INFINITY, 0.0f);
        return;
    }

    const uint gqa = a.nq / a.nkv;
    const uint kvh = h / gqa;
    const float qv = float(Q[(ulong(r) * ulong(a.nq) + ulong(h)) * ulong(a.hd) + ulong(d)]);

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    threadgroup float sg_sum[4];

    for (uint t = t0; t < t1; ++t) {
        const ulong kv_idx = (ulong(t) * ulong(a.nkv) + ulong(kvh)) * ulong(a.hd) + ulong(d);
        const float kv = float(K_cache[kv_idx]);
        const float s_part = simd_sum(qv * kv);
        if (lane == 0) sg_sum[sg] = s_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float dot = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = dot * a.scale;

        const float m_new = max(m, score);
        const float alpha = (l > 0.0f) ? precise::exp(m - m_new) : 0.0f;
        const float p = precise::exp(score - m_new);
        const float vv = float(V_cache[kv_idx]);
        acc = fma(acc, alpha, p * vv);
        l = fma(l, alpha, p);
        m = m_new;
    }

    part_out[out_slot * ulong(a.hd) + ulong(d)] = acc;
    if (d == 0) part_ml[out_slot] = float2(m, l);
}

// ---------------------------------------------------------------------------
// 4b. Split-KV Merge + Fused Sigmoid Output Gate (D=128).
// Dispatch: grid = (NQ, rows, 1), tg = (128, 1, 1).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void minicpm5_attn_decode_merge_gate(
    device const float* part_out [[buffer(0)]],
    device const float2* part_ml [[buffer(1)]],
    device const bfloat* P [[buffer(2)]],
    device bfloat* OUT [[buffer(3)]],
    constant MiniCpm5AttnArgs& a [[buffer(4)]],
    uint d [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint h = group.x;
    const uint r = group.y;
    if (r >= a.rows || h >= a.nq || d >= a.hd) return;

    const ulong base_slot = (ulong(r) * ulong(a.nq) + ulong(h)) * ulong(a.parts);
    float m_max = -INFINITY;
    for (uint p = 0; p < a.parts; ++p) {
        const float2 ml = part_ml[base_slot + p];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }

    float acc = 0.0f;
    float total_l = 0.0f;
    for (uint p = 0; p < a.parts; ++p) {
        const float2 ml = part_ml[base_slot + p];
        if (ml.y > 0.0f) {
            const float w = precise::exp(ml.x - m_max);
            acc = fma(part_out[(base_slot + p) * ulong(a.hd) + ulong(d)], w, acc);
            total_l = fma(ml.y, w, total_l);
        }
    }

    const float o = minicpm5_bf16_round(acc / total_l);
    const float g = float(P[ulong(r) * ulong(a.pw) + ulong(h) * ulong(2u * a.hd) + ulong(a.hd) + ulong(d)]);
    const float g_sig = minicpm5_bf16_round(minicpm5_sigmoid(g));
    OUT[(ulong(r) * ulong(a.nq) + ulong(h)) * ulong(a.hd) + ulong(d)] = bfloat(o * g_sig);
}

// ---------------------------------------------------------------------------
// 5. Prefill FlashAttention (BM=16, BN=16, D=128) + Fused Sigmoid Output Gate.
// 4 simdgroups (128 threads/TG):
//   - Q*K^T (16x16): each SG computes one 8x8 tile over D=128 in two BK=64 passes.
//   - Softmax: threads 0..15 update online (row_m, row_l), write Ps[16][24] & corr[16].
//   - P*V (16x128): each SG holds 2x4 8x8 accumulators (16 rows x 32 cols -> 128 cols total).
// Dispatch: grid = ((rows + 15) / 16, NQ, 1), tg = (128, 1, 1).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void minicpm5_attn_prefill_flash16_sg(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* P [[buffer(1)]],
    device const bfloat* K_cache [[buffer(2)]],
    device const bfloat* V_cache [[buffer(3)]],
    device bfloat* OUT [[buffer(4)]],
    constant MiniCpm5AttnArgs& a [[buffer(5)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr int D = 128;
    const int r0 = int(group.x) * 16;
    const int h = int(group.y);
    if (r0 >= int(a.rows) || h >= int(a.nq)) return;

    const int gqa = int(a.nq / a.nkv);
    const int kvh = h / gqa;
    const int m_cnt = min(16, int(a.rows) - r0);
    const int max_k = int(a.start) + r0 + m_cnt;
    const int sg = int(lid >> 5);

    threadgroup union {
        struct {
            half Qs[16][72];
            half Ks[16][72];
        } qk;
        struct {
            half Ps[16][24];
            half Vs[16][136];
        } pv;
        float Os[16][128];
    } tg;
    threadgroup float S[16][16];
    threadgroup float row_m[16];
    threadgroup float row_l[16];
    threadgroup float row_corr[16];

    if (lid < 16u) {
        row_m[lid] = -1e30f;
        row_l[lid] = 0.0f;
    }

    simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Cooperative load indices for 128 threads:
    // 16x64 tile: 128 threads -> 8 elements per thread (ld_r = lid >> 3, ld_c = (lid & 7) * 8)
    const int ld_r = int(lid >> 3);
    const int ld_c = int(lid & 7u) * 8;
    // 16x128 tile: 128 threads -> 16 elements per thread (v_r = lid >> 3, v_d = (lid & 7) * 16)
    const int v_r = int(lid >> 3);
    const int v_d = int(lid & 7u) * 16;

    const int sm = (sg >> 1) * 8;
    const int sn = (sg & 1) * 8;
    const int d_sg = sg * 32;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k0 = 0; k0 < max_k; k0 += 16) {
        simdgroup_float8x8 sacc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int d0 = 0; d0 < D; d0 += 64) {
            if (ld_r < m_cnt) {
                const device bfloat* qp = Q + (ulong(r0 + ld_r) * ulong(a.nq) + ulong(h)) * ulong(D) + ulong(d0 + ld_c);
                #pragma unroll
                for (int j = 0; j < 8; ++j) tg.qk.Qs[ld_r][ld_c + j] = half(float(qp[j]));
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) tg.qk.Qs[ld_r][ld_c + j] = half(0.0f);
            }
            if (k0 + ld_r < max_k) {
                const device bfloat* kp = K_cache + (ulong(k0 + ld_r) * ulong(a.nkv) + ulong(kvh)) * ulong(D) + ulong(d0 + ld_c);
                #pragma unroll
                for (int j = 0; j < 8; ++j) tg.qk.Ks[ld_r][ld_c + j] = half(float(kp[j]));
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) tg.qk.Ks[ld_r][ld_c + j] = half(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int ks = 0; ks < 64; ks += 8) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, &tg.qk.Qs[sm][ks], 72);
                simdgroup_load(km, &tg.qk.Ks[sn][ks], 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sacc, qm, km, sacc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(sacc, &S[sm][sn], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale existing accumulators through tg.Os if k0 > 0
        if (k0 > 0) {
            simdgroup_store(o00, &tg.Os[0][d_sg + 0], 128);
            simdgroup_store(o01, &tg.Os[0][d_sg + 8], 128);
            simdgroup_store(o02, &tg.Os[0][d_sg + 16], 128);
            simdgroup_store(o03, &tg.Os[0][d_sg + 24], 128);
            simdgroup_store(o10, &tg.Os[8][d_sg + 0], 128);
            simdgroup_store(o11, &tg.Os[8][d_sg + 8], 128);
            simdgroup_store(o12, &tg.Os[8][d_sg + 16], 128);
            simdgroup_store(o13, &tg.Os[8][d_sg + 24], 128);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lid < 16u) {
            const int r = int(lid);
            const int n_valid = (r < m_cnt) ? (int(a.start) + r0 + r + 1) : 0;
            float sv[16];
            float mb = -1e30f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float val = (k0 + j < n_valid) ? (S[r][j] * a.scale) : -1e30f;
                sv[j] = val;
                mb = max(mb, val);
            }
            const float m_old = row_m[r];
            const float m_new = max(m_old, mb);
            const float corr = (row_l[r] > 0.0f) ? precise::exp(m_old - m_new) : 0.0f;
            row_corr[r] = corr;
            float lb = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float p = (k0 + j < n_valid) ? precise::exp(sv[j] - m_new) : 0.0f;
                S[r][j] = p; // temporarily stage probabilities in S while tg.Os is live
                lb += p;
            }
            row_m[r] = m_new;
            row_l[r] = row_l[r] * corr + lb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0) {
            const float c = row_corr[v_r];
            #pragma unroll
            for (int j = 0; j < 16; ++j) tg.Os[v_r][v_d + j] *= c;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_load(o00, &tg.Os[0][d_sg + 0], 128);
            simdgroup_load(o01, &tg.Os[0][d_sg + 8], 128);
            simdgroup_load(o02, &tg.Os[0][d_sg + 16], 128);
            simdgroup_load(o03, &tg.Os[0][d_sg + 24], 128);
            simdgroup_load(o10, &tg.Os[8][d_sg + 0], 128);
            simdgroup_load(o11, &tg.Os[8][d_sg + 8], 128);
            simdgroup_load(o12, &tg.Os[8][d_sg + 16], 128);
            simdgroup_load(o13, &tg.Os[8][d_sg + 24], 128);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Load Ps (from S) and Vs (from V_cache) into tg.pv
        if (lid < 16u) {
            const int r = int(lid);
            #pragma unroll
            for (int j = 0; j < 16; ++j) tg.pv.Ps[r][j] = half(S[r][j]);
        }
        if (k0 + v_r < max_k) {
            const device bfloat* vp = V_cache + (ulong(k0 + v_r) * ulong(a.nkv) + ulong(kvh)) * ulong(D) + ulong(v_d);
            #pragma unroll
            for (int j = 0; j < 16; ++j) tg.pv.Vs[v_r][v_d + j] = half(float(vp[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) tg.pv.Vs[v_r][v_d + j] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            simdgroup_half8x8 p0, p1, v0, v1, v2, v3;
            simdgroup_load(p0, &tg.pv.Ps[0][ks], 24);
            simdgroup_load(p1, &tg.pv.Ps[8][ks], 24);
            simdgroup_load(v0, &tg.pv.Vs[ks][d_sg + 0], 136);
            simdgroup_load(v1, &tg.pv.Vs[ks][d_sg + 8], 136);
            simdgroup_load(v2, &tg.pv.Vs[ks][d_sg + 16], 136);
            simdgroup_load(v3, &tg.pv.Vs[ks][d_sg + 24], 136);
            simdgroup_multiply_accumulate(o00, p0, v0, o00);
            simdgroup_multiply_accumulate(o01, p0, v1, o01);
            simdgroup_multiply_accumulate(o02, p0, v2, o02);
            simdgroup_multiply_accumulate(o03, p0, v3, o03);
            simdgroup_multiply_accumulate(o10, p1, v0, o10);
            simdgroup_multiply_accumulate(o11, p1, v1, o11);
            simdgroup_multiply_accumulate(o12, p1, v2, o12);
            simdgroup_multiply_accumulate(o13, p1, v3, o13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store final normalized + sigmoid-gated output
    simdgroup_store(o00, &tg.Os[0][d_sg + 0], 128);
    simdgroup_store(o01, &tg.Os[0][d_sg + 8], 128);
    simdgroup_store(o02, &tg.Os[0][d_sg + 16], 128);
    simdgroup_store(o03, &tg.Os[0][d_sg + 24], 128);
    simdgroup_store(o10, &tg.Os[8][d_sg + 0], 128);
    simdgroup_store(o11, &tg.Os[8][d_sg + 8], 128);
    simdgroup_store(o12, &tg.Os[8][d_sg + 16], 128);
    simdgroup_store(o13, &tg.Os[8][d_sg + 24], 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (v_r < m_cnt) {
        const float inv_l = 1.0f / row_l[v_r];
        const ulong r_abs = ulong(r0 + v_r);
        const device bfloat* gate_row = P + r_abs * ulong(a.pw) + ulong(h) * ulong(2u * D) + ulong(D) + ulong(v_d);
        device bfloat* out_row = OUT + (r_abs * ulong(a.nq) + ulong(h)) * ulong(D) + ulong(v_d);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float o = minicpm5_bf16_round(tg.Os[v_r][v_d + j] * inv_l);
            const float g_sig = minicpm5_bf16_round(minicpm5_sigmoid(float(gate_row[j])));
            out_row[j] = bfloat(o * g_sig);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Token Embedding Lookup (BF16).
// Dispatch: grid = ((hidden + 255) / 256, rows, 1), tg = (256, 1, 1).
// ---------------------------------------------------------------------------
struct MiniCpm5EmbedArgs {
    uint hidden;
    uint rows;
};

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void minicpm5_embed(
    device const bfloat* table [[buffer(0)]],
    device const uint* token_ids [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant MiniCpm5EmbedArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.hidden || gid.y >= a.rows) return;
    const uint tok = token_ids[gid.y];
    out[ulong(gid.y) * ulong(a.hidden) + ulong(gid.x)] = table[ulong(tok) * ulong(a.hidden) + ulong(gid.x)];
}

// ---------------------------------------------------------------------------
// 7. Standard RMSNorm (BF16 input/weight/output, FP32 accumulation).
// Dispatch: grid = (rows, 1, 1), tg = (256, 1, 1).
// ---------------------------------------------------------------------------
struct MiniCpm5NormArgs {
    uint hidden;
    uint rows;
    float eps;
};

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void minicpm5_rms_norm(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant MiniCpm5NormArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint r [[threadgroup_position_in_grid]]) {
    if (r >= a.rows) return;
    const device bfloat* xr = x + ulong(r) * ulong(a.hidden);
    device bfloat* yr = out + ulong(r) * ulong(a.hidden);

    float ss = 0.0f;
    for (uint d = tid; d < a.hidden; d += 256u) {
        const float v = float(xr[d]);
        ss = fma(v, v, ss);
    }
    const float s_part = simd_sum(ss);
    threadgroup float sg_sum[8];
    if (lane == 0u) sg_sum[sg] = s_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint i = 0; i < 8u; ++i) total += sg_sum[i];
    const float inv = rsqrt(total / float(a.hidden) + a.eps);

    for (uint d = tid; d < a.hidden; d += 256u) {
        yr[d] = bfloat((float(xr[d]) * inv) * float(w[d]));
    }
}

// ---------------------------------------------------------------------------
// 8. BF16 Linear Projection (Y = X * W^T, optional FP32 output or residual add).
// 32 threads (1 simdgroup) per TG compute 4 output columns for 1 row.
// Requires K % 64 == 0 (all MiniCPM5 dims are multiples of 128).
// Dispatch: grid = ((N + 3) / 4, rows, 1), tg = (32, 1, 1).
// ---------------------------------------------------------------------------
struct MiniCpm5LinearArgs {
    uint rows;
    uint n;
    uint k;
    uint add_residual; // 1: out += residual (bf16 out only)
    uint weight_q8;
};

[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void minicpm5_bf16_linear(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* res [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant MiniCpm5LinearArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint col0 = group.x * 4u;
    const uint row = group.y;
    if (col0 >= a.n || row >= a.rows) return;

    const device bfloat* xr = x + ulong(row) * ulong(a.k);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n_rem = min(4u, a.n - col0);

    for (uint k0 = 0; k0 < a.k; k0 += 64u) {
        const uint idx0 = k0 + lane * 2u;
        const float a0 = float(xr[idx0]);
        const float a1 = float(xr[idx0 + 1u]);
        for (uint j = 0; j < n_rem; ++j) {
            float w0, w1;
            if (a.weight_q8) {
                const device uchar* block = reinterpret_cast<const device uchar*>(w) + (ulong(col0 + j) * (a.k / 64u) + k0 / 64u) * 68u;
                const float scale = *reinterpret_cast<const device float*>(block);
                const device char* q = reinterpret_cast<const device char*>(block + 4);
                w0 = float(q[lane * 2u]) * scale;
                w1 = float(q[lane * 2u + 1u]) * scale;
            } else {
                const device bfloat* wc = w + ulong(col0 + j) * ulong(a.k) + ulong(idx0);
                w0 = float(wc[0]); w1 = float(wc[1]);
            }
            acc[j] = fma(a0, w0, acc[j]);
            acc[j] = fma(a1, w1, acc[j]);
        }
    }

    for (uint j = 0; j < n_rem; ++j) acc[j] = simd_sum(acc[j]);

    if (lane == 0u) {
        device bfloat* dst = out + ulong(row) * ulong(a.n) + ulong(col0);
        if (a.add_residual != 0u) {
            const device bfloat* rr = res + ulong(row) * ulong(a.n) + ulong(col0);
            for (uint j = 0; j < n_rem; ++j) {
                dst[j] = bfloat(float(rr[j]) + float(bfloat(acc[j])));
            }
        } else {
            for (uint j = 0; j < n_rem; ++j) dst[j] = bfloat(acc[j]);
        }
    }
}

// ---------------------------------------------------------------------------
// 8b. Tiled 32x32x32 simdgroup_float8x8 GEMM for prefill (rows >= 2).
// Supports both BF16 (weight_q8 == 0) and Q8 group-64 (weight_q8 == 1) weights,
// plus optional residual add. Requires K % 64 == 0.
// Dispatch: grid = ((N + 31) / 32, (rows + 31) / 32, 1), tg = (128, 1, 1).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void minicpm5_linear_gemm(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* res [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant MiniCpm5LinearArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint col0 = group.x * 32u;
    const uint row0 = group.y * 32u;
    if (col0 >= a.n || row0 >= a.rows) return;

    threadgroup float As[32][36];
    threadgroup float Bs[32][36];

    simdgroup_float8x8 acc[2][2];
    for (uint mi = 0; mi < 2u; ++mi)
        for (uint nj = 0; nj < 2u; ++nj)
            acc[mi][nj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 16u;
    const uint ld_r = tid >> 2u;       // 0..31
    const uint ld_c = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint g_row = row0 + ld_r;
    const uint g_col = col0 + ld_r;
    const bool valid_x = g_row < a.rows;
    const bool valid_w = g_col < a.n;
    const ulong x_row_base = ulong(g_row) * ulong(a.k);
    const ulong w_row_base = ulong(g_col) * ulong(a.k);
    const ulong w_q8_row_blocks = ulong(g_col) * ulong(a.k >> 6u);
    const device uchar* w_bytes = reinterpret_cast<const device uchar*>(w);

    for (uint k0 = 0u; k0 < a.k; k0 += 32u) {
        const uint k_idx = k0 + ld_c;
        if (valid_x) {
            const device bfloat* xp = x + x_row_base + ulong(k_idx);
            for (uint j = 0u; j < 8u; ++j) As[ld_r][ld_c + j] = float(xp[j]);
        } else {
            for (uint j = 0u; j < 8u; ++j) As[ld_r][ld_c + j] = 0.0f;
        }

        if (valid_w) {
            if (a.weight_q8 != 0u) {
                const device uchar* block = w_bytes + (w_q8_row_blocks + ulong(k_idx >> 6u)) * 68u;
                const float scale = *reinterpret_cast<const device float*>(block);
                const device char* q = reinterpret_cast<const device char*>(block + 4u) + (k_idx & 63u);
                for (uint j = 0u; j < 8u; ++j) Bs[ld_c + j][ld_r] = float(q[j]) * scale;
            } else {
                const device bfloat* wp = w + w_row_base + ulong(k_idx);
                for (uint j = 0u; j < 8u; ++j) Bs[ld_c + j][ld_r] = float(wp[j]);
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) Bs[ld_c + j][ld_r] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[sg_m][kk], 36);
            simdgroup_load(ma1, &As[sg_m + 8u][kk], 36);
            simdgroup_load(mb0, &Bs[kk][sg_n], 36);
            simdgroup_load(mb1, &Bs[kk][sg_n + 8u], 36);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint mi = 0u; mi < 2u; ++mi)
        for (uint nj = 0u; nj < 2u; ++nj)
            simdgroup_store(acc[mi][nj], &As[sg_m + mi * 8u][sg_n + nj * 8u], 36);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        const ulong out_base = ulong(g_row) * ulong(a.n) + ulong(col0 + ld_c);
        device bfloat* dst = out + out_base;
        if (a.add_residual != 0u) {
            const device bfloat* rr = res + out_base;
            for (uint j = 0u; j < 8u; ++j) {
                if (col0 + ld_c + j < a.n) {
                    dst[j] = bfloat(float(rr[j]) + float(bfloat(As[ld_r][ld_c + j])));
                }
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                if (col0 + ld_c + j < a.n) {
                    dst[j] = bfloat(As[ld_r][ld_c + j]);
                }
            }
        }
    }
}

[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void minicpm5_bf16_linear_f32(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MiniCpm5LinearArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint col0 = group.x * 4u;
    const uint row = group.y;
    if (col0 >= a.n || row >= a.rows) return;

    const device bfloat* xr = x + ulong(row) * ulong(a.k);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n_rem = min(4u, a.n - col0);

    for (uint k0 = 0; k0 < a.k; k0 += 64u) {
        const uint idx0 = k0 + lane * 2u;
        const float a0 = float(xr[idx0]);
        const float a1 = float(xr[idx0 + 1u]);
        for (uint j = 0; j < n_rem; ++j) {
            float w0, w1;
            if (a.weight_q8) {
                const device uchar* block = reinterpret_cast<const device uchar*>(w) + (ulong(col0 + j) * (a.k / 64u) + k0 / 64u) * 68u;
                const float scale = *reinterpret_cast<const device float*>(block);
                const device char* q = reinterpret_cast<const device char*>(block + 4);
                w0 = float(q[lane * 2u]) * scale;
                w1 = float(q[lane * 2u + 1u]) * scale;
            } else {
                const device bfloat* wc = w + ulong(col0 + j) * ulong(a.k) + ulong(idx0);
                w0 = float(wc[0]); w1 = float(wc[1]);
            }
            acc[j] = fma(a0, w0, acc[j]);
            acc[j] = fma(a1, w1, acc[j]);
        }
    }

    for (uint j = 0; j < n_rem; ++j) acc[j] = simd_sum(acc[j]);

    if (lane == 0u) {
        device float* dst = out + ulong(row) * ulong(a.n) + ulong(col0);
        for (uint j = 0; j < n_rem; ++j) dst[j] = acc[j];
    }
}

// ---------------------------------------------------------------------------
// 9. Pointwise SwiGLU + Residual Add (BF16).
// Dispatch: grid = ((count + 255) / 256, 1, 1), tg = (256, 1, 1).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void minicpm5_swiglu(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    const float g = float(gate[i]);
    const float silu_g = g / (1.0f + precise::exp(-g));
    out[i] = bfloat(silu_g * float(up[i]));
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void minicpm5_add_residual(
    device bfloat* x [[buffer(0)]],
    device const bfloat* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    x[i] = bfloat(float(x[i]) + float(y[i]));
}

// ---------------------------------------------------------------------------
// 10. MoE Combine (tight stride topk on y, stride topk+1 on weight) + Shared + Residual Add.
// Dispatch: grid = ((hidden + 255) / 256, rows, 1), tg = (256, 1, 1).
// ---------------------------------------------------------------------------
struct MiniCpm5CombineArgs {
    uint hidden;
    uint topk;
    uint rows;
};

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void minicpm5_combine_add(
    device const bfloat* y [[buffer(0)]],       // [rows * topk * hidden]
    device const float* weight [[buffer(1)]],   // [rows * (topk + 1)]
    device const bfloat* shared_y [[buffer(2)]],// [rows * hidden]
    device bfloat* x [[buffer(3)]],             // [rows * hidden] in-place residual add
    constant MiniCpm5CombineArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x;
    const uint r = gid.y;
    if (j >= a.hidden || r >= a.rows) return;

    const ulong y_row = ulong(r) * ulong(a.topk);
    const ulong w_row = ulong(r) * ulong(a.topk + 1u);
    float acc = 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
        acc = fma(float(y[(y_row + ulong(k)) * ulong(a.hidden) + ulong(j)]), weight[w_row + ulong(k)], acc);
    }
    const ulong idx = ulong(r) * ulong(a.hidden) + ulong(j);
    acc = fma(float(shared_y[idx]), weight[w_row + ulong(a.topk)], acc);
    x[idx] = bfloat(float(x[idx]) + float(bfloat(acc)));
}

