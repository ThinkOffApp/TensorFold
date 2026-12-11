// Qwen4 Metal MoE kernels:
// 1. qwen4_nvfp4_experts: bit-exact indexed NVFP4 expert projection with optional FSR pool-slot indirection,
//    sharing core/weight_only.h's exact tf_wo_partial + simd_shuffle_xor + tf_wo_round arithmetic.
// 2. qwen4_route: CUDA route_rows.cu exact parity (fp32 logits, top-k softmax only, single bf16 round, bf16 sigmoid shared gate).
// 3. qwen4_combine: CUDA flashnext_hc.cu exact parity (fp32 FMA chain 0..topk ascending, shared last, single bf16 round).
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

struct Qwen4Nvfp4Experts {
    int slots;
    int n;
    int k;
    int group;
    int repeat;
    int use_map;
    int use_gs_buf;
    int keep; // an unmapped slot's output is left as it is (not zeroed): the expert split's late pass
    ulong w_stride_bytes;
    ulong s_stride_bytes;
    float global_scale;
    int parts; // qwen4_nvfp4_experts_serial: threads a column
};

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_nvfp4_experts(
    device const ushort* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]],
    device const float* global_scales [[buffer(3)]],
    device const uint* ids [[buffer(4)]],
    device const uint* slot_map [[buffer(5)]],
    device ushort* out [[buffer(6)]],
    constant Qwen4Nvfp4Experts& p [[buffer(7)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const int lane = int(lid & 31u);
    const int col = int(group.x) * 4 + int(lid >> 5);
    const int slot = int(group.y);
    if (col >= p.n || slot >= p.slots) return;

    const uint eid = ids[slot];
    const uint pslot = p.use_map ? slot_map[eid] : eid;
    if (pslot == 0xffffffffu) {
        if (lane == 0 && p.keep == 0) out[ulong(slot) * p.n + col] = 0;
        return;
    }

    const device uchar* ew = w + ulong(pslot) * p.w_stride_bytes;
    const device uchar* es = s + ulong(pslot) * p.s_stride_bytes;
    const float gs = p.use_gs_buf ? global_scales[pslot] : p.global_scale;
    const int x_row = slot / p.repeat;

    TfWeightOnly wo;
    wo.rows = 1;
    wo.n = p.n;
    wo.k = p.k;
    wo.format = 4;
    wo.group = p.group;
    wo.scale_kind = 0;
    wo.reserved0 = 0;
    wo.reserved1 = 0;
    wo.global_scale = gs;

    float total = 0.0f;
    for (int first = 0; first < p.k; first += p.group) {
        float partial = tf_wo_partial(x + ulong(x_row) * p.k, ew, es, nullptr, wo, 0, col, first, lane, 0);
        for (int offset = 16; offset; offset >>= 1) {
            partial += simd_shuffle_xor(partial, offset);
        }
        total += partial;
    }
    if (lane == 0) out[ulong(slot) * p.n + col] = tf_wo_round(total);
}

constant float TF_FP4_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float tf_fast_fp8(uchar code) {
    const uint c = uint(code);
    const uint e = (c >> 3) & 15u;
    const uint m = c & 7u;
    if (e == 15u && m == 7u) return as_type<float>(0x7fc00000u);
    const uint sign = (c & 128u) << 24;
    if (e == 0u) return as_type<float>(as_type<uint>(float(m) * (1.0f / 512.0f)) | sign);
    return as_type<float>(sign | ((e + 120u) << 23) | (m << 20));
}

// The fast expert kernels below (and moe_nvfp4_tg32.metal's) read a weight's code through these. Weight k of a row
// is a 4-bit FP4 code in bits 4 (k & 1) of byte k >> 1; with TF_QWEN4_Q2 defined (metal_moe.zig sourceOf, for
// the expert cache's 2-bit slots under TF_QWEN4_EXPERT_Q2, a fast mode) it is a 2-bit code in bits 2 (k & 3) of
// byte k >> 2, the codebook expert_q2.zig's and the Android engine's. The scales are read as they are either way.
// qwen4_nvfp4_experts (the reference form) reads FP4 codes only; metal_moe.zig refuses it for 2-bit slots.
#ifdef TF_QWEN4_Q2
constant float TF_Q2_LUT[4] = {1.0772f, 3.9342f, -1.0772f, -3.9342f};
#define TF_EXPERT_ROW(K) ((K) >> 2)
#define TF_EXPERT_CODE(row, k) TF_Q2_LUT[((row)[(k) >> 2] >> (((k) & 3) * 2)) & 3u]
#else
#define TF_EXPERT_ROW(K) ((K) >> 1)
#define TF_EXPERT_CODE(row, k) TF_FP4_LUT[((row)[(k) >> 1] >> (((k) & 1) * 4)) & 15u]
#endif

// Fast 4-cols/simdgroup (16 cols/TG) NVFP4 indexed expert GEMV for group=64, K%64==0.
// Preserves tf_wo_partial's exact lane FMA + xor-shuffle(16,8,4,2,1) + ascending group sum + bf16 round.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_nvfp4_experts_fast(
    device const ushort* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]],
    device const float* global_scales [[buffer(3)]],
    device const uint* ids [[buffer(4)]],
    device const uint* slot_map [[buffer(5)]],
    device ushort* out [[buffer(6)]],
    constant Qwen4Nvfp4Experts& p [[buffer(7)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int slot = int(group.y);
    if (col0 >= p.n || slot >= p.slots) return;

    const int N = p.n;
    const int K = p.k;
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;

    const uint eid = ids[slot];
    const uint pslot = p.use_map ? slot_map[eid] : eid;
    if (pslot == 0xffffffffu) {
        if (lane == 0 && p.keep == 0) {
            device ushort* dst = out + ulong(slot) * ulong(N) + ulong(col0);
            dst[0] = 0;
            if (v1) dst[1] = 0;
            if (v2) dst[2] = 0;
            if (v3) dst[3] = 0;
        }
        return;
    }

    const ulong k_row = ulong(TF_EXPERT_ROW(K));
    const ulong k_s = ulong(K >> 4);
    const device uchar* ew_base = w + ulong(pslot) * p.w_stride_bytes;
    const device uchar* es_base = s + ulong(pslot) * p.s_stride_bytes;
    const device uchar* ew0 = ew_base + ulong(col0) * k_row;
    const device uchar* ew1 = v1 ? (ew0 + k_row) : ew0;
    const device uchar* ew2 = v2 ? (ew0 + 2 * k_row) : ew0;
    const device uchar* ew3 = v3 ? (ew0 + 3 * k_row) : ew0;
    const device uchar* es0 = es_base + ulong(col0) * k_s;
    const device uchar* es1 = v1 ? (es0 + k_s) : es0;
    const device uchar* es2 = v2 ? (es0 + 2 * k_s) : es0;
    const device uchar* es3 = v3 ? (es0 + 3 * k_s) : es0;

    const float gs = p.use_gs_buf ? global_scales[pslot] : p.global_scale;
    const device ushort* xr = x + ulong(slot / p.repeat) * ulong(K);
    const int lane_s = lane >> 4;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int first = 0; first < K; first += 64) {
        const int k0 = first + lane;
        const int k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]);
        const float a1 = tf_wo_bf(xr[k1]);

        const int s0 = (first >> 4) + lane_s;
        const int s1 = s0 + 2;

        float p0 = fma(a0, (TF_EXPERT_CODE(ew0, k0) * tf_fast_fp8(es0[s0])) * gs, 0.0f);
        p0 = fma(a1, (TF_EXPERT_CODE(ew0, k1) * tf_fast_fp8(es0[s1])) * gs, p0);

        float p1 = 0.0f;
        if (v1) {
            p1 = fma(a0, (TF_EXPERT_CODE(ew1, k0) * tf_fast_fp8(es1[s0])) * gs, 0.0f);
            p1 = fma(a1, (TF_EXPERT_CODE(ew1, k1) * tf_fast_fp8(es1[s1])) * gs, p1);
        }
        float p2 = 0.0f;
        if (v2) {
            p2 = fma(a0, (TF_EXPERT_CODE(ew2, k0) * tf_fast_fp8(es2[s0])) * gs, 0.0f);
            p2 = fma(a1, (TF_EXPERT_CODE(ew2, k1) * tf_fast_fp8(es2[s1])) * gs, p2);
        }
        float p3 = 0.0f;
        if (v3) {
            p3 = fma(a0, (TF_EXPERT_CODE(ew3, k0) * tf_fast_fp8(es3[s0])) * gs, 0.0f);
            p3 = fma(a1, (TF_EXPERT_CODE(ew3, k1) * tf_fast_fp8(es3[s1])) * gs, p3);
        }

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
        device ushort* dst = out + ulong(slot) * ulong(N) + ulong(col0);
        dst[0] = tf_wo_round(t0);
        if (v1) dst[1] = tf_wo_round(t1);
        if (v2) dst[2] = tf_wo_round(t2);
        if (v3) dst[3] = tf_wo_round(t3);
    }
}

// qwen4_nvfp4_experts_fast's values with no exchange between lanes (TF_QWEN4_MOE_SERIAL): a thread owns one output
// column of one slot and forms each 64-group's 32 lane values itself (lane l: the same two chained FMAs on inputs
// l and l + 32 of the group), adds them in the xor-shuffle's pairing and operand order (i with i ^ 16, then ^ 8,
// ^ 4, ^ 2, 0 with 1), and the group sums are added in ascending order from 0.0f as that kernel's t += p.
// A threadgroup is 32 columns by p.parts threads: thread (part, lane) takes groups part, part + parts, ... of
// column 32 x + lane and leaves each sum in threadgroup memory; part 0's lanes then add their columns. Each FP8
// scale is decoded once per 16 weights and each code byte loaded once per two. K <= 2048, K % 64 == 0.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_nvfp4_experts_serial(
    device const ushort* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]],
    device const float* global_scales [[buffer(3)]],
    device const uint* ids [[buffer(4)]],
    device const uint* slot_map [[buffer(5)]],
    device ushort* out [[buffer(6)]],
    constant Qwen4Nvfp4Experts& p [[buffer(7)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const int lane = int(lid & 31u);
    const int part = int(lid >> 5);
    const int col = int(group.x) * 32 + lane;
    const int slot = int(group.y);
    if (slot >= p.slots) return;
    const int N = p.n;
    const int K = p.k;
    const int G = K >> 6;
    const bool valid = col < N;
    const uint eid = ids[slot];
    const uint pslot = p.use_map ? slot_map[eid] : eid;
    if (pslot == 0xffffffffu) {
        if (part == 0 && valid && p.keep == 0) out[ulong(slot) * ulong(N) + ulong(col)] = 0;
        return;
    }
    threadgroup float sums[32][32];
    if (valid) {
        const device uchar* wc = w + ulong(pslot) * p.w_stride_bytes + ulong(col) * ulong(TF_EXPERT_ROW(K));
        const device uchar* es = s + ulong(pslot) * p.s_stride_bytes + ulong(col) * ulong(K >> 4);
        const float gs = p.use_gs_buf ? global_scales[pslot] : p.global_scale;
        const device ushort* xr = x + ulong(slot / p.repeat) * ulong(K);
        for (int g = part; g < G; g += p.parts) {
            float m[32];
            for (int h = 0; h < 2; ++h) {
                const float s0 = tf_fast_fp8(es[g * 4 + h]);
                const float s1 = tf_fast_fp8(es[g * 4 + 2 + h]);
                for (int i = 0; i < 16; ++i) {
                    const int l = h * 16 + i;
                    const int k0 = g * 64 + l;
                    const int k1 = k0 + 32;
                    const float w0 = (TF_EXPERT_CODE(wc, k0) * s0) * gs;
                    const float w1 = (TF_EXPERT_CODE(wc, k1) * s1) * gs;
                    m[l] = fma(tf_wo_bf(xr[k1]), w1, fma(tf_wo_bf(xr[k0]), w0, 0.0f));
                }
            }
            for (int i = 0; i < 16; ++i) m[i] = m[i] + m[i ^ 16];
            for (int i = 0; i < 8; ++i) m[i] = m[i] + m[i ^ 8];
            for (int i = 0; i < 4; ++i) m[i] = m[i] + m[i ^ 4];
            for (int i = 0; i < 2; ++i) m[i] = m[i] + m[i ^ 2];
            sums[g][lane] = m[0] + m[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0 && valid) {
        float t = 0.0f;
        for (int g = 0; g < G; ++g) t += sums[g][lane];
        out[ulong(slot) * ulong(N) + ulong(col)] = tf_wo_round(t);
    }
}

struct Qwen4GroupTask {
    uint pslot;
    uint count;
    uint pad0;
    uint pad1;
    uint slot[4];
};

// Groups up to 512 routed slots by resolved pool slot (pslot) into tasks of up to 4 slots sharing one expert.
// Uses a 1-TG bitonic sort in threadgroup memory so arbitrary u32 pslots (including 0xffffffff unmapped) work.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_nvfp4_group_slots(
    device const uint* ids [[buffer(0)]],
    device const uint* slot_map [[buffer(1)]],
    device uint* header [[buffer(2)]],
    device Qwen4GroupTask* tasks [[buffer(3)]],
    constant Qwen4Nvfp4Experts& p [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]]) {
    threadgroup uint tg_pslot[512];
    threadgroup ushort tg_slot[512];

    const uint n_slots = uint(p.slots);
    uint n_pow2 = 16u;
    while (n_pow2 < n_slots) n_pow2 <<= 1;

    for (uint i = lid; i < n_pow2; i += 256u) {
        if (i < n_slots) {
            const uint eid = ids[i];
            tg_pslot[i] = p.use_map ? slot_map[eid] : eid;
            tg_slot[i] = ushort(i);
        } else {
            tg_pslot[i] = 0xffffffffu;
            tg_slot[i] = 0xffffu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= n_pow2; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint mask = j - 1u;
            for (uint idx = lid; idx < (n_pow2 >> 1); idx += 256u) {
                const uint i = ((idx & ~mask) << 1) | (idx & mask);
                const uint ixj = i | j;
                const bool asc = ((i & k) == 0u);
                const ulong ki = (ulong(tg_pslot[i]) << 16) | ulong(tg_slot[i]);
                const ulong kj = (ulong(tg_pslot[ixj]) << 16) | ulong(tg_slot[ixj]);
                if ((asc && ki > kj) || (!asc && ki < kj)) {
                    const uint tp = tg_pslot[i];
                    tg_pslot[i] = tg_pslot[ixj];
                    tg_pslot[ixj] = tp;
                    const ushort ts = tg_slot[i];
                    tg_slot[i] = tg_slot[ixj];
                    tg_slot[ixj] = ts;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lid == 0u) {
        uint num_tasks = 0u;
        uint i = 0u;
        while (i < n_slots) {
            const uint ps = tg_pslot[i];
            Qwen4GroupTask t;
            t.pslot = ps;
            t.pad0 = 0u;
            t.pad1 = 0u;
            uint cnt = 0u;
            while (i < n_slots && tg_pslot[i] == ps && cnt < 4u) {
                t.slot[cnt++] = uint(tg_slot[i++]);
            }
            t.count = cnt;
            for (uint c = cnt; c < 4u; c++) t.slot[c] = 0u;
            tasks[num_tasks++] = t;
        }
        header[0] = num_tasks;
    }
}

// Grouped-by-expert NVFP4 projection: reads each active expert's weights & scales ONCE for up to 4 slots.
// Preserves exact per-slot FMA + simd_shuffle_xor + ascending group sum + bf16 round (0 bit diffs).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_nvfp4_experts_grouped(
    device const ushort* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]],
    device const float* global_scales [[buffer(3)]],
    device const uint* header [[buffer(4)]],
    device const Qwen4GroupTask* tasks [[buffer(5)]],
    device ushort* out [[buffer(6)]],
    constant Qwen4Nvfp4Experts& p [[buffer(7)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint task_idx = group.y;
    if (task_idx >= header[0]) return;

    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int N = p.n;
    if (col0 >= N) return;

    const Qwen4GroupTask task = tasks[task_idx];
    const uint cnt = task.count;
    const uint pslot = task.pslot;
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;

    if (pslot == 0xffffffffu) {
        if (lane == 0) {
            for (uint r = 0u; r < cnt; r++) {
                device ushort* dst = out + ulong(task.slot[r]) * ulong(N) + ulong(col0);
                dst[0] = 0;
                if (v1) dst[1] = 0;
                if (v2) dst[2] = 0;
                if (v3) dst[3] = 0;
            }
        }
        return;
    }

    const int K = p.k;
    const ulong k_row = ulong(TF_EXPERT_ROW(K));
    const ulong k_s = ulong(K >> 4);
    const device uchar* ew_base = w + ulong(pslot) * p.w_stride_bytes;
    const device uchar* es_base = s + ulong(pslot) * p.s_stride_bytes;
    const device uchar* ew0 = ew_base + ulong(col0) * k_row;
    const device uchar* ew1 = v1 ? (ew0 + k_row) : ew0;
    const device uchar* ew2 = v2 ? (ew0 + 2 * k_row) : ew0;
    const device uchar* ew3 = v3 ? (ew0 + 3 * k_row) : ew0;
    const device uchar* es0 = es_base + ulong(col0) * k_s;
    const device uchar* es1 = v1 ? (es0 + k_s) : es0;
    const device uchar* es2 = v2 ? (es0 + 2 * k_s) : es0;
    const device uchar* es3 = v3 ? (es0 + 3 * k_s) : es0;

    const float gs = p.use_gs_buf ? global_scales[pslot] : p.global_scale;
    const uint rep = uint(p.repeat);
    const device ushort* xr0 = x + ulong(task.slot[0] / rep) * ulong(K);
    const device ushort* xr1 = (cnt > 1u) ? (x + ulong(task.slot[1] / rep) * ulong(K)) : xr0;
    const device ushort* xr2 = (cnt > 2u) ? (x + ulong(task.slot[2] / rep) * ulong(K)) : xr0;
    const device ushort* xr3 = (cnt > 3u) ? (x + ulong(task.slot[3] / rep) * ulong(K)) : xr0;

    const int lane_s = lane >> 4;

    float t0_0 = 0.0f, t1_0 = 0.0f, t2_0 = 0.0f, t3_0 = 0.0f;
    float t0_1 = 0.0f, t1_1 = 0.0f, t2_1 = 0.0f, t3_1 = 0.0f;
    float t0_2 = 0.0f, t1_2 = 0.0f, t2_2 = 0.0f, t3_2 = 0.0f;
    float t0_3 = 0.0f, t1_3 = 0.0f, t2_3 = 0.0f, t3_3 = 0.0f;

#define TF_GRP_ACCUM(XR, T0, T1, T2, T3) \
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
        const int s0 = (first >> 4) + lane_s;
        const int s1 = s0 + 2;
        const int k0 = first + lane;
        const int k1 = k0 + 32;

        const float w0_0 = (TF_EXPERT_CODE(ew0, k0) * tf_fast_fp8(es0[s0])) * gs;
        const float w0_1 = (TF_EXPERT_CODE(ew0, k1) * tf_fast_fp8(es0[s1])) * gs;
        const float w1_0 = v1 ? (TF_EXPERT_CODE(ew1, k0) * tf_fast_fp8(es1[s0])) * gs : 0.0f;
        const float w1_1 = v1 ? (TF_EXPERT_CODE(ew1, k1) * tf_fast_fp8(es1[s1])) * gs : 0.0f;
        const float w2_0 = v2 ? (TF_EXPERT_CODE(ew2, k0) * tf_fast_fp8(es2[s0])) * gs : 0.0f;
        const float w2_1 = v2 ? (TF_EXPERT_CODE(ew2, k1) * tf_fast_fp8(es2[s1])) * gs : 0.0f;
        const float w3_0 = v3 ? (TF_EXPERT_CODE(ew3, k0) * tf_fast_fp8(es3[s0])) * gs : 0.0f;
        const float w3_1 = v3 ? (TF_EXPERT_CODE(ew3, k1) * tf_fast_fp8(es3[s1])) * gs : 0.0f;

        TF_GRP_ACCUM(xr0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1u) TF_GRP_ACCUM(xr1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2u) TF_GRP_ACCUM(xr2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3u) TF_GRP_ACCUM(xr3, t0_3, t1_3, t2_3, t3_3);
    }
#undef TF_GRP_ACCUM

    if (lane == 0) {
#define TF_GRP_STORE(IDX, T0, T1, T2, T3) \
        do { \
            device ushort* dst = out + ulong(task.slot[(IDX)]) * ulong(N) + ulong(col0); \
            dst[0] = tf_wo_round((T0)); \
            if (v1) dst[1] = tf_wo_round((T1)); \
            if (v2) dst[2] = tf_wo_round((T2)); \
            if (v3) dst[3] = tf_wo_round((T3)); \
        } while (0)
        TF_GRP_STORE(0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1u) TF_GRP_STORE(1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2u) TF_GRP_STORE(2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3u) TF_GRP_STORE(3, t0_3, t1_3, t2_3, t3_3);
#undef TF_GRP_STORE
    }
}

struct Qwen4RouteArgs {
    int experts;
    int topk;
    int ld;
    int has_shared_gate;
};

// CUDA route_rows.cu exact parity: fp32 logits [rows, ld], repeated max (lower id wins ties),
// softmax over top-k ONLY (single bf16 round), shared gate = bf16(sigmoid(bf16(logits[experts]))).
[[kernel]] void qwen4_route(
    device const float* logits [[buffer(0)]],
    device uint* pick [[buffer(1)]],
    device float* weight [[buffer(2)]],
    constant Qwen4RouteArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float best_v[32];
    threadgroup int best_i[32];
    threadgroup int sel[16];
    threadgroup float sel_v[16];

    device const float* z = logits + ulong(r) * a.ld;
    const bool mine = int(t) < a.experts;
    float key = mine ? z[t] : -INFINITY;

    for (int k = 0; k < a.topk; k++) {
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
            for (uint g = 1; g < nsg; g++) {
                if (best_v[g] > bv || (best_v[g] == bv && best_i[g] < bi)) {
                    bv = best_v[g];
                    bi = best_i[g];
                }
            }
            sel[k] = bi;
            sel_v[k] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(t) == sel[k]) key = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t == 0) {
        const float top = sel_v[0];
        float ex[16];
        float sum = 0.0f;
        for (int k = 0; k < a.topk; k++) {
            ex[k] = precise::exp(sel_v[k] - top);
            sum += ex[k];
        }
        const ulong base = ulong(r) * (a.topk + 1);
        for (int k = 0; k < a.topk; k++) {
            pick[base + k] = uint(sel[k]);
            weight[base + k] = float(bfloat(ex[k] / sum));
        }
        pick[base + a.topk] = uint(a.experts);
        if (a.has_shared_gate) {
            const float sg_bf = float(bfloat(z[a.experts]));
            weight[base + a.topk] = float(bfloat(1.0f / (1.0f + precise::exp(-sg_bf))));
        } else {
            weight[base + a.topk] = 1.0f;
        }
    }
}

struct Qwen4CombineArgs {
    int hidden;
    int topk;
    int shared_in_out;
    int pad;
};

// CUDA flashnext_hc.cu exact parity: single fp32 FMA chain acc = fma(Y[slot], W[slot], acc)
// for slot 0..topk-1, then shared last, then ONE final bf16 rounding.
[[kernel]] void qwen4_combine(
    device const ushort* y [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant Qwen4CombineArgs& a [[buffer(3)]],
    uint2 g [[thread_position_in_grid]]) {
    const ulong r = g.y;
    const ulong j = g.x;
    if (int(j) >= a.hidden) return;
    const ulong stride = ulong(a.topk + 1);
    float acc = 0.0f;
    for (int k = 0; k < a.topk; k++) {
        const float yk = tf_wo_bf(y[(r * stride + ulong(k)) * ulong(a.hidden) + j]);
        acc = fma(yk, weight[r * stride + ulong(k)], acc);
    }
    const float sh = a.shared_in_out
        ? tf_wo_bf(out[r * ulong(a.hidden) + j])
        : tf_wo_bf(y[(r * stride + ulong(a.topk)) * ulong(a.hidden) + j]);
    acc = fma(sh, weight[r * stride + ulong(a.topk)], acc);
    out[r * ulong(a.hidden) + j] = tf_wo_round(acc);
}

struct Qwen4CombineWbArgs {
    int hidden;
    int topk;
    int streams;
    int round_mid;
};

// Bit-exact fusion of qwen4_combine (shared_in_out=1) + qwen4_hc_pointwise (op=0 branch writeback).
// Eliminates intermediate y_all write/read, 3x 64-bit integer divisions per element, and one full dispatch.
[[kernel]] void qwen4_combine_writeback(
    device const ushort* y [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const ushort* shared [[buffer(2)]],
    device const ushort* inj [[buffer(3)]],
    device ushort* h [[buffer(4)]],
    constant Qwen4CombineWbArgs& a [[buffer(5)]],
    uint2 g [[thread_position_in_grid]]) {
    const ulong r = g.y;
    const ulong j = g.x;
    if (int(j) >= a.hidden) return;
    const ulong stride = ulong(a.topk + 1);
    const ulong hidden = ulong(a.hidden);
    float acc = 0.0f;
    for (int k = 0; k < a.topk; k++) {
        const float yk = tf_wo_bf(y[(r * stride + ulong(k)) * hidden + j]);
        acc = fma(yk, weight[r * stride + ulong(k)], acc);
    }
    const float sh = tf_wo_bf(shared[r * hidden + j]);
    acc = fma(sh, weight[r * stride + ulong(a.topk)], acc);
    const float bx = tf_wo_bf(tf_wo_round(acc));
    device ushort* hr = h + r * ulong(a.streams) * hidden + j;
    const device ushort* injr = inj + r * ulong(a.streams);
    for (int s = 0; s < a.streams; s++) {
        const ulong off = ulong(s) * hidden;
        const float g_val = tf_wo_bf(injr[s]);
        const float res = tf_wo_bf(hr[off]);
        hr[off] = tf_wo_round(a.round_mid ? (res + tf_wo_bf(tf_wo_round(bx * g_val))) : fma(bx, g_val, res));
    }
}

// ============================================================================
// Full-macro expert-grouped NVFP4 simdgroup_matrix GEMM kernels for prefill.
// ============================================================================

struct Qwen4ExpertTile {
    uint eid;
    uint count;
    uint row[32];
    uint out_idx[32];
};

struct Qwen4Nvfp4GateUpSgArgs {
    int n_tiles;
    int n;
    int k;
    int use_map;
    int use_gs_buf;
    int pad0;
    ulong wg_stride;
    ulong sg_stride;
    ulong wu_stride;
    ulong su_stride;
    float gs_g;
    float gs_u;
};

struct Qwen4Nvfp4DownSgArgs {
    int n_tiles;
    int n;
    int k;
    int use_map;
    int use_gs_buf;
    int pad0;
    ulong w_stride;
    ulong s_stride;
    float gs;
    float pad1;
};

// Fused gate + up + SwiGLU across up to 32 tokens sharing one expert (BM=32, BN=64, BK=32, 8 simdgroups).
// Zero-spill: 256 threads (2x4 grid of 16x16), each simdgroup holds 8 accumulators (4 gate + 4 up), 12.5 KB TG.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_nvfp4_experts_gate_up_swiglu_sg(
    device const ushort* x [[buffer(0)]],
    device const uchar* wg [[buffer(1)]],
    device const uchar* sg_buf [[buffer(2)]],
    device const float* gsg [[buffer(3)]],
    device const uchar* wu [[buffer(4)]],
    device const uchar* su_buf [[buffer(5)]],
    device const float* gsu [[buffer(6)]],
    device const Qwen4ExpertTile* tiles [[buffer(7)]],
    device const uint* slot_map [[buffer(8)]],
    device ushort* act [[buffer(9)]],
    constant Qwen4Nvfp4GateUpSgArgs& p [[buffer(10)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const int tile_idx = int(group.y);
    const int col0 = int(group.x) * 64;
    if (tile_idx >= p.n_tiles || col0 >= p.n) return;

    const Qwen4ExpertTile tile = tiles[tile_idx];
    const uint pslot = p.use_map ? slot_map[tile.eid] : tile.eid;
    const int K = p.k;
    const int N = p.n;
    const int sg = int(lid >> 5);
    const int count = int(tile.count);

    if (pslot == 0xffffffffu) {
        const int out_row = int(lid >> 3);
        const int out_col = int(lid & 7u) * 8;
        if (out_row < count) {
            device ushort* dst = act + ulong(tile.out_idx[out_row]) * ulong(N) + ulong(col0 + out_col);
            for (int j = 0; j < 8; ++j) if (col0 + out_col + j < N) dst[j] = 0;
        }
        return;
    }

    const device uchar* ew_g = wg + ulong(pslot) * p.wg_stride;
    const device uchar* es_g = sg_buf + ulong(pslot) * p.sg_stride;
    const float g_scale = p.use_gs_buf ? gsg[pslot] : p.gs_g;

    const device uchar* ew_u = wu + ulong(pslot) * p.wu_stride;
    const device uchar* es_u = su_buf + ulong(pslot) * p.su_stride;
    const float u_scale = p.use_gs_buf ? gsu[pslot] : p.gs_u;

    threadgroup union {
        struct {
            half As[32][72];
            half Bs[64][72];
        } ab;
        float Cs[32][64];
    } tg;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row = int(lid >> 3);      // 0..31
    const int a_col = int(lid & 7u) * 8;  // 0, 8, ..., 56
    const bool a_valid = a_row < count;
    const ulong x_base = a_valid ? ulong(tile.row[a_row]) * ulong(K) : 0ul;

    const int b_n = int(lid >> 2);        // 0..63 (4 consecutive lanes read 32 contiguous bytes!)
    const int b_k = int(lid & 3u) * 16;   // 0, 16, 32, 48 (exact 16-elem NVFP4 scale block per thread!)
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;
    const ulong w_col_off = ulong(col_b) * ulong(TF_EXPERT_ROW(K));
    const ulong s_col_off = ulong(col_b) * ulong(K >> 4);
    const int sg_m = (sg >> 2) * 16;      // 0 or 16
    const int n_off = (sg & 3) * 16;      // 0, 16, 32, 48

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (a_valid) {
            const device ushort* xp = x + x_base + ulong(k0 + a_col);
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.As[a_row][a_col + j] = half(tf_wo_bf(xp[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.As[a_row][a_col + j] = half(0.0f);
        }

        // Phase 1: dequant gate into shared Bs (13.5 KB total TG -> 2x occupancy on A18 Pro!)
        if (col_valid) {
            const int kb = k0 + b_k;
            const float scg = tf_fast_fp8(es_g[s_col_off + ulong(kb >> 4)]) * g_scale;
            #ifdef TF_QWEN4_Q2
            const device uchar* wpg = ew_g + w_col_off + ulong(kb >> 2);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uchar bg = wpg[j];
                tg.ab.Bs[b_n][b_k + j * 4 + 0] = half(TF_Q2_LUT[bg & 3u] * scg);
                tg.ab.Bs[b_n][b_k + j * 4 + 1] = half(TF_Q2_LUT[(bg >> 2) & 3u] * scg);
                tg.ab.Bs[b_n][b_k + j * 4 + 2] = half(TF_Q2_LUT[(bg >> 4) & 3u] * scg);
                tg.ab.Bs[b_n][b_k + j * 4 + 3] = half(TF_Q2_LUT[(bg >> 6) & 3u] * scg);
            }
            #else
            const device uchar* wpg = ew_g + w_col_off + ulong(kb >> 1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uchar bg = wpg[j];
                tg.ab.Bs[b_n][b_k + j * 2 + 0] = half(TF_FP4_LUT[bg & 15u] * scg);
                tg.ab.Bs[b_n][b_k + j * 2 + 1] = half(TF_FP4_LUT[bg >> 4] * scg);
            }
            #endif
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) tg.ab.Bs[b_n][b_k + j] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 a0, a1, bg0, bg1;
            simdgroup_load(a0, &tg.ab.As[sg_m + 0][ks], 72);
            simdgroup_load(a1, &tg.ab.As[sg_m + 8][ks], 72);
            simdgroup_load(bg0, &tg.ab.Bs[n_off + 0][ks], 72, ulong2(0, 0), true);
            simdgroup_load(bg1, &tg.ab.Bs[n_off + 8][ks], 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(g00, a0, bg0, g00);
            simdgroup_multiply_accumulate(g01, a0, bg1, g01);
            simdgroup_multiply_accumulate(g10, a1, bg0, g10);
            simdgroup_multiply_accumulate(g11, a1, bg1, g11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: dequant up into the same Bs (reusing As already in TG!)
        if (col_valid) {
            const int kb = k0 + b_k;
            const float scu = tf_fast_fp8(es_u[s_col_off + ulong(kb >> 4)]) * u_scale;
            #ifdef TF_QWEN4_Q2
            const device uchar* wpu = ew_u + w_col_off + ulong(kb >> 2);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uchar bu = wpu[j];
                tg.ab.Bs[b_n][b_k + j * 4 + 0] = half(TF_Q2_LUT[bu & 3u] * scu);
                tg.ab.Bs[b_n][b_k + j * 4 + 1] = half(TF_Q2_LUT[(bu >> 2) & 3u] * scu);
                tg.ab.Bs[b_n][b_k + j * 4 + 2] = half(TF_Q2_LUT[(bu >> 4) & 3u] * scu);
                tg.ab.Bs[b_n][b_k + j * 4 + 3] = half(TF_Q2_LUT[(bu >> 6) & 3u] * scu);
            }
            #else
            const device uchar* wpu = ew_u + w_col_off + ulong(kb >> 1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uchar bu = wpu[j];
                tg.ab.Bs[b_n][b_k + j * 2 + 0] = half(TF_FP4_LUT[bu & 15u] * scu);
                tg.ab.Bs[b_n][b_k + j * 2 + 1] = half(TF_FP4_LUT[bu >> 4] * scu);
            }
            #endif
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) tg.ab.Bs[b_n][b_k + j] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 a0, a1, bu0, bu1;
            simdgroup_load(a0, &tg.ab.As[sg_m + 0][ks], 72);
            simdgroup_load(a1, &tg.ab.As[sg_m + 8][ks], 72);
            simdgroup_load(bu0, &tg.ab.Bs[n_off + 0][ks], 72, ulong2(0, 0), true);
            simdgroup_load(bu1, &tg.ab.Bs[n_off + 8][ks], 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(u00, a0, bu0, u00);
            simdgroup_multiply_accumulate(u01, a0, bu1, u01);
            simdgroup_multiply_accumulate(u10, a1, bu0, u10);
            simdgroup_multiply_accumulate(u11, a1, bu1, u11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int out_row = int(lid >> 3);
    const int out_col = int(lid & 7u) * 8;

    simdgroup_store(g00, &tg.Cs[sg_m + 0][n_off + 0], 64);
    simdgroup_store(g01, &tg.Cs[sg_m + 0][n_off + 8], 64);
    simdgroup_store(g10, &tg.Cs[sg_m + 8][n_off + 0], 64);
    simdgroup_store(g11, &tg.Cs[sg_m + 8][n_off + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) gv[j] = tg.Cs[out_row][out_col + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(u00, &tg.Cs[sg_m + 0][n_off + 0], 64);
    simdgroup_store(u01, &tg.Cs[sg_m + 0][n_off + 8], 64);
    simdgroup_store(u10, &tg.Cs[sg_m + 8][n_off + 0], 64);
    simdgroup_store(u11, &tg.Cs[sg_m + 8][n_off + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (out_row < count) {
        device ushort* dst = act + ulong(tile.out_idx[out_row]) * ulong(N) + ulong(col0 + out_col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (col0 + out_col + j < N) {
                const float g = tf_wo_bf(tf_wo_round(gv[j]));
                const float u = tf_wo_bf(tf_wo_round(tg.Cs[out_row][out_col + j]));
                const float silu = g / (1.0f + precise::exp(-g));
                dst[j] = tf_wo_round(silu * u);
            }
        }
    }
}

// Grouped NVFP4 down projection across up to 32 tokens sharing one expert (BM=32, BN=64, BK=32, 8 simdgroups).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_nvfp4_experts_down_sg(
    device const ushort* act [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]],
    device const float* global_scales [[buffer(3)]],
    device const Qwen4ExpertTile* tiles [[buffer(4)]],
    device const uint* slot_map [[buffer(5)]],
    device ushort* ys [[buffer(6)]],
    constant Qwen4Nvfp4DownSgArgs& p [[buffer(7)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const int tile_idx = int(group.y);
    const int col0 = int(group.x) * 64;
    if (tile_idx >= p.n_tiles || col0 >= p.n) return;

    const Qwen4ExpertTile tile = tiles[tile_idx];
    const uint pslot = p.use_map ? slot_map[tile.eid] : tile.eid;
    const int K = p.k;
    const int N = p.n;
    const int sg = int(lid >> 5);
    const int count = int(tile.count);

    if (pslot == 0xffffffffu) {
        const int out_row = int(lid >> 3);
        const int out_col = int(lid & 7u) * 8;
        if (out_row < count) {
            device ushort* dst = ys + ulong(tile.out_idx[out_row]) * ulong(N) + ulong(col0 + out_col);
            for (int j = 0; j < 8; ++j) if (col0 + out_col + j < N) dst[j] = 0;
        }
        return;
    }

    const device uchar* ew = w + ulong(pslot) * p.w_stride;
    const device uchar* es = s + ulong(pslot) * p.s_stride;
    const float gs = p.use_gs_buf ? global_scales[pslot] : p.gs;

    threadgroup union {
        struct {
            half As[32][72];
            half Bs[64][72];
        } ab;
        float Cs[32][64];
    } tg;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row = int(lid >> 3);
    const int a_col = int(lid & 7u) * 8;
    const bool a_valid = a_row < count;
    const ulong x_base = a_valid ? ulong(tile.out_idx[a_row]) * ulong(K) : 0ul;

    const int b_n = int(lid >> 2);
    const int b_k = int(lid & 3u) * 16;
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;
    const ulong w_col_off = ulong(col_b) * ulong(TF_EXPERT_ROW(K));
    const ulong s_col_off = ulong(col_b) * ulong(K >> 4);
    const int sg_m = (sg >> 2) * 16;
    const int n_off = (sg & 3) * 16;

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (a_valid) {
            const device ushort* xp = act + x_base + ulong(k0 + a_col);
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.As[a_row][a_col + j] = half(tf_wo_bf(xp[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) tg.ab.As[a_row][a_col + j] = half(0.0f);
        }

        if (col_valid) {
            const int kb = k0 + b_k;
            const float sc = tf_fast_fp8(es[s_col_off + ulong(kb >> 4)]) * gs;
            #ifdef TF_QWEN4_Q2
            const device uchar* wp = ew + w_col_off + ulong(kb >> 2);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uchar byte = wp[j];
                tg.ab.Bs[b_n][b_k + j * 4 + 0] = half(TF_Q2_LUT[byte & 3u] * sc);
                tg.ab.Bs[b_n][b_k + j * 4 + 1] = half(TF_Q2_LUT[(byte >> 2) & 3u] * sc);
                tg.ab.Bs[b_n][b_k + j * 4 + 2] = half(TF_Q2_LUT[(byte >> 4) & 3u] * sc);
                tg.ab.Bs[b_n][b_k + j * 4 + 3] = half(TF_Q2_LUT[(byte >> 6) & 3u] * sc);
            }
            #else
            const device uchar* wp = ew + w_col_off + ulong(kb >> 1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uchar byte = wp[j];
                tg.ab.Bs[b_n][b_k + j * 2 + 0] = half(TF_FP4_LUT[byte & 15u] * sc);
                tg.ab.Bs[b_n][b_k + j * 2 + 1] = half(TF_FP4_LUT[byte >> 4] * sc);
            }
            #endif
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) tg.ab.Bs[b_n][b_k + j] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &tg.ab.As[sg_m + 0][ks], 72);
            simdgroup_load(a1, &tg.ab.As[sg_m + 8][ks], 72);
            simdgroup_load(b0, &tg.ab.Bs[n_off + 0][ks], 72, ulong2(0, 0), true);
            simdgroup_load(b1, &tg.ab.Bs[n_off + 8][ks], 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &tg.Cs[sg_m + 0][n_off + 0], 64);
    simdgroup_store(acc01, &tg.Cs[sg_m + 0][n_off + 8], 64);
    simdgroup_store(acc10, &tg.Cs[sg_m + 8][n_off + 0], 64);
    simdgroup_store(acc11, &tg.Cs[sg_m + 8][n_off + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int out_row = int(lid >> 3);
    const int out_col = int(lid & 7u) * 8;
    if (out_row < count) {
        device ushort* dst = ys + ulong(tile.out_idx[out_row]) * ulong(N) + ulong(col0 + out_col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (col0 + out_col + j < N) dst[j] = tf_wo_round(tg.Cs[out_row][out_col + j]);
        }
    }
}
