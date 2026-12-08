// The indexed NVFP4 expert kernels on threadgroups of one simdgroup (TF_QWEN4_TG32 bit 2). metal_moe.zig appends
// this text to moe_nvfp4.metal's, so Qwen4Nvfp4Experts, TF_FP4_LUT and tf_fast_fp8 are that file's.
//  - qwen4_nvfp4_experts_tg32: qwen4_nvfp4_experts_fast's values. A threadgroup is that kernel's simdgroup: output
//    columns 4 x .. 4 x + 3 of slot y, lane l's two chained FMAs on inputs l and l + 32 of a 64-group, the
//    xor-shuffle sum (16, 8, 4, 2, 1), the group sums added in ascending order from 0.0f, the BF16 rounding.
//    n % 4 == 0 and K % 64 == 0.
//  - qwen4_nvfp4_experts_serial_tg32: qwen4_nvfp4_experts_serial with one thread a column and no threadgroup
//    memory: thread l of threadgroup (x, y) owns column 32 x + l of slot y, forms each 64-group's 32 lane values
//    itself, adds them in the xor-shuffle's pairing and operand order and adds the group sums in ascending order
//    from 0.0f. K % 64 == 0.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void qwen4_nvfp4_experts_tg32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* s [[buffer(2)]],
    device const float* global_scales [[buffer(3)]], device const uint* ids [[buffer(4)]],
    device const uint* slot_map [[buffer(5)]], device ushort* out [[buffer(6)]],
    constant Qwen4Nvfp4Experts& p [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k);
    const uint col0 = group.x * 4, slot = group.y;
    if (col0 >= N || slot >= uint(p.slots)) return;
    const uint eid = ids[slot];
    const uint pslot = p.use_map ? slot_map[eid] : eid;
    device ushort* dst = out + ulong(slot) * ulong(N) + ulong(col0);
    if (pslot == 0xffffffffu) {
        if (lane == 0 && p.keep == 0)
            for (uint j = 0; j < 4; ++j) dst[j] = 0;
        return;
    }
    const device uchar* ew = w + ulong(pslot) * p.w_stride_bytes + ulong(col0) * ulong(K / 2);
    const device uchar* es = s + ulong(pslot) * p.s_stride_bytes + ulong(col0) * ulong(K / 16);
    const float gs = p.use_gs_buf ? global_scales[pslot] : p.global_scale;
    const device ushort* xr = x + ulong(slot / uint(p.repeat)) * ulong(K);
    const uint shift = (lane & 1u) * 4u;
    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint first = 0; first < K; first += 64) {
        const uint k0 = first + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]), a1 = tf_wo_bf(xr[k1]);
        float part[4];
        for (uint j = 0; j < 4; ++j) {
            const device uchar* wc = ew + ulong(j) * ulong(K / 2);
            const device uchar* sc = es + ulong(j) * ulong(K / 16);
            const float w0 = (TF_FP4_LUT[(wc[k0 >> 1] >> shift) & 15u] * tf_fast_fp8(sc[k0 >> 4])) * gs;
            const float w1 = (TF_FP4_LUT[(wc[k1 >> 1] >> shift) & 15u] * tf_fast_fp8(sc[k1 >> 4])) * gs;
            part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
        for (uint j = 0; j < 4; ++j) t[j] += part[j];
    }
    if (lane == 0)
        for (uint j = 0; j < 4; ++j) dst[j] = tf_wo_round(t[j]);
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void qwen4_nvfp4_experts_serial_tg32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* s [[buffer(2)]],
    device const float* global_scales [[buffer(3)]], device const uint* ids [[buffer(4)]],
    device const uint* slot_map [[buffer(5)]], device ushort* out [[buffer(6)]],
    constant Qwen4Nvfp4Experts& p [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col = group.x * 32 + lane, slot = group.y;
    if (col >= N || slot >= uint(p.slots)) return;
    const uint eid = ids[slot];
    const uint pslot = p.use_map ? slot_map[eid] : eid;
    if (pslot == 0xffffffffu) {
        if (p.keep == 0) out[ulong(slot) * ulong(N) + ulong(col)] = 0;
        return;
    }
    const device uchar* wc = w + ulong(pslot) * p.w_stride_bytes + ulong(col) * ulong(K / 2);
    const device uchar* es = s + ulong(pslot) * p.s_stride_bytes + ulong(col) * ulong(K / 16);
    const float gs = p.use_gs_buf ? global_scales[pslot] : p.global_scale;
    const device ushort* xr = x + ulong(slot / uint(p.repeat)) * ulong(K);
    float total = 0.0f;
    for (uint g = 0; g < G; ++g) {
        float m[32];
        for (uint h = 0; h < 2; ++h) {
            const float s0 = tf_fast_fp8(es[g * 4 + h]), s1 = tf_fast_fp8(es[g * 4 + 2 + h]);
            for (uint i = 0; i < 16; ++i) {
                const uint l = h * 16 + i, k0 = g * 64 + l, k1 = k0 + 32;
                const uint shift = (l & 1u) * 4u;
                const float w0 = (TF_FP4_LUT[(wc[k0 >> 1] >> shift) & 15u] * s0) * gs;
                const float w1 = (TF_FP4_LUT[(wc[k1 >> 1] >> shift) & 15u] * s1) * gs;
                m[l] = fma(tf_wo_bf(xr[k1]), w1, fma(tf_wo_bf(xr[k0]), w0, 0.0f));
            }
        }
        for (uint i = 0; i < 16; ++i) m[i] = m[i] + m[i ^ 16u];
        for (uint i = 0; i < 8; ++i) m[i] = m[i] + m[i ^ 8u];
        for (uint i = 0; i < 4; ++i) m[i] = m[i] + m[i ^ 4u];
        for (uint i = 0; i < 2; ++i) m[i] = m[i] + m[i ^ 2u];
        total += m[0] + m[1];
    }
    out[ulong(slot) * ulong(N) + ulong(col)] = tf_wo_round(total);
}
