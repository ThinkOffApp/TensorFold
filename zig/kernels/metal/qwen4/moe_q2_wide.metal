// TF_QWEN4_Q2_WIDE (metal_moe.zig): the indexed expert projection over the expert cache's 2-bit slots
// (TF_QWEN4_EXPERT_Q2) with 16-byte code loads. metal_moe.zig appends this text to moe_nvfp4.metal's, so
// Qwen4Nvfp4Experts, TF_Q2_LUT, tf_fast_fp8, tf_wo_bf and tf_wo_round are that file's.
//  - qwen4_q2_experts_wide: qwen4_nvfp4_experts_serial_tg32's values, bit for bit. A column's 64-group sum is the
//    same 32 lane values (fma(x[k + 32], w(k + 32), fma(x[k], w(k), 0.0f)), w = (code * scale) * global), added in
//    the xor-shuffle's pairing (16, 8, 4, 2, then lanes 0 and 1), and the group sums are added in ascending order
//    from 0.0f; what changes is who computes what. A threadgroup is 4 simdgroups and 16 columns of one slot; in a
//    simdgroup, 8 lanes share a column and lane j of them forms the sums of groups j, j + 8, ... from one 16-byte
//    load of the group's 64 codes and one 4-byte load of its four scales (the 8 lanes read 128 contiguous bytes of
//    the column's row); the column's lanes then add the 8 sums in ascending order through simd_shuffle. The input
//    row is staged once a threadgroup in threadgroup memory as floats (65 a group, so the 8 lanes' reads fall in
//    different banks). Grid (N / 16, slots, projections): z = 1 is a second projection of the same shape on the
//    same input (buffers 8 to 11: the expert gate and up in one dispatch). N % 16 == 0, K % 512 == 0, K <= 2048;
//    codes 16-byte and scales 4-byte aligned (metal_moe.zig checks).
#ifdef TF_QWEN4_Q2
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_q2_experts_wide(
    device const ushort* x [[buffer(0)]], device const uchar* w0 [[buffer(1)]], device const uchar* s0 [[buffer(2)]],
    device const float* gs0 [[buffer(3)]], device const uint* ids [[buffer(4)]],
    device const uint* slot_map [[buffer(5)]], device ushort* out0 [[buffer(6)]],
    constant Qwen4Nvfp4Experts& p [[buffer(7)]],
    device const uchar* w1 [[buffer(8)]], device const uchar* s1 [[buffer(9)]], device const float* gs1 [[buffer(10)]],
    device ushort* out1 [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup float xs[32 * 65];
    const uint N = uint(p.n), K = uint(p.k), G = K / 64u;
    const uint slot = group.y;
    const bool second = group.z != 0u;
    device const uchar* w = second ? w1 : w0;
    device const uchar* s = second ? s1 : s0;
    device const float* gsb = second ? gs1 : gs0;
    device ushort* out = second ? out1 : out0;
    const uint lane = tid & 31u, sub = lane & 7u;
    const uint col = group.x * 16u + (tid >> 5) * 4u + (lane >> 3);
    const uint eid = ids[slot];
    const uint pslot = p.use_map ? slot_map[eid] : eid;
    if (pslot == 0xffffffffu) {
        if (p.keep == 0 && sub == 0u) out[ulong(slot) * ulong(N) + ulong(col)] = 0;
        return;
    }
    const device ushort* xr = x + ulong(slot / uint(p.repeat)) * ulong(K);
    for (uint i = tid; i < K; i += 128u) xs[(i >> 6) * 65u + (i & 63u)] = tf_wo_bf(xr[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* wc = (const device uint4*)(w + ulong(pslot) * p.w_stride_bytes + ulong(col) * ulong(K >> 2));
    const device uint* es = (const device uint*)(s + ulong(pslot) * p.s_stride_bytes + ulong(col) * ulong(K >> 4));
    const float gs = p.use_gs_buf ? gsb[pslot] : p.global_scale;
    float total = 0.0f;
    for (uint base = 0; base < G; base += 8u) {
        const uint g = base + sub;
        const uint4 cw = wc[g];
        const uint sc = es[g];
        const float sa0 = tf_fast_fp8(uchar(sc)), sa1 = tf_fast_fp8(uchar(sc >> 8));
        const float sb0 = tf_fast_fp8(uchar(sc >> 16)), sb1 = tf_fast_fp8(uchar(sc >> 24));
        const float va0_0 = (1.0772f * sa0) * gs, va0_1 = (3.9342f * sa0) * gs;
        const float vb0_0 = (1.0772f * sb0) * gs, vb0_1 = (3.9342f * sb0) * gs;
        const float va1_0 = (1.0772f * sa1) * gs, va1_1 = (3.9342f * sa1) * gs;
        const float vb1_0 = (1.0772f * sb1) * gs, vb1_1 = (3.9342f * sb1) * gs;
        threadgroup const float* xg = xs + g * 65u;
        float m[32];
        for (uint i = 0; i < 16u; ++i) {
            const uint ca = (cw.x >> (2u * i)) & 3u;
            const uint cb = (cw.z >> (2u * i)) & 3u;
            const float wa = (ca & 2u) ? -((ca & 1u) ? va0_1 : va0_0) : ((ca & 1u) ? va0_1 : va0_0);
            const float wb = (cb & 2u) ? -((cb & 1u) ? vb0_1 : vb0_0) : ((cb & 1u) ? vb0_1 : vb0_0);
            m[i] = fma(xg[32u + i], wb, fma(xg[i], wa, 0.0f));
        }
        for (uint i = 0; i < 16u; ++i) {
            const uint ca = (cw.y >> (2u * i)) & 3u;
            const uint cb = (cw.w >> (2u * i)) & 3u;
            const float wa = (ca & 2u) ? -((ca & 1u) ? va1_1 : va1_0) : ((ca & 1u) ? va1_1 : va1_0);
            const float wb = (cb & 2u) ? -((cb & 1u) ? vb1_1 : vb1_0) : ((cb & 1u) ? vb1_1 : vb1_0);
            m[16u + i] = fma(xg[48u + i], wb, fma(xg[16u + i], wa, 0.0f));
        }
        for (uint i = 0; i < 16u; ++i) m[i] = m[i] + m[i ^ 16u];
        for (uint i = 0; i < 8u; ++i) m[i] = m[i] + m[i ^ 8u];
        for (uint i = 0; i < 4u; ++i) m[i] = m[i] + m[i ^ 4u];
        for (uint i = 0; i < 2u; ++i) m[i] = m[i] + m[i ^ 2u];
        const float v = m[0] + m[1];
        const uint first = lane & ~7u;
        for (uint j = 0; j < 8u; ++j) total += simd_shuffle(v, ushort(first + j));
    }
    if (sub == 0u) out[ulong(slot) * ulong(N) + ulong(col)] = tf_wo_round(total);
}

// Grouped-by-expert wide 2-bit projection for multi-row verify (2..4 rows): reads each active expert's 16-byte
// codes and 4-byte scales ONCE for up to 4 slots sharing the same pslot (from qwen4_nvfp4_group_slots).
// Bit-exact with qwen4_q2_experts_wide (identical FMA and reduction order), staging up to 4 BF16 rows in 16.6 KB TG.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_q2_experts_wide_grouped(
    device const ushort* x [[buffer(0)]], device const uchar* w0 [[buffer(1)]], device const uchar* s0 [[buffer(2)]],
    device const float* gs0 [[buffer(3)]], device const uint* header [[buffer(4)]],
    device const Qwen4GroupTask* tasks [[buffer(5)]], device ushort* out0 [[buffer(6)]],
    constant Qwen4Nvfp4Experts& p [[buffer(7)]],
    device const uchar* w1 [[buffer(8)]], device const uchar* s1 [[buffer(9)]], device const float* gs1 [[buffer(10)]],
    device ushort* out1 [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    const uint task_idx = group.y;
    if (task_idx >= header[0]) return;
    threadgroup ushort xs[4 * 32 * 65];
    const uint N = uint(p.n), K = uint(p.k), G = K / 64u;
    const bool second = group.z != 0u;
    device const uchar* w = second ? w1 : w0;
    device const uchar* s = second ? s1 : s0;
    device const float* gsb = second ? gs1 : gs0;
    device ushort* out = second ? out1 : out0;
    const uint lane = tid & 31u, sub = lane & 7u;
    const uint col = group.x * 16u + (tid >> 5) * 4u + (lane >> 3);
    const Qwen4GroupTask task = tasks[task_idx];
    const uint cnt = task.count;
    const uint pslot = task.pslot;
    if (pslot == 0xffffffffu) {
        if (p.keep == 0 && sub == 0u) {
            for (uint r = 0u; r < cnt; ++r) out[ulong(task.slot[r]) * ulong(N) + ulong(col)] = 0;
        }
        return;
    }
    const uint rep = uint(p.repeat);
    for (uint r = 0u; r < cnt; ++r) {
        const device ushort* xr = x + ulong(task.slot[r] / rep) * ulong(K);
        threadgroup ushort* xd = xs + r * (32u * 65u);
        for (uint i = tid; i < K; i += 128u) xd[(i >> 6) * 65u + (i & 63u)] = xr[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* wc = (const device uint4*)(w + ulong(pslot) * p.w_stride_bytes + ulong(col) * ulong(K >> 2));
    const device uint* es = (const device uint*)(s + ulong(pslot) * p.s_stride_bytes + ulong(col) * ulong(K >> 4));
    const float gs = p.use_gs_buf ? gsb[pslot] : p.global_scale;
    float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
    const uint first = lane & ~7u;
    for (uint base = 0; base < G; base += 8u) {
        const uint g = base + sub;
        const uint4 cw = wc[g];
        const uint sc = es[g];
        const float sa0 = tf_fast_fp8(uchar(sc)), sa1 = tf_fast_fp8(uchar(sc >> 8));
        const float sb0 = tf_fast_fp8(uchar(sc >> 16)), sb1 = tf_fast_fp8(uchar(sc >> 24));
        const float va0_0 = (1.0772f * sa0) * gs, va0_1 = (3.9342f * sa0) * gs;
        const float vb0_0 = (1.0772f * sb0) * gs, vb0_1 = (3.9342f * sb0) * gs;
        const float va1_0 = (1.0772f * sa1) * gs, va1_1 = (3.9342f * sa1) * gs;
        const float vb1_0 = (1.0772f * sb1) * gs, vb1_1 = (3.9342f * sb1) * gs;
        for (uint r = 0u; r < cnt; ++r) {
            threadgroup const ushort* xg = xs + r * (32u * 65u) + g * 65u;
            float m[32];
            for (uint i = 0; i < 16u; ++i) {
                const uint ca = (cw.x >> (2u * i)) & 3u;
                const uint cb = (cw.z >> (2u * i)) & 3u;
                const float wa = (ca & 2u) ? -((ca & 1u) ? va0_1 : va0_0) : ((ca & 1u) ? va0_1 : va0_0);
                const float wb = (cb & 2u) ? -((cb & 1u) ? vb0_1 : vb0_0) : ((cb & 1u) ? vb0_1 : vb0_0);
                m[i] = fma(tf_wo_bf(xg[32u + i]), wb, fma(tf_wo_bf(xg[i]), wa, 0.0f));
            }
            for (uint i = 0; i < 16u; ++i) {
                const uint ca = (cw.y >> (2u * i)) & 3u;
                const uint cb = (cw.w >> (2u * i)) & 3u;
                const float wa = (ca & 2u) ? -((ca & 1u) ? va1_1 : va1_0) : ((ca & 1u) ? va1_1 : va1_0);
                const float wb = (cb & 2u) ? -((cb & 1u) ? vb1_1 : vb1_0) : ((cb & 1u) ? vb1_1 : vb1_0);
                m[16u + i] = fma(tf_wo_bf(xg[48u + i]), wb, fma(tf_wo_bf(xg[16u + i]), wa, 0.0f));
            }
            for (uint i = 0; i < 16u; ++i) m[i] = m[i] + m[i ^ 16u];
            for (uint i = 0; i < 8u; ++i) m[i] = m[i] + m[i ^ 8u];
            for (uint i = 0; i < 4u; ++i) m[i] = m[i] + m[i ^ 4u];
            for (uint i = 0; i < 2u; ++i) m[i] = m[i] + m[i ^ 2u];
            const float v = m[0] + m[1];
            if (r == 0u) { for (uint j = 0; j < 8u; ++j) total0 += simd_shuffle(v, ushort(first + j)); }
            else if (r == 1u) { for (uint j = 0; j < 8u; ++j) total1 += simd_shuffle(v, ushort(first + j)); }
            else if (r == 2u) { for (uint j = 0; j < 8u; ++j) total2 += simd_shuffle(v, ushort(first + j)); }
            else { for (uint j = 0; j < 8u; ++j) total3 += simd_shuffle(v, ushort(first + j)); }
        }
    }
    if (sub == 0u) {
        out[ulong(task.slot[0]) * ulong(N) + ulong(col)] = tf_wo_round(total0);
        if (cnt > 1u) out[ulong(task.slot[1]) * ulong(N) + ulong(col)] = tf_wo_round(total1);
        if (cnt > 2u) out[ulong(task.slot[2]) * ulong(N) + ulong(col)] = tf_wo_round(total2);
        if (cnt > 3u) out[ulong(task.slot[3]) * ulong(N) + ulong(col)] = tf_wo_round(total3);
    }
}
#endif
