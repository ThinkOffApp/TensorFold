// EXL3 small-M compact-TG decode single-band V3 kernels (1KB/2KB/4KB/8KB TG, coalesced stores, 0-ULP).
#if TF_INK_EXL3_DECODE_SMALL_M

#if defined(TF_INK_K2_FAST) && defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 4u)
#define EXL3_SM_STATIC_FAST 4
#elif defined(TF_INK_K6_FAST) && defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 6u)
#define EXL3_SM_STATIC_FAST 6
#elif defined(TF_INK_K4_FAST) && defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 8u)
#define EXL3_SM_STATIC_FAST 8
#endif

inline half exl3_sm_lutv(device const half* lut, uint cb, uint s) {
  (void)lut; (void)cb;
#ifdef TF_INK_UNITS_CODEBOOK
#if TF_INK_UNITS_CODEBOOK == 2u
  const uint x = s * 0x83DCD12Du;
  const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
  return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
#else
  uint x = s * (TF_INK_UNITS_CODEBOOK == 1u ? 0xCBAC1FEDu : 89226354u);
  if (TF_INK_UNITS_CODEBOOK == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
#endif
#else
  return lut[cb + s];
#endif
}

template <uint MAX_M>
inline void exl3_sm_body(
    device const half* X, device const half* lut,
    const device TfExl3Expert* descriptors,
    device const uint* counts, device const uint* members,
    device const uint* active, device float* sums,
    constant Exl3UnitsArgs& a,
    uint2 tg, uint sg, uint lane, threadgroup float* part) {
  const uint experts_n = a.experts & 0xffffu;
  const uint x_div = a.experts >> 16;
  const uint expert = active[tg.y];
  if (expert >= experts_n) return;
  const uint w0 = 32u * tg.x;
  const uint count = counts[expert];
  if (count == 0u || w0 >= a.n) return;
  const uint K = a.k;
  device const TfExl3Expert* d = descriptors + expert;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint tn0 = w0 / 16u;
  const ulong mbase = ulong(expert) * a.cap;
#if defined(EXL3_SM_STATIC_FAST) && (EXL3_SM_STATIC_FAST == 6) && defined(TF_INK_UNITS_CODEBOOK) && (TF_INK_UNITS_CODEBOOK == 2u)
  if (MAX_M == 1u && count == 1u) {
    // Stream-order 8-SG split-K M=1 matvec for 3-bit mul1 experts (avoids 15/16 zero-padded matmul2d on A20/M5).
    const uint pair = members[mbase];
    const uint col_lo = lane >> 2u;
    const uint r_mid = lane & 3u;
    const uint p0 = lane * 8u;
    const uint start0 = ((p0 + 1u) * 3u + 768u - 16u) % 768u;
    const uint wi0 = start0 >> 5u;
    const uint off0 = start0 & 31u;
    const uint wi1 = (wi0 + 1u == 24u) ? 0u : (wi0 + 1u);
    const uint wi2 = (wi1 + 1u == 24u) ? 0u : (wi1 + 1u);
    const uint sh_c = (32u - off0) & 31u;
    const uint has_off = 0u - uint(off0 != 0u);
    device const half* xp = X + ulong(exl3_x_row(pair, x_div)) * K;
    device const uchar* col0 = d->trellis + ulong(tn0) * ns;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint kb = sg * 16u; kb < K; kb += 128u) {
      device const uchar* base0 = col0 + ulong(kb >> 4u) * ks;
      device const uint* t0 = reinterpret_cast<device const uint*>(base0);
      device const uint* t1 = reinterpret_cast<device const uint*>(base0 + ns);
      const half2 xlo = *reinterpret_cast<device const half2*>(xp + kb + (r_mid << 1u));
      const half2 xhi = *reinterpret_cast<device const half2*>(xp + kb + (r_mid << 1u) + 8u);
      const float x0 = float(xlo.x), x1 = float(xlo.y), x2 = float(xhi.x), x3 = float(xhi.y);
      const uint a0 = t0[wi0], a1 = t0[wi1], a2 = t0[wi2];
      const uint c0 = t1[wi0], c1 = t1[wi1], c2 = t1[wi2];
      const ulong p6 = (ulong((a0 << off0) | ((a1 >> sh_c) & has_off)) << 32u) | ulong((a1 << off0) | ((a2 >> sh_c) & has_off));
      const ulong q6 = (ulong((c0 << off0) | ((c1 >> sh_c) & has_off)) << 32u) | ulong((c1 << off0) | ((c2 >> sh_c) & has_off));
      const ulong p6_2 = (p6 << 12u) | (ulong(a2 << off0) >> 20u);
      const ulong q6_2 = (q6 << 12u) | (ulong(c2 << off0) >> 20u);
      acc0 = fma(x0, float(exl3_sm_lutv(lut, 0u, uint(ushort(p6 >> 48u)))), acc0);
      acc0 = fma(x1, float(exl3_sm_lutv(lut, 0u, uint(ushort(p6 >> 45u)))), acc0);
      acc0 = fma(x2, float(exl3_sm_lutv(lut, 0u, uint(ushort(p6 >> 42u)))), acc0);
      acc0 = fma(x3, float(exl3_sm_lutv(lut, 0u, uint(ushort(p6 >> 39u)))), acc0);
      acc1 = fma(x0, float(exl3_sm_lutv(lut, 0u, uint(ushort(p6_2 >> 48u)))), acc1);
      acc1 = fma(x1, float(exl3_sm_lutv(lut, 0u, uint(ushort(p6_2 >> 45u)))), acc1);
      acc1 = fma(x2, float(exl3_sm_lutv(lut, 0u, uint(ushort(p6_2 >> 42u)))), acc1);
      acc1 = fma(x3, float(exl3_sm_lutv(lut, 0u, uint(ushort(p6_2 >> 39u)))), acc1);
      acc2 = fma(x0, float(exl3_sm_lutv(lut, 0u, uint(ushort(q6 >> 48u)))), acc2);
      acc2 = fma(x1, float(exl3_sm_lutv(lut, 0u, uint(ushort(q6 >> 45u)))), acc2);
      acc2 = fma(x2, float(exl3_sm_lutv(lut, 0u, uint(ushort(q6 >> 42u)))), acc2);
      acc2 = fma(x3, float(exl3_sm_lutv(lut, 0u, uint(ushort(q6 >> 39u)))), acc2);
      acc3 = fma(x0, float(exl3_sm_lutv(lut, 0u, uint(ushort(q6_2 >> 48u)))), acc3);
      acc3 = fma(x1, float(exl3_sm_lutv(lut, 0u, uint(ushort(q6_2 >> 45u)))), acc3);
      acc3 = fma(x2, float(exl3_sm_lutv(lut, 0u, uint(ushort(q6_2 >> 42u)))), acc3);
      acc3 = fma(x3, float(exl3_sm_lutv(lut, 0u, uint(ushort(q6_2 >> 39u)))), acc3);
    }
    acc0 += simd_shuffle_xor(acc0, 1u); acc0 += simd_shuffle_xor(acc0, 2u);
    acc1 += simd_shuffle_xor(acc1, 1u); acc1 += simd_shuffle_xor(acc1, 2u);
    acc2 += simd_shuffle_xor(acc2, 1u); acc2 += simd_shuffle_xor(acc2, 2u);
    acc3 += simd_shuffle_xor(acc3, 1u); acc3 += simd_shuffle_xor(acc3, 2u);
    if (r_mid == 0u) {
      part[sg * 32u + col_lo] = acc0;
      part[sg * 32u + col_lo + 8u] = acc1;
      part[sg * 32u + col_lo + 16u] = acc2;
      part[sg * 32u + col_lo + 24u] = acc3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float s0 = (part[0u * 32u + lane] + part[1u * 32u + lane]) + (part[2u * 32u + lane] + part[3u * 32u + lane]);
      const float s1 = (part[4u * 32u + lane] + part[5u * 32u + lane]) + (part[6u * 32u + lane] + part[7u * 32u + lane]);
      sums[ulong(pair) * a.n + w0 + lane] = s0 + s1;
    }
    return;
  }
#endif
  const uint steps = K / 128u;
#ifdef TF_INK_UNITS_CODEBOOK
  const uint cb = 0u;
#else
  const uint cb = d->codebook * 65536u;
#endif
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint k_sg = sg * steps;
  device const uchar* r0 = d->trellis + ulong(k_sg) * ks + ulong(tn0) * ns;
  device const uchar* r1 = r0 + ns;
#if defined(EXL3_SM_STATIC_FAST) && (EXL3_SM_STATIC_FAST == 4)
  const uint s = (2u * hy + (lane & 1u) + 15u) & 15u;
  const uint s1 = (s + 1u) & 15u;
  const uint sl = (lane & 8u) >> 1;
#elif defined(EXL3_SM_STATIC_FAST) && (EXL3_SM_STATIC_FAST == 6)
  const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
  const uint s1 = s == 23u ? 0u : s + 1u;
  const uint s2 = s1 == 23u ? 0u : s1 + 1u;
  const uint sl = ((lane & 1u) ? 0u : 16u) + ((lane & 8u) ? 6u : 0u);
#elif defined(EXL3_SM_STATIC_FAST) && (EXL3_SM_STATIC_FAST == 8)
  const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s1 = (s + 1u) & 31u;
  const uint s2 = (s + 2u) & 31u;
  const uint sl = lane & 8u;
#else
#ifdef TF_INK_UNITS_HALVES
  const uint h_sm = TF_INK_UNITS_HALVES;
#else
  const uint h_sm = d->halves;
#endif
  uint maps[8];
  exl3_units_maps(h_sm, ushort(lane), &maps[0]);
#endif
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  const bool live0 = hy < count;
  const uint p0 = live0 ? members[mbase + hy] : 0u;
  device const half* x0 = X + ulong(exl3_x_row(p0, x_div)) * K + hx + 16u * k_sg;
  left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);
  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(device const half4*)x0 : half4(half(0.0));
    x0 += 16u;
    device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    r0 += ks;
    r1 += ks;
#if defined(EXL3_SM_STATIC_FAST) && (EXL3_SM_STATIC_FAST == 4)
    const uint a0 = t0[s], a1 = t0[s1];
    const uint c0 = t1[s], c1 = t1[s1];
    const ulong p = ((ulong(a0) << 32) | ulong(a1)) << sl;
    const ulong q = ((ulong(c0) << 32) | ulong(c1)) << sl;
    right[0] = exl3_sm_lutv(lut, cb, uint(ushort(p >> 30u))); right[8]  = exl3_sm_lutv(lut, cb, uint(ushort(q >> 30u)));
    right[1] = exl3_sm_lutv(lut, cb, uint(ushort(p >> 28u))); right[9]  = exl3_sm_lutv(lut, cb, uint(ushort(q >> 28u)));
    right[2] = exl3_sm_lutv(lut, cb, uint(ushort(p >> 14u))); right[10] = exl3_sm_lutv(lut, cb, uint(ushort(q >> 14u)));
    right[3] = exl3_sm_lutv(lut, cb, uint(ushort(p >> 12u))); right[11] = exl3_sm_lutv(lut, cb, uint(ushort(q >> 12u)));
    right[4] = exl3_sm_lutv(lut, cb, uint(ushort(p >> 22u))); right[12] = exl3_sm_lutv(lut, cb, uint(ushort(q >> 22u)));
    right[5] = exl3_sm_lutv(lut, cb, uint(ushort(p >> 20u))); right[13] = exl3_sm_lutv(lut, cb, uint(ushort(q >> 20u)));
    right[6] = exl3_sm_lutv(lut, cb, uint(ushort(p >> 6u)));  right[14] = exl3_sm_lutv(lut, cb, uint(ushort(q >> 6u)));
    right[7] = exl3_sm_lutv(lut, cb, uint(ushort(p >> 4u)));  right[15] = exl3_sm_lutv(lut, cb, uint(ushort(q >> 4u)));
#elif defined(EXL3_SM_STATIC_FAST) && (EXL3_SM_STATIC_FAST == 6)
    const uint a0 = t0[s], a1 = t0[s1];
    const uint c0 = t1[s], c1 = t1[s1];
    const uint a2 = t0[s2], c2 = t1[s2];
    const ulong p6 = (((ulong(a0) << 32) | ulong(a1)) << sl) | ((ulong(a2) << sl) >> 32);
    const ulong q6 = (((ulong(c0) << 32) | ulong(c1)) << sl) | ((ulong(c2) << sl) >> 32);
    right[0] = exl3_sm_lutv(lut, cb, uint(ushort(p6 >> 45u))); right[8]  = exl3_sm_lutv(lut, cb, uint(ushort(q6 >> 45u)));
    right[1] = exl3_sm_lutv(lut, cb, uint(ushort(p6 >> 42u))); right[9]  = exl3_sm_lutv(lut, cb, uint(ushort(q6 >> 42u)));
    right[2] = exl3_sm_lutv(lut, cb, uint(ushort(p6 >> 21u))); right[10] = exl3_sm_lutv(lut, cb, uint(ushort(q6 >> 21u)));
    right[3] = exl3_sm_lutv(lut, cb, uint(ushort(p6 >> 18u))); right[11] = exl3_sm_lutv(lut, cb, uint(ushort(q6 >> 18u)));
    right[4] = exl3_sm_lutv(lut, cb, uint(ushort(p6 >> 33u))); right[12] = exl3_sm_lutv(lut, cb, uint(ushort(q6 >> 33u)));
    right[5] = exl3_sm_lutv(lut, cb, uint(ushort(p6 >> 30u))); right[13] = exl3_sm_lutv(lut, cb, uint(ushort(q6 >> 30u)));
    right[6] = exl3_sm_lutv(lut, cb, uint(ushort(p6 >> 9u)));  right[14] = exl3_sm_lutv(lut, cb, uint(ushort(q6 >> 9u)));
    right[7] = exl3_sm_lutv(lut, cb, uint(ushort(p6 >> 6u)));  right[15] = exl3_sm_lutv(lut, cb, uint(ushort(q6 >> 6u)));
#elif defined(EXL3_SM_STATIC_FAST) && (EXL3_SM_STATIC_FAST == 8)
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
    const ulong p_0 = ((ulong(a0) << 32) | ulong(a1)) << sl;
    const ulong p_1 = ((ulong(a1) << 32) | ulong(a2)) << sl;
    const ulong q_0 = ((ulong(c0) << 32) | ulong(c1)) << sl;
    const ulong q_1 = ((ulong(c1) << 32) | ulong(c2)) << sl;
    right[0] = exl3_sm_lutv(lut, cb, uint(ushort(p_0 >> 28u))); right[8]  = exl3_sm_lutv(lut, cb, uint(ushort(q_0 >> 28u)));
    right[1] = exl3_sm_lutv(lut, cb, uint(ushort(p_0 >> 24u))); right[9]  = exl3_sm_lutv(lut, cb, uint(ushort(q_0 >> 24u)));
    right[2] = exl3_sm_lutv(lut, cb, uint(ushort(p_1 >> 28u))); right[10] = exl3_sm_lutv(lut, cb, uint(ushort(q_1 >> 28u)));
    right[3] = exl3_sm_lutv(lut, cb, uint(ushort(p_1 >> 24u))); right[11] = exl3_sm_lutv(lut, cb, uint(ushort(q_1 >> 24u)));
    right[4] = exl3_sm_lutv(lut, cb, uint(ushort(p_0 >> 12u))); right[12] = exl3_sm_lutv(lut, cb, uint(ushort(q_0 >> 12u)));
    right[5] = exl3_sm_lutv(lut, cb, uint(ushort(p_0 >> 8u)));  right[13] = exl3_sm_lutv(lut, cb, uint(ushort(q_0 >> 8u)));
    right[6] = exl3_sm_lutv(lut, cb, uint(ushort(p_1 >> 12u))); right[14] = exl3_sm_lutv(lut, cb, uint(ushort(q_1 >> 12u)));
    right[7] = exl3_sm_lutv(lut, cb, uint(ushort(p_1 >> 8u)));  right[15] = exl3_sm_lutv(lut, cb, uint(ushort(q_1 >> 8u)));
#else
    tfp::frag<half> b0, b1;
#if TF_INK_K2_FAST
    if (h_sm == 4u) exl3_units_decode4_fast(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
#if TF_INK_K6_FAST
    if (h_sm == 6u) exl3_units_decode6_fast(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
#if TF_INK_K3_FAST
    if (h_sm == 6u) exl3_units_decode6(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
#if TF_INK_K4_FAST
    if (h_sm == 8u) exl3_units_decode8_fast(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
    if (h_sm == 4u) exl3_units_decode4(cb, lut, t0, t1, &maps[0], b0, b1);
    else exl3_units_decode(cb, lut, t0, t1, &maps[0], b0, b1);
    TF_UNROLL
    for (short e = 0; e < 8; ++e) { right[e] = b0[e]; right[8 + e] = b1[e]; }
#endif
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
  }
  if (live0) {
    const uint base = (sg * MAX_M + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[e];
      part[base + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < count) {
    const uint pair = members[mbase + sg];
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_M + sg) * 32u + lane];
    sums[ulong(pair) * a.n + w0 + lane] = v;
  }
}

#define EXL3_SM_KERNEL(NAME, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]], \
    const device TfExl3Expert* descriptors [[buffer(2)]], \
    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]], \
    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]], \
    constant Exl3UnitsArgs& a [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float part[NP]; \
  exl3_sm_body<MAX_M>(X, lut, descriptors, counts, members, active, sums, a, tg, sg, lane, part); \
}

EXL3_SM_KERNEL(tf_exl3_units_v3_m1_1kb, 1u, 256)
EXL3_SM_KERNEL(tf_exl3_units_v3_m2_2kb, 2u, 512)
EXL3_SM_KERNEL(tf_exl3_units_v3_m4_4kb, 4u, 1024)
EXL3_SM_KERNEL(tf_exl3_units_v3_m8_8kb, 8u, 2048)

#if defined(EXL3_SM_STATIC_FAST) && (EXL3_SM_STATIC_FAST == 6) && defined(TF_INK_UNITS_CODEBOOK) && (TF_INK_UNITS_CODEBOOK == 2u)
struct Exl3RoutedM1Args {
  uint k, n, experts, x_div;
};

inline float exl3_mul1_bsum(uint s) {
  const uint x = s * 0x83DCD12Du;
  const uint t = (x & 0x00ff00ffu) + ((x >> 8u) & 0x00ff00ffu);
  return float((t & 0xffffu) + (t >> 16u));
}

// Direct-dispatched 128-thread (4-SG) split-K M=1 matvec for 3-bit mul1 routed experts.
// 1 tile (16 cols) per TG, 2 accumulators per lane -> half the register pressure and higher occupancy on 6-core A20 Pro;
// reads ids[tg.y] directly so rows==1 skips group_compact_w7 and supports 0xffffffffu HIT/MISS sentinels.
// Factors mul1 affine scale S and bias B2 out of the inner K-loop: sum(x*(h*S+B2)) = S*sum(x*h) + B2*sum(x).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_routed_m1_k3(
    device const half* X [[buffer(0)]],
    const device TfExl3Expert* descriptors [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant Exl3RoutedM1Args& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pair = tg.y;
  const uint expert = ids[pair];
  if (expert >= a.experts) return;
  const uint w0 = tg.x * 16u;
  if (w0 >= a.n) return;
  const uint K = a.k;
  device const TfExl3Expert* d = descriptors + expert;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint col_lo = lane >> 2u;
  const uint r_mid = lane & 3u;
  const uint p0 = lane * 8u;
  const uint start0 = ((p0 + 1u) * 3u + 768u - 16u) % 768u;
  const uint wi0 = start0 >> 5u;
  const uint off0 = start0 & 31u;
  const uint wi1 = (wi0 + 1u == 24u) ? 0u : (wi0 + 1u);
  const uint wi2 = (wi1 + 1u == 24u) ? 0u : (wi1 + 1u);
  const uint sh_c = (32u - off0) & 31u;
  const uint has_off = 0u - uint(off0 != 0u);
  device const half* xp = X + ulong(exl3_x_row(pair, a.x_div)) * K;
  device const uchar* col0 = d->trellis + ulong(tg.x) * ns;
  float acc0 = 0.0f, acc1 = 0.0f, xsum = 0.0f;
  for (uint kb = sg * 16u; kb < K; kb += 64u) {
    device const uint* t0 = reinterpret_cast<device const uint*>(col0 + ulong(kb >> 4u) * ks);
    const half2 xlo = *reinterpret_cast<device const half2*>(xp + kb + (r_mid << 1u));
    const half2 xhi = *reinterpret_cast<device const half2*>(xp + kb + (r_mid << 1u) + 8u);
    const float x0 = float(xlo.x), x1 = float(xlo.y), x2 = float(xhi.x), x3 = float(xhi.y);
    xsum += (x0 + x1) + (x2 + x3);
    const uint a0 = t0[wi0], a1 = t0[wi1], a2 = t0[wi2];
    const ulong p6 = (ulong((a0 << off0) | ((a1 >> sh_c) & has_off)) << 32u) | ulong((a1 << off0) | ((a2 >> sh_c) & has_off));
    const ulong p6_2 = (p6 << 12u) | (ulong(a2 << off0) >> 20u);
    acc0 = fma(x0, exl3_mul1_bsum(uint(ushort(p6 >> 48u))), acc0);
    acc0 = fma(x1, exl3_mul1_bsum(uint(ushort(p6 >> 45u))), acc0);
    acc0 = fma(x2, exl3_mul1_bsum(uint(ushort(p6 >> 42u))), acc0);
    acc0 = fma(x3, exl3_mul1_bsum(uint(ushort(p6 >> 39u))), acc0);
    acc1 = fma(x0, exl3_mul1_bsum(uint(ushort(p6_2 >> 48u))), acc1);
    acc1 = fma(x1, exl3_mul1_bsum(uint(ushort(p6_2 >> 45u))), acc1);
    acc1 = fma(x2, exl3_mul1_bsum(uint(ushort(p6_2 >> 42u))), acc1);
    acc1 = fma(x3, exl3_mul1_bsum(uint(ushort(p6_2 >> 39u))), acc1);
  }
  const float S = float(as_type<half>(ushort(0x1EEEu)));
  const float B2 = fma(1024.0f, S, float(as_type<half>(ushort(0xC931u))));
  acc0 = fma(acc0, S, xsum * B2);
  acc1 = fma(acc1, S, xsum * B2);
  acc0 += simd_shuffle_xor(acc0, 1u); acc0 += simd_shuffle_xor(acc0, 2u);
  acc1 += simd_shuffle_xor(acc1, 1u); acc1 += simd_shuffle_xor(acc1, 2u);
  threadgroup float part[64];
  if (r_mid == 0u) {
    part[sg * 16u + col_lo] = acc0;
    part[sg * 16u + col_lo + 8u] = acc1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 16u) {
    sums[ulong(pair) * a.n + w0 + lane] = (part[lane] + part[16u + lane]) + (part[32u + lane] + part[48u + lane]);
  }
}
#endif

#undef EXL3_SM_KERNEL
#undef EXL3_SM_STATIC_FAST
#endif
