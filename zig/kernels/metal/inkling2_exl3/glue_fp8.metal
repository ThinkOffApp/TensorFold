// Block-FP8 e4m3 (128x128 or 1x128) embedding lookup and RMSNorm for Inkling 2 Mini.

inline float ink_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  const float s = (code & 0x80u) ? -v : v;
  return (code & 0x7Fu) == 0x7Fu ? NAN : s;
}

inline float ink_fp8_scale(const device uchar* scale_bytes, size_t idx, uint scale_dtype) {
  if (scale_dtype == 0u) return ((const device float*)scale_bytes)[idx];
  if (scale_dtype == 1u) return float(((const device bfloat*)scale_bytes)[idx]);
  return float(((const device half*)scale_bytes)[idx]);
}

struct InkEmbedFp8Args { uint rows, scale_stride, scale_dtype, scale_row_div; };

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_embed_norm_fp8(
    const device uint* ids [[buffer(0)]], const device uchar* table [[buffer(1)]],
    const device uchar* scale_inv [[buffer(2)]], const device bfloat* weight [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant InkEmbedFp8Args& a [[buffer(5)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint tok = ids[row];
  const device uchar* x = table + size_t(tok) * 2304u;
  const size_t srow = size_t(tok / a.scale_row_div) * a.scale_stride;
  float vals[9];
  float part = 0.0f;
  for (uint j = 0u; j < 9u; ++j) {
    const uint d = t + j * 256u;
    const float v = ink_e4m3(x[d]) * ink_fp8_scale(scale_inv, srow + d / 128u, a.scale_dtype);
    vals[j] = v;
    part += v * v;
  }
  threadgroup float red[8], inverse;
  const float reduced = simd_sum(part);
  if (lane == 0) red[t / 32] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float total = 0.0f;
    for (uint j = 0; j < 8; ++j) total += red[j];
    inverse = precise::rsqrt(precise::divide(total, 2304.0f) + INKLING_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0u; j < 9u; ++j) {
    const uint d = t + j * 256u;
    out[size_t(row) * 2304u + d] = bfloat(float(weight[d]) * (vals[j] * inverse));
  }
}

inline float ink_e2m1(uint code) {
  const uint m = code & 7u;
  const float mag = m == 0u ? 0.0f : m == 1u ? 0.5f : m == 2u ? 1.0f : m == 3u ? 1.5f :
                    m == 4u ? 2.0f : m == 5u ? 3.0f : m == 6u ? 4.0f : 6.0f;
  return (code & 8u) ? -mag : mag;
}

inline float ink_exl3_val(ushort s, uint cb) {
  const uint su = uint(s);
  if (cb == 2u) {
    const uint x = su * 0x83DCD12Du;
    const uint h = 1024u + (x & 255u) + ((x >> 8u) & 255u) + ((x >> 16u) & 255u) + ((x >> 24u) & 255u);
    return float(half(fma(float(h), float(as_type<half>(ushort(0x1EEEu))), float(as_type<half>(ushort(0xC931u))))));
  }
  const uint x = (cb == 1u) ? (su * 0xCBAC1FEDu) : (su * 89226354u + 64248484u);
  const uint m = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return float(half(float(as_type<half>(ushort(m & 0xFFFFu))) + float(as_type<half>(ushort(m >> 16u)))));
}

inline ushort ink_exl3_state(const device ushort* tile, uint p, uint halves) {
  const uint ring = 128u * halves;
  const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1u;
  const uint start = (end + ring - 16u) % ring;
  const uint wi = start >> 5u, off = start & 31u;
  const uint next = (wi + 1u == 4u * halves) ? 0u : (wi + 1u);
  const uint w0 = uint(tile[2u * wi]) | (uint(tile[2u * wi + 1u]) << 16u);
  const uint w1 = uint(tile[2u * next]) | (uint(tile[2u * next + 1u]) << 16u);
  const uint sh = off == 0u ? (w0 >> 16u) : (off <= 16u ? ((w0 << off) >> 16u) : (((w0 << off) | (w1 >> (32u - off))) >> 16u));
  return ushort(sh & 0xFFFFu);
}

inline void ink_exl3_hadamard128(thread float v[4], uint lane) {
  for (uint j = 0u; j < 4u; ++j) {
    for (ushort s = 1u; s <= 16u; s <<= 1u) {
      const float o = simd_shuffle_xor(v[j], s);
      v[j] = (lane & s) ? (o - v[j]) : (v[j] + o);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
}

struct InkEmbedQuantArgs { uint rows, mode, halves, codebook; float global; uint pad0, pad1, pad2; };

// ModelOpt NVFP4 (mode=0), row-local EXL3 (mode=1), or ExLlamaV3 ring-trellis (mode=2) embedding lookup and RMSNorm.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_embed_norm_quant(
    const device uint* ids [[buffer(0)]], const device uchar* table [[buffer(1)]],
    const device uchar* aux0 [[buffer(2)]], const device uchar* aux1 [[buffer(3)]],
    const device bfloat* weight [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant InkEmbedQuantArgs& a [[buffer(6)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint tok = ids[row];
  const uint sg = t >> 5u;
  float vals[12];
  float part = 0.0f;
  threadgroup uint s_sym[256];
  threadgroup float s_h[256];
  if (a.mode == 0u) {
    const device uchar* codes = table + size_t(tok) * 1152u;
    const device uchar* scales = aux0 + size_t(tok) * 144u;
    for (uint j = 0u; j < 9u; ++j) {
      const uint d = t + j * 256u;
      const uint byte = codes[d >> 1u];
      const uint nib = (d & 1u) ? (byte >> 4u) : (byte & 0xFu);
      const float v = (ink_e2m1(nib) * ink_e4m3(scales[d >> 4u])) * a.global;
      vals[j] = v;
      part += v * v;
    }
  } else if (a.mode == 2u) {
    // ExLlamaV3 ring-trellis embedding (embed.signs [9, 256] + embed.trellis [vocab, 9 * (1 + 16*K)]).
    const uint K = a.halves;
    const uint words = 16u * K;
    const uint gwords = 1u + words;
    const device ushort* row_ptr = (const device ushort*)table + size_t(tok) * (9u * gwords);
    const device half* signs = (const device half*)aux0;
    const uint mask = (1u << K) - 1u;
    const uint steps = (15u + K) / K;
    for (uint g = 0u; g < 9u; ++g) {
      const device ushort* grp = row_ptr + g * gwords;
      const float scale = float(as_type<half>(grp[0]));
      const device ushort* stream = grp + 1u;
      const uint bit = t * K;
      const uint wi = bit >> 4u;
      const uint w0 = uint(stream[wi]);
      const uint w1 = uint(stream[(wi + 1u == words) ? 0u : (wi + 1u)]);
      s_sym[t] = ((w0 | (w1 << 16u)) >> (bit & 15u)) & mask;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint st = 0u;
      for (uint j = 0u; j < steps; ++j) {
        st |= s_sym[(t - j) & 255u] << (j * K);
      }
      s_h[t] = ink_exl3_val(ushort(st & 0xFFFFu), a.codebook) * scale;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint h = 1u; h < 256u; h <<= 1u) {
        const float va = s_h[t];
        const float vb = s_h[t ^ h];
        const float res = ((t & h) == 0u) ? (va + vb) : (vb - va);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_h[t] = res;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const float val = (s_h[t] * 0.0625f) * float(signs[g * 256u + t]);
      vals[g] = val;
      part += val * val;
    }
  } else {
    const device ushort* trellis = (const device ushort*)table;
    const device half* svh = (const device half*)aux0;
    const device half* suh = (const device half*)aux1;
    const uint tr = tok >> 4u, r = tok & 15u, tw = a.halves * 8u;
    const float su_tok = float(suh[tok]);
    for (uint bi = 0u; bi < 3u; ++bi) {
      const uint b = sg + bi * 8u;
      if (b >= 18u) break;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint d = b * 128u + lane + j * 32u;
        const uint tc = d >> 4u, c = d & 15u;
        const uint l = ((c & 7u) << 2u) | ((r >> 1u) & 3u);
        const uint e = ((c >> 3u) << 2u) | ((r >> 3u) << 1u) | (r & 1u);
        const device ushort* tile = trellis + (size_t(tr) * 144u + tc) * tw;
        v[j] = ink_exl3_val(ink_exl3_state(tile, (l << 3u) | e, a.halves), a.codebook);
      }
      ink_exl3_hadamard128(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint d = b * 128u + lane + j * 32u;
        const float val = (v[j] * 0.08838834764831845f) * float(svh[d]) * su_tok;
        vals[bi * 4u + j] = val;
        part += val * val;
      }
    }
  }
  threadgroup float red[8], inverse;
  const float reduced = simd_sum(part);
  if (lane == 0u) red[sg] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float total = 0.0f;
    for (uint j = 0u; j < 8u; ++j) total += red[j];
    inverse = precise::rsqrt(precise::divide(total, 2304.0f) + INKLING_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.mode == 0u || a.mode == 2u) {
    for (uint j = 0u; j < 9u; ++j) {
      const uint d = t + j * 256u;
      out[size_t(row) * 2304u + d] = bfloat(float(weight[d]) * (vals[j] * inverse));
    }
  } else {
    for (uint bi = 0u; bi < 3u; ++bi) {
      const uint b = sg + bi * 8u;
      if (b >= 18u) break;
      for (uint j = 0u; j < 4u; ++j) {
        const uint d = b * 128u + lane + j * 32u;
        out[size_t(row) * 2304u + d] = bfloat(float(weight[d]) * (vals[bi * 4u + j] * inverse));
      }
    }
  }
}

// Softcap30 and 1024-column argmax partials over BF16 unembed outputs.
struct InkLogitFinishArgs { uint rows, vocab, raw_stride, flags, part_stride; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_logits_finish(
    const device bfloat* raw [[buffer(0)]], device float* out [[buffer(1)]],
    device float* part_vals [[buffer(2)]], device uint* part_ids [[buffer(3)]],
    constant InkLogitFinishArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_vals[8];
  threadgroup uint sg_ids[8];
  const uint row = tg.y;
  if (row >= a.rows) return;
  const uint v0 = tg.x * 1024u + t * 4u;
  const device bfloat* src = raw + size_t(row) * a.raw_stride;
  device float* dst = out + size_t(row) * a.vocab;
  float bv = 0.0f;
  uint bid = 0xffffffffu;
  if (v0 + 4u <= a.vocab) {
    const bfloat4 rv = *(const device bfloat4*)(src + v0);
    const float4 y = float4(ink_cap(float(rv.x), 30.0f), ink_cap(float(rv.y), 30.0f),
                            ink_cap(float(rv.z), 30.0f), ink_cap(float(rv.w), 30.0f));
    if ((a.flags & 1u) != 0u) {
      dst[v0] = y.x; dst[v0 + 1u] = y.y; dst[v0 + 2u] = y.z; dst[v0 + 3u] = y.w;
    }
    if ((a.flags & 2u) != 0u) {
      bv = y.x; bid = v0;
      if (ink_argmax_better(y.y, v0 + 1u, bv, bid)) { bv = y.y; bid = v0 + 1u; }
      if (ink_argmax_better(y.z, v0 + 2u, bv, bid)) { bv = y.z; bid = v0 + 2u; }
      if (ink_argmax_better(y.w, v0 + 3u, bv, bid)) { bv = y.w; bid = v0 + 3u; }
    }
  } else {
    for (uint j = 0u; j < 4u && v0 + j < a.vocab; ++j) {
      const float y = ink_cap(float(src[v0 + j]), 30.0f);
      if ((a.flags & 1u) != 0u) dst[v0 + j] = y;
      if ((a.flags & 2u) != 0u && ink_argmax_better(y, v0 + j, bv, bid)) { bv = y; bid = v0 + j; }
    }
  }
  if ((a.flags & 2u) == 0u) return;
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(bv, d);
    const uint oid = simd_shuffle_xor(bid, d);
    if (ink_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_vals[sg] = bv; sg_ids[sg] = bid; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float fv = (lane < 8u) ? sg_vals[lane] : 0.0f;
    uint fid = (lane < 8u) ? sg_ids[lane] : 0xffffffffu;
    for (ushort d = 4u; d > 0u; d >>= 1u) {
      const float ov = simd_shuffle_xor(fv, d);
      const uint oid = simd_shuffle_xor(fid, d);
      if (ink_argmax_better(ov, oid, fv, fid)) { fv = ov; fid = oid; }
    }
    if (lane == 0u) {
      const size_t idx = size_t(row) * a.part_stride + tg.x;
      part_vals[idx] = fv;
      part_ids[idx] = fid;
    }
  }
}

// Fast stream-order 4-simdgroup split-K decode matvec for dense EXL3 projections (rows == 1, 16 cols/TG, 4B-aligned tiles).
// Each lane decodes its 8 contiguous bitstream positions (2-4 coalesced u32 loads/tile instead of 32 scattered loads, 0 simd_shuffle in inner loop).
struct InkExl3DenseRowArgs {
  uint k, n, halves, codebook;
  ulong tile_k_stride, tile_n_stride;
};

inline float ink_exl3_mul1(ushort s) {
  const uint x = uint(s) * 0x83DCD12Du;
  const uint h = 1024u + (x & 255u) + ((x >> 8u) & 255u) + ((x >> 16u) & 255u) + (x >> 24u);
  return float(half(fma(float(h), float(as_type<half>(ushort(0x1EEEu))), float(as_type<half>(ushort(0xC931u))))));
}

inline float ink_exl3_mul1_bsum(ushort s) {
  const uint x = uint(s) * 0x83DCD12Du;
  const uint t = (x & 0x00ff00ffu) + ((x >> 8u) & 0x00ff00ffu);
  return float((t & 0xffffu) + (t >> 16u));
}

template <uint K>
inline void ink_exl3_dense_loop_mul1(
    const device half* x, const device uchar* column,
    uint k_dim, ulong ks, uint r_mid,
    uint wi0, uint wi1, uint wi2, uint off0, uint sg,
    thread float& acc0, thread float& acc1) {
  const uint sh_c = (32u - off0) & 31u;
  const uint has_off = 0u - uint(off0 != 0u);
  float xsum = 0.0f;
  for (uint kb = sg * 16u; kb < k_dim; kb += 64u) {
    const device uint* tile = reinterpret_cast<const device uint*>(column + ulong(kb >> 4u) * ks);
    const half2 xlo = *reinterpret_cast<const device half2*>(x + kb + (r_mid << 1u));
    const half2 xhi = *reinterpret_cast<const device half2*>(x + kb + (r_mid << 1u) + 8u);
    const float x0 = float(xlo.x), x1 = float(xlo.y), x2 = float(xhi.x), x3 = float(xhi.y);
    xsum += (x0 + x1) + (x2 + x3);
    const uint w0 = tile[wi0];
    const uint w1 = tile[wi1];
    const uint w2 = tile[wi2];
    const uint c1 = (w1 >> sh_c) & has_off;
    const uint c2 = (w2 >> sh_c) & has_off;
    const ulong hi64 = (ulong((w0 << off0) | c1) << 32u) | ulong((w1 << off0) | c2);
    const uint lo32 = w2 << off0;
    acc0 = fma(x0, ink_exl3_mul1_bsum(ushort(hi64 >> 48u)), acc0);
    acc0 = fma(x1, ink_exl3_mul1_bsum(ushort(hi64 >> (48u - K))), acc0);
    acc0 = fma(x2, ink_exl3_mul1_bsum(ushort(hi64 >> (48u - 2u * K))), acc0);
    acc0 = fma(x3, ink_exl3_mul1_bsum(ushort(hi64 >> (48u - 3u * K))), acc0);
    const ulong hi64_2 = (hi64 << (4u * K)) | (ulong(lo32) >> (32u - 4u * K));
    acc1 = fma(x0, ink_exl3_mul1_bsum(ushort(hi64_2 >> 48u)), acc1);
    acc1 = fma(x1, ink_exl3_mul1_bsum(ushort(hi64_2 >> (48u - K))), acc1);
    acc1 = fma(x2, ink_exl3_mul1_bsum(ushort(hi64_2 >> (48u - 2u * K))), acc1);
    acc1 = fma(x3, ink_exl3_mul1_bsum(ushort(hi64_2 >> (48u - 3u * K))), acc1);
  }
  const float S = float(as_type<half>(ushort(0x1EEEu)));
  const float B2 = fma(1024.0f, S, float(as_type<half>(ushort(0xC931u))));
  acc0 = fma(acc0, S, xsum * B2);
  acc1 = fma(acc1, S, xsum * B2);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_inkling2_exl3_dense_row(
    const device half* x [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant InkExl3DenseRowArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint col_lo = lane >> 2u;   // 0..7
  const uint r_mid = lane & 3u;     // 0..3 -> rows {2*r_mid, 2*r_mid+1, 2*r_mid+8, 2*r_mid+9}
  const uint nb = tg.x * 16u;
  const uint halves = a.halves;
  const uint ring = 128u * halves;
  const uint nwords = 4u * halves;
  const uint p0 = lane * 8u;
  const uint end0 = ((p0 + 1u) * halves - ((halves & 1u) ? ((p0 + 1u) & 1u) : 0u)) >> 1u;
  const uint start0 = (end0 + ring - 16u) % ring;
  const uint wi0 = start0 >> 5u;
  const uint off0 = start0 & 31u;
  const uint wi1 = (wi0 + 1u == nwords) ? 0u : (wi0 + 1u);
  const uint wi2 = (wi1 + 1u == nwords) ? 0u : (wi1 + 1u);

  const device uchar* column = trellis + ulong(tg.x) * a.tile_n_stride;
  float acc0 = 0.0f;
  float acc1 = 0.0f;

  if (a.codebook == 2u && halves == 14u) {
    ink_exl3_dense_loop_mul1<7u>(x, column, a.k, a.tile_k_stride, r_mid, wi0, wi1, wi2, off0, sg, acc0, acc1);
  } else if (a.codebook == 2u && halves == 10u) {
    ink_exl3_dense_loop_mul1<5u>(x, column, a.k, a.tile_k_stride, r_mid, wi0, wi1, wi2, off0, sg, acc0, acc1);
  } else {
    for (uint kb = sg * 16u; kb < a.k; kb += 64u) {
      const device uint* tile = reinterpret_cast<const device uint*>(column + ulong(kb >> 4u) * a.tile_k_stride);
      const half2 xlo = *reinterpret_cast<const device half2*>(x + kb + (r_mid << 1u));
      const half2 xhi = *reinterpret_cast<const device half2*>(x + kb + (r_mid << 1u) + 8u);
      const float xs[4] = { float(xlo.x), float(xlo.y), float(xhi.x), float(xhi.y) };
      #pragma unroll
      for (uint e = 0u; e < 8u; ++e) {
        const uint p = p0 + e;
        const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1u;
        const uint start = (end + ring - 16u) % ring;
        const uint wi = start >> 5u;
        const uint sh = start & 31u;
        const uint wn = (wi + 1u == nwords) ? 0u : (wi + 1u);
        const uint lo = tile[wi];
        const uint hi = tile[wn];
        const uint carry = (hi >> ((32u - sh) & 31u)) & (0u - uint(sh != 0u));
        const ushort st = ushort(((lo << sh) | carry) >> 16u);
        const float w = ink_exl3_val(st, a.codebook);
        if (e < 4u) acc0 = fma(xs[e], w, acc0);
        else acc1 = fma(xs[e - 4u], w, acc1);
      }
    }
  }

  // Reduce the 4 r_mid lanes (0..3) per col_lo within each simdgroup.
  acc0 += simd_shuffle_xor(acc0, 1u);
  acc0 += simd_shuffle_xor(acc0, 2u);
  acc1 += simd_shuffle_xor(acc1, 1u);
  acc1 += simd_shuffle_xor(acc1, 2u);

  threadgroup float tg_acc[4][16];
  if (r_mid == 0u) {
    tg_acc[sg][col_lo] = acc0;
    tg_acc[sg][col_lo + 8u] = acc1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 16u) {
    sums[nb + lane] = (tg_acc[0][lane] + tg_acc[1][lane]) + (tg_acc[2][lane] + tg_acc[3][lane]);
  }
}

// Fast simdgroup_matrix (32x32 tile, 4 SGs) prefill matmul for dense EXL3 projections (rows > 1, 4B-aligned tiles).
// Replaces scalar Kahan tf_exl3_matmul_prefill with hardware FP16->FP32 matrix multiply-accumulate.
struct InkExl3DensePrefillArgs {
  uint k, n, rows, halves, codebook, _pad;
  ulong tile_k_stride, tile_n_stride;
};

inline half ink_exl3_mul1_h(ushort s) {
  const uint x = uint(s) * 0x83DCD12Du;
  const uint t = (x & 0x00ff00ffu) + ((x >> 8u) & 0x00ff00ffu);
  const float S = float(as_type<half>(ushort(0x1EEEu)));
  const float B2 = fma(1024.0f, S, float(as_type<half>(ushort(0xC931u))));
  return half(fma(float((t & 0xffffu) + (t >> 16u)), S, B2));
}

template <uint K>
inline void ink_exl3_decode_tile_mul1(
    const device uint* tile, uint wi0, uint wi1, uint wi2, uint off0,
    uint r0, uint c0, threadgroup half* sw) {
  const uint sh_c = (32u - off0) & 31u;
  const uint has_off = 0u - uint(off0 != 0u);
  const uint w0 = tile[wi0];
  const uint w1 = tile[wi1];
  const uint w2 = tile[wi2];
  const uint c1 = (w1 >> sh_c) & has_off;
  const uint c2 = (w2 >> sh_c) & has_off;
  const ulong hi64 = (ulong((w0 << off0) | c1) << 32u) | ulong((w1 << off0) | c2);
  const uint lo32 = w2 << off0;
  sw[(r0 + 0u) * 32u + c0] = ink_exl3_mul1_h(ushort(hi64 >> 48u));
  sw[(r0 + 1u) * 32u + c0] = ink_exl3_mul1_h(ushort(hi64 >> (48u - K)));
  sw[(r0 + 8u) * 32u + c0] = ink_exl3_mul1_h(ushort(hi64 >> (48u - 2u * K)));
  sw[(r0 + 9u) * 32u + c0] = ink_exl3_mul1_h(ushort(hi64 >> (48u - 3u * K)));
  const ulong hi64_2 = (hi64 << (4u * K)) | (ulong(lo32) >> (32u - 4u * K));
  sw[(r0 + 0u) * 32u + c0 + 8u] = ink_exl3_mul1_h(ushort(hi64_2 >> 48u));
  sw[(r0 + 1u) * 32u + c0 + 8u] = ink_exl3_mul1_h(ushort(hi64_2 >> (48u - K)));
  sw[(r0 + 8u) * 32u + c0 + 8u] = ink_exl3_mul1_h(ushort(hi64_2 >> (48u - 2u * K)));
  sw[(r0 + 9u) * 32u + c0 + 8u] = ink_exl3_mul1_h(ushort(hi64_2 >> (48u - 3u * K)));
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_inkling2_exl3_dense_prefill(
    const device half* x [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant InkExl3DensePrefillArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint rb = tg.y * 32u;
  const uint nb = tg.x * 32u;
  if (rb >= a.rows || nb >= a.n) return;

  threadgroup half sx[32 * 16];
  threadgroup half sw[16 * 32];
  threadgroup float sout[32 * 32];

  const uint col_lo = lane >> 2u;
  const uint r_mid = lane & 3u;
  const uint r0 = r_mid << 1u;
  const uint halves = a.halves;
  const uint ring = 128u * halves;
  const uint nwords = 4u * halves;
  const uint p0 = lane * 8u;
  const uint end0 = ((p0 + 1u) * halves - ((halves & 1u) ? ((p0 + 1u) & 1u) : 0u)) >> 1u;
  const uint start0 = (end0 + ring - 16u) % ring;
  const uint wi0 = start0 >> 5u;
  const uint off0 = start0 & 31u;
  const uint wi1 = (wi0 + 1u == nwords) ? 0u : (wi0 + 1u);
  const uint wi2 = (wi1 + 1u == nwords) ? 0u : (wi1 + 1u);

  const device uchar* col_base = trellis + ulong(tg.x * 2u + sg) * a.tile_n_stride;
  const uint t = sg * 32u + lane;
  const uint xr = t >> 2u;
  const uint xc = (t & 3u) << 2u;
  const uint sg_r = (sg >> 1u) * 16u;
  const uint sg_c = (sg & 1u) * 16u;

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0u; kb < a.k; kb += 16u) {
    *(threadgroup half4*)(sx + xr * 16u + xc) =
        (rb + xr < a.rows) ? *(const device half4*)(x + ulong(rb + xr) * a.k + kb + xc) : half4(0.0h);
    if (sg < 2u) {
      const device uint* tile = reinterpret_cast<const device uint*>(col_base + ulong(kb >> 4u) * a.tile_k_stride);
      const uint c0 = sg * 16u + col_lo;
      if (a.codebook == 2u && halves == 14u) {
        ink_exl3_decode_tile_mul1<7u>(tile, wi0, wi1, wi2, off0, r0, c0, sw);
      } else if (a.codebook == 2u && halves == 10u) {
        ink_exl3_decode_tile_mul1<5u>(tile, wi0, wi1, wi2, off0, r0, c0, sw);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 a0, a1, b0, b1;
    simdgroup_load(a0, sx + (sg_r + 0u) * 16u + 0u, 16);
    simdgroup_load(a1, sx + (sg_r + 8u) * 16u + 0u, 16);
    simdgroup_load(b0, sw + 0u * 32u + sg_c + 0u, 32);
    simdgroup_load(b1, sw + 0u * 32u + sg_c + 8u, 32);
    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);

    simdgroup_load(a0, sx + (sg_r + 0u) * 16u + 8u, 16);
    simdgroup_load(a1, sx + (sg_r + 8u) * 16u + 8u, 16);
    simdgroup_load(b0, sw + 8u * 32u + sg_c + 0u, 32);
    simdgroup_load(b1, sw + 8u * 32u + sg_c + 8u, 32);
    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (rb + 32u <= a.rows) {
    simdgroup_store(acc00, sums + ulong(rb + sg_r + 0u) * a.n + nb + sg_c + 0u, a.n);
    simdgroup_store(acc01, sums + ulong(rb + sg_r + 0u) * a.n + nb + sg_c + 8u, a.n);
    simdgroup_store(acc10, sums + ulong(rb + sg_r + 8u) * a.n + nb + sg_c + 0u, a.n);
    simdgroup_store(acc11, sums + ulong(rb + sg_r + 8u) * a.n + nb + sg_c + 8u, a.n);
  } else {
    simdgroup_store(acc00, sout + (sg_r + 0u) * 32u + sg_c + 0u, 32);
    simdgroup_store(acc01, sout + (sg_r + 0u) * 32u + sg_c + 8u, 32);
    simdgroup_store(acc10, sout + (sg_r + 8u) * 32u + sg_c + 0u, 32);
    simdgroup_store(acc11, sout + (sg_r + 8u) * 32u + sg_c + 8u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = t; idx < 32u * 32u; idx += 128u) {
      const uint r = idx >> 5u;
      const uint c = idx & 31u;
      if (rb + r < a.rows) sums[ulong(rb + r) * a.n + nb + c] = sout[idx];
    }
  }
}
