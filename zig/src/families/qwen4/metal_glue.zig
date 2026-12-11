//! The routed block's glue on Metal beside the expert kernels (metal_moe.zig):
//! - qwen4_router_f32: router logits in fp32, the shared expert's gate logit as the last column, as the live CUDA
//!   path feeds tf_route_topk (route_rows.cu: fp32 OUT, NL = NE + 1); the logits are never rounded to bf16.
//! - qwen4_moe_combine: the reference combine, one fp32 fma chain over a row's slots, shared expert last, one bf16
//!   rounding (flashnext_hc.cu hc_writeback MODE 2).
const std = @import("std");

pub const text =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\struct Qwen4CombineArgs { uint hidden, slots; };
    \\// O[r] = bf16(fma chain over s = 0..slots of Y[r, s] * W[r, s]); the last slot is the shared expert.
    \\[[kernel]] void qwen4_moe_combine(const device bfloat* Y [[buffer(0)]], const device float* W [[buffer(1)]],
    \\                                  device bfloat* O [[buffer(2)]], constant Qwen4CombineArgs& a [[buffer(3)]],
    \\                                  uint2 g [[thread_position_in_grid]]) {
    \\  if (g.x >= a.hidden) return;
    \\  const size_t r = g.y;
    \\  float acc = 0.0f;
    \\  for (uint s = 0; s < a.slots; s++)
    \\    acc = fma(float(Y[(r * a.slots + s) * a.hidden + g.x]), W[r * a.slots + s], acc);
    \\  O[r * a.hidden + g.x] = bfloat(acc);
    \\}
    \\struct Qwen4RouterArgs { uint k, experts, rows; };
    \\// L[r, e] = fp32 dot(X[r], W[e]) for e < experts and dot(X[r], G) for e == experts; one simdgroup per output.
    \\[[kernel]] void qwen4_router_f32(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    \\                                 const device bfloat* G [[buffer(2)]], device float* L [[buffer(3)]],
    \\                                 constant Qwen4RouterArgs& a [[buffer(4)]],
    \\                                 uint2 grp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    \\  const uint e = grp.x, r = grp.y;
    \\  if (e > a.experts || r >= a.rows) return;
    \\  const device bfloat* w = e < a.experts ? W + size_t(e) * a.k : G;
    \\  const device bfloat* x = X + size_t(r) * a.k;
    \\  float acc = 0.0f;
    \\  for (uint i = lane; i < a.k; i += 32) acc = fma(float(x[i]), float(w[i]), acc);
    \\  acc = simd_sum(acc);
    \\  if (lane == 0) L[size_t(r) * (a.experts + 1) + e] = acc;
    \\}
    \\// Metal 3 simdgroup_matrix BM=64, BN=64, BK=64 coalesced router GEMM (writes fp32 logits [rows, experts + 1]).
    \\[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_router_sg32(
    \\    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* G [[buffer(2)]], device float* L [[buffer(3)]],
    \\    constant Qwen4RouterArgs& a [[buffer(4)]],
    \\    uint lid [[thread_index_in_threadgroup]], uint2 grp [[threadgroup_position_in_grid]]) {
    \\  const uint sg = lid >> 5;
    \\  const uint sg_m = (sg >> 1) * 16;
    \\  const uint sg_n = (sg & 1) * 32;
    \\  const uint row0 = grp.y * 64;
    \\  const uint col0 = grp.x * 64;
    \\  const uint N = a.experts + 1;
    \\  if (row0 >= a.rows || col0 >= N) return;
    \\  const uint K = a.k;
    \\  threadgroup union {
    \\    struct {
    \\      half As[64][72];
    \\      half Bs[64][72];
    \\    } ab;
    \\    float Cs[32][64];
    \\  } tg;
    \\  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  const uint a_row = lid >> 2;
    \\  const uint a_col = (lid & 3u) * 16;
    \\  const bool a_valid = (row0 + a_row) < a.rows;
    \\  const uint b_n = lid >> 2;
    \\  const uint b_k = (lid & 3u) * 16;
    \\  const uint col_b = col0 + b_n;
    \\  const bool col_valid = col_b < N;
    \\  const device bfloat* w_row = col_b < a.experts ? (W + size_t(col_b) * K) : G;
    \\  for (uint k0 = 0; k0 < K; k0 += 64) {
    \\    if (a_valid) {
    \\      const device bfloat* xp = X + size_t(row0 + a_row) * K + k0 + a_col;
    \\      for (uint j = 0; j < 16; ++j) tg.ab.As[a_row][a_col + j] = half(float(xp[j]));
    \\    } else {
    \\      for (uint j = 0; j < 16; ++j) tg.ab.As[a_row][a_col + j] = half(0.0f);
    \\    }
    \\    if (col_valid) {
    \\      const device bfloat* wp = w_row + k0 + b_k;
    \\      for (uint j = 0; j < 16; ++j) tg.ab.Bs[b_n][b_k + j] = half(float(wp[j]));
    \\    } else {
    \\      for (uint j = 0; j < 16; ++j) tg.ab.Bs[b_n][b_k + j] = half(0.0f);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint ks = 0; ks < 64; ks += 8) {
    \\      simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
    \\      simdgroup_load(a0, &tg.ab.As[sg_m + 0][ks], 72);
    \\      simdgroup_load(a1, &tg.ab.As[sg_m + 8][ks], 72);
    \\      simdgroup_load(b0, &tg.ab.Bs[sg_n + 0][ks], 72, ulong2(0, 0), true);
    \\      simdgroup_load(b1, &tg.ab.Bs[sg_n + 8][ks], 72, ulong2(0, 0), true);
    \\      simdgroup_load(b2, &tg.ab.Bs[sg_n + 16][ks], 72, ulong2(0, 0), true);
    \\      simdgroup_load(b3, &tg.ab.Bs[sg_n + 24][ks], 72, ulong2(0, 0), true);
    \\      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
    \\      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
    \\      simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
    \\      simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
    \\      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
    \\      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    \\      simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
    \\      simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  const uint out_r = lid >> 3;
    \\  const uint out_c = (lid & 7u) * 8;
    \\  if (sg < 4) {
    \\    simdgroup_store(acc00, &tg.Cs[sg_m + 0][sg_n + 0], 64);
    \\    simdgroup_store(acc01, &tg.Cs[sg_m + 0][sg_n + 8], 64);
    \\    simdgroup_store(acc02, &tg.Cs[sg_m + 0][sg_n + 16], 64);
    \\    simdgroup_store(acc03, &tg.Cs[sg_m + 0][sg_n + 24], 64);
    \\    simdgroup_store(acc10, &tg.Cs[sg_m + 8][sg_n + 0], 64);
    \\    simdgroup_store(acc11, &tg.Cs[sg_m + 8][sg_n + 8], 64);
    \\    simdgroup_store(acc12, &tg.Cs[sg_m + 8][sg_n + 16], 64);
    \\    simdgroup_store(acc13, &tg.Cs[sg_m + 8][sg_n + 24], 64);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (row0 + out_r < a.rows) {
    \\    device float* dst = L + size_t(row0 + out_r) * N + col0 + out_c;
    \\    for (uint j = 0; j < 8; ++j) if (col0 + out_c + j < N) dst[j] = tg.Cs[out_r][out_c + j];
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg >= 4) {
    \\    simdgroup_store(acc00, &tg.Cs[sg_m - 32 + 0][sg_n + 0], 64);
    \\    simdgroup_store(acc01, &tg.Cs[sg_m - 32 + 0][sg_n + 8], 64);
    \\    simdgroup_store(acc02, &tg.Cs[sg_m - 32 + 0][sg_n + 16], 64);
    \\    simdgroup_store(acc03, &tg.Cs[sg_m - 32 + 0][sg_n + 24], 64);
    \\    simdgroup_store(acc10, &tg.Cs[sg_m - 32 + 8][sg_n + 0], 64);
    \\    simdgroup_store(acc11, &tg.Cs[sg_m - 32 + 8][sg_n + 8], 64);
    \\    simdgroup_store(acc12, &tg.Cs[sg_m - 32 + 8][sg_n + 16], 64);
    \\    simdgroup_store(acc13, &tg.Cs[sg_m - 32 + 8][sg_n + 24], 64);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (row0 + 32 + out_r < a.rows) {
    \\    device float* dst = L + size_t(row0 + 32 + out_r) * N + col0 + out_c;
    \\    for (uint j = 0; j < 8; ++j) if (col0 + out_c + j < N) dst[j] = tg.Cs[out_r][out_c + j];
    \\  }
    \\}
    \\struct CopyStridedArgs { uint rows, cols, dst_stride, dst_col; };
    \\[[kernel]] void qwen4_copy_strided_bf16(
    \\    const device ushort* src [[buffer(0)]],
    \\    device ushort* dst [[buffer(1)]],
    \\    constant CopyStridedArgs& a [[buffer(2)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  if (gid.x >= a.cols || gid.y >= a.rows) return;
    \\  dst[size_t(gid.y) * a.dst_stride + a.dst_col + gid.x] = src[size_t(gid.y) * a.cols + gid.x];
    \\}
    \\[[kernel]] void qwen4_bf16_to_f16(
    \\    const device ushort* src [[buffer(0)]],
    \\    device half* dst [[buffer(1)]],
    \\    constant uint& n [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]]) {
    \\  if (i < n) dst[i] = half(as_type<float>(uint(src[i]) << 16));
    \\}
    \\[[kernel]] void qwen4_f16_to_bf16(
    \\    const device half* src [[buffer(0)]],
    \\    device ushort* dst [[buffer(1)]],
    \\    constant uint& n [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]]) {
    \\  if (i < n) {
    \\    const uint bits = as_type<uint>(float(src[i]));
    \\    dst[i] = ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    \\  }
    \\}
    \\[[kernel]] void qwen4_f16_to_bf16_strided(
    \\    const device half* src [[buffer(0)]],
    \\    device ushort* dst [[buffer(1)]],
    \\    constant CopyStridedArgs& a [[buffer(2)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  if (gid.x >= a.cols || gid.y >= a.rows) return;
    \\  const uint bits = as_type<uint>(float(src[size_t(gid.y) * a.cols + gid.x]));
    \\  dst[size_t(gid.y) * a.dst_stride + a.dst_col + gid.x] = ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    \\}
    \\struct F16SwigluArgs { uint rows, n; };
    \\[[kernel]] void qwen4_f16_swiglu_bf16(
    \\    const device half* src [[buffer(0)]],
    \\    device ushort* dst [[buffer(1)]],
    \\    constant F16SwigluArgs& a [[buffer(2)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  if (gid.x >= a.n || gid.y >= a.rows) return;
    \\  const size_t base = size_t(gid.y) * (2u * a.n);
    \\  const float g = float(src[base + gid.x]);
    \\  const float u = float(src[base + a.n + gid.x]);
    \\  const float v = (g / (1.0f + metal::precise::exp(-g))) * u;
    \\  const uint bits = as_type<uint>(v);
    \\  dst[size_t(gid.y) * a.n + gid.x] = ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    \\}
    \\struct DequantArgs { uint n, k; };
    \\[[kernel]] void qwen4_dequant_mlx4_f16(
    \\    const device uchar* w [[buffer(0)]],
    \\    const device ushort* sc [[buffer(1)]],
    \\    const device ushort* bi [[buffer(2)]],
    \\    device half* out [[buffer(3)]],
    \\    constant DequantArgs& a [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  const uint b = gid.x, row = gid.y;
    \\  const uint half_k = a.k >> 1;
    \\  if (b >= half_k || row >= a.n) return;
    \\  const uint k = b << 1;
    \\  const uint g = k >> 6;
    \\  const uint G = a.k >> 6;
    \\  const float s = as_type<float>(uint(sc[size_t(row) * G + g]) << 16);
    \\  const float bv = as_type<float>(uint(bi[size_t(row) * G + g]) << 16);
    \\  const uchar byte = w[size_t(row) * half_k + b];
    \\  out[size_t(row) * a.k + k + 0] = half(fma(float(byte & 15u), s, bv));
    \\  out[size_t(row) * a.k + k + 1] = half(fma(float(byte >> 4), s, bv));
    \\}
    \\[[kernel]] void qwen4_dequant_mlx8_f16(
    \\    const device uchar* w [[buffer(0)]],
    \\    const device ushort* sc [[buffer(1)]],
    \\    const device ushort* bi [[buffer(2)]],
    \\    device half* out [[buffer(3)]],
    \\    constant DequantArgs& a [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  const uint k = gid.x, row = gid.y;
    \\  if (k >= a.k || row >= a.n) return;
    \\  const uint g = k >> 6;
    \\  const uint G = a.k >> 6;
    \\  const float s = as_type<float>(uint(sc[size_t(row) * G + g]) << 16);
    \\  const float bv = as_type<float>(uint(bi[size_t(row) * G + g]) << 16);
    \\  out[size_t(row) * a.k + k] = half(fma(float(w[size_t(row) * a.k + k]), s, bv));
    \\}
;

pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: metal.Buffer, offset: usize = 0, len: usize };
        const Args = extern struct { hidden: u32, slots: u32 };
        const RouterArgs = extern struct { k: u32, experts: u32, rows: u32 };
        const CopyStridedArgs = extern struct { rows: u32, cols: u32, dst_stride: u32, dst_col: u32 };
        const DequantArgs = extern struct { n: u32, k: u32 };
        device: metal.Device,
        combine: metal.Pipeline,
        router: metal.Pipeline,
        router_sg32: ?metal.Pipeline = null,
        copy_strided: ?metal.Pipeline = null,
        bf16_to_f16: ?metal.Pipeline = null,
        f16_to_bf16: ?metal.Pipeline = null,
        f16_to_bf16_strided: ?metal.Pipeline = null,
        f16_swiglu_bf16: ?metal.Pipeline = null,
        dequant_mlx4: ?metal.Pipeline = null,
        dequant_mlx8: ?metal.Pipeline = null,
        pub fn load(device: metal.Device) !Self {
            const lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const combine = try metal.Pipeline.init(device, lib, "qwen4_moe_combine", false);
            errdefer combine.deinit();
            const router = try metal.Pipeline.init(device, lib, "qwen4_router_f32", false);
            errdefer router.deinit();
            if (router.simdWidth() != 32) return error.Qwen4MoeThreads;
            var router_sg32: ?metal.Pipeline = null;
            if (metal.Pipeline.init(device, lib, "qwen4_router_sg32", false)) |p| {
                if (p.maxThreads() >= 256 and p.simdWidth() == 32) router_sg32 = p else p.deinit();
            } else |_| {}
            var copy_strided: ?metal.Pipeline = null;
            if (metal.Pipeline.init(device, lib, "qwen4_copy_strided_bf16", false)) |p| {
                copy_strided = p;
            } else |_| {}
            const bf16_to_f16 = metal.Pipeline.init(device, lib, "qwen4_bf16_to_f16", false) catch null;
            const f16_to_bf16 = metal.Pipeline.init(device, lib, "qwen4_f16_to_bf16", false) catch null;
            const f16_to_bf16_strided = metal.Pipeline.init(device, lib, "qwen4_f16_to_bf16_strided", false) catch null;
            const f16_swiglu_bf16 = metal.Pipeline.init(device, lib, "qwen4_f16_swiglu_bf16", false) catch null;
            const dequant_mlx4 = metal.Pipeline.init(device, lib, "qwen4_dequant_mlx4_f16", false) catch null;
            const dequant_mlx8 = metal.Pipeline.init(device, lib, "qwen4_dequant_mlx8_f16", false) catch null;
            return .{
                .device = device,
                .combine = combine,
                .router = router,
                .router_sg32 = router_sg32,
                .copy_strided = copy_strided,
                .bf16_to_f16 = bf16_to_f16,
                .f16_to_bf16 = f16_to_bf16,
                .f16_to_bf16_strided = f16_to_bf16_strided,
                .f16_swiglu_bf16 = f16_swiglu_bf16,
                .dequant_mlx4 = dequant_mlx4,
                .dequant_mlx8 = dequant_mlx8,
            };
        }
        pub fn deinit(k: *Self) void {
            if (k.dequant_mlx8) |p| p.deinit();
            if (k.dequant_mlx4) |p| p.deinit();
            if (k.f16_swiglu_bf16) |p| p.deinit();
            if (k.f16_to_bf16_strided) |p| p.deinit();
            if (k.f16_to_bf16) |p| p.deinit();
            if (k.bf16_to_f16) |p| p.deinit();
            if (k.copy_strided) |p| p.deinit();
            if (k.router_sg32) |p| p.deinit();
            k.router.deinit();
            k.combine.deinit();
            k.* = undefined;
        }
        fn fits(v: View, bytes: usize) !void {
            if (v.offset > v.buffer.length() or bytes > v.buffer.length() - v.offset or bytes > v.len) return error.Qwen4MoeBuffer;
        }
        /// ys [rows * slots, hidden] bf16, weights [rows * slots] f32, out [rows, hidden] bf16.
        pub fn encode(k: *const Self, e: metal.ComputeEncoder, rows: usize, hidden: usize, slots: usize, ys: View, weights: View, out: View) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4MoeContext;
            if (rows == 0 or hidden == 0 or slots == 0) return error.Qwen4MoeShape;
            try fits(ys, rows * slots * hidden * 2);
            try fits(weights, rows * slots * 4);
            try fits(out, rows * hidden * 2);
            e.setPipeline(k.combine);
            e.setBuffer(ys.buffer, ys.offset, 0);
            e.setBuffer(weights.buffer, weights.offset, 1);
            e.setBuffer(out.buffer, out.offset, 2);
            const a: Args = .{ .hidden = @intCast(hidden), .slots = @intCast(slots) };
            e.setBytes(std.mem.asBytes(&a), 3);
            e.dispatchThreads(metal.Size.of(hidden, rows, 1), metal.Size.of(256, 1, 1));
        }
        /// x [rows, k] bf16, router [experts, k] bf16, gate [1, k] bf16, logits [rows, experts + 1] f32.
        pub fn encodeRouter(k: *const Self, e: metal.ComputeEncoder, rows: usize, width: usize, experts: usize, x: View, router: View, gate: View, logits: View) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4MoeContext;
            if (rows == 0 or width == 0 or experts == 0) return error.Qwen4MoeShape;
            try fits(x, rows * width * 2);
            try fits(router, experts * width * 2);
            try fits(gate, width * 2);
            try fits(logits, rows * (experts + 1) * 4);
            const a: RouterArgs = .{ .k = @intCast(width), .experts = @intCast(experts), .rows = @intCast(rows) };
            const use_sg = rows >= 32 and width % 64 == 0 and blk: {
                // Opt-in (not bit-exact with the scalar router): unset keeps the reference replies.
                const raw = std.c.getenv("TF_QWEN4_ROUTER_SG");
                break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else false;
            };
            if (use_sg) if (k.router_sg32) |pipe| {
                e.setPipeline(pipe);
                e.setBuffer(x.buffer, x.offset, 0);
                e.setBuffer(router.buffer, router.offset, 1);
                e.setBuffer(gate.buffer, gate.offset, 2);
                e.setBuffer(logits.buffer, logits.offset, 3);
                e.setBytes(std.mem.asBytes(&a), 4);
                e.dispatchGroups(metal.Size.of((experts + 1 + 63) / 64, (rows + 63) / 64, 1), metal.Size.of(256, 1, 1));
                return;
            };
            e.setPipeline(k.router);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(router.buffer, router.offset, 1);
            e.setBuffer(gate.buffer, gate.offset, 2);
            e.setBuffer(logits.buffer, logits.offset, 3);
            e.setBytes(std.mem.asBytes(&a), 4);
            e.dispatchGroups(metal.Size.of(experts + 1, rows, 1), metal.Size.of(32, 1, 1));
        }
        pub fn encodeCopyStridedBf16(k: *const Self, e: metal.ComputeEncoder, rows: usize, cols: usize, dst_stride: usize, dst_col: usize, src: View, dst: View) !bool {
            const pipe = k.copy_strided orelse return false;
            if (e.deviceId() != k.device.id) return error.Qwen4MoeContext;
            if (rows == 0 or cols == 0) return true;
            try fits(src, rows * cols * 2);
            try fits(dst, rows * dst_stride * 2);
            const a: CopyStridedArgs = .{
                .rows = @intCast(rows),
                .cols = @intCast(cols),
                .dst_stride = @intCast(dst_stride),
                .dst_col = @intCast(dst_col),
            };
            e.setPipeline(pipe);
            e.setBuffer(src.buffer, src.offset, 0);
            e.setBuffer(dst.buffer, dst.offset, 1);
            e.setBytes(std.mem.asBytes(&a), 2);
            e.dispatchThreads(metal.Size.of(cols, rows, 1), metal.Size.of(64, 4, 1));
            e.barrier();
            return true;
        }
        pub fn encodeBf16ToF16(k: *const Self, e: metal.ComputeEncoder, src: metal.Buffer, src_off: usize, dst: metal.Buffer, dst_off: usize, count: usize) bool {
            const pipe = k.bf16_to_f16 orelse return false;
            const n: u32 = @intCast(count);
            e.setPipeline(pipe);
            e.setBuffer(src, src_off, 0);
            e.setBuffer(dst, dst_off, 1);
            e.setBytes(std.mem.asBytes(&n), 2);
            e.dispatchThreads(metal.Size.of(count, 1, 1), metal.Size.of(256, 1, 1));
            e.barrier();
            return true;
        }
        pub fn encodeF16ToBf16(k: *const Self, e: metal.ComputeEncoder, src: metal.Buffer, src_off: usize, dst: metal.Buffer, dst_off: usize, count: usize) bool {
            const pipe = k.f16_to_bf16 orelse return false;
            const n: u32 = @intCast(count);
            e.setPipeline(pipe);
            e.setBuffer(src, src_off, 0);
            e.setBuffer(dst, dst_off, 1);
            e.setBytes(std.mem.asBytes(&n), 2);
            e.dispatchThreads(metal.Size.of(count, 1, 1), metal.Size.of(256, 1, 1));
            e.barrier();
            return true;
        }
        pub fn encodeF16ToBf16Strided(k: *const Self, e: metal.ComputeEncoder, src: metal.Buffer, src_off: usize, dst: metal.Buffer, dst_off: usize, rows: usize, cols: usize, dst_stride: usize, dst_col: usize) bool {
            const pipe = k.f16_to_bf16_strided orelse return false;
            const args: CopyStridedArgs = .{ .rows = @intCast(rows), .cols = @intCast(cols), .dst_stride = @intCast(dst_stride), .dst_col = @intCast(dst_col) };
            e.setPipeline(pipe);
            e.setBuffer(src, src_off, 0);
            e.setBuffer(dst, dst_off, 1);
            e.setBytes(std.mem.asBytes(&args), 2);
            e.dispatchThreads(metal.Size.of(cols, rows, 1), metal.Size.of(64, 4, 1));
            e.barrier();
            return true;
        }
        pub fn encodeF16SwigluBf16(k: *const Self, e: metal.ComputeEncoder, src: metal.Buffer, src_off: usize, dst: metal.Buffer, dst_off: usize, rows: usize, n: usize) bool {
            const pipe = k.f16_swiglu_bf16 orelse return false;
            const SwigluArgs = extern struct { rows: u32, n: u32 };
            const args: SwigluArgs = .{ .rows = @intCast(rows), .n = @intCast(n) };
            e.setPipeline(pipe);
            e.setBuffer(src, src_off, 0);
            e.setBuffer(dst, dst_off, 1);
            e.setBytes(std.mem.asBytes(&args), 2);
            e.dispatchThreads(metal.Size.of(n, rows, 1), metal.Size.of(@min(n, 64), 4, 1));
            e.barrier();
            return true;
        }
        pub fn encodeDequantToF16(k: *const Self, e: metal.ComputeEncoder, four_bit: bool, w: metal.Buffer, sc: metal.Buffer, bi: metal.Buffer, dst: metal.Buffer, dst_off: usize, n: usize, k_dim: usize) bool {
            const pipe = (if (four_bit) k.dequant_mlx4 else k.dequant_mlx8) orelse return false;
            const a: DequantArgs = .{ .n = @intCast(n), .k = @intCast(k_dim) };
            e.setPipeline(pipe);
            e.setBuffer(w, 0, 0);
            e.setBuffer(sc, 0, 1);
            e.setBuffer(bi, 0, 2);
            e.setBuffer(dst, dst_off, 3);
            e.setBytes(std.mem.asBytes(&a), 4);
            const x_threads = if (four_bit) k_dim / 2 else k_dim;
            e.dispatchThreads(metal.Size.of(x_threads, n, 1), metal.Size.of(64, 4, 1));
            e.barrier();
            return true;
        }
    };
}
