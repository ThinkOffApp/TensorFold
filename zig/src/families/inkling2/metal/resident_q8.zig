//! Opt-in 8-bit affine quantization (TF_INKLING2_RESIDENT_Q8=1) for Inkling 2 Mini's large
//! resident BF16 matrices (unembed + 24L attention wq/wk/wv/wo/gate). Cuts resident non-expert
//! weights from ~2.18 GiB to ~1.15 GiB so a 1+ GiB expert cache fits inside iOS's 3.28 GiB cap.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const state = @import("state.zig");

pub const group_size: usize = 64;

pub fn enabledFromEnv() bool {
    const raw = std.c.getenv("TF_INKLING2_RESIDENT_Q8") orelse return false;
    return std.mem.eql(u8, std.mem.span(raw), "1");
}

/// Predicate for Checkpoint.addFileSplit: defer large BF16 resident matrices when Q8 is enabled.
pub fn isQ8Matrix(name: []const u8) bool {
    if (std.mem.eql(u8, name, "model.llm.unembed.weight")) return true;
    return std.mem.endsWith(u8, name, ".attn.wq_du.weight") or
        std.mem.endsWith(u8, name, ".attn.wk_dv.weight") or
        std.mem.endsWith(u8, name, ".attn.wv_dv.weight") or
        std.mem.endsWith(u8, name, ".attn.wo_ud.weight") or
        std.mem.endsWith(u8, name, ".attn.gate_attn.weight");
}

pub const Q8Matrix = struct {
    codes_off: usize,
    scales_off: usize,
    biases_off: usize,
    n: u32,
    k: u32,
};

pub const LayerQ8 = struct {
    wq: Q8Matrix,
    wk: Q8Matrix,
    wv: Q8Matrix,
    wo: Q8Matrix,
    gate: Q8Matrix,
};

const Args = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    logit_cap: f32,
};

const metal_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct Q8Args {
    \\    uint rows;
    \\    uint n;
    \\    uint k;
    \\    float logit_cap;
    \\};
    \\
    \\// 4 simdgroups x 1 row per simdgroup (each simdgroup reduces K in parallel across 32 lanes).
    \\[[kernel, max_total_threads_per_threadgroup(128)]]
    \\void tf_ink2_q8_gemv(
    \\    device const bfloat* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const bfloat* S [[buffer(2)]],
    \\    device const bfloat* B [[buffer(3)]],
    \\    device bfloat* Y [[buffer(4)]],
    \\    constant Q8Args& a [[buffer(5)]],
    \\    uint2 tg [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint out_row = tg.x * 4u + sg;
    \\    const uint tok = tg.y;
    \\    if (out_row >= a.n || tok >= a.rows) return;
    \\    const uint groups = a.k / 64u;
    \\    device const bfloat* x = X + ulong(tok) * a.k;
    \\    device const uchar* w_row = W + ulong(out_row) * a.k;
    \\    device const bfloat* s_row = S + ulong(out_row) * groups;
    \\    device const bfloat* b_row = B + ulong(out_row) * groups;
    \\    float acc = 0.0f;
    \\    for (uint g = 0; g < groups; ++g) {
    \\        const float sc = float(s_row[g]);
    \\        const float bi = float(b_row[g]);
    \\        const uint base = g * 64u + lane * 2u;
    \\        const float w0 = fma(float(w_row[base]), sc, bi);
    \\        const float w1 = fma(float(w_row[base + 1u]), sc, bi);
    \\        acc = fma(float(x[base]), w0, acc);
    \\        acc = fma(float(x[base + 1u]), w1, acc);
    \\    }
    \\    acc = simd_sum(acc);
    \\    if (lane == 0u) Y[ulong(tok) * a.n + out_row] = bfloat(acc);
    \\}
    \\
    \\// 4 simdgroups x 1 output row per simdgroup, tiled across 4 prompt rows per TG (reads W/S/B once per 4 tokens).
    \\[[kernel, max_total_threads_per_threadgroup(128)]]
    \\void tf_ink2_q8_gemm_4r(
    \\    device const bfloat* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const bfloat* S [[buffer(2)]],
    \\    device const bfloat* B [[buffer(3)]],
    \\    device bfloat* Y [[buffer(4)]],
    \\    constant Q8Args& a [[buffer(5)]],
    \\    uint2 tg [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint out_row = tg.x * 4u + sg;
    \\    const uint tok0 = tg.y * 4u;
    \\    if (out_row >= a.n || tok0 >= a.rows) return;
    \\    const uint rem = min(4u, a.rows - tok0);
    \\    const uint groups = a.k / 64u;
    \\    device const bfloat* x0 = X + ulong(tok0) * a.k;
    \\    device const bfloat* x1 = X + ulong(tok0 + (rem > 1u ? 1u : 0u)) * a.k;
    \\    device const bfloat* x2 = X + ulong(tok0 + (rem > 2u ? 2u : 0u)) * a.k;
    \\    device const bfloat* x3 = X + ulong(tok0 + (rem > 3u ? 3u : 0u)) * a.k;
    \\    device const uchar* w_row = W + ulong(out_row) * a.k;
    \\    device const bfloat* s_row = S + ulong(out_row) * groups;
    \\    device const bfloat* b_row = B + ulong(out_row) * groups;
    \\    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\    for (uint g = 0; g < groups; ++g) {
    \\        const float sc = float(s_row[g]);
    \\        const float bi = float(b_row[g]);
    \\        const uint base = g * 64u + lane * 2u;
    \\        const float w0 = fma(float(w_row[base]), sc, bi);
    \\        const float w1 = fma(float(w_row[base + 1u]), sc, bi);
    \\        acc0 = fma(float(x0[base]), w0, acc0);
    \\        acc0 = fma(float(x0[base + 1u]), w1, acc0);
    \\        if (rem > 1u) {
    \\            acc1 = fma(float(x1[base]), w0, acc1);
    \\            acc1 = fma(float(x1[base + 1u]), w1, acc1);
    \\        }
    \\        if (rem > 2u) {
    \\            acc2 = fma(float(x2[base]), w0, acc2);
    \\            acc2 = fma(float(x2[base + 1u]), w1, acc2);
    \\        }
    \\        if (rem > 3u) {
    \\            acc3 = fma(float(x3[base]), w0, acc3);
    \\            acc3 = fma(float(x3[base + 1u]), w1, acc3);
    \\        }
    \\    }
    \\    acc0 = simd_sum(acc0);
    \\    if (lane == 0u) Y[ulong(tok0) * a.n + out_row] = bfloat(acc0);
    \\    if (rem > 1u) {
    \\        acc1 = simd_sum(acc1);
    \\        if (lane == 0u) Y[ulong(tok0 + 1u) * a.n + out_row] = bfloat(acc1);
    \\    }
    \\    if (rem > 2u) {
    \\        acc2 = simd_sum(acc2);
    \\        if (lane == 0u) Y[ulong(tok0 + 2u) * a.n + out_row] = bfloat(acc2);
    \\    }
    \\    if (rem > 3u) {
    \\        acc3 = simd_sum(acc3);
    \\        if (lane == 0u) Y[ulong(tok0 + 3u) * a.n + out_row] = bfloat(acc3);
    \\    }
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(128)]]
    \\void tf_ink2_q8_logits(
    \\    device const bfloat* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const bfloat* S [[buffer(2)]],
    \\    device const bfloat* B [[buffer(3)]],
    \\    device float* Y [[buffer(4)]],
    \\    constant Q8Args& a [[buffer(5)]],
    \\    uint2 tg [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint out_row = tg.x * 4u + sg;
    \\    const uint tok = tg.y;
    \\    if (out_row >= a.n || tok >= a.rows) return;
    \\    const uint groups = a.k / 64u;
    \\    device const bfloat* x = X + ulong(tok) * a.k;
    \\    device const uchar* w_row = W + ulong(out_row) * a.k;
    \\    device const bfloat* s_row = S + ulong(out_row) * groups;
    \\    device const bfloat* b_row = B + ulong(out_row) * groups;
    \\    float acc = 0.0f;
    \\    for (uint g = 0; g < groups; ++g) {
    \\        const float sc = float(s_row[g]);
    \\        const float bi = float(b_row[g]);
    \\        const uint base = g * 64u + lane * 2u;
    \\        const float w0 = fma(float(w_row[base]), sc, bi);
    \\        const float w1 = fma(float(w_row[base + 1u]), sc, bi);
    \\        acc = fma(float(x[base]), w0, acc);
    \\        acc = fma(float(x[base + 1u]), w1, acc);
    \\    }
    \\    acc = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        Y[ulong(tok) * a.n + out_row] = a.logit_cap * precise::tanh(acc / a.logit_cap);
    \\    }
    \\}
    \\
    \\// 1 simdgroup (32 threads) per threadgroup, 1 row per TG (A18 Pro TG32 geometry; bit-identical to 128-thread GEMV).
    \\[[kernel, max_total_threads_per_threadgroup(32)]]
    \\void tf_ink2_q8_gemv_tg32(
    \\    device const bfloat* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const bfloat* S [[buffer(2)]],
    \\    device const bfloat* B [[buffer(3)]],
    \\    device bfloat* Y [[buffer(4)]],
    \\    constant Q8Args& a [[buffer(5)]],
    \\    uint2 tg [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint out_row = tg.x;
    \\    const uint tok = tg.y;
    \\    if (out_row >= a.n || tok >= a.rows) return;
    \\    const uint groups = a.k / 64u;
    \\    device const bfloat* x = X + ulong(tok) * a.k;
    \\    device const uchar* w_row = W + ulong(out_row) * a.k;
    \\    device const bfloat* s_row = S + ulong(out_row) * groups;
    \\    device const bfloat* b_row = B + ulong(out_row) * groups;
    \\    float acc = 0.0f;
    \\    for (uint g = 0; g < groups; ++g) {
    \\        const float sc = float(s_row[g]);
    \\        const float bi = float(b_row[g]);
    \\        const uint base = g * 64u + lane * 2u;
    \\        const float w0 = fma(float(w_row[base]), sc, bi);
    \\        const float w1 = fma(float(w_row[base + 1u]), sc, bi);
    \\        acc = fma(float(x[base]), w0, acc);
    \\        acc = fma(float(x[base + 1u]), w1, acc);
    \\    }
    \\    acc = simd_sum(acc);
    \\    if (lane == 0u) Y[ulong(tok) * a.n + out_row] = bfloat(acc);
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(32)]]
    \\void tf_ink2_q8_logits_tg32(
    \\    device const bfloat* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const bfloat* S [[buffer(2)]],
    \\    device const bfloat* B [[buffer(3)]],
    \\    device float* Y [[buffer(4)]],
    \\    constant Q8Args& a [[buffer(5)]],
    \\    uint2 tg [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint out_row = tg.x;
    \\    const uint tok = tg.y;
    \\    if (out_row >= a.n || tok >= a.rows) return;
    \\    const uint groups = a.k / 64u;
    \\    device const bfloat* x = X + ulong(tok) * a.k;
    \\    device const uchar* w_row = W + ulong(out_row) * a.k;
    \\    device const bfloat* s_row = S + ulong(out_row) * groups;
    \\    device const bfloat* b_row = B + ulong(out_row) * groups;
    \\    float acc = 0.0f;
    \\    for (uint g = 0; g < groups; ++g) {
    \\        const float sc = float(s_row[g]);
    \\        const float bi = float(b_row[g]);
    \\        const uint base = g * 64u + lane * 2u;
    \\        const float w0 = fma(float(w_row[base]), sc, bi);
    \\        const float w1 = fma(float(w_row[base + 1u]), sc, bi);
    \\        acc = fma(float(x[base]), w0, acc);
    \\        acc = fma(float(x[base + 1u]), w1, acc);
    \\    }
    \\    acc = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        Y[ulong(tok) * a.n + out_row] = a.logit_cap * precise::tanh(acc / a.logit_cap);
    \\    }
    \\}
;

fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn fromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn quantizeRows(src: []const u8, codes: []u8, scales: []u16, biases: []u16) void {
    const groups = codes.len / group_size;
    for (0..groups) |g| {
        const w = src[g * group_size * 2 ..][0 .. group_size * 2];
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        for (0..group_size) |i| {
            const v = fromBf16(std.mem.readInt(u16, w[2 * i ..][0..2], .little));
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const bias_bits = bf16Bits(lo);
        const bias = fromBf16(bias_bits);
        const scale_bits = bf16Bits((hi - bias) / 255.0);
        const scale = fromBf16(scale_bits);
        scales[g] = scale_bits;
        biases[g] = bias_bits;
        const dst = codes[g * group_size ..][0..group_size];
        if (scale == 0.0) {
            @memset(dst, 0);
        } else {
            const inv = 1.0 / scale;
            for (0..group_size) |i| {
                const v = fromBf16(std.mem.readInt(u16, w[2 * i ..][0..2], .little));
                const q = @round((v - bias) * inv);
                dst[i] = @intFromFloat(std.math.clamp(q, 0.0, 255.0));
            }
        }
    }
}

fn matrixBytes(n: usize, k: usize) struct { codes: usize, sb: usize, total: usize } {
    const codes = std.mem.alignForward(usize, n * k, 256);
    const sb = std.mem.alignForward(usize, n * (k / group_size) * 2, 256);
    return .{ .codes = codes, .sb = sb, .total = codes + 2 * sb };
}

pub const Store = struct {
    buffer: mtl.Buffer,
    bytes: usize,
    gemv: mtl.Pipeline,
    gemm_4r: mtl.Pipeline,
    logits_pipe: mtl.Pipeline,
    tiled_prefill: bool,
    tg32: bool,
    unembed: Q8Matrix,
    layers: [24]LayerQ8,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, checkpoint: *const ck.Checkpoint) !Store {
        // Compute total Q8 buffer size first.
        var total: usize = matrixBytes(201024, 2304).total; // unembed
        for (0..24) |_| {
            total += matrixBytes(3072, 2304).total; // wq
            total += matrixBytes(1024, 2304).total; // wk
            total += matrixBytes(1024, 2304).total; // wv
            total += matrixBytes(2304, 3072).total; // wo
            total += matrixBytes(3072, 2304).total; // gate
        }

        const lib = try mtl.Library.fromSource(device, metal_source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const tg32 = if (std.c.getenv("TF_INKLING2_Q8_TG32")) |v|
            std.mem.eql(u8, std.mem.span(v), "1")
        else
            false;
        const gemv = try mtl.Pipeline.init(device, lib, if (tg32) "tf_ink2_q8_gemv_tg32" else "tf_ink2_q8_gemv", false);
        errdefer gemv.deinit();
        const gemm_4r = try mtl.Pipeline.init(device, lib, "tf_ink2_q8_gemm_4r", false);
        errdefer gemm_4r.deinit();
        const logits_pipe = try mtl.Pipeline.init(device, lib, if (tg32) "tf_ink2_q8_logits_tg32" else "tf_ink2_q8_logits", false);
        errdefer logits_pipe.deinit();
        const tiled_prefill = if (std.c.getenv("TF_INKLING2_Q8_TILED")) |v|
            !std.mem.eql(u8, std.mem.span(v), "0")
        else
            true;

        const buf = try device.buffer(total, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer buf.deinit();

        // Stream-quantize in <= 4096-row chunks (<= 18 MiB temporary host buffer) to keep load peak tiny on iOS.
        const chunk_rows: usize = 4096;
        const max_k: usize = 3072;
        const tmp = try gpa.alloc(u8, chunk_rows * max_k * 2);
        defer gpa.free(tmp);

        var cursor: usize = 0;
        const unembed = try placeOne(checkpoint, "model.llm.unembed.weight", 201024, 2304, buf, &cursor, tmp, chunk_rows);
        var layers: [24]LayerQ8 = undefined;
        var name_buf: [128]u8 = undefined;
        for (0..24) |i| {
            layers[i] = .{
                .wq = try placeOne(checkpoint, try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wq_du.weight", .{i}), 3072, 2304, buf, &cursor, tmp, chunk_rows),
                .wk = try placeOne(checkpoint, try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wk_dv.weight", .{i}), 1024, 2304, buf, &cursor, tmp, chunk_rows),
                .wv = try placeOne(checkpoint, try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wv_dv.weight", .{i}), 1024, 2304, buf, &cursor, tmp, chunk_rows),
                .wo = try placeOne(checkpoint, try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wo_ud.weight", .{i}), 2304, 3072, buf, &cursor, tmp, chunk_rows),
                .gate = try placeOne(checkpoint, try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.gate_attn.weight", .{i}), 3072, 2304, buf, &cursor, tmp, chunk_rows),
            };
        }
        std.debug.assert(cursor == total);
        std.log.info("inkling2 resident_q8: 121 matrices -> {d:.1} MiB (was ~2107 MiB BF16)", .{
            @as(f64, @floatFromInt(total)) / (1024.0 * 1024.0),
        });
        return .{
            .buffer = buf,
            .bytes = total,
            .gemv = gemv,
            .gemm_4r = gemm_4r,
            .logits_pipe = logits_pipe,
            .tiled_prefill = tiled_prefill,
            .tg32 = tg32,
            .unembed = unembed,
            .layers = layers,
        };
    }

    fn placeOne(
        checkpoint: *const ck.Checkpoint,
        name: []const u8,
        n: usize,
        k: usize,
        buf: mtl.Buffer,
        cursor: *usize,
        tmp: []u8,
        chunk_rows: usize,
    ) !Q8Matrix {
        const mb = matrixBytes(n, k);
        const codes_off = cursor.*;
        const scales_off = codes_off + mb.codes;
        const biases_off = scales_off + mb.sb;
        cursor.* += mb.total;

        const base = buf.contents();
        const codes_all = base[codes_off..][0 .. n * k];
        const groups_per_row = k / group_size;
        const scales_all: [*]u16 = @ptrCast(@alignCast(base + scales_off));
        const biases_all: [*]u16 = @ptrCast(@alignCast(base + biases_off));

        var row0: usize = 0;
        while (row0 < n) {
            const take = @min(n - row0, chunk_rows);
            const src = tmp[0 .. take * k * 2];
            try checkpoint.read(name, row0 * k * 2, src);
            quantizeRows(
                src,
                codes_all[row0 * k ..][0 .. take * k],
                scales_all[row0 * groups_per_row ..][0 .. take * groups_per_row],
                biases_all[row0 * groups_per_row ..][0 .. take * groups_per_row],
            );
            row0 += take;
        }
        return .{ .codes_off = codes_off, .scales_off = scales_off, .biases_off = biases_off, .n = @intCast(n), .k = @intCast(k) };
    }

    pub fn deinit(s: *Store) void {
        s.logits_pipe.deinit();
        s.gemm_4r.deinit();
        s.gemv.deinit();
        s.buffer.deinit();
    }

    pub fn encodeMatmul(s: *const Store, e: mtl.ComputeEncoder, mat: Q8Matrix, x_ref: state.Ref, y_ref: state.Ref, rows: usize) void {
        const use_tiled = s.tiled_prefill and rows > 1;
        e.setPipeline(if (use_tiled) s.gemm_4r else s.gemv);
        e.setBuffer(x_ref.buf, x_ref.off, 0);
        e.setBuffer(s.buffer, mat.codes_off, 1);
        e.setBuffer(s.buffer, mat.scales_off, 2);
        e.setBuffer(s.buffer, mat.biases_off, 3);
        e.setBuffer(y_ref.buf, y_ref.off, 4);
        e.setValue(Args{ .rows = @intCast(rows), .n = mat.n, .k = mat.k, .logit_cap = 0.0 }, 5);
        const gy: usize = if (use_tiled) (rows + 3) / 4 else rows;
        if (!use_tiled and s.tg32) {
            e.dispatchGroups(mtl.Size.of(mat.n, @intCast(gy), 1), mtl.Size.of(32, 1, 1));
        } else {
            e.dispatchGroups(mtl.Size.of((mat.n + 3) / 4, @intCast(gy), 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn encodeLogits(s: *const Store, e: mtl.ComputeEncoder, h_ref: state.Ref, out_ref: state.Ref, rows: usize, vocab: u32, logit_cap: f32) void {
        e.setPipeline(s.logits_pipe);
        e.setBuffer(h_ref.buf, h_ref.off, 0);
        e.setBuffer(s.buffer, s.unembed.codes_off, 1);
        e.setBuffer(s.buffer, s.unembed.scales_off, 2);
        e.setBuffer(s.buffer, s.unembed.biases_off, 3);
        e.setBuffer(out_ref.buf, out_ref.off, 4);
        e.setValue(Args{ .rows = @intCast(rows), .n = vocab, .k = s.unembed.k, .logit_cap = logit_cap }, 5);
        if (s.tg32) {
            e.dispatchGroups(mtl.Size.of(vocab, @intCast(rows), 1), mtl.Size.of(32, 1, 1));
        } else {
            e.dispatchGroups(mtl.Size.of((vocab + 3) / 4, @intCast(rows), 1), mtl.Size.of(128, 1, 1));
        }
    }
};
