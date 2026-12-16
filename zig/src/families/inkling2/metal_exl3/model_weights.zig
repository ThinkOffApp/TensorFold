//! Inkling 2 Mini Metal EXL3 checkpoint weight types, config admission and tensor loading.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("../config.zig");
const layer_plan = @import("../plan.zig");
const ck = @import("../../../core/checkpoint_metal.zig");
const exl3 = @import("../../../core/exl3_projection.zig");
const exl3_env = @import("experts_exl3_env.zig");
const core = @import("core");
const fp8d = @import("../fp8_dense.zig");
const nvfp4d = @import("../nvfp4_dense.zig");
const state = @import("state.zig");

pub const Tensor = ck.Tensor;
pub const DynamicConv = struct { static_w: Tensor, projection: Tensor };
pub const Conv = union(enum) { static: Tensor, dynamic: DynamicConv };
pub const Controller = struct { down: Tensor, forget: Tensor, gain: Tensor };
pub const AttentionWeights = struct {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wr: Tensor,
    wo: Tensor,
    gate: Tensor,
    sink: Tensor,
    q_scale: Tensor,
    rel_scale: Tensor,
    rel_projection: Tensor,
    k_conv: Conv,
    v_conv: Conv,
    q_norm: Tensor,
    k_norm: Tensor,
    v_norm: Tensor,
};
pub const ExpertMatrix = struct {
    weight: Tensor,
    scale: Tensor,
    amax: ?Tensor = null,
    denominator: ?Tensor = null,
};
pub const LayerWeights = struct {
    attn: AttentionWeights,
    attn_conv: Tensor,
    mlp_norm: Tensor,
    mlp_conv: Tensor,
    router_weight: Tensor,
    router_bias: Tensor,
    gu: ?ExpertMatrix,
    down: ?ExpertMatrix,
    controllers: ?[4]Controller,
};
pub const EmbedQuant = struct {
    kind: nvfp4d.EmbedQuantKind,
    aux0: Tensor,
    aux1: Tensor,
    halves: u32 = 0,
    codebook: u32 = 0,
    global: f32 = 1.0,
};
pub const Weights = struct {
    embed: Tensor,
    embed_norm: Tensor,
    norm: Tensor,
    embed_scale: ?Tensor = null,
    embed_quant: ?EmbedQuant = null,
    unembed: Tensor,
    unembed_scale: ?Tensor = null,
    unembed_exl3: ?exl3.Matrix = null,
    attn_scales: [24][6]?Tensor = @splat(@splat(null)),
    attn_exl3: [24][6]?exl3.Matrix = @splat(@splat(null)),
    owned_bufs: std.ArrayList(mtl.Buffer) = .empty,
    output_query: Tensor,
    cross_queries: Tensor,
    cross_kv_queries: Tensor,
    attn_queries: [23]Tensor,
    mlp_queries: [24]Tensor,
    layers: [24]LayerWeights,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        for (w.owned_bufs.items) |b| b.deinit();
        w.owned_bufs.deinit(gpa);
    }
};

/// Scalar copies and residuals around dispatch stay on Metal; forward never reads tensors back to the host.
pub const runtime_source = @import("inkling2_exl3_metal").runtime;

pub const RuntimeOp = enum { copy_bf16, copy_u32, widen, attention_partial, mlp_partial, capture_tap, stage_conv, stage_conv_segs, stage_conv_static, commit_histories, bank_and_reset };
pub const runtime_names = [_][:0]const u8{
    "tf_ink2_copy_bf16",
    "tf_ink2_copy_u32",
    "tf_ink2_widen",
    "tf_ink2_attention_partial",
    "tf_ink2_mlp_partial",
    "tf_ink2_capture_tap",
    "tf_ink2_stage_conv",
    "tf_ink2_stage_conv_segs",
    "tf_ink2_stage_conv_static",
    "tf_ink2_commit_histories",
    "tf_ink2_bank_and_reset",
};

pub fn admitConfig(c: *const cfg.Config) !void {
    const t = c.text;
    const l = t.loop orelse return error.Inkling2NotMini;
    if (l.passes != 3 or l.core_start != 6 or l.core_end != 18 or l.gate_rank != 64)
        return error.UnsupportedInkling2Loop;
    if (t.hidden != 2304 or t.layers != 24 or t.vocab != 201024 or t.unpadded_vocab != 200058 or
        t.window != 1024 or t.d_rel != 16 or t.rel_extent != 1024 or t.log_floor != 8192 or
        t.block != 6 or t.experts != 128 or t.topk != 8 or t.expert_inter != 1152 or
        t.max_context != 1048576) return error.UnsupportedInkling2Geometry;
    for ([_]cfg.Heads{ t.local, t.global }) |h| if (h.q != 24 or h.kv != 8 or h.dim != 128)
        return error.UnsupportedInkling2Geometry;
    if (t.eps != 1e-6 or t.log_alpha != 0.1 or t.qk_clip != 22.627416997969522 or
        t.rel_clip != 8 or t.route_scale != 8 or t.gate_cap != 4 or t.up_cap != 25 or
        t.logit_cap != 30) return error.UnsupportedInkling2Constants;
}

fn requireMeta(got_dtype: ck.DType, got_shape: []const usize, got_bytes: usize, dtype: ck.DType, dims: []const usize) !void {
    if (got_dtype != dtype or got_shape.len != dims.len) return error.UnexpectedInkling2Tensor;
    for (dims, got_shape) |want, got| if (got != want) return error.UnexpectedInkling2Tensor;
    var count: usize = 1;
    for (dims) |d| count = std.math.mul(usize, count, d) catch return error.UnexpectedInkling2Tensor;
    if (got_bytes != count * dtype.size()) return error.UnexpectedInkling2Tensor;
}

fn require(t: Tensor, dtype: ck.DType, dims: []const usize) !Tensor {
    try requireMeta(t.dtype, t.shape[0..t.rank], t.bytes, dtype, dims);
    return t;
}

fn get(c: *const ck.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: ck.DType, dims: []const usize) !Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    return require(try c.get(name), dtype, dims);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @truncate((u +% 0x7fff +% lsb) >> 16);
}

fn getBf16OrF16(gpa: std.mem.Allocator, device: mtl.Device, owned: *std.ArrayList(mtl.Buffer), c: *const ck.Checkpoint, comptime fmt: []const u8, args: anytype, dims: []const usize) !Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const t = try c.get(name);
    if (t.dtype == .bf16) return require(t, .bf16, dims);
    try requireMeta(t.dtype, t.shape[0..t.rank], t.bytes, .f16, dims);
    const n = t.bytes / 2;
    const dst_buf = try device.buffer(n * 2, mtl.ResourceOptions.shared);
    errdefer dst_buf.deinit();
    const src = t.host(f16)[0..n];
    const dst = dst_buf.slice(u16, n);
    for (src, dst) |v, *o| o.* = f32ToBf16(@floatCast(v));
    try owned.append(gpa, dst_buf);
    var out = t;
    out.dtype = .bf16;
    out.buffer = dst_buf;
    out.offset = 0;
    out.bytes = n * 2;
    return out;
}

fn getF32OrF16(gpa: std.mem.Allocator, device: mtl.Device, owned: *std.ArrayList(mtl.Buffer), c: *const ck.Checkpoint, comptime fmt: []const u8, args: anytype, dims: []const usize) !Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const t = try c.get(name);
    if (t.dtype == .f32) return require(t, .f32, dims);
    try requireMeta(t.dtype, t.shape[0..t.rank], t.bytes, .f16, dims);
    const n = t.bytes / 2;
    const dst_buf = try device.buffer(n * 4, mtl.ResourceOptions.shared);
    errdefer dst_buf.deinit();
    const src = t.host(f16)[0..n];
    const dst = dst_buf.slice(f32, n);
    for (src, dst) |v, *o| o.* = @floatCast(v);
    try owned.append(gpa, dst_buf);
    var out = t;
    out.dtype = .f32;
    out.buffer = dst_buf;
    out.offset = 0;
    out.bytes = n * 4;
    return out;
}

fn getFp8Scale(c: *const ck.Checkpoint, comptime fmt: []const u8, args: anytype, n: usize, k: usize) !Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    var t = try c.get(name);
    const shape = fp8d.validateScaleMeta(t.dtype, t.shape[0..t.rank], t.bytes, n, k) catch return error.UnexpectedInkling2Tensor;
    t.rank = 2;
    t.shape = .{ shape.nb, shape.kb, 1, 1, 1 };
    return t;
}

fn matrix(c: *const ck.Checkpoint, layer: u32, comptime suffix: []const u8, precision: layer_plan.Precision, rows: usize, k: usize) !?ExpertMatrix {
    const base = "model.llm.layers.{d}.mlp.experts." ++ suffix;
    const e = 128;
    switch (precision) {
        .nvfp4 => return .{
            .weight = try get(c, base ++ "_weight", .{layer}, .u8, &.{ e, rows, k / 2 }),
            .scale = try get(c, base ++ "_weight_scale", .{layer}, .f8_e4m3, &.{ e, rows, k / 16 }),
            .amax = try get(c, base ++ "_weight_amax", .{layer}, .f32, &.{e}),
            .denominator = try get(c, base ++ "_weight_outer_scale_denominator", .{layer}, .f32, &.{1}),
        },
        .mxfp8 => return .{
            .weight = try get(c, base ++ "_weight", .{layer}, .f8_e4m3, &.{ e, rows, k }),
            .scale = try get(c, base ++ "_weight_scale", .{layer}, .u8, &.{ e, rows, k / 32 }),
        },
        .exl3 => return null, // the trellis store reads these layers' tensors itself
        .tfq3, .tfq5 => return error.UnsupportedExpertFormat,
    }
}

fn loadConv(gpa: std.mem.Allocator, device: mtl.Device, owned: *std.ArrayList(mtl.Buffer), c: *const ck.Checkpoint, layer: u32, comptime role: []const u8, global: bool) !Conv {
    if (!global) return .{ .static = try getBf16OrF16(gpa, device, owned, c, "model.llm.layers.{d}.attn." ++ role ++ "_sconv.weight", .{layer}, &.{ 1024, 1, 4 }) };
    return .{ .dynamic = .{
        .static_w = try getBf16OrF16(gpa, device, owned, c, "model.llm.layers.{d}.attn." ++ role ++ "_sconv.static_w", .{layer}, &.{ 4, 1024 }),
        .projection = try getBf16OrF16(gpa, device, owned, c, "model.llm.layers.{d}.attn." ++ role ++ "_sconv.weight_proj", .{layer}, &.{ 32, 2304 }),
    } };
}

pub fn loadWeights(gpa: std.mem.Allocator, device: mtl.Device, c: *const ck.Checkpoint, config: *const cfg.Config, wp: *const layer_plan.Plan, fmt: fp8d.TargetFormat) !Weights {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var w: Weights = undefined;
    w.embed_scale = null;
    w.embed_quant = null;
    w.unembed_scale = null;
    w.unembed_exl3 = null;
    w.attn_scales = @splat(@splat(null));
    w.attn_exl3 = @splat(@splat(null));
    w.owned_bufs = .empty;
    errdefer w.deinit(gpa);
    switch (fmt.embed_format) {
        .bf16 => w.embed = try get(c, "model.llm.embed.weight", .{}, .bf16, &.{ 201024, 2304 }),
        .fp8 => {
            w.embed = try get(c, "model.llm.embed.weight", .{}, .f8_e4m3, &.{ 201024, 2304 });
            w.embed_scale = try getFp8Scale(c, "model.llm.embed.weight_scale_inv", .{}, 201024, 2304);
        },
        .nvfp4 => {
            const emb = try c.get("model.llm.embed.weight");
            const sc = try c.get("model.llm.embed.weight_scale");
            const gl = try c.get("model.llm.embed.weight_scale_2");
            const g = nvfp4d.validateMeta(emb.dtype, emb.shape[0..emb.rank], emb.bytes, sc.dtype, sc.shape[0..sc.rank], sc.bytes, gl.dtype, gl.shape[0..gl.rank], gl.host(u8), 201024, 2304) catch return error.UnexpectedInkling2Tensor;
            w.embed = emb;
            w.embed_quant = .{ .kind = .nvfp4, .aux0 = sc, .aux1 = emb, .global = g };
        },
        .exl3 => {
            const tr = try c.get("model.llm.embed.trellis");
            const svh = try c.get("model.llm.embed.svh");
            const suh = try c.get("model.llm.embed.suh");
            if (c.has("model.llm.embed.mcg") and c.has("model.llm.embed.mul1")) return error.UnexpectedInkling2Tensor;
            const cb: core.exl3_format.Codebook = if (c.has("model.llm.embed.mcg")) .mcg else if (c.has("model.llm.embed.mul1")) .mul1 else .inst3;
            const meta = nvfp4d.validateExl3EmbedMeta(tr.dtype, tr.shape[0..tr.rank], tr.bytes, svh.dtype, svh.shape[0..svh.rank], svh.bytes, suh.dtype, suh.shape[0..suh.rank], suh.bytes, 201024, 2304, cb) catch return error.UnexpectedInkling2Tensor;
            w.embed = tr;
            w.embed_quant = .{ .kind = .exl3, .aux0 = svh, .aux1 = suh, .halves = meta.halves, .codebook = meta.codebook };
        },
        .exl3_ring => {
            const tr = try c.get("model.llm.embed.trellis");
            const signs = try get(c, "model.llm.embed.signs", .{}, .f16, &.{ 9, 256 });
            if (tr.dtype != .i16 or tr.rank != 2 or tr.shape[0] != 201024 or tr.shape[1] % 9 != 0) return error.UnexpectedInkling2Tensor;
            const gwords = tr.shape[1] / 9;
            if (gwords < 17 or (gwords - 1) % 16 != 0) return error.UnexpectedInkling2Tensor;
            const k_bits: u32 = @intCast((gwords - 1) / 16);
            w.embed = tr;
            w.embed_quant = .{ .kind = .exl3_ring, .aux0 = signs, .aux1 = tr, .halves = k_bits, .codebook = 2 };
        },
    }
    w.embed_norm = try get(c, "model.llm.embed_norm.weight", .{}, .bf16, &.{2304});
    w.norm = try get(c, "model.llm.norm.weight", .{}, .bf16, &.{2304});
    if (fmt.exl3_unembed) {
        const tr = try c.get("model.llm.unembed.trellis");
        const padded_vocab = tr.shape[1] * 16;
        w.unembed_exl3 = try exl3_env.matrixByPrefix(c, a, "model.llm.unembed", 2304, padded_vocab);
        w.unembed = tr;
    } else {
        w.unembed = try get(c, "model.llm.unembed.weight", .{}, if (fmt.fp8_unembed) .f8_e4m3 else .bf16, &.{ 201024, 2304 });
        w.unembed_scale = if (fmt.fp8_unembed) try getFp8Scale(c, "model.llm.unembed.weight_scale_inv", .{}, 201024, 2304) else null;
    }
    const attn_dtype: ck.DType = if (fmt.fp8_attn) .f8_e4m3 else .bf16;
    w.output_query = try get(c, "model.llm.attn_res.output_query", .{}, .f32, &.{2304});
    w.cross_queries = try get(c, "model.llm.middle_cycle_cross_pass_queries", .{}, .f32, &.{ 24, 2304 });
    w.cross_kv_queries = try get(c, "model.llm.middle_cycle_cross_pass_kv_queries", .{}, .f32, &.{ 24, 2304 });
    for (&w.attn_queries, 0..) |*q, i| {
        const global = cfg.isGlobal(@intCast(i + 1));
        const dims: []const usize = if (global) &.{ 3, 2304 } else &.{2304};
        q.* = try get(c, "model.llm.attn_res.attn_queries.{d}", .{i}, .f32, dims);
    }
    for (&w.mlp_queries, 0..) |*q, i| q.* = try get(c, "model.llm.attn_res.mlp_queries.{d}", .{i}, .f32, &.{2304});
    for (&w.layers, 0..) |*l, i| {
        const layer: u32 = @intCast(i);
        const p = wp.at(layer);
        const global = p.kind == .global;
        const q_width: usize = @as(usize, p.heads.q) * p.heads.dim;
        const local_norm = if (!global) try get(c, "model.llm.layers.{d}.attn_norm.weight", .{layer}, .bf16, &.{2304}) else undefined;
        const attn_names = [_][]const u8{ "wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud" };
        const attn_kn = [_][2]usize{ .{ 2304, q_width }, .{ 2304, 1024 }, .{ 2304, 1024 }, .{ 2304, 384 }, .{ 2304, q_width }, .{ q_width, 2304 } };
        if (fmt.exl3_attn) {
            for (attn_names, attn_kn, 0..) |aname, kn, mi| {
                var pbuf: [192]u8 = undefined;
                const pref = try std.fmt.bufPrint(&pbuf, "model.llm.layers.{d}.attn.{s}", .{ layer, aname });
                w.attn_exl3[i][mi] = try exl3_env.matrixByPrefix(c, a, pref, kn[0], kn[1]);
            }
        }
        l.attn = .{
            .wq = if (fmt.exl3_attn) w.embed else try get(c, "model.llm.layers.{d}.attn.wq_du.weight", .{layer}, attn_dtype, &.{ q_width, 2304 }),
            .wk = if (fmt.exl3_attn) w.embed else try get(c, "model.llm.layers.{d}.attn.wk_dv.weight", .{layer}, attn_dtype, &.{ 1024, 2304 }),
            .wv = if (fmt.exl3_attn) w.embed else try get(c, "model.llm.layers.{d}.attn.wv_dv.weight", .{layer}, attn_dtype, &.{ 1024, 2304 }),
            .wr = if (fmt.exl3_attn) w.embed else try get(c, "model.llm.layers.{d}.attn.wr_du.weight", .{layer}, attn_dtype, &.{ 384, 2304 }),
            .wo = if (fmt.exl3_attn) w.embed else try get(c, "model.llm.layers.{d}.attn.wo_ud.weight", .{layer}, attn_dtype, &.{ 2304, q_width }),
            .gate = if (fmt.exl3_attn) w.embed else try get(c, "model.llm.layers.{d}.attn.gate_attn.weight", .{layer}, attn_dtype, &.{ q_width, 2304 }),
            .sink = try getBf16OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{layer}, &.{ 24, 2304 }),
            .q_scale = try getBf16OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{layer}, &.{ 24, 128 }),
            .rel_scale = try getBf16OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{layer}, &.{ 24, 16 }),
            .rel_projection = try getBf16OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{layer}, &.{ 16, p.extent }),
            .k_conv = try loadConv(gpa, device, &w.owned_bufs, c, layer, "k", global),
            .v_conv = try loadConv(gpa, device, &w.owned_bufs, c, layer, "v", global),
            .q_norm = if (global) try get(c, "model.llm.layers.{d}.q_input_norm.weight", .{layer}, .bf16, &.{2304}) else local_norm,
            .k_norm = if (global) try get(c, "model.llm.layers.{d}.k_input_norm.weight", .{layer}, .bf16, &.{2304}) else local_norm,
            .v_norm = if (global) try get(c, "model.llm.layers.{d}.v_input_norm.weight", .{layer}, .bf16, &.{2304}) else local_norm,
        };
        if (fmt.fp8_attn) {
            const attn_dims = [_][2]usize{ .{ q_width, 2304 }, .{ 1024, 2304 }, .{ 1024, 2304 }, .{ 384, 2304 }, .{ q_width, 2304 }, .{ 2304, q_width } };
            for (fp8d.attn_names, attn_dims, 0..) |aname, d, mi| {
                w.attn_scales[i][mi] = try getFp8Scale(c, "model.llm.layers.{d}.attn.{s}.weight_scale_inv", .{ layer, aname }, d[0], d[1]);
            }
        }
        l.attn_conv = try getBf16OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.attn_sconv.weight", .{layer}, &.{ 2304, 1, 4 });
        l.mlp_norm = try get(c, "model.llm.layers.{d}.mlp_norm.weight", .{layer}, .bf16, &.{2304});
        l.mlp_conv = try getBf16OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.mlp_sconv.weight", .{layer}, &.{ 2304, 1, 4 });
        l.router_weight = try getBf16OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.mlp.gate.weight", .{layer}, &.{ 128, 2304 });
        l.router_bias = try getF32OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.mlp.gate.bias", .{layer}, &.{128});
        l.gu = try matrix(c, layer, "w13", p.precision, 2304, 2304);
        l.down = try matrix(c, layer, "w2", p.precision, 2304, 1152);
        l.controllers = null;
        if (config.text.loop) |lp| if (layer >= lp.core_start and layer < lp.core_end) {
            var controllers: [4]Controller = undefined;
            inline for (.{ "attn", "k", "v", "mlp" }, 0..) |role, j| controllers[j] = .{
                .down = try getBf16OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.controllers." ++ role ++ ".down_weight", .{layer}, &.{ 64, 4608 }),
                .forget = try getBf16OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.controllers." ++ role ++ ".forget_weight", .{layer}, &.{ 2304, 64 }),
                .gain = try getBf16OrF16(gpa, device, &w.owned_bufs, c, "model.llm.layers.{d}.controllers." ++ role ++ ".gain_weight", .{layer}, &.{ 2304, 64 }),
            };
            l.controllers = controllers;
        };
    }
    return w;
}
