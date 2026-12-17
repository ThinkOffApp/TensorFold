//! Dense graph operations on one Metal inference session; all layer arithmetic stays on the device.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
const warm = @import("gpu_warm.zig");
/// TF_QWEN4_RESIDENT_Q4=1: the resident matrices are 4-bit codes (device_weights.zig residentBits).
fn residentFour() bool {
    const v = std.c.getenv("TF_QWEN4_RESIDENT_Q4") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}
pub fn Gpu(comptime M: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Projection = core.weight_only_metal_adapter(core.weight_only, M);
    const Activation = core.hc_activation_metal_adapter(core.hc_activation, M);
    const Pointwise = core.hc_pointwise_metal_adapter(core.hc_pointwise, M);
    const Hc = @import("metal_hc.zig").Kernels(M);
    const Gdn = @import("metal_gdn.zig").Kernels(M);
    const Attention = @import("metal_attention.zig").Kernels(M);
    const Ple = @import("metal_ple.zig").Kernels(M);
    const Moe = @import("metal_glue.zig").Kernels(M);
    const Experts = @import("metal_moe.zig").Kernels(M);
    const Fused = @import("metal_fused.zig").Kernels(M);
    const tg32 = @import("metal_tg32.zig");
    const Tg32 = tg32.Kernels(M);
    const staged = @hasDecl(M, "counters") and @hasDecl(M, "CommandSession");
    const Stages = if (staged) @import("gpu_stages.zig").Metal(M) else void;
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const kind: @import("native_admission.zig").Backend = .metal;
        backend: *B,
        c: *const cfg.Config,
        rounding: core.hc_pointwise.Rounding,
        projection: ?Projection.Kernels = null,
        activation: ?Activation.Kernels = null,
        pointwise: ?Pointwise.Kernels = null,
        hc: ?Hc = null,
        gdn: ?Gdn = null,
        attention: ?Attention = null,
        lexical: ?Ple = null,
        moe: ?Moe = null,
        experts: ?Experts = null,
        /// The decode fusions (metal_fused.zig); null with TF_QWEN4_FUSED=0.
        fused: ?Fused = null,
        /// The projections on threadgroups of one simdgroup (metal_tg32.zig): loaded with TF_QWEN4_TG32 or for
        /// TF_QWEN4_GPU_BW_STATE's rows, used only where a TF_QWEN4_TG32 bit says so.
        narrow: ?Tg32 = null,
        rope: ?M.Buffer = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        gdn_last_only: bool = false,
        /// 2 while a forward of two rows is a decode token and the token drafted after it (mtp_gpu.zig): such a
        /// forward takes the kernels made for that pair. 1: two rows are a prompt's.
        decode_rows: usize = 1,
        ple_last_only: bool = false,
        /// The expert cache's host gate (pipelined demand): the GPU signals it after a route and waits on it before
        /// the experts read their slots.
        gate: ?M.SharedEvent = null,
        /// Set by the command buffer of each early expert pass at its end (TF_QWEN4_EXPERT_SPLIT with a filler).
        early: ?M.SharedEvent = null,
        /// TF_QWEN4_EXPERT_FORECAST_SRC=1: the mixer's predicted picks, a row a layer, and the event their buffer sets.
        ahead: ?struct { picks: M.Buffer, told: M.SharedEvent } = null,
        mps_scratch: ?M.Buffer = null,
        pub fn load(a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem, rounding: core.hc_pointwise.Rounding) !Self {
            const session = b.commands orelse return error.Qwen4CommandSessionMissing;
            if (comptime staged) if (@TypeOf(session) == *M.CommandSession) Stages.init(session, b.device);
            const g = try @import("native_admission.zig").check(c, .metal, p);
            var out: Self = .{ .backend = b, .c = c, .rounding = rounding };
            errdefer out.drop();
            const body = @embedFile("../../../kernels/metal/core/weight_only.h");
            const hc_body = @embedFile("../../../kernels/metal/core/hc_activation.h");
            const projection_text = try Projection.source(a, body, @embedFile("../../../kernels/metal/core/weight_only.metal"), false);
            defer a.free(projection_text);
            out.projection = try Projection.Kernels.load(b.device, projection_text, false);
            if (comptime staged) @import("gpu_bw_probe.zig").run(M, b.device);
            const activation_text = try Activation.source(a, body, hc_body, @embedFile("../../../kernels/metal/core/hc_activation.metal"), false);
            defer a.free(activation_text);
            out.activation = try Activation.Kernels.load(b.device, activation_text, false);
            const pointwise_text = try Pointwise.source(a, body, hc_body, @embedFile("../../../kernels/metal/core/hc_pointwise.metal"), false);
            defer a.free(pointwise_text);
            out.pointwise = try Pointwise.Kernels.load(b.device, pointwise_text, false);
            out.hc = try Hc.load(a, b.device, .{ .hidden = c.hidden, .streams = c.streams });
            if (@import("metal_fused.zig").enabled()) out.fused = try Fused.load(a, b.device, c.hidden, c.streams);
            // TF_QWEN4_RESIDENT_Q4 with TF_QWEN4_FUSED_Q4: the fused kernels over 4-bit codes too.
            if (out.fused) |*f| if (@import("metal_fused.zig").fourEnabled() and residentFour()) try f.loadFour(a);
            var linear = false;
            var has_indexed = false;
            for (c.kinds[0..c.layers]) |layer_kind| {
                linear = linear or layer_kind == .linear_attention;
                has_indexed = has_indexed or layer_kind == .indexed_attention;
            }
            if (linear) {
                const text = try @import("../flashnext/hybrid_sources.zig").Gdn.metal(a, @embedFile("../../../kernels/metal/decode/fn_gdn.metal"), @embedFile("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal"), c.key_heads, c.value_heads, c.gate == .sigmoid);
                defer a.free(text);
                out.gdn = try Gdn.load(b.device, text, c.key_heads, c.value_heads, if (c.gate == .silu) .silu else .sigmoid);
            }
            if (has_indexed) {
                out.attention = try Attention.load(a, b.device, g);
                const table = try a.alloc(f32, 3 + c.rotary / 2);
                defer a.free(table);
                try @import("rotary_table.zig").fill(c.theta, c.rotary, table);
                out.rope = try b.upload(std.mem.sliceAsBytes(table));
            }
            if (c.ple_count > 0) out.lexical = try Ple.load(a, b.device, c);
            if (c.routed()) {
                out.moe = try Moe.load(b.device);
                out.experts = try Experts.load(a, b.device);
                // TF_QWEN4_EXPERT_Q2 with the expert cache: its slots' 2-bit codes have kernels of their own
                if (@import("expert_env.zig").q2() and ((@import("expert_cache.zig").budget() catch null) != null)) try out.experts.?.loadQ2(a);
            }
            if (tg32.bits() != 0) out.narrow = try Tg32.load(a, b.device) else if (std.c.getenv("TF_QWEN4_GPU_BW_STATE") != null) out.narrow = Tg32.load(a, b.device) catch null;
            if (comptime staged) @import("gpu_bw_state.zig").run(M, b.device, out.projection.?.mlx8_wide, if (out.narrow) |k| k.mlx8 else null, if (out.experts) |*k| k else null);
            if (comptime @hasDecl(M, "ane_matmul")) {
                if (std.c.getenv("TF_WO_ANE_GEMM")) |v| if (!std.mem.eql(u8, std.mem.span(v), "0")) M.ane_matmul.warmUp();
            }
            return out;
        }
        fn drop(g: *Self) void {
            if (comptime staged) Stages.deinit();
            inline for (.{ "narrow", "fused", "experts", "moe", "lexical", "attention", "gdn", "hc", "pointwise", "activation", "projection" }) |field| if (@field(g, field)) |*k| k.deinit();
            if (g.rope) |b| g.backend.release(b);
            if (g.mps_scratch) |b| g.backend.release(b);
            if (g.ahead) |a| {
                a.told.deinit();
                g.backend.release(a.picks);
            }
            if (g.gate) |e| {
                warm.close();
                if (g.early) |x| x.deinit();
                e.deinit();
            }
            g.* = undefined;
        }
        pub fn close(g: *Self) !void {
            try g.backend.drain();
            g.drop();
        }
        pub fn deinitDrained(g: *Self) void {
            g.drop();
        }
        pub fn begin(g: *Self) !void {
            try g.backend.commands.?.begin();
        }
        pub fn submit(g: *Self) !void {
            warm.end(.idle);
            try g.backend.commands.?.submit();
        }
        pub fn discard(g: *Self) void {
            g.backend.commands.?.discard();
        }
        fn encoder(g: *Self) !M.ComputeEncoder {
            return (g.backend.commands orelse return error.Qwen4CommandSessionMissing).encoder();
        }
        fn view(comptime V: type, t: Tensor) !V {
            return .{ .buffer = t.buffer, .offset = t.offset, .len = try t.bytes() };
        }
        fn raw(comptime V: type, b: M.Buffer) V {
            return .{ .buffer = b, .len = b.length() };
        }
        fn rawOff(comptime V: type, b: M.Buffer, off: usize) V {
            return .{ .buffer = b, .offset = off, .len = b.length() - off };
        }
        pub fn project(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            if (comptime @hasDecl(M, "ane_matmul")) {
                const use_ane = x.rows >= 256 and (p.format == .mlx4 or p.format == .mlx8) and p.group == 64 and p.scale_kind == .bf16 and @rem(p.k, 64) == 0 and p.n >= 256 and p.k >= 256 and @as(usize, @intCast(p.n)) * @as(usize, @intCast(p.k)) >= 1024 * 1024 and blk_a: {
                    const raw_a = std.c.getenv("TF_WO_ANE_GEMM") orelse break :blk_a false;
                    break :blk_a !std.mem.eql(u8, std.mem.span(raw_a), "0");
                };
                if (use_ane and g.moe != null) {
                    const m_u: usize = x.rows;
                    const n_u: usize = @intCast(p.n);
                    const k_u: usize = @intCast(p.k);
                    if (M.ane_matmul.bucketM(m_u)) |m_pad| {
                        if (M.ane_matmul.prepare(g.backend.device, m_pad, n_u, k_u)) |prep| {
                            const moe = &g.moe.?;
                            const enc1 = try g.encoder();
                            if (moe.encodeBf16ToF16(enc1, x.buffer, x.offset, prep.x_buf, 0, m_u * k_u) and
                                moe.encodeDequantToF16(enc1, p.format == .mlx4, w.weight, w.scales, w.biases, prep.w_buf, 0, n_u, k_u))
                            {
                                try g.submit();
                                try g.backend.drain();
                                const ok = M.ane_matmul.execute(prep);
                                try g.begin();
                                if (ok) {
                                    const enc2 = try g.encoder();
                                    _ = moe.encodeF16ToBf16(enc2, prep.y_buf, 0, y.buffer, y.offset, m_u * n_u);
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            if (comptime @hasDecl(M, "mps_matmul")) {
                const use_mps = x.rows >= 256 and (p.format == .mlx4 or p.format == .mlx8) and p.group == 64 and p.scale_kind == .bf16 and @rem(p.k, 64) == 0 and p.n >= 256 and p.k >= 256 and blk_m: {
                    const raw_m = std.c.getenv("TF_WO_MPS_GEMM") orelse break :blk_m false;
                    break :blk_m !std.mem.eql(u8, std.mem.span(raw_m), "0");
                };
                if (use_mps and g.moe != null) {
                    const m_u: usize = x.rows;
                    const n_u: usize = @intCast(p.n);
                    const k_u: usize = @intCast(p.k);
                    const x_bytes = (m_u * k_u * 2 + 255) & ~@as(usize, 255);
                    const w_bytes = (n_u * k_u * 2 + 255) & ~@as(usize, 255);
                    const y_bytes = (m_u * n_u * 2 + 255) & ~@as(usize, 255);
                    const need = x_bytes + w_bytes + y_bytes;
                    if (g.mps_scratch == null or g.mps_scratch.?.length() < need) {
                        if (g.mps_scratch) |old| g.backend.release(old);
                        g.mps_scratch = try g.backend.allocate(need);
                    }
                    const sb = g.mps_scratch.?;
                    const moe = &g.moe.?;
                    const enc1 = try g.encoder();
                    if (moe.encodeBf16ToF16(enc1, x.buffer, x.offset, sb, 0, m_u * k_u) and
                        moe.encodeDequantToF16(enc1, p.format == .mlx4, w.weight, w.scales, w.biases, sb, x_bytes, n_u, k_u))
                    {
                        const cb = try (g.backend.commands orelse return error.Qwen4CommandSessionMissing).commandBufferForMps();
                        if (M.mps_matmul.encodeFp16TransposeRight(g.backend.device, cb, sb, 0, sb, x_bytes, sb, x_bytes + w_bytes, m_u, n_u, k_u)) {
                            const enc2 = try g.encoder();
                            _ = moe.encodeF16ToBf16(enc2, sb, x_bytes + w_bytes, y.buffer, y.offset, m_u * n_u);
                            return;
                        }
                    }
                }
            }
            if (tg32.bits() & 1 != 0) if (g.narrow) |*k| {
                if (try k.project(try g.encoder(), p, try view(Tg32.View, x), rawOff(Tg32.View, w.weight, w.w_offset), rawOff(Tg32.View, w.scales, w.s_offset), rawOff(Tg32.View, w.biases, w.b_offset), try view(Tg32.View, y), g.decode_rows >= 2)) return;
            };
            try g.projection.?.encode(try g.encoder(), p, try view(Projection.View, x), rawOff(Projection.View, w.weight, w.w_offset), rawOff(Projection.View, w.scales, w.s_offset), rawOff(Projection.View, w.biases, w.b_offset), try view(Projection.View, y));
        }
        /// Fused two-matrix ANE projection sharing x, writing [x.rows, n0+n1] directly into dst[:, dst_col..].
        pub fn projectPairStrided(g: *Self, w0: Model.Matrix, w1: Model.Matrix, x: Tensor, dst: Tensor, dst_col: usize) !bool {
            if (comptime !@hasDecl(M, "ane_matmul")) return false;
            const raw_a = std.c.getenv("TF_WO_ANE_GEMM") orelse return false;
            if (std.mem.eql(u8, std.mem.span(raw_a), "0")) return false;
            if (g.moe == null or x.rows < 256) return false;
            const p0 = w0.params;
            const p1 = w1.params;
            if (p0.k != p1.k or (p0.format != .mlx4 and p0.format != .mlx8) or (p1.format != .mlx4 and p1.format != .mlx8)) return false;
            if (p0.group != 64 or p1.group != 64 or p0.scale_kind != .bf16 or p1.scale_kind != .bf16 or @rem(p0.k, 64) != 0) return false;
            const m_u: usize = x.rows;
            const k_u: usize = @intCast(p0.k);
            const n0_u: usize = @intCast(p0.n);
            const n1_u: usize = @intCast(p1.n);
            const n_tot = n0_u + n1_u;
            if (n_tot > 16384 or n_tot * k_u < 1024 * 1024) return false;
            const m_pad = M.ane_matmul.bucketM(m_u) orelse return false;
            const prep = M.ane_matmul.prepare(g.backend.device, m_pad, n_tot, k_u) orelse return false;
            const moe = &g.moe.?;
            const enc1 = try g.encoder();
            if (!moe.encodeBf16ToF16(enc1, x.buffer, x.offset, prep.x_buf, 0, m_u * k_u)) return false;
            if (!moe.encodeDequantToF16(enc1, p0.format == .mlx4, w0.weight, w0.scales, w0.biases, prep.w_buf, 0, n0_u, k_u)) return false;
            if (!moe.encodeDequantToF16(enc1, p1.format == .mlx4, w1.weight, w1.scales, w1.biases, prep.w_buf, n0_u * k_u * 2, n1_u, k_u)) return false;
            try g.submit();
            try g.backend.drain();
            const ok = M.ane_matmul.execute(prep);
            try g.begin();
            if (!ok) return false;
            const enc2 = try g.encoder();
            return moe.encodeF16ToBf16Strided(enc2, prep.y_buf, 0, dst.buffer, dst.offset, m_u, n_tot, dst.width, dst_col);
        }
        /// Fused gate+up ANE projection + SwiGLU directly into bf16 act [x.rows, n].
        pub fn projectPairSwiglu(g: *Self, gate: Model.Matrix, up: Model.Matrix, x: Tensor, act: Tensor) !bool {
            if (comptime !@hasDecl(M, "ane_matmul")) return false;
            const raw_a = std.c.getenv("TF_WO_ANE_GEMM") orelse return false;
            if (std.mem.eql(u8, std.mem.span(raw_a), "0")) return false;
            if (g.moe == null or x.rows < 256) return false;
            const p0 = gate.params;
            const p1 = up.params;
            if (p0.k != p1.k or p0.n != p1.n or (p0.format != .mlx4 and p0.format != .mlx8) or (p1.format != .mlx4 and p1.format != .mlx8)) return false;
            if (p0.group != 64 or p1.group != 64 or p0.scale_kind != .bf16 or p1.scale_kind != .bf16 or @rem(p0.k, 64) != 0) return false;
            const m_u: usize = x.rows;
            const k_u: usize = @intCast(p0.k);
            const n_u: usize = @intCast(p0.n);
            const n_tot = 2 * n_u;
            if (n_tot > 16384 or n_tot * k_u < 1024 * 1024) return false;
            const m_pad = M.ane_matmul.bucketM(m_u) orelse return false;
            const prep = M.ane_matmul.prepare(g.backend.device, m_pad, n_tot, k_u) orelse return false;
            const moe = &g.moe.?;
            const enc1 = try g.encoder();
            if (!moe.encodeBf16ToF16(enc1, x.buffer, x.offset, prep.x_buf, 0, m_u * k_u)) return false;
            if (!moe.encodeDequantToF16(enc1, p0.format == .mlx4, gate.weight, gate.scales, gate.biases, prep.w_buf, 0, n_u, k_u)) return false;
            if (!moe.encodeDequantToF16(enc1, p1.format == .mlx4, up.weight, up.scales, up.biases, prep.w_buf, n_u * k_u * 2, n_u, k_u)) return false;
            try g.submit();
            try g.backend.drain();
            const ok = M.ane_matmul.execute(prep);
            try g.begin();
            if (!ok) return false;
            const enc2 = try g.encoder();
            return moe.encodeF16SwigluBf16(enc2, prep.y_buf, 0, act.buffer, act.offset, m_u, n_u);
        }
        pub fn hcNorm(g: *Self, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            const p: @import("hc_layout.zig").Call = .{ .rows = x.rows, .eps = eps };
            try g.hc.?.encode(try g.encoder(), .sum, p, &.{ try view(Hc.View, x), try view(Hc.View, sums) });
            try g.hc.?.encode(try g.encoder(), .norm, p, &.{ try view(Hc.View, x), try view(Hc.View, sums), raw(Hc.View, n.buffer), try view(Hc.View, y) });
        }
        /// Whether the hyper-connection down (and inject) projections and their activations run as one dispatch.
        pub fn fusesDownInject(g: *const Self, down: Model.Matrix, inject: ?Model.Matrix) bool {
            if (g.fused == null or g.trace != null) return false;
            return g.fused.?.downInjectFits(down.params, if (inject) |i| i.params else null);
        }
        /// low = hc activation(down . x); with `inject`, inj = hc injection(inject . x): one dispatch.
        pub fn hcDownInject(g: *Self, down: Model.Matrix, inject: ?Model.Matrix, x: Tensor, low: Tensor, inj: ?Tensor) !void {
            if (x.kind != .bf16 or x.width != down.params.k or low.rows != x.rows or low.width != down.params.n) return error.Qwen4ProjectionShape;
            if (inject) |i| if (inj == null or inj.?.rows != x.rows or inj.?.width != i.params.n) return error.Qwen4ProjectionShape;
            const FV = Fused.View;
            try g.fused.?.encodeDownInject(try g.encoder(), x.rows, try view(FV, x), raw(FV, down.weight), raw(FV, down.scales), raw(FV, down.biases), down.params, try view(FV, low), if (inject) |i| raw(FV, i.weight) else null, if (inject) |i| i.params else null, if (inj) |t| try view(FV, t) else null);
        }
        /// The branch writeback (when given) into h in place, then the stream sums and the normed rows: one dispatch.
        pub fn hcWbNorm(g: *Self, n: Model.Norm, h: Tensor, branch: ?Tensor, injection: ?Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            const FV = Fused.View;
            try g.fused.?.encodeWbNorm(try g.encoder(), h.rows, try view(FV, h), if (branch) |b| try view(FV, b) else null, if (injection) |i| try view(FV, i) else null, raw(FV, n.buffer), try view(FV, sums), try view(FV, y), eps, g.rounding == .hf);
        }
        pub fn fusesUpMix(g: *const Self, up: Model.Matrix) bool {
            return g.fused != null and g.trace == null and g.fused.?.upMixFits(up.params);
        }
        /// mixed = hc mix(up . low, normed): one dispatch.
        pub fn hcUpMix(g: *Self, up: Model.Matrix, low: Tensor, normed: Tensor, mixed: Tensor) !void {
            if (low.kind != .bf16 or low.width != up.params.k or normed.rows != low.rows or mixed.rows != low.rows or mixed.width != g.c.hidden) return error.Qwen4ProjectionShape;
            const FV = Fused.View;
            try g.fused.?.encodeUpMix(try g.encoder(), low.rows, try view(FV, low), raw(FV, up.weight), raw(FV, up.scales), raw(FV, up.biases), up.params, try view(FV, normed), try view(FV, mixed));
        }
        pub fn fusesGateUp(g: *const Self, gate: Model.Matrix, up: Model.Matrix) bool {
            return g.fused != null and g.trace == null and g.fused.?.gateUpFits(gate.params, up.params);
        }
        /// act = bf16(silu(gate . x) * (up . x)): one dispatch.
        pub fn gateUpAct(g: *Self, gate: Model.Matrix, up: Model.Matrix, x: Tensor, act: Tensor) !void {
            if (x.kind != .bf16 or x.width != gate.params.k or act.rows != x.rows or act.width != gate.params.n) return error.Qwen4ProjectionShape;
            const FV = Fused.View;
            try g.fused.?.encodeGateUpAct(try g.encoder(), x.rows, try view(FV, x), gate.params, raw(FV, gate.weight), raw(FV, gate.scales), raw(FV, gate.biases), up.params, raw(FV, up.weight), raw(FV, up.scales), raw(FV, up.biases), try view(FV, act));
        }
        /// routerLogits for this layer's router and the next layer's into logits rows [0, rows) and [rows, 2 rows).
        pub fn routerPair(g: *Self, router: Model.Matrix, gate: Model.Matrix, router2: Model.Matrix, gate2: Model.Matrix, x: Tensor, logits: Tensor) !void {
            for ([_]Model.Matrix{ router, gate, router2, gate2 }) |m| if (m.params.format != .bf16) return error.Qwen4RouterFormat;
            if (gate.params.n != 1 or gate2.params.n != 1 or router2.params.n != router.params.n) return error.Qwen4RouterFormat;
            const experts: usize = @intCast(router.params.n);
            if (x.kind != .bf16 or x.width != router.params.k or x.width != router2.params.k or logits.kind != .f32 or logits.rows != 2 * x.rows or logits.width != experts + 1) return error.Qwen4RoutedShape;
            const FV = Fused.View;
            try g.fused.?.encodeRouterPair(try g.encoder(), x.rows, x.width, experts, try view(FV, x), raw(FV, router.weight), raw(FV, gate.weight), raw(FV, router2.weight), raw(FV, gate2.weight), try view(FV, logits));
        }
        pub fn hcActivation(g: *Self, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
            try g.activation.?.encode(try g.encoder(), .{ .rows = @intCast(x.rows), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) }, try view(Activation.View, x), try view(Activation.View, y));
        }
        pub fn hcMix(g: *Self, up: Tensor, x: Tensor, y: Tensor, _: Tensor) !void {
            try g.hc.?.encode(try g.encoder(), .mix, .{ .rows = x.rows }, &.{ try view(Hc.View, up), try view(Hc.View, x), try view(Hc.View, y) });
        }
        pub fn writeback(g: *Self, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
            const p: core.hc_pointwise.Params = .{ .rows = @intCast(x.rows), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding };
            try g.pointwise.?.encode(try g.encoder(), p, .{ try view(Pointwise.View, x), try view(Pointwise.View, branch), try view(Pointwise.View, injection), try view(Pointwise.View, y) });
        }
        pub fn copyStridedBf16(g: *Self, src: Tensor, dst: Tensor, dst_col: usize) !bool {
            if (g.moe == null) return false;
            return try g.moe.?.encodeCopyStridedBf16(try g.encoder(), src.rows, src.width, dst.width, dst_col, try view(Moe.View, src), try view(Moe.View, dst));
        }
        /// The host's copy of a tensor: submits and drains the queued work, then opens a new command buffer.
        pub fn read(g: *Self, t: Tensor, out: []u8) !void {
            const n = try t.bytes();
            if (out.len != n) return error.Qwen4ReadShape;
            try g.submit();
            try g.backend.drain();
            @memcpy(out, t.buffer.contents()[t.offset..][0..n]);
            try g.begin();
        }
        /// The work so far ends by setting the gate to `reached` and is submitted; a new command buffer opens.
        /// Returns the gate for the host side.
        pub fn gateSignal(g: *Self, reached: u64) !M.SharedEvent {
            const s = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
            if (g.gate == null) {
                g.gate = try g.backend.device.sharedEvent();
                g.early = try g.backend.device.sharedEvent();
                warm.open(M, g.backend.device, @import("expert_gate.zig").Gate.of(M.SharedEvent, g.early.?));
            }
            const ev = g.gate.?;
            if (s.encoding) |e| {
                e.end();
                s.encoding = null;
            }
            (s.active orelse return error.MetalCommandMissing).signal(ev, reached);
            warm.end(.idle);
            try s.submit();
            try s.begin();
            @import("gpu_stages.zig").cut(.route);
            return ev;
        }
        /// Ends the command buffer after a layer's early expert pass (TF_QWEN4_EXPERT_SPLIT) and begins the next.
        /// With a keep-warm filler the buffer's end sets the early event to `reached`, which the filler waits for.
        pub fn earlyCut(g: *Self, reached: u64) !void {
            const s = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
            if (warm.filling()) if (g.early) |ev| {
                if (s.encoding) |e| {
                    e.end();
                    s.encoding = null;
                }
                (s.active orelse return error.MetalCommandMissing).signal(ev, reached);
            };
            try g.submit();
            @import("expert_lat.zig").early();
            try g.begin();
            @import("gpu_stages.zig").cut(.early);
        }
        /// Where `layer`'s read-ahead prediction goes (`width` ids or logits, the same for every layer): a buffer of
        /// its own, because the kernels behind the gate reuse scratch and the host reads it after the gate is set.
        pub fn aheadPicks(g: *Self, layer: usize, width: usize, rows: usize) !Tensor {
            const max_rows = @max(@as(usize, 2), g.decode_rows);
            if (rows == 0 or rows > max_rows) return error.Qwen4RoutedShape;
            if (g.ahead == null) {
                const picks = try g.backend.allocate(g.c.layers * max_rows * width * 4);
                errdefer g.backend.release(picks);
                g.ahead = .{ .picks = picks, .told = try g.backend.device.sharedEvent() };
            }
            return .{ .buffer = g.ahead.?.picks, .offset = layer * max_rows * width * 4, .rows = rows, .width = width, .kind = .f32 };
        }
        /// The work so far made a prediction: its event is set to `reached` there. `own` ends the command buffer with
        /// it and begins the next; else the buffer goes on (TF_QWEN4_EXPERT_AHEAD_JOIN).
        pub fn aheadCut(g: *Self, reached: u64, own: bool) !void {
            const s = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
            const ev = (g.ahead orelse return error.Qwen4GateMissing).told;
            if (s.encoding) |e| {
                e.end();
                s.encoding = null;
            }
            (s.active orelse return error.MetalCommandMissing).signal(ev, reached);
            if (!own) return;
            try g.submit();
            @import("expert_lat.zig").ahead();
            try g.begin();
            @import("gpu_stages.zig").cut(.ahead);
        }
        /// See the command session's `sideBySide`.
        pub fn side(g: *Self, on: bool) void {
            if (g.backend.commands) |s| s.sideBySide(on);
        }
        /// The work encoded after this waits until the host sets the gate to `resume_at`.
        pub fn gateWait(g: *Self, resume_at: u64) !void {
            const s = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
            if (s.encoding) |e| {
                e.end();
                s.encoding = null;
            }
            (s.active orelse return error.MetalCommandMissing).waitFor(g.gate orelse return error.Qwen4GateMissing, resume_at);
            @import("gpu_stages.zig").cut(.gate);
        }
        /// Submits and drains the queued work, then opens a new command buffer.
        pub fn sync(g: *Self) !void {
            try g.submit();
            try g.backend.drain();
            try g.begin();
        }
        pub fn moeCombine(g: *Self, ys: Tensor, weights: Tensor, out: Tensor, slots: usize) !void {
            try g.moe.?.encode(try g.encoder(), out.rows, out.width, slots, try view(Moe.View, ys), try view(Moe.View, weights), try view(Moe.View, out));
        }
        /// fp32 router logits [rows, experts + 1], the shared gate's logit last (bf16 router and gate rows).
        pub fn routerLogits(g: *Self, router: Model.Matrix, gate: Model.Matrix, x: Tensor, logits: Tensor) !void {
            if (router.params.format != .bf16 or gate.params.format != .bf16 or gate.params.n != 1) return error.Qwen4RouterFormat;
            const experts: usize = @intCast(router.params.n);
            if (x.kind != .bf16 or x.width != router.params.k or logits.kind != .f32 or logits.rows != x.rows or logits.width != experts + 1) return error.Qwen4RoutedShape;
            try g.moe.?.encodeRouter(try g.encoder(), x.rows, x.width, experts, try view(Moe.View, x), raw(Moe.View, router.weight), raw(Moe.View, gate.weight), try view(Moe.View, logits));
        }
        /// Picks [rows, topk + 1] (slot topk holds the sentinel id `experts`) and their weights, CUDA route semantics.
        pub fn moeRoute(g: *Self, logits: Tensor, pick: Tensor, weight: Tensor, experts: usize, topk: usize) !void {
            if (logits.width != experts + 1 or pick.rows != logits.rows or pick.width != topk + 1 or weight.rows != logits.rows or weight.width != topk + 1) return error.Qwen4RoutedShape;
            try g.experts.?.encodeRoute(try g.encoder(), .{ .buffer = logits.buffer, .offset = logits.offset }, .{ .buffer = pick.buffer, .offset = pick.offset }, .{ .buffer = weight.buffer, .offset = weight.offset }, logits.rows, .{ .experts = @intCast(experts), .topk = @intCast(topk), .ld = @intCast(experts + 1), .has_shared_gate = 1 });
        }
        /// out[slot] = pool[ids[slot]] . x[slot / repeat]; an unmapped id writes zeros. The map starts at `map_offset`.
        pub fn moeExperts(g: *Self, pool: Model.Pool, slot_map: M.Buffer, map_offset: usize, x: Tensor, ids: Tensor, out: Tensor, repeat: usize) !void {
            return g.moeExpertsKeep(pool, slot_map, map_offset, x, ids, out, repeat, false);
        }
        /// The same; with `keep` an unmapped id leaves its rows of `out` as they are (the expert split's late pass).
        pub fn moeExpertsKeep(g: *Self, pool: Model.Pool, slot_map: M.Buffer, map_offset: usize, x: Tensor, ids: Tensor, out: Tensor, repeat: usize, keep: bool) !void {
            const slots = out.rows;
            if (x.kind != .bf16 or out.kind != .bf16 or x.width != pool.k or out.width != pool.n or repeat == 0 or x.rows * repeat < slots or try ids.bytes() < slots * 4) return error.Qwen4RoutedShape;
            const args: @import("metal_moe.zig").ExpertsArgs = .{ .slots = @intCast(slots), .n = @intCast(pool.n), .k = @intCast(pool.k), .group = 64, .repeat = @intCast(repeat), .use_map = 1, .use_gs_buf = 1, .keep = @intFromBool(keep), .w_stride_bytes = pool.w_stride, .s_stride_bytes = pool.s_stride };
            try g.experts.?.encodeExpertsOf(try g.encoder(), .{ .buffer = x.buffer, .offset = x.offset }, .{ .buffer = pool.weight, .offset = pool.w_offset }, .{ .buffer = pool.scales, .offset = pool.s_offset }, .{ .buffer = pool.globals }, .{ .buffer = ids.buffer, .offset = ids.offset }, .{ .buffer = slot_map, .offset = map_offset }, .{ .buffer = out.buffer, .offset = out.offset }, args, g.decode_rows < 2 or slots > g.decode_rows * (g.c.top_k + 1), pool.q2);
        }
        /// The expert gate and up of 2-bit slots in one dispatch (TF_QWEN4_Q2_WIDE=3, qwen4_q2_experts_wide), with
        /// moeExpertsKeep's semantics for each; false (nothing encoded) where that kernel does not apply.
        pub fn moeExpertsPair(g: *Self, gate: Model.Pool, up: Model.Pool, slot_map: M.Buffer, map_offset: usize, x: Tensor, ids: Tensor, gate_out: Tensor, up_out: Tensor, repeat: usize, keep: bool) !bool {
            const Moe2 = @import("metal_moe.zig");
            if (Moe2.q2Wide() & 3 != 3 or !gate.q2 or !up.q2) return false;
            const slots = gate_out.rows;
            if (slots > 10 and !(g.decode_rows >= 2 and slots <= g.decode_rows * (g.c.top_k + 1))) return false; // the grouped form's slots
            if (gate.n != up.n or gate.k != up.k or gate.w_stride != up.w_stride or gate.s_stride != up.s_stride or up_out.rows != slots) return false;
            if (x.kind != .bf16 or gate_out.kind != .bf16 or up_out.kind != .bf16 or x.width != gate.k or gate_out.width != gate.n or up_out.width != gate.n or repeat == 0 or x.rows * repeat < slots or try ids.bytes() < slots * 4) return error.Qwen4RoutedShape;
            const args: Moe2.ExpertsArgs = .{ .slots = @intCast(slots), .n = @intCast(gate.n), .k = @intCast(gate.k), .group = 64, .repeat = @intCast(repeat), .use_map = 1, .use_gs_buf = 1, .keep = @intFromBool(keep), .w_stride_bytes = gate.w_stride, .s_stride_bytes = gate.s_stride };
            const K = Experts;
            const xb: K.Buf = .{ .buffer = x.buffer, .offset = x.offset };
            const a: K.Projection = .{ .w = .{ .buffer = gate.weight, .offset = gate.w_offset }, .s = .{ .buffer = gate.scales, .offset = gate.s_offset }, .gs = .{ .buffer = gate.globals }, .out = .{ .buffer = gate_out.buffer, .offset = gate_out.offset } };
            const b: K.Projection = .{ .w = .{ .buffer = up.weight, .offset = up.w_offset }, .s = .{ .buffer = up.scales, .offset = up.s_offset }, .gs = .{ .buffer = up.globals }, .out = .{ .buffer = up_out.buffer, .offset = up_out.offset } };
            if (!K.wideFits(args, xb, a.w, a.s) or !K.wideFits(args, xb, b.w, b.s)) return false;
            const k = &(g.experts orelse return false);
            if (k.q2 == null) return false;
            k.encodeWide(try g.encoder(), xb, a, b, .{ .buffer = ids.buffer, .offset = ids.offset }, .{ .buffer = slot_map, .offset = map_offset }, args);
            return true;
        }
        /// out = bf16(fma chain over the topk expert slots, then the shared expert already in `out`).
        pub fn moeCombineShared(g: *Self, ys: Tensor, weight: Tensor, out: Tensor, topk: usize) !void {
            if (ys.rows != out.rows * (topk + 1) or ys.width != out.width or weight.rows != out.rows or weight.width != topk + 1) return error.Qwen4RoutedShape;
            try g.experts.?.encodeCombine(try g.encoder(), .{ .buffer = ys.buffer, .offset = ys.offset }, .{ .buffer = weight.buffer, .offset = weight.offset }, .{ .buffer = out.buffer, .offset = out.offset }, out.rows, .{ .hidden = @intCast(out.width), .topk = @intCast(topk), .shared_in_out = 1 });
        }
        /// Bit-exact fusion of moeCombineShared + branch writeback into h.
        pub fn moeCombineWriteback(g: *Self, ys: Tensor, weight: Tensor, shared: Tensor, inj: Tensor, h: Tensor, topk: usize) !void {
            if (ys.rows != shared.rows * (topk + 1) or ys.width != shared.width or weight.rows != shared.rows or weight.width != topk + 1 or h.rows != shared.rows or h.width != g.c.wide() or inj.rows != shared.rows or inj.width != g.c.streams) return error.Qwen4RoutedShape;
            try g.experts.?.encodeCombineWriteback(
                try g.encoder(),
                .{ .buffer = ys.buffer, .offset = ys.offset },
                .{ .buffer = weight.buffer, .offset = weight.offset },
                .{ .buffer = shared.buffer, .offset = shared.offset },
                .{ .buffer = inj.buffer, .offset = inj.offset },
                .{ .buffer = h.buffer, .offset = h.offset },
                shared.rows,
                .{ .hidden = @intCast(shared.width), .topk = @intCast(topk), .streams = @intCast(g.c.streams), .round_mid = @intFromEnum(g.rounding) },
            );
        }
        pub fn hasMoeSgGemm(g: *const Self) bool {
            return if (g.experts) |ex| ex.hasSgGemm() else false;
        }
        pub const MoeAneJob = if (@hasDecl(M, "ane_matmul")) M.ane_matmul.MoeJob else struct { eid: u32, count: u32, rows: []const u32, out_idx: []const u32 };
        pub fn runMoeAneJobs(g: *Self, pools: Model.Pools, mix_all: Tensor, ys_all: Tensor, jobs: []const MoeAneJob, m_tile: usize) bool {
            if (comptime !@hasDecl(M, "ane_matmul")) return false;
            _ = g;
            const gate = pools.gate;
            const up = pools.up;
            const down = pools.down;
            const mix_ptr: [*]const u16 = @ptrCast(@alignCast(mix_all.buffer.contents() + mix_all.offset));
            const ys_ptr: [*]u16 = @ptrCast(@alignCast(ys_all.buffer.contents() + ys_all.offset));
            const map_ptr: [*]const u32 = @ptrCast(@alignCast(pools.slot_map.contents() + pools.map_offset));
            return M.ane_matmul.runMoeJobs(
                jobs,
                m_tile,
                gate.k,
                gate.n,
                mix_ptr,
                ys_ptr,
                map_ptr,
                .{ .w = gate.weight.contents() + gate.w_offset, .s = gate.scales.contents() + gate.s_offset, .gs = @ptrCast(@alignCast(gate.globals.contents())), .w_stride = gate.w_stride, .s_stride = gate.s_stride, .q2 = gate.q2 },
                .{ .w = up.weight.contents() + up.w_offset, .s = up.scales.contents() + up.s_offset, .gs = @ptrCast(@alignCast(up.globals.contents())), .w_stride = up.w_stride, .s_stride = up.s_stride, .q2 = up.q2 },
                .{ .w = down.weight.contents() + down.w_offset, .s = down.scales.contents() + down.s_offset, .gs = @ptrCast(@alignCast(down.globals.contents())), .w_stride = down.w_stride, .s_stride = down.s_stride, .q2 = down.q2 },
            );
        }
        pub fn moeExpertsGateUpActSg(g: *Self, pools: Model.Pools, x: Tensor, tiles: M.Buffer, tiles_offset: usize, n_tiles: usize, act: Tensor) !void {
            const gate = pools.gate;
            const up = pools.up;
            if (x.kind != .bf16 or act.kind != .bf16 or x.width != gate.k or act.width != gate.n or gate.q2 != up.q2) return error.Qwen4RoutedShape;
            const args: @import("metal_moe.zig").GateUpSgArgs = .{
                .n_tiles = @intCast(n_tiles),
                .n = @intCast(gate.n),
                .k = @intCast(gate.k),
                .use_map = 1,
                .use_gs_buf = 1,
                .wg_stride = gate.w_stride,
                .sg_stride = gate.s_stride,
                .wu_stride = up.w_stride,
                .su_stride = up.s_stride,
            };
            try g.experts.?.encodeGateUpSg(
                try g.encoder(),
                .{ .buffer = x.buffer, .offset = x.offset },
                .{ .buffer = gate.weight, .offset = gate.w_offset },
                .{ .buffer = gate.scales, .offset = gate.s_offset },
                .{ .buffer = gate.globals },
                .{ .buffer = up.weight, .offset = up.w_offset },
                .{ .buffer = up.scales, .offset = up.s_offset },
                .{ .buffer = up.globals },
                .{ .buffer = tiles, .offset = tiles_offset },
                .{ .buffer = pools.slot_map, .offset = pools.map_offset },
                .{ .buffer = act.buffer, .offset = act.offset },
                args,
                gate.q2,
            );
        }
        pub fn moeExpertsDownSg(g: *Self, pools: Model.Pools, act: Tensor, tiles: M.Buffer, tiles_offset: usize, n_tiles: usize, ys: Tensor) !void {
            const down = pools.down;
            if (act.kind != .bf16 or ys.kind != .bf16 or act.width != down.k or ys.width != down.n) return error.Qwen4RoutedShape;
            const args: @import("metal_moe.zig").DownSgArgs = .{
                .n_tiles = @intCast(n_tiles),
                .n = @intCast(down.n),
                .k = @intCast(down.k),
                .use_map = 1,
                .use_gs_buf = 1,
                .w_stride = down.w_stride,
                .s_stride = down.s_stride,
            };
            try g.experts.?.encodeDownSg(
                try g.encoder(),
                .{ .buffer = act.buffer, .offset = act.offset },
                .{ .buffer = down.weight, .offset = down.w_offset },
                .{ .buffer = down.scales, .offset = down.s_offset },
                .{ .buffer = down.globals },
                .{ .buffer = tiles, .offset = tiles_offset },
                .{ .buffer = pools.slot_map, .offset = pools.map_offset },
                .{ .buffer = ys.buffer, .offset = ys.offset },
                args,
                down.q2,
            );
        }
        pub fn swiglu(g: *Self, gate: Tensor, up: Tensor, y: Tensor) !void {
            try g.hc.?.encode(try g.encoder(), .act, .{ .rows = gate.rows, .width = gate.width }, &.{ try view(Hc.View, gate), try view(Hc.View, up), try view(Hc.View, y) });
        }
        fn stateView(comptime V: type, v: anytype) V {
            return .{ .buffer = v.buffer, .offset = v.offset, .len = v.len };
        }
        fn note(g: *Self, layer: usize, scope: []const u8, node: []const u8, v: anytype, rows: usize, width: usize, element: @import("node_trace.zig").Kind, first: usize) !void {
            const sink = g.trace orelse return;
            var key: [192]u8 = undefined;
            try sink.view(try @import("node_trace.zig").label(&key, layer, scope, node), v, rows, width, element, first);
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, _: Tensor) !void {
            const l = state.layout.layers[layer];
            const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = state.rowStride(), .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16), .last_only = g.gdn_last_only and g.trace == null and x.rows > 1, .collapse = state.collapsed() };
            try g.gdn.?.encode(try g.encoder(), p, .{
                try view(Gdn.View, x),                               stateView(Gdn.View, try state.current(l.conv)), stateView(Gdn.View, try state.current(l.recurrent)),
                raw(Gdn.View, w.conv),                               raw(Gdn.View, w.alog),                          raw(Gdn.View, w.dt),
                raw(Gdn.View, w.norm.buffer),                        try view(Gdn.View, y),                          stateView(Gdn.View, try state.rowSpan(l.conv)),
                stateView(Gdn.View, try state.rowSpan(l.recurrent)),
            });
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                const recurrent = try state.row(r, l.recurrent);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
            };
        }
        pub fn indexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            const k = &g.attention.?;
            const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = state.base_pos, .capacity = state.layout.capacity, .eps = g.c.eps };
            const z = try @import("metal_attention.zig").sizes(k.geometry, p);
            const l = state.layout.layers[layer];
            var v: [18]Attention.View = undefined;
            v[0] = try view(Attention.View, x);
            v[1] = raw(Attention.View, w.qn.buffer);
            v[2] = raw(Attention.View, w.kn.buffer);
            v[3] = raw(Attention.View, w.iqn.buffer);
            v[4] = raw(Attention.View, w.ikn.buffer);
            v[5] = raw(Attention.View, g.rope.?);
            v[8] = stateView(Attention.View, try state.kv(l.key));
            v[9] = stateView(Attention.View, try state.kv(l.value));
            v[11] = stateView(Attention.View, try state.kv(l.index));
            v[12] = stateView(Attention.View, try state.kv(l.pooled));
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            for ([_]usize{ 6, 7, 10, 13, 14, 15, 16, 17 }) |i| {
                const buffer = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                v[i] = try view(Attention.View, buffer);
            }
            if (comptime @hasField(@TypeOf(state.*), "vision")) {
                if (state.vision) |*vis| {
                    const plan = try @import("attention_plan.zig").Plan.init(k.geometry, p);
                    var pos3_buf: [128 * 3]i32 = undefined;
                    var bpos3_buf: [64 * 3]i32 = undefined;
                    if (p.rows > 128 or plan.pool_count > 64) return error.Qwen4AttentionBuffer;
                    for (0..p.rows) |r| pos3_buf[r * 3 ..][0..3].* = vis.atPos(p.start + r);
                    for (0..plan.pool_count) |j| bpos3_buf[j * 3 ..][0..3].* = vis.atPos((plan.first_pool + j) * g.c.index_ratio);
                    try k.encodeMrope(g.backend.commands.?, p, v, .{ .pos3 = pos3_buf[0 .. p.rows * 3], .block_pos3 = bpos3_buf[0 .. plan.pool_count * 3] });
                } else try k.encode(g.backend.commands.?, p, v);
            } else try k.encode(g.backend.commands.?, p, v);
            if (g.trace != null) {
                try g.note(layer, "self_attn", "query", v[6], x.rows, g.c.heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "key", v[7], x.rows, g.c.kv_heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "index_query", v[10], x.rows, g.c.index_heads * g.c.index_dim, .bf16, 0);
                const plan = try @import("attention_plan.zig").Plan.init(k.geometry, p);
                for (0..plan.pool_count) |i| {
                    var pooled = v[12];
                    pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
                    try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
                }
                for (0..x.rows) |r| if (plan.complete[r] > 0) {
                    var scores = v[13];
                    scores.offset += r * z.score_stride * 4;
                    try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, r);
                };
                try g.note(layer, "self_attn", "parts_output", v[15], x.rows, g.c.heads * @import("metal_attention_source.zig").parts * 256, .f32, 0);
                try g.note(layer, "self_attn", "parts_stats", v[16], x.rows, g.c.heads * @import("metal_attention_source.zig").parts * 2, .f32, 0);
                try g.note(layer, "self_attn", "attention", v[17], x.rows, y.width, .bf16, 0);
                // No selection writes or IDS reads occur in this two-row dense range.
                var sparse: usize = 0;
                for (plan.sparse[0..p.rows]) |flag| sparse += @intFromBool(flag != 0);
                std.debug.print("QWEN4_SELECTION start={d} dense_rows={d} sparse_rows={d}\n", .{ p.start, p.rows - sparse, sparse });
            }
            const pt: core.hc_pointwise.Params = .{ .rows = @intCast(x.rows), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 };
            try g.pointwise.?.encode(try g.encoder(), pt, .{ .{ .buffer = v[17].buffer, .offset = v[17].offset, .len = v[17].len }, try view(Pointwise.View, x), raw(Pointwise.View, w.qn.buffer), try view(Pointwise.View, y) });
        }
        pub fn ple(g: *Self, _: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            const l = state.layout.layers[layer];
            try g.lexical.?.encodeLastOnly(g.backend.commands.?, h.rows, .{
                try view(Ple.View, projections),               try view(Ple.View, h),      raw(Ple.View, w.key_norm.buffer), raw(Ple.View, w.query_norm.buffer), raw(Ple.View, w.conv_norm.buffer),
                try view(Ple.View, gated),                     try view(Ple.View, normed), try view(Ple.View, cin),          raw(Ple.View, w.conv),              stateView(Ple.View, try state.current(l.ple)),
                stateView(Ple.View, try state.rowSpan(l.ple)),
            }, if (state.collapsed()) 0 else state.rowStride(), g.ple_last_only and g.trace == null and h.rows > 1);
        }
    };
}
