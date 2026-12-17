//! One dense forward adapter owns tensor layout on both native backends; no host arithmetic substitutes a layer.
const std = @import("std");
const graph = @import("hybrid_graph");
const cfg = @import("config.zig");
const arena_ = @import("arena.zig");
const ExpertGate = @import("expert_cache.zig").Gate;
const stages = @import("gpu_stages.zig");
pub fn Ops(comptime G: type) type {
    const B = G.Storage;
    const Model = @import("model.zig").Model(B);
    const Scratch = arena_.Arena(B);
    return struct {
        const Self = @This();
        pub const Tensor = Scratch.Tensor;
        pub const EmbedPatch = struct { dst_row: usize, src: B.Buffer, src_row: usize, count: usize };
        gpu: *G,
        model: *Model,
        scratch: *Scratch,
        host: std.mem.Allocator,
        problem: *cfg.Problem,
        hidden: ?Tensor = null,
        layer_mark: usize = 0,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        trace_layer: ?usize = null,
        trace_scope: []const u8 = "",
        /// Rows whose logits are read (each segment's last row). Null computes the head for every row.
        head_rows: ?[]const usize = null,
        embed_patches: []const EmbedPatch = &.{},
        /// Where the readout boundary copies the residual it norms (every row's streams after the last layer).
        streams_tap: ?*@import("streams_tap.zig").Tap(B) = null,
        /// A forward of up to this many rows reads the next layer's predicted experts ahead, as a decode token does
        /// (more rows are a prompt: expert_forecast.zig, prefillFromEnv).
        ahead_rows: usize = 1,
        /// Decode fusions (Metal, no trace): a writeback whose branch and injection the next boundary's norm applies
        /// in its own dispatch, and a boundary's activated down / inject outputs made with the down projection.
        pending_wb: ?struct { h: Tensor, branch: Tensor, injection: Tensor } = null,
        fused_low: ?Tensor = null,
        fused_inj: ?Tensor = null,
        fused_inj_out: ?Tensor = null,
        /// The latest boundary's normed rows, and the mix made with its up projection.
        hc_normed: ?Tensor = null,
        fused_mix: ?struct { up: Tensor, mixed: Tensor, normed: Tensor } = null,
        /// The scratch offset up to which a deferred writeback's operands may be kept past their layer's end
        /// (finishLayer); the engine sets it so that a single-row layer's planned scratch always stays free.
        retain_limit: usize = std.math.maxInt(usize),
        const fusing = @hasDecl(G, "hcWbNorm");
        fn same(a: Tensor, b: Tensor) bool {
            return a.offset == b.offset and a.rows == b.rows and a.width == b.width and a.kind == b.kind and std.meta.eql(a.buffer, b.buffer);
        }
        fn fuses(o: *const Self) bool {
            if (comptime !fusing) return false;
            return o.gpu.fused != null and o.trace == null;
        }
        /// Encodes a deferred writeback on its own (anything but the next norm reads the residual).
        pub fn flushWriteback(o: *Self) !void {
            const p = o.pending_wb orelse return;
            o.pending_wb = null;
            stages.at(.mixer);
            try o.gpu.writeback(p.h, p.branch, p.injection, p.h);
        }
        fn note(o: *Self, layer: ?usize, scope: []const u8, node: []const u8, x: Tensor) !void {
            const sink = o.trace orelse return;
            var buffer: [192]u8 = undefined;
            try sink.tensor(try @import("node_trace.zig").label(&buffer, layer, scope, node), x);
        }
        fn hcScope(b: graph.Boundary) []const u8 {
            return switch (b) {
                .readout => "model.hyper_connection_mixer",
                .attention => "attn_hyper_connection",
                .mlp => "mlp_hyper_connection",
            };
        }
        fn take(o: *Self, rows: usize, width: usize) !Tensor {
            return o.scratch.take(rows, width, .bf16);
        }
        pub fn project(o: *Self, matrix: Model.Matrix, x: Tensor) !Tensor {
            o.enter();
            defer o.leave(.project);
            if (x.width != matrix.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
            const y = try o.take(x.rows, @intCast(matrix.params.n));
            try o.gpu.project(matrix, x, y);
            return y;
        }
        pub fn embed(o: *Self, tokens: []const u32, hidden: usize, streams: usize) !Tensor {
            const h = try o.take(tokens.len, hidden * streams);
            stages.forward(tokens.len);
            const wide = hidden * streams;
            const buf = try o.host.alloc(u16, tokens.len * wide);
            defer o.host.free(buf);
            for (tokens, 0..) |token, r| {
                const first = buf[r * wide ..][0..hidden];
                try o.model.weights.lookup(o.model.embedding, token, first, o.problem);
                for (1..streams) |s| @memcpy(buf[(r * streams + s) * hidden ..][0..hidden], first);
            }
            try o.scratch.backend.write(h.buffer, h.offset, std.mem.sliceAsBytes(buf));
            const row_bytes = hidden * 2;
            for (o.embed_patches) |pt| {
                for (0..pt.count) |k| {
                    const dst_r = pt.dst_row + k;
                    const src_off = (pt.src_row + k) * row_bytes;
                    for (0..streams) |s| try o.scratch.backend.copy(h.buffer, h.offset + (dst_r * streams + s) * row_bytes, pt.src, src_off, row_bytes);
                }
            }
            try o.note(null, "", "embed", h);
            o.pending_wb = null;
            o.fused_low = null;
            o.fused_inj = null;
            o.fused_inj_out = null;
            o.hc_normed = null;
            o.fused_mix = null;
            o.hidden = h;
            o.layer_mark = o.scratch.used;
            return h;
        }
        fn hc(o: *Self, layer: usize, b: graph.Boundary) Model.Hc {
            return switch (b) {
                .readout => o.model.readout,
                .attention => o.model.layers[layer].attention,
                .mlp => o.model.layers[layer].mlp,
            };
        }
        pub fn hcNorm(o: *Self, layer: usize, b: graph.Boundary, h: Tensor, hidden: usize, eps: f32) !Tensor {
            o.enter();
            defer o.leave(.hc_norm);
            stages.at(if (b == .readout) .head else .mixer);
            if (hidden != o.model.c.hidden or h.width != o.model.c.wide()) return error.Qwen4HcGeometry;
            const sums = try o.scratch.take(h.rows, h.width / 256, .f32);
            const out = try o.take(h.rows, h.width);
            if (comptime fusing) if (o.fuses()) {
                // The pending writeback (if any) is of this residual: it, the sums and the norm are one dispatch.
                const p = o.pending_wb;
                if (p != null and !same(p.?.h, h)) return error.Qwen4FusedOrder;
                o.pending_wb = null;
                try o.gpu.hcWbNorm(o.hc(layer, b).norm, h, if (p) |w| w.branch else null, if (p) |w| w.injection else null, sums, out, eps);
                o.hc_normed = out;
                o.trace_layer = if (b == .readout) null else layer;
                o.trace_scope = hcScope(b);
                if (b == .readout) try o.tapStreams(h);
                return out;
            };
            try o.flushWriteback();
            try o.gpu.hcNorm(o.hc(layer, b).norm, h, sums, out, eps);
            if (b == .readout) try o.tapStreams(h);
            o.trace_layer = if (b == .readout) null else layer;
            o.trace_scope = hcScope(b);
            try o.note(o.trace_layer, o.trace_scope, "sums", sums);
            try o.note(o.trace_layer, o.trace_scope, "norm", out);
            return out;
        }
        /// The last layer's writeback is in `h` by now (the norm's own dispatch applied a deferred one in place).
        fn tapStreams(o: *Self, h: Tensor) !void {
            const t = o.streams_tap orelse return;
            try t.append(o.scratch.backend, h.buffer, h.offset, h.rows);
        }
        pub fn hcProject(o: *Self, layer: usize, b: graph.Boundary, p: graph.Projection, x: Tensor) !Tensor {
            o.enter();
            defer o.leave(.hc_project);
            stages.at(if (b == .readout) .head else .mixer);
            const h = o.hc(layer, b);
            if (comptime fusing) if (o.fuses()) {
                if (p == .down and x.rows < 64 and o.gpu.fusesDownInject(h.down, h.inject)) {
                    // The down and inject projections and both activations: one dispatch. hcActivate and
                    // hcInjection then hand back these outputs.
                    if (o.fused_low != null or o.fused_inj != null or o.fused_inj_out != null) return error.Qwen4FusedOrder;
                    const low = try o.take(x.rows, @intCast(h.down.params.n));
                    const inj = if (h.inject) |m| try o.take(x.rows, @intCast(m.params.n)) else null;
                    try o.gpu.hcDownInject(h.down, h.inject, x, low, inj);
                    o.fused_low = low;
                    o.fused_inj = inj;
                    return low;
                }
                if (p == .up and x.rows < 64 and o.gpu.fusesUpMix(h.up)) if (o.hc_normed) |normed| {
                    // The up projection and the mix: one dispatch. `up` keeps its place (unwritten); hcMix
                    // hands back the mix.
                    if (o.fused_mix != null) return error.Qwen4FusedOrder;
                    const up = try o.take(x.rows, @intCast(h.up.params.n));
                    const mixed = try o.take(x.rows, o.model.c.hidden);
                    try o.gpu.hcUpMix(h.up, x, normed, mixed);
                    o.fused_mix = .{ .up = up, .mixed = mixed, .normed = normed };
                    return up;
                };
                if (p == .inject) if (o.fused_inj) |inj| {
                    o.fused_inj = null;
                    o.fused_inj_out = inj;
                    return inj;
                };
            };
            const out = try o.project(switch (p) {
                .down => h.down,
                .up => h.up,
                .inject => h.inject orelse return error.Qwen4InjectionMissing,
                else => return error.Qwen4ProjectionRole,
            }, x);
            try o.note(if (b == .readout) null else layer, hcScope(b), if (p == .inject) "raw_inject" else @tagName(p), out);
            return out;
        }
        pub fn hcActivate(o: *Self, x: Tensor, streams: usize) !Tensor {
            o.enter();
            defer o.leave(.hc_act);
            return o.activate(x, streams, false);
        }
        pub fn hcInjection(o: *Self, x: Tensor, streams: usize) !Tensor {
            o.enter();
            defer o.leave(.hc_inject);
            return o.activate(x, streams, true);
        }
        fn activate(o: *Self, x: Tensor, streams: usize, injection: bool) !Tensor {
            if (streams != o.model.c.streams) return error.Qwen4HcGeometry;
            if (comptime fusing) {
                const slot = if (injection) &o.fused_inj_out else &o.fused_low;
                if (slot.*) |done| {
                    slot.* = null;
                    if (!same(done, x)) return error.Qwen4FusedOrder;
                    return x;
                }
            }
            const out = try o.take(x.rows, x.width);
            try o.gpu.hcActivation(x, out, streams, injection);
            try o.note(o.trace_layer, o.trace_scope, if (injection) "injection" else "low", out);
            return out;
        }
        pub fn hcMix(o: *Self, up: Tensor, normed: Tensor, streams: usize) !Tensor {
            o.enter();
            defer o.leave(.hc_mix);
            if (streams != o.model.c.streams or up.rows != normed.rows or up.width != normed.width) return error.Qwen4HcGeometry;
            if (comptime fusing) if (o.fused_mix) |m| {
                o.fused_mix = null;
                if (!same(m.up, up) or !same(m.normed, normed)) return error.Qwen4FusedOrder;
                return m.mixed;
            };
            const out = try o.take(up.rows, o.model.c.hidden);
            const sums = try o.scratch.take(up.rows, o.model.c.hidden / 32, .f32);
            try o.gpu.hcMix(up, normed, out, sums);
            try o.note(o.trace_layer, o.trace_scope, "mix", out);
            return out;
        }
        pub fn writeback(o: *Self, h: Tensor, branch: Tensor, injection: Tensor) !Tensor {
            o.enter();
            defer o.leave(.writeback);
            // The residual is the only live input after its boundary, so this is the declared exact in-place view.
            if (comptime fusing) if (o.fuses() and h.rows <= 2048) {
                // Fuse writeback into the next boundary's hcNorm (qwen4_hc_wb_norm) in one dispatch.
                try o.flushWriteback();
                o.pending_wb = .{ .h = h, .branch = branch, .injection = injection };
                return h;
            };
            try o.flushWriteback();
            stages.at(.mixer);
            try o.gpu.writeback(h, branch, injection, h);
            try o.note(o.trace_layer, o.trace_scope, "residual", h);
            return h;
        }
        pub fn denseProject(o: *Self, layer: usize, p: graph.Projection, x: Tensor) !Tensor {
            const d = o.model.layers[layer].dense orelse return error.Qwen4RoutedLayer;
            stages.at(.dense);
            const out = try o.project(switch (p) {
                .gate => d.gate,
                .value => d.up,
                .output => d.down,
                else => return error.Qwen4ProjectionRole,
            }, x);
            try o.note(layer, "mlp", if (p == .value) "up" else @tagName(p), out);
            return out;
        }
        pub fn swiglu(o: *Self, gate: Tensor, up: Tensor) !Tensor {
            o.enter();
            defer o.leave(.hc);
            if (gate.rows != up.rows or gate.width != up.width) return error.Qwen4DenseShape;
            stages.at(.dense);
            const out = try o.take(gate.rows, gate.width);
            try o.gpu.swiglu(gate, up, out);
            try o.note(o.trace_layer, "mlp", "act", out);
            return out;
        }
        /// Different quantization recipes project separately; queue-ordered row copies form the kernel's input pack.
        pub fn pack(o: *Self, x: Tensor, matrices: []const Model.Matrix) !Tensor {
            var width: usize = 0;
            for (matrices) |m| width = try std.math.add(usize, width, @intCast(m.params.n));
            const out = try o.take(x.rows, width);
            const mark = o.scratch.used;
            var col: usize = 0;
            if (x.rows == 1) {
                // One row: each projection writes its columns of the pack in place (the same kernel and arithmetic,
                // only the output address differs), so no blit (and compute encoder break) per projection.
                const side = (comptime @hasDecl(G, "side")) and matrices.len > 1 and @import("metal_fused.zig").side(2);
                if (side) o.gpu.side(true);
                defer if (side) o.gpu.side(false);
                for (matrices) |m| {
                    const n: usize = @intCast(m.params.n);
                    if (x.width != m.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
                    o.enter();
                    defer o.leave(.project);
                    try o.gpu.project(m, x, .{ .buffer = out.buffer, .offset = out.offset + col * 2, .rows = 1, .width = n, .kind = .bf16 });
                    col += n;
                }
                return out;
            }
            var mi: usize = 0;
            while (mi < matrices.len) {
                if (comptime @hasDecl(G, "projectPairStrided")) {
                    if (mi + 1 < matrices.len and try o.gpu.projectPairStrided(matrices[mi], matrices[mi + 1], x, out, col)) {
                        col += @as(usize, @intCast(matrices[mi].params.n)) + @as(usize, @intCast(matrices[mi + 1].params.n));
                        mi += 2;
                        continue;
                    }
                }
                const m = matrices[mi];
                const y = try o.project(m, x);
                const used_compute = if (comptime @hasDecl(G, "copyStridedBf16")) try o.gpu.copyStridedBf16(y, out, col) else false;
                if (!used_compute) {
                    for (0..x.rows) |r| try o.scratch.backend.copy(out.buffer, out.offset + (r * width + col) * 2, y.buffer, y.offset + r * y.width * 2, y.width * 2);
                }
                col += y.width;
                try o.scratch.rewind(mark);
                mi += 1;
            }
            return out;
        }
        pub fn delta(o: *Self, layer: usize, state: anytype, x: Tensor) !Tensor {
            o.enter();
            defer o.leave(.delta);
            stages.at(.gdn);
            const w = switch (o.model.layers[layer].mixer) {
                .linear => |w| w,
                else => return error.Qwen4LayerKind,
            };
            const input = try o.pack(x, &.{ w.qkv, w.z, w.b, w.a });
            try o.note(layer, "linear_attn", "projections", input);
            const out = try o.take(x.rows, o.model.c.valueWidth());
            const sums = try o.scratch.take(x.rows, o.model.c.valueWidth() / 32, .f32);
            const prev_last_only = if (@hasField(@TypeOf(o.gpu.*), "gdn_last_only")) o.gpu.gdn_last_only else false;
            if (@hasField(@TypeOf(o.gpu.*), "gdn_last_only")) o.gpu.gdn_last_only = o.head_rows != null;
            defer if (@hasField(@TypeOf(o.gpu.*), "gdn_last_only")) {
                o.gpu.gdn_last_only = prev_last_only;
            };
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    const n = seg.tokens.len;
                    try o.gpu.delta(w, seg.state, layer, try input.subRows(off, n), try out.subRows(off, n), try sums.subRows(off, n));
                    off += n;
                }
            } else try o.gpu.delta(w, state, layer, input, out, sums);
            try state.captured(layer);
            try o.note(layer, "linear_attn", "gated", out);
            const y = try o.project(w.out, out);
            try o.note(layer, "linear_attn", "output", y);
            return y;
        }
        pub fn indexed(o: *Self, layer: usize, state: anytype, x: Tensor) !Tensor {
            o.enter();
            defer o.leave(.indexed);
            stages.at(.attention);
            const w = switch (o.model.layers[layer].mixer) {
                .indexed => |w| w,
                else => return error.Qwen4LayerKind,
            };
            const input = try o.pack(x, &.{ w.q, w.k, w.v, w.index });
            try o.note(layer, "self_attn", "projections", input);
            const out = try o.take(x.rows, o.model.c.heads * o.model.c.head_dim);
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    const n = seg.tokens.len;
                    try o.gpu.indexed(o.scratch, w, seg.state, layer, try input.subRows(off, n), try out.subRows(off, n));
                    off += n;
                }
            } else try o.gpu.indexed(o.scratch, w, state, layer, input, out);
            try state.captured(layer);
            try o.note(layer, "self_attn", "gated", out);
            const y = try o.project(w.out, out);
            try o.note(layer, "self_attn", "output", y);
            return y;
        }
        pub fn ple(o: *Self, layer: usize, state: anytype, tokens: []const u32, h: Tensor) !Tensor {
            o.enter();
            defer o.leave(.ple);
            const w = o.model.layers[layer].ple orelse return error.Qwen4PleMissing;
            try o.flushWriteback();
            stages.at(.ple);
            const c = o.model.c;
            const embedding = try o.take(tokens.len, c.ple_dim);
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    try o.lexicalRows(w, seg.state.history(), seg.tokens, embedding, off);
                    off += seg.tokens.len;
                }
            } else try o.lexicalRows(w, state.history(), tokens, embedding, 0);
            try o.note(layer, "ple", "embedding", embedding);
            const projections = try o.pack(embedding, &.{ w.key, w.value });
            try o.note(layer, "ple", "projections", projections);
            const gated = try o.take(h.rows, h.width);
            const normed = try o.take(h.rows, h.width);
            const tail_rows = (c.ple_conv - 1) * c.ngram;
            const prev_ple_last = if (@hasField(@TypeOf(o.gpu.*), "ple_last_only")) o.gpu.ple_last_only else false;
            if (@hasField(@TypeOf(o.gpu.*), "ple_last_only")) o.gpu.ple_last_only = o.head_rows != null;
            defer if (@hasField(@TypeOf(o.gpu.*), "ple_last_only")) {
                o.gpu.ple_last_only = prev_ple_last;
            };
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    const n = seg.tokens.len;
                    const cin = try o.take(tail_rows + n, h.width);
                    try o.gpu.ple(o.scratch, w, seg.state, layer, try projections.subRows(off, n), try h.subRows(off, n), try gated.subRows(off, n), try normed.subRows(off, n), cin);
                    off += n;
                }
            } else {
                const cin = try o.take(tail_rows + h.rows, h.width);
                try o.gpu.ple(o.scratch, w, state, layer, projections, h, gated, normed, cin);
            }
            try o.note(layer, "ple", "gated", gated);
            try o.note(layer, "ple", "normed", normed);
            try o.note(layer, "ple", "residual", h);
            return h;
        }
        fn lexicalRows(o: *Self, w: Model.Ple, history: []const u32, tokens: []const u32, embedding: Tensor, offset: usize) !void {
            if (tokens.len == 0) return;
            const c = o.model.c;
            const heads = (c.ngram - 1) * c.ngram_heads;
            const width = c.ple_dim / heads;
            const ids = try o.host.alloc(usize, heads);
            defer o.host.free(ids);
            const tail = try o.host.alloc(u32, c.ngram - 1);
            defer o.host.free(tail);
            @memset(tail, @intCast(c.ple_eos));
            const kept = @min(tail.len, history.len);
            @memcpy(tail[tail.len - kept ..], history[history.len - kept ..]);
            const buf = try o.host.alloc(u16, tokens.len * c.ple_dim);
            defer o.host.free(buf);
            for (tokens, 0..) |token, r| {
                try w.policy.step(tail, token, ids);
                for (ids, 0..) |id, j| {
                    try o.model.weights.lookup(w.table, id, buf[r * c.ple_dim + j * width ..][0..width], o.problem);
                }
            }
            try o.scratch.backend.write(embedding.buffer, embedding.offset + offset * c.ple_dim * 2, std.mem.sliceAsBytes(buf));
        }
        pub fn head(o: *Self, x: Tensor) !Tensor {
            o.enter();
            defer o.leave(.head);
            try o.flushWriteback();
            stages.at(.head);
            const y = if (o.head_rows) |rows| blk: {
                if (x.width != o.model.head.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
                const out = try o.take(x.rows, @intCast(o.model.head.params.n));
                for (rows) |r| {
                    if (r >= x.rows) return error.Qwen4ProjectionShape;
                    try o.gpu.project(o.model.head, rowsOf(x, r, 1), rowsOf(out, r, 1));
                }
                break :blk out;
            } else try o.project(o.model.head, x);
            for (0..stages.headRepeat()) |_| {
                if (o.head_rows) |rows| {
                    for (rows) |r| try o.gpu.project(o.model.head, rowsOf(x, r, 1), rowsOf(y, r, 1));
                } else try o.gpu.project(o.model.head, x, y);
            }
            try o.note(null, "", "head", y);
            return y;
        }
        /// The routed feed-forward. Routing runs on the host from the device's router logits (the expert ids must reach
        /// the host anyway to stream experts from flash); experts, SwiGLU and the combine stay on the device.
        /// Semantics follow the live CUDA path: top-k by logit (lower id on ties), softmax over the picks rounded to
        /// bf16, the shared expert last with bf16(sigmoid(gate)), and one fp32 fma chain over the slots.
        pub fn routed(o: *Self, layer: usize, x: Tensor) !Tensor {
            o.enter();
            defer o.leave(.routed);
            if (comptime !@hasDecl(G, "moeCombine")) return error.Qwen4RoutedLayer;
            const r = o.model.layers[layer].routed orelse return error.Qwen4RoutedLayer;
            const c = o.model.c;
            const rows = x.rows;
            const topk = c.top_k;
            const slots = topk + 1;
            const hidden = c.hidden;
            if (x.width != hidden) return error.Qwen4RoutedShape;
            if (comptime @hasDecl(G, "moeExperts")) if (r.pools) |pools| if (std.c.getenv("TF_QWEN4_EXPERT_REF") == null) return o.routedPooled(layer, r, pools, x);
            const out = try o.take(rows, hidden);
            const ys = try o.take(rows * slots, hidden);
            const weights = try o.scratch.take(rows, slots, .f32);
            const mark = o.scratch.used;
            // The live CUDA path routes on fp32 logits with the shared gate's logit as column NE; a backend
            // without the fp32 router falls back to bf16 projections (not that path's arithmetic).
            const ld = c.experts + 1;
            const lf = try o.host.alloc(f32, rows * ld);
            defer o.host.free(lf);
            if (comptime @hasDecl(G, "routerLogits")) {
                const logits = try o.scratch.take(rows, ld, .f32);
                try o.gpu.routerLogits(r.router, r.shared_gate, x, logits);
                try o.gpu.read(logits, std.mem.sliceAsBytes(lf));
            } else {
                const logits = try o.project(r.router, x);
                const gates = try o.project(r.shared_gate, x);
                const lh = try o.host.alloc(u16, rows * c.experts);
                defer o.host.free(lh);
                const gh = try o.host.alloc(u16, rows);
                defer o.host.free(gh);
                try o.gpu.read(logits, std.mem.sliceAsBytes(lh));
                try o.gpu.read(gates, std.mem.sliceAsBytes(gh));
                for (0..rows) |row| {
                    for (0..c.experts) |i| lf[row * ld + i] = bf16(lh[row * c.experts + i]);
                    lf[row * ld + c.experts] = bf16(gh[row]);
                }
            }
            try o.scratch.rewind(mark);
            if (r.experts.len != c.experts) return error.Qwen4RoutedLayer;
            const picks = try o.host.alloc(u32, rows * topk);
            defer o.host.free(picks);
            const w = try o.host.alloc(f32, rows * slots);
            defer o.host.free(w);
            for (0..rows) |row| {
                route(lf[row * ld ..][0..c.experts], picks[row * topk ..][0..topk], w[row * slots ..][0..topk]);
                w[row * slots + topk] = bf16Round(sigmoid(bf16Round(lf[row * ld + c.experts])));
            }
            try o.scratch.backend.write(weights.buffer, weights.offset, std.mem.sliceAsBytes(w));
            for (0..rows) |row| {
                const xr = try x.row(row);
                for (0..slots) |s| {
                    const m = if (s < topk) r.experts[picks[row * topk + s]] else r.shared;
                    const gate = try o.project(m.gate, xr);
                    const up = try o.project(m.up, xr);
                    const act = try o.take(1, gate.width);
                    try o.gpu.swiglu(gate, up, act);
                    const y = try o.project(m.down, act);
                    try o.scratch.backend.copy(ys.buffer, ys.offset + (row * slots + s) * hidden * 2, y.buffer, y.offset, hidden * 2);
                    try o.scratch.rewind(mark);
                }
            }
            try o.gpu.moeCombine(ys, weights, out, slots);
            try o.note(layer, "mlp", "routed", out);
            return out;
        }
        /// Everything on the device: fp32 router, route, pooled gate/up experts, SwiGLU, pooled down, the shared
        /// expert into `out`, then the combine over the expert slots with the shared expert last (in place).
        fn routedPooled(o: *Self, layer: usize, r: Model.Routed, pools: Model.Pools, x: Tensor) !Tensor {
            const c = o.model.c;
            const rows = x.rows;
            const topk = c.top_k;
            const slots = topk + 1;
            const n = rows * slots;
            const out = try o.take(rows, c.hidden);
            const mark = o.scratch.used;
            stages.at(.router);
            const cached = comptime @TypeOf(pools.cache) != ?*anyopaque;
            // With the cache, the next layer's router also runs on this layer's input (its prediction of the next
            // layer's experts); its picks share the one drain and are read ahead while this layer's experts run.
            const next: ?Model.Routed = if (comptime cached) blk: {
                const ec = pools.cache orelse break :blk null;
                if (!ec.forecasting() or layer + 1 >= o.model.layers.len) break :blk null;
                if (rows > o.ahead_rows and !@import("expert_forecast.zig").prefillFromEnv()) break :blk null;
                const nr = o.model.layers[layer + 1].routed orelse break :blk null;
                break :blk if (nr.pools != null and nr.pools.?.cache == pools.cache) nr else null;
            } else null;
            // TF_QWEN4_EXPERT_FORECAST_SRC=1 (a decode token through the pipe): the prediction is made after the gate
            // signal instead, by the next layer's own mixer (expert_ahead.zig); only this layer's router runs here.
            const told = if (comptime cached and @hasDecl(G, "aheadCut")) next != null and rows <= o.ahead_rows and o.hidden != null and @import("expert_forecast.zig").source() == .mixer and pools.cache.?.pipelined(rows, topk) else false;
            const both = next != null and !told;
            const logits = try o.scratch.take(if (both) 2 * rows else rows, c.experts + 1, .f32);
            const picks = try o.scratch.take(if (both) 2 * rows else rows, slots, .f32);
            const pick = rowsOf(picks, 0, rows);
            const weights = try o.scratch.take(if (both) 2 * rows else rows, slots, .f32);
            const weight = rowsOf(weights, 0, rows);
            const paired = comptime fusing and @hasDecl(G, "routerPair");
            if (paired and both and o.fuses()) {
                // Both routers in one dispatch and both routes in another (the same per-row kernels).
                try o.gpu.routerPair(r.router, r.shared_gate, next.?.router, next.?.shared_gate, x, logits);
                try o.gpu.moeRoute(logits, picks, weights, c.experts, topk);
            } else {
                try o.gpu.routerLogits(r.router, r.shared_gate, x, rowsOf(logits, 0, rows));
                try o.gpu.moeRoute(rowsOf(logits, 0, rows), pick, weight, c.experts, topk);
            }
            if (next) |nr| if (both and !(paired and o.fuses())) {
                try o.gpu.routerLogits(nr.router, nr.shared_gate, x, rowsOf(logits, rows, rows));
                try o.gpu.moeRoute(rowsOf(logits, rows, rows), rowsOf(picks, rows, rows), rowsOf(weights, rows, rows), c.experts, topk);
            };
            if (!cached or pools.cache == null) {
                try o.routedExperts(pools, r.shared, x, pick, weight, out, rows, n);
            } else if (comptime cached and @hasDecl(G, "gateSignal")) pipe: {
                // Pipelined: the GPU sets the gate after the route and waits before the experts; the cache's own
                // thread reads the ids, makes them resident, sets the gate, then reads the next layer's prediction
                // ahead. The forward is encoded and submitted without waiting; the kernels read the same slots.
                const ec = pools.cache.?;
                if (!ec.pipelined(rows, topk)) break :pipe try o.routedDrained(layer, r, pools, x, picks, pick, weight, out, next != null);
                const v = ec.nextTicket();
                @import("expert_lat.zig").attach(o.gpu.backend.commands);
                const ev = try o.gpu.gateSignal(v);
                const base: [*]const u8 = picks.buffer.contents();
                const lbase: [*]const u8 = logits.buffer.contents();
                const fc = @import("expert_forecast.zig");
                const hostk = told and rows == 1 and fc.hostTopK();
                const ap: ?Tensor = if (comptime @hasDecl(G, "aheadCut")) (if (told) try o.gpu.aheadPicks(layer, if (hostk) c.experts + 1 else slots, rows) else null) else null;
                try ec.post(.{ .layer = layer, .picks = @ptrCast(@alignCast(base + picks.offset)), .rows = rows, .stride = slots, .topk = topk, .predicted = next != null, .reached = v, .gate = ExpertGate.of(@TypeOf(ev), ev), .told = if (ap) |to| .{ .gate = ExpertGate.of(@TypeOf(ev), o.gpu.ahead.?.told), .at = @ptrCast(@alignCast(to.buffer.contents() + to.offset)), .experts = if (hostk) c.experts else 0 } else null, .logits = if (rows == 1) @ptrCast(@alignCast(lbase + logits.offset)) else null, .logit_stride = c.experts + 1 });
                // TF_QWEN4_EXPERT_AHEAD_JOIN: the prediction first, in the early pass's buffer; else after the shared
                // expert (which needs no routed slot and runs while the host makes the demand), in a buffer of its own.
                const split = ec.splitOffset(rows);
                const join = ap != null and split != null and fc.joined();
                if (join) try o.aheadPass(layer, next.?, ap.?, v, false);
                // The shared expert beside the pass that follows it, where nothing lies between the two.
                const beside: ?Beside = if (split != null and (ap == null or join) and o.sharedBeside(r.shared, n)) .{ .shared = r.shared, .out = out } else null;
                if (beside == null) try o.sharedExpert(r.shared, x, out);
                if (ap != null and !join) try o.aheadPass(layer, next.?, ap.?, v, true);
                if (split) |late| {
                    // TF_QWEN4_EXPERT_SPLIT: the resident experts too, before the wait, in a command buffer of their
                    // own (expert_split.zig says why); after the wait only the slots the host's late map names are
                    // computed again, and the combine reads the same rows in the same order.
                    const t = try o.slotRows(n);
                    stages.at(.early);
                    try o.slotPass(pools, null, x, pick, t, n, beside);
                    try o.gpu.earlyCut(v);
                    try o.gpu.gateWait(v + 1);
                    stages.at(.late);
                    try o.slotPass(pools, late, x, pick, t, n, null);
                    try o.gpu.moeCombineShared(t.ys, weight, out, topk);
                } else {
                    try o.gpu.gateWait(v + 1);
                    try o.routedOnly(pools, x, pick, weight, out, n, null);
                }
            } else if (comptime cached) {
                try o.routedDrained(layer, r, pools, x, picks, pick, weight, out, next != null);
            }
            try o.scratch.rewind(mark);
            try o.note(layer, "mlp", "routed", out);
            return out;
        }
        /// The read-ahead's prediction of layer + 1 (expert_ahead.zig) into `to`, then its event at `v`: with `own` it
        /// ends a command buffer of its own, else the open buffer goes on.
        fn aheadPass(o: *Self, layer: usize, next: Model.Routed, to: Tensor, v: u64, own: bool) !void {
            if (comptime !@hasDecl(G, "aheadCut")) return;
            if (o.pending_wb != null) return error.Qwen4FusedOrder;
            stages.at(.ahead);
            try @import("expert_ahead.zig").encode(o, layer + 1, next, o.hidden.?, to);
            try o.gpu.aheadCut(v, own);
        }
        /// The expert ids reach the host (one drain per layer), then every row block's experts are made resident in
        /// the bounded slots before the same kernels read them through the layer's slot map.
        pub fn routedDrained(o: *Self, layer: usize, r: Model.Routed, pools: Model.Pools, x: Tensor, picks: Tensor, pick: Tensor, weight: Tensor, out: Tensor, predicted: bool) !void {
            const c = o.model.c;
            const rows = x.rows;
            const topk = c.top_k;
            const slots = topk + 1;
            {
                const ec = pools.cache.?;
                try ec.quiesce();
                const ids = try o.host.alloc(u32, picks.rows * slots);
                defer o.host.free(ids);
                const t0 = @TypeOf(ec.*).now();
                try o.gpu.read(picks, std.mem.sliceAsBytes(ids));
                const t1 = @TypeOf(ec.*).now();
                ec.ns_drain += t1 - t0;
                defer ec.ns_forecast += @TypeOf(ec.*).now() - t1;
                const block = @max(1, ec.capacity() / topk);
                var first: usize = 0;
                while (first < rows) : (first += block) {
                    const len = @min(block, rows - first);
                    // A later block reuses slots an earlier block's queued kernels still read.
                    if (first > 0) try o.gpu.sync();
                    const td = @TypeOf(ec.*).now();
                    try ec.demand(layer, ids[first * slots ..][0 .. len * slots], len, slots, topk);
                    ec.ns_demand += @TypeOf(ec.*).now() - td;
                    const block_mark = o.scratch.used;
                    try o.routedExperts(pools, r.shared, rowsOf(x, first, len), rowsOf(pick, first, len), rowsOf(weight, first, len), rowsOf(out, first, len), len, len * slots);
                    try o.scratch.rewind(block_mark);
                }
                if (predicted) {
                    // This layer's experts start on the GPU now; while they (and the next layer's mixer) run, a
                    // worker reads the predicted experts the cache lacks. Only the demand's leased slots are
                    // in flight, and a forecast never evicts them. The next demand settles or waits for the reads.
                    try o.gpu.submit();
                    try o.gpu.begin();
                    try ec.forecast(layer + 1, ids[rows * slots ..], rows, slots, topk);
                }
            }
        }
        /// Pooled gate/up, SwiGLU, pooled down, the shared expert into `out`, then the combine (shared last).
        fn routedExperts(o: *Self, pools: Model.Pools, shared: Model.Dense, x: Tensor, pick: Tensor, weight: Tensor, out: Tensor, rows: usize, n: usize) !void {
            _ = rows;
            try o.routedOnly(pools, x, pick, weight, out, n, shared);
        }
        /// Layer-major prefill: experts for `layer` are already resident in `pools`; run MoE + shared + combine.
        pub fn routedLoaded(o: *Self, pools: Model.Pools, shared: Model.Dense, x: Tensor, pick: Tensor, weight: Tensor, out: Tensor, n: usize) !void {
            o.enter();
            defer o.leave(.routed);
            try o.routedOnly(pools, x, pick, weight, out, n, shared);
        }
        /// Whether one row's shared expert runs beside its routed pass (TF_QWEN4_SIDE bit 4; the fused gate/up/SwiGLU).
        fn sharedBeside(o: *const Self, shared: Model.Dense, n: usize) bool {
            if (comptime !(fusing and @hasDecl(G, "side"))) return false;
            return n == o.model.c.top_k + 1 and @import("metal_fused.zig").side(4) and o.fuses() and o.gpu.fusesGateUp(shared.gate, shared.up);
        }
        /// The shared expert into `out` (the combine adds the routed slots to it).
        fn sharedExpert(o: *Self, shared: Model.Dense, x: Tensor, out: Tensor) !void {
            stages.at(.shared);
            if (comptime fusing) if (o.fuses() and o.gpu.fusesGateUp(shared.gate, shared.up)) {
                // gate, up and SwiGLU: one dispatch.
                const sa = try o.take(x.rows, @intCast(shared.gate.params.n));
                try o.gpu.gateUpAct(shared.gate, shared.up, x, sa);
                try o.gpu.project(shared.down, sa, out);
                return;
            };
            const sg = try o.project(shared.gate, x);
            const su = try o.project(shared.up, x);
            const sa = try o.take(x.rows, sg.width);
            try o.gpu.swiglu(sg, su, sa);
            try o.gpu.project(shared.down, sa, out);
        }
        /// Pooled gate/up, SwiGLU, pooled down, then (after the shared expert, when given) the combine.
        fn routedOnly(o: *Self, pools: Model.Pools, x: Tensor, pick: Tensor, weight: Tensor, out: Tensor, n: usize, shared: ?Model.Dense) !void {
            const t = try o.slotRows(n);
            stages.at(.late);
            const beside: ?Beside = if (shared) |sh| (if (o.sharedBeside(sh, n)) .{ .shared = sh, .out = out } else null) else null;
            try o.slotPass(pools, null, x, pick, t, n, beside);
            if (shared) |sh| if (beside == null) try o.sharedExpert(sh, x, out);
            stages.at(.late);
            try o.gpu.moeCombineShared(t.ys, weight, out, o.model.c.top_k);
        }
        /// The routed slots' rows: each slot's gate and up projections, their activation and its down projection.
        const SlotRows = struct { gate: Tensor, up: Tensor, act: Tensor, ys: Tensor };
        fn slotRows(o: *Self, n: usize) !SlotRows {
            const c = o.model.c;
            return .{ .gate = try o.take(n, c.moe_intermediate), .up = try o.take(n, c.moe_intermediate), .act = try o.take(n, c.moe_intermediate), .ys = try o.take(n, c.hidden) };
        }
        /// Pooled gate/up, SwiGLU and pooled down into `t`. With `late` (a second slot map's offset) only the slots
        /// that map names are computed, the other rows keeping what an earlier pass wrote.
        /// `beside` (TF_QWEN4_SIDE bit 4, see `sharedBeside`): that shared expert into its `out`, in the same passes.
        const Beside = struct { shared: Model.Dense, out: Tensor };
        fn slotPass(o: *Self, pools: Model.Pools, late: ?usize, x: Tensor, pick: Tensor, t: SlotRows, n: usize, beside: ?Beside) !void {
            const slots = o.model.c.top_k + 1;
            // One row's gate and up are a dispatch each (no slot grouping), reading x and writing their own rows.
            const side = (comptime @hasDecl(G, "side")) and n == slots and (beside != null or @import("metal_fused.zig").side(1));
            const sa: ?Tensor = if (beside) |b| try o.take(x.rows, @intCast(b.shared.gate.params.n)) else null;
            if (side) o.gpu.side(true);
            // TF_QWEN4_Q2_WIDE=3: gate and up of 2-bit slots in one dispatch (the same values).
            const gate_up = if (comptime @hasDecl(G, "moeExpertsPair")) try o.gpu.moeExpertsPair(pools.gate, pools.up, pools.slot_map, late orelse pools.map_offset, x, pick, t.gate, t.up, slots, late != null) else false;
            if (gate_up) {} else if (late) |offset| {
                if (comptime !@hasDecl(G, "moeExpertsKeep")) return error.Qwen4RoutedLayer;
                try o.gpu.moeExpertsKeep(pools.gate, pools.slot_map, offset, x, pick, t.gate, slots, true);
                try o.gpu.moeExpertsKeep(pools.up, pools.slot_map, offset, x, pick, t.up, slots, true);
            } else {
                try o.gpu.moeExperts(pools.gate, pools.slot_map, pools.map_offset, x, pick, t.gate, slots);
                try o.gpu.moeExperts(pools.up, pools.slot_map, pools.map_offset, x, pick, t.up, slots);
            }
            if (comptime fusing) if (beside) |b| try o.gpu.gateUpAct(b.shared.gate, b.shared.up, x, sa.?);
            if (side) o.gpu.side(false);
            // The activation kernel takes at most 128 rows; the slots run in row blocks.
            var first: usize = 0;
            while (first < n) : (first += 128) {
                const len = @min(128, n - first);
                try o.gpu.swiglu(rowsOf(t.gate, first, len), rowsOf(t.up, first, len), rowsOf(t.act, first, len));
            }
            const pair = (comptime @hasDecl(G, "side")) and beside != null;
            if (pair) o.gpu.side(true);
            defer if (pair) o.gpu.side(false);
            if (beside) |b| try o.gpu.project(b.shared.down, sa.?, b.out);
            if (late) |offset| {
                if (comptime @hasDecl(G, "moeExpertsKeep")) try o.gpu.moeExpertsKeep(pools.down, pools.slot_map, offset, t.act, pick, t.ys, 1, true);
            } else try o.gpu.moeExperts(pools.down, pools.slot_map, pools.map_offset, t.act, pick, t.ys, 1);
        }
        // TF_QWEN4_PROFILE=1 (diagnostic): drains the device after every outermost op and adds the wall time (and
        // the retired command buffers' GPU time) to the op's family, printing the totals at the head. It serializes the forward, so only the split is meaningful.
        const Family = enum { other, project, hc, hc_norm, hc_project, hc_act, hc_inject, hc_mix, writeback, delta, indexed, ple, routed, head };
        const Prof = struct {
            var on: ?bool = null;
            var depth: usize = 0;
            var last: i128 = 0;
            var acc: [std.enums.values(Family).len]i128 = @splat(0);
            var gpu_last: f64 = 0;
            var gpu: [std.enums.values(Family).len]f64 = @splat(0);
            var count: [std.enums.values(Family).len]usize = @splat(0);
        };
        fn profiling() bool {
            if (comptime !@hasDecl(G, "moeExperts")) return false;
            if (Prof.on == null) Prof.on = std.c.getenv("TF_QWEN4_PROFILE") != null;
            return Prof.on.?;
        }
        fn profMark(o: *Self, f: Family) void {
            if (comptime !@hasDecl(G, "moeExperts")) return;
            o.gpu.submit() catch return;
            o.gpu.backend.drain() catch return;
            o.gpu.begin() catch return;
            var t: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
            const now = @as(i128, t.sec) * std.time.ns_per_s + t.nsec;
            const gs = o.gpu.backend.commands.?.gpu_seconds;
            if (Prof.last != 0) {
                Prof.acc[@intFromEnum(f)] += now - Prof.last;
                Prof.gpu[@intFromEnum(f)] += gs - Prof.gpu_last;
                Prof.count[@intFromEnum(f)] += 1;
            }
            Prof.last = now;
            Prof.gpu_last = gs;
        }
        fn enter(o: *Self) void {
            if (!profiling()) return;
            if (Prof.depth == 0) o.profMark(.other);
            Prof.depth += 1;
        }
        fn leave(o: *Self, f: Family) void {
            if (!profiling()) return;
            Prof.depth -= 1;
            if (Prof.depth != 0) return;
            o.profMark(f);
            if (f != .head) return;
            std.debug.print("QWEN4_PROFILE", .{});
            for (std.enums.values(Family)) |v| std.debug.print(" {s}={d}us/{d}", .{ @tagName(v), @divTrunc(Prof.acc[@intFromEnum(v)], 1000), Prof.count[@intFromEnum(v)] });
            std.debug.print("\nQWEN4_PROFILE_GPU", .{});
            for (std.enums.values(Family)) |v| std.debug.print(" {s}={d:.0}us", .{ @tagName(v), Prof.gpu[@intFromEnum(v)] * 1e6 });
            std.debug.print("\n", .{});
            Prof.gpu = @splat(0);
            Prof.acc = @splat(0);
            Prof.count = @splat(0);
            Prof.last = 0;
        }
        fn rowsOf(t: Tensor, first: usize, len: usize) Tensor {
            var v = t;
            v.offset += first * t.width * t.kind.bytes();
            v.rows = len;
            return v;
        }
        fn bf16(h: u16) f32 {
            return @bitCast(@as(u32, h) << 16);
        }
        pub fn bf16Round(v: f32) f32 {
            const u: u32 = @bitCast(v);
            if (std.math.isNan(v)) return v;
            const rounded = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000;
            return @bitCast(rounded);
        }
        pub fn sigmoid(v: f32) f32 {
            return 1.0 / (1.0 + @exp(-v));
        }
        /// Top-k by repeated max (lower id on ties), then exp(v - top) over the picks, normalized, each rounded to bf16.
        pub fn route(logits: []const f32, picks: []u32, w: []f32) void {
            var taken: [1024]bool = @splat(false);
            var ex: [16]f32 = undefined;
            var top: f32 = 0;
            var total: f32 = 0;
            for (picks, 0..) |*pick, k| {
                var bv: f32 = -std.math.inf(f32);
                var bi: usize = std.math.maxInt(usize);
                for (logits, 0..) |v, i| {
                    if (taken[i]) continue;
                    if (v > bv or (v == bv and i < bi)) {
                        bv = v;
                        bi = i;
                    }
                }
                taken[bi] = true;
                pick.* = @intCast(bi);
                if (k == 0) top = bv;
                ex[k] = @exp(bv - top);
                total += ex[k];
            }
            for (w, 0..) |*v, k| v.* = bf16Round(ex[k] / total);
        }
        /// Every boundary writes the persistent residual in place before temporary ranges can be reused.
        pub fn finishLayer(o: *Self, h: Tensor) !void {
            const live = o.hidden orelse return error.Qwen4ResidualMissing;
            if (h.offset != live.offset or h.width != live.width or h.rows != live.rows) return error.Qwen4ResidualMoved;
            // A deferred writeback's branch and injection stay allocated until the next norm has read them, so each
            // layer starts above the last one's operands and the forward's scratch grows layer by layer. Past
            // `retain_limit` the writeback is encoded on its own here (the kernel ple and head flush with, the
            // same arithmetic) and the next layer starts at the layer mark again.
            var mark = o.layer_mark;
            if (o.pending_wb) |p| for ([_]Tensor{ p.branch, p.injection }) |t| {
                mark = @max(mark, t.offset + try t.bytes());
            };
            if (mark > o.retain_limit) {
                try o.flushWriteback();
                mark = o.layer_mark;
            }
            try o.scratch.rewind(mark);
        }
    };
}
