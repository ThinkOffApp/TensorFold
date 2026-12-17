//! Whole-prompt layer-major prefill: keeps chunk window = 16 for GDN/MoE scratch bounds while
//! visiting each layer once across all prompt tokens with a single deduplicated (<= experts) cache demand.
const std = @import("std");
const cfg = @import("config.zig");
const graph = @import("graph.zig");
const shared = @import("hybrid_graph");

/// Default cap per macro-block so temporary device buffers stay <= ~10.5 MB even on multi-thousand-token prompts.
/// TF_QWEN4_PREFILL_MACRO=N raises it (the phone app's fast mode uses 4096: fewer passes over flash, not exact);
/// unset keeps the 512-token passes the reference replies were made with.
pub const max_macro_tokens: usize = 512;

pub fn maxMacroTokens() usize {
    const raw = std.c.getenv("TF_QWEN4_PREFILL_MACRO") orelse return max_macro_tokens;
    const parsed = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch return max_macro_tokens;
    return @max(parsed, 16);
}

pub fn prefetchEnabled() bool {
    const raw = std.c.getenv("TF_QWEN4_PREFILL_PREFETCH") orelse return false;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

pub fn moeSgEnabled() bool {
    const raw = std.c.getenv("TF_QWEN4_PREFILL_MOE_SG") orelse return false;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

pub fn p1WideEnabled() bool {
    const raw = std.c.getenv("TF_QWEN4_PREFILL_P1_WIDE") orelse return false;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

pub fn enabled() bool {
    const raw = std.c.getenv("TF_QWEN4_PREFILL_LAYER_MAJOR") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

/// How many trailing prompt rows' routed experts per layer to warm at the end of prefill (0 = off, default 1).
pub fn warmRows() usize {
    const raw = std.c.getenv("TF_QWEN4_PREFILL_WARM_ROWS") orelse return 1;
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 1;
}

const warm_rank = @import("prefill_warm_rank.zig");

pub fn canUse(e: anytype, slot: anytype, len: usize) bool {
    const G = @TypeOf(e.gpu);
    if (!enabled()) return false;
    if (len <= slot.state.window) return false;
    if (e.trace != null or !e.c.routed()) return false;
    if (comptime !@TypeOf(e.weights).cacheable) return false;
    if (comptime !@hasDecl(G, "moeExperts") or !@hasDecl(G, "routerLogits")) return false;
    if (std.c.getenv("TF_QWEN4_EXPERT_REF") != null) return false;
    const ec = e.weights.expert_cache orelse return false;
    if (ec.capacity() < e.c.experts) return false;
    return true;
}

pub fn run(e: anytype, slot: anytype, tokens: []const u32, p: *cfg.Problem) !void {
    return runEach(e, slot, tokens, p, null);
}

/// `run`; after every macro block `each.block(tokens of the block)` is called (not for null), the device drained:
/// a reader of the streams tap takes the block's rows there, so the tap need not hold a whole prompt.
pub fn runEach(e: anytype, slot: anytype, tokens: []const u32, p: *cfg.Problem, each: anytype) !void {
    if (!e.healthy()) return error.Qwen4EngineFailed;
    _ = try e.slotOf(&slot.state);
    if (tokens.len == 0 or tokens.len > slot.state.layout.capacity - slot.state.pos) return error.Qwen4StateCapacity;
    for (tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
    const macro = maxMacroTokens();
    var at: usize = 0;
    while (at < tokens.len) {
        const end = @min(tokens.len, at + macro);
        try runMacro(e, slot, tokens[at..end], end == tokens.len, p);
        if (@TypeOf(each) != @TypeOf(null)) try each.block(tokens[at..end]);
        at = end;
    }
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

fn rowsOf(t: anytype, first: usize, len: usize) @TypeOf(t) {
    var v = t;
    v.offset += first * t.width * t.kind.bytes();
    v.rows = len;
    return v;
}

fn copyLayerRange(backend: anytype, state: anytype, src_frame: usize, range: anytype) !void {
    if (range.bytes == 0) return;
    const dst_off = state.layout.kv_bytes + range.offset;
    const src_off = state.layout.kv_bytes + src_frame * state.layout.state_bytes + range.offset;
    try backend.copy(state.buffer, dst_off, state.buffer, src_off, range.bytes);
}

fn hyper(o: anytype, g: shared.Geometry, layer: usize, boundary: shared.Boundary, h: anytype, inject: bool) !struct { mixed: @TypeOf(h), injection: ?@TypeOf(h) } {
    const normed = try o.hcNorm(layer, boundary, h, g.hidden, g.eps);
    const down = try o.hcProject(layer, boundary, .down, normed);
    const low = try o.hcActivate(down, g.streams);
    const up = try o.hcProject(layer, boundary, .up, low);
    const mixed = try o.hcMix(up, normed, g.streams);
    const injection = if (inject) try o.hcInjection(try o.hcProject(layer, boundary, .inject, normed), g.streams) else null;
    return .{ .mixed = mixed, .injection = injection };
}

fn runMacro(e: anytype, slot: anytype, tokens: []const u32, compute_logits: bool, p: *cfg.Problem) !void {
    const G = @TypeOf(e.gpu);
    const Tensor = @TypeOf(e.*).Tensor;
    const c = &e.c;
    const state = &slot.state;
    const ec = e.weights.expert_cache.?;
    const n = tokens.len;
    const chunk = state.window;
    const wide = c.wide();
    const slots = c.top_k + 1;
    if (state.phase != .ready) return error.Qwen4StatePhase;

    var ls: [cfg.max_layers]graph.Layer = undefined;
    const geometry = try graph.geometry(c, try graph.layers(c, &ls));

    const ExpertTile = @import("metal_moe.zig").ExpertTile;
    const use_moe_sg = comptime @hasDecl(G, "hasMoeSgGemm");
    const moe_sg = use_moe_sg and moeSgEnabled() and n >= 32 and e.gpu.hasMoeSgGemm();
    const max_tiles = if (moe_sg) c.experts + (n * c.top_k + 15) / 16 else 0;

    const h_bytes = align256(n * wide * 2);
    const mix_bytes = align256(n * c.hidden * 2);
    const inj_bytes = align256(n * c.streams * 2);
    const picks_bytes = align256(n * slots * 4);
    const weights_bytes = align256(n * slots * 4);
    const act_bytes = if (moe_sg) align256(n * slots * c.moe_intermediate * 2) else 0;
    const ys_bytes = if (moe_sg) align256(n * slots * c.hidden * 2) else 0;
    const y_bytes = if (moe_sg) align256(n * c.hidden * 2) else 0;
    const tiles_bytes = if (moe_sg) align256(max_tiles * @sizeOf(ExpertTile)) else 0;
    const total_bytes = h_bytes + mix_bytes + inj_bytes + picks_bytes + weights_bytes + act_bytes + ys_bytes + y_bytes + tiles_bytes;

    const buf = try e.backend.allocate(total_bytes);
    var drained = false;
    defer {
        if (!drained) e.backend.drain() catch {};
        e.backend.release(buf);
    }

    const h_all: Tensor = .{ .buffer = buf, .offset = 0, .rows = n, .width = wide, .kind = .bf16 };
    const mix_all: Tensor = .{ .buffer = buf, .offset = h_bytes, .rows = n, .width = c.hidden, .kind = .bf16 };
    const inj_all: Tensor = .{ .buffer = buf, .offset = h_bytes + mix_bytes, .rows = n, .width = c.streams, .kind = .bf16 };
    const picks_all: Tensor = .{ .buffer = buf, .offset = h_bytes + mix_bytes + inj_bytes, .rows = n, .width = slots, .kind = .f32 };
    const weights_all: Tensor = .{ .buffer = buf, .offset = h_bytes + mix_bytes + inj_bytes + picks_bytes, .rows = n, .width = slots, .kind = .f32 };
    const base_sg = h_bytes + mix_bytes + inj_bytes + picks_bytes + weights_bytes;
    const act_all: Tensor = .{ .buffer = buf, .offset = base_sg, .rows = n * slots, .width = c.moe_intermediate, .kind = .bf16 };
    const ys_all: Tensor = .{ .buffer = buf, .offset = base_sg + act_bytes, .rows = n * slots, .width = c.hidden, .kind = .bf16 };
    const y_all: Tensor = .{ .buffer = buf, .offset = base_sg + act_bytes + ys_bytes, .rows = n, .width = c.hidden, .kind = .bf16 };
    const tiles_offset = base_sg + act_bytes + ys_bytes + y_bytes;

    const tiles_host = try e.a.alloc(ExpertTile, max_tiles);
    defer e.a.free(tiles_host);
    const exp_counts = try e.a.alloc(u32, if (moe_sg) c.experts else 0);
    defer e.a.free(exp_counts);
    const exp_cursor = try e.a.alloc(u32, if (moe_sg) c.experts else 0);
    defer e.a.free(exp_cursor);
    const sorted_rows = try e.a.alloc(u32, if (moe_sg) n * c.top_k else 0);
    defer e.a.free(sorted_rows);
    const sorted_slots = try e.a.alloc(u32, if (moe_sg) n * c.top_k else 0);
    defer e.a.free(sorted_slots);

    const picks_host = try e.a.alloc(u32, n * slots);
    defer e.a.free(picks_host);
    const unique_ids = try e.a.alloc(u32, c.experts);
    defer e.a.free(unique_ids);
    const seen = try e.a.alloc(bool, c.experts);
    defer e.a.free(seen);
    // TF_QWEN4_PREFILL_WARM_RANKED=N,K (prefill_warm_rank.zig) takes the place of the trailing-rows warm.
    const ranked = if (compute_logits) warm_rank.fromEnv() else null;
    const ranked_k = if (ranked) |r| warm_rank.perLayer(r.per_layer, ec.capacity(), geometry.layers.len, c.experts) else 0;
    const warm_k = if (!compute_logits) 0 else if (ranked) |r| (if (ranked_k > 0) @min(n, r.rows) else 0) else @min(n, warmRows());
    const warm_cap = if (warm_k == 0) 0 else if (ranked != null) geometry.layers.len * ranked_k else @min(ec.capacity(), geometry.layers.len * warm_k * c.top_k);
    const warm_keys = try e.a.alloc(usize, warm_cap);
    defer e.a.free(warm_keys);
    var warm_len: usize = 0;
    const rank_count = try e.a.alloc(u32, if (ranked_k > 0) c.experts else 0);
    defer e.a.free(rank_count);
    const rank_last = try e.a.alloc(u32, rank_count.len);
    defer e.a.free(rank_last);
    const rank_ids = try e.a.alloc(u32, ranked_k);
    defer e.a.free(rank_ids);

    // Embed all N tokens into h_all on host, matching ops.embed exactly.
    {
        const emb = try e.a.alloc(u16, n * wide);
        defer e.a.free(emb);
        for (tokens, 0..) |token, r| {
            const first = emb[r * wide ..][0..c.hidden];
            try e.model.weights.lookup(e.model.embedding, token, first, p);
            for (1..c.streams) |s| @memcpy(emb[(r * c.streams + s) * c.hidden ..][0..c.hidden], first);
        }
        try e.backend.write(h_all.buffer, h_all.offset, std.mem.sliceAsBytes(emb));
    }

    const start_pos = state.pos;
    @memcpy(state.tokens[start_pos..][0..n], tokens);

    e.gpu.begin() catch |err| {
        e.fail();
        return err;
    };
    errdefer {
        e.fail();
        state.poison();
        state.base_valid = false;
        e.gpu.discard();
        ec.quiesce() catch {};
    }

    // Back up frame 0 -> frame 1 (base) and enter working state.
    try e.backend.copy(state.buffer, state.layout.kv_bytes + state.layout.state_bytes, state.buffer, state.layout.kv_bytes, state.layout.state_bytes);
    state.base_valid = true;
    state.phase = .working;

    // Patch multimodal visual embedding spans into all residual streams of h_all.
    if (state.vision) |v| {
        const row_bytes = c.hidden * 2;
        for (v.spans) |sp| {
            const lo = @max(start_pos, sp.at);
            const hi = @min(start_pos + n, sp.at + sp.n);
            if (hi <= lo) continue;
            var pos = lo;
            while (pos < hi) : (pos += 1) {
                const r_idx = pos - start_pos;
                const vis_off = (sp.row + (pos - sp.at)) * row_bytes;
                for (0..c.streams) |s_idx| {
                    const dst_off = h_all.offset + (r_idx * c.streams + s_idx) * row_bytes;
                    try e.backend.copy(h_all.buffer, dst_off, v.rows, vis_off, row_bytes);
                }
            }
        }
    }

    var ops: @import("gpu_ops.zig").Ops(G) = .{
        .gpu = &e.gpu,
        .model = &e.model,
        .scratch = &e.scratch,
        .host = e.a,
        .problem = p,
        .trace = null,
        .retain_limit = e.retain_limit,
    };
    const last_only_marker: [1]usize = .{0};
    ops.head_rows = &last_only_marker;

    const profile_raw = std.c.getenv("TF_QWEN4_PREFILL_PROFILE");
    const profile = profile_raw != null;
    const prof_detail = if (profile_raw) |pr| std.mem.eql(u8, std.mem.span(pr), "2") else false;
    var ns_pass1: u64 = 0;
    var ns_pass2: u64 = 0;
    var ns_ple: u64 = 0;
    var ns_attnhc: u64 = 0;
    var ns_gdn_proj: u64 = 0;
    var ns_gdn_kern: u64 = 0;
    var ns_qsa_proj: u64 = 0;
    var ns_qsa_kern: u64 = 0;
    var ns_post: u64 = 0;
    var ns_p2_gu: u64 = 0;
    var ns_p2_dn: u64 = 0;
    var ns_p2_sh: u64 = 0;
    var ns_p2_wb: u64 = 0;

    const p1_avail = act_bytes + ys_bytes;
    const p1_wide = moe_sg and p1WideEnabled() and n >= 64 and p1_avail >= 6 * 1024 * 1024;
    var p1_scratch = e.scratch;
    if (p1_wide) {
        p1_scratch.buffer = buf;
        p1_scratch.capacity = base_sg + p1_avail;
        p1_scratch.used = base_sg;
        p1_scratch.peak = base_sg;
    }
    var ops_p1 = ops;
    ops_p1.scratch = &p1_scratch;
    const mps_on = (if (std.c.getenv("TF_WO_MPS_GEMM")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else false) or
        (if (std.c.getenv("TF_WO_ANE_GEMM")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else false);
    const chunk_p1: usize = if (mps_on and n >= 1024 and p1_avail >= 96 * 1024 * 1024) 1024 else if (n >= 512 and p1_avail >= 48 * 1024 * 1024) 512 else if (n >= 256 and p1_avail >= 24 * 1024 * 1024) 256 else if (n >= 128 and p1_avail >= 12 * 1024 * 1024) 128 else 64;

    for (geometry.layers, 0..) |layer, i| {
        // TF_QWEN4_MEM_LAYERS (diagnostic): the footprint (MiB) as each layer's prefill starts.
        if (std.c.getenv("TF_QWEN4_MEM_LAYERS") != null) std.debug.print("QWEN4_MEM_LAYER {d} {d:.1}\n", .{ i, @import("mem_report.zig").mib(@import("mem_report.zig").footprint()) });
        const tp1 = if (profile) @TypeOf(ec.*).now() else 0;
        const l = state.layout.layers[i];
        const r = e.model.layers[i].routed orelse return error.Qwen4RoutedLayer;
        const pools = r.pools orelse return error.Qwen4RoutedLayer;

        // Pass 1: PLE + Attention + MLP HC + Router across all tokens for layer i.
        var off: usize = 0;
        if (p1_wide) {
            const t_ple = if (prof_detail) blk_t: { try e.gpu.submit(); try e.backend.drain(); try e.gpu.begin(); break :blk_t @TypeOf(ec.*).now(); } else 0;
            if (layer.ple) {
                const ple_step = if (state.lean) @min(chunk_p1, @as(usize, 128)) else chunk;
                while (off < n) : (off += ple_step) {
                    const len = @min(ple_step, n - off);
                    const src_frame: usize = if (state.lean) 2 else len + 1;
                    state.base_pos = start_pos + off;
                    state.pos = start_pos + off;
                    state.rows = len;
                    state.recorded[i] = false;
                    if (state.lean) {
                        try p1_scratch.rewind(base_sg);
                        ops_p1.hc_normed = null;
                        _ = try ops_p1.ple(i, state, tokens[off..][0..len], rowsOf(h_all, off, len));
                    } else {
                        try e.scratch.rewind(0);
                        ops.hc_normed = null;
                        _ = try ops.ple(i, state, tokens[off..][0..len], rowsOf(h_all, off, len));
                    }
                    try copyLayerRange(e.backend, state, src_frame, l.ple);
                }
            }
            if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_ple += @TypeOf(ec.*).now() - t_ple; try e.gpu.begin(); }

            // 1b. Attention HC in chunk_p1 batches (hits simdgroup_matrix GEMM).
            const t_ahc = if (prof_detail) @TypeOf(ec.*).now() else 0;
            off = 0;
            while (off < n) : (off += chunk_p1) {
                const len = @min(chunk_p1, n - off);
                try p1_scratch.rewind(base_sg);
                ops_p1.hc_normed = null;
                const attn = try hyper(&ops_p1, geometry, i, .attention, rowsOf(h_all, off, len), true);
                const mix_c = rowsOf(mix_all, off, len);
                const inj_c = rowsOf(inj_all, off, len);
                try e.backend.copy(mix_c.buffer, mix_c.offset, attn.mixed.buffer, attn.mixed.offset, len * c.hidden * 2);
                try e.backend.copy(inj_c.buffer, inj_c.offset, attn.injection.?.buffer, attn.injection.?.offset, len * c.streams * 2);
            }
            if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_attnhc += @TypeOf(ec.*).now() - t_ahc; try e.gpu.begin(); }

            // 1c. Attention / GDN: batched input/output Q8 GEMM (chunk_p1), recurrence/attention in chunk=16 sub-chunks.
            off = 0;
            while (off < n) : (off += chunk_p1) {
                const len = @min(chunk_p1, n - off);
                try p1_scratch.rewind(base_sg);
                ops_p1.hc_normed = null;
                const x_p = rowsOf(mix_all, off, len);
                switch (e.model.layers[i].mixer) {
                    .linear => |w| {
                        const t0 = if (prof_detail) @TypeOf(ec.*).now() else 0;
                        const input = try ops_p1.pack(x_p, &.{ w.qkv, w.z, w.b, w.a });
                        if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_gdn_proj += @TypeOf(ec.*).now() - t0; try e.gpu.begin(); }
                        const t1 = if (prof_detail) @TypeOf(ec.*).now() else 0;
                        const out = try p1_scratch.take(len, c.valueWidth(), .bf16);
                        const sums = try p1_scratch.take(len, c.valueWidth() / 32, .f32);
                        const prev_last_only = if (@hasField(G, "gdn_last_only")) e.gpu.gdn_last_only else false;
                        if (@hasField(G, "gdn_last_only")) e.gpu.gdn_last_only = true;
                        defer if (@hasField(G, "gdn_last_only")) {
                            e.gpu.gdn_last_only = prev_last_only;
                        };
                        if (state.lean) {
                            var sub: usize = 0;
                            while (sub < len) : (sub += 128) {
                                const slen = @min(@as(usize, 128), len - sub);
                                state.base_pos = start_pos + off + sub;
                                state.pos = start_pos + off + sub;
                                state.rows = slen;
                                state.recorded[i] = false;
                                try e.gpu.delta(w, state, i, rowsOf(input, sub, slen), rowsOf(out, sub, slen), rowsOf(sums, sub, slen));
                                try state.captured(i);
                                try copyLayerRange(e.backend, state, 2, l.conv);
                                try copyLayerRange(e.backend, state, 2, l.recurrent);
                            }
                        } else {
                            var sub: usize = 0;
                            while (sub < len) : (sub += chunk) {
                                const slen = @min(chunk, len - sub);
                                const src_frame: usize = slen + 1;
                                state.base_pos = start_pos + off + sub;
                                state.pos = start_pos + off + sub;
                                state.rows = slen;
                                state.recorded[i] = false;
                                try e.gpu.delta(w, state, i, rowsOf(input, sub, slen), rowsOf(out, sub, slen), rowsOf(sums, sub, slen));
                                try state.captured(i);
                                try copyLayerRange(e.backend, state, src_frame, l.conv);
                                try copyLayerRange(e.backend, state, src_frame, l.recurrent);
                            }
                        }
                        if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_gdn_kern += @TypeOf(ec.*).now() - t1; try e.gpu.begin(); }
                        const t2 = if (prof_detail) @TypeOf(ec.*).now() else 0;
                        try e.gpu.project(w.out, out, rowsOf(y_all, off, len));
                        if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_gdn_proj += @TypeOf(ec.*).now() - t2; try e.gpu.begin(); }
                    },
                    .indexed => |w| {
                        const t0 = if (prof_detail) @TypeOf(ec.*).now() else 0;
                        const input = try ops_p1.pack(x_p, &.{ w.q, w.k, w.v, w.index });
                        if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_qsa_proj += @TypeOf(ec.*).now() - t0; try e.gpu.begin(); }
                        const t1 = if (prof_detail) @TypeOf(ec.*).now() else 0;
                        const out = try p1_scratch.take(len, c.heads * c.head_dim, .bf16);
                        const qsa_mark = p1_scratch.used;
                        const qsa_free = p1_scratch.capacity - qsa_mark;
                        const qsa_step: usize = if (qsa_free >= 32 * 1024 * 1024) 64 else chunk;
                        var sub: usize = 0;
                        while (sub < len) : (sub += qsa_step) {
                            const slen = @min(qsa_step, len - sub);
                            if (qsa_step > chunk) try p1_scratch.rewind(qsa_mark) else try e.scratch.rewind(0);
                            state.base_pos = start_pos + off + sub;
                            state.pos = start_pos + off + sub;
                            state.rows = slen;
                            state.recorded[i] = false;
                            try e.gpu.indexed(if (qsa_step > chunk) &p1_scratch else &e.scratch, w, state, i, rowsOf(input, sub, slen), rowsOf(out, sub, slen));
                            try state.captured(i);
                        }
                        if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_qsa_kern += @TypeOf(ec.*).now() - t1; try e.gpu.begin(); }
                        const t2 = if (prof_detail) @TypeOf(ec.*).now() else 0;
                        try e.gpu.project(w.out, out, rowsOf(y_all, off, len));
                        if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_qsa_proj += @TypeOf(ec.*).now() - t2; try e.gpu.begin(); }
                    },
                }
            }

            // 1d. Writeback + MLP HC + Router in chunk_p1 batches.
            const t_post = if (prof_detail) @TypeOf(ec.*).now() else 0;
            off = 0;
            while (off < n) : (off += chunk_p1) {
                const len = @min(chunk_p1, n - off);
                try p1_scratch.rewind(base_sg);
                ops_p1.hc_normed = null;
                const h_c = try ops_p1.writeback(rowsOf(h_all, off, len), rowsOf(y_all, off, len), rowsOf(inj_all, off, len));
                const mlp = try hyper(&ops_p1, geometry, i, .mlp, h_c, true);
                try ops_p1.flushWriteback();
                const mix_c = rowsOf(mix_all, off, len);
                const inj_c = rowsOf(inj_all, off, len);
                try e.backend.copy(mix_c.buffer, mix_c.offset, mlp.mixed.buffer, mlp.mixed.offset, len * c.hidden * 2);
                try e.backend.copy(inj_c.buffer, inj_c.offset, mlp.injection.?.buffer, mlp.injection.?.offset, len * c.streams * 2);
                const logits = try p1_scratch.take(len, c.experts + 1, .f32);
                try e.gpu.routerLogits(r.router, r.shared_gate, mlp.mixed, logits);
                try e.gpu.moeRoute(logits, rowsOf(picks_all, off, len), rowsOf(weights_all, off, len), c.experts, c.top_k);
            }
            if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_post += @TypeOf(ec.*).now() - t_post; try e.gpu.begin(); }
        } else {
            while (off < n) : (off += chunk) {
                const len = @min(chunk, n - off);
                const src_frame: usize = if (state.lean) 2 else len + 1;
                state.base_pos = start_pos + off;
                state.pos = start_pos + off;
                state.rows = len;
                state.recorded[i] = false;

                try e.scratch.rewind(0);
                ops.hc_normed = null;
                var h_c = rowsOf(h_all, off, len);

                if (layer.ple) {
                    h_c = try ops.ple(i, state, tokens[off..][0..len], h_c);
                    try copyLayerRange(e.backend, state, src_frame, l.ple);
                }
                const attn = try hyper(&ops, geometry, i, .attention, h_c, true);
                const branch = switch (layer.kind) {
                    .linear_attention => try ops.delta(i, state, attn.mixed),
                    .indexed_attention => try ops.indexed(i, state, attn.mixed),
                };
                if (layer.kind == .linear_attention) {
                    try copyLayerRange(e.backend, state, src_frame, l.conv);
                    try copyLayerRange(e.backend, state, src_frame, l.recurrent);
                }
                h_c = try ops.writeback(h_c, branch, attn.injection.?);
                const mlp = try hyper(&ops, geometry, i, .mlp, h_c, true);
                try ops.flushWriteback();

                const mix_c = rowsOf(mix_all, off, len);
                const inj_c = rowsOf(inj_all, off, len);
                try e.backend.copy(mix_c.buffer, mix_c.offset, mlp.mixed.buffer, mlp.mixed.offset, len * c.hidden * 2);
                try e.backend.copy(inj_c.buffer, inj_c.offset, mlp.injection.?.buffer, mlp.injection.?.offset, len * c.streams * 2);

                const logits = try e.scratch.take(len, c.experts + 1, .f32);
                try e.gpu.routerLogits(r.router, r.shared_gate, mlp.mixed, logits);
                try e.gpu.moeRoute(logits, rowsOf(picks_all, off, len), rowsOf(weights_all, off, len), c.experts, c.top_k);
            }
        }

        // Single drain + single deduplicated expert demand for layer i across all N tokens.
        try ec.quiesce();
        const t0 = @TypeOf(ec.*).now();
        try e.gpu.read(picks_all, std.mem.sliceAsBytes(picks_host));
        const t1 = @TypeOf(ec.*).now();
        ec.ns_drain += t1 - t0;
        if (profile) ns_pass1 += t1 - tp1;

        @memset(seen, false);
        var u: usize = 0;
        for (0..n) |row| {
            for (picks_host[row * slots ..][0..c.top_k]) |id| {
                if (id >= c.experts) return error.InvalidExpert;
                if (!seen[id]) {
                    seen[id] = true;
                    unique_ids[u] = id;
                    u += 1;
                }
            }
        }
        const td = @TypeOf(ec.*).now();
        try ec.demandUnique(i, unique_ids[0..u], n);
        ec.ns_demand += @TypeOf(ec.*).now() - td;

        if (warm_k > 0 and ranked != null and warm_len < warm_keys.len) {
            const base = i * (c.experts + 1);
            const got = warm_rank.rank(picks_host, slots, c.top_k, n - warm_k, n, rank_count, rank_last, rank_ids);
            for (rank_ids[0..got]) |id| {
                if (warm_len == warm_keys.len) break;
                warm_keys[warm_len] = base + id;
                warm_len += 1;
            }
        } else if (warm_k > 0 and warm_len < warm_keys.len) {
            const per_layer = c.experts + 1;
            const base = i * per_layer;
            @memset(seen, false);
            var r_idx: usize = n - warm_k;
            while (r_idx < n) : (r_idx += 1) {
                for (picks_host[r_idx * slots ..][0..c.top_k]) |id| {
                    if (id < c.experts and !seen[id] and warm_len < warm_keys.len) {
                        seen[id] = true;
                        warm_keys[warm_len] = base + id;
                        warm_len += 1;
                    }
                }
            }
        }

        // Overlap layer i+1 expert flash reads with GPU execution of layer i Pass 2 + layer i+1 Pass 1.
        // At n >= 128 tokens (top_k=8 across 256 experts), >98% of layer i+1's experts will be routed.
        // Requiring capacity >= 2 * experts guarantees layer i's leased slots are never touched.
        if (prefetchEnabled() and i + 1 < geometry.layers.len and n >= 128 and ec.capacity() >= 2 * c.experts) {
            try ec.forecastLayer(i + 1);
        }

        // Pass 2: Routed MoE + shared expert + writeback across all tokens (100% cache hit).
        const tp2 = if (profile) @TypeOf(ec.*).now() else 0;
        if (moe_sg) {
            // 1. Counting-sort all (row, slot) routed pairs by expert id into BM=16 tiles on host (<0.1 ms).
            @memset(exp_counts, 0);
            for (0..n) |row| {
                for (0..c.top_k) |k_idx| {
                    exp_counts[picks_host[row * slots + k_idx]] += 1;
                }
            }
            var total_pairs: u32 = 0;
            for (0..c.experts) |eid| {
                exp_cursor[eid] = total_pairs;
                total_pairs += exp_counts[eid];
            }
            for (0..n) |row| {
                for (0..c.top_k) |k_idx| {
                    const out_idx: u32 = @intCast(row * slots + k_idx);
                    const eid = picks_host[out_idx];
                    const dst = exp_cursor[eid];
                    exp_cursor[eid] = dst + 1;
                    sorted_rows[dst] = @intCast(row);
                    sorted_slots[dst] = out_idx;
                }
            }
            var n_tiles: usize = 0;
            const use_ane_moe = (comptime @hasDecl(G, "runMoeAneJobs")) and !prof_detail and n >= 512 and blk_am: {
                const raw_am = std.c.getenv("TF_WO_ANE_MOE") orelse break :blk_am false;
                break :blk_am !std.mem.eql(u8, std.mem.span(raw_am), "0");
            };
            const ane_m_tile: usize = if (use_ane_moe) blk_m: {
                if (std.c.getenv("TF_WO_ANE_MOE_M")) |ptr| {
                    const v = std.fmt.parseInt(usize, std.mem.span(ptr), 10) catch 64;
                    if (v == 64 or v == 128) break :blk_m v;
                }
                break :blk_m if (n >= 2048) 128 else 64;
            } else 64;
            const ane_quota: usize = if (use_ane_moe) blk_q: {
                if (std.c.getenv("TF_WO_ANE_MOE_EXP")) |ptr| {
                    break :blk_q std.fmt.parseInt(usize, std.mem.span(ptr), 10) catch 128;
                }
                break :blk_q 128;
            } else 0;
            const MoeJob = if (comptime @hasDecl(G, "MoeAneJob")) G.MoeAneJob else struct { eid: u32, count: u32, rows: []const u32, out_idx: []const u32 };
            var ane_jobs_buf: [256]MoeJob = undefined;
            var n_ane_jobs: usize = 0;

            var base_pair: usize = 0;
            for (0..c.experts) |eid| {
                const cnt: usize = exp_counts[eid];
                var p_off: usize = 0;
                if (use_ane_moe and n_ane_jobs < ane_quota and cnt >= 32) {
                    const ane_take = @min(ane_m_tile, cnt);
                    ane_jobs_buf[n_ane_jobs] = .{
                        .eid = @intCast(eid),
                        .count = @intCast(ane_take),
                        .rows = sorted_rows[base_pair..][0..ane_take],
                        .out_idx = sorted_slots[base_pair..][0..ane_take],
                    };
                    n_ane_jobs += 1;
                    p_off = ane_take;
                }
                while (p_off < cnt) : (p_off += 32) {
                    const take = @min(32, cnt - p_off);
                    var tile: ExpertTile = .{ .eid = @intCast(eid), .count = @intCast(take), .row = @splat(0), .out_idx = @splat(0) };
                    for (0..take) |t_i| {
                        tile.row[t_i] = sorted_rows[base_pair + p_off + t_i];
                        tile.out_idx[t_i] = sorted_slots[base_pair + p_off + t_i];
                    }
                    tiles_host[n_tiles] = tile;
                    n_tiles += 1;
                }
                base_pair += cnt;
            }
            if (n_tiles > 0) try e.backend.write(buf, tiles_offset, std.mem.sliceAsBytes(tiles_host[0..n_tiles]));

            // 2. Full-macro fused Gate+Up+SwiGLU and Down simdgroup_matrix GEMM across GPU tiles.
            const t_gu = if (prof_detail) @TypeOf(ec.*).now() else 0;
            if (n_tiles > 0) try e.gpu.moeExpertsGateUpActSg(pools, mix_all, buf, tiles_offset, n_tiles, act_all);
            if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_p2_gu += @TypeOf(ec.*).now() - t_gu; try e.gpu.begin(); }
            const t_dn = if (prof_detail) @TypeOf(ec.*).now() else 0;
            if (n_tiles > 0) try e.gpu.moeExpertsDownSg(pools, act_all, buf, tiles_offset, n_tiles, ys_all);
            if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_p2_dn += @TypeOf(ec.*).now() - t_dn; try e.gpu.begin(); }

            if (n_ane_jobs > 0) {
                // Submit GPU's routed MoE tiles asynchronously, then run ANE's disjoint expert jobs concurrently on CPU+ANE!
                try e.gpu.submit();
                const ane_ok = e.gpu.runMoeAneJobs(pools, mix_all, ys_all, ane_jobs_buf[0..n_ane_jobs], ane_m_tile);
                try e.backend.drain();
                try e.gpu.begin();
                if (!ane_ok) return error.Qwen4RoutedShape;
            }

            // 3. Shared expert in 1024-token chunks (hits MPSMatrixMultiplication / sg64) into y_all.
            const t_sh = if (prof_detail) @TypeOf(ec.*).now() else 0;
            const sh_chunk: usize = if (mps_on and n >= 1024) 1024 else 512;
            off = 0;
            while (off < n) : (off += sh_chunk) {
                const len = @min(sh_chunk, n - off);
                try e.scratch.rewind(0);
                ops.hc_normed = null;
                const x_s = rowsOf(mix_all, off, len);
                const y_s = rowsOf(y_all, off, len);
                const sa = try e.scratch.take(len, @intCast(r.shared.gate.params.n), .bf16);
                const fused_sh = if (comptime @hasDecl(G, "projectPairSwiglu")) try e.gpu.projectPairSwiglu(r.shared.gate, r.shared.up, x_s, sa) else false;
                if (!fused_sh) {
                    const sg = try ops.project(r.shared.gate, x_s);
                    const su = try ops.project(r.shared.up, x_s);
                    try e.gpu.swiglu(sg, su, sa);
                }
                try e.gpu.project(r.shared.down, sa, y_s);
            }
            if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_p2_sh += @TypeOf(ec.*).now() - t_sh; try e.gpu.begin(); }

            // 4. Fused combine (routed + shared) and branch writeback into h_all in one dispatch.
            const t_wb = if (prof_detail) @TypeOf(ec.*).now() else 0;
            if (comptime @hasDecl(G, "moeCombineWriteback")) {
                try e.gpu.moeCombineWriteback(ys_all, weights_all, y_all, inj_all, h_all, c.top_k);
            } else {
                try e.gpu.moeCombineShared(ys_all, weights_all, y_all, c.top_k);
                off = 0;
                while (off < n) : (off += 2048) {
                    const len = @min(@as(usize, 2048), n - off);
                    try e.scratch.rewind(0);
                    ops.hc_normed = null;
                    _ = try ops.writeback(rowsOf(h_all, off, len), rowsOf(y_all, off, len), rowsOf(inj_all, off, len));
                    try ops.flushWriteback();
                }
            }
            if (prof_detail) { try e.gpu.submit(); try e.backend.drain(); ns_p2_wb += @TypeOf(ec.*).now() - t_wb; try e.gpu.begin(); }
        } else {
            off = 0;
            while (off < n) : (off += chunk) {
                const len = @min(chunk, n - off);
                try e.scratch.rewind(0);
                ops.hc_normed = null;
                const y_c = try e.scratch.take(len, c.hidden, .bf16);
                try ops.routedLoaded(pools, r.shared, rowsOf(mix_all, off, len), rowsOf(picks_all, off, len), rowsOf(weights_all, off, len), y_c, len * slots);
                _ = try ops.writeback(rowsOf(h_all, off, len), y_c, rowsOf(inj_all, off, len));
                try ops.flushWriteback();
            }
        }
        if (profile) {
            try e.gpu.submit();
            try e.backend.drain();
            ns_pass2 += @TypeOf(ec.*).now() - tp2;
            try e.gpu.begin();
        }
    }
    if (profile) {
        std.debug.print("QWEN4_PREFILL_PROFILE rows={d} pass1_ms={d:.1} pass2_ms={d:.1}\n", .{
            n,
            @as(f64, @floatFromInt(ns_pass1)) / 1e6,
            @as(f64, @floatFromInt(ns_pass2)) / 1e6,
        });
        if (prof_detail) {
            std.debug.print("QWEN4_P1_DETAIL ple={d:.1} attnhc={d:.1} gdn_proj={d:.1} gdn_kern={d:.1} qsa_proj={d:.1} qsa_kern={d:.1} post={d:.1}\n", .{
                @as(f64, @floatFromInt(ns_ple)) / 1e6,
                @as(f64, @floatFromInt(ns_attnhc)) / 1e6,
                @as(f64, @floatFromInt(ns_gdn_proj)) / 1e6,
                @as(f64, @floatFromInt(ns_gdn_kern)) / 1e6,
                @as(f64, @floatFromInt(ns_qsa_proj)) / 1e6,
                @as(f64, @floatFromInt(ns_qsa_kern)) / 1e6,
                @as(f64, @floatFromInt(ns_post)) / 1e6,
            });
            std.debug.print("QWEN4_P2_DETAIL gate_up={d:.1} down={d:.1} shared={d:.1} comb_wb={d:.1}\n", .{
                @as(f64, @floatFromInt(ns_p2_gu)) / 1e6,
                @as(f64, @floatFromInt(ns_p2_dn)) / 1e6,
                @as(f64, @floatFromInt(ns_p2_sh)) / 1e6,
                @as(f64, @floatFromInt(ns_p2_wb)) / 1e6,
            });
        }
    }

    // Every row's streams after the last layer (the readout below norms the last row alone).
    if (e.streams_tap) |*t| try t.append(e.backend, h_all.buffer, h_all.offset, n);

    if (compute_logits) {
        try e.scratch.rewind(0);
        ops.hc_normed = null;
        const readout = try hyper(&ops, geometry, 0, .readout, rowsOf(h_all, n - 1, 1), false);
        ops.head_rows = &last_only_marker;
        const logits = try ops.head(readout.mixed);
        try e.backend.copy(slot.last, 0, logits.buffer, logits.offset, e.plan.last_logits);
    }

    try e.gpu.submit();
    try e.backend.drain();
    drained = true;
    try ec.quiesce();
    if (warm_len > 0) try ec.warmKeys(warm_keys[0..warm_len], ranked != null);

    state.pos = start_pos + n;
    state.base_pos = start_pos + n;
    state.rows = 0;
    state.base_valid = false;
    state.phase = .ready;
    if (compute_logits) slot.has_logits = true;
}
