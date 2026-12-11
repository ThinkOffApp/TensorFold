//! Whole-prompt layer-major prefill: keeps chunk window = 16 for GDN/MoE scratch bounds while
//! visiting each layer once across all prompt tokens with a single deduplicated (<= experts) cache demand.
const std = @import("std");
const cfg = @import("config.zig");
const graph = @import("graph.zig");
const shared = @import("hybrid_graph");

/// Default cap per macro-block so temporary device buffers stay <= ~41 MB even on multi-thousand-token prompts
/// while keeping prompts up to 2048 tokens in a single layer-major pass over flash.
pub const max_macro_tokens: usize = 2048;

pub fn maxMacroTokens() usize {
    const raw = std.c.getenv("TF_QWEN4_PREFILL_MACRO") orelse return max_macro_tokens;
    const parsed = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch return max_macro_tokens;
    return @max(parsed, 16);
}

pub fn prefetchEnabled() bool {
    const raw = std.c.getenv("TF_QWEN4_PREFILL_PREFETCH") orelse return true;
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

    const h_bytes = align256(n * wide * 2);
    const mix_bytes = align256(n * c.hidden * 2);
    const inj_bytes = align256(n * c.streams * 2);
    const picks_bytes = align256(n * slots * 4);
    const weights_bytes = align256(n * slots * 4);
    const total_bytes = h_bytes + mix_bytes + inj_bytes + picks_bytes + weights_bytes;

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

    const picks_host = try e.a.alloc(u32, n * slots);
    defer e.a.free(picks_host);
    const unique_ids = try e.a.alloc(u32, c.experts);
    defer e.a.free(unique_ids);
    const seen = try e.a.alloc(bool, c.experts);
    defer e.a.free(seen);
    const warm_k = if (compute_logits) @min(n, warmRows()) else 0;
    const warm_cap = if (warm_k > 0) @min(ec.capacity(), geometry.layers.len * warm_k * c.top_k) else 0;
    const warm_keys = try e.a.alloc(usize, warm_cap);
    defer e.a.free(warm_keys);
    var warm_len: usize = 0;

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

    for (geometry.layers, 0..) |layer, i| {
        const l = state.layout.layers[i];
        const r = e.model.layers[i].routed orelse return error.Qwen4RoutedLayer;
        const pools = r.pools orelse return error.Qwen4RoutedLayer;

        // Pass 1: PLE + Attention + MLP HC + Router across all chunks for layer i.
        var off: usize = 0;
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

        // Single drain + single deduplicated expert demand for layer i across all N tokens.
        try ec.quiesce();
        const t0 = @TypeOf(ec.*).now();
        try e.gpu.read(picks_all, std.mem.sliceAsBytes(picks_host));
        const t1 = @TypeOf(ec.*).now();
        ec.ns_drain += t1 - t0;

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

        if (warm_k > 0 and warm_len < warm_keys.len) {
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

        // Pass 2: Routed MoE + shared expert + writeback across all chunks (100% cache hit).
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
    if (warm_len > 0) try ec.warmKeys(warm_keys[0..warm_len]);

    state.pos = start_pos + n;
    state.base_pos = start_pos + n;
    state.rows = 0;
    state.base_valid = false;
    state.phase = .ready;
    if (compute_logits) slot.has_logits = true;
}
