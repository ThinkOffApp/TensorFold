//! TF_QWEN4_MTP=1: the checkpoint's MTP head on the device, drafting one token ahead of the main model.
//!
//! After the main model picks the token at p + 1, the head guesses the token at p + 2 and the main model reads both
//! in one two-row forward. The first row's logits give the real token at p + 2; if it is the guess, the second
//! row's logits are the next token's and one forward made two tokens. The main model's own logits decide every
//! token, so the reply is the one a forward a token gives (the caller keeps or drops the second row: state.zig,
//! `banked`). The head only has to guess well.
//!
//! The head is one layer of the main model's indexed-attention kind (mtp_head.zig says how it is wired), so it
//! runs through the main model's own operators (gpu_ops.zig) on a one-layer model of its weights: the
//! hyper-connections, the attention with its own key/value cache (the indexer included), the output head, which is
//! the main model's. Its own are the input (two norms on the host, two projections and a sum on the device) and the
//! routed feed-forward, whose experts come one of two ways:
//!   at 4 bit from a file beside the checkpoint (mtp_experts.zig), as one more layer of the expert cache: routed on
//!     the device, made resident in the cache's slots and computed by the main expert kernels (one drain a guess);
//!   else BF16 as the checkpoint ships them, all resident (1.5 GiB), an expert a buffer, picked on the host from
//!     the device's router logits (one drain a guess).
//!
//! One head row stands for one position of the main stream and needs that position's residual streams
//! (streams_tap.zig) and the token after it. Rows whose next token is already known when they reach the head only
//! enter its cache (`took` of a prompt, the first row of a kept pair); the newest row waits for its token and
//! then guesses (`guess`).
const std = @import("std");
const graph = @import("hybrid_graph");
const wo = @import("core").weight_only;
const cfg = @import("config.zig");
const layout_ = @import("state_layout.zig");
const math = @import("mtp_math.zig");
const host = @import("mtp_head.zig");
const experts_file = @import("mtp_experts.zig");
const mtp_gate = @import("mtp_gate.zig");

pub fn on() bool {
    const raw = std.c.getenv("TF_QWEN4_MTP") orelse return false;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

pub const max_depth: usize = 8;

/// TF_QWEN4_MTP_DEPTH (default 1; 2..8): how many draft tokens the MTP head chains per verify pass.
pub fn depthFromEnv() usize {
    const raw = std.c.getenv("TF_QWEN4_MTP_DEPTH") orelse return 1;
    const v = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 1;
    return std.math.clamp(v, 1, max_depth);
}

/// TF_QWEN4_MTP_CHAIN_MIN_P (default 0.25): stop chaining additional draft tokens when the previous draft token's
/// MTP probability drops below this threshold.
pub fn chainMinPFromEnv() f32 {
    const raw = std.c.getenv("TF_QWEN4_MTP_CHAIN_MIN_P") orelse return 0.25;
    const v = std.fmt.parseFloat(f32, std.mem.span(raw)) catch 0.25;
    return std.math.clamp(v, 0.0, 1.0);
}

/// TF_QWEN4_MTP_ADAPT (default 1): dynamically adapt chained draft depth (0..depth) using cumulative landing
/// probability vs measured per-row verify cost in mtp_gate.Set to 0 for fixed chain_min_p behavior.
pub fn adaptFromEnv() bool {
    const raw = std.c.getenv("TF_QWEN4_MTP_ADAPT") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

pub const Counts = struct {
    /// Head rows that ran to a guess, and rows that only entered the cache.
    guesses: u64 = 0,
    absorbed: u64 = 0,
    /// Wall time of the guesses' head passes (their drains included).
    guess_ns: u64 = 0,
    /// Of a guess's routed experts, those the guess before had read too (over `pairs` consecutive guesses).
    reused: u64 = 0,
    pairs: u64 = 0,
};

/// The head's best token for a position and the probability its own softmax gives that token.
pub const Guess = struct { token: u32, p: f32 };

pub fn Draft(comptime G: type) type {
    const B = G.Storage;
    const Engine = @import("engine.zig").Engine(G);
    const Model = @import("model.zig").Model(B);
    const Ops = @import("gpu_ops.zig").Ops(G);
    const Tensor = Ops.Tensor;
    return struct {
        const Self = @This();
        const Expert = struct { gate_up: Model.Matrix, down: Model.Matrix };
        /// What the attention operator asks of a stream's state: where its keys and values are, and the position
        /// of the first row it reads.
        const Cache = struct {
            const View = struct { buffer: B.Buffer, offset: usize, len: usize };
            buffer: B.Buffer,
            layout: layout_.Layout,
            base_pos: usize = 0,
            pub fn kv(s: *const Cache, range: layout_.Range) !View {
                if (range.offset > s.layout.kv_bytes or range.bytes > s.layout.kv_bytes - range.offset) return error.Qwen4StateRange;
                return .{ .buffer = s.buffer, .offset = range.offset, .len = range.bytes };
            }
            pub fn captured(_: *Cache, _: usize) !void {}
        };
        /// A multi-row forward's `after`: rows `0 .. rows - 2`'s logits into `to` (the engine keeps the last row's).
        pub const First = struct {
            to: B.Buffer,
            len: usize,
            pub fn encode(f: First, g: *G, logits: Tensor, _: []const Engine.Segment) !void {
                if (logits.rows < 2 or logits.kind != .bf16 or logits.width * 2 != f.len) return error.Qwen4MtpPair;
                try g.backend.copy(f.to, 0, logits.buffer, logits.offset, (logits.rows - 1) * f.len);
            }
        };
        /// The rows a decode step can leave waiting (up to max_depth + 1 kept tokens), with room to spare.
        const waiting_rows = max_depth + 4;
        const window = 64;
        /// Trimmed draft lm_head spans for Qwen4's 248,320 vocab: [0..98304) + [248032..248320) = 98,592 tokens (39.7%).
        /// Cuts MTP lm_head DRAM bandwidth by 60.3% with zero extra memory; falls back to full vocab on CJK/rare tokens.
        const trim_lo_n: usize = 98304;
        const trim_hi_start: usize = 248032;
        const trim_hi_n: usize = 288;

        a: std.mem.Allocator,
        e: *Engine,
        model: Model,
        fc_embedding: Model.Matrix,
        fc_hidden: Model.Matrix,
        /// The two input norms' weights (BF16), copied: the checkpoint's own bytes may be unmapped.
        norm_embedding: []const u8,
        norm_hidden: []const u8,
        router: Model.Matrix,
        shared_gate: Model.Matrix,
        shared: Model.Dense,
        /// The BF16 experts; empty with `pools`.
        experts: []Expert,
        /// The 4-bit experts: the expert cache's slots as the main layers' pools name them, with the head's
        /// own part of the slot map (the layer after the model's last).
        pools: ?Model.Pools = null,
        cache: Cache,
        /// The first row's logits of a two-row forward.
        first: B.Buffer,
        owned: std.ArrayList(B.Buffer) = .empty,
        /// Bytes of the head's weights on the device, and of its cache and the first-row logits.
        weight_bytes: u64 = 0,
        state_bytes: u64 = 0,
        /// Head rows so far: the head's cache stands for the main stream's positions [0, pos).
        pos: usize = 0,
        /// Main rows the head has not read yet, oldest first: their streams and the token each of them read.
        waiting: []u16,
        /// Residual stream output from the previous chained MTP draft step (`c.wide()` bf16 words).
        chain_row: []u16,
        depth: usize = 1,
        trimmed_head: bool = false,
        use_full_head: bool = false,
        head_lo: Model.Matrix = undefined,
        head_hi: Model.Matrix = undefined,
        waiting_tokens: [waiting_rows]u32 = @splat(0),
        waiting_len: usize = 0,
        /// The head's rows no longer follow the main stream (a failed pass, a full cache): no guesses until `restart`.
        lost: bool = false,
        last_picks: [host.max_top_k]u32 = @splat(0),
        have_picks: bool = false,
        counts: Counts = .{},
        problem: cfg.Problem = .{},

        /// Places the head beside the main model and makes the engine keep every row's streams (its last step:
        /// a head that cannot be opened leaves the engine as it was).
        pub fn open(a: std.mem.Allocator, e: *Engine) !*Self {
            const c = &e.c;
            if (e.streams_tap != null) return error.Qwen4StreamsTapOpen;
            if (c.top_k > host.max_top_k or c.streams > 8) return error.Qwen4MtpLayout;
            // The experts at 4 bit when the cache holds them as a layer; a file that was named or found but
            // cannot be used fails the head (mtp_experts.zig says why not BF16 then).
            switch (e.reader.head_experts orelse .none) {
                .failed => |err| return err,
                else => {},
            }
            const pooled: ?usize = if (comptime @TypeOf(e.weights).cacheable) (if (e.weights.expert_cache) |ec| ec.extra_layer else null) else null;
            if (pooled == null) if (std.c.getenv("TF_QWEN4_MTP_EXPERTS")) |raw| {
                if (std.mem.span(raw).len != 0) return error.Qwen4MtpExpertsNeedCache;
            };
            const w = try host.Weights.openParts(&e.reader, c, .{ .tables = false, .experts = pooled == null });
            // On a lazily mapped checkpoint each of the head's tensors was mapped by itself; everything kept is a
            // copy (device buffers, the two norms), so they are unmapped again on the way out.
            defer if (e.reader.lazy) e.reader.checkpoint.unmapLazy();
            const norm_embedding = try a.dupe(u8, w.norm_embedding);
            errdefer a.free(norm_embedding);
            const norm_hidden = try a.dupe(u8, w.norm_hidden);
            errdefer a.free(norm_hidden);
            const d = try a.create(Self);
            errdefer a.destroy(d);
            d.* = .{ .a = a, .e = e, .model = undefined, .fc_embedding = undefined, .fc_hidden = undefined, .norm_embedding = norm_embedding, .norm_hidden = norm_hidden, .router = undefined, .shared_gate = undefined, .shared = undefined, .experts = &.{}, .cache = undefined, .first = undefined, .waiting = &.{}, .chain_row = &.{} };
            errdefer {
                for (d.owned.items) |buffer| e.backend.release(buffer);
                d.owned.deinit(a);
            }
            const hidden = c.hidden;
            const moe = c.moe_intermediate;
            var arena: std.heap.ArenaAllocator = .init(a);
            errdefer arena.deinit();
            const mem = arena.allocator();
            d.fc_embedding = try d.matrix(w.fc_embedding, hidden, hidden);
            d.fc_hidden = try d.matrix(w.fc_hidden, hidden, hidden);
            d.router = try d.matrix(w.router, c.experts, hidden);
            d.shared_gate = try d.matrix(w.shared_gate, 1, hidden);
            d.shared = .{ .gate = try d.matrix(w.shared_gate_proj, c.shared_intermediate, hidden), .up = try d.matrix(w.shared_up, c.shared_intermediate, hidden), .down = try d.matrix(w.shared_down, hidden, c.shared_intermediate) };
            if (pooled) |layer| {
                if (comptime !@TypeOf(e.weights).cacheable) unreachable;
                const ec = e.weights.expert_cache.?;
                // every layer's pools name the cache's slabs alike; the head's differ in their part of the map
                var pools: Model.Pools = for (e.model.layers) |main| {
                    if (main.routed) |r| if (r.pools) |p| break p;
                } else return error.Qwen4MtpLayout;
                if (pools.cache != ec) return error.Qwen4MtpLayout;
                pools.map_offset = ec.mapOffset(layer);
                const scales = try a.alloc(f32, c.experts);
                defer a.free(scales);
                for (0..@import("expert_cache.zig").projections.len) |p| {
                    try experts_file.globals(&e.reader, p, scales);
                    try ec.setGlobals(layer, p, scales);
                }
                d.pools = pools;
                d.experts = &.{};
            } else {
                d.experts = try mem.alloc(Expert, c.experts);
                const gu = 2 * moe * hidden * 2;
                const dn = hidden * moe * 2;
                for (d.experts, 0..) |*x, i| x.* = .{
                    // an expert's gate rows, then its up rows: one projection gives both halves
                    .gate_up = try d.matrix(w.gate_up[i * gu ..][0..gu], 2 * moe, hidden),
                    .down = try d.matrix(w.down[i * dn ..][0..dn], hidden, moe),
                };
            }
            const l = "mtp.layers.0.self_attn.";
            const index = (try e.reader.checkpoint.expect(l ++ "indexer.index_qk_proj.weight", .bf16, &.{ (c.index_heads + 1) * c.index_dim, hidden })).bytes;
            const iqn = (try e.reader.checkpoint.expect(l ++ "indexer.q_layernorm.weight", .bf16, &.{c.index_dim})).bytes;
            const ikn = (try e.reader.checkpoint.expect(l ++ "indexer.k_layernorm.weight", .bf16, &.{c.index_dim})).bytes;
            const layers = try mem.alloc(Model.Layer, 1);
            layers[0] = .{
                .attention = try d.hc(w.attention),
                .mlp = try d.hc(w.mlp),
                .dense = null,
                .routed = null,
                .mixer = .{ .indexed = .{
                    .q = try d.matrix(w.q, 2 * c.heads * c.head_dim, hidden),
                    .k = try d.matrix(w.k, c.kv_heads * c.head_dim, hidden),
                    .v = try d.matrix(w.v, c.kv_heads * c.head_dim, hidden),
                    .out = try d.matrix(w.o, hidden, c.heads * c.head_dim),
                    .index = try d.matrix(index, (c.index_heads + 1) * c.index_dim, hidden),
                    .qn = try d.norm(w.q_norm),
                    .kn = try d.norm(w.k_norm),
                    .iqn = try d.norm(iqn),
                    .ikn = try d.norm(ikn),
                } },
                .ple = null,
            };
            // The output head and the embedding table are the main model's.
            d.model = .{ .storage = arena, .weights = &e.weights, .c = c, .layers = layers, .readout = try d.hc(w.mixer), .head = e.model.head, .embedding = e.model.embedding };
            // Zero-copy trimmed draft lm_head views for Qwen4's 248,320 vocab (TF_QWEN4_MTP_FULL_HEAD=1 disables).
            const force_full = if (std.c.getenv("TF_QWEN4_MTP_FULL_HEAD")) |raw| !std.mem.eql(u8, std.mem.span(raw), "0") else false;
            const hm = e.model.head;
            if (!force_full and c.vocab == trim_hi_start + trim_hi_n and hm.params.n == c.vocab and hm.params.group == 64 and hm.params.scale_kind == .bf16 and @rem(hm.params.k, 64) == 0 and (hm.params.format == .mlx4 or hm.params.format == .mlx8 or hm.params.format == .bf16)) {
                const hk: usize = @intCast(hm.params.k);
                const row_w: usize = switch (hm.params.format) {
                    .mlx4 => hk / 2,
                    .mlx8 => hk,
                    .bf16 => hk * 2,
                    else => unreachable,
                };
                const row_sb: usize = if (hm.params.format == .bf16) 0 else (hk / 64) * 2;
                var lo_p = hm.params;
                lo_p.n = @intCast(trim_lo_n);
                var hi_p = hm.params;
                hi_p.n = @intCast(trim_hi_n);
                d.head_lo = .{ .weight = hm.weight, .scales = hm.scales, .biases = hm.biases, .params = lo_p, .w_offset = hm.w_offset, .s_offset = hm.s_offset, .b_offset = hm.b_offset };
                d.head_hi = .{ .weight = hm.weight, .scales = hm.scales, .biases = hm.biases, .params = hi_p, .w_offset = hm.w_offset + trim_hi_start * row_w, .s_offset = hm.s_offset + trim_hi_start * row_sb, .b_offset = hm.b_offset + trim_hi_start * row_sb };
                d.trimmed_head = true;
            }
            d.weight_bytes = 0;
            for (d.owned.items) |buffer| d.weight_bytes += buffer.length();
            // One indexed layer's keys, values, index keys and pooled index keys, as a stream's state lays them out.
            const capacity = e.o.capacity;
            var lay: layout_.Layout = .{ .count = 1, .capacity = capacity, .ratio = c.index_ratio };
            var end: usize = 0;
            const row = c.kv_heads * c.head_dim * 2;
            for ([_]*layout_.Range{ &lay.layers[0].key, &lay.layers[0].value, &lay.layers[0].index, &lay.layers[0].pooled }, [_]usize{ capacity * row, capacity * row, capacity * c.index_dim * 2, @max(1, capacity / c.index_ratio) * c.index_dim * 2 }) |range, bytes| {
                range.* = .{ .offset = (end + 15) & ~@as(usize, 15), .bytes = bytes };
                end = range.offset + bytes;
            }
            lay.kv_bytes = end;
            const kv = try e.backend.allocate(end);
            try d.owned.append(a, kv);
            @memset(kv.contents()[0..end], 0);
            d.cache = .{ .buffer = kv, .layout = lay };
            d.depth = depthFromEnv();
            d.first = try e.backend.allocate(d.depth * c.vocab * 2);
            try d.owned.append(a, d.first);
            d.state_bytes = end + d.depth * c.vocab * 2;
            d.waiting = try a.alloc(u16, waiting_rows * c.wide());
            errdefer a.free(d.waiting);
            d.chain_row = try a.alloc(u16, c.wide());
            errdefer a.free(d.chain_row);
            // The tap holds the rows of one forward or one prefill block: the caller hands them over (`took`) after
            // each (`tap_rows`).
            try e.tapStreams(tapRows(e));
            // A two-row decode forward reads ahead like a one-row one (TF_QWEN4_MTP_AHEAD=0: it does not, which
            // reads fewer bytes a token and takes longer).
            const ahead = if (std.c.getenv("TF_QWEN4_MTP_AHEAD")) |raw| !std.mem.eql(u8, std.mem.span(raw), "0") else true;
            if (ahead) e.ahead_rows = d.depth + 1;
            if (@hasField(G, "decode_rows")) e.gpu.decode_rows = d.depth + 1;
            // the cache splits such a forward's demand and chooses its read-ahead as it does one row's
            if (comptime @TypeOf(e.weights).cacheable) if (e.weights.expert_cache) |ec| {
                ec.pair_rows = d.depth + 1;
            };
            return d;
        }
        /// The most rows the engine reads between two `took`s: a prefill block (prefill_layer_major.zig), a
        /// prompt window, a decode pair.
        pub fn tapRows(e: *const Engine) usize {
            return @min(e.o.capacity, @max(@import("prefill_layer_major.zig").maxMacroTokens(), @max(e.o.window, 2)));
        }
        /// The engine is drained: nothing queued reads the head's buffers.
        pub fn close(d: *Self) void {
            for (d.owned.items) |buffer| d.e.backend.release(buffer);
            d.owned.deinit(d.a);
            d.model.storage.deinit();
            d.a.free(d.waiting);
            d.a.free(d.chain_row);
            d.a.free(d.norm_embedding);
            d.a.free(d.norm_hidden);
            d.a.destroy(d);
        }
        fn put(d: *Self, bytes: []const u8) !B.Buffer {
            const buffer = try d.e.backend.upload(bytes);
            errdefer d.e.backend.release(buffer);
            try d.owned.append(d.a, buffer);
            return buffer;
        }
        /// A BF16 matrix as the checkpoint stores it (the projection kernels read that format as it is).
        fn matrix(d: *Self, bytes: []const u8, n: usize, k: usize) !Model.Matrix {
            if (bytes.len != n * k * 2) return error.Qwen4MtpLayout;
            const p: wo.Params = .{ .rows = 1, .n = @intCast(n), .k = @intCast(k), .format = .bf16, .group = 64, .scale_kind = .bf16 };
            _ = try wo.validate(p);
            return .{ .weight = try d.put(bytes), .scales = d.e.weights.dummy, .biases = d.e.weights.dummy, .params = p };
        }
        /// A centred norm's weight as the kernels read it: fp32, 1 + the stored value (device_weights.zig).
        fn norm(d: *Self, bytes: []const u8) !Model.Norm {
            const centred = d.e.c.norm_weights == .hf_gamma;
            const wide = try d.a.alloc(f32, bytes.len / 2);
            defer d.a.free(wide);
            for (wide, 0..) |*v, i| v.* = math.at(bytes, i) + @as(f32, if (centred) 1 else 0);
            return .{ .buffer = try d.put(std.mem.sliceAsBytes(wide)), .centered = centred, .mid_bf16 = true };
        }
        fn hc(d: *Self, w: host.Hc) !Model.Hc {
            const c = &d.e.c;
            return .{
                .norm = try d.norm(w.norm),
                .down = try d.matrix(w.down, c.lowrank, c.wide()),
                .up = try d.matrix(w.up, c.wide(), c.lowrank),
                .inject = if (w.inject) |m| try d.matrix(m, c.streams, c.wide()) else null,
            };
        }
        /// The main stream started over.
        pub fn restart(d: *Self) void {
            d.pos = 0;
            d.waiting_len = 0;
            d.lost = false;
            d.have_picks = false;
            d.use_full_head = false;
        }
        fn noteToken(d: *Self, token: u32) void {
            if (token >= trim_lo_n and token < trim_hi_start) d.use_full_head = true;
        }
        fn lose(d: *Self) void {
            d.lost = true;
            d.waiting_len = 0;
        }
        /// The main model kept the rows that read `tokens`, and their streams are the tap's first rows (the caller
        /// then sets the tap's count to 0: at most `tapRows` rows between two calls). A row or two wait for the
        /// next `guess`; a prompt enters the cache now, all but its last row.
        pub fn took(d: *Self, tokens: []const u32) !void {
            if (d.lost or tokens.len == 0) return;
            for (tokens) |tok| d.noteToken(tok);
            const tap = &d.e.streams_tap.?;
            const wide = d.e.c.wide();
            if (tap.rows < tokens.len or tap.row_bytes != wide * 2) return d.lose();
            const words: [*]const u16 = @ptrCast(@alignCast(tap.buffer.contents()));
            if (d.waiting_len + tokens.len > waiting_rows) {
                var rows: [window][]const u16 = undefined;
                var nexts: [window]u32 = undefined;
                // Size the prompt-absorption chunk from the engine's scratch budget (~512 KB/row at full context)
                // so long prompts take 4x fewer GPU submits than window=16 while staying well inside scratch.
                const chunk = @max(@as(usize, 16), @min(window, (d.e.plan.scratch / (512 * 1024)) & ~@as(usize, 15)));
                var n: usize = 0;
                // the waiting rows, then the prompt's; each row's next token is the one the row after it read
                const total = d.waiting_len + tokens.len;
                for (0..total - 1) |i| {
                    rows[n] = if (i < d.waiting_len) d.waiting[i * wide ..][0..wide] else words[(i - d.waiting_len) * wide ..][0..wide];
                    nexts[n] = if (i + 1 < d.waiting_len) d.waiting_tokens[i + 1] else tokens[i + 1 - d.waiting_len];
                    n += 1;
                    if (n == chunk or i + 2 == total) {
                        _ = d.run(rows[0..n], nexts[0..n], false, null) catch |err| return d.failed(err);
                        n = 0;
                    }
                }
                d.waiting_len = 0;
                @memcpy(d.waiting[0..wide], words[(tokens.len - 1) * wide ..][0..wide]);
                d.waiting_tokens[0] = tokens[tokens.len - 1];
                d.waiting_len = 1;
                return;
            }
            for (tokens, 0..) |token, i| {
                @memcpy(d.waiting[d.waiting_len * wide ..][0..wide], words[i * wide ..][0..wide]);
                d.waiting_tokens[d.waiting_len] = token;
                d.waiting_len += 1;
            }
        }
        /// `next` is the token the main model reads after everything it kept: the head's guess for the token after
        /// `next` and how sure it is, or null when it has none to give.
        pub fn guess(d: *Self, next: u32) !?Guess {
            if (d.lost or d.waiting_len == 0) return null;
            d.noteToken(next);
            const wide = d.e.c.wide();
            var rows: [waiting_rows][]const u16 = undefined;
            var nexts: [waiting_rows]u32 = undefined;
            const n = d.waiting_len;
            for (0..n) |i| {
                rows[i] = d.waiting[i * wide ..][0..wide];
                nexts[i] = if (i + 1 < n) d.waiting_tokens[i + 1] else next;
            }
            d.waiting_len = 0;
            const t0 = now();
            const out = d.run(rows[0..n], nexts[0..n], true, null) catch |err| {
                try d.failed(err);
                return null;
            };
            d.counts.guess_ns += now() - t0;
            return out;
        }
        /// Autoregressively chains up to `limit` (<= `d.depth`) draft guesses starting from `next`, stopping early
        /// when a draft token's probability falls below `min_p`. Restores `d.pos` to after the verified `next` row
        /// so subsequent main-model `took` calls overwrite speculative KV entries cleanly.
        pub fn guessChain(d: *Self, next: u32, limit: usize, min_p: f32, out: []Guess) !usize {
            const want_n = @min(@min(limit, d.depth), out.len);
            if (d.lost or d.waiting_len == 0 or want_n == 0) return 0;
            d.noteToken(next);
            const wide = d.e.c.wide();
            var rows: [waiting_rows][]const u16 = undefined;
            var nexts: [waiting_rows]u32 = undefined;
            const n = d.waiting_len;
            for (0..n) |i| {
                rows[i] = d.waiting[i * wide ..][0..wide];
                nexts[i] = if (i + 1 < n) d.waiting_tokens[i + 1] else next;
            }
            d.waiting_len = 0;
            const t0 = now();
            const g0 = (d.run(rows[0..n], nexts[0..n], true, if (want_n > 1) d.chain_row else null) catch |err| {
                try d.failed(err);
                return 0;
            }) orelse {
                d.counts.guess_ns += now() - t0;
                return 0;
            };
            out[0] = g0;
            var count: usize = 1;
            const base_pos = d.pos;
            while (count < want_n and out[count - 1].p >= min_p) {
                const gk = (d.run(&.{d.chain_row}, &.{out[count - 1].token}, true, if (count + 1 < want_n) d.chain_row else null) catch |err| {
                    d.pos = base_pos;
                    if (err == error.Qwen4MtpFull) break;
                    try d.failed(err);
                    return count;
                }) orelse break;
                out[count] = gk;
                count += 1;
            }
            d.pos = base_pos;
            d.counts.guess_ns += now() - t0;
            return count;
        }
        /// Adaptive gated chain drafting: uses `gate` to decide whether to draft step 0 at all (avoiding wasted
        /// 2-row verify on uncertain tokens) and stops chaining additional tokens as soon as cumulative calibrated
        /// landing probability drops below `max(min_p, gate.rowBreakEven())`.
        pub fn guessChainGated(d: *Self, next: u32, limit: usize, min_p: f32, gate: *mtp_gate.Gate, out: []Guess, guessed_any: *bool, head_steps: *usize) !usize {
            const want_n = @min(@min(limit, d.depth), out.len);
            if (d.lost or d.waiting_len == 0 or want_n == 0) return 0;
            d.noteToken(next);
            const wide = d.e.c.wide();
            var rows: [waiting_rows][]const u16 = undefined;
            var nexts: [waiting_rows]u32 = undefined;
            const n = d.waiting_len;
            for (0..n) |i| {
                rows[i] = d.waiting[i * wide ..][0..wide];
                nexts[i] = if (i + 1 < n) d.waiting_tokens[i + 1] else next;
            }
            d.waiting_len = 0;
            const t0 = now();
            const g0 = (d.run(rows[0..n], nexts[0..n], true, if (want_n > 1) d.chain_row else null) catch |err| {
                try d.failed(err);
                return 0;
            }) orelse {
                d.counts.guess_ns += now() - t0;
                return 0;
            };
            guessed_any.* = true;
            head_steps.* = 1;
            const base_pos = d.pos;
            if (!gate.draft(g0.p)) {
                d.counts.guess_ns += now() - t0;
                return 0;
            }
            out[0] = g0;
            var count: usize = 1;
            var cum_p: f32 = gate.chance(g0.p);
            const step_thresh: f32 = @max(min_p, gate.rowBreakEven());
            while (count < want_n and cum_p >= step_thresh) {
                const gk = (d.run(&.{d.chain_row}, &.{out[count - 1].token}, true, if (count + 1 < want_n) d.chain_row else null) catch |err| {
                    d.pos = base_pos;
                    if (err == error.Qwen4MtpFull) break;
                    try d.failed(err);
                    return count;
                }) orelse break;
                head_steps.* += 1;
                const next_cum = cum_p * gate.chance(gk.p);
                if (next_cum < step_thresh) break;
                out[count] = gk;
                gate.draftStep(gk.p);
                cum_p = next_cum;
                count += 1;
            }
            d.pos = base_pos;
            d.counts.guess_ns += now() - t0;
            return count;
        }
        /// A head that cannot go on (its cache is full) only stops guessing; a device failure is the engine's.
        fn failed(d: *Self, err: anyerror) !void {
            d.lose();
            if (err == error.Qwen4MtpFull) return;
            return err;
        }
        const Mixed = struct { mixed: Tensor, injection: ?Tensor };
        fn hyper(d: *Self, o: *Ops, b: graph.Boundary, h: Tensor, inject: bool) !Mixed {
            const c = &d.e.c;
            const normed = try o.hcNorm(0, b, h, c.hidden, c.eps);
            const down = try o.hcProject(0, b, .down, normed);
            const low = try o.hcActivate(down, c.streams);
            const up = try o.hcProject(0, b, .up, low);
            const mixed = try o.hcMix(up, normed, c.streams);
            return .{ .mixed = mixed, .injection = if (inject) try o.hcInjection(try o.hcProject(0, b, .inject, normed), c.streams) else null };
        }
        fn bf16Bits(v: f32) u16 {
            const u: u32 = @bitCast(v);
            return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
        }
        /// x[s] = fc_embedding(norm(embed(next))) + fc_hidden(norm(streams)[s]) for every row: the two norms on the
        /// host (one over all the streams' values at once, which no device norm does), the rest on the device.
        fn input(d: *Self, o: *Ops, rows: []const []const u16, nexts: []const u32) !Tensor {
            const e = d.e;
            const c = &e.c;
            const hidden = c.hidden;
            const wide = c.wide();
            const n = rows.len;
            const words = try d.a.alloc(u16, n * (wide + hidden + c.streams));
            defer d.a.free(words);
            const values = try d.a.alloc(f32, 2 * wide);
            defer d.a.free(values);
            const hn = words[0 .. n * wide];
            const en = words[n * wide ..][0 .. n * hidden];
            const ones = words[n * (wide + hidden) ..];
            @memset(ones, bf16Bits(1));
            for (rows, nexts, 0..) |streams, next, r| {
                for (streams, values[0..wide]) |h, *v| v.* = math.bf16(h);
                math.rmsNorm(values[0..wide], d.norm_hidden, c.eps, values[wide..]);
                for (hn[r * wide ..][0..wide], values[wide..]) |*h, v| h.* = bf16Bits(v);
                const row = en[r * hidden ..][0..hidden];
                try e.weights.lookup(e.model.embedding, next, row, &d.problem);
                for (row, values[0..hidden]) |h, *v| v.* = math.bf16(h);
                math.rmsNorm(values[0..hidden], d.norm_embedding, c.eps, values[wide..][0..hidden]);
                for (row, values[wide..][0..hidden]) |*h, v| h.* = bf16Bits(v);
            }
            const sc = &e.scratch;
            const hs = try sc.take(n * c.streams, hidden, .bf16);
            try e.backend.write(hs.buffer, hs.offset, std.mem.sliceAsBytes(hn));
            const es = try sc.take(n, hidden, .bf16);
            try e.backend.write(es.buffer, es.offset, std.mem.sliceAsBytes(en));
            const one = try sc.take(n, c.streams, .bf16);
            try e.backend.write(one.buffer, one.offset, std.mem.sliceAsBytes(ones));
            const hp = try o.project(d.fc_hidden, hs);
            const ep = try o.project(d.fc_embedding, es);
            // every stream's row plus the embedding's: the residual writeback with an injection of one
            const x: Tensor = .{ .buffer = hp.buffer, .offset = hp.offset, .rows = n, .width = wide, .kind = .bf16 };
            try e.gpu.writeback(x, ep, one, x);
            return x;
        }
        /// The routed feed-forward of one row: the device's router logits to the host (a drain), the picked experts
        /// and the shared one a slot each, then the main model's combine over the slots.
        fn routed(d: *Self, o: *Ops, x: Tensor) !Tensor {
            const e = d.e;
            const c = &e.c;
            const topk = c.top_k;
            const slots = topk + 1;
            const moe = c.moe_intermediate;
            const sc = &e.scratch;
            const out = try sc.take(1, c.hidden, .bf16);
            if (d.pools) |pools| {
                // The main model's pooled pass as it runs without the pipe: route on the device, the ids to the
                // host (the drain), the experts into the cache's slots, the expert kernels, shared, combine.
                const logits = try sc.take(1, c.experts + 1, .f32);
                const pick = try sc.take(1, slots, .f32);
                const weight = try sc.take(1, slots, .f32);
                try e.gpu.routerLogits(d.router, d.shared_gate, x, logits);
                try e.gpu.moeRoute(logits, pick, weight, c.experts, topk);
                try o.routedDrained(pools.cache.?.extra_layer.?, .{ .router = d.router, .shared_gate = d.shared_gate, .shared = d.shared, .experts = &.{} }, pools, x, pick, pick, weight, out, false);
                return out;
            }
            const ys = try sc.take(slots, c.hidden, .bf16);
            const weights = try sc.take(1, slots, .f32);
            const logits = try sc.take(1, c.experts + 1, .f32);
            try e.gpu.routerLogits(d.router, d.shared_gate, x, logits);
            const lf = try d.a.alloc(f32, c.experts + 1);
            defer d.a.free(lf);
            try e.gpu.read(logits, std.mem.sliceAsBytes(lf));
            var picks: [host.max_top_k]u32 = undefined;
            var w: [host.max_top_k + 1]f32 = undefined;
            Ops.route(lf[0..c.experts], picks[0..topk], w[0..topk]);
            w[topk] = Ops.bf16Round(Ops.sigmoid(Ops.bf16Round(lf[c.experts])));
            try e.backend.write(weights.buffer, weights.offset, std.mem.sliceAsBytes(w[0..slots]));
            const mark = sc.used;
            for (0..slots) |s| {
                const y = try ys.row(s);
                if (s == topk) {
                    const gate = try o.project(d.shared.gate, x);
                    const up = try o.project(d.shared.up, x);
                    const act = try sc.take(1, gate.width, .bf16);
                    try e.gpu.swiglu(gate, up, act);
                    try e.gpu.project(d.shared.down, act, y);
                } else {
                    const x_ = d.experts[picks[s]];
                    const both = try o.project(x_.gate_up, x);
                    const gate: Tensor = .{ .buffer = both.buffer, .offset = both.offset, .rows = 1, .width = moe, .kind = .bf16 };
                    const up: Tensor = .{ .buffer = both.buffer, .offset = both.offset + moe * 2, .rows = 1, .width = moe, .kind = .bf16 };
                    const act = try sc.take(1, moe, .bf16);
                    try e.gpu.swiglu(gate, up, act);
                    try e.gpu.project(x_.down, act, y);
                }
                try sc.rewind(mark);
            }
            try e.gpu.moeCombine(ys, weights, out, slots);
            if (d.have_picks) {
                for (picks[0..topk]) |id| d.counts.reused += @intFromBool(std.mem.indexOfScalar(u32, d.last_picks[0..topk], id) != null);
                d.counts.pairs += 1;
            }
            d.last_picks = picks;
            d.have_picks = true;
            return out;
        }
        /// Head rows for the main positions [pos, pos + rows.len): `rows[i]` is a position's streams and `nexts[i]`
        /// the token after it. Every row's keys and values enter the cache; with `want`, the last row goes on
        /// through the feed-forward to the output head and its best token is returned (the device is then drained).
        fn run(d: *Self, rows: []const []const u16, nexts: []const u32, want: bool, save_last: ?[]u16) !?Guess {
            const e = d.e;
            const c = &e.c;
            const n = rows.len;
            if (n == 0 or n > window) return error.Qwen4MtpRows;
            if (d.pos + n > d.cache.layout.capacity) return error.Qwen4MtpFull;
            try e.gpu.begin();
            errdefer e.gpu.discard();
            try e.scratch.rewind(0);
            var ops: Ops = .{ .gpu = &e.gpu, .model = &d.model, .scratch = &e.scratch, .host = d.a, .problem = &d.problem };
            const h = try d.input(&ops, rows, nexts);
            const attention = try d.hyper(&ops, .attention, h, true);
            d.cache.base_pos = d.pos;
            const branch = try ops.indexed(0, &d.cache, attention.mixed);
            d.pos += n;
            d.counts.absorbed += n - @intFromBool(want);
            if (!want) {
                try e.gpu.submit();
                return null;
            }
            // The last row alone from here on.
            var last = try h.subRows(n - 1, 1);
            last = try ops.writeback(last, try branch.subRows(n - 1, 1), try attention.injection.?.subRows(n - 1, 1));
            const mlp = try d.hyper(&ops, .mlp, last, true);
            const y = try d.routed(&ops, mlp.mixed);
            last = try ops.writeback(last, y, mlp.injection.?);
            const readout = try d.hyper(&ops, .readout, last, false);
            const use_trim = d.trimmed_head and !d.use_full_head;
            const logits_lo = if (use_trim) try ops.project(d.head_lo, readout.mixed) else try ops.head(readout.mixed);
            const logits_hi: ?Tensor = if (use_trim) try ops.project(d.head_hi, readout.mixed) else null;
            try e.gpu.submit();
            try e.backend.drain();
            if (save_last) |dst| {
                const lw: [*]const u16 = @ptrCast(@alignCast(last.buffer.contents() + last.offset));
                @memcpy(dst[0..c.wide()], lw[0..c.wide()]);
            }
            const lo_words: [*]const u16 = @ptrCast(@alignCast(logits_lo.buffer.contents() + logits_lo.offset));
            const lo_len: usize = if (use_trim) trim_lo_n else c.vocab;
            var best: u32 = 0;
            var bv: f32 = -std.math.inf(f32);
            argmaxBf16(lo_words[0..lo_len], 0, &best, &bv);
            if (logits_hi) |hi| {
                const hi_words: [*]const u16 = @ptrCast(@alignCast(hi.buffer.contents() + hi.offset));
                argmaxBf16(hi_words[0..trim_hi_n], @intCast(trim_hi_start), &best, &bv);
            }
            // its probability: the softmax's greatest term (terms under e^-12 of it are left out: under 1e-5 in all)
            var sum: f32 = sumExpBf16(lo_words[0..lo_len], bv);
            if (logits_hi) |hi| {
                const hi_words: [*]const u16 = @ptrCast(@alignCast(hi.buffer.contents() + hi.offset));
                sum += sumExpBf16(hi_words[0..trim_hi_n], bv);
            }
            d.counts.guesses += 1;
            return .{ .token = best, .p = if (sum > 0) 1 / sum else 0 };
        }
        fn argmaxBf16(words: []const u16, base: u32, best: *u32, bv: *f32) void {
            const V = @Vector(8, f32);
            var cur_bv = bv.*;
            var cur_best = best.*;
            var i: usize = 0;
            while (i + 8 <= words.len) : (i += 8) {
                const u16v: @Vector(8, u16) = words[i..][0..8].*;
                const u32v: @Vector(8, u32) = @as(@Vector(8, u32), u16v) << @splat(16);
                const fv: V = @bitCast(u32v);
                const mx = @reduce(.Max, fv);
                if (mx > cur_bv) {
                    const arr: [8]f32 = fv;
                    for (arr, 0..) |v, j| {
                        if (v > cur_bv) {
                            cur_bv = v;
                            cur_best = base + @as(u32, @intCast(i + j));
                        }
                    }
                }
            }
            while (i < words.len) : (i += 1) {
                const v = math.bf16(words[i]);
                if (v > cur_bv) {
                    cur_bv = v;
                    cur_best = base + @as(u32, @intCast(i));
                }
            }
            best.* = cur_best;
            bv.* = cur_bv;
        }
        fn sumExpBf16(words: []const u16, bv: f32) f32 {
            const V = @Vector(8, f32);
            const thresh: f32 = bv - 12.0;
            var sum: f32 = 0;
            var i: usize = 0;
            while (i + 8 <= words.len) : (i += 8) {
                const u16v: @Vector(8, u16) = words[i..][0..8].*;
                const u32v: @Vector(8, u32) = @as(@Vector(8, u32), u16v) << @splat(16);
                const fv: V = @bitCast(u32v);
                if (@reduce(.Max, fv) > thresh) {
                    const arr: [8]f32 = fv;
                    for (arr) |v| {
                        const d = v - bv;
                        if (d > -12.0) sum += @exp(d);
                    }
                }
            }
            while (i < words.len) : (i += 1) {
                const d = math.bf16(words[i]) - bv;
                if (d > -12.0) sum += @exp(d);
            }
            return sum;
        }
        fn now() u64 {
            var t: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
            return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
        }
    };
}
