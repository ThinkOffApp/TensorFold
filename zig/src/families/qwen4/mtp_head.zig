//! The checkpoint's MTP head on the host, for measuring only (TF_QWEN4_MTP_MEASURE): one decoder layer of the main
//! model's indexed-attention kind with its own weights (`mtp.*`, BF16) that guesses the token after next.
//!
//! One row of the head stands for one position p of the main model and reads
//!   the residual streams the main model left at p, before its final mixer (S x D), and
//!   the token at p + 1 (the one the main model picked from p's logits).
//! x[s] = fc_embedding(norm_e(embed(token))) + fc_hidden(norm_h(streams)[s])   norm_h spans all S x D at once
//! x    = layer(x)       attention hyper-connection, attention over the head's own keys and values of every
//!                       earlier row, writeback, feed-forward hyper-connection, routed experts + shared, writeback
//! y    = mixer(x)       the head's own hyper_connection_mixer, no injection
//! and the main model's output head on y scores the token at p + 2. The embedding table and the output head are
//! the main model's (mtp_use_dedicated_embeddings is false). Every centred norm scales by 1 + its stored weight.
//!
//! What the head keeps between rows is its attention cache alone: a key and a value per kv head for every row it
//! has read, at the row's position (its rotary angle). A row whose guess nobody needs (a prompt row, a row that
//! only gives later rows context) costs the input projections, one hyper-connection and the k/v projections:
//! `absorb`. Only `step` touches the routed experts.
//!
//! Left out: the indexer. Past `index_budget` keys the reference attends to chosen blocks; this path refuses
//! rows beyond that instead of attending densely where the reference would not.
const std = @import("std");
const cfg = @import("config.zig");
const math = @import("mtp_math.zig");
const Reader = @import("reader.zig").Reader;

pub const Hc = struct { norm: []const u8, down: []const u8, up: []const u8, inject: ?[]const u8 };

/// Slices of the mapped checkpoint; nothing is copied or converted.
pub const Weights = struct {
    embed: []const u8,
    output: []const u8,
    norm_embedding: []const u8,
    norm_hidden: []const u8,
    fc_embedding: []const u8,
    fc_hidden: []const u8,
    attention: Hc,
    mlp: Hc,
    mixer: Hc,
    q: []const u8,
    k: []const u8,
    v: []const u8,
    o: []const u8,
    q_norm: []const u8,
    k_norm: []const u8,
    router: []const u8,
    shared_gate: []const u8,
    shared_gate_proj: []const u8,
    shared_up: []const u8,
    shared_down: []const u8,
    /// [experts, 2 * moe_intermediate, hidden]: an expert's gate rows, then its up rows.
    gate_up: []const u8,
    /// [experts, hidden, moe_intermediate]
    down: []const u8,

    const root = "mtp";

    fn bf16(r: *Reader, comptime fmt: []const u8, args: anytype, dims: []const usize) ![]const u8 {
        var b: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&b, fmt, args);
        return (try r.checkpoint.expect(name, .bf16, dims)).bytes;
    }
    fn hc(r: *Reader, c: *const cfg.Config, comptime stem: []const u8, inject: bool) !Hc {
        return .{
            .norm = try bf16(r, root ++ "." ++ stem ++ ".hc_norm.weight", .{}, &.{c.wide()}),
            .down = try bf16(r, root ++ "." ++ stem ++ ".input_mix_weight_down.weight", .{}, &.{ c.lowrank, c.wide() }),
            .up = try bf16(r, root ++ "." ++ stem ++ ".input_mix_weight_up.weight", .{}, &.{ c.wide(), c.lowrank }),
            .inject = if (inject) try bf16(r, root ++ "." ++ stem ++ ".block_inject_weight.weight", .{}, &.{ c.streams, c.wide() }) else null,
        };
    }
    /// What `openParts` takes beside the head's dense tensors; a part left out is an empty slice.
    pub const Parts = struct {
        /// The embedding table and the output head (the host head reads them; a head on the device uses the
        /// main model's placed ones).
        tables: bool = true,
        /// The BF16 experts (not with the 4-bit ones: mtp_experts.zig).
        experts: bool = true,
    };

    pub fn open(r: *Reader, c: *const cfg.Config) !Weights {
        return openParts(r, c, .{});
    }
    /// Names and shapes are the main model's indexed-attention layer under `mtp.layers.0`; a checkpoint whose head
    /// is shaped otherwise (or is not BF16) is refused by the tensor's name. On a lazily mapped checkpoint each
    /// tensor asked for is mapped by itself (the caller unmaps them once it has copied what it keeps).
    pub fn openParts(r: *Reader, c: *const cfg.Config, parts: Parts) !Weights {
        if (c.mtp_layers != 1 or !c.routed()) return error.Qwen4MtpLayout;
        const d = c.hidden;
        const l = root ++ ".layers.0.";
        const embed: []const u8 = if (parts.tables) try bf16(r, "{s}embed_tokens.weight", .{r.namespace.prefix()}, &.{ c.vocab, d }) else &.{};
        return .{
            .embed = embed,
            .output = if (!parts.tables) &.{} else if (c.tie_embeddings) embed else try bf16(r, "lm_head.weight", .{}, &.{ c.vocab, d }),
            .norm_embedding = try bf16(r, root ++ ".pre_fc_norm_embedding.weight", .{}, &.{d}),
            .norm_hidden = try bf16(r, root ++ ".pre_fc_norm_hidden.weight", .{}, &.{c.wide()}),
            .fc_embedding = try bf16(r, root ++ ".fc_embedding.weight", .{}, &.{ d, d }),
            .fc_hidden = try bf16(r, root ++ ".fc_hidden.weight", .{}, &.{ d, d }),
            .attention = try hc(r, c, "layers.0.attn_hyper_connection", true),
            .mlp = try hc(r, c, "layers.0.mlp_hyper_connection", true),
            .mixer = try hc(r, c, "hyper_connection_mixer", false),
            .q = try bf16(r, l ++ "self_attn.q_proj.weight", .{}, &.{ 2 * c.heads * c.head_dim, d }),
            .k = try bf16(r, l ++ "self_attn.k_proj.weight", .{}, &.{ c.kv_heads * c.head_dim, d }),
            .v = try bf16(r, l ++ "self_attn.v_proj.weight", .{}, &.{ c.kv_heads * c.head_dim, d }),
            .o = try bf16(r, l ++ "self_attn.o_proj.weight", .{}, &.{ d, c.heads * c.head_dim }),
            .q_norm = try bf16(r, l ++ "self_attn.q_norm.weight", .{}, &.{c.head_dim}),
            .k_norm = try bf16(r, l ++ "self_attn.k_norm.weight", .{}, &.{c.head_dim}),
            .router = try bf16(r, l ++ "mlp.gate.weight", .{}, &.{ c.experts, d }),
            .shared_gate = try bf16(r, l ++ "mlp.shared_expert_gate.weight", .{}, &.{ 1, d }),
            .shared_gate_proj = try bf16(r, l ++ "mlp.shared_expert.gate_proj.weight", .{}, &.{ c.shared_intermediate, d }),
            .shared_up = try bf16(r, l ++ "mlp.shared_expert.up_proj.weight", .{}, &.{ c.shared_intermediate, d }),
            .shared_down = try bf16(r, l ++ "mlp.shared_expert.down_proj.weight", .{}, &.{ d, c.shared_intermediate }),
            .gate_up = if (parts.experts) try bf16(r, l ++ "mlp.experts.gate_up_proj", .{}, &.{ c.experts, 2 * c.moe_intermediate, d }) else &.{},
            .down = if (parts.experts) try bf16(r, l ++ "mlp.experts.down_proj", .{}, &.{ c.experts, d, c.moe_intermediate }) else &.{},
        };
    }
};

pub const max_top_k = 16;

/// What one `step` leaves for the caller: the guess, the routed experts it read and the mixed hidden state.
pub const Step = struct { guess: u32, picks: [max_top_k]u32 = @splat(0), mixed: []const f32 };

pub const Head = struct {
    a: std.mem.Allocator,
    w: Weights,
    hidden: usize,
    streams: usize,
    lowrank: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary: usize,
    experts: usize,
    top_k: usize,
    moe: usize,
    shared: usize,
    eps: f32,
    /// Rows past this many keys would need the indexer's block selection.
    dense_keys: usize,
    inv_freq: []f32,
    /// Row p's keys then values would interleave badly for the scores; kept apart, kv_heads x head_dim a row.
    keys: std.ArrayList(f32) = .empty,
    values: std.ArrayList(f32) = .empty,
    rows: usize = 0,
    work: []f32,

    pub fn open(a: std.mem.Allocator, r: *Reader, c: *const cfg.Config) !Head {
        const w = try Weights.open(r, c);
        if (c.top_k == 0 or c.top_k > max_top_k or c.heads % c.kv_heads != 0 or c.rotary > c.head_dim or c.rotary % 2 != 0) return error.Qwen4MtpLayout;
        const inv_freq = try a.alloc(f32, c.rotary / 2);
        errdefer a.free(inv_freq);
        @import("core").rope_freq.inverseFrequencies(c.theta, c.rotary, inv_freq);
        const wide = c.wide();
        const attn = c.heads * c.head_dim;
        // x, normed, mix (wide each); e, part, mixed, branch (hidden each); q (2 attn); out (attn); low; the
        // router's logits; one expert's gate|up and its activation; the shared expert's three
        const n = 3 * wide + 4 * c.hidden + 3 * attn + c.lowrank + c.experts + 3 * c.moe_intermediate + 3 * c.shared_intermediate + c.streams;
        return .{
            .a = a,
            .w = w,
            .hidden = c.hidden,
            .streams = c.streams,
            .lowrank = c.lowrank,
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .head_dim = c.head_dim,
            .rotary = c.rotary,
            .experts = c.experts,
            .top_k = c.top_k,
            .moe = c.moe_intermediate,
            .shared = c.shared_intermediate,
            .eps = c.eps,
            .dense_keys = c.index_budget,
            .inv_freq = inv_freq,
            .work = try a.alloc(f32, n),
        };
    }
    pub fn close(h: *Head) void {
        h.keys.deinit(h.a);
        h.values.deinit(h.a);
        h.a.free(h.inv_freq);
        h.a.free(h.work);
        h.* = undefined;
    }
    /// Forgets every row (the main stream started over).
    pub fn reset(h: *Head) void {
        h.keys.clearRetainingCapacity();
        h.values.clearRetainingCapacity();
        h.rows = 0;
    }
    /// Forgets the last `n` rows (drafted rows the main model did not confirm).
    pub fn trim(h: *Head, n: usize) void {
        h.rows -= @min(n, h.rows);
        const kept = h.rows * h.kv_heads * h.head_dim;
        h.keys.shrinkRetainingCapacity(kept);
        h.values.shrinkRetainingCapacity(kept);
    }
    /// Bytes of the checkpoint one routed head expert is, as shipped.
    pub fn expertBytes(h: *const Head) usize {
        return 2 * (2 * h.moe * h.hidden + h.hidden * h.moe);
    }

    const Parts = struct { x: []f32, normed: []f32, mix: []f32, e: []f32, part: []f32, mixed: []f32, branch: []f32, q: []f32, out: []f32, low: []f32, logits: []f32, gate_up: []f32, act: []f32, sg: []f32, su: []f32, sa: []f32, inject: []f32 };
    fn parts(h: *Head) Parts {
        var at: usize = 0;
        const wide = h.hidden * h.streams;
        const attn = h.heads * h.head_dim;
        var p: Parts = undefined;
        inline for (.{ .{ "x", wide }, .{ "normed", wide }, .{ "mix", wide }, .{ "e", h.hidden }, .{ "part", h.hidden }, .{ "mixed", h.hidden }, .{ "branch", h.hidden }, .{ "q", 2 * attn }, .{ "out", attn }, .{ "low", h.lowrank }, .{ "logits", h.experts }, .{ "gate_up", 2 * h.moe }, .{ "act", h.moe }, .{ "sg", h.shared }, .{ "su", h.shared }, .{ "sa", h.shared }, .{ "inject", h.streams } }) |f| {
            @field(p, f[0]) = h.work[at..][0..f[1]];
            at += f[1];
        }
        return p;
    }

    /// The layer's input from the main model's streams (BF16, S x D) and the next token.
    fn input(h: *Head, p: Parts, streams: []const u16, next: u32) void {
        const d = h.hidden;
        const row = h.w.embed[@as(usize, next) * 2 * d ..][0 .. 2 * d];
        for (p.part, 0..) |*v, i| v.* = math.at(row, i);
        math.rmsNorm(p.part, h.w.norm_embedding, h.eps, p.mixed);
        math.matvec(h.w.fc_embedding, p.mixed, p.e);
        for (p.mix, streams) |*v, s| v.* = math.bf16(s);
        math.rmsNorm(p.mix, h.w.norm_hidden, h.eps, p.normed);
        for (0..h.streams) |s| {
            math.matvec(h.w.fc_hidden, p.normed[s * d ..][0..d], p.part);
            for (p.x[s * d ..][0..d], p.e, p.part) |*v, e, hs| v.* = e + hs;
        }
    }
    /// A hyper-connection's read of the streams `p.x`: the gated mean of the normed streams into `p.mixed`, and
    /// with an injection matrix how much each stream takes back into `p.inject`.
    fn hyper(h: *Head, p: Parts, c: Hc) void {
        const d = h.hidden;
        const s_count: f32 = @floatFromInt(h.streams);
        for (0..h.streams) |s| math.rmsNorm(p.x[s * d ..][0..d], c.norm[2 * s * d ..][0 .. 2 * d], h.eps, p.normed[s * d ..][0..d]);
        math.matvec(c.down, p.normed, p.low);
        for (p.low) |*v| v.* = math.silu(v.* / s_count);
        math.matvec(c.up, p.low, p.mix);
        for (p.mixed, 0..) |*m, i| {
            var sum: f32 = 0;
            for (0..h.streams) |s| sum += math.sigmoid(p.mix[s * d + i]) * p.normed[s * d + i];
            m.* = sum / s_count;
        }
        if (c.inject) |w| {
            math.matvec(w, p.normed, p.inject);
            for (p.inject) |*v| v.* = 2 * math.sigmoid(v.* / s_count);
        }
    }
    fn writeback(h: *Head, p: Parts, branch: []const f32) void {
        const d = h.hidden;
        for (0..h.streams) |s| for (p.x[s * d ..][0..d], branch) |*v, b| {
            v.* += b * p.inject[s];
        };
    }
    /// The partial rotary embedding at `position`: pairs (i, i + rotary / 2) of the first `rotary` values.
    fn rotate(h: *const Head, x: []f32, position: usize) void {
        const half = h.rotary / 2;
        for (h.inv_freq, 0..) |f, i| {
            const angle = @as(f64, @floatFromInt(position)) * f;
            const co: f32 = @floatCast(@cos(angle));
            const si: f32 = @floatCast(@sin(angle));
            const a = x[i];
            const b = x[i + half];
            x[i] = a * co - b * si;
            x[i + half] = a * si + b * co;
        }
    }
    /// This row's keys (normed, rotated) and values join the cache: the only state a row leaves.
    fn remember(h: *Head, p: Parts) !void {
        if (h.rows >= h.dense_keys) return error.Qwen4MtpNeedsIndexer;
        const hd = h.head_dim;
        const n = h.kv_heads * hd;
        const keys = try h.keys.addManyAsSlice(h.a, n);
        errdefer h.keys.shrinkRetainingCapacity(h.keys.items.len - n);
        const values = try h.values.addManyAsSlice(h.a, n);
        math.matvec(h.w.k, p.mixed, p.out[0..n]);
        for (0..h.kv_heads) |kv| {
            math.rmsNorm(p.out[kv * hd ..][0..hd], h.w.k_norm, h.eps, keys[kv * hd ..][0..hd]);
            h.rotate(keys[kv * hd ..][0..hd], h.rows);
        }
        math.matvec(h.w.v, p.mixed, values);
        h.rows += 1;
    }
    /// The attention branch of the newest row (already remembered) into `p.branch`: each query head over its kv
    /// head's keys of every row, the gate half of q_proj through a sigmoid on the head's output, then o_proj.
    fn attend(h: *Head, p: Parts) !void {
        const hd = h.head_dim;
        const n = h.kv_heads * hd;
        const per = h.heads / h.kv_heads;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const scores = try h.a.alloc(f32, h.rows);
        defer h.a.free(scores);
        math.matvec(h.w.q, p.mixed, p.q);
        for (0..h.heads) |head| {
            const query = p.part[0..hd];
            math.rmsNorm(p.q[head * 2 * hd ..][0..hd], h.w.q_norm, h.eps, query);
            h.rotate(query, h.rows - 1);
            const kv = head / per;
            var top: f32 = -std.math.inf(f32);
            for (scores, 0..) |*s, row| {
                const key = h.keys.items[row * n + kv * hd ..][0..hd];
                var sum: f32 = 0;
                for (query, key) |a, b| sum += a * b;
                s.* = sum * scale;
                top = @max(top, s.*);
            }
            var total: f32 = 0;
            for (scores) |*s| {
                s.* = @exp(s.* - top);
                total += s.*;
            }
            const out = p.out[head * hd ..][0..hd];
            @memset(out, 0);
            for (scores, 0..) |s, row| {
                const weight = s / total;
                for (out, h.values.items[row * n + kv * hd ..][0..hd]) |*o, v| o.* += weight * v;
            }
            for (out, p.q[head * 2 * hd + hd ..][0..hd]) |*o, g| o.* *= math.sigmoid(g);
        }
        math.matvec(h.w.o, p.out, p.branch);
    }
    /// The routed feed-forward of `p.mixed` into `p.branch`: the top_k experts by router logit, weighted by a
    /// softmax over the picks alone, plus the shared expert under its sigmoid gate.
    fn feed(h: *Head, p: Parts, picks: []u32) void {
        const d = h.hidden;
        math.matvec(h.w.router, p.mixed, p.logits);
        math.topK(p.logits, picks);
        var weights: [max_top_k]f32 = undefined;
        var total: f32 = 0;
        for (picks, weights[0..picks.len]) |e, *wt| {
            wt.* = @exp(p.logits[e] - p.logits[picks[0]]);
            total += wt.*;
        }
        @memset(p.branch, 0);
        const gate_up = 2 * (2 * h.moe * d);
        const down = 2 * (d * h.moe);
        for (picks, weights[0..picks.len]) |e, wt| {
            math.matvec(h.w.gate_up[e * gate_up ..][0..gate_up], p.mixed, p.gate_up);
            for (p.act, p.gate_up[0..h.moe], p.gate_up[h.moe..]) |*a, g, u| a.* = math.silu(g) * u;
            math.matvec(h.w.down[e * down ..][0..down], p.act, p.part);
            for (p.branch, p.part) |*y, v| y.* += wt / total * v;
        }
        math.matvec(h.w.shared_gate_proj, p.mixed, p.sg);
        math.matvec(h.w.shared_up, p.mixed, p.su);
        for (p.sa, p.sg, p.su) |*a, g, u| a.* = math.silu(g) * u;
        math.matvec(h.w.shared_down, p.sa, p.part);
        const open_gate = math.sigmoid(math.dot(h.w.shared_gate, p.mixed));
        for (p.branch, p.part) |*y, v| y.* += open_gate * v;
    }

    /// A row that only gives later rows context: its keys and values enter the cache, nothing else is computed.
    pub fn absorb(h: *Head, streams: []const u16, next: u32) !void {
        const p = h.parts();
        h.input(p, streams, next);
        h.hyper(p, h.w.attention);
        try h.remember(p);
    }
    /// A row whose guess is wanted: the whole layer, the head's mixer and the main model's output head. The
    /// returned `mixed` is valid until the next call.
    pub fn step(h: *Head, streams: []const u16, next: u32) !Step {
        const p = h.parts();
        h.input(p, streams, next);
        h.hyper(p, h.w.attention);
        try h.remember(p);
        try h.attend(p);
        h.writeback(p, p.branch);
        h.hyper(p, h.w.mlp);
        var out: Step = .{ .guess = 0, .mixed = p.mixed };
        h.feed(p, out.picks[0..h.top_k]);
        h.writeback(p, p.branch);
        h.hyper(p, h.w.mixer);
        out.guess = math.argmaxRows(h.w.output, p.mixed);
        return out;
    }
};
