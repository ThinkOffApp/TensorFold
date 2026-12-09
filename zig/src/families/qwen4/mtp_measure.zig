//! TF_QWEN4_MTP_MEASURE=1 (opt-in, diagnostic; off unless set): after each decoded token the MTP head guesses the
//! token after it, and the guess is compared with what the main model then picks. Nothing is drafted or verified:
//! the main model still reads one token a forward and its output is the plain decode's. What is counted is what a
//! two-token verify pass would need to be worth building:
//!   guesses made and guesses that landed;
//!   the routed head experts a guess reads (bytes as shipped) and how many the guess before had read too;
//!   from the main model's own routing, the experts consecutive tokens share per layer (mtp_routes.zig).
//! The head runs on the host (mtp_head.zig); its speed is not measured here.
//!
//! The session feeds it in stream order: `fed` with the rows a forward read and their residual streams, `draft`
//! with the token picked from the newest row's logits (the head's row for that position), `settle` with every
//! picked token. A row without a successor yet is kept (`last_row`); the next token closes it, in the next turn
//! if need be, so the head's cache holds one row per position of the main stream. The guess is the head's best
//! token, so the count means what it says for greedy turns (temperature 0) only.
//!
//! One line a turn and a total at close (QWEN4_MTP), then the main model's shared experts per layer
//! (QWEN4_MTP_ROUTES). zig/tests/qwen4/reference/qwen4_mtp_measure_prompts.json holds prompts for
//! `qwen4-app-check MODEL chat PROMPTS.json`.
//!
//! TF_QWEN4_MTP_DUMP=PATH also writes every head row's inputs, and for guesses the mixed hidden state and the
//! guess, for a comparison with another implementation of the head. Little-endian: u32 magic "QMTP", version 1,
//! S x D, D; then a record a row: u32 kind (0 cache only, 1 guess), next token, head row; S x D BF16 streams;
//! and for a guess u32 token guessed and D fp32 of the mixed hidden state.
const std = @import("std");
const cfg = @import("config.zig");
const Head = @import("mtp_head.zig").Head;
const routes_ = @import("mtp_routes.zig");
const Reader = @import("reader.zig").Reader;

pub fn on() bool {
    const raw = std.c.getenv("TF_QWEN4_MTP_MEASURE") orelse return false;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

pub const Counts = struct {
    guesses: u64 = 0,
    landed: u64 = 0,
    /// Head rows that only entered its attention cache (prompt rows).
    absorbed: u64 = 0,
    /// Head rows run in full, each reading top_k routed experts; `reused` of those the row before had read too
    /// (over `pairs` consecutive rows).
    steps: u64 = 0,
    reused: u64 = 0,
    pairs: u64 = 0,
    /// Host time of the full rows (the turn's decode rate includes it: this path is for counting, not speed).
    head_ns: u64 = 0,
    main_shared: u64 = 0,
    main_pairs: u64 = 0,

    fn add(a: *Counts, b: Counts) void {
        a.guesses += b.guesses;
        a.landed += b.landed;
        a.absorbed += b.absorbed;
        a.steps += b.steps;
        a.reused += b.reused;
        a.pairs += b.pairs;
        a.head_ns += b.head_ns;
        a.main_shared += b.main_shared;
        a.main_pairs += b.main_pairs;
    }
    fn ratio(n: u64, d: u64) f64 {
        return if (d == 0) std.math.nan(f64) else @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(d));
    }
};

pub const Measure = struct {
    a: std.mem.Allocator,
    head: Head,
    routes: routes_.Routes,
    wide: usize,
    /// The newest main row's streams while its next token is not known.
    last_row: []u16,
    has_row: bool = false,
    /// The head's guess for the token the main model picks next.
    pending: ?u32 = null,
    last_picks: [routes_.max_top_k]u32 = @splat(0),
    have_picks: bool = false,
    /// Head experts read this turn, and over the run.
    turn_seen: []bool,
    run_seen: []bool,
    turn: Counts = .{},
    total: Counts = .{},
    turns: usize = 0,
    /// The main routing's totals at the last report, for the turn's own share.
    routed_before: [2]u64 = .{ 0, 0 },
    failed: ?anyerror = null,
    dump: ?*std.c.FILE = null,

    pub fn open(a: std.mem.Allocator, r: *Reader, c: *const cfg.Config) !*Measure {
        const m = try a.create(Measure);
        errdefer a.destroy(m);
        var head = try Head.open(a, r, c);
        errdefer head.close();
        var routes = try routes_.Routes.open(a, c.layers, c.top_k);
        errdefer routes.close();
        const row = try a.alloc(u16, c.wide());
        errdefer a.free(row);
        const turn_seen = try a.alloc(bool, c.experts);
        errdefer a.free(turn_seen);
        const run_seen = try a.alloc(bool, c.experts);
        @memset(turn_seen, false);
        @memset(run_seen, false);
        m.* = .{ .a = a, .head = head, .routes = routes, .wide = c.wide(), .last_row = row, .turn_seen = turn_seen, .run_seen = run_seen };
        if (std.c.getenv("TF_QWEN4_MTP_DUMP")) |path| {
            m.dump = std.c.fopen(path, "wb");
            const header = [_]u32{ 0x50544d51, 1, @intCast(c.wide()), @intCast(c.hidden) };
            if (m.dump) |f| put(f, std.mem.sliceAsBytes(&header));
        }
        routes_.sink = &m.routes;
        const mb = @as(f64, @floatFromInt(m.head.expertBytes())) / (1 << 20);
        std.debug.print("QWEN4_MTP measuring: head on the host, {d} routed experts of {d:.2} MiB each (BF16 as shipped), top {d} a guess = {d:.1} MiB; rotary {d} theta {d}; dense attention up to {d} rows\n", .{ c.experts, mb, c.top_k, mb * @as(f64, @floatFromInt(c.top_k)), c.rotary, c.theta, c.index_budget });
        return m;
    }
    pub fn close(m: *Measure) void {
        routes_.sink = null;
        if (m.dump) |f| _ = std.c.fclose(f);
        m.head.close();
        m.routes.close();
        m.a.free(m.last_row);
        m.a.free(m.turn_seen);
        m.a.free(m.run_seen);
        m.a.destroy(m);
    }
    fn fail(m: *Measure, err: anyerror) void {
        if (m.failed == null) std.debug.print("QWEN4_MTP measuring stopped: {s}\n", .{@errorName(err)});
        m.failed = err;
        m.pending = null;
        m.has_row = false;
    }
    /// The main stream started over: the head's cache stood for positions that are gone.
    pub fn restart(m: *Measure) void {
        m.head.reset();
        m.has_row = false;
        m.pending = null;
        m.have_picks = false;
        m.routes.cut();
        if (m.failed) |err| if (err == error.Qwen4MtpNeedsIndexer) {
            m.failed = null;
        };
    }
    fn record(m: *Measure, kind: u32, next: u32, streams: []const u16) void {
        const f = m.dump orelse return;
        const words = [_]u32{ kind, next, @intCast(m.head.rows) };
        put(f, std.mem.sliceAsBytes(&words));
        put(f, std.mem.sliceAsBytes(streams));
    }
    fn absorb(m: *Measure, streams: []const u16, next: u32) bool {
        m.record(0, next, streams);
        m.head.absorb(streams, next) catch |err| {
            m.fail(err);
            return false;
        };
        m.turn.absorbed += 1;
        return true;
    }
    /// The main model read `tokens` (in order, after everything fed before); `streams` holds each row's residual
    /// streams before the final mixer (BF16, tokens.len x wide). Every row but the last knows its next token and
    /// enters the head's cache; the last stays open.
    pub fn fed(m: *Measure, streams: []const u16, tokens: []const u32) void {
        if (m.failed != null or tokens.len == 0) return;
        if (streams.len != tokens.len * m.wide) return m.fail(error.Qwen4MtpStreamsMissing);
        if (m.has_row) {
            // rows after a kept one: a prompt (the last turn's final row gets its successor), not a decode token
            m.pending = null;
            m.have_picks = false;
            if (!m.absorb(m.last_row, tokens[0])) return;
        }
        for (tokens[1..], 0..) |next, i| if (!m.absorb(streams[i * m.wide ..][0..m.wide], next)) return;
        @memcpy(m.last_row, streams[(tokens.len - 1) * m.wide ..][0..m.wide]);
        m.has_row = true;
    }
    /// `token` was picked from the kept row's logits and the main model reads it next: the head's row for that
    /// position guesses the token after `token`.
    pub fn draft(m: *Measure, token: u32) void {
        if (m.failed != null or !m.has_row) return;
        const t0 = now();
        defer m.turn.head_ns += now() - t0;
        m.record(1, token, m.last_row);
        const step = m.head.step(m.last_row, token) catch |err| return m.fail(err);
        m.has_row = false;
        m.pending = step.guess;
        if (m.dump) |f| {
            put(f, std.mem.asBytes(&step.guess));
            put(f, std.mem.sliceAsBytes(step.mixed));
        }
        const picks = step.picks[0..m.head.top_k];
        m.turn.steps += 1;
        if (m.have_picks) {
            for (picks) |e| m.turn.reused += @intFromBool(std.mem.indexOfScalar(u32, m.last_picks[0..picks.len], e) != null);
            m.turn.pairs += 1;
        }
        @memcpy(m.last_picks[0..picks.len], picks);
        m.have_picks = true;
        for (picks) |e| {
            m.turn_seen[e] = true;
            m.run_seen[e] = true;
        }
    }
    /// The main model picked `token`: a waiting guess landed or did not.
    pub fn settle(m: *Measure, token: u32) void {
        const guess = m.pending orelse return;
        m.pending = null;
        m.turn.guesses += 1;
        m.turn.landed += @intFromBool(guess == token);
    }
    fn count(seen: []const bool) usize {
        var n: usize = 0;
        for (seen) |s| n += @intFromBool(s);
        return n;
    }
    fn line(m: *const Measure, tag: []const u8, n: usize, c: Counts, distinct: usize) void {
        const k = m.head.top_k;
        const mib = @as(f64, @floatFromInt(m.head.expertBytes() * k)) / (1 << 20);
        // a turn's line follows the reply's streamed text, which ends without a newline
        std.debug.print("{s}QWEN4_MTP {s}={d} guesses={d} landed={d} rate={d:.4} absorbed_rows={d} head_experts_per_guess={d} head_mib_per_guess={d:.1} head_reused_per_guess={d:.2}/{d} head_distinct={d}/{d} main_shared_per_layer={d:.2}/{d} head_ms_per_guess={d:.1}\n", .{
            if (std.mem.eql(u8, tag, "turn")) "\n" else "",
            tag,
            n,
            c.guesses,
            c.landed,
            Counts.ratio(c.landed, c.guesses),
            c.absorbed,
            k,
            mib,
            Counts.ratio(c.reused, c.pairs),
            k,
            distinct,
            m.head.experts,
            Counts.ratio(c.main_shared, c.main_pairs),
            k,
            Counts.ratio(c.head_ns, @max(1, c.steps)) / 1e6,
        });
    }
    /// One line for the turn that just ended, then its counts join the run's.
    pub fn report(m: *Measure) void {
        var shared: u64 = 0;
        var pairs: u64 = 0;
        for (m.routes.shared, m.routes.pairs) |s, n| {
            shared += s;
            pairs += n;
        }
        m.turn.main_shared = shared - m.routed_before[0];
        m.turn.main_pairs = pairs - m.routed_before[1];
        m.routed_before = .{ shared, pairs };
        m.turns += 1;
        m.line("turn", m.turns, m.turn, count(m.turn_seen));
        m.total.add(m.turn);
        m.turn = .{};
        @memset(m.turn_seen, false);
    }
    /// The run's totals, and the main model's shared experts per layer.
    pub fn summary(m: *Measure) void {
        m.line("total_turns", m.turns, m.total, count(m.run_seen));
        const per = m.a.alloc(f64, m.routes.pairs.len) catch return;
        defer m.a.free(per);
        const mean = m.routes.means(per);
        std.debug.print("QWEN4_MTP_ROUTES consecutive decode tokens, experts shared of {d}: mean={d:.3} pairs_per_layer={d} per_layer=[", .{ m.routes.top_k, mean, if (m.routes.pairs.len > 0) m.routes.pairs[0] else 0 });
        for (per, 0..) |v, i| std.debug.print("{s}{d:.2}", .{ if (i == 0) "" else ",", v });
        std.debug.print("]\n", .{});
    }
};

fn put(f: *std.c.FILE, bytes: []const u8) void {
    _ = std.c.fwrite(bytes.ptr, 1, bytes.len, f);
}

fn now() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}
