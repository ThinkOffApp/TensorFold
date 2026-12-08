//! TF_QWEN4_LAT=1 (2: also a line per layer): where a decode token's wall time goes around each routed layer.
//!
//! One clock: mach_absolute_time in seconds, the timebase of MTLCommandBuffer's GPUStartTime and GPUEndTime. Nothing
//! is drained or split for it: the command session reports each commit and, when it retires a command buffer anyway,
//! its GPU start and end; the pipe thread stamps its own steps. Off, every hook is one untaken branch.
//!
//! A routed layer L is one command buffer R(L): [shared expert L-1, wait for gate L-1, routed experts L-1, ..., the
//! router of L, signal gate L], committed when L's route is encoded; the token's last buffer (the tail) holds the
//! wait for the last gate, the last experts and the head. The spans, in microseconds, partition a token's wall time:
//!   f      the previous token's tail ended on the GPU -> this token's first route was committed (logits readback,
//!          sampling, the token callback, encoding the first layer); f_gpu: the GPU time of buffers inside it
//!   sched  that commit -> its GPU start; cb0: that first buffer's GPU time
//!   a      R(L) ended on the GPU -> the pipe thread has L's ids (it saw the shared event's value); `late` is the
//!          part of it before the pipe thread even began to look (it was still queueing the read-ahead)
//!   b      ids -> the gate is set, less read and join: the demand's bookkeeping and issuing its reads
//!   read   the demand's reads, issue to completion; join: waiting for a read-ahead read the demand needs
//!   post   the gate was set -> the buffer holding its wait ended: the GPU's resume latency plus the work after the
//!          wait. The wait is inside the buffer, so the resume instant itself is not observable; the summary takes
//!          each layer's least `post` over the tokens as that work and reports the rest as `over`.
//! Beside them: pre (the buffer holding the wait started -> the gate was set: the shared expert, then the GPU idle),
//! gap (a buffer started this long after the one before it ended), gpu (all the buffers' GPU time, their waits at
//! the gate included), kernel (their kernelStartTime -> kernelEndTime, summed) and idle (the GPU time above each
//! buffer's least over the tokens: the waits, and whatever ran slower). The cache's own counters per token: drain
//! (the pipe thread waiting for a route: asked -> ids) and demand (ids -> gate set). t_ms is the time since the cache
//! opened and thermal is NSProcessInfo's thermalState (0 nominal .. 3 critical), both when the token began.
//! With TF_QWEN4_EXPERT_SPLIT a layer has a buffer E(L) of its own between R(L) and R(L+1) (the shared expert and
//! the early expert pass), and R(L+1) begins with the wait, so its GPU start is the resume. Then: pre is E(L)'s GPU
//! start -> the gate was set, gap is R(L)'s end -> E(L)'s start, e_gpu is E(L)'s GPU time (counted in gpu), and
//! resumed is the later of the gate being set and E(L) ending -> R(L+1)'s GPU start (0 without the split).
//! TF_QWEN4_EXPERT_FORECAST_SRC=1 puts a buffer of its own (the prediction) before E(L); the two count as one E(L),
//! p_gpu is the prediction buffer's GPU time and p_gap its end -> the early pass's start. e_after is how long E(L)
//! still ran after the gate was set (0 when the gate came later): the part of `post` that is not behind the wait.
//! wait is the rest: E(L) ended -> the gate was set, the GPU idle at the gate (0 without the split); wait0 and misses0
//! are layer 0's alone, which no read-ahead serves. ra_done, ra_fly and ra_queued count, when a layer's ids arrive,
//! its routed experts whose read-ahead has finished, is being read, and has not begun (which demand then reads).
//! ra_wake is the time from a forecast being issued to its worker thread having reads of it in hand, summed over the
//! token's ra_woke forecasts (ra_wake_max: the longest); ra_slept counts those it had not taken when the next ids came.
const std = @import("std");
const builtin = @import("builtin");

pub var on: bool = false;
var detail: bool = false;
const max_layers = 64;
const max_tokens = 4096;

/// One routed layer of one token: its route buffer, and the pipe thread's steps for its gate.
const Layer = struct {
    commit: f64 = 0,
    start: f64 = 0,
    end: f64 = 0,
    kernel: f64 = 0,
    /// Its early expert pass's buffer (TF_QWEN4_EXPERT_SPLIT), which follows the route buffer; 0: none.
    e_start: f64 = 0,
    e_end: f64 = 0,
    /// The prediction's buffer (TF_QWEN4_EXPERT_FORECAST_SRC=1) and the start of the early pass's own; 0: none.
    p_start: f64 = 0,
    p_end: f64 = 0,
    e_own: f64 = 0,
    asked: f64 = 0,
    ids: f64 = 0,
    set: f64 = 0,
    read: f64 = 0,
    join: f64 = 0,
    misses: u32 = 0,
    /// Its routed experts a read-ahead had delivered, and was still reading, when its ids arrived.
    ra: [3]u32 = @splat(0),
    /// The forecast read ahead for it: issue -> its worker took the reads (`woke` 1), or never did before its ids (2).
    wake: f64 = 0,
    woke: u8 = 0,
    /// The pipe thread ran out of spins and blocked on the shared event before it saw this layer's route.
    blocked: bool = false,
};
const Token = struct {
    layer: [max_layers]Layer = @splat(.{}),
    /// The buffer after the last route: the last gate's wait, the last experts, the head.
    tail_start: f64 = 0,
    tail_end: f64 = 0,
    tail_kernel: f64 = 0,
    /// When it began, and the process's thermal state then.
    began: f64 = 0,
    thermal: i64 = 0,
    /// Other command buffers committed during this forward; the GPU time of those after its tail, before the next
    /// token began; whether a forward of several rows (a prefill) came between the token before and this one.
    others: u32 = 0,
    after: f64 = 0,
    fresh: bool = false,
};
/// A committed command buffer not yet retired.
const Kind = enum { other, ahead, early, after, route, tail };
const Sent = struct { kind: Kind = .other, token: usize = 0, layer: usize = 0, commit: f64 = 0 };

var layers: usize = 0;
var tokens: []Token = &.{};
/// Decode tokens begun, as the encoding thread and as the pipe thread count them (both count first-layer jobs).
var posted_tokens: usize = 0;
var posted_layer: usize = 0;
var served_tokens: usize = 0;
var printed: usize = 0;
var tail_next = false;
var tailed = false;
var foreign = false;
var sent: [256]Sent = undefined;
var sent_head: usize = 0;
var sent_len: usize = 0;
var seen: struct { misses: u64 = 0, join: u64 = 0, read: u64 = 0 } = .{};
var scale: f64 = 0;
var opened: f64 = 0;
var pipe_seen = false;
var issued_at: f64 = 0; // the pipe thread's
var took_at: std.atomic.Value(u64) = .init(0); // f64 bits, 0: not yet

extern "c" fn mach_absolute_time() u64;
extern "c" fn mach_timebase_info(info: *[2]u32) c_int;
extern "c" fn qos_class_self() c_uint;
extern "c" fn objc_getClass(name: [*:0]const u8) ?*anyopaque;
extern "c" fn sel_registerName(name: [*:0]const u8) ?*anyopaque;
extern "c" fn objc_msgSend() void;

/// NSProcessInfo.processInfo.thermalState: 0 nominal, 1 fair, 2 serious, 3 critical (-1 off Apple systems).
fn thermal() i64 {
    if (comptime !builtin.os.tag.isDarwin()) return -1;
    const Get = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) ?*anyopaque;
    const State = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) isize;
    const info = @as(Get, @ptrCast(&objc_msgSend))(objc_getClass("NSProcessInfo") orelse return -1, sel_registerName("processInfo")) orelse return -1;
    return @as(State, @ptrCast(&objc_msgSend))(info, sel_registerName("thermalState"));
}

pub fn now() f64 {
    if (comptime !builtin.os.tag.isDarwin()) {
        var t: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
        return @as(f64, @floatFromInt(t.sec)) + @as(f64, @floatFromInt(t.nsec)) / 1e9;
    }
    if (scale == 0) {
        var info: [2]u32 = .{ 1, 1 };
        _ = mach_timebase_info(&info);
        scale = @as(f64, @floatFromInt(info[0])) / @as(f64, @floatFromInt(info[1])) / 1e9;
    }
    return @as(f64, @floatFromInt(mach_absolute_time())) * scale;
}

/// Reads the switch; `n` routed layers per forward.
pub fn init(n: usize) void {
    const raw = std.c.getenv("TF_QWEN4_LAT") orelse return;
    const level = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0;
    if (level == 0 or n == 0 or n > max_layers) return;
    tokens = std.heap.page_allocator.alloc(Token, max_tokens) catch return;
    layers = n;
    detail = level >= 2;
    opened = now();
    on = true;
    // The wait, stated once: there is no MTLSharedEventListener here, so no listener thread or queue.
    std.debug.print("QWEN4_LAT on: gate=MTLSharedEvent; GPU side: encodeSignalEvent ends each route buffer, encodeWaitForEvent precedes the routed experts in the next; host side: the expert pipe thread polls signaledValue 4000 times, then blocks in waitUntilSignaledValue:timeoutMS:, and resumes the GPU with setSignaledValue:\n", .{});
}

fn push(s: Sent) void {
    if (sent_len == sent.len) {
        on = false;
        return std.debug.print("QWEN4_LAT off: more than {d} command buffers pending\n", .{sent.len});
    }
    sent[(sent_head + sent_len) % sent.len] = s;
    sent_len += 1;
}

/// Token `token` (counted from 1), once it has begun (its record is fresh from then).
fn slot(token: usize) ?*Token {
    return if (token == 0 or token > tokens.len) null else &tokens[token - 1];
}

/// The command session tells this of its commits and retirements from now on.
pub fn attach(session: anytype) void {
    if (!on) return;
    const s = session orelse return;
    if (s.watch != null) return;
    for (s.pending.items) |_| push(.{});
    s.watch = &watched;
}

fn watched(commit: bool, times: [4]f64) void {
    if (!on) return;
    if (commit) {
        var s: Sent = .{ .token = posted_tokens, .commit = now() };
        if (tail_next) {
            s.kind = .tail;
            tail_next = false;
            tailed = true;
        } else if (slot(posted_tokens)) |t| {
            s.kind = if (tailed) .after else .other;
            if (!tailed) t.others += 1;
        }
        return push(s);
    }
    if (sent_len == 0) return;
    const s = sent[sent_head];
    sent_head = (sent_head + 1) % sent.len;
    sent_len -= 1;
    const t = slot(s.token) orelse return;
    switch (s.kind) {
        .other => {},
        .ahead, .early => if (s.layer < layers) {
            const l = &t.layer[s.layer];
            if (l.e_end == 0) l.e_start = times[0]; // the first of its buffers before the wait
            l.e_end = times[1];
            if (s.kind == .ahead) {
                l.p_start = times[0];
                l.p_end = times[1];
            } else l.e_own = times[0];
        },
        .after => t.after += times[1] - times[0],
        .route => {
            const l = &t.layer[s.layer];
            l.commit = s.commit;
            l.start = times[0];
            l.end = times[1];
            l.kernel = times[3] - times[2];
        },
        .tail => {
            t.tail_start = times[0];
            t.tail_end = times[1];
            t.tail_kernel = times[3] - times[2];
        },
    }
}

/// Encoding thread: the last commit was the early expert pass (TF_QWEN4_EXPERT_SPLIT) of the layer last posted, a
/// buffer of the token between two route buffers.
pub fn early() void {
    between(.early);
}

/// Encoding thread: the last commit was the read-ahead prediction (TF_QWEN4_EXPERT_FORECAST_SRC=1) of that layer.
pub fn ahead() void {
    between(.ahead);
}

fn between(kind: Kind) void {
    if (!on or sent_len == 0) return;
    const last = &sent[(sent_head + sent_len - 1) % sent.len];
    if (last.kind == .tail) {
        tail_next = true;
        tailed = false;
    } else if (last.kind == .other) {
        if (slot(last.token)) |t| t.others -= 1;
    } else return;
    last.* = .{ .kind = kind, .token = posted_tokens, .layer = posted_layer, .commit = last.commit };
}

/// Encoding thread: `layer`'s route was just committed (the last commit) and its job goes to the pipe.
pub fn posted(layer: usize, rows: usize) void {
    if (!on or rows != 1 or layer >= layers or sent_len == 0) return;
    const last = &sent[(sent_head + sent_len - 1) % sent.len];
    if (last.kind == .other) if (slot(last.token)) |t| {
        t.others -= 1;
    };
    if (layer == 0) {
        posted_tokens += 1;
        tailed = false;
        if (slot(posted_tokens)) |t| t.* = .{ .fresh = foreign, .began = last.commit, .thermal = thermal() };
        foreign = false;
        while (printed + 1 < posted_tokens) : (printed += 1) line(printed);
    }
    last.* = .{ .kind = .route, .token = posted_tokens, .layer = layer, .commit = last.commit };
    posted_layer = layer;
    tail_next = layer + 1 == layers;
}

/// A routed layer is demanded for `rows` rows: more than one is not a decode token.
pub fn forward(rows: usize) void {
    if (on and rows != 1) foreign = true;
}

pub const Step = enum { asked, set };

fn serving(layer: usize, rows: usize) ?*Layer {
    if (!on or rows != 1 or layer >= layers) return null;
    return &(slot(served_tokens) orelse return null).layer[layer];
}

/// Pipe thread: it starts waiting for `layer`'s gate, or is about to set it.
pub fn pipe(step: Step, layer: usize, rows: usize) void {
    if (on and !pipe_seen) {
        pipe_seen = true;
        const qos: c_uint = if (comptime builtin.os.tag.isDarwin()) qos_class_self() else 0;
        std.debug.print("QWEN4_LAT expert pipe thread qos_class=0x{x} (0x21 user-interactive, 0x19 user-initiated, 0x15 default, 0x11 utility, 0x09 background)\n", .{qos});
    }
    if (on and rows == 1 and step == .asked and layer == 0) served_tokens += 1;
    const l = serving(layer, rows) orelse return;
    if (step == .asked) l.asked = now() else l.set = now();
}

/// Pipe thread: it has `layer`'s ids (`blocked`: not within its spin); the arena's running miss count and join and
/// read nanoseconds before the demand.
pub fn ids(layer: usize, rows: usize, misses: u64, join_ns: u64, read_ns: u64, blocked: bool) void {
    const l = serving(layer, rows) orelse return;
    seen = .{ .misses = misses, .join = join_ns, .read = read_ns };
    l.blocked = blocked;
    l.ids = now();
}

/// Pipe thread, before `layer`'s demand: the arena's `aheadState` of its routed experts.
pub fn routed(layer: usize, rows: usize, read_ahead: [3]u32) void {
    const at = issued_at;
    issued_at = 0;
    const l = serving(layer, rows) orelse return;
    l.ra = read_ahead;
    if (at == 0) return;
    const taken: f64 = @bitCast(took_at.load(.acquire));
    l.woke = if (taken != 0) 1 else 2;
    l.wake = if (taken != 0) @max(0, taken - at) else 0;
}

/// The pipe thread issued a forecast (before its worker is woken); that worker has the forecast's first reads in hand.
pub fn issued() void {
    if (!on) return;
    took_at.store(0, .release);
    issued_at = now();
}
pub fn took() void {
    if (on) _ = took_at.cmpxchgStrong(0, @bitCast(now()), .acq_rel, .acquire);
}

/// Pipe thread: `layer`'s demand returned; the same counters after it.
pub fn demanded(layer: usize, rows: usize, misses: u64, join_ns: u64, read_ns: u64) void {
    const l = serving(layer, rows) orelse return;
    l.misses = @intCast(misses - seen.misses);
    l.join = @as(f64, @floatFromInt(join_ns - seen.join)) / 1e9;
    l.read = @as(f64, @floatFromInt(read_ns - seen.read)) / 1e9;
}

/// One gate's spans in seconds: layer `k` of a token, and the buffer that holds its wait.
const Span = struct { a: f64, late: f64, b: f64, read: f64, join: f64, pre: f64, post: f64, gap: f64, cb: f64, kernel: f64, drain: f64, misses: u32, blocked: bool, e_gpu: f64 = 0, resumed: f64 = 0, p_gpu: f64 = 0, p_gap: f64 = 0, e_after: f64 = 0, wait: f64 = 0 };

fn span(t: *const Token, k: usize) Span {
    const l = t.layer[k];
    const next: [3]f64 = if (k + 1 < layers) .{ t.layer[k + 1].start, t.layer[k + 1].end, t.layer[k + 1].kernel } else .{ t.tail_start, t.tail_end, t.tail_kernel };
    var x: Span = .{ .kernel = next[2], .drain = l.ids - l.asked, .a = l.ids - l.end, .late = @max(0, l.asked - l.end), .b = l.set - l.ids - l.read - l.join, .read = l.read, .join = l.join, .pre = l.set - next[0], .post = next[1] - l.set, .gap = next[0] - l.end, .cb = next[1] - next[0], .misses = l.misses, .blocked = l.blocked };
    if (l.e_end != 0) {
        x.pre = l.set - l.e_start;
        x.gap = l.e_start - l.end;
        x.e_gpu = l.e_end - l.e_start;
        x.resumed = next[0] - @max(l.set, l.e_end);
        x.e_after = @max(0, l.e_end - @max(l.set, l.e_start));
        x.wait = @max(0, l.set - l.e_end);
        x.p_gpu = l.p_end - l.p_start;
        if (l.p_end != 0 and l.e_own != 0) x.p_gap = l.e_own - l.p_end;
    }
    return x;
}

/// Per-token sums in seconds. Counts of layers: zero (no demand miss), quiet (no miss and no join: no flash in the
/// round trip; a_quiet and over_quiet are theirs), early (the ids were seen before the buffer's GPU end), blocked
/// (the pipe thread was blocked on the shared event, not spinning, when the route landed).
const Sums = struct {
    wall: f64 = 0,
    f: f64 = 0,
    f_gpu: f64 = 0,
    sched: f64 = 0,
    cb0: f64 = 0,
    a: f64 = 0,
    late: f64 = 0,
    b: f64 = 0,
    read: f64 = 0,
    join: f64 = 0,
    post: f64 = 0,
    over: f64 = 0,
    pre: f64 = 0,
    gap: f64 = 0,
    gpu: f64 = 0,
    kernel: f64 = 0,
    idle: f64 = 0,
    drain: f64 = 0,
    demand: f64 = 0,
    misses: f64 = 0,
    zero: f64 = 0,
    quiet: f64 = 0,
    a_quiet: f64 = 0,
    over_quiet: f64 = 0,
    early: f64 = 0,
    blocked: f64 = 0,
    residual: f64 = 0,
    e_gpu: f64 = 0,
    resumed: f64 = 0,
    p_gpu: f64 = 0,
    p_gap: f64 = 0,
    e_after: f64 = 0,
    wait: f64 = 0,
    wait0: f64 = 0,
    misses0: f64 = 0,
    ra_done: f64 = 0,
    ra_fly: f64 = 0,
    ra_queued: f64 = 0,
    ra_wake: f64 = 0,
    ra_wake_max: f64 = 0,
    ra_woke: f64 = 0,
    ra_slept: f64 = 0,
};
const names = std.meta.fieldNames(Sums);
const counts = [_][]const u8{ "misses", "zero", "quiet", "early", "blocked", "misses0", "ra_done", "ra_fly", "ra_queued", "ra_woke", "ra_slept" };
/// Each layer's least `post` and least buffer time over the whole tokens.
const Least = struct { post: [max_layers]f64 = @splat(std.math.inf(f64)), cb: [max_layers]f64 = @splat(std.math.inf(f64)) };

fn us(x: f64) i64 {
    return @intFromFloat(@round(x * 1e6));
}

/// Whether token `i` is whole: every buffer and step of it recorded, the token before it too, no prefill between.
fn whole(i: usize) bool {
    if (i == 0 or i >= tokens.len) return false;
    const t = &tokens[i];
    if (tokens[i - 1].tail_end == 0 or t.fresh or t.tail_end == 0 or t.others != 0) return false;
    for (t.layer[0..layers]) |l| if (l.end == 0 or l.ids == 0 or l.set == 0) return false;
    return true;
}

fn sums(i: usize, least: ?*const Least) ?Sums {
    if (!whole(i)) return null;
    const t = &tokens[i];
    const before = tokens[i - 1].tail_end;
    const first = t.layer[0];
    var s: Sums = .{ .wall = t.tail_end - before, .f = first.commit - before, .f_gpu = tokens[i - 1].after, .sched = first.start - first.commit, .cb0 = first.end - first.start };
    s.gpu = s.cb0;
    s.kernel = first.kernel;
    for (0..layers) |k| {
        const x = span(t, k);
        const over = if (least) |m| x.post - m.post[k] else 0;
        s.a += x.a;
        s.late += x.late;
        s.b += x.b;
        s.read += x.read;
        s.join += x.join;
        s.post += x.post;
        s.over += over;
        s.pre += x.pre;
        s.gap += x.gap;
        s.gpu += x.cb + x.e_gpu;
        s.e_gpu += x.e_gpu;
        s.resumed += x.resumed;
        s.p_gpu += x.p_gpu;
        s.p_gap += x.p_gap;
        s.e_after += x.e_after;
        s.wait += x.wait;
        if (k == 0) s.wait0 = x.wait;
        if (k == 0) s.misses0 = @floatFromInt(x.misses);
        s.ra_done += @floatFromInt(t.layer[k].ra[0]);
        s.ra_fly += @floatFromInt(t.layer[k].ra[1]);
        s.ra_queued += @floatFromInt(t.layer[k].ra[2]);
        s.ra_wake += t.layer[k].wake;
        s.ra_wake_max = @max(s.ra_wake_max, t.layer[k].wake);
        s.ra_woke += @floatFromInt(@intFromBool(t.layer[k].woke == 1));
        s.ra_slept += @floatFromInt(@intFromBool(t.layer[k].woke == 2));
        s.kernel += x.kernel;
        s.drain += x.drain;
        s.demand += x.b + x.read + x.join;
        if (least) |m| s.idle += x.cb - m.cb[k];
        s.misses += @floatFromInt(x.misses);
        s.early += @floatFromInt(@intFromBool(x.a < 0));
        s.blocked += @floatFromInt(@intFromBool(x.blocked));
        s.zero += @floatFromInt(@intFromBool(x.misses == 0));
        if (x.misses == 0 and x.join == 0) {
            s.quiet += 1;
            s.a_quiet += x.a;
            s.over_quiet += over;
        }
    }
    s.residual = s.wall - (s.f + s.sched + s.cb0 + s.a + s.b + s.read + s.join + s.post);
    return s;
}

fn isCount(comptime name: []const u8) bool {
    @setEvalBranchQuota(8000);
    inline for (counts) |c| if (comptime std.mem.eql(u8, name, c)) return true;
    return false;
}

fn line(i: usize) void {
    const s = sums(i, null) orelse return;
    std.debug.print("QWEN4_LAT tok={d} t_ms={d} thermal={d}", .{ i, @divTrunc(us(tokens[i].began - opened), 1000), tokens[i].thermal });
    inline for (names) |name| {
        if (comptime std.mem.eql(u8, name, "over") or std.mem.eql(u8, name, "idle") or std.mem.eql(u8, name, "over_quiet")) continue;
        if (comptime isCount(name)) std.debug.print(" {s}={d:.0}", .{ name, @field(s, name) }) else std.debug.print(" {s}_us={d}", .{ name, us(@field(s, name)) });
    }
    std.debug.print("\n", .{});
    if (!detail) return;
    const t = &tokens[i];
    for (0..layers) |k| {
        const x = span(t, k);
        std.debug.print("QWEN4_LAT_LAYER tok={d} layer={d} misses={d} blocked={d} a_us={d} late_us={d} b_us={d} read_us={d} join_us={d} pre_us={d} post_us={d} gap_us={d} cb_us={d}\n", .{ i, k, x.misses, @intFromBool(x.blocked), us(x.a), us(x.late), us(x.b), us(x.read), us(x.join), us(x.pre), us(x.post), us(x.gap), us(x.cb) });
    }
}

/// Mean, median and 90th percentile, in microseconds.
fn spread(values: []f64) [3]i64 {
    if (values.len == 0) return .{ 0, 0, 0 };
    std.mem.sort(f64, values, {}, std.sort.asc(f64));
    var sum: f64 = 0;
    for (values) |v| sum += v;
    return .{ us(sum / @as(f64, @floatFromInt(values.len))), us(values[values.len / 2]), us(values[@min(values.len - 1, values.len * 9 / 10)]) };
}

/// The run's summary over the whole decode tokens: each span's median and 90th percentile, per token and per layer.
pub fn summary() void {
    if (!on) return;
    const count = @min(posted_tokens, tokens.len);
    while (printed < count) : (printed += 1) line(printed);
    var least: Least = .{};
    var n: usize = 0;
    for (1..@max(count, 1)) |i| {
        if (!whole(i)) continue;
        n += 1;
        for (0..layers) |k| {
            const x = span(&tokens[i], k);
            least.post[k] = @min(least.post[k], x.post);
            least.cb[k] = @min(least.cb[k], x.cb);
        }
    }
    if (n == 0) return std.debug.print("QWEN4_LAT_SUMMARY tokens=0 begun={d}\n", .{posted_tokens});
    const values = std.heap.page_allocator.alloc(f64, n * layers) catch return;
    defer std.heap.page_allocator.free(values);
    var floor: [2]f64 = .{ 0, 0 };
    for (0..layers) |k| floor = .{ floor[0] + least.post[k], floor[1] + least.cb[k] };
    std.debug.print("QWEN4_LAT_SUMMARY tokens={d} begun={d} layers={d} post_floor_us={d} cb_floor_us={d}\n", .{ n, posted_tokens, layers, us(floor[0]), us(floor[1]) });
    inline for (names) |name| {
        var m: usize = 0;
        for (1..count) |i| if (sums(i, &least)) |s| {
            values[m] = @field(s, name) * @as(f64, if (comptime isCount(name)) 1e-6 else 1);
            m += 1;
        };
        const v = spread(values[0..m]);
        std.debug.print("QWEN4_LAT_SUMMARY per_token {s}{s} mean={d} median={d} p90={d}\n", .{ name, if (comptime isCount(name)) "" else "_us", v[0], v[1], v[2] });
    }
    // Per gate. quiet: no miss and no join, so a, b and `over` are the round trip with no flash in it; joined: no miss
    // but a read-ahead read was waited for; miss. Then `a` by whether the pipe thread caught the route spinning or was
    // blocked, and `over` by how long the buffer holding the wait had been running when the gate was set (`pre`): the
    // longer the GPU sat at the wait, the more a slow resume would show.
    const Class = enum { quiet, joined, miss, spun, blocked, pre_under_1ms, pre_1_to_4ms, pre_over_4ms };
    const Field = enum { a, b, read, join, pre, over };
    inline for (comptime std.enums.values(Class)) |class| inline for (comptime std.enums.values(Field)) |field| {
        const wanted = comptime switch (class) {
            .quiet, .joined, .miss => true,
            .spun, .blocked => field == .a,
            else => field == .over,
        };
        if (wanted) {
            var m: usize = 0;
            for (1..count) |i| {
                if (!whole(i)) continue;
                for (0..layers) |k| {
                    const x = span(&tokens[i], k);
                    const in = switch (class) {
                        .quiet => x.misses == 0 and x.join == 0,
                        .joined => x.misses == 0 and x.join != 0,
                        .miss => x.misses != 0,
                        .spun => !x.blocked,
                        .blocked => x.blocked,
                        .pre_under_1ms => x.pre < 1e-3,
                        .pre_1_to_4ms => x.pre >= 1e-3 and x.pre < 4e-3,
                        .pre_over_4ms => x.pre >= 4e-3,
                    };
                    if (!in) continue;
                    values[m] = if (field == .over) x.post - least.post[k] else @field(x, @tagName(field));
                    m += 1;
                }
            }
            const v = spread(values[0..m]);
            std.debug.print("QWEN4_LAT_SUMMARY per_layer {s} {s}_us n={d} mean={d} median={d} p90={d}\n", .{ @tagName(class), @tagName(field), m, v[0], v[1], v[2] });
        }
    };
}
