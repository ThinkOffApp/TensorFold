//! A minimal C entry for an app host (the iOS test app, or its macOS twin) on one Qwen4 Metal stream; no lane host,
//! no HTTP. tf_qwen4_greedy runs a fixed token prompt greedily (argmax of the BF16 logits, lower id on ties: the
//! server's temperature 0 draw), loading the model per call. The session API (tf_qwen4_open / chat / reset / close)
//! keeps the model and the stream loaded and chats in text through the server's tokenizer and chat template.
//! The caller sets TF_QWEN4_* (Q8, expert cache) in the environment before the first call.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);
const Draft = F.mtp_gpu.Draft(G);
const Snap = F.snapshot.Snapshot(B);
const Mini = @import("qwen4").minicpm5_app;
const MiniEngine = Mini.engine.Engine(M);
const SmallDense = @import("small_dense");

// On iOS this library is compiled against a std with the Zig 0.17 iOS Io.Threaded fix (zig/build/qwen4_app.zig).

pub const Stats = extern struct {
    load_seconds: f64 = 0,
    prefill_seconds: f64 = 0,
    decode_seconds: f64 = 0,
    decode_tokens_per_second: f64 = 0,
    generated: u32 = 0,
    error_code: i32 = 0,
    error_name: [64]u8 = @splat(0),
    // chat turns only: tokens prefilled this turn, tokens the stream holds after it, prefill rate
    prompt_tokens: u32 = 0,
    context_tokens: u32 = 0,
    prefill_tokens_per_second: f64 = 0,
    // 1 when TF_QWEN4_TOOL_MARGIN opened this reply with <tool_call> although another token scored higher
    forced_call: u32 = 0,
    // TF_QWEN4_MTP (else 0): main-model forwards of the reply's decode, those of them that read a drafted second
    // token, and drafted tokens that were the model's own pick (each saved a forward)
    passes: u32 = 0,
    drafted: u32 = 0,
    accepted: u32 = 0,
};

const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, problem: *F.Problem) !G {
        return G.load(a, b, c, problem, .hf);
    }
};

/// malloc for small blocks, whole pages for 1 MiB and up: the loader's large temporaries (safetensors headers, the
/// int8 requantization) go back to the OS when freed instead of staying dirty in malloc's zones (~0.5 GB on macOS 27).
const split = struct {
    const large = 1 << 20;
    const Alignment = std.mem.Alignment;
    fn pick(len: usize) std.mem.Allocator {
        return if (len >= large) std.heap.page_allocator else std.heap.c_allocator;
    }
    fn alloc(_: *anyopaque, len: usize, alignment: Alignment, ret: usize) ?[*]u8 {
        const a = pick(len);
        return a.vtable.alloc(a.ptr, len, alignment, ret);
    }
    fn resize(_: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret: usize) bool {
        if ((memory.len >= large) != (new_len >= large)) return false;
        const a = pick(memory.len);
        return a.vtable.resize(a.ptr, memory, alignment, new_len, ret);
    }
    fn remap(_: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret: usize) ?[*]u8 {
        if ((memory.len >= large) != (new_len >= large)) return null;
        const a = pick(memory.len);
        return a.vtable.remap(a.ptr, memory, alignment, new_len, ret);
    }
    fn free(_: *anyopaque, memory: []u8, alignment: Alignment, ret: usize) void {
        const a = pick(memory.len);
        a.vtable.free(a.ptr, memory, alignment, ret);
    }
    const allocator: std.mem.Allocator = .{ .ptr = undefined, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
};

fn now() f64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(f64, @floatFromInt(t.sec)) + @as(f64, @floatFromInt(t.nsec)) * 1e-9;
}

fn argmax(logits: anytype) u32 {
    var best: usize = 0;
    var bv: f32 = -std.math.inf(f32);
    for (logits, 0..) |h, i| {
        const v: f32 = if (@TypeOf(h) == u16) @bitCast(@as(u32, h) << 16) else h;
        if (v > bv) {
            bv = v;
            best = i;
        }
    }
    return @intCast(best);
}

/// The memory the engine may plan with. The iOS Simulator's Metal device reports no working set size at all, so
/// there the plan gets 8 GiB, about what a phone gives; on a phone and a Mac it is what the device reports.
fn roomOn(device: M.Device) u64 {
    const most = device.maxWorkingSet();
    if (most == 0 and @import("builtin").abi == .simulator) return @as(u64, 8) << 30;
    return most -| device.allocated();
}

fn run(dir: []const u8, prompt: []const u32, out: []u32, context: usize, stats: *Stats) !void {
    if (try Mini.matches(std.heap.c_allocator, dir)) return Mini.greedy(M, dir, prompt, out, context, stats);
    const a = split.allocator;
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const t0 = now();
    const device = try M.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    if (SmallDense.isDenseModel(a, io, dir)) {
        const d = try SmallDense.MetalDense.open(a, io, device, queue, dir, context);
        defer d.deinit();
        stats.load_seconds = now() - t0;
        const t1 = now();
        var at: usize = 0;
        var logits: []const u16 = &.{};
        while (at < prompt.len) {
            const end = @min(prompt.len, at + SmallDense.CHUNK);
            logits = try d.forward(prompt[at..end], end == prompt.len);
            at = end;
        }
        const vocab = d.cfg.vocab;
        var token = argmax(logits[0..vocab]);
        stats.prefill_seconds = now() - t1;
        const t2 = now();
        var forced: []u32 = &.{};
        if (std.c.getenv("TF_QWEN4_FORCED_IDS")) |path| {
            const f = std.c.fopen(path, "rb") orelse return error.Qwen4ForcedIds;
            defer _ = std.c.fclose(f);
            forced = try a.alloc(u32, out.len);
            forced = forced[0..std.c.fread(@ptrCast(forced.ptr), 4, forced.len, f)];
        }
        const dump: ?*std.c.FILE = if (std.c.getenv("TF_QWEN4_LOGITS_OUT")) |path| std.c.fopen(path, "wb") orelse return error.Qwen4LogitsOut else null;
        defer if (dump) |f| {
            _ = std.c.fclose(f);
        };
        for (out, 0..) |*o, i| {
            o.* = token;
            stats.generated = @intCast(i + 1);
            if (dump) |f| if (std.c.fwrite(@ptrCast(logits.ptr), 2, vocab, f) != vocab) return error.Qwen4LogitsOut;
            if (i + 1 == out.len) break;
            if (i < forced.len) token = forced[i];
            logits = try d.forward(&.{token}, true);
            token = argmax(logits[0..vocab]);
        }
        stats.decode_seconds = now() - t2;
        if (out.len > 1 and stats.decode_seconds > 0) stats.decode_tokens_per_second = @as(f64, @floatFromInt(out.len - 1)) / stats.decode_seconds;
        return;
    }
    var commands = M.CommandSession.init(a, queue);
    defer commands.deinit() catch {};
    var b: B = .{ .device = device, .queue = queue, .commands = &commands };
    var p: F.Problem = .{};
    const budget = roomOn(device);
    const e = E.open(a, io, dir, &b, .{ .capacity = context, .window = 16, .streams = 1, .budget = budget, .lean = true }, &p, Loader{}) catch |err| {
        if (p.name().len > 0) std.log.err("qwen4 open refused {s}", .{p.name()});
        return err;
    };
    defer e.close() catch {};
    const slot = try e.lease();
    stats.load_seconds = now() - t0;
    // The prompt in 16-token windows, as the server's prompt pass cuts it.
    const t1 = now();
    var at: usize = 0;
    while (at < prompt.len) {
        const end = @min(prompt.len, at + 16);
        try e.forward(&.{.{ .state = &slot.state, .tokens = prompt[at..end] }}, E.NoDraw{}, &p);
        try e.keep(slot, end - at);
        try b.drain();
        at = end;
    }
    const vocab = e.c.vocab;
    const logits: [*]const u16 = @ptrCast(@alignCast(slot.last.contents()));
    var token = argmax(logits[0..vocab]);
    stats.prefill_seconds = now() - t1;
    const t2 = now();
    const gpu0 = commands.gpu_seconds;
    defer std.debug.print("QWEN4_DECODE_GPU_S {d:.3}\n", .{commands.gpu_seconds - gpu0});
    // A quality comparison's two files. TF_QWEN4_FORCED_IDS: little-endian u32 token ids, fed one a forward in
    // place of the greedy tokens (teacher forcing; `out` still receives the greedy ones). TF_QWEN4_LOGITS_OUT:
    // every forward's BF16 logits appended to that file, the prompt's last row first.
    var forced: []u32 = &.{};
    if (std.c.getenv("TF_QWEN4_FORCED_IDS")) |path| {
        const f = std.c.fopen(path, "rb") orelse return error.Qwen4ForcedIds;
        defer _ = std.c.fclose(f);
        forced = try a.alloc(u32, out.len);
        forced = forced[0..std.c.fread(@ptrCast(forced.ptr), 4, forced.len, f)];
    }
    const dump: ?*std.c.FILE = if (std.c.getenv("TF_QWEN4_LOGITS_OUT")) |path| std.c.fopen(path, "wb") orelse return error.Qwen4LogitsOut else null;
    defer if (dump) |f| {
        _ = std.c.fclose(f);
    };
    for (out, 0..) |*o, i| {
        o.* = token;
        stats.generated = @intCast(i + 1);
        if (dump) |f| if (std.c.fwrite(@ptrCast(logits), 2, vocab, f) != vocab) return error.Qwen4LogitsOut;
        if (i + 1 == out.len) break;
        if (i < forced.len) token = forced[i];
        try e.forward(&.{.{ .state = &slot.state, .tokens = &.{token} }}, E.NoDraw{}, &p);
        try e.keep(slot, 1);
        try b.drain();
        token = argmax(logits[0..vocab]);
    }
    stats.decode_seconds = now() - t2;
    if (out.len > 1 and stats.decode_seconds > 0) stats.decode_tokens_per_second = @as(f64, @floatFromInt(out.len - 1)) / stats.decode_seconds;
    try e.release(slot);
}

/// Returns 0 on success; on failure `stats.error_name` holds the Zig error name. `out` receives `max_new` tokens
/// (the first is the prompt's greedy successor).
pub export fn tf_qwen4_greedy(dir: [*:0]const u8, prompt: [*]const u32, prompt_len: usize, out: [*]u32, max_new: usize, context: usize, stats: *Stats) c_int {
    stats.* = .{};
    run(std.mem.span(dir), prompt[0..prompt_len], out[0..max_new], context, stats) catch |err| {
        const name = @errorName(err);
        const n = @min(name.len, stats.error_name.len - 1);
        @memcpy(stats.error_name[0..n], name[0..n]);
        stats.error_code = 1;
        return 1;
    };
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Chat session: the model stays loaded; each turn renders the Qwen4 chat template (thinking off, as the server's
// chat_template_kwargs enable_thinking=false), tokenizes with the server's tokenizer (tokenizer.json, request text
// masked so it never becomes a control token), prefills only what the kept stream has not seen and streams the
// reply's UTF-8 through a callback.

const tokenizer = @import("tokenizer");
const template = @import("template");

/// Returns nonzero to stop the turn. `bytes` is a complete UTF-8 piece (not NUL-terminated).
pub const Piece = *const fn (user: ?*anyopaque, bytes: [*]const u8, len: usize) callconv(.c) c_int;

const Message = struct { role: []const u8, content: []u8 };

pub const Session = struct {
    mini: ?MiniEngine = null,
    a: std.mem.Allocator,
    threaded: std.Io.Threaded,
    device: M.Device,
    queue: M.Queue,
    commands: M.CommandSession,
    b: B,
    e: *E,
    slot: *E.Slot,
    dense: ?*SmallDense.MetalDense = null,
    tok: tokenizer.Tokenizer,
    compiled: template.Compiled,
    /// tokenizer_config.json's *_token strings (template globals, as the server passes them) and its JSON arena.
    arena: std.heap.ArenaAllocator,
    specials: std.json.Value,
    eos: []const u32,
    im_end: u32,
    context: usize,
    /// Owned copy of `TF_QWEN4_SYSTEM`, loaded on open and refreshed on every `tf_qwen4_reset` (empty when unset).
    system: []u8 = &.{},
    /// TF_QWEN4_TOOLS at open: a JSON array of function schemas the chat template lists in its opening system
    /// block (null: none). The model answers a request that needs one with a <tool_call> block.
    tools: std.json.Value = .null,
    /// TF_QWEN4_TOOL_MARGIN at open (needs tools): a reply to the user opens with <tool_call> when that token's
    /// logit is within this much of the best other first token, instead of only when it is the best. Null: off.
    tool_margin: ?f32 = null,
    history: std.ArrayList(Message) = .empty,
    /// The rendered conversation the stream (plus `pending`) stands for; empty: nothing kept.
    said: std.ArrayList(u8) = .empty,
    /// Ids that belong to the conversation but are not in the stream yet (the reply's last token, its <|im_end|>).
    pending: std.ArrayList(u32) = .empty,
    /// `said` ends where the next user message's content starts (tf_qwen4_prime), not on <|im_end|>; `open` is the
    /// byte in `said` of the special token that opens that message.
    open: ?usize = null,
    /// The last turn's prompt ids (fed this turn) and generated ids (the stop token included when sampled).
    last_prompt: std.ArrayList(u32) = .empty,
    last_ids: std.ArrayList(u32) = .empty,
    /// Optional active vision frame (owned by Session until resetStream / close).
    vis_rows: ?M.Buffer = null,
    vis_pos3: []i32 = &.{},
    vis_spans: [1]E.State.VisionSpan = .{.{ .at = 0, .n = 0, .row = 0 }},
    rng: u64,
    /// TF_QWEN4_MTP_MEASURE at open: the MTP head guesses the token after each decoded one and counts how often
    /// the main model then picks it (mtp_measure.zig). Null: the head is never read. The reply is the same either way.
    mtp: ?*F.mtp_measure.Measure = null,
    /// TF_QWEN4_MTP at open: the MTP head on the device drafts one token ahead and a forward reads two tokens
    /// (mtp_gpu.zig). Null: no head, a forward a token. The reply's tokens are the same either way.
    draft: ?*Draft = null,
    /// TF_QWEN4_MTP_CHECK with it (diagnostic, three forwards a step): every two-row forward is rolled back and
    /// its rows are read again one a forward, and both rows' logits are compared bit for bit. The reply is decoded
    /// from the one-row forwards. Pairs checked, and those whose first / second row was identical, over the session.
    draft_check: ?[3]u64 = null,
    /// Which of the head's guesses get a second row (TF_QWEN4_MTP_MIN_P), and how likely each is to land.
    gate: F.mtp_gate.Gate = .{},
    /// Opt-in single-slot prefix snapshot budget in bytes (`TF_QWEN4_PREFIX_CACHE_MB`, 0 = off).
    prefix_budget: u64 = 0,
    /// Cached snapshot of the rendered prefix ending right before the first user message's content.
    prefix_snap: ?Snap = null,
    /// Rendered bytes (`said`) and `open` offset corresponding to `prefix_snap`.
    prefix_said: []u8 = &.{},
    prefix_open: usize = 0,
};

fn setError(stats: *Stats, err: anyerror) void {
    const name = @errorName(err);
    const n = @min(name.len, stats.error_name.len - 1);
    stats.error_name = @splat(0);
    @memcpy(stats.error_name[0..n], name[0..n]);
    stats.error_code = 1;
}

fn readJsonValue(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) std.json.Value {
    const path = std.fs.path.join(a, &.{ dir, name }) catch return .null;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return .null;
    return std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch .null;
}

fn openSession(dir: []const u8, context: usize, stats: *Stats) !*Session {
    const a = split.allocator;
    const s = try a.create(Session);
    errdefer a.destroy(s);
    s.* = .{ .a = a, .threaded = .init_single_threaded, .device = undefined, .queue = undefined, .commands = undefined, .b = undefined, .e = undefined, .slot = undefined, .tok = undefined, .compiled = undefined, .arena = .init(a), .specials = .null, .eos = &.{}, .im_end = 0, .context = context, .rng = @bitCast(@as(i64, @intFromFloat(now() * 1e6)) | 1) };
    // TF_QWEN4_SEED: a fixed seed for the sampler (a repeatable sampled run); unset: seeded by the clock, as above.
    if (std.c.getenv("TF_QWEN4_SEED")) |raw| s.rng = (std.fmt.parseInt(u64, std.mem.span(raw), 10) catch 1) | 1;
    errdefer s.arena.deinit();
    const io = s.threaded.io();
    const t0 = now();
    // The text side first: a missing template fails before the weights load.
    const ja = s.arena.allocator();
    s.tok = try tokenizer.loadTokenizer(io, a, dir);
    errdefer s.tok.deinit();
    const source = blk: {
        for ([_][]const u8{ "chat_template.jinja", "tokenizer-compat/chat_template.jinja" }) |name| {
            const path = try std.fs.path.join(ja, &.{ dir, name });
            if (std.Io.Dir.cwd().readFileAlloc(io, path, ja, .limited(16 << 20))) |text| break :blk text else |_| {}
        }
        return error.NoChatTemplate;
    };
    var diag: template.Diag = .{};
    s.compiled = template.compile(a, source, &diag) catch |err| {
        if (diag.msg.len > 0) std.log.err("qwen4 chat template: {s}", .{diag.msg});
        return err;
    };
    errdefer s.compiled.deinit();
    // Template globals and stop ids as the server's hf_text.zig derives them.
    const config = readJsonValue(ja, io, dir, "tokenizer_config.json");
    var globals: std.json.ObjectMap = .empty;
    if (config == .object) {
        var it = config.object.iterator();
        while (it.next()) |e| {
            if (!std.mem.endsWith(u8, e.key_ptr.*, "_token")) continue;
            switch (e.value_ptr.*) {
                .string => try globals.put(ja, e.key_ptr.*, e.value_ptr.*),
                .object => |o| if (o.get("content")) |c| if (c == .string) try globals.put(ja, e.key_ptr.*, c),
                else => {},
            }
        }
    }
    try globals.put(ja, "thinking_mode", .{ .string = "chat" });
    s.specials = .{ .object = globals };
    try refreshSystemFromEnv(s);
    errdefer if (s.system.len > 0) a.free(s.system);
    if (std.c.getenv("TF_QWEN4_TOOLS")) |v| {
        const tools = std.json.parseFromSliceLeaky(std.json.Value, ja, std.mem.span(v), .{}) catch return error.Qwen4ToolsNotJson;
        if (tools != .array) return error.Qwen4ToolsNotJson;
        if (tools.array.items.len > 0) s.tools = tools;
    }
    if (std.c.getenv("TF_QWEN4_TOOL_MARGIN")) |v| {
        const m = std.fmt.parseFloat(f32, std.mem.span(v)) catch return error.Qwen4ToolMarginNotNumber;
        if (!(m >= 0)) return error.Qwen4ToolMarginNotNumber;
        if (s.tools != .null) s.tool_margin = m;
    }
    const vocab_n = s.tok.id_to_token.tokens.items.len;
    const model_config = readJsonValue(ja, io, dir, "config.json");
    const generation = readJsonValue(ja, io, dir, "generation_config.json");
    const bound = try tokenizer.eos.vocabulary(model_config, vocab_n);
    var eos: std.ArrayList(u32) = .empty;
    try eos.appendSlice(ja, try tokenizer.eos.resolve(ja, model_config, generation, bound));
    s.im_end = s.tok.specialTokenId("<|im_end|>") orelse (if (eos.items.len > 0) eos.items[0] else return error.NoImEnd);
    try tokenizer.eos.appendId(ja, &eos, s.im_end, bound);
    s.eos = eos.items;

    if (Mini.isConfig(model_config)) {
        s.mini = try Mini.open(M, a, dir, context);
        stats.load_seconds = now() - t0;
        return s;
    }

    const pool = M.objc.Pool.push();
    defer pool.pop();
    s.device = try M.Device.init();
    errdefer s.device.deinit();
    s.queue = try s.device.queue();
    errdefer s.queue.deinit();
    s.commands = M.CommandSession.init(a, s.queue);
    errdefer s.commands.deinit() catch {};
    s.b = .{ .device = s.device, .queue = s.queue, .commands = &s.commands };
    if (SmallDense.isDenseModel(a, io, dir)) {
        s.dense = try SmallDense.MetalDense.open(a, io, s.device, s.queue, dir, context);
        stats.load_seconds = now() - t0;
        return s;
    }
    var p: F.Problem = .{};
    const budget = roomOn(s.device);
    const mtp_lean_rows: usize = if (F.mtp_gpu.on() and F.mtp_gpu.depthFromEnv() > 1) F.mtp_gpu.depthFromEnv() + 1 else 1;
    s.e = E.open(a, io, dir, &s.b, .{ .capacity = context, .window = 16, .streams = 1, .budget = budget, .lean = true, .lean_rows = mtp_lean_rows }, &p, Loader{}) catch |err| {
        if (p.name().len > 0) std.log.err("qwen4 open refused {s}", .{p.name()});
        return err;
    };
    errdefer s.e.close() catch {};
    s.slot = try s.e.lease();
    if (F.mtp_gpu.on()) {
        // A checkpoint without the head, or one this build cannot place, decodes a token a forward as without the switch.
        if (Draft.open(a, s.e)) |d| {
            s.draft = d;
            s.gate = F.mtp_gate.Gate.fromEnv();
            if (std.c.getenv("TF_QWEN4_MTP_CHECK")) |raw| if (!std.mem.eql(u8, std.mem.span(raw), "0")) {
                s.draft_check = .{ 0, 0, 0 };
            };
            if (std.c.getenv("TF_QWEN4_MEM_REPORT") != null) std.debug.print("QWEN4_MTP_MEMORY head_weights_mb={d:.1} head_cache_and_logits_mb={d:.1} streams_tap_mb={d:.1} state_frames_added=0 experts={s}\n", .{ mib(d.weight_bytes), mib(d.state_bytes), mib(s.e.streams_tap.?.capacity * s.e.streams_tap.?.row_bytes), if (d.pools != null) "cache" else "bf16" });
        } else |err| std.debug.print("QWEN4_MTP off: {s}\n", .{@errorName(err)});
    } else if (F.mtp_measure.on()) {
        const m = try F.mtp_measure.Measure.open(a, &s.e.reader, &s.e.c);
        errdefer m.close();
        try s.e.tapStreams(context);
        s.mtp = m;
    }
    s.prefix_budget = prefixBudgetFromEnv();
    stats.load_seconds = now() - t0;
    return s;
}

fn prefixBudgetFromEnv() u64 {
    const raw = std.c.getenv("TF_QWEN4_PREFIX_CACHE_MB") orelse return 0;
    const mb = std.fmt.parseInt(u64, std.mem.span(raw), 10) catch return 0;
    return mb *| (1024 * 1024);
}

/// Frees a snapshot once the GPU is done: a reported fault passes the second drain, a GPU that hangs keeps the memory.
fn dropSnap(snap: *Snap) void {
    snap.close() catch snap.close() catch {};
}

fn clearPrefixSnap(s: *Session) void {
    if (s.prefix_snap) |snap_val| {
        var snap = snap_val;
        s.prefix_snap = null;
        dropSnap(&snap);
    }
    if (s.prefix_said.len > 0) {
        s.a.free(s.prefix_said);
        s.prefix_said = &.{};
    }
    s.prefix_open = 0;
}

/// Reloads `s.system` from `TF_QWEN4_SYSTEM` on `s.a`, keeping the previous slice intact on allocation failure.
fn refreshSystemFromEnv(s: *Session) !void {
    const next: []const u8 = if (std.c.getenv("TF_QWEN4_SYSTEM")) |v| std.mem.span(v) else "";
    const copy: []u8 = if (next.len > 0) try s.a.dupe(u8, next) else &.{};
    if (s.system.len > 0) s.a.free(s.system);
    s.system = copy;
}

fn clearConversation(s: *Session) void {
    for (s.history.items) |m| s.a.free(m.content);
    s.history.clearRetainingCapacity();
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    s.open = null;
}

/// Clears turn history and reloads `TF_QWEN4_SYSTEM` so the next turn reflects any updated system prompt.
fn resetConversation(s: *Session) !void {
    clearConversation(s);
    try refreshSystemFromEnv(s);
}

fn clearVision(s: *Session) void {
    if (s.mini != null) return;
    if (s.dense != null) return;
    s.slot.state.vision = null;
    if (s.vis_rows) |b| {
        s.b.drain() catch {};
        b.deinit();
        s.vis_rows = null;
    }
    if (s.vis_pos3.len > 0) {
        s.a.free(s.vis_pos3);
        s.vis_pos3 = &.{};
    }
}

fn resetStream(s: *Session) !void {
    if (s.mini) |*m| {
        m.reset();
        return;
    }
    if (s.dense) |d| {
        d.reset();
        return;
    }
    clearVision(s);
    if (s.mtp) |m| m.restart();
    if (s.draft) |d| d.restart();
    try s.e.release(s.slot);
    s.slot = try s.e.lease();
}

/// The conversation as the chat template renders it, with a generation prompt; the caller owns both slices.
pub fn render(s: *Session, a: std.mem.Allocator) !template.Str {
    return renderStarts(s, a, null);
}

/// `render`, and with `starts` the byte where each message's own output starts (sorted, on `a`).
fn renderStarts(s: *Session, a: std.mem.Allocator, starts: ?*[]usize) !template.Str {
    var list: std.json.Array = .init(a);
    if (s.system.len > 0) {
        var o: std.json.ObjectMap = .empty;
        try o.put(a, "role", .{ .string = "system" });
        try o.put(a, "content", .{ .string = s.system });
        try list.append(.{ .object = o });
    }
    for (s.history.items) |m| {
        var o: std.json.ObjectMap = .empty;
        try o.put(a, "role", .{ .string = m.role });
        try o.put(a, "content", .{ .string = m.content });
        try list.append(.{ .object = o });
    }
    var context: std.json.ObjectMap = .empty;
    try context.put(a, "enable_thinking", .{ .bool = false });
    var diag: template.Diag = .{};
    return template.renderMarked(a, &s.compiled, .{ .array = list }, s.tools, .{ .object = context }, s.specials, true, &diag, starts) catch |err| {
        if (diag.msg.len > 0) std.log.err("qwen4 chat template: {s}", .{diag.msg});
        return err;
    };
}

pub fn encodeFrom(s: *Session, a: std.mem.Allocator, r: template.Str, start: usize) ![]u32 {
    const text = r.s[start..];
    var spans: std.ArrayList(template.Span) = .empty;
    for (r.spans) |sp| if (sp[1] > start) try spans.append(a, .{ @max(start, sp[0]) - start, sp[1] - start });
    if (spans.items.len == 0) return s.tok.encode(a, text);
    return s.tok.encodeMasked(a, text, spans.items);
}

/// The ids of `r.s[start..end]` on its own, request spans clipped to it.
fn encodeRange(s: *Session, a: std.mem.Allocator, r: template.Str, start: usize, end: usize) ![]u32 {
    var spans: std.ArrayList(template.Span) = .empty;
    for (r.spans) |sp| if (sp[1] > start and sp[0] < end) try spans.append(a, .{ @max(start, sp[0]) - start, @min(end, sp[1]) - start });
    if (spans.items.len == 0) return s.tok.encode(a, r.s[start..end]);
    return s.tok.encodeMasked(a, r.s[start..end], spans.items);
}

fn bf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// Temperature, top-k 20 and top-p 0.95 (generation_config.json's), or argmax when `temperature` <= 0.
pub fn sample(s: *Session, logits: anytype, temperature: f32) u32 {
    if (!(temperature > 0)) return argmax(logits);
    const k = 20;
    var ids: [k]u32 = undefined;
    var vals: [k]f32 = @splat(-std.math.inf(f32));
    for (logits, 0..) |h, i| {
        const v: f32 = if (@TypeOf(h) == u16) bf16(h) else h;
        if (!(v > vals[k - 1])) continue;
        var j: usize = k - 1;
        while (j > 0 and vals[j - 1] < v) : (j -= 1) {
            vals[j] = vals[j - 1];
            ids[j] = ids[j - 1];
        }
        vals[j] = v;
        ids[j] = @intCast(i);
    }
    var probs: [k]f32 = undefined;
    var total: f32 = 0;
    for (&probs, vals) |*pr, v| {
        pr.* = @exp((v - vals[0]) / temperature);
        total += pr.*;
    }
    var keep: usize = 0;
    var mass: f32 = 0;
    while (keep < k) {
        mass += probs[keep] / total;
        keep += 1;
        if (mass >= 0.95) break;
    }
    s.rng ^= s.rng << 13;
    s.rng ^= s.rng >> 7;
    s.rng ^= s.rng << 17;
    const u = @as(f32, @floatFromInt(s.rng >> 40)) / @as(f32, 1 << 24);
    var acc: f32 = 0;
    var kept_total: f32 = 0;
    for (probs[0..keep]) |pr| kept_total += pr;
    for (probs[0..keep], 0..) |pr, i| {
        acc += pr / kept_total;
        if (u < acc) return ids[i];
    }
    return ids[keep - 1];
}

/// The longest prefix of `bytes` that ends on a UTF-8 character boundary.
fn completeUtf8(bytes: []const u8) usize {
    var end = bytes.len;
    var back: usize = 0;
    while (end > 0 and back < 4) : (back += 1) {
        const c = bytes[end - 1];
        if (c & 0xC0 != 0x80) {
            const need: usize = if (c < 0x80) 1 else if (c >> 5 == 0b110) 2 else if (c >> 4 == 0b1110) 3 else if (c >> 3 == 0b11110) 4 else 1;
            return if (need <= back + 1) bytes.len else end - 1;
        }
        end -= 1;
    }
    return bytes.len;
}

const PrefillSnap = struct {
    unique: u64 = 0,
    misses: u64 = 0,
    bytes: u64 = 0,
    ns_drain: u64 = 0,
    ns_demand: u64 = 0,
    ns_join: u64 = 0,
    ns_read: u64 = 0,
    wasted: u64 = 0,
    gpu_s: f64 = 0,
    wall_s: f64 = 0,

    fn capture(e: *E, commands: *const M.CommandSession) PrefillSnap {
        var out: PrefillSnap = .{ .gpu_s = commands.gpu_seconds, .wall_s = now() };
        if (e.weights.expert_cache) |ec| {
            const ar = &ec.arena;
            out.unique = ar.unique_demand_keys;
            out.misses = ar.demand_misses;
            out.bytes = ar.io.bytes + ar.ahead_io.bytes;
            out.ns_drain = ec.ns_drain;
            out.ns_demand = ec.ns_demand;
            out.ns_join = ar.ns_join;
            out.ns_read = ar.ns_read;
            out.wasted = ar.clock.ahead_wasted;
        }
        return out;
    }

    fn printDelta(a: PrefillSnap, b: PrefillSnap, tag: []const u8, idx: usize, rows: usize) void {
        const read_mb = @as(f64, @floatFromInt(b.bytes -| a.bytes)) / (1024.0 * 1024.0);
        const per_tok = if (rows > 0) read_mb / @as(f64, @floatFromInt(rows)) else 0;
        std.debug.print("{s} idx={d} rows={d} unique={d} misses={d} read_mb={d:.1} mb_per_tok={d:.1} wall_ms={d:.1} gpu_ms={d:.1} drain_ms={d:.1} demand_ms={d:.1} join_ms={d:.1} read_ms={d:.1} forecast_wasted={d}\n", .{
            tag,
            idx,
            rows,
            b.unique -| a.unique,
            b.misses -| a.misses,
            read_mb,
            per_tok,
            (b.wall_s - a.wall_s) * 1e3,
            (b.gpu_s - a.gpu_s) * 1e3,
            @as(f64, @floatFromInt(b.ns_drain -| a.ns_drain)) / 1e6,
            @as(f64, @floatFromInt(b.ns_demand -| a.ns_demand)) / 1e6,
            @as(f64, @floatFromInt(b.ns_join -| a.ns_join)) / 1e6,
            @as(f64, @floatFromInt(b.ns_read -| a.ns_read)) / 1e6,
            b.wasted -| a.wasted,
        });
    }
};

fn prefillStatsEnabled() bool {
    const raw = std.c.getenv("TF_QWEN4_PREFILL_STATS") orelse return false;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

fn mib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 20);
}

/// TF_QWEN4_DECODE_LOG=1 (diagnostic): one QWEN4_DECODE line a reply, with or without TF_QWEN4_MTP: forwards by
/// their rows and what they took, the head's time, and what the expert cache read per token fed.
fn decodeLog() bool {
    const raw = std.c.getenv("TF_QWEN4_DECODE_LOG") orelse return false;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

const DecodeTally = struct {
    on: bool,
    before: PrefillSnap = .{},
    /// forwards of one row and of two, their seconds, and the seconds of the head's guesses before them
    count: [2]u32 = .{ 0, 0 },
    seconds: [2]f64 = .{ 0, 0 },
    head_seconds: f64 = 0,
    guesses: u32 = 0,

    fn pass(t: *DecodeTally, two: bool, guessed: bool, head: f64, forward: f64) void {
        t.count[@intFromBool(two)] += 1;
        t.seconds[@intFromBool(two)] += forward;
        if (guessed) {
            t.head_seconds += head;
            t.guesses += 1;
        }
    }
    fn per(total: f64, n: anytype) f64 {
        return if (n == 0) 0 else total / @as(f64, @floatFromInt(n));
    }
    fn print(t: *const DecodeTally, s: *Session, fed: usize, stats: *const Stats) void {
        const after = PrefillSnap.capture(s.e, &s.commands);
        const passes = t.count[0] + t.count[1];
        std.debug.print("\nQWEN4_DECODE fed={d} passes={d} tokens_per_pass={d:.3} one_row={d} two_row={d} accepted={d} landed={d:.4} ms_one_row={d:.2} ms_two_row={d:.2} ms_head={d:.2} guesses={d} tok_s={d:.2} experts_per_token={d:.2} expert_reads_per_token={d:.2} read_mb_per_token={d:.2} gpu_ms_per_pass={d:.2} demand_ms_per_pass={d:.2} read_ms_per_pass={d:.2} wasted_per_token={d:.2}\n", .{
            fed,
            passes,
            per(@floatFromInt(fed), passes),
            t.count[0],
            t.count[1],
            stats.accepted,
            per(@floatFromInt(stats.accepted), t.count[1]),
            per(t.seconds[0] * 1e3, t.count[0]),
            per(t.seconds[1] * 1e3, t.count[1]),
            per(t.head_seconds * 1e3, t.guesses),
            t.guesses,
            stats.decode_tokens_per_second,
            per(@floatFromInt(after.unique -| t.before.unique), fed),
            per(@floatFromInt(after.misses -| t.before.misses), fed),
            per(@as(f64, @floatFromInt(after.bytes -| t.before.bytes)) / (1 << 20), fed),
            // the device's own time (the head's included), and the cache thread's time making a pass's experts
            // resident, of which waiting for flash
            per((after.gpu_s - t.before.gpu_s) * 1e3, passes),
            per(@as(f64, @floatFromInt(after.ns_demand -| t.before.ns_demand)) / 1e6, passes),
            per(@as(f64, @floatFromInt(after.ns_read -| t.before.ns_read)) / 1e6, passes),
            per(@floatFromInt(after.wasted -| t.before.wasted), fed),
        });
    }
};

/// TF_QWEN4_DECODE_LOG at close: the session's drafts by the head's probability tenth with how many landed (the
/// table `landing` of mtp_gate.zig is such a run's), how many guesses were not drafted, and the gate's pass times.
fn calibration(s: *const Session) void {
    const g = &s.gate;
    std.debug.print("QWEN4_MTP_CALIB min_p={d:.3} fixed={d} guesses={d} not_drafted={d} ms_one_row={d:.2} ms_two_row={d:.2} ms_head={d:.2}", .{ g.least(), @intFromBool(g.fixed != null), g.guesses, g.skipped, g.one.v * 1e3, g.two.v * 1e3, g.head.v * 1e3 });
    for (g.drafted, g.landed, 0..) |n, hit, i| std.debug.print(" p{d}={d}/{d}", .{ i, hit, n });
    std.debug.print("\n", .{});
}

/// TF_QWEN4_MTP_CHECK: the stream has just read `tokens` as one two-row forward (not kept yet). Drops both rows,
/// reads them again one a forward and compares each row's logits with the pair's, bit for bit. Leaves the first
/// row kept and the second one read but not kept, the one-row forwards' logits where the pair's were (`d.first`
/// and the slot's last) and both rows' streams in the tap.
fn checkPair(s: *Session, d: *Draft, a: std.mem.Allocator, tokens: [2]u32, n: *[3]u64, p: *F.Problem) !void {
    const len = s.e.c.vocab * 2;
    const first = try a.dupe(u8, d.first.contents()[0..len]);
    defer a.free(first);
    const second = try a.dupe(u8, s.slot.last.contents()[0..len]);
    defer a.free(second);
    try s.e.keep(s.slot, 0);
    s.e.streams_tap.?.rows = 0;
    try s.e.forward(&.{.{ .state = &s.slot.state, .tokens = tokens[0..1] }}, E.NoDraw{}, p);
    try s.e.keep(s.slot, 1);
    try s.b.drain();
    n[0] += 1;
    n[1] += @intFromBool(std.mem.eql(u8, first, s.slot.last.contents()[0..len]));
    @memcpy(d.first.contents()[0..len], s.slot.last.contents()[0..len]);
    try s.e.forward(&.{.{ .state = &s.slot.state, .tokens = tokens[1..2] }}, E.NoDraw{}, p);
    try s.b.drain();
    n[2] += @intFromBool(std.mem.eql(u8, second, s.slot.last.contents()[0..len]));
}

/// The residual streams of the rows the engine read since the tap's count was set to 0 (the backend is drained).
fn tapped(s: *Session) []const u16 {
    const t = s.e.streams_tap.?;
    const words: [*]const u16 = @ptrCast(@alignCast(t.buffer.contents()));
    return words[0 .. t.rows * t.row_bytes / 2];
}

fn prefill(s: *Session, ids: []const u32) !void {
    if (s.draft) |d| {
        s.e.streams_tap.?.rows = 0;
        return prefillPlain(s, ids, d);
    }
    const m = s.mtp orelse return prefillPlain(s, ids, null);
    s.e.streams_tap.?.rows = 0;
    try prefillPlain(s, ids, null);
    m.fed(tapped(s), ids);
}

/// The drafting head takes a prefill block's or window's rows as soon as the engine has read them, so the streams
/// tap holds a block's rows, not a prompt's.
const HeadRows = struct {
    s: *Session,
    d: *Draft,
    pub fn block(h: HeadRows, tokens: []const u32) !void {
        try h.s.b.drain();
        try h.d.took(tokens);
        h.s.e.streams_tap.?.rows = 0;
    }
};

fn prefillPlain(s: *Session, ids: []const u32, head: ?*Draft) !void {
    var p: F.Problem = .{};
    const log_stats = prefillStatsEnabled();
    const t_all = if (log_stats) PrefillSnap.capture(s.e, &s.commands) else PrefillSnap{};
    if (try if (head) |d| s.e.prefillLayerMajorEach(s.slot, ids, &p, HeadRows{ .s = s, .d = d }) else s.e.prefillLayerMajor(s.slot, ids, &p)) {
        if (log_stats) PrefillSnap.printDelta(t_all, PrefillSnap.capture(s.e, &s.commands), "QWEN4_PREFILL_TOTAL", 1, ids.len);
        return;
    }
    var at: usize = 0;
    var win: usize = 0;
    while (at < ids.len) : (win += 1) {
        const end = @min(ids.len, at + 16);
        const t0 = if (log_stats) PrefillSnap.capture(s.e, &s.commands) else PrefillSnap{};
        try s.e.forward(&.{.{ .state = &s.slot.state, .tokens = ids[at..end] }}, E.NoDraw{}, &p);
        try s.e.keep(s.slot, end - at);
        try s.b.drain();
        if (head) |d| try (HeadRows{ .s = s, .d = d }).block(ids[at..end]);
        if (log_stats) PrefillSnap.printDelta(t0, PrefillSnap.capture(s.e, &s.commands), "QWEN4_PREFILL_WIN", win, end - at);
        at = end;
    }
    if (log_stats) PrefillSnap.printDelta(t_all, PrefillSnap.capture(s.e, &s.commands), "QWEN4_PREFILL_TOTAL", win, ids.len);
}

const ImageInput = struct {
    rows_bf16: []const u16,
    grid_h: u32,
    grid_w: u32,
};

fn denseChatTurn(s: *Session, d: *SmallDense.MetalDense, role: []const u8, text: []const u8, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) !void {
    const a = s.a;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const pool = M.objc.Pool.push();
    defer pool.pop();
    try s.history.append(a, .{ .role = role, .content = try a.dupe(u8, text) });
    var committed = false;
    defer if (!committed) {
        const m = s.history.pop().?;
        a.free(m.content);
    };
    const rendered = try render(s, ta);
    var ids: std.ArrayList(u32) = .empty;
    const incremental = s.said.items.len > 0 and std.mem.startsWith(u8, rendered.s, s.said.items) and std.mem.endsWith(u8, s.said.items, "<|im_end|>");
    s.open = null;
    if (incremental) {
        try ids.appendSlice(ta, s.pending.items);
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, s.said.items.len));
    } else {
        d.reset();
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, 0));
    }
    if (d.pos + ids.items.len + max_new + 1 > d.max_ctx) return error.ContextFull;
    s.last_prompt.clearRetainingCapacity();
    try s.last_prompt.appendSlice(a, ids.items);
    s.last_ids.clearRetainingCapacity();
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    stats.prompt_tokens = @intCast(ids.items.len);

    const t1 = now();
    var at: usize = 0;
    var logits: []const u16 = &.{};
    while (at < ids.items.len) {
        const end = @min(ids.items.len, at + SmallDense.CHUNK);
        logits = d.forward(ids.items[at..end], end == ids.items.len) catch |err| {
            d.reset();
            return err;
        };
        at = end;
    }
    stats.prefill_seconds = now() - t1;
    if (stats.prefill_seconds > 0) stats.prefill_tokens_per_second = @as(f64, @floatFromInt(ids.items.len)) / stats.prefill_seconds;

    const vocab = d.cfg.vocab;
    const t2 = now();
    var bytes: std.ArrayList(u8) = .empty;
    var sent: usize = 0;
    var stopped_by_eos = false;
    var fed_decode: usize = 0;
    while (true) {
        const token = sample(s, logits[0..vocab], temperature);
        try s.last_ids.append(a, token);
        if (std.mem.indexOfScalar(u32, s.eos, token) != null or d.cfg.isEos(token)) {
            stopped_by_eos = true;
            break;
        }
        const raw = s.tok.tokenBytes(ta, token) catch null;
        if (raw) |r| try bytes.appendSlice(ta, r) else {
            const all = try s.tok.decode(ta, s.last_ids.items, false);
            bytes.clearRetainingCapacity();
            try bytes.appendSlice(ta, all);
        }
        stats.generated = @intCast(s.last_ids.items.len);
        const ready = completeUtf8(bytes.items);
        var stop = false;
        if (ready > sent) {
            if (piece) |f| stop = f(user, bytes.items[sent..ready].ptr, ready - sent) != 0;
            sent = ready;
        }
        if (stop or s.last_ids.items.len >= max_new) break;
        logits = d.forward(&.{token}, true) catch |err| {
            d.reset();
            return err;
        };
        fed_decode += 1;
    }
    stats.decode_seconds = now() - t2;
    if (fed_decode > 0 and stats.decode_seconds > 0) stats.decode_tokens_per_second = @as(f64, @floatFromInt(fed_decode)) / stats.decode_seconds;
    if (sent < bytes.items.len) if (piece) |f| {
        _ = f(user, bytes.items[sent..].ptr, bytes.items.len - sent);
    };
    const reply_ids = if (stopped_by_eos) s.last_ids.items[0 .. s.last_ids.items.len - 1] else s.last_ids.items;
    const content = try s.tok.decode(a, reply_ids, false);
    errdefer a.free(content);
    try s.history.append(a, .{ .role = "assistant", .content = content });
    committed = true;
    if (!stopped_by_eos and reply_ids.len > 0) try s.pending.append(a, reply_ids[reply_ids.len - 1]);
    try s.pending.append(a, s.im_end);
    try s.said.appendSlice(a, rendered.s);
    try s.said.appendSlice(a, content);
    try s.said.appendSlice(a, "<|im_end|>");
    stats.context_tokens = @intCast(d.pos + s.pending.items.len);
}

/// One turn on a message of `role` ("user", or "tool" for the result of the call the last reply asked for).
fn chatTurn(s: *Session, role: []const u8, text: []const u8, image: ?ImageInput, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) !void {
    if (s.mini != null) {
        if (image != null) return error.MiniCPM5VisionUnsupported;
        return Mini.chat(@This(), s, role, text, max_new, temperature, piece, user, stats);
    }
    if (s.dense) |d| {
        if (image != null) return error.UnsupportedMultimodal;
        return denseChatTurn(s, d, role, text, max_new, temperature, piece, user, stats);
    }
    const a = s.a;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const pool = M.objc.Pool.push();
    defer pool.pop();
    if (!s.e.healthy()) return error.Qwen4EngineFailed;
    try s.history.append(a, .{ .role = role, .content = try a.dupe(u8, text) });
    var committed = false;
    defer if (!committed) {
        const m = s.history.pop().?;
        a.free(m.content);
    };
    const rendered = try render(s, ta);
    // Only the new part when the kept conversation is an exact prefix ending on <|im_end|> (a special token, so the
    // tokenizer splits there and the suffix tokenizes as it would within the whole text); else start the stream over.
    var ids: std.ArrayList(u32) = .empty;
    var incremental = s.said.items.len > 0 and std.mem.startsWith(u8, rendered.s, s.said.items) and (s.open != null or std.mem.endsWith(u8, s.said.items, "<|im_end|>"));
    // A primed stream stops inside the user message, where no special token separates what was fed from the rest:
    // it is only kept when the two parts tokenize to what the whole does from the special token before them.
    if (incremental) if (s.open) |from| {
        const whole = try encodeFrom(s, ta, rendered, from);
        const fed = try encodeRange(s, ta, rendered, from, s.said.items.len);
        const rest = try encodeFrom(s, ta, rendered, s.said.items.len);
        incremental = whole.len == fed.len + rest.len and std.mem.eql(u32, whole[0..fed.len], fed) and std.mem.eql(u32, whole[fed.len..], rest);
    };
    s.open = null;
    if (image) |img| {
        if (img.grid_h == 0 or img.grid_w == 0 or (img.grid_h % 2) != 0 or (img.grid_w % 2) != 0) return error.ImageGrid;
        const mh: u32 = img.grid_h / 2;
        const mw: u32 = img.grid_w / 2;
        const n_vis: u32 = mh * mw;
        const hidden: usize = s.e.c.hidden;
        if (img.rows_bf16.len < @as(usize, n_vis) * hidden) return error.ImageGrid;

        // If a previous image was active, reset cleanly for the new image.
        if (s.vis_rows != null or rendered.spans.len == 0) {
            incremental = false;
        }
        const user_start: usize = if (rendered.spans.len > 0) rendered.spans[rendered.spans.len - 1][0] else rendered.s.len;
        if (incremental and s.said.items.len <= user_start) {
            try ids.appendSlice(ta, s.pending.items);
            try ids.appendSlice(ta, try encodeRange(s, ta, rendered, s.said.items.len, user_start));
        } else {
            try resetStream(s);
            try ids.appendSlice(ta, try encodeRange(s, ta, rendered, 0, user_start));
        }

        const vision_start_id: u32 = s.tok.specialTokenId("<|vision_start|>") orelse 248053;
        const vision_end_id: u32 = s.tok.specialTokenId("<|vision_end|>") orelse 248054;
        const image_pad_id: u32 = s.tok.specialTokenId("<|image_pad|>") orelse 248056;

        const image_at: u32 = @intCast(s.slot.state.pos + ids.items.len + 1);
        try ids.append(ta, vision_start_id);
        try ids.appendNTimes(ta, image_pad_id, n_vis);
        try ids.append(ta, vision_end_id);
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, user_start));

        const row_bytes = @as(usize, n_vis) * hidden * 2;
        const rows_buf = try s.device.buffer(row_bytes, M.ResourceOptions.shared);
        errdefer rows_buf.deinit();
        @memcpy(@as([*]u8, @ptrCast(rows_buf.contents()))[0..row_bytes], std.mem.sliceAsBytes(img.rows_bf16[0 .. @as(usize, n_vis) * hidden]));

        const frame_end: u32 = image_at + n_vis;
        const pos3 = try s.a.alloc(i32, @as(usize, frame_end) * 3);
        errdefer s.a.free(pos3);
        var cur: i64 = 0;
        for (0..image_at) |p_idx| {
            pos3[p_idx * 3 ..][0..3].* = .{ @intCast(cur), @intCast(cur), @intCast(cur) };
            cur += 1;
        }
        for (0..n_vis) |k| {
            const r_idx: i64 = @intCast(k / @as(usize, mw));
            const c_idx: i64 = @intCast(k % @as(usize, mw));
            pos3[(image_at + k) * 3 ..][0..3].* = .{ @intCast(cur), @intCast(cur + r_idx), @intCast(cur + c_idx) };
        }
        cur += @max(@as(i64, mh), @as(i64, mw));
        const delta: i32 = @intCast(cur - @as(i64, frame_end));

        s.vis_rows = rows_buf;
        s.vis_pos3 = pos3;
        s.vis_spans[0] = .{ .at = image_at, .n = n_vis, .row = 0 };
        s.slot.state.vision = .{
            .rows = rows_buf,
            .spans = &s.vis_spans,
            .pos3 = pos3,
            .frame_end = frame_end,
            .delta = delta,
        };
    } else if (incremental) {
        try ids.appendSlice(ta, s.pending.items);
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, s.said.items.len));
    } else {
        try resetStream(s);
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, 0));
    }
    if (s.slot.state.pos + ids.items.len + max_new + 1 > s.context) return error.ContextFull;
    s.last_prompt.clearRetainingCapacity();
    try s.last_prompt.appendSlice(a, ids.items);
    s.last_ids.clearRetainingCapacity();
    // From here the stream changes: a failure leaves it unusable, so the conversation starts over next turn.
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    stats.prompt_tokens = @intCast(ids.items.len);
    var mem = F.mem_report.Steps.start();
    const t1 = now();
    prefill(s, ids.items) catch |err| {
        resetStream(s) catch {};
        return err;
    };
    mem.mark("turn_prefill");
    const vocab = s.e.c.vocab;
    var logits: [*]const u16 = @ptrCast(@alignCast(s.slot.last.contents()));
    stats.prefill_seconds = now() - t1;
    if (stats.prefill_seconds > 0) stats.prefill_tokens_per_second = @as(f64, @floatFromInt(ids.items.len)) / stats.prefill_seconds;
    const t2 = now();
    var bytes: std.ArrayList(u8) = .empty; // the reply's bytes, of which `sent` went out
    var sent: usize = 0;
    var stopped_by_eos = false;
    var p: F.Problem = .{};
    var fed_decode: usize = 0;
    // TF_QWEN4_MTP: the tokens the last forward read (token + 1..depth drafted tokens) while unverified rows are
    // neither kept nor dropped.
    var draft_tokens: [F.mtp_gpu.max_depth + 1]u32 = @splat(0);
    var draft_len: usize = 0;
    var draft_idx: usize = 0;
    // Rows of that pass the stream has kept already (TF_QWEN4_MTP_CHECK reads the pair as two forwards, else 0).
    var pair_kept: usize = 0;
    // The head's probability for each drafted token in the active chain.
    var draft_ps: [F.mtp_gpu.max_depth]f32 = @splat(0);
    const chain_min_p = F.mtp_gpu.chainMinPFromEnv();
    const mtp_adapt = F.mtp_gpu.adaptFromEnv();
    if (s.draft != null) s.slot.state.bank() catch |err| {
        resetStream(s) catch {};
        return err;
    };
    var tally: DecodeTally = .{ .on = decodeLog() };
    if (tally.on) tally.before = PrefillSnap.capture(s.e, &s.commands);
    while (true) {
        // The first token of a reply: how far <tool_call> is from the best other token (TF_QWEN4_TOOL_MARGIN_LOG
        // prints it), and with a tool margin set, a call that lost by no more than the margin (or tied) opens the reply.
        var forced: ?u32 = null;
        if (s.last_ids.items.len == 0 and (s.tool_margin != null or std.c.getenv("TF_QWEN4_TOOL_MARGIN_LOG") != null)) if (s.tok.specialTokenId("<tool_call>")) |call| {
            var other: f32 = -std.math.inf(f32);
            for (logits[0..vocab], 0..) |h, i| if (i != call and bf16(h) > other) {
                other = bf16(h);
            };
            const margin = bf16(logits[call]) - other;
            if (s.tool_margin) |m| if (std.mem.eql(u8, role, "user") and margin >= -m and argmax(logits[0..vocab]) != call) {
                forced = call;
                stats.forced_call = 1;
            };
            if (std.c.getenv("TF_QWEN4_TOOL_MARGIN_LOG") != null) std.debug.print("QWEN4_TOOL_MARGIN top={d} call_logit={d:.3} best_other={d:.3} margin={d:.3} forced={d}\n", .{ argmax(logits[0..vocab]), bf16(logits[call]), other, margin, @intFromBool(forced != null) });
        };
        // Diagnostic: right after a finished call, how a second <tool_call> stands against ending the reply.
        if (s.last_ids.items.len > 0 and std.c.getenv("TF_QWEN4_TOOL_MARGIN_LOG") != null) if (s.tok.specialTokenId("</tool_call>")) |end_call| {
            const n = s.last_ids.items.len;
            if (s.last_ids.items[n - 1] == end_call or (n > 1 and s.last_ids.items[n - 2] == end_call)) if (s.tok.specialTokenId("<tool_call>")) |call| {
                const top = argmax(logits[0..vocab]);
                std.debug.print("QWEN4_TOOL_AFTER pos={d} top={d} top_logit={d:.3} call_logit={d:.3} end_logit={d:.3}\n", .{ @as(usize, if (s.last_ids.items[n - 1] == end_call) 1 else 2), top, bf16(logits[top]), bf16(logits[call]), bf16(logits[s.im_end]) });
            };
        };
        const token = forced orelse sample(s, logits[0..vocab], temperature);
        if (s.mtp) |m| m.settle(token);
        try s.last_ids.append(a, token);
        if (std.mem.indexOfScalar(u32, s.eos, token) != null) {
            stopped_by_eos = true;
            break;
        }
        const raw = s.tok.tokenBytes(ta, token) catch null;
        if (raw) |r| try bytes.appendSlice(ta, r) else {
            const all = try s.tok.decode(ta, s.last_ids.items, false);
            bytes.clearRetainingCapacity();
            try bytes.appendSlice(ta, all);
        }
        stats.generated = @intCast(s.last_ids.items.len);
        const ready = completeUtf8(bytes.items);
        var stop = false;
        if (ready > sent) {
            if (piece) |f| stop = f(user, bytes.items[sent..ready].ptr, ready - sent) != 0;
            sent = ready;
        }
        if (stop or s.last_ids.items.len >= max_new) break;
        if (s.draft) |d| {
            if (draft_len > 0) {
                if (draft_idx + 1 < draft_len and draft_tokens[draft_idx + 1] == token) {
                    draft_idx += 1;
                    s.gate.land(draft_ps[draft_idx - 1]);
                    stats.accepted += 1;
                    fed_decode += 1;
                    logits = if (draft_idx + 1 < draft_len)
                        @ptrCast(@alignCast(d.first.contents() + draft_idx * vocab * 2))
                    else
                        @ptrCast(@alignCast(s.slot.last.contents()));
                    continue;
                }
                const kept: usize = draft_idx + 1;
                draft_len = 0;
                draft_idx = 0;
                s.e.keep(s.slot, kept - pair_kept) catch |err| {
                    resetStream(s) catch {};
                    return err;
                };
                try d.took(draft_tokens[0..kept]);
            }
            // No draft behind the reply's last token: its extra rows could only be dropped.
            const t_head = now();
            const room_left = if (s.last_ids.items.len + 1 < max_new) max_new - 1 - s.last_ids.items.len else 0;
            var chain: [F.mtp_gpu.max_depth]F.mtp_gpu.Guess = undefined;
            var n_draft: usize = 0;
            var guessed_any = false;
            var head_steps: usize = 0;
            if (room_left > 0 and ((d.depth > 1 and !mtp_adapt) or s.gate.ask())) {
                if (d.depth > 1 and mtp_adapt) {
                    n_draft = d.guessChainGated(token, @min(d.depth, room_left), chain_min_p, &s.gate, &chain, &guessed_any, &head_steps) catch |err| {
                        resetStream(s) catch {};
                        return err;
                    };
                    if (n_draft > 0) {
                        if (s.e.weights.expert_cache) |ec| ec.second_chance = @intFromFloat(@round(s.gate.chance(chain[0].p) * 100));
                    }
                } else if (d.depth > 1) {
                    n_draft = d.guessChain(token, @min(d.depth, room_left), chain_min_p, &chain) catch |err| {
                        resetStream(s) catch {};
                        return err;
                    };
                    guessed_any = n_draft > 0;
                    head_steps = n_draft;
                } else if (d.guess(token) catch |err| {
                    resetStream(s) catch {};
                    return err;
                }) |g| {
                    guessed_any = true;
                    head_steps = 1;
                    if (s.e.weights.expert_cache) |ec| ec.second_chance = @intFromFloat(@round(s.gate.chance(g.p) * 100));
                    if (s.gate.draft(g.p)) {
                        chain[0] = g;
                        n_draft = 1;
                    }
                }
            }
            const t_pass = now();
            s.e.streams_tap.?.rows = 0;
            if (n_draft > 0) {
                draft_tokens[0] = token;
                for (0..n_draft) |k| {
                    draft_tokens[1 + k] = chain[k].token;
                    draft_ps[k] = chain[k].p;
                }
                const total_rows = 1 + n_draft;
                s.e.forward(&.{.{ .state = &s.slot.state, .tokens = draft_tokens[0..total_rows] }}, Draft.First{ .to = d.first, .len = vocab * 2 }, &p) catch |err| {
                    resetStream(s) catch {};
                    return err;
                };
                try s.b.drain();
                pair_kept = 0;
                if (n_draft == 1) if (s.draft_check) |*n| {
                    pair_kept = 1;
                    checkPair(s, d, ta, .{ token, chain[0].token }, n, &p) catch |err| {
                        resetStream(s) catch {};
                        return err;
                    };
                };
                logits = @ptrCast(@alignCast(d.first.contents()));
                draft_len = total_rows;
                draft_idx = 0;
                stats.drafted += @intCast(n_draft);
            } else {
                s.e.forward(&.{.{ .state = &s.slot.state, .tokens = &.{token} }}, E.NoDraw{}, &p) catch |err| {
                    resetStream(s) catch {};
                    return err;
                };
                s.e.keep(s.slot, 1) catch |err| {
                    resetStream(s) catch {};
                    return err;
                };
                try s.b.drain();
                try d.took(&.{token});
                logits = @ptrCast(@alignCast(s.slot.last.contents()));
            }
            const t_end = now();
            const head_step_s: ?f64 = if (guessed_any and head_steps > 0) (t_pass - t_head) / @as(f64, @floatFromInt(head_steps)) else null;
            s.gate.passedRows(n_draft, head_step_s, t_end - t_pass);
            if (tally.on) tally.pass(n_draft > 0, guessed_any, t_pass - t_head, t_end - t_pass);
            stats.passes += 1;
            fed_decode += 1;
            continue;
        }
        const t_pass = if (tally.on) now() else 0;
        if (s.mtp) |m| {
            // the head's guess for the token after `token`, from the streams of the row `token` was picked at
            m.draft(token);
            s.e.streams_tap.?.rows = 0;
        }
        s.e.forward(&.{.{ .state = &s.slot.state, .tokens = &.{token} }}, E.NoDraw{}, &p) catch |err| {
            resetStream(s) catch {};
            return err;
        };
        s.e.keep(s.slot, 1) catch |err| {
            resetStream(s) catch {};
            return err;
        };
        try s.b.drain();
        if (s.mtp) |m| m.fed(tapped(s), &.{token});
        if (tally.on) tally.pass(false, false, 0, now() - t_pass);
        fed_decode += 1;
    }
    if (s.draft) |d| {
        // A reply that ended mid-chain: keep the verified prefix and drop unverified drafted rows.
        if (draft_len > 0) {
            const kept: usize = draft_idx + 1;
            s.e.keep(s.slot, kept - pair_kept) catch |err| {
                resetStream(s) catch {};
                return err;
            };
            try d.took(draft_tokens[0..kept]);
        }
        s.slot.state.settle() catch |err| {
            resetStream(s) catch {};
            return err;
        };
        try s.b.drain();
    }
    stats.decode_seconds = now() - t2;
    if (fed_decode > 0 and stats.decode_seconds > 0) stats.decode_tokens_per_second = @as(f64, @floatFromInt(fed_decode)) / stats.decode_seconds;
    mem.mark("turn_decode");
    mem.total("footprint_after_turn");
    if (s.mtp) |m| m.report();
    if (tally.on) tally.print(s, fed_decode, stats);
    if (s.draft_check) |n| std.debug.print("\nQWEN4_MTP_CHECK pairs={d} first_row_identical={d} second_row_identical={d}\n", .{ n[0], n[1], n[2] });
    if (sent < bytes.items.len) if (piece) |f| {
        _ = f(user, bytes.items[sent..].ptr, bytes.items.len - sent);
    };
    // The reply as the next render will show it: its decoded text, closed by <|im_end|>.
    const reply_ids = if (stopped_by_eos) s.last_ids.items[0 .. s.last_ids.items.len - 1] else s.last_ids.items;
    const content = try s.tok.decode(a, reply_ids, false);
    errdefer a.free(content);
    try s.history.append(a, .{ .role = "assistant", .content = content });
    committed = true;
    if (!stopped_by_eos and reply_ids.len > 0) try s.pending.append(a, reply_ids[reply_ids.len - 1]);
    try s.pending.append(a, s.im_end);
    try s.said.appendSlice(a, rendered.s);
    try s.said.appendSlice(a, content);
    try s.said.appendSlice(a, "<|im_end|>");
    stats.context_tokens = @intCast(s.slot.state.pos + s.pending.items.len);
}

/// Prefills what is known of the conversation before the next user message is: the system message when the
/// conversation is new, the last reply's closing ids when it is under way, and the template's opening of the user
/// message. The next turn then prefills only that message and what follows it. Nothing to do when the template does
/// not render a stand-in message as expected.
fn primeStream(s: *Session, stats: *Stats) !void {
    if (s.mini != null) return;
    if (s.dense != null) return;
    if (s.open != null) return;
    const a = s.a;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const pool = M.objc.Pool.push();
    defer pool.pop();
    if (!s.e.healthy()) return error.Qwen4EngineFailed;
    const fresh = s.said.items.len == 0;
    if (fresh and s.history.items.len > 0) return;
    const stand_in = "x";
    try s.history.append(a, .{ .role = "user", .content = try a.dupe(u8, stand_in) });
    defer {
        const m = s.history.pop().?;
        a.free(m.content);
    }
    var starts: []usize = &.{};
    const rendered = try renderStarts(s, ta, &starts);
    if (starts.len == 0 or rendered.spans.len == 0) return;
    // The stand-in is the last request text in the render; the user message opens at the last special token before it.
    const content = rendered.spans[rendered.spans.len - 1];
    const begin = starts[starts.len - 1];
    if (content[0] < begin or !std.mem.eql(u8, rendered.s[content[0]..content[1]], stand_in)) return;
    const end = content[0];
    const mark = "<|im_start|>";
    const from = std.mem.lastIndexOf(u8, rendered.s[0..end], mark) orelse return;
    if (from < begin) return;
    var ids: std.ArrayList(u32) = .empty;
    if (fresh) {
        try ids.appendSlice(ta, try encodeRange(s, ta, rendered, 0, end));
    } else {
        if (!std.mem.startsWith(u8, rendered.s, s.said.items) or !std.mem.endsWith(u8, s.said.items, "<|im_end|>") or s.said.items.len > from) return;
        try ids.appendSlice(ta, s.pending.items);
        try ids.appendSlice(ta, try encodeRange(s, ta, rendered, s.said.items.len, end));
    }
    if (ids.items.len == 0) return;
    if (fresh) {
        if (s.prefix_snap != null and s.prefix_open == from and std.mem.eql(u8, s.prefix_said, rendered.s[0..end])) {
            try resetStream(s);
            const restored = blk: {
                s.prefix_snap.?.restore(&s.slot.state, s.prefix_snap.?.key) catch break :blk false;
                s.b.drain() catch break :blk false;
                break :blk true;
            };
            if (restored) {
                s.said.clearRetainingCapacity();
                s.pending.clearRetainingCapacity();
                try s.said.appendSlice(a, rendered.s[0..end]);
                s.open = from;
                stats.prompt_tokens = 0;
                stats.context_tokens = @intCast(s.slot.state.pos);
                return;
            }
            clearPrefixSnap(s);
        }
        try resetStream(s);
    }
    if (s.slot.state.pos + ids.items.len + 2 > s.context) return;
    s.last_prompt.clearRetainingCapacity();
    try s.last_prompt.appendSlice(a, ids.items);
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    stats.prompt_tokens = @intCast(ids.items.len);
    const t1 = now();
    prefill(s, ids.items) catch |err| {
        resetStream(s) catch {};
        return err;
    };
    stats.prefill_seconds = now() - t1;
    if (stats.prefill_seconds > 0) stats.prefill_tokens_per_second = @as(f64, @floatFromInt(ids.items.len)) / stats.prefill_seconds;
    try s.said.appendSlice(a, rendered.s[0..end]);
    s.open = from;
    stats.context_tokens = @intCast(s.slot.state.pos);
    if (fresh and s.prefix_budget > 0 and s.slot.state.pos > 0) {
        var key: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(s.said.items, &key, .{});
        clearPrefixSnap(s);
        if (Snap.open(s.a, &s.slot.state, key, s.prefix_budget)) |opened| {
            var snap = opened;
            const ok = blk: {
                snap.capture(&s.slot.state, key) catch break :blk false;
                s.b.drain() catch break :blk false;
                break :blk true;
            };
            if (ok) {
                if (s.a.dupe(u8, s.said.items)) |said_copy| {
                    s.prefix_said = said_copy;
                    s.prefix_open = from;
                    s.prefix_snap = snap;
                } else |_| {
                    dropSnap(&snap);
                }
            } else {
                dropSnap(&snap);
            }
        } else |_| {}
    }
}

/// Optional, after tf_qwen4_open, tf_qwen4_reset or a turn: prefills what the next turn starts with whatever the
/// user says (the system message TF_QWEN4_SYSTEM of a new conversation, the closing ids of the last reply, the
/// opening of the user message), so that turn prefills only the user's message. Returns 0 on success, also when
/// there was nothing to prefill (`stats.prompt_tokens` is then 0); the stream is the one an unprimed session feeds.
pub export fn tf_qwen4_prime(s: *Session, stats: *Stats) c_int {
    stats.* = .{};
    primeStream(s, stats) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}

/// Loads the model once (the caller sets TF_QWEN4_* first); null on failure with `stats.error_name` set.
pub export fn tf_qwen4_open(dir: [*:0]const u8, context: usize, stats: *Stats) ?*Session {
    stats.* = .{};
    return openSession(std.mem.span(dir), context, stats) catch |err| {
        setError(stats, err);
        return null;
    };
}

/// One chat turn: `text` is the user's UTF-8 message; the reply streams through `piece` (return nonzero to stop)
/// until <|im_end|>/EOS or `max_new` tokens. temperature <= 0 is greedy. Returns 0 on success.
pub export fn tf_qwen4_chat(s: *Session, text: [*]const u8, text_len: usize, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) c_int {
    stats.* = .{};
    chatTurn(s, "user", text[0..text_len], null, @max(max_new, 1), temperature, piece, user, stats) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}

/// One multimodal chat turn with precomputed Qwen4 ViT BF16 visual embeddings (`(grid_h/2)*(grid_w/2)*hidden` u16s).
pub export fn tf_qwen4_chat_image(
    s: *Session,
    text: [*]const u8,
    text_len: usize,
    image_rows_bf16: [*]const u16,
    grid_h: u32,
    grid_w: u32,
    max_new: usize,
    temperature: f32,
    piece: ?Piece,
    user: ?*anyopaque,
    stats: *Stats,
) c_int {
    stats.* = .{};
    if (s.mini != null) {
        setError(stats, error.MiniCPM5VisionUnsupported);
        return 1;
    }
    const n_vis: usize = (@as(usize, grid_h) / 2) * (@as(usize, grid_w) / 2);
    const img: ImageInput = .{
        .rows_bf16 = image_rows_bf16[0 .. n_vis * s.e.c.hidden],
        .grid_h = grid_h,
        .grid_w = grid_w,
    };
    chatTurn(s, "user", text[0..text_len], img, @max(max_new, 1), temperature, piece, user, stats) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}

/// The turn after a reply that held a <tool_call>: `text` is what the tool returned, and the reply to it streams as
/// in tf_qwen4_chat. Do not call tf_qwen4_prime between the call and its result: a primed stream has opened a user
/// message, so the result would start the stream over (correct, but it re-reads the conversation).
pub export fn tf_qwen4_tool_result(s: *Session, text: [*]const u8, text_len: usize, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) c_int {
    stats.* = .{};
    if (s.history.items.len == 0 or !std.mem.eql(u8, s.history.items[s.history.items.len - 1].role, "assistant")) {
        setError(stats, error.Qwen4NoToolCall);
        return 1;
    }
    chatTurn(s, "tool", text[0..text_len], null, @max(max_new, 1), temperature, piece, user, stats) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}

/// Forgets the conversation and reloads `TF_QWEN4_SYSTEM`; the model stays loaded.
pub export fn tf_qwen4_reset(s: *Session) c_int {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    resetConversation(s) catch return 1;
    resetStream(s) catch return 1;
    return 0;
}

pub export fn tf_qwen4_close(s: *Session) void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    clearVision(s);
    clearPrefixSnap(s);
    clearConversation(s);
    if (s.system.len > 0) s.a.free(s.system);
    s.system = &.{};
    s.history.deinit(s.a);
    s.said.deinit(s.a);
    s.pending.deinit(s.a);
    s.last_prompt.deinit(s.a);
    s.last_ids.deinit(s.a);
    if (s.mini) |*m| {
        m.deinit();
    } else if (s.dense) |d| {
        d.deinit();
    } else {
        s.e.release(s.slot) catch {};
        if (s.mtp) |m| {
            m.summary();
            m.close();
        }
        if (s.draft) |d| {
            if (decodeLog()) calibration(s);
            // nothing queued may still read the head's buffers
            s.b.drain() catch {};
            d.close();
        }
        s.e.close() catch {};
    }
    // Mini owns its Metal device/queue and returns before the Qwen command context is initialized.
    if (s.mini == null) {
        s.commands.deinit() catch {};
        s.queue.deinit();
        s.device.deinit();
    }
    s.compiled.deinit();
    s.tok.deinit();
    s.arena.deinit();
    s.a.destroy(s);
}

/// The flash read speed the expert cache sees, with no GPU work and no model load (expert_flash_bench.zig): prints
/// QWEN4_FLASH lines (a cold pass, the same bytes again, a shuffled pass). Returns 0 on success; on failure
/// `stats.error_name` holds the Zig error name.
pub export fn tf_qwen4_flash_bench(dir: [*:0]const u8, stats: *Stats) c_int {
    stats.* = .{};
    var threaded: std.Io.Threaded = .init_single_threaded;
    F.expert_flash_bench.run(split.allocator, threaded.io(), std.mem.span(dir)) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}

/// The 4-bit decode GEMV on this GPU, with no model load (gemv4_bench.zig): checks the lane-per-group kernels against
/// qwen4_mlx4_gemv_tg32 bit for bit, then prints a GEMV4 line per decode shape (lm_head, gdn, attention, mixer,
/// shared expert): the kernel's time, the same with constant weights, with only the reads, the 8-bit kernel and the
/// lane-per-group forms. Returns 0 on success; on failure `stats.error_name` holds the Zig error name.
pub export fn tf_qwen4_gemv_bench(stats: *Stats) c_int {
    stats.* = .{};
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = M.Device.init() catch |err| {
        setError(stats, err);
        return 1;
    };
    defer device.deinit();
    F.gemv4_bench.all(M, split.allocator, device, true) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "resetConversation refreshes TF_QWEN4_SYSTEM without leaking" {
    const a = std.testing.allocator;
    const prev = if (std.c.getenv("TF_QWEN4_SYSTEM")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (prev) |p| {
            _ = setenv("TF_QWEN4_SYSTEM", p.ptr, 1);
            a.free(p);
        } else {
            _ = unsetenv("TF_QWEN4_SYSTEM");
        }
    }

    var diag: template.Diag = .{};
    const tmpl = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n";
    var s: Session = .{
        .a = a,
        .threaded = .init_single_threaded,
        .device = undefined,
        .queue = undefined,
        .commands = undefined,
        .b = undefined,
        .e = undefined,
        .slot = undefined,
        .tok = undefined,
        .compiled = try template.compile(a, tmpl, &diag),
        .arena = .init(a),
        .specials = .{ .object = .empty },
        .eos = &.{},
        .im_end = 0,
        .context = 4096,
        .rng = 1,
    };
    defer {
        clearConversation(&s);
        s.history.deinit(a);
        s.said.deinit(a);
        s.pending.deinit(a);
        if (s.system.len > 0) a.free(s.system);
        s.compiled.deinit();
        s.arena.deinit();
    }

    // Open with phone-tools system prompt.
    try std.testing.expectEqual(@as(c_int, 0), setenv("TF_QWEN4_SYSTEM", "Phone tools: set_timer", 1));
    try refreshSystemFromEnv(&s);
    try s.history.append(a, .{ .role = "user", .content = try a.dupe(u8, "hi") });
    {
        var tmp = std.heap.ArenaAllocator.init(a);
        defer tmp.deinit();
        const r1 = try render(&s, tmp.allocator());
        try std.testing.expect(std.mem.indexOf(u8, r1.s, "Phone tools: set_timer") != null);
    }

    // Switch TF_QWEN4_SYSTEM to plain prompt and reset: old phone tools must be gone.
    try std.testing.expectEqual(@as(c_int, 0), setenv("TF_QWEN4_SYSTEM", "Plain API system prompt", 1));
    try resetConversation(&s);
    try s.history.append(a, .{ .role = "user", .content = try a.dupe(u8, "set a timer") });
    {
        var tmp = std.heap.ArenaAllocator.init(a);
        defer tmp.deinit();
        const r2 = try render(&s, tmp.allocator());
        try std.testing.expect(std.mem.indexOf(u8, r2.s, "Plain API system prompt") != null);
        try std.testing.expect(std.mem.indexOf(u8, r2.s, "set_timer") == null);
    }

    // Unset TF_QWEN4_SYSTEM and reset: system message must be omitted.
    try std.testing.expectEqual(@as(c_int, 0), unsetenv("TF_QWEN4_SYSTEM"));
    try resetConversation(&s);
    try s.history.append(a, .{ .role = "user", .content = try a.dupe(u8, "hello") });
    {
        var tmp = std.heap.ArenaAllocator.init(a);
        defer tmp.deinit();
        const r3 = try render(&s, tmp.allocator());
        try std.testing.expectEqual(@as(usize, 0), s.system.len);
        try std.testing.expect(std.mem.indexOf(u8, r3.s, "<|im_start|>system") == null);
    }

    // Restore phone-tools prompt and reset again.
    try std.testing.expectEqual(@as(c_int, 0), setenv("TF_QWEN4_SYSTEM", "Phone tools: set_timer", 1));
    try resetConversation(&s);
    try std.testing.expectEqualStrings("Phone tools: set_timer", s.system);
}

test "prefixBudgetFromEnv and clearPrefixSnap manage budget and prefix_said without leaking" {
    const a = std.testing.allocator;
    const prev = if (std.c.getenv("TF_QWEN4_PREFIX_CACHE_MB")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (prev) |p| {
            _ = setenv("TF_QWEN4_PREFIX_CACHE_MB", p.ptr, 1);
            a.free(p);
        } else {
            _ = unsetenv("TF_QWEN4_PREFIX_CACHE_MB");
        }
    }

    _ = unsetenv("TF_QWEN4_PREFIX_CACHE_MB");
    try std.testing.expectEqual(@as(u64, 0), prefixBudgetFromEnv());

    _ = setenv("TF_QWEN4_PREFIX_CACHE_MB", "invalid", 1);
    try std.testing.expectEqual(@as(u64, 0), prefixBudgetFromEnv());

    _ = setenv("TF_QWEN4_PREFIX_CACHE_MB", "256", 1);
    try std.testing.expectEqual(@as(u64, 256 * 1024 * 1024), prefixBudgetFromEnv());

    var s: Session = .{
        .a = a,
        .threaded = .init_single_threaded,
        .device = undefined,
        .queue = undefined,
        .commands = undefined,
        .b = undefined,
        .e = undefined,
        .slot = undefined,
        .tok = undefined,
        .compiled = undefined,
        .arena = .init(a),
        .specials = .{ .object = .empty },
        .eos = &.{},
        .im_end = 0,
        .context = 4096,
        .rng = 1,
    };
    defer s.arena.deinit();

    // Clearing when empty is a no-op.
    clearPrefixSnap(&s);
    try std.testing.expectEqual(@as(usize, 0), s.prefix_said.len);

    // Clearing when populated frees prefix_said and resets prefix_open.
    s.prefix_said = try a.dupe(u8, "<|im_start|>system\nhello<|im_end|>\n<|im_start|>user\n");
    s.prefix_open = 12;
    clearPrefixSnap(&s);
    try std.testing.expectEqual(@as(usize, 0), s.prefix_said.len);
    try std.testing.expectEqual(@as(usize, 0), s.prefix_open);
    try std.testing.expect(s.prefix_snap == null);
}

test "prefix snapshot save and restore preserves exact Metal state and frees cleanly" {
    const a = std.testing.allocator;
    const pool = M.objc.Pool.push();
    defer pool.pop();
    var device = M.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    var queue = try device.queue();
    defer queue.deinit();
    var commands = M.CommandSession.init(a, queue);
    defer commands.deinit() catch {};
    var b: B = .{ .device = device, .queue = queue, .commands = &commands };

    var p: F.Problem = .{};
    var c = try F.config.parse(a, @embedFile("src/families/qwen4/fixtures/tiny-dense.json"), &p);
    defer c.deinit();

    var cold = try F.state.State(B).open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer cold.close() catch unreachable;
    var restored = try F.state.State(B).open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer restored.close() catch unreachable;

    try cold.reset();
    try restored.reset();
    try b.drain();

    // Advance stream history to prefix_tokens.len, then fill active state and KV prefix with non-zero patterns.
    const prefix_tokens = [_]u32{ 11, 22, 27 };
    try cold.begin(prefix_tokens.len);
    for (cold.layout.layers[0..cold.layout.count], 0..) |layer, li| {
        if (layer.conv.bytes != 0 or layer.ple.bytes != 0) try cold.captured(li);
    }
    try cold.advanced(&prefix_tokens);
    try cold.keep(prefix_tokens.len);
    try b.drain();

    const cold_bytes = cold.buffer.contents()[0..cold.bytes];
    for (cold_bytes[cold.layout.kv_bytes..][0..cold.layout.state_bytes], 0..) |*byte, i| {
        byte.* = @truncate(i *% 31 +% 7);
    }
    for (cold.layout.layers[0..cold.layout.count], 0..) |layer, li| {
        if (layer.key.bytes == 0) continue;
        const kv_len = prefix_tokens.len * c.kv_heads * c.head_dim * 2;
        const idx_len = prefix_tokens.len * c.index_dim * 2;
        const pool_len = prefix_tokens.len / c.index_ratio * c.index_dim * 2;
        @memset(cold_bytes[layer.key.offset..][0..kv_len], @intCast(41 + li));
        @memset(cold_bytes[layer.value.offset..][0..kv_len], @intCast(53 + li));
        @memset(cold_bytes[layer.index.offset..][0..idx_len], @intCast(67 + li));
        @memset(cold_bytes[layer.pooled.offset..][0..pool_len], @intCast(79 + li));
    }
    try std.testing.expect(cold_bytes[cold.layout.kv_bytes] != 0);

    var key: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("<|im_start|>system\nhello<|im_end|>\n<|im_start|>user\n", &key, .{});
    const budget = try Snap.charge(&cold);
    var snap = try Snap.open(a, &cold, key, budget);
    try snap.capture(&cold, key);
    try b.drain();

    try snap.restore(&restored, key);
    try b.drain();

    try std.testing.expectEqual(cold.pos, restored.pos);
    try std.testing.expectEqualSlices(u32, cold.history(), restored.history());
    const rest_bytes = restored.buffer.contents()[0..restored.bytes];
    try std.testing.expectEqualSlices(
        u8,
        cold_bytes[cold.layout.kv_bytes..][0..cold.layout.state_bytes],
        rest_bytes[restored.layout.kv_bytes..][0..restored.layout.state_bytes],
    );
    for (cold.layout.layers[0..cold.layout.count], restored.layout.layers[0..restored.layout.count]) |cl, rl| {
        if (cl.key.bytes == 0) continue;
        const kv_len = prefix_tokens.len * c.kv_heads * c.head_dim * 2;
        const idx_len = prefix_tokens.len * c.index_dim * 2;
        const pool_len = prefix_tokens.len / c.index_ratio * c.index_dim * 2;
        try std.testing.expectEqualSlices(u8, cold_bytes[cl.key.offset..][0..kv_len], rest_bytes[rl.key.offset..][0..kv_len]);
        try std.testing.expectEqualSlices(u8, cold_bytes[cl.value.offset..][0..kv_len], rest_bytes[rl.value.offset..][0..kv_len]);
        try std.testing.expectEqualSlices(u8, cold_bytes[cl.index.offset..][0..idx_len], rest_bytes[rl.index.offset..][0..idx_len]);
        try std.testing.expectEqualSlices(u8, cold_bytes[cl.pooled.offset..][0..pool_len], rest_bytes[rl.pooled.offset..][0..pool_len]);
    }

    // Verify clearPrefixSnap releases a live Metal snapshot and metadata without leaking.
    var s: Session = .{
        .a = a,
        .threaded = .init_single_threaded,
        .device = device,
        .queue = queue,
        .commands = commands,
        .b = b,
        .e = undefined,
        .slot = undefined,
        .tok = undefined,
        .compiled = undefined,
        .arena = .init(a),
        .specials = .{ .object = .empty },
        .eos = &.{},
        .im_end = 0,
        .context = 32,
        .rng = 1,
        .prefix_snap = snap,
        .prefix_said = try a.dupe(u8, "<|im_start|>system\nhello<|im_end|>\n<|im_start|>user\n"),
        .prefix_open = 12,
    };
    defer s.arena.deinit();
    clearPrefixSnap(&s);
    try std.testing.expect(s.prefix_snap == null);
    try std.testing.expectEqual(@as(usize, 0), s.prefix_said.len);
    try std.testing.expectEqual(@as(usize, 0), s.prefix_open);
}
