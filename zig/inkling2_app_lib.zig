//! Minimal iOS/macOS C-ABI host library for Inkling 2 Mini on Metal (greedy check + streaming chat session).
const std = @import("std");
const ink = @import("tensorfold").inkling2_exl3_host;
const tokenizer = @import("tokenizer");
const template = @import("template");

pub const Stats = extern struct {
    load_seconds: f64 = 0,
    prefill_seconds: f64 = 0,
    decode_seconds: f64 = 0,
    prefill_tokens_per_second: f64 = 0,
    decode_tokens_per_second: f64 = 0,
    prompt_tokens: usize = 0,
    generated: usize = 0,
    context_tokens: usize = 0,
    resident_bytes: usize = 0,
    error_name: [64]u8 = @splat(0),
};

pub const Piece = *const fn (user: ?*anyopaque, bytes: [*]const u8, len: usize) callconv(.c) c_int;

const Message = struct { role: []const u8, content: []u8 };

pub const Session = struct {
    gpa: std.mem.Allocator,
    threaded: std.Io.Threaded,
    model: *ink.model.Model,
    scratch: ink.state.Scratch,
    cache: ink.state.Cache,
    tok: tokenizer.Tokenizer,
    compiled: template.Compiled,
    arena: std.heap.ArenaAllocator,
    specials: std.json.Value,
    eos: []const u32,
    end_message_id: ?u32,
    context: usize,
    history: std.ArrayList(Message) = .empty,
    seen_ids: std.ArrayList(u32) = .empty,
};

fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

fn setErr(stats: *Stats, name: []const u8) void {
    const n = @min(name.len, stats.error_name.len - 1);
    stats.error_name = @splat(0);
    @memcpy(stats.error_name[0..n], name[0..n]);
    stats.error_name[n] = 0;
}

fn argmax(logits: []const f32) u32 {
    var best: usize = 0;
    var best_v: f32 = logits[0];
    for (logits[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best = i;
        }
    }
    return @intCast(best);
}

fn readJsonValue(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) std.json.Value {
    const path = std.fs.path.join(a, &.{ dir, name }) catch return .null;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return .null;
    return std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch .null;
}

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

fn isStop(s: *const Session, id: u32) bool {
    if (s.end_message_id) |em| if (id == em) return true;
    for (s.eos) |e| if (id == e) return true;
    return id == s.model.config.eos;
}

fn renderPrompt(s: *Session, a: std.mem.Allocator) ![]u8 {
    var msgs = try a.alloc(std.json.Value, s.history.items.len);
    for (s.history.items, 0..) |m, i| {
        var obj: std.json.ObjectMap = .empty;
        try obj.put(a, "role", .{ .string = m.role });
        try obj.put(a, "content", .{ .string = m.content });
        msgs[i] = .{ .object = obj };
    }
    var ctx_map: std.json.ObjectMap = .empty;
    if (s.specials == .object) {
        var it = s.specials.object.iterator();
        while (it.next()) |e| try ctx_map.put(a, e.key_ptr.*, e.value_ptr.*);
    }
    try ctx_map.put(a, "reasoning_effort", .{ .string = "none" });
    var diag: template.Diag = .{};
    const base = try template.render(a, &s.compiled, .{ .array = std.json.Array.fromOwnedSlice(a, msgs) }, .null, .{ .object = ctx_map }, true, &diag);
    return std.mem.concat(a, u8, &.{ base, "<|message_model|><|content_text|>" });
}

fn tapsRowsFromEnv(scratch_rows: usize) usize {
    if (std.c.getenv("TF_INKLING2_COMPACT_TAPS")) |v| {
        if (std.mem.eql(u8, std.mem.span(v), "1")) return scratch_rows;
    }
    return ink.state.max_rows;
}

fn ringRowsFromEnv(scratch_rows: usize) usize {
    if (std.c.getenv("TF_INKLING2_COMPACT_RING")) |v| {
        if (std.mem.eql(u8, std.mem.span(v), "1")) return scratch_rows;
    }
    return ink.state.max_rows;
}

fn compactScratchFromEnv() bool {
    if (std.c.getenv("TF_INKLING2_COMPACT_SCRATCH")) |v| {
        if (std.mem.eql(u8, std.mem.span(v), "1")) return true;
    }
    return false;
}

fn openSessionImpl(dir: []const u8, context: usize, stats: *Stats) !*Session {
    const gpa = std.heap.c_allocator;
    const s = try gpa.create(Session);
    errdefer gpa.destroy(s);
    s.* = .{
        .gpa = gpa,
        .threaded = .init(gpa, .{}),
        .model = undefined,
        .scratch = undefined,
        .cache = undefined,
        .tok = undefined,
        .compiled = undefined,
        .arena = .init(gpa),
        .specials = .null,
        .eos = &.{},
        .end_message_id = null,
        .context = context,
    };
    errdefer {
        s.arena.deinit();
        s.threaded.deinit();
    }
    const io = s.threaded.io();
    const ja = s.arena.allocator();
    const t0 = nowNs();

    s.tok = try tokenizer.loadTokenizer(io, gpa, dir);
    errdefer s.tok.deinit();
    const tmpl_path = try std.fs.path.join(ja, &.{ dir, "chat_template.jinja" });
    const tmpl_src = try std.Io.Dir.cwd().readFileAlloc(io, tmpl_path, ja, .limited(16 << 20));
    var diag: template.Diag = .{};
    s.compiled = try template.compile(gpa, tmpl_src, &diag);
    errdefer s.compiled.deinit();

    const tcfg = readJsonValue(ja, io, dir, "tokenizer_config.json");
    var globals: std.json.ObjectMap = .empty;
    if (tcfg == .object) {
        var it = tcfg.object.iterator();
        while (it.next()) |e| {
            if (!std.mem.endsWith(u8, e.key_ptr.*, "_token")) continue;
            switch (e.value_ptr.*) {
                .string => try globals.put(ja, e.key_ptr.*, e.value_ptr.*),
                .object => |o| if (o.get("content")) |c| if (c == .string) try globals.put(ja, e.key_ptr.*, c),
                else => {},
            }
        }
    }
    s.specials = .{ .object = globals };

    const vocab_n = s.tok.id_to_token.tokens.items.len;
    const mcfg = readJsonValue(ja, io, dir, "config.json");
    const gcfg = readJsonValue(ja, io, dir, "generation_config.json");
    const bound = try tokenizer.eos.vocabulary(mcfg, vocab_n);
    var eos_list: std.ArrayList(u32) = .empty;
    try eos_list.appendSlice(ja, try tokenizer.eos.resolve(ja, mcfg, gcfg, bound));
    s.end_message_id = s.tok.specialTokenId("<|end_message|>");
    if (s.end_message_id) |em| try tokenizer.eos.appendId(ja, &eos_list, em, bound);
    s.eos = eos_list.items;

    s.model = try ink.model.Model.loadWith(gpa, io, dir, .{ .auto_fast = true });
    errdefer s.model.deinit();
    s.scratch = try ink.state.Scratch.init(s.model.device, s.model.prompt_rows);
    errdefer s.scratch.deinit();
    s.cache = try ink.state.Cache.initForRing(s.model.device, context, &s.model.weight_plan, s.model.slidingRing());
    errdefer s.cache.deinit();

    const t1 = nowNs();
    stats.load_seconds = @as(f64, @floatFromInt(t1 - t0)) / 1e9;
    stats.resident_bytes = s.model.residentBytes();
    return s;
}

fn resetCache(s: *Session) !void {
    const fresh = try ink.state.Cache.initForRing(s.model.device, s.context, &s.model.weight_plan, s.model.slidingRing());
    s.cache.deinit();
    s.cache = fresh;
    s.seen_ids.clearRetainingCapacity();
}

fn chatTurnImpl(s: *Session, text: []const u8, max_new: usize, piece: ?Piece, user: ?*anyopaque, stats: *Stats) !void {
    const user_copy = try s.gpa.dupe(u8, text);
    try s.history.append(s.gpa, .{ .role = "user", .content = user_copy });
    errdefer if (s.history.pop()) |m| s.gpa.free(m.content);

    var tmp_arena = std.heap.ArenaAllocator.init(s.gpa);
    defer tmp_arena.deinit();
    const ta = tmp_arena.allocator();

    const rendered = try renderPrompt(s, ta);
    const full_ids = try s.tok.encode(ta, rendered);

    // Compute longest common prefix with cached KV state; reset if diverged.
    var prefix: usize = 0;
    while (prefix < s.seen_ids.items.len and prefix < full_ids.len and s.seen_ids.items[prefix] == full_ids[prefix]) : (prefix += 1) {}
    if (prefix != s.seen_ids.items.len or prefix == full_ids.len) {
        try resetCache(s);
        prefix = 0;
    }
    const feed = full_ids[prefix..];
    if (s.cache.len + feed.len >= s.cache.capacity) return error.ContextFull;

    const tp0 = nowNs();
    var at: usize = 0;
    while (at < feed.len) {
        const take = @min(feed.len - at, s.model.prompt_rows);
        const is_last = (at + take == feed.len);
        ink.forward.run(s.model, &s.scratch, &s.cache, feed[at..][0..take], .{ .need_logits = is_last, .logits_mode = .argmax }) catch |err| {
            resetCache(s) catch {};
            return err;
        };
        s.cache.len += take;
        at += take;
    }
    const tp1 = nowNs();
    s.seen_ids.appendSlice(s.gpa, feed) catch |err| {
        resetCache(s) catch {};
        return err;
    };

    stats.prompt_tokens = feed.len;
    stats.prefill_seconds = @as(f64, @floatFromInt(tp1 - tp0)) / 1e9;
    stats.prefill_tokens_per_second = if (stats.prefill_seconds > 0) @as(f64, @floatFromInt(feed.len)) / stats.prefill_seconds else 0;

    var reply_buf: std.ArrayList(u8) = .empty;
    defer reply_buf.deinit(s.gpa);
    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(ta);
    var sent: usize = 0;

    var next_tok = s.scratch.argmax_ids.slice(u32, 1)[0];
    const cache_before = if (s.model.exl3) |*xs| if (xs.cache) |c| c.stats else null else null;

    const td0 = nowNs();
    var generated: usize = 0;
    var decode_steps: usize = 0;
    while (generated < max_new) : (generated += 1) {
        if (isStop(s, next_tok)) break;
        try gen_ids.append(ta, next_tok);
        const raw = s.tok.tokenBytes(ta, next_tok) catch null;
        if (raw) |r| {
            try reply_buf.appendSlice(s.gpa, r);
        } else {
            const all = try s.tok.decode(ta, gen_ids.items, false);
            reply_buf.clearRetainingCapacity();
            try reply_buf.appendSlice(s.gpa, all);
        }
        const ready = completeUtf8(reply_buf.items);
        var user_stop = false;
        if (ready > sent) {
            if (piece) |cb| user_stop = cb(user, reply_buf.items[sent..ready].ptr, ready - sent) != 0;
            sent = ready;
        }
        if (user_stop or generated + 1 >= max_new or s.cache.len >= s.cache.capacity) {
            generated += 1;
            break;
        }
        ink.forward.run(s.model, &s.scratch, &s.cache, &.{next_tok}, .{ .need_logits = true, .logits_mode = .argmax }) catch |err| {
            resetCache(s) catch {};
            return err;
        };
        decode_steps += 1;
        s.cache.len += 1;
        s.seen_ids.append(s.gpa, next_tok) catch |err| {
            resetCache(s) catch {};
            return err;
        };
        next_tok = s.scratch.argmax_ids.slice(u32, 1)[0];
    }
    const td1 = nowNs();
    if (cache_before) |b| if (s.model.exl3) |*xs| if (xs.cache) |c| if (decode_steps > 0) {
        const a_st = c.stats;
        const steps_f: f64 = @floatFromInt(decode_steps);
        const total_ms = (@as(f64, @floatFromInt(td1 - td0)) / 1e6) / steps_f;
        const read_ms = (@as(f64, @floatFromInt(a_st.read_ns - b.read_ns)) / 1e6) / steps_f;
        const read_mib = (@as(f64, @floatFromInt(a_st.read_bytes - b.read_bytes)) / (1024.0 * 1024.0)) / steps_f;
        const gbs = if (a_st.read_ns > b.read_ns) @as(f64, @floatFromInt(a_st.read_bytes - b.read_bytes)) / @as(f64, @floatFromInt(a_st.read_ns - b.read_ns)) else 0.0;
        const h = a_st.hits - b.hits;
        const m_cnt = a_st.misses - b.misses;
        const hit_pct = if (h + m_cnt > 0) 100.0 * @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(h + m_cnt)) else 0.0;
        std.log.info("TFI2-EXL3 profile: decode {d:.1} ms/tok ({d} steps) = flash {d:.1} ms/tok ({d:.1} MiB/tok, {d:.2} GB/s) + gpu_host {d:.1} ms/tok | hit={d:.1}% ({d}/{d})", .{
            total_ms, decode_steps, read_ms, read_mib, gbs, @max(0.0, total_ms - read_ms), hit_pct, h, h + m_cnt,
        });
    };

    const assistant_copy = try s.gpa.dupe(u8, reply_buf.items);
    try s.history.append(s.gpa, .{ .role = "assistant", .content = assistant_copy });

    stats.generated = generated;
    stats.decode_seconds = @as(f64, @floatFromInt(td1 - td0)) / 1e9;
    stats.decode_tokens_per_second = if (stats.decode_seconds > 0 and generated > 1)
        @as(f64, @floatFromInt(generated - 1)) / stats.decode_seconds
    else
        0;
    stats.context_tokens = s.cache.len;
    stats.resident_bytes = s.model.residentBytes();
}

fn greedyImpl(dir: []const u8, prompt: []const u32, out: []u32, max_context: usize, stats: *Stats) !void {
    const gpa = std.heap.c_allocator;
    var threaded: std.Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const t0 = nowNs();
    const m = try ink.model.Model.loadWith(gpa, io, dir, .{ .auto_fast = true });
    defer m.deinit();
    const t1 = nowNs();
    stats.load_seconds = @as(f64, @floatFromInt(t1 - t0)) / 1e9;
    stats.resident_bytes = m.residentBytes();

    const scratch_rows: usize = m.prompt_rows;
    var scratch = try ink.state.Scratch.init(m.device, scratch_rows);
    defer scratch.deinit();
    var cache = try ink.state.Cache.initForRing(m.device, max_context, &m.weight_plan, m.slidingRing());
    defer cache.deinit();

    const tp0 = nowNs();
    var at: usize = 0;
    while (at < prompt.len) {
        const take = @min(prompt.len - at, scratch_rows);
        const is_last = (at + take == prompt.len);
        try ink.forward.run(m, &scratch, &cache, prompt[at..][0..take], .{ .need_logits = is_last, .logits_mode = .argmax });
        cache.len += take;
        at += take;
    }
    const tp1 = nowNs();
    stats.prompt_tokens = prompt.len;
    stats.prefill_seconds = @as(f64, @floatFromInt(tp1 - tp0)) / 1e9;
    stats.prefill_tokens_per_second = if (stats.prefill_seconds > 0) @as(f64, @floatFromInt(prompt.len)) / stats.prefill_seconds else 0;

    if (out.len == 0) {
        stats.context_tokens = cache.len;
        return;
    }

    var next_tok = scratch.argmax_ids.slice(u32, 1)[0];
    out[0] = next_tok;
    stats.generated = 1;

    const cache_before = if (m.exl3) |*xs| if (xs.cache) |c| c.stats else null else null;
    const td0 = nowNs();
    var step: usize = 1;
    while (step < out.len) : (step += 1) {
        if (next_tok == m.config.eos) break;
        if (cache.len >= cache.capacity) break;
        try ink.forward.run(m, &scratch, &cache, &.{next_tok}, .{ .need_logits = true, .logits_mode = .argmax });
        cache.len += 1;
        next_tok = scratch.argmax_ids.slice(u32, 1)[0];
        out[step] = next_tok;
        stats.generated = step + 1;
    }
    const td1 = nowNs();
    if (cache_before) |b| if (m.exl3) |*xs| if (xs.cache) |c| if (stats.generated > 1) {
        const a_st = c.stats;
        const steps_f: f64 = @floatFromInt(stats.generated - 1);
        const total_ms = (@as(f64, @floatFromInt(td1 - td0)) / 1e6) / steps_f;
        const read_ms = (@as(f64, @floatFromInt(a_st.read_ns - b.read_ns)) / 1e6) / steps_f;
        const read_mib = (@as(f64, @floatFromInt(a_st.read_bytes - b.read_bytes)) / (1024.0 * 1024.0)) / steps_f;
        const gbs = if (a_st.read_ns > b.read_ns) @as(f64, @floatFromInt(a_st.read_bytes - b.read_bytes)) / @as(f64, @floatFromInt(a_st.read_ns - b.read_ns)) else 0.0;
        const h = a_st.hits - b.hits;
        const m_cnt = a_st.misses - b.misses;
        const hit_pct = if (h + m_cnt > 0) 100.0 * @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(h + m_cnt)) else 0.0;
        std.log.info("TFI2-EXL3 profile: decode {d:.1} ms/tok ({d} steps) = flash {d:.1} ms/tok ({d:.1} MiB/tok, {d:.2} GB/s) + gpu_host {d:.1} ms/tok | hit={d:.1}% ({d}/{d})", .{
            total_ms, stats.generated - 1, read_ms, read_mib, gbs, @max(0.0, total_ms - read_ms), hit_pct, h, h + m_cnt,
        });
    };
    stats.decode_seconds = @as(f64, @floatFromInt(td1 - td0)) / 1e9;
    stats.decode_tokens_per_second = if (stats.decode_seconds > 0 and stats.generated > 1)
        @as(f64, @floatFromInt(stats.generated - 1)) / stats.decode_seconds
    else
        0;
    stats.context_tokens = cache.len;
}

pub export fn tf_inkling2_greedy(
    model_dir: [*:0]const u8,
    prompt_ids: [*]const u32,
    prompt_len: usize,
    out_ids: [*]u32,
    max_new: usize,
    max_context: usize,
    stats_out: *Stats,
) callconv(.c) c_int {
    stats_out.* = .{};
    if (prompt_len == 0) {
        setErr(stats_out, "EmptyPrompt");
        return -1;
    }
    greedyImpl(std.mem.span(model_dir), prompt_ids[0..prompt_len], out_ids[0..max_new], max_context, stats_out) catch |err| {
        setErr(stats_out, @errorName(err));
        return -1;
    };
    return 0;
}

pub export fn tf_inkling2_open(model_dir: [*:0]const u8, context: usize, stats_out: *Stats) callconv(.c) ?*Session {
    stats_out.* = .{};
    return openSessionImpl(std.mem.span(model_dir), context, stats_out) catch |err| {
        setErr(stats_out, @errorName(err));
        return null;
    };
}

pub export fn tf_inkling2_chat(
    session: *Session,
    text: [*]const u8,
    text_len: usize,
    max_new: usize,
    temperature: f32,
    piece: ?Piece,
    user: ?*anyopaque,
    stats_out: *Stats,
) callconv(.c) c_int {
    _ = temperature;
    stats_out.* = .{};
    chatTurnImpl(session, text[0..text_len], max_new, piece, user, stats_out) catch |err| {
        setErr(stats_out, @errorName(err));
        return -1;
    };
    return 0;
}

pub export fn tf_inkling2_reset(session: *Session) callconv(.c) c_int {
    for (session.history.items) |m| session.gpa.free(m.content);
    session.history.clearRetainingCapacity();
    resetCache(session) catch return -1;
    return 0;
}

pub export fn tf_inkling2_close(session: *Session) callconv(.c) void {
    for (session.history.items) |m| session.gpa.free(m.content);
    session.history.deinit(session.gpa);
    session.seen_ids.deinit(session.gpa);
    session.cache.deinit();
    session.scratch.deinit();
    session.model.deinit();
    session.compiled.deinit();
    session.tok.deinit();
    session.arena.deinit();
    session.threaded.deinit();
    session.gpa.destroy(session);
}
