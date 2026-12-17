//! MiniCPM5 MoE through the existing phone C ABI. Replays text history; no Qwen4 state or draft is borrowed.
const std = @import("std");
pub const engine = @import("engine.zig");

pub fn isConfig(v: std.json.Value) bool {
    if (v != .object) return false;
    const a = v.object.get("architectures") orelse return false;
    if (a != .array) return false;
    for (a.array.items) |x| if (x == .string and std.mem.eql(u8, x.string, "MiniCPM5MoEForCausalLM")) return true;
    return false;
}

pub fn matches(a: std.mem.Allocator, dir: []const u8) !bool {
    var io: std.Io.Threaded = .init_single_threaded;
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io.io(), path, a, .limited(1 << 20));
    defer a.free(bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer parsed.deinit();
    return isConfig(parsed.value);
}

fn now() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) * 1e-9;
}

pub fn open(comptime M: type, a: std.mem.Allocator, dir: []const u8, context: usize) !engine.Engine(M) {
    if (context == 0 or context > 4096) return error.MiniCPM5ContextUnsupported;
    // Keep routed experts bounded on phones. The standalone runner's unset value remains resident-all.
    const mb = if (std.c.getenv("TF_MINICPM5_CACHE_MB")) |v|
        try std.fmt.parseInt(usize, std.mem.span(v), 10)
    else
        2048;
    if (mb < 64 or mb > 4096) return error.MiniCPM5CacheUnsupported;
    const pool = M.objc.Pool.push();
    defer pool.pop();
    return engine.Engine(M).loadWithCache(a, dir, @intCast(context), 128, mb);
}

pub fn greedy(comptime M: type, dir: []const u8, prompt: []const u32, out: []u32, context: usize, stats: anytype) !void {
    if (prompt.len == 0 or prompt.len + out.len > context) return error.ContextFull;
    const t0 = now();
    var model = try open(M, std.heap.c_allocator, dir, context);
    defer model.deinit();
    stats.load_seconds = now() - t0;
    const t1 = now();
    var pos: usize = 0;
    var next: u32 = 0;
    while (pos < prompt.len) {
        const end = @min(prompt.len, pos + 128);
        next = try model.forward(prompt[pos..end], @intCast(pos));
        pos = end;
    }
    stats.prefill_seconds = now() - t1;
    stats.prompt_tokens = @intCast(prompt.len);
    const t2 = now();
    for (out, 0..) |*token, i| {
        token.* = next;
        if (i + 1 < out.len) {
            next = try model.forward(&.{next}, @intCast(pos));
            pos += 1;
        }
    }
    stats.generated = @intCast(out.len);
    stats.context_tokens = @intCast(pos);
    stats.decode_seconds = now() - t2;
    if (out.len > 1 and stats.decode_seconds > 0)
        stats.decode_tokens_per_second = @as(f64, @floatFromInt(out.len - 1)) / stats.decode_seconds;
}

pub fn chat(comptime App: type, s: anytype, role: []const u8, text: []const u8, max_new: usize, temperature: f32, piece: anytype, user: ?*anyopaque, stats: anytype) !void {
    const a = s.a;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const content = try a.dupe(u8, text);
    s.history.append(a, .{ .role = role, .content = content }) catch |err| {
        a.free(content);
        return err;
    };
    var committed = false;
    defer if (!committed) {
        const m = s.history.pop().?;
        a.free(m.content);
    };
    const rendered = try App.render(s, ta);
    const ids = try App.encodeFrom(s, ta, rendered, 0);
    if (ids.len == 0 or max_new > s.context or ids.len > s.context - max_new) return error.ContextFull;
    s.last_prompt.clearRetainingCapacity();
    try s.last_prompt.appendSlice(a, ids);
    s.last_ids.clearRetainingCapacity();
    const d = &s.mini.?;
    var common: usize = 0;
    const max_common = @min(d.cached_ids.items.len, ids.len - 1);
    while (common < max_common and d.cached_ids.items[common] == ids[common]) : (common += 1) {}
    d.cached_ids.shrinkRetainingCapacity(common);
    var pos: usize = common;
    var next: u32 = 0;
    const t1 = now();
    while (pos < ids.len) {
        const end = @min(ids.len, pos + 128);
        next = try d.forward(ids[pos..end], @intCast(pos));
        try d.cached_ids.appendSlice(d.a, ids[pos..end]);
        pos = end;
    }
    stats.prompt_tokens = @intCast(ids.len - common);
    stats.prefill_seconds = now() - t1;
    if (stats.prefill_seconds > 0) stats.prefill_tokens_per_second = @as(f64, @floatFromInt(ids.len - common)) / stats.prefill_seconds;
    var sent: usize = 0;
    var reply: []const u8 = "";
    const t2 = now();
    for (0..max_new) |i| {
        next = App.sample(s, d.logits(), temperature);
        if (std.mem.indexOfScalar(u32, s.eos, next) != null) break;
        try s.last_ids.append(a, next);
        reply = try s.tok.decode(ta, s.last_ids.items, false);
        const ready = utf8Prefix(reply);
        if (ready > sent) {
            if (piece) |f| if (f(user, reply[sent..ready].ptr, ready - sent) != 0) {
                sent = ready;
                break;
            };
            sent = ready;
        }
        if (i + 1 < max_new) {
            _ = try d.forward(&.{next}, @intCast(pos));
            try d.cached_ids.append(d.a, next);
            pos += 1;
        }
    }
    stats.generated = @intCast(s.last_ids.items.len);
    stats.context_tokens = @intCast(pos);
    stats.decode_seconds = now() - t2;
    if (stats.generated > 1 and stats.decode_seconds > 0)
        stats.decode_tokens_per_second = @as(f64, @floatFromInt(stats.generated - 1)) / stats.decode_seconds;
    const answer = try a.dupe(u8, reply[0..sent]);
    s.history.append(a, .{ .role = "assistant", .content = answer }) catch |err| {
        a.free(answer);
        return err;
    };
    committed = true;
}

fn utf8Prefix(bytes: []const u8) usize {
    var i: usize = 0;
    while (i < bytes.len) {
        const n = std.unicode.utf8ByteSequenceLength(bytes[i]) catch return i;
        if (i + n > bytes.len) return i;
        _ = std.unicode.utf8Decode(bytes[i..][0..n]) catch return i;
        i += n;
    }
    return i;
}

test "MoE dispatch does not take the dense MiniCPM or Qwen checkpoints" {
    const a = std.testing.allocator;
    for ([_]struct { name: []const u8, yes: bool }{
        .{ .name = "MiniCPM5MoEForCausalLM", .yes = true },
        .{ .name = "LlamaForCausalLM", .yes = false },
        .{ .name = "Qwen4MoeForCausalLM", .yes = false },
    }) |case| {
        const bytes = try std.fmt.allocPrint(a, "{{\"architectures\":[\"{s}\"]}}", .{case.name});
        defer a.free(bytes);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(case.yes, isConfig(parsed.value));
    }
    try std.testing.expect(!isConfig(.null));
}

test "stream callbacks wait for a complete UTF8 scalar" {
    try std.testing.expectEqual(@as(usize, 1), utf8Prefix("a\xf0\x9f"));
    try std.testing.expectEqual(@as(usize, 5), utf8Prefix("a😀"));
    try std.testing.expectEqual(@as(usize, 0), utf8Prefix("\xff"));
}
