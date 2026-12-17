//! Chat session bridge for MiniCPM5-15B-A2.5B-NVFP4 on Android Vulkan (vk_android_chat.zig).
const std = @import("std");
const tok = @import("tokenizer");
const mc = @import("vk_minicpm5.zig");

pub const Callback = *const fn (?*anyopaque, [*]const u8, usize) callconv(.c) void;
pub const Span = @import("template").Span;

pub var cached: ?*mc.MiniCpm5Vk = null;

pub fn isMiniCpm5Model(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    return mc.isMiniCpm5Model(a, io, dir);
}

pub fn drop() void {
    if (cached) |e| {
        e.deinit();
        cached = null;
    }
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn maxCtxFromEnv() u32 {
    if (std.c.getenv("TF_VK_MAX_CTX")) |v| {
        const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 2048;
        return @max(@as(u32, 256), @min(@as(u32, 4096), parsed));
    }
    return 2048;
}

pub fn engineFor(a: std.mem.Allocator, io: std.Io, model: []const u8, max_ctx: u32, stopped: ?*std.atomic.Value(bool)) !*mc.MiniCpm5Vk {
    if (cached) |e| {
        if (std.mem.eql(u8, e.model_dir, model) and e.max_ctx == max_ctx) return e;
        drop();
    }
    const e = try mc.MiniCpm5Vk.open(a, io, model, max_ctx, null, stopped);
    cached = e;
    return e;
}

pub fn run(
    a: std.mem.Allocator,
    io: std.Io,
    model: []const u8,
    prompt: []const u8,
    spans: []const Span,
    callback: Callback,
    ctx: ?*anyopaque,
    stopped: *std.atomic.Value(bool),
) !void {
    var tokenizer = try tok.loadTokenizer(io, a, model);
    defer tokenizer.deinit();
    const ids = if (spans.len == 0) try tokenizer.encode(a, prompt) else try tokenizer.encodeMasked(a, prompt, spans);
    defer a.free(ids);

    const max_ctx = maxCtxFromEnv();
    const prompt_cap: usize = @as(usize, max_ctx) -| 256;
    if (ids.len == 0 or ids.len > prompt_cap) return error.PromptTooLong;
    const max_tokens_req: usize = if (std.c.getenv("TF_VK_CHAT_MAX_TOKENS")) |v|
        try std.fmt.parseInt(usize, std.mem.span(v), 10)
    else
        512;
    const ctx_room: usize = if (@as(usize, max_ctx) > ids.len + 2) @as(usize, max_ctx) - ids.len - 2 else 1;
    const max_tokens: usize = @min(max_tokens_req, ctx_room);

    const t_load0 = nowNs();
    const eng = engineFor(a, io, model, max_ctx, stopped) catch |err| if (err == error.Stopped) return else return err;
    const t_loaded = nowNs();

    var start: usize = 0;
    const prev: usize = eng.pos;
    if (prev > 0 and ids.len > prev and std.mem.eql(u32, ids[0..prev], eng.stepped[0..prev])) {
        start = prev;
    } else {
        eng.reset();
    }

    const im_end = tokenizer.specialTokenId("<|im_end|>");
    const eos_s = tokenizer.specialTokenId("</s>");

    const io0 = eng.io_ns;
    const gpu0 = eng.gpu_ns;
    const hits0 = eng.cache_hits;
    const misses0 = eng.cache_misses;
    var logits: []const u16 = &.{};
    var at: usize = start;
    while (at < ids.len) {
        if (stopped.load(.acquire)) return;
        const end = @min(ids.len, at + mc.CHUNK);
        logits = try eng.forwardChunk(ids[at..end], end == ids.len);
        at = end;
    }
    var next = mc.MiniCpm5Vk.argmax(logits);
    const t_prefilled = nowNs();
    const prefill_ms = (t_prefilled - t_loaded) / 1_000_000;
    const new_tokens = ids.len - start;
    const prefill_tps: f64 = if (prefill_ms > 0) @as(f64, @floatFromInt(new_tokens)) * 1000.0 / @as(f64, @floatFromInt(prefill_ms)) else 0.0;
    const pf_io_ms = (eng.io_ns - io0) / 1_000_000;
    const pf_gpu_ms = (eng.gpu_ns - gpu0) / 1_000_000;
    std.debug.print("VK_CHAT_PROFILE engine=minicpm5-15b load_ms={d} prefill_tokens={d} prefix_reused={d} prefill_ms={d} prefill_tps={d:.2} io_ms={d} gpu_ms={d}\n", .{
        (t_loaded - t_load0) / 1_000_000, new_tokens, start, prefill_ms, prefill_tps, pf_io_ms, pf_gpu_ms,
    });
    const dec_io0 = eng.io_ns;
    const dec_gpu0 = eng.gpu_ns;

    var generated: std.ArrayList(u32) = .empty;
    defer generated.deinit(a);
    var t_first: u64 = 0;
    var t_last: u64 = 0;
    for (0..max_tokens) |step_i| {
        if (stopped.load(.acquire)) break;
        if (next == 1 or next == 130073 or (im_end != null and next == im_end.?) or (eos_s != null and next == eos_s.?)) break;
        try generated.append(a, next);
        const text = try tokenizer.decode(a, generated.items, true);
        defer a.free(text);
        callback(ctx, text.ptr, text.len);
        t_last = nowNs();
        if (t_first == 0) t_first = t_last;
        if (step_i + 1 == max_tokens) break;
        if (eng.pos + 1 >= eng.max_ctx) break;
        logits = try eng.step(next, true);
        next = mc.MiniCpm5Vk.argmax(logits);
    }
    const gen_n = generated.items.len;
    const dec_ms = if (t_last > t_first) (t_last - t_first) / 1_000_000 else 0;
    const dec_tps: f64 = if (gen_n > 1 and dec_ms > 0) @as(f64, @floatFromInt(gen_n - 1)) * 1000.0 / @as(f64, @floatFromInt(dec_ms)) else 0.0;
    const dec_io_ms = (eng.io_ns - dec_io0) / 1_000_000;
    const dec_gpu_ms = (eng.gpu_ns - dec_gpu0) / 1_000_000;
    const tot_io_ms = (eng.io_ns - io0) / 1_000_000;
    const tot_gpu_ms = (eng.gpu_ns - gpu0) / 1_000_000;
    std.debug.print("VK_CHAT_DONE engine=minicpm5-15b generated={d} decode_ms={d} ({d:.2} tok/s) io_ms={d} gpu_ms={d} total_io_ms={d} total_gpu_ms={d} hits={d} misses={d}\n", .{
        gen_n, dec_ms, dec_tps, dec_io_ms, dec_gpu_ms, tot_io_ms, tot_gpu_ms, eng.cache_hits - hits0, eng.cache_misses - misses0,
    });
}
