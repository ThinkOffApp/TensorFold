//! Standalone Inkling 2 Mini CPU greedy check & benchmark (macOS native + Android aarch64-linux-musl).
const std = @import("std");
const model_mod = @import("model.zig");
const forward = @import("forward.zig");

const q8_ref_ids = [_]u32{
    198, 28,     68014,  145039, 150299, 12,     1737,   145037,
    68014, 149859, 196987, 196973, 220,    9419,   150058, 10,
    69981, 33,     20,     11,     196992, 2,      85738,  69032,
    26,    199792, 42,     198305, 148321, 198766, 46,     147463,
};

const bf16_ref_ids = [_]u32{
    198, 28,     68014,  145039, 150299, 12,     1737,   145037,
    68014, 149859, 196987, 196973, 220,    9419,   150058, 10,
    70362, 33,     19,     11,     196992, 2,      84039,  69015,
    26,    199792, 42,     198305, 148321, 198766, 46,     147463,
};

fn envUsize(name: [*:0]const u8, default: usize) usize {
    const val = std.c.getenv(name) orelse return default;
    return std.fmt.parseInt(usize, std.mem.span(val), 10) catch default;
}

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.c_allocator;
    const args = try init.minimal.args.toSlice(gpa);
    defer gpa.free(args);
    if (args.len < 2) {
        std.debug.print("usage: inkling2-cpu-check <model_dir> [max_new=32]\n", .{});
        return error.InvalidArgs;
    }
    const dir = args[1];
    const max_new: usize = if (args.len >= 3) try std.fmt.parseInt(usize, args[2], 10) else 32;

    const cache_mb = envUsize("TF_INKLING2_EXPERT_CACHE_MB", 1024);
    const use_q8 = envUsize("TF_INKLING2_RESIDENT_Q8", 1) != 0;
    const threads = envUsize("TF_INKLING2_CPU_THREADS", 6);

    const t0 = nowNs();
    const m = try model_mod.Model.load(gpa, dir, cache_mb, use_q8, threads);
    defer m.deinit();
    const t1 = nowNs();

    var cache = try forward.Cache.init(gpa, &m.plan, 2048);
    defer cache.deinit();
    const scratch = try forward.Scratch.init(gpa);
    defer scratch.deinit();

    const load_s = @as(f64, @floatFromInt(t1 - t0)) / 1e9;
    std.debug.print("loaded in {d:.2} s (q8={any} cache={d} MB threads={d})\n", .{ load_s, use_q8, cache_mb, threads });

    const tp0 = nowNs();
    try forward.stepToken(m, scratch, &cache, 9419, true);
    const tp1 = nowNs();
    const prefill_s = @as(f64, @floatFromInt(tp1 - tp0)) / 1e9;

    var out = try gpa.alloc(u32, max_new);
    defer gpa.free(out);
    out[0] = forward.argmax(scratch.logits);

    const td0 = nowNs();
    for (1..max_new) |i| {
        try forward.stepToken(m, scratch, &cache, out[i - 1], true);
        out[i] = forward.argmax(scratch.logits);
    }
    const td1 = nowNs();
    const decode_s = @as(f64, @floatFromInt(td1 - td0)) / 1e9;
    const decode_tps: f64 = if (max_new > 1 and decode_s > 0) @as(f64, @floatFromInt(max_new - 1)) / decode_s else 0.0;

    const ec = &m.expert_cache;
    const nv_tot = ec.nv_hits + ec.nv_misses;
    const nv_hr: f64 = if (nv_tot > 0) 100.0 * @as(f64, @floatFromInt(ec.nv_hits)) / @as(f64, @floatFromInt(nv_tot)) else 0.0;

    std.debug.print("prefill={d:.3} s ({d:.2} tok/s), decode={d:.3} s ({d:.2} tok/s, {d} tokens), nvfp4_hit={d:.1}%\n", .{
        prefill_s,
        if (prefill_s > 0) 1.0 / prefill_s else 0.0,
        decode_s,
        decode_tps,
        max_new,
        nv_hr,
    });
    std.debug.print("ids=[", .{});
    for (out, 0..) |id, i| {
        if (i > 0) std.debug.print(", ", .{});
        std.debug.print("{d}", .{id});
    }
    std.debug.print("]\n", .{});

    const ref = if (use_q8) &q8_ref_ids else &bf16_ref_ids;
    const cmp_n = @min(max_new, ref.len);
    var matches: usize = 0;
    for (0..cmp_n) |i| {
        if (out[i] == ref[i]) matches += 1;
    }
    std.debug.print("exact_match_vs_metal={d}/{d}\n", .{ matches, cmp_n });
}
