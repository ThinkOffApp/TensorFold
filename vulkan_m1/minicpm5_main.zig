//! CLI check for MiniCPM5-15B-A2.5B-NVFP4 on Vulkan (macOS MoltenVK & Android).
//! Usage: minicpm5-vk MODEL_DIR REF_JSON [MAX_GEN] [--layers N]
const std = @import("std");
const mc = @import("vk_minicpm5.zig");

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn main(init: std.process.Init) !void {
    const a = std.heap.c_allocator;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3) {
        std.debug.print("usage: minicpm5-vk MODEL_DIR REF_JSON [MAX_GEN] [--layers N]\n", .{});
        return error.Usage;
    }
    const dir = args[1];
    const ref_path = args[2];
    var max_gen: usize = 32;
    var layers_override: ?u32 = null;
    var ai: usize = 3;
    while (ai < args.len) : (ai += 1) {
        if (std.mem.eql(u8, args[ai], "--layers") and ai + 1 < args.len) {
            ai += 1;
            layers_override = try std.fmt.parseInt(u32, args[ai], 10);
        } else {
            max_gen = try std.fmt.parseInt(usize, args[ai], 10);
        }
    }

    const ref_bytes = try std.Io.Dir.cwd().readFileAlloc(io, ref_path, a, .limited(16 << 20));
    defer a.free(ref_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, ref_bytes, .{});
    defer parsed.deinit();
    const res0 = parsed.value.object.get("results").?.array.items[0].object;
    const p_arr = res0.get("prompt_ids").?.array.items;
    const g_arr = res0.get("greedy_ids").?.array.items;

    const t0 = nowNs();
    const eng = try mc.MiniCpm5Vk.open(a, io, dir, 512, layers_override, null);
    defer eng.deinit();
    const t_load = nowNs();
    std.debug.print("loaded in {d:.2} s\n", .{@as(f64, @floatFromInt(t_load - t0)) * 1e-9});

    // Prefill prompt_ids in CHUNK-sized batches
    const p_ids = try a.alloc(u32, p_arr.len);
    defer a.free(p_ids);
    for (p_arr, 0..) |v, i| p_ids[i] = @intCast(v.integer);

    var logits: []const u16 = &.{};
    const t_p0 = nowNs();
    var at: usize = 0;
    while (at < p_ids.len) {
        const end = @min(p_ids.len, at + mc.CHUNK);
        logits = try eng.forwardChunk(p_ids[at..end], end == p_ids.len);
        at = end;
    }
    const t_p1 = nowNs();
    var next = mc.MiniCpm5Vk.argmax(logits);
    const n_gen = @min(max_gen, g_arr.len);
    var matches: usize = 0;
    var first_diff: ?usize = null;

    const t_d0 = nowNs();
    for (0..n_gen) |step_i| {
        const want: u32 = @intCast(g_arr[step_i].integer);
        if (next == want) {
            matches += 1;
        } else if (first_diff == null) {
            first_diff = step_i;
            std.debug.print("DIFF at step {d}: got={d} want={d}\n", .{ step_i, next, want });
        }
        if (step_i + 1 == n_gen) break;
        logits = try eng.step(next, true);
        next = mc.MiniCpm5Vk.argmax(logits);
    }
    const t_d1 = nowNs();
    const prefill_s = @as(f64, @floatFromInt(t_p1 - t_p0)) * 1e-9;
    const dec_s = @as(f64, @floatFromInt(t_d1 - t_d0)) * 1e-9;
    const dec_tps = if (n_gen > 1 and dec_s > 0) @as(f64, @floatFromInt(n_gen - 1)) / dec_s else 0.0;
    std.debug.print("PARITY {d}/{d} exact (first_diff={?d}) prefill={d:.2}s ({d:.1} tok/s) decode={d:.2}s ({d:.2} tok/s) hits={d} misses={d}\n", .{
        matches, n_gen, first_diff, prefill_s, @as(f64, @floatFromInt(p_arr.len)) / prefill_s, dec_s, dec_tps, eng.cache_hits, eng.cache_misses,
    });
}
