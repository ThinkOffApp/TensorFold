//! Standalone MoltenVK / Android Vulkan verifier for Inkling-2-Mini EXL3 (3.1 bpw).
//! Usage: inkling2-vk-mac <model_dir> <fixture_json> [pool_mb] [max_tokens]
const std = @import("std");
const vk_ink = @import("vk_inkling2.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    defer a.free(args);
    if (args.len < 3) {
        std.debug.print("usage: {s} <model_dir> <fixture_json> [pool_mb] [max_tokens]\n", .{args[0]});
        return;
    }
    const model_dir = args[1];
    const fixture_path = args[2];
    const pool_mb: usize = if (args.len > 3) try std.fmt.parseInt(usize, args[3], 10) else 4096;
    const max_tok_arg: usize = if (args.len > 4) try std.fmt.parseInt(usize, args[4], 10) else 64;

    const fix_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture_path, a, .limited(4 << 20));
    defer a.free(fix_bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, fix_bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const prompt_arr = root.get("prompt_ids").?.array.items;
    const ref_arr = root.get("generated_ids").?.array.items;
    const n_gen = @min(max_tok_arg, ref_arr.len);

    const t0 = std.Io.Timestamp.now(io, .awake);
    var eng = try vk_ink.Engine.init(a, io, model_dir, 4096, pool_mb, null, null);
    defer eng.deinit();
    const load_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    std.debug.print("Loaded Inkling-2-Mini EXL3 Vulkan in {d:.1} ms (pool_slots={d}, pool_mb={d})\n", .{ load_ms, eng.pool_slots, pool_mb });

    const tp0 = std.Io.Timestamp.now(io, .awake);
    var p_ids = try a.alloc(u32, prompt_arr.len);
    defer a.free(p_ids);
    for (prompt_arr, 0..) |v, i| p_ids[i] = @intCast(v.integer);
    var at: usize = 0;
    while (at < p_ids.len) {
        const end = @min(p_ids.len, at + vk_ink.CHUNK);
        try eng.forwardChunk(p_ids[at..end], end == p_ids.len);
        at = end;
    }
    const pf_ms = @as(f64, @floatFromInt(tp0.untilNow(io, .awake).toNanoseconds())) / 1e6;

    var exact: usize = 0;
    var first_diff: ?usize = null;
    var cur = eng.argmax();
    const td0 = std.Io.Timestamp.now(io, .awake);
    for (0..n_gen) |step_i| {
        const ref_tok: u32 = @intCast(ref_arr[step_i].integer);
        if (cur == ref_tok) {
            exact += 1;
        } else if (first_diff == null) {
            first_diff = step_i;
            std.debug.print("DIFF at step {d}: got {d} (logit={d:.4}), want {d} (logit={d:.4})\n", .{
                step_i, cur, eng.logits()[cur], ref_tok, eng.logits()[ref_tok],
            });
        }
        if (step_i + 1 < n_gen) {
            try eng.step(cur, true);
            cur = eng.argmax();
        }
    }
    const dec_ms = @as(f64, @floatFromInt(td0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    const dec_tps = if (n_gen > 1) @as(f64, @floatFromInt(n_gen - 1)) / (dec_ms / 1e3) else 0.0;
    std.debug.print("RESULT: {d}/{d} exact (first_diff={?d}) | prefill {d:.1} ms | decode {d:.2} tok/s ({d:.1} ms) | cache hits={d} misses={d}\n", .{
        exact, n_gen, first_diff, pf_ms, dec_tps, dec_ms, eng.cache_hits, eng.cache_misses,
    });

    // Multi-token chunked prefill parity test: prefill [prompt_ids[0], ref[0..31]] in 2 chunks of 16,
    // verify exact match on ref[32..63]!
    if (n_gen >= 64) {
        eng.reset();
        var chunk_prompt: [32]u32 = undefined;
        chunk_prompt[0] = p_ids[0];
        for (0..31) |i| chunk_prompt[1 + i] = @intCast(ref_arr[i].integer);
        const tc0 = std.Io.Timestamp.now(io, .awake);
        try eng.forwardChunk(chunk_prompt[0..16], false);
        try eng.forwardChunk(chunk_prompt[16..32], true);
        const chunk_pf_ms = @as(f64, @floatFromInt(tc0.untilNow(io, .awake).toNanoseconds())) / 1e6;
        const chunk_pf_tps = 32.0 / (chunk_pf_ms / 1e3);

        var c_exact: usize = 0;
        var c_diff: ?usize = null;
        var c_cur = eng.argmax();
        for (31..64) |si| {
            const ref_tok: u32 = @intCast(ref_arr[si].integer);
            if (c_cur == ref_tok) {
                c_exact += 1;
            } else if (c_diff == null) {
                c_diff = si;
                std.debug.print("CHUNK DIFF at step {d}: got {d} (logit={d:.4}), want {d} (logit={d:.4})\n", .{
                    si, c_cur, eng.logits()[c_cur], ref_tok, eng.logits()[ref_tok],
                });
            }
            if (si + 1 < 64) {
                try eng.step(c_cur, true);
                c_cur = eng.argmax();
            }
        }
        std.debug.print("CHUNK32_PREFILL: {d}/33 exact (first_diff={?d}) | 32-tok prefill {d:.1} ms ({d:.2} tok/s)\n", .{
            c_exact, c_diff, chunk_pf_ms, chunk_pf_tps,
        });
    }
}
