//! Live Metal GPU bit-exact parity gate + microbenchmark for fast BF16 GEMV (wide + deepk)
//! against baseline tf_weight_only_projection across all HC shapes and edge cases (rows=1..8).
const std = @import("std");
const mtl = @import("metal");
const wo = @import("../../src/core/weight_only.zig");
const Adapter = @import("../../src/core/weight_only_metal_impl.zig").Adapter(wo, mtl);

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn fillBf16(rng: std.Random, dst: []u16) void {
    for (dst) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
}

test "Metal BF16 GEMV (wide + deepk): 0-bit-diff parity vs tf_weight_only_projection + microbench" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    const header = @embedFile("../../kernels/metal/core/weight_only.h");
    const wrapper = @embedFile("../../kernels/metal/core/weight_only.metal");
    const text = try Adapter.source(a, header, wrapper, false);
    defer a.free(text);
    var kernels = try Adapter.Kernels.load(device, text, false);
    defer kernels.deinit();
    try std.testing.expect(kernels.bf16_wide != null);
    try std.testing.expect(kernels.bf16_deepk != null);

    var prng = std.Random.DefaultPrng.init(0x2026_1207_bf16_5eed);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared;

    const Shape = struct { name: []const u8, n: usize, k: usize, bench: bool };
    const shapes = [_]Shape{
        .{ .name = "hc_down", .n = 256, .k = 8192, .bench = true },
        .{ .name = "hc_up", .n = 8192, .k = 256, .bench = true },
        .{ .name = "hc_inject", .n = 4, .k = 8192, .bench = true },
        .{ .name = "edge_n1_k64", .n = 1, .k = 64, .bench = false },
        .{ .name = "edge_n17_k128", .n = 17, .k = 128, .bench = false },
        .{ .name = "edge_n255_k2048", .n = 255, .k = 2048, .bench = false },
        .{ .name = "edge_n513_k256", .n = 513, .k = 256, .bench = false },
    };

    const dummy = try device.buffer(16, opts);
    defer dummy.deinit();
    const dview: Adapter.View = .{ .buffer = dummy, .len = 0 };

    for (shapes) |sh| {
        const w_buf = try device.buffer(sh.n * sh.k * 2, opts);
        defer w_buf.deinit();
        fillBf16(rng, w_buf.slice(u16, sh.n * sh.k));

        for ([_]usize{ 1, 2, 4, 8, 9, 16 }) |rows| {
            const x_buf = try device.buffer(rows * sh.k * 2, opts);
            defer x_buf.deinit();
            fillBf16(rng, x_buf.slice(u16, rows * sh.k));

            const out_ref = try device.buffer(rows * sh.n * 2, opts);
            defer out_ref.deinit();
            const out_fast = try device.buffer(rows * sh.n * 2, opts);
            defer out_fast.deinit();
            @memset(out_ref.slice(u8, rows * sh.n * 2), 0xA5);
            @memset(out_fast.slice(u8, rows * sh.n * 2), 0x5A);

            const p: wo.Params = .{
                .rows = @intCast(rows),
                .n = @intCast(sh.n),
                .k = @intCast(sh.k),
                .format = .bf16,
                .group = 64,
                .scale_kind = .bf16,
            };
            const xview: Adapter.View = .{ .buffer = x_buf, .len = rows * sh.k * 2 };
            const wview: Adapter.View = .{ .buffer = w_buf, .len = sh.n * sh.k * 2 };
            const rview: Adapter.View = .{ .buffer = out_ref, .len = rows * sh.n * 2 };
            const fview: Adapter.View = .{ .buffer = out_fast, .len = rows * sh.n * 2 };

            const cmd = queue.commandBuffer();
            const enc = cmd.compute(.serial);
            _ = setenv("TF_WO_BF16_FAST", "0", 1);
            try kernels.encode(enc, p, xview, wview, dview, dview, rview);
            _ = setenv("TF_WO_BF16_FAST", "1", 1);
            try kernels.encode(enc, p, xview, wview, dview, dview, fview);
            enc.end();
            cmd.commit();
            cmd.wait();

            try std.testing.expectEqualSlices(u16, out_ref.slice(u16, rows * sh.n), out_fast.slice(u16, rows * sh.n));

            if (sh.bench and rows == 1) {
                const iters: usize = 40;
                // Baseline timing
                _ = setenv("TF_WO_BF16_FAST", "0", 1);
                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try kernels.encode(we, p, xview, wview, dview, dview, rview);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c0 = queue.commandBuffer();
                const e0 = c0.compute(.serial);
                for (0..iters) |_| try kernels.encode(e0, p, xview, wview, dview, dview, rview);
                e0.end();
                const t0 = std.Io.Timestamp.now(std.testing.io, .awake);
                c0.commit();
                c0.wait();
                const base_us = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                // Fast timing
                _ = setenv("TF_WO_BF16_FAST", "1", 1);
                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try kernels.encode(we, p, xview, wview, dview, dview, fview);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c1 = queue.commandBuffer();
                const e1 = c1.compute(.serial);
                for (0..iters) |_| try kernels.encode(e1, p, xview, wview, dview, dview, fview);
                e1.end();
                const t1 = std.Io.Timestamp.now(std.testing.io, .awake);
                c1.commit();
                c1.wait();
                const fast_us = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                std.debug.print("BENCH {s:10} [{d:4}x{d:4}] M=1: base={d:6.1} us  fast={d:5.1} us  speedup={d:5.2}x (bit_diff=0)\n", .{ sh.name, sh.n, sh.k, base_us, fast_us, base_us / fast_us });
            }
            if (sh.bench and rows == 16) {
                const iters: usize = 30;
                _ = setenv("TF_WO_BF16_FAST", "1", 1);
                _ = setenv("TF_WO_BF16_TILED", "0", 1);
                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try kernels.encode(we, p, xview, wview, dview, dview, rview);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c0 = queue.commandBuffer();
                const e0 = c0.compute(.serial);
                for (0..iters) |_| try kernels.encode(e0, p, xview, wview, dview, dview, rview);
                e0.end();
                const t0 = std.Io.Timestamp.now(std.testing.io, .awake);
                c0.commit();
                c0.wait();
                const untiled_us = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                _ = setenv("TF_WO_BF16_TILED", "1", 1);
                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try kernels.encode(we, p, xview, wview, dview, dview, fview);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c1 = queue.commandBuffer();
                const e1 = c1.compute(.serial);
                for (0..iters) |_| try kernels.encode(e1, p, xview, wview, dview, dview, fview);
                e1.end();
                const t1 = std.Io.Timestamp.now(std.testing.io, .awake);
                c1.commit();
                c1.wait();
                const tiled_us = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                std.debug.print("BENCH {s:10} [{d:4}x{d:4}] M=16: 1row/TG={d:6.1} us  tiled={d:5.1} us  speedup={d:5.2}x (bit_diff=0)\n", .{ sh.name, sh.n, sh.k, untiled_us, tiled_us, untiled_us / tiled_us });
            }
        }
    }
    _ = setenv("TF_WO_BF16_FAST", "1", 1);
}
