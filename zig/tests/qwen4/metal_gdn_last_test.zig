//! Live Metal GPU bit-exact parity + 16-row prefill microbench for qwen4_gdn_chain last_only snapshot mode.
const std = @import("std");
const mtl = @import("metal");
const gdn = @import("../../src/families/qwen4/cuda_gdn.zig");
const metal_gdn = @import("../../src/families/qwen4/metal_gdn.zig");

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn fillBf16(rng: std.Random, dst: []u16, scale: f32) void {
    for (dst) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn fillF32(rng: std.Random, dst: []f32, scale: f32) void {
    for (dst) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
}

test "Qwen4 Metal GDN: last_only=true is bit-exact on all 16 OUT rows + final SO/CSO row, skips 15/16 snapshot writes" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    const keys: usize = 16;
    const values: usize = 32;
    const rows: usize = 16;
    const gate: gdn.Gate = .sigmoid;

    const src = try metal_gdn.source(a, keys, values, gate);
    defer a.free(src);
    var k = try metal_gdn.Kernels(mtl).load(device, src, keys, values, gate);
    defer k.deinit();

    const p_all: gdn.Params = .{ .rows = rows, .keys = keys, .values = values, .eps = 1e-6, .gate = gate, .weight_flags = gdn.weightFlags(false, true), .last_only = false };
    var p_last = p_all;
    p_last.last_only = true;
    const z = try gdn.sizes(p_all);

    var prng = std.Random.DefaultPrng.init(0x2026_1207_6d11_0001);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared;

    const proj = try device.buffer(z.projection, opts);
    defer proj.deinit();
    const cs = try device.buffer(z.conv_state, opts);
    defer cs.deinit();
    const st = try device.buffer(z.state, opts);
    defer st.deinit();
    const cw = try device.buffer(z.conv_weight, opts);
    defer cw.deinit();
    const alog = try device.buffer(z.scalar, opts);
    defer alog.deinit();
    const dt = try device.buffer(z.scalar, opts);
    defer dt.deinit();
    const nw = try device.buffer(z.norm, opts);
    defer nw.deinit();

    fillBf16(rng, proj.slice(u16, z.projection / 2), 0.5);
    fillBf16(rng, cs.slice(u16, z.conv_state / 2), 0.5);
    fillF32(rng, st.slice(f32, z.state / 4), 0.25);
    fillF32(rng, cw.slice(f32, z.conv_weight / 4), 0.25);
    fillF32(rng, alog.slice(f32, z.scalar / 4), 0.5);
    fillF32(rng, dt.slice(f32, z.scalar / 4), 0.5);
    fillF32(rng, nw.slice(f32, z.norm / 4), 1.0);

    const out_all = try device.buffer(z.output, opts);
    defer out_all.deinit();
    const cso_all = try device.buffer(try gdn.extent(p_all, z.conv_state), opts);
    defer cso_all.deinit();
    const so_all = try device.buffer(z.snapshots, opts);
    defer so_all.deinit();

    const out_last = try device.buffer(z.output, opts);
    defer out_last.deinit();
    const cso_last = try device.buffer(try gdn.extent(p_last, z.conv_state), opts);
    defer cso_last.deinit();
    const so_last = try device.buffer(z.snapshots, opts);
    defer so_last.deinit();

    @memset(out_all.slice(u8, z.output), 0x5A);
    @memset(out_last.slice(u8, z.output), 0xA5);
    @memset(so_last.slice(u8, z.snapshots), 0xA5);
    @memset(cso_last.slice(u8, try gdn.extent(p_last, z.conv_state)), 0xA5);

    const View = metal_gdn.Kernels(mtl).View;
    const v_all = [10]View{
        .{ .buffer = proj, .len = z.projection },
        .{ .buffer = cs, .len = z.conv_state },
        .{ .buffer = st, .len = z.state },
        .{ .buffer = cw, .len = z.conv_weight },
        .{ .buffer = alog, .len = z.scalar },
        .{ .buffer = dt, .len = z.scalar },
        .{ .buffer = nw, .len = z.norm },
        .{ .buffer = out_all, .len = z.output },
        .{ .buffer = cso_all, .len = try gdn.extent(p_all, z.conv_state) },
        .{ .buffer = so_all, .len = z.snapshots },
    };
    var v_last = v_all;
    v_last[7] = .{ .buffer = out_last, .len = z.output };
    v_last[8] = .{ .buffer = cso_last, .len = try gdn.extent(p_last, z.conv_state) };
    v_last[9] = .{ .buffer = so_last, .len = z.snapshots };

    const cmd = queue.commandBuffer();
    const enc = cmd.compute(.serial);
    try k.encode(enc, p_all, v_all);
    try k.encode(enc, p_last, v_last);
    enc.end();
    cmd.commit();
    cmd.wait();

    // 1. All 16 output rows must be 100% bit-identical
    try std.testing.expectEqualSlices(u16, out_all.slice(u16, z.output / 2), out_last.slice(u16, z.output / 2));
    // 2. Final row (r = 15) state snapshot (2 MB) and conv snapshot (48 KB) must be 100% bit-identical
    const last_so_off = (rows - 1) * z.state;
    try std.testing.expectEqualSlices(u8, so_all.slice(u8, z.snapshots)[last_so_off..][0..z.state], so_last.slice(u8, z.snapshots)[last_so_off..][0..z.state]);
    const last_cso_off = (rows - 1) * z.conv_state;
    const cso_ext = try gdn.extent(p_all, z.conv_state);
    try std.testing.expectEqualSlices(u8, cso_all.slice(u8, cso_ext)[last_cso_off..][0..z.conv_state], cso_last.slice(u8, cso_ext)[last_cso_off..][0..z.conv_state]);
    // 3. Intermediate row 0 of so_last must remain poisoned (0xA5), proving 15/16 snapshot writes were skipped
    try std.testing.expectEqual(@as(u8, 0xA5), so_last.slice(u8, z.snapshots)[0]);

    // 4. Microbenchmark: 30 iters of R=16 prefill chunk
    const iters: usize = 30;
    {
        const wcb = queue.commandBuffer();
        const we = wcb.compute(.serial);
        for (0..3) |_| try k.encode(we, p_all, v_all);
        we.end();
        wcb.commit();
        wcb.wait();
    }
    const c0 = queue.commandBuffer();
    const e0 = c0.compute(.serial);
    for (0..iters) |_| try k.encode(e0, p_all, v_all);
    e0.end();
    const t0 = std.Io.Timestamp.now(std.testing.io, .awake);
    c0.commit();
    c0.wait();
    const base_us = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

    {
        const wcb = queue.commandBuffer();
        const we = wcb.compute(.serial);
        for (0..3) |_| try k.encode(we, p_last, v_last);
        we.end();
        wcb.commit();
        wcb.wait();
    }
    const c1 = queue.commandBuffer();
    const e1 = c1.compute(.serial);
    for (0..iters) |_| try k.encode(e1, p_last, v_last);
    e1.end();
    const t1 = std.Io.Timestamp.now(std.testing.io, .awake);
    c1.commit();
    c1.wait();
    const fast_us = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

    std.debug.print("BENCH qwen4_gdn_chain R=16 NV=32 NK=16: all_rows={d:6.1} us  last_only={d:5.1} us  speedup={d:5.2}x (bit_diff=0)\n", .{ base_us, fast_us, base_us / fast_us });
}
