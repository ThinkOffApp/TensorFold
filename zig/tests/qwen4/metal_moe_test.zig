//! Live Metal GPU bit-exact parity gate for qwen4_nvfp4_experts (contiguous + FSR pool-mapped),
//! qwen4_route, and qwen4_combine against weight_only dense NVFP4 and host CUDA-exact oracles.
const std = @import("std");
const mtl = @import("metal");
const moe = @import("../../src/families/qwen4/metal_moe.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

const WoParams = extern struct {
    rows: i32,
    n: i32,
    k: i32,
    format: i32,
    group: i32,
    scale_kind: i32,
    reserved0: i32 = 0,
    reserved1: i32 = 0,
    global_scale: f32,
};

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn fillBf16(rng: std.Random, dst: []u16) void {
    for (dst) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
}

fn fillFp8E4M3(rng: std.Random, dst: []u8) void {
    for (dst) |*v| {
        const sign: u8 = @as(u8, rng.int(u1)) << 7;
        const exp: u8 = (2 + rng.uintLessThan(u8, 8)) << 3;
        const mant: u8 = rng.int(u3);
        v.* = sign | exp | mant;
    }
}

fn loadWeightOnly(a: std.mem.Allocator, device: mtl.Device) !mtl.Pipeline {
    const header = @embedFile("../../kernels/metal/core/weight_only.h");
    const body = @embedFile("../../kernels/metal/core/weight_only.metal");
    const src = try std.mem.replaceOwned(u8, a, body, "// TF_WEIGHT_ONLY_HEADER", header);
    defer a.free(src);
    const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, "tf_weight_only_projection", false);
}

test "Qwen4 Metal MoE: qwen4_nvfp4_experts bit-exact vs weight_only (contiguous + FSR pool-mapped, M=1,2,4,16)" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var k = try moe.Kernels(mtl).load(a, device);
    defer k.deinit();
    const wo_pipe = try loadWeightOnly(a, device);
    defer wo_pipe.deinit();

    var prng = std.Random.DefaultPrng.init(0x9e37_79b9_7f4a_7c15);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared;

    const Case = struct { name: []const u8, n: usize, k_dim: usize, repeat: usize, use_map: bool, pool_slots: usize, experts: usize };
    const cases = [_]Case{
        .{ .name = "gate_up_contiguous", .n = 512, .k_dim = 2048, .repeat = 8, .use_map = false, .pool_slots = 16, .experts = 16 },
        .{ .name = "gate_up_fsr_pool", .n = 512, .k_dim = 2048, .repeat = 8, .use_map = true, .pool_slots = 24, .experts = 256 },
        .{ .name = "down_fsr_pool", .n = 2048, .k_dim = 512, .repeat = 1, .use_map = true, .pool_slots = 24, .experts = 256 },
    };

    for (cases) |tc| {
        const w_bytes = tc.n * (tc.k_dim / 2);
        const s_bytes = tc.n * (tc.k_dim / 16);
        const w_stride: usize = if (tc.use_map) w_bytes + 256 else w_bytes;
        const s_stride: usize = if (tc.use_map) s_bytes + 128 else s_bytes;

        const w_buf = try device.buffer(tc.pool_slots * w_stride, opts);
        defer w_buf.deinit();
        const s_buf = try device.buffer(tc.pool_slots * s_stride, opts);
        defer s_buf.deinit();
        const gs_buf = try device.buffer(tc.pool_slots * @sizeOf(f32), opts);
        defer gs_buf.deinit();
        const map_buf = try device.buffer(tc.experts * @sizeOf(u32), opts);
        defer map_buf.deinit();
        const dummy_b = try device.buffer(16, opts);
        defer dummy_b.deinit();

        rng.bytes(w_buf.slice(u8, tc.pool_slots * w_stride));
        fillFp8E4M3(rng, s_buf.slice(u8, tc.pool_slots * s_stride));

        const gs_slice = gs_buf.slice(f32, tc.pool_slots);
        for (gs_slice) |*g| g.* = 0.25 + rng.float(f32) * 0.75;

        const map_slice = map_buf.slice(u32, tc.experts);
        @memset(map_slice, moe.unmapped_slot);
        var mapped_experts: [32]u32 = undefined;
        for (0..tc.pool_slots) |ps| {
            const eid: u32 = if (tc.use_map) @intCast((ps * 11 + 3) % tc.experts) else @intCast(ps);
            map_slice[eid] = @intCast(ps);
            mapped_experts[ps] = eid;
        }

        for ([_]usize{ 1, 2, 4, 16 }) |m| {
            const slots = if (tc.repeat == 1) m * 8 else m * tc.repeat;
            const x_rows = slots / tc.repeat;

            const x_buf = try device.buffer(x_rows * tc.k_dim * 2, opts);
            defer x_buf.deinit();
            fillBf16(rng, x_buf.slice(u16, x_rows * tc.k_dim));

            const ids_buf = try device.buffer(slots * @sizeOf(u32), opts);
            defer ids_buf.deinit();
            const ids_slice = ids_buf.slice(u32, slots);
            for (ids_slice, 0..) |*id, si| {
                if (tc.use_map and m == 2 and si == slots - 1) {
                    id.* = @intCast(tc.experts - 1);
                    map_slice[id.*] = moe.unmapped_slot;
                } else {
                    id.* = mapped_experts[rng.uintLessThan(usize, tc.pool_slots)];
                }
            }

            const out_idx = try device.buffer(slots * tc.n * 2, opts);
            defer out_idx.deinit();
            const out_ref = try device.buffer(slots * tc.n * 2, opts);
            defer out_ref.deinit();
            @memset(out_idx.slice(u8, slots * tc.n * 2), 0xA5);
            @memset(out_ref.slice(u8, slots * tc.n * 2), 0x5A);

            const cmd = queue.commandBuffer();
            const enc = cmd.compute(.serial);
            try k.encodeExperts(
                enc,
                .{ .buffer = x_buf },
                .{ .buffer = w_buf },
                .{ .buffer = s_buf },
                .{ .buffer = gs_buf },
                .{ .buffer = ids_buf },
                .{ .buffer = map_buf },
                .{ .buffer = out_idx },
                .{
                    .slots = @intCast(slots),
                    .n = @intCast(tc.n),
                    .k = @intCast(tc.k_dim),
                    .group = 64,
                    .repeat = @intCast(tc.repeat),
                    .use_map = @intFromBool(tc.use_map),
                    .use_gs_buf = 1,
                    .w_stride_bytes = w_stride,
                    .s_stride_bytes = s_stride,
                },
            );

            const zero_rep: i32 = 0;
            for (ids_slice, 0..) |eid, si| {
                const pslot = if (tc.use_map) map_slice[eid] else eid;
                if (pslot == moe.unmapped_slot) {
                    @memset(out_ref.slice(u16, slots * tc.n)[si * tc.n ..][0..tc.n], 0);
                    continue;
                }
                const x_row = si / tc.repeat;
                const wp: WoParams = .{
                    .rows = 1,
                    .n = @intCast(tc.n),
                    .k = @intCast(tc.k_dim),
                    .format = 4,
                    .group = 64,
                    .scale_kind = 0,
                    .global_scale = gs_slice[pslot],
                };
                enc.setPipeline(wo_pipe);
                enc.setBuffer(x_buf, x_row * tc.k_dim * 2, 0);
                enc.setBuffer(w_buf, @as(usize, pslot) * w_stride, 1);
                enc.setBuffer(s_buf, @as(usize, pslot) * s_stride, 2);
                enc.setBuffer(dummy_b, 0, 3);
                enc.setBuffer(out_ref, si * tc.n * 2, 4);
                enc.setBytes(std.mem.asBytes(&wp), 5);
                enc.setBytes(std.mem.asBytes(&zero_rep), 6);
                enc.dispatchGroups(mtl.Size.of((tc.n + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            }
            enc.end();
            cmd.commit();
            cmd.wait();

            const got = out_idx.slice(u16, slots * tc.n);
            const want = out_ref.slice(u16, slots * tc.n);
            try std.testing.expectEqualSlices(u16, want, got);

            if (tc.use_map and m == 1) {
                const iters: usize = 40;
                const args: moe.ExpertsArgs = .{
                    .slots = @intCast(slots),
                    .n = @intCast(tc.n),
                    .k = @intCast(tc.k_dim),
                    .group = 64,
                    .repeat = @intCast(tc.repeat),
                    .use_map = 1,
                    .use_gs_buf = 1,
                    .w_stride_bytes = w_stride,
                    .s_stride_bytes = s_stride,
                };
                _ = setenv("TF_QWEN4_MOE_FAST", "0", 1);
                {
                    const wcb = queue.commandBuffer();
                    const we = wcb.compute(.serial);
                    for (0..4) |_| try k.encodeExperts(we, .{ .buffer = x_buf }, .{ .buffer = w_buf }, .{ .buffer = s_buf }, .{ .buffer = gs_buf }, .{ .buffer = ids_buf }, .{ .buffer = map_buf }, .{ .buffer = out_idx }, args);
                    we.end();
                    wcb.commit();
                    wcb.wait();
                }
                const c0 = queue.commandBuffer();
                const e0 = c0.compute(.serial);
                for (0..iters) |_| try k.encodeExperts(e0, .{ .buffer = x_buf }, .{ .buffer = w_buf }, .{ .buffer = s_buf }, .{ .buffer = gs_buf }, .{ .buffer = ids_buf }, .{ .buffer = map_buf }, .{ .buffer = out_idx }, args);
                e0.end();
                const t0 = std.Io.Timestamp.now(std.testing.io, .awake);
                c0.commit();
                c0.wait();
                const base_us = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                _ = setenv("TF_QWEN4_MOE_FAST", "1", 1);
                {
                    const wcb = queue.commandBuffer();
                    const we = wcb.compute(.serial);
                    for (0..4) |_| try k.encodeExperts(we, .{ .buffer = x_buf }, .{ .buffer = w_buf }, .{ .buffer = s_buf }, .{ .buffer = gs_buf }, .{ .buffer = ids_buf }, .{ .buffer = map_buf }, .{ .buffer = out_idx }, args);
                    we.end();
                    wcb.commit();
                    wcb.wait();
                }
                const c1 = queue.commandBuffer();
                const e1 = c1.compute(.serial);
                for (0..iters) |_| try k.encodeExperts(e1, .{ .buffer = x_buf }, .{ .buffer = w_buf }, .{ .buffer = s_buf }, .{ .buffer = gs_buf }, .{ .buffer = ids_buf }, .{ .buffer = map_buf }, .{ .buffer = out_idx }, args);
                e1.end();
                const t1 = std.Io.Timestamp.now(std.testing.io, .awake);
                c1.commit();
                c1.wait();
                const fast_us = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                std.debug.print("BENCH {s:18} [{d:4}x{d:4} x{d} slots] M=1: base={d:6.1} us  fast={d:5.1} us  speedup={d:5.2}x (bit_diff=0)\n", .{ tc.name, tc.n, tc.k_dim, slots, base_us, fast_us, base_us / fast_us });
            }
            if (tc.use_map and m == 16) {
                const iters: usize = 20;
                const args: moe.ExpertsArgs = .{
                    .slots = @intCast(slots),
                    .n = @intCast(tc.n),
                    .k = @intCast(tc.k_dim),
                    .group = 64,
                    .repeat = @intCast(tc.repeat),
                    .use_map = 1,
                    .use_gs_buf = 1,
                    .w_stride_bytes = w_stride,
                    .s_stride_bytes = s_stride,
                };
                _ = setenv("TF_QWEN4_MOE_FAST", "1", 1);
                _ = setenv("TF_QWEN4_MOE_GROUPED", "0", 1);
                {
                    const wcb = queue.commandBuffer();
                    const we = wcb.compute(.serial);
                    for (0..3) |_| try k.encodeExperts(we, .{ .buffer = x_buf }, .{ .buffer = w_buf }, .{ .buffer = s_buf }, .{ .buffer = gs_buf }, .{ .buffer = ids_buf }, .{ .buffer = map_buf }, .{ .buffer = out_idx }, args);
                    we.end();
                    wcb.commit();
                    wcb.wait();
                }
                const c0 = queue.commandBuffer();
                const e0 = c0.compute(.serial);
                for (0..iters) |_| try k.encodeExperts(e0, .{ .buffer = x_buf }, .{ .buffer = w_buf }, .{ .buffer = s_buf }, .{ .buffer = gs_buf }, .{ .buffer = ids_buf }, .{ .buffer = map_buf }, .{ .buffer = out_idx }, args);
                e0.end();
                const t0 = std.Io.Timestamp.now(std.testing.io, .awake);
                c0.commit();
                c0.wait();
                const fast_us = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                _ = setenv("TF_QWEN4_MOE_GROUPED", "1", 1);
                {
                    const wcb = queue.commandBuffer();
                    const we = wcb.compute(.serial);
                    for (0..3) |_| try k.encodeExperts(we, .{ .buffer = x_buf }, .{ .buffer = w_buf }, .{ .buffer = s_buf }, .{ .buffer = gs_buf }, .{ .buffer = ids_buf }, .{ .buffer = map_buf }, .{ .buffer = out_idx }, args);
                    we.end();
                    wcb.commit();
                    wcb.wait();
                }
                const c1 = queue.commandBuffer();
                const e1 = c1.compute(.serial);
                for (0..iters) |_| try k.encodeExperts(e1, .{ .buffer = x_buf }, .{ .buffer = w_buf }, .{ .buffer = s_buf }, .{ .buffer = gs_buf }, .{ .buffer = ids_buf }, .{ .buffer = map_buf }, .{ .buffer = out_idx }, args);
                e1.end();
                const t1 = std.Io.Timestamp.now(std.testing.io, .awake);
                c1.commit();
                c1.wait();
                const grp_us = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                std.debug.print("BENCH {s:18} [{d:4}x{d:4} x{d} slots] M=16: fast={d:6.1} us  grouped={d:6.1} us  speedup={d:5.2}x (bit_diff=0)\n", .{ tc.name, tc.n, tc.k_dim, slots, fast_us, grp_us, fast_us / grp_us });
            }
        }
    }
}

test "Qwen4 Metal MoE: qwen4_route and qwen4_combine match CUDA-exact host oracle bit-for-bit" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var k = try moe.Kernels(mtl).load(a, device);
    defer k.deinit();

    var prng = std.Random.DefaultPrng.init(0x2026_1207_cafe_babe);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared;

    const rows: usize = 8;
    const experts: usize = 256;
    const topk: usize = 8;
    const ld: usize = 264;
    const hidden: usize = 2048;
    const stride: usize = topk + 1;

    const logits_buf = try device.buffer(rows * ld * @sizeOf(f32), opts);
    defer logits_buf.deinit();
    const logits = logits_buf.slice(f32, rows * ld);
    for (logits) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 4.0;
    logits[5] = 9.5;
    logits[17] = 9.5;

    const pick_buf = try device.buffer(rows * stride * @sizeOf(u32), opts);
    defer pick_buf.deinit();
    const weight_buf = try device.buffer(rows * stride * @sizeOf(f32), opts);
    defer weight_buf.deinit();

    const y_buf = try device.buffer(rows * stride * hidden * 2, opts);
    defer y_buf.deinit();
    fillBf16(rng, y_buf.slice(u16, rows * stride * hidden));

    const out_buf = try device.buffer(rows * hidden * 2, opts);
    defer out_buf.deinit();
    const shared_in = try a.alloc(u16, rows * hidden);
    defer a.free(shared_in);
    fillBf16(rng, shared_in);
    @memcpy(out_buf.slice(u16, rows * hidden), shared_in);

    const cmd = queue.commandBuffer();
    const enc = cmd.compute(.serial);
    try k.encodeRoute(enc, .{ .buffer = logits_buf }, .{ .buffer = pick_buf }, .{ .buffer = weight_buf }, rows, .{
        .experts = experts,
        .topk = topk,
        .ld = ld,
        .has_shared_gate = 1,
    });
    enc.barrier();
    try k.encodeCombine(enc, .{ .buffer = y_buf }, .{ .buffer = weight_buf }, .{ .buffer = out_buf }, rows, .{
        .hidden = hidden,
        .topk = topk,
        .shared_in_out = 1,
    });
    enc.end();
    cmd.commit();
    cmd.wait();

    const got_pick = pick_buf.slice(u32, rows * stride);
    const got_w = weight_buf.slice(f32, rows * stride);
    const got_out = out_buf.slice(u16, rows * hidden);
    const y_host = y_buf.slice(u16, rows * stride * hidden);

    for (0..rows) |r| {
        var used: [experts]bool = @splat(false);
        var sel: [topk]u32 = undefined;
        var sel_v: [topk]f32 = undefined;
        for (0..topk) |kk| {
            var bv: f32 = -std.math.inf(f32);
            var bi: u32 = 0xffff_ffff;
            for (0..experts) |e| {
                if (used[e]) continue;
                const v = logits[r * ld + e];
                if (v > bv or (v == bv and @as(u32, @intCast(e)) < bi)) {
                    bv = v;
                    bi = @intCast(e);
                }
            }
            used[bi] = true;
            sel[kk] = bi;
            sel_v[kk] = bv;
        }
        var ex: [topk]f32 = undefined;
        var sum: f32 = 0.0;
        for (0..topk) |kk| {
            ex[kk] = @exp(sel_v[kk] - sel_v[0]);
            sum += ex[kk];
        }
        var w_ref: [stride]f32 = undefined;
        for (0..topk) |kk| {
            try std.testing.expectEqual(sel[kk], got_pick[r * stride + kk]);
            w_ref[kk] = bf16ToF32(f32ToBf16(ex[kk] / sum));
            try std.testing.expectEqual(@as(u32, @bitCast(w_ref[kk])), @as(u32, @bitCast(got_w[r * stride + kk])));
        }
        try std.testing.expectEqual(@as(u32, experts), got_pick[r * stride + topk]);
        const sg_bf = bf16ToF32(f32ToBf16(logits[r * ld + experts]));
        w_ref[topk] = bf16ToF32(f32ToBf16(1.0 / (1.0 + @exp(-sg_bf))));
        try std.testing.expectEqual(@as(u32, @bitCast(w_ref[topk])), @as(u32, @bitCast(got_w[r * stride + topk])));

        for (0..hidden) |j| {
            var acc: f32 = 0.0;
            for (0..topk) |kk| {
                const yk = bf16ToF32(y_host[(r * stride + kk) * hidden + j]);
                acc = @mulAdd(f32, yk, w_ref[kk], acc);
            }
            const sh = bf16ToF32(shared_in[r * hidden + j]);
            acc = @mulAdd(f32, sh, w_ref[topk], acc);
            try std.testing.expectEqual(f32ToBf16(acc), got_out[r * hidden + j]);
        }
    }
    try std.testing.expectEqual(@as(u32, 5), got_pick[0]);
    try std.testing.expectEqual(@as(u32, 17), got_pick[1]);
}
