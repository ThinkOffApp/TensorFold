//! Exact Inkling 2 Mini CPU math primitives: BF16 RNE, E4M3/E2M1/UE8M0 decode, SIMD matvecs, experts.
const std = @import("std");
const pool_mod = @import("pool.zig");

pub const Pool = pool_mod.Pool;
pub const H: usize = 2304;
pub const INTER: usize = 1152;

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040); // NaN
    const lsb = (u >> 16) & 1;
    const rounded = u +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

pub inline fn roundBf16(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

pub inline fn inkSigmoid(x: f32) f32 {
    const e = @exp(-@abs(x));
    return if (x < 0.0) e / (1.0 + e) else 1.0 / (1.0 + e);
}

pub inline fn inkCap(x: f32, c: f32) f32 {
    return c * std.math.tanh(x / c);
}

pub const e2m1_lut: [16]f32 = .{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

pub const e4m3_bits_lut: [256]u32 = .{
    0x00000000, 0x3b000000, 0x3b800000, 0x3bc00000, 0x3c000000, 0x3c200000, 0x3c400000, 0x3c600000,
    0x3c800000, 0x3c900000, 0x3ca00000, 0x3cb00000, 0x3cc00000, 0x3cd00000, 0x3ce00000, 0x3cf00000,
    0x3d000000, 0x3d100000, 0x3d200000, 0x3d300000, 0x3d400000, 0x3d500000, 0x3d600000, 0x3d700000,
    0x3d800000, 0x3d900000, 0x3da00000, 0x3db00000, 0x3dc00000, 0x3dd00000, 0x3de00000, 0x3df00000,
    0x3e000000, 0x3e100000, 0x3e200000, 0x3e300000, 0x3e400000, 0x3e500000, 0x3e600000, 0x3e700000,
    0x3e800000, 0x3e900000, 0x3ea00000, 0x3eb00000, 0x3ec00000, 0x3ed00000, 0x3ee00000, 0x3ef00000,
    0x3f000000, 0x3f100000, 0x3f200000, 0x3f300000, 0x3f400000, 0x3f500000, 0x3f600000, 0x3f700000,
    0x3f800000, 0x3f900000, 0x3fa00000, 0x3fb00000, 0x3fc00000, 0x3fd00000, 0x3fe00000, 0x3ff00000,
    0x40000000, 0x40100000, 0x40200000, 0x40300000, 0x40400000, 0x40500000, 0x40600000, 0x40700000,
    0x40800000, 0x40900000, 0x40a00000, 0x40b00000, 0x40c00000, 0x40d00000, 0x40e00000, 0x40f00000,
    0x41000000, 0x41100000, 0x41200000, 0x41300000, 0x41400000, 0x41500000, 0x41600000, 0x41700000,
    0x41800000, 0x41900000, 0x41a00000, 0x41b00000, 0x41c00000, 0x41d00000, 0x41e00000, 0x41f00000,
    0x42000000, 0x42100000, 0x42200000, 0x42300000, 0x42400000, 0x42500000, 0x42600000, 0x42700000,
    0x42800000, 0x42900000, 0x42a00000, 0x42b00000, 0x42c00000, 0x42d00000, 0x42e00000, 0x42f00000,
    0x43000000, 0x43100000, 0x43200000, 0x43300000, 0x43400000, 0x43500000, 0x43600000, 0x43700000,
    0x43800000, 0x43900000, 0x43a00000, 0x43b00000, 0x43c00000, 0x43d00000, 0x43e00000, 0x7fc00000,
    0x80000000, 0xbb000000, 0xbb800000, 0xbbc00000, 0xbc000000, 0xbc200000, 0xbc400000, 0xbc600000,
    0xbc800000, 0xbc900000, 0xbca00000, 0xbcb00000, 0xbcc00000, 0xbcd00000, 0xbce00000, 0xbcf00000,
    0xbd000000, 0xbd100000, 0xbd200000, 0xbd300000, 0xbd400000, 0xbd500000, 0xbd600000, 0xbd700000,
    0xbd800000, 0xbd900000, 0xbda00000, 0xbdb00000, 0xbdc00000, 0xbdd00000, 0xbde00000, 0xbdf00000,
    0xbe000000, 0xbe100000, 0xbe200000, 0xbe300000, 0xbe400000, 0xbe500000, 0xbe600000, 0xbe700000,
    0xbe800000, 0xbe900000, 0xbea00000, 0xbeb00000, 0xbec00000, 0xbed00000, 0xbee00000, 0xbef00000,
    0xbf000000, 0xbf100000, 0xbf200000, 0xbf300000, 0xbf400000, 0xbf500000, 0xbf600000, 0xbf700000,
    0xbf800000, 0xbf900000, 0xbfa00000, 0xbfb00000, 0xbfc00000, 0xbfd00000, 0xbfe00000, 0xbff00000,
    0xc0000000, 0xc0100000, 0xc0200000, 0xc0300000, 0xc0400000, 0xc0500000, 0xc0600000, 0xc0700000,
    0xc0800000, 0xc0900000, 0xc0a00000, 0xc0b00000, 0xc0c00000, 0xc0d00000, 0xc0e00000, 0xc0f00000,
    0xc1000000, 0xc1100000, 0xc1200000, 0xc1300000, 0xc1400000, 0xc1500000, 0xc1600000, 0xc1700000,
    0xc1800000, 0xc1900000, 0xc1a00000, 0xc1b00000, 0xc1c00000, 0xc1d00000, 0xc1e00000, 0xc1f00000,
    0xc2000000, 0xc2100000, 0xc2200000, 0xc2300000, 0xc2400000, 0xc2500000, 0xc2600000, 0xc2700000,
    0xc2800000, 0xc2900000, 0xc2a00000, 0xc2b00000, 0xc2c00000, 0xc2d00000, 0xc2e00000, 0xc2f00000,
    0xc3000000, 0xc3100000, 0xc3200000, 0xc3300000, 0xc3400000, 0xc3500000, 0xc3600000, 0xc3700000,
    0xc3800000, 0xc3900000, 0xc3a00000, 0xc3b00000, 0xc3c00000, 0xc3d00000, 0xc3e00000, 0x7fc00000,
};

pub inline fn e4m3(code: u8) f32 {
    return @bitCast(e4m3_bits_lut[code]);
}

pub inline fn mxWeight(code: u8, scale: u8) f32 {
    const x = e4m3(code);
    if (scale >= 10 and scale < 255) {
        const s: f32 = @bitCast(@as(u32, scale) << 23);
        return roundBf16(x * s);
    }
    if (scale == 255) {
        const s: f32 = @bitCast(@as(u32, 254) << 23);
        return roundBf16((x * 2.0) * s);
    }
    const s16: f32 = @bitCast((@as(u32, scale) + 16) << 23);
    const u: u32 = @bitCast(x * s16);
    if ((u & 0x7fffffff) == 0 or (u & 0x7f800000) == 0x7f800000) {
        return bf16ToF32(@truncate(u >> 16));
    }
    const sign16: u16 = @truncate((u >> 16) & 0x8000);
    const e: i32 = @as(i32, @intCast((u >> 23) & 0xff)) - 16;
    if (e >= 1) {
        const un = (u & 0x807fffff) | (@as(u32, @intCast(e)) << 23);
        return bf16ToF32(@truncate((un +% 0x7fff +% ((un >> 16) & 1)) >> 16));
    }
    const shift: u5 = @intCast(@min(31, 17 - e));
    if (17 - e > 25) return bf16ToF32(sign16);
    const sig: u32 = 0x800000 | (u & 0x7fffff);
    const half_bit: u32 = @as(u32, 1) << (shift - 1);
    const rem: u32 = sig & ((@as(u32, 1) << shift) - 1);
    var q: u32 = sig >> shift;
    if (rem > half_bit or (rem == half_bit and (q & 1) != 0)) q += 1;
    return bf16ToF32(sign16 | @as(u16, @truncate(q)));
}

pub const Q8Matrix = struct {
    q: []i8, // [n, k]
    scales: []f32, // [n]
    n: usize,
    k: usize,
};

pub const Matrix = union(enum) {
    q8: Q8Matrix,
    bf16: struct { data: []const u16, n: usize, k: usize },
};

/// Fast SIMD dot product of i8[k] * f32[k] (k multiple of 16).
inline fn dotQ8F32(q: [*]const i8, x: [*]const f32, k: usize) f32 {
    const V = @Vector(8, f32);
    var acc0: V = @splat(0);
    var acc1: V = @splat(0);
    var d: usize = 0;
    while (d + 16 <= k) : (d += 16) {
        const q0: @Vector(8, i8) = q[d..][0..8].*;
        const q1: @Vector(8, i8) = q[d + 8 ..][0..8].*;
        const x0: V = x[d..][0..8].*;
        const x1: V = x[d + 8 ..][0..8].*;
        acc0 += @as(V, @floatFromInt(q0)) * x0;
        acc1 += @as(V, @floatFromInt(q1)) * x1;
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (d < k) : (d += 1) sum += @as(f32, @floatFromInt(q[d])) * x[d];
    return sum;
}

/// Fast SIMD dot product of bf16[k] * f32[k] (k multiple of 8).
pub inline fn dotBf16F32(w: [*]const u16, x: [*]const f32, k: usize) f32 {
    const V = @Vector(8, f32);
    var acc: V = @splat(0);
    var d: usize = 0;
    while (d + 8 <= k) : (d += 8) {
        const w16: @Vector(8, u16) = w[d..][0..8].*;
        const w32: @Vector(8, u32) = @as(@Vector(8, u32), w16) << @splat(16);
        const wf: V = @bitCast(w32);
        const xf: V = x[d..][0..8].*;
        acc += wf * xf;
    }
    var sum = @reduce(.Add, acc);
    while (d < k) : (d += 1) sum += bf16ToF32(w[d]) * x[d];
    return sum;
}

/// Multi-threaded matvec: out[n] (bf16) = roundBf16(W[n,k] @ x[k]).
pub fn matvecBf16Out(pool: *Pool, m: Matrix, x_f32: []const f32, out_bf16: []u16) void {
    switch (m) {
        .q8 => |qm| {
            const Ctx = struct { q: [*]const i8, scales: [*]const f32, x: [*]const f32, out: [*]u16, n: usize, k: usize };
            var ctx = Ctx{ .q = qm.q.ptr, .scales = qm.scales.ptr, .x = x_f32.ptr, .out = out_bf16.ptr, .n = qm.n, .k = qm.k };
            pool.run(&ctx, struct {
                fn work(raw: *anyopaque, wid: usize, nw: usize) void {
                    const c: *const Ctx = @ptrCast(@alignCast(raw));
                    const r0 = (c.n * wid) / nw;
                    const r1 = (c.n * (wid + 1)) / nw;
                    for (r0..r1) |row| {
                        const dot = dotQ8F32(c.q + row * c.k, c.x, c.k) * c.scales[row];
                        c.out[row] = f32ToBf16(dot);
                    }
                }
            }.work);
        },
        .bf16 => |bm| {
            const Ctx = struct { w: [*]const u16, x: [*]const f32, out: [*]u16, n: usize, k: usize };
            var ctx = Ctx{ .w = bm.data.ptr, .x = x_f32.ptr, .out = out_bf16.ptr, .n = bm.n, .k = bm.k };
            pool.run(&ctx, struct {
                fn work(raw: *anyopaque, wid: usize, nw: usize) void {
                    const c: *const Ctx = @ptrCast(@alignCast(raw));
                    const r0 = (c.n * wid) / nw;
                    const r1 = (c.n * (wid + 1)) / nw;
                    for (r0..r1) |row| {
                        c.out[row] = f32ToBf16(dotBf16F32(c.w + row * c.k, c.x, c.k));
                    }
                }
            }.work);
        },
    }
}

/// Multi-threaded unembed logits with softcap 30.0: out[vocab] (f32).
pub fn matvecLogits(pool: *Pool, m: Matrix, x_f32: []const f32, out_f32: []f32, vocab: usize) void {
    switch (m) {
        .q8 => |qm| {
            const Ctx = struct { q: [*]const i8, scales: [*]const f32, x: [*]const f32, out: [*]f32, vocab: usize, k: usize };
            var ctx = Ctx{ .q = qm.q.ptr, .scales = qm.scales.ptr, .x = x_f32.ptr, .out = out_f32.ptr, .vocab = vocab, .k = qm.k };
            pool.run(&ctx, struct {
                fn work(raw: *anyopaque, wid: usize, nw: usize) void {
                    const c: *const Ctx = @ptrCast(@alignCast(raw));
                    const r0 = (c.vocab * wid) / nw;
                    const r1 = (c.vocab * (wid + 1)) / nw;
                    for (r0..r1) |row| {
                        const dot = dotQ8F32(c.q + row * c.k, c.x, c.k) * c.scales[row];
                        c.out[row] = inkCap(roundBf16(dot), 30.0);
                    }
                }
            }.work);
        },
        .bf16 => |bm| {
            const Ctx = struct { w: [*]const u16, x: [*]const f32, out: [*]f32, vocab: usize, k: usize };
            var ctx = Ctx{ .w = bm.data.ptr, .x = x_f32.ptr, .out = out_f32.ptr, .vocab = vocab, .k = bm.k };
            pool.run(&ctx, struct {
                fn work(raw: *anyopaque, wid: usize, nw: usize) void {
                    const c: *const Ctx = @ptrCast(@alignCast(raw));
                    const r0 = (c.vocab * wid) / nw;
                    const r1 = (c.vocab * (wid + 1)) / nw;
                    for (r0..r1) |row| {
                        const dot = dotBf16F32(c.w + row * c.k, c.x, c.k);
                        c.out[row] = inkCap(roundBf16(dot), 30.0);
                    }
                }
            }.work);
        },
    }
}

/// NVFP4 dot product for one output row: w[k/2] u8, scales[k/16] u8 (E4M3), x[k] f32.
inline fn dotNvfp4Row(w: [*]const u8, scales: [*]const u8, x: [*]const f32, phi: f32, k: usize) f32 {
    var sum: f32 = 0.0;
    const blocks = k / 16;
    for (0..blocks) |b| {
        const s = e4m3(scales[b]) * phi;
        const wb = w + b * 8;
        const xb = x + b * 16;
        var block_sum: f32 = 0.0;
        inline for (0..8) |j| {
            const byte = wb[j];
            const w0 = e2m1_lut[byte & 0xf];
            const w1 = e2m1_lut[byte >> 4];
            block_sum += w0 * xb[2 * j] + w1 * xb[2 * j + 1];
        }
        sum += block_sum * s;
    }
    return sum;
}

/// MXFP8 dot product for one output row: w[k] u8 (E4M3), scales[k/32] u8 (UE8M0), x[k] f32.
inline fn dotMxfp8Row(w: [*]const u8, scales: [*]const u8, x: [*]const f32, k: usize) f32 {
    var sum: f32 = 0.0;
    const blocks = k / 32;
    for (0..blocks) |b| {
        const sc = scales[b];
        const wb = w + b * 32;
        const xb = x + b * 32;
        if (sc >= 10 and sc < 255) {
            const s: f32 = @bitCast(@as(u32, sc) << 23);
            var block_sum: f32 = 0.0;
            for (0..32) |j| {
                block_sum += e4m3(wb[j]) * xb[j];
            }
            sum += block_sum * s;
        } else {
            for (0..32) |j| {
                sum += mxWeight(wb[j], sc) * xb[j];
            }
        }
    }
    return sum;
}

inline fn ink2Act(gate_dot: f32, up_dot: f32) f32 {
    const gate = roundBf16(gate_dot);
    const up = roundBf16(up_dot);
    const left = inkCap(gate, 4.0) * (1.0 / (1.0 + @exp(-gate)));
    return roundBf16(left * inkCap(up, 25.0));
}

pub const Nvfp4ExpertTask = struct {
    w13: [*]const u8,
    s13: [*]const u8,
    w2: [*]const u8,
    s2: [*]const u8,
    phi13: f32,
    phi2: f32,
};

/// Runs 8 NVFP4 experts in parallel across the worker pool and combines them with `weights[8]`.
pub fn runNvfp4Experts(
    pool: *Pool,
    tasks: *const [8]Nvfp4ExpertTask,
    weights: *const [8]f32,
    x_f32: *const [H]f32,
    out_bf16: *[H]u16,
    expert_outs: *[8][H]u16,
) void {
    const Ctx = struct {
        tasks: *const [8]Nvfp4ExpertTask,
        x: *const [H]f32,
        outs: *[8][H]u16,
    };
    var ctx = Ctx{ .tasks = tasks, .x = x_f32, .outs = expert_outs };
    pool.run(&ctx, struct {
        fn work(raw: *anyopaque, wid: usize, nw: usize) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            var mid: [INTER]f32 = undefined;
            var e: usize = wid;
            while (e < 8) : (e += nw) {
                const t = c.tasks[e];
                // w13: [2*INTER, H] interleaved (row 2*j = gate, row 2*j+1 = up)
                for (0..INTER) |j| {
                    const g_row = 2 * j;
                    const u_row = 2 * j + 1;
                    const g_dot = dotNvfp4Row(t.w13 + g_row * (H / 2), t.s13 + g_row * (H / 16), c.x, t.phi13, H);
                    const u_dot = dotNvfp4Row(t.w13 + u_row * (H / 2), t.s13 + u_row * (H / 16), c.x, t.phi13, H);
                    mid[j] = ink2Act(g_dot, u_dot);
                }
                // w2: [H, INTER]
                for (0..H) |row| {
                    const dot = dotNvfp4Row(t.w2 + row * (INTER / 2), t.s2 + row * (INTER / 16), &mid, t.phi2, INTER);
                    c.outs[e][row] = f32ToBf16(dot);
                }
            }
        }
    }.work);

    for (0..H) |d| {
        var acc: f32 = 0.0;
        inline for (0..8) |e| {
            acc += weights[e] * bf16ToF32(expert_outs[e][d]);
        }
        out_bf16[d] = f32ToBf16(acc);
    }
}

pub const Mxfp8ExpertTask = struct {
    w13: [*]const u8,
    s13: [*]const u8,
    w2: [*]const u8,
    s2: [*]const u8,
};

/// Runs 8 MXFP8 experts in parallel across the worker pool and combines them with `weights[8]`.
pub fn runMxfp8Experts(
    pool: *Pool,
    tasks: *const [8]Mxfp8ExpertTask,
    weights: *const [8]f32,
    x_f32: *const [H]f32,
    out_bf16: *[H]u16,
    expert_outs: *[8][H]u16,
) void {
    const Ctx = struct {
        tasks: *const [8]Mxfp8ExpertTask,
        x: *const [H]f32,
        outs: *[8][H]u16,
    };
    var ctx = Ctx{ .tasks = tasks, .x = x_f32, .outs = expert_outs };
    pool.run(&ctx, struct {
        fn work(raw: *anyopaque, wid: usize, nw: usize) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            var mid: [INTER]f32 = undefined;
            var e: usize = wid;
            while (e < 8) : (e += nw) {
                const t = c.tasks[e];
                for (0..INTER) |j| {
                    const g_row = 2 * j;
                    const u_row = 2 * j + 1;
                    const g_dot = dotMxfp8Row(t.w13 + g_row * H, t.s13 + g_row * (H / 32), c.x, H);
                    const u_dot = dotMxfp8Row(t.w13 + u_row * H, t.s13 + u_row * (H / 32), c.x, H);
                    mid[j] = ink2Act(g_dot, u_dot);
                }
                for (0..H) |row| {
                    const dot = dotMxfp8Row(t.w2 + row * INTER, t.s2 + row * (INTER / 32), &mid, INTER);
                    c.outs[e][row] = f32ToBf16(dot);
                }
            }
        }
    }.work);

    for (0..H) |d| {
        var acc: f32 = 0.0;
        inline for (0..8) |e| {
            acc += weights[e] * bf16ToF32(expert_outs[e][d]);
        }
        out_bf16[d] = f32ToBf16(acc);
    }
}
