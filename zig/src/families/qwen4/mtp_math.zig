//! Host arithmetic of the MTP head's measuring path: fp32 over the checkpoint's BF16 words as they are stored, so
//! the head needs no converted copy of its 1.7 GB. Not a device contract: nothing here rounds to BF16 between
//! steps as a device kernel would, the measuring path only has to pick the token the reference head picks.
const std = @import("std");

const lanes = 16;
const Fv = @Vector(lanes, f32);

pub fn bf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// The fp32 value of the BF16 word `i` of little-endian `w` (a mapped tensor: no alignment is promised).
pub fn at(w: []const u8, i: usize) f32 {
    return bf16(std.mem.readInt(u16, w[2 * i ..][0..2], .little));
}

inline fn widen(p: [*]const u8) Fv {
    const words: @Vector(lanes, u16) = @bitCast(p[0 .. 2 * lanes].*);
    return @bitCast(@as(@Vector(lanes, u32), words) << @splat(16));
}

/// Sum of w[i] * x[i] over BF16 `w` (2 bytes a word) and fp32 `x`.
pub fn dot(w: []const u8, x: []const f32) f32 {
    std.debug.assert(w.len == 2 * x.len);
    var acc: [4]Fv = @splat(@splat(0));
    var i: usize = 0;
    while (i + 4 * lanes <= x.len) : (i += 4 * lanes) {
        inline for (0..4) |j| {
            const xv: Fv = x[i + j * lanes ..][0..lanes].*;
            acc[j] = @mulAdd(Fv, widen(w.ptr + 2 * (i + j * lanes)), xv, acc[j]);
        }
    }
    var s = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
    while (i < x.len) : (i += 1) s += at(w, i) * x[i];
    return s;
}

/// y = W x for row-major BF16 `w` [y.len, x.len].
pub fn matvec(w: []const u8, x: []const f32, y: []f32) void {
    const row = 2 * x.len;
    std.debug.assert(w.len == row * y.len);
    for (y, 0..) |*v, r| v.* = dot(w[r * row ..][0..row], x);
}

/// The checkpoint's centred RMS norm over all of `x`: x * rsqrt(mean(x^2) + eps) * (1 + gamma), gamma BF16.
pub fn rmsNorm(x: []const f32, gamma: []const u8, eps: f32, out: []f32) void {
    std.debug.assert(gamma.len == 2 * x.len and out.len == x.len);
    var sum: f64 = 0;
    for (x) |v| sum += @as(f64, v) * v;
    const inv: f32 = @floatCast(1.0 / @sqrt(sum / @as(f64, @floatFromInt(x.len)) + eps));
    for (x, out, 0..) |v, *o, i| o.* = v * inv * (1 + at(gamma, i));
}

pub fn sigmoid(v: f32) f32 {
    return 1.0 / (1.0 + @exp(-v));
}

pub fn silu(v: f32) f32 {
    return v * sigmoid(v);
}

/// The `k` largest of `logits`, best first, the lower index on ties (the main model's routing rule).
pub fn topK(logits: []const f32, picks: []u32) void {
    for (picks, 0..) |*pick, n| {
        var best: usize = std.math.maxInt(usize);
        var bv: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, i| {
            if (std.mem.indexOfScalar(u32, picks[0..n], @intCast(i)) != null) continue;
            if (best == std.math.maxInt(usize) or v > bv) {
                bv = v;
                best = i;
            }
        }
        pick.* = @intCast(best);
    }
}

const Best = struct { value: f32 = -std.math.inf(f32), row: usize = std.math.maxInt(usize) };

fn scan(out: *Best, w: []const u8, x: []const f32, first: usize, last: usize) void {
    const row = 2 * x.len;
    var best: Best = .{};
    for (first..last) |r| {
        const v = dot(w[r * row ..][0..row], x);
        if (best.row == std.math.maxInt(usize) or v > best.value) best = .{ .value = v, .row = r };
    }
    out.* = best;
}

/// The row of BF16 `w` [rows, x.len] with the largest product with `x` (the lower row on ties), over up to
/// eight threads: the output head is 248,320 x 2,048 here, half a second on one core.
pub fn argmaxRows(w: []const u8, x: []const f32) u32 {
    const rows = w.len / (2 * x.len);
    const workers = 8;
    var results: [workers]Best = @splat(.{});
    var threads: [workers]?std.Thread = @splat(null);
    const per = (rows + workers - 1) / workers;
    for (1..workers) |t| {
        const first = @min(rows, t * per);
        const last = @min(rows, (t + 1) * per);
        threads[t] = std.Thread.spawn(.{}, scan, .{ &results[t], w, x, first, last }) catch null;
        if (threads[t] == null) scan(&results[t], w, x, first, last);
    }
    scan(&results[0], w, x, 0, @min(rows, per));
    var best: Best = results[0];
    for (1..workers) |t| {
        if (threads[t]) |th| th.join();
        // ranges ascend, so a strictly larger value alone keeps the lower row on ties
        if (results[t].row != std.math.maxInt(usize) and (best.row == std.math.maxInt(usize) or results[t].value > best.value)) best = results[t];
    }
    return @intCast(best.row);
}

test "Qwen4 MTP math: BF16 products, the centred norm and the routing order" {
    const t = std.testing;
    var w: [2 * 70]u8 = undefined;
    var x: [70]f32 = undefined;
    var want: f32 = 0;
    for (&x, 0..) |*v, i| {
        // values a BF16 word holds exactly
        const wv: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.5;
        const word: u16 = @intCast(@as(u32, @bitCast(wv)) >> 16);
        std.mem.writeInt(u16, w[2 * i ..][0..2], word, .little);
        v.* = @floatFromInt(@as(i32, @intCast(i % 5)) - 2);
        want += wv * v.*;
    }
    try t.expectEqual(want, dot(&w, &x));
    var y: [2]f32 = undefined;
    matvec(&w, x[0..35], &y);
    try t.expectEqual(dot(w[0..70], x[0..35]), y[0]);
    try t.expectEqual(dot(w[70..140], x[0..35]), y[1]);
    try t.expectEqual(@as(u32, 1), argmaxRows(&w, x[0..35]) + @intFromBool(y[0] >= y[1]));
    // gamma 0 (scale 1) and gamma -0.5 (scale 0.5) on a vector of rms 2
    const v = [_]f32{ 2, -2, 2, -2 };
    const gamma = [_]u8{ 0, 0, 0, 0, 0x00, 0xbf, 0x00, 0xbf };
    var n: [4]f32 = undefined;
    rmsNorm(&v, &gamma, 0, &n);
    try t.expectApproxEqAbs(@as(f32, 1), n[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, -1), n[1], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.5), n[2], 1e-6);
    try t.expectApproxEqAbs(@as(f32, -0.5), n[3], 1e-6);
    var picks: [3]u32 = undefined;
    topK(&.{ 1, 5, 5, -2, 7 }, &picks);
    try t.expectEqualSlices(u32, &.{ 4, 1, 2 }, &picks);
}
