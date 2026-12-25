// Dedicated to the three fixed Qwen4 fixtures. No tensor leaves the device.
const std = @import("std");
pub const width = 2048;
const streams = 4;
const words = width * streams;

pub const Capture = struct {
    key: ?u64 = null,
    before: [2][words]u16 = undefined,
    anchor: [2][words]u16 = undefined,
    ready: [2]bool = .{ false, false },

    pub fn start(self: *Capture, mode: u8, ids: []const u32) !void {
        const key = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids));
        if (mode == 5) {
            self.key = key;
            self.ready = .{ false, false };
        } else if (self.key != key or !self.ready[0] or (ids.len == 96 and !self.ready[1])) return error.MissingHiddenReference;
    }

    pub fn inspect(self: *Capture, mode: u8, lane: usize, after: []const u16, branch: []const u16, inj: []const u16) void {
        if (mode == 5) {
            @memcpy(&self.anchor[lane], after);
            self.ready[lane] = true;
        }
        for (0..streams) |s| {
            const off = s * width;
            const stats = compare(self.before[lane][off..][0..width], branch, inj[s], after[off..][0..width], self.anchor[lane][off..][0..width]);
            std.debug.print("LAB_HIDDEN lane={d} stream={d} gateBits={d} touched={d} roundedAway={d} zeroProduct={d} mismatch={d} bad={d} changed={d} maxAbs={e} rms={e} hash={x}\n", .{
                lane,                              s,                                                                     inj[s], stats.touched, stats.lost, stats.zero, stats.mismatch, stats.bad, stats.changed, stats.peak,
                @sqrt(stats.ss / @as(f64, width)), std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(after[off..][0..width])),
            });
        }
    }
};
fn bf(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}
fn rn(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @intCast((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}
const Stats = struct {
    touched: usize = 0,
    lost: usize = 0,
    zero: usize = 0,
    mismatch: usize = 0,
    bad: usize = 0,
    changed: usize = 0,
    peak: f64 = 0,
    ss: f64 = 0,
};
fn compare(before: []const u16, branch: []const u16, gate: u16, actual: []const u16, anchor: []const u16) Stats {
    @setFloatMode(.strict);
    var ret = Stats{};
    for (before, branch, actual, anchor) |h, b, out, ref| {
        // HC_WB_NORM_M2 round_hf=1 rounds twice, including the product.
        const product = bf(rn(bf(b) * bf(gate)));
        const want = rn(bf(h) + product);
        if (!std.math.isFinite(product) or !std.math.isFinite(bf(want)) or !std.math.isFinite(bf(out)) or !std.math.isFinite(bf(ref))) {
            ret.bad += 1;
            continue;
        }
        if (want != out) ret.mismatch += 1;
        if (out != h) ret.touched += 1;
        if (product == 0) ret.zero += 1 else if (want == h) ret.lost += 1;
        if (ref != out) ret.changed += 1;
        const delta = @as(f64, bf(ref)) - bf(out);
        ret.peak = @max(ret.peak, @abs(delta));
        ret.ss += delta * delta;
    }
    return ret;
}
test "ties to even, suppressed gates, one deliberately bad value" {
    try std.testing.expectEqual(@as(u16, 0x3f80), rn(1.00390625));
    try std.testing.expectEqual(@as(u16, 0x3f82), rn(1.01171875));
    const h = [_]u16{ rn(1), rn(1), rn(1), rn(1) };
    const b = [_]u16{ rn(0), rn(0.00390625), rn(1), rn(1) };
    const out = [_]u16{ rn(1), rn(1), rn(2), rn(1) };
    const r = compare(&h, &b, rn(1), &out, &h);
    try std.testing.expect(r.touched == 1 and r.lost == 1 and r.zero == 1 and r.mismatch == 1);
    try std.testing.expect(r.changed == 1 and r.peak == 1 and r.ss == 1);
    const z = compare(&h, &b, 0, &h, &h);
    try std.testing.expect(z.zero == 4 and z.mismatch == 0 and z.bad == 0);
    try std.testing.expect(compare(&h, &b, 0x7fc0, &h, &h).bad == 4);
}
test "reference belongs to the same fixture and includes both real lanes" {
    var c = Capture{};
    const ids: [96]u32 = @splat(1);
    try c.start(5, &ids);
    c.ready[0] = true;
    try std.testing.expectError(error.MissingHiddenReference, c.start(1, &ids));
    c.ready[1] = true;
    try c.start(1, &ids);
    try std.testing.expectError(error.MissingHiddenReference, c.start(1, ids[0..95]));
}

// Bits 0, 1 and 2 substitute the pair Vulkan QKV, Z and output
// projections. Every cell executes identical shadow dispatches and waits.
pub fn mask(mode: u8) ?u8 {
    return switch (mode) {
        12 => 0,
        6 => 1,
        7 => 2,
        8 => 3,
        2 => 4,
        9 => 5,
        10 => 6,
        11 => 7,
        else => null,
    };
}
test "projection matrix is a full factorial with one sham" {
    var seen: u8 = 0;
    for (0..13) |i| {
        if (mask(@intCast(i))) |m| {
            const bit = @as(u8, 1) << @intCast(m);
            try std.testing.expect(seen & bit == 0);
            seen |= bit;
        }
    }
    try std.testing.expectEqual(@as(u8, 255), seen);
}
