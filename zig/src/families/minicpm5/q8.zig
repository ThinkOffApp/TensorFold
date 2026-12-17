//! Symmetric signed Q8 groups: little-endian f32 scale followed by 64 int8 values.
const std = @import("std");
pub fn pack(src: []const u8, dst: []u8) !void {
    if (src.len % 128 != 0 or dst.len != src.len / 128 * 68) return error.Q8ShapeUnsupported;
    for (0..src.len / 128) |g| {
        var values: [64]f32 = undefined;
        var peak: f32 = 0;
        for (&values, 0..) |*v, i| {
            const off = g * 128 + i * 2;
            v.* = @bitCast(@as(u32, std.mem.readInt(u16, src[off..][0..2], .little)) << 16);
            if (!std.math.isFinite(v.*)) return error.Q8NonFiniteWeight;
            peak = @max(peak, @abs(v.*));
        }
        const scale: f32 = if (peak == 0) 0 else peak / 127;
        const out = dst[g * 68 ..][0..68];
        std.mem.writeInt(u32, out[0..4], @bitCast(scale), .little);
        for (values, 0..) |v, i| {
            const q: i8 = if (scale == 0) 0 else @intFromFloat(@max(-127, @min(127, @round(v / scale))));
            out[4 + i] = @bitCast(q);
        }
    }
}

test "Q8 group roundtrip error, signed extrema and zero groups" {
    var src: [256]u8 = @splat(0);
    var quantized: [136]u8 = undefined;
    for (0..64) |i| {
        const v: f32 = @as(f32, @floatFromInt(i)) - 32;
        std.mem.writeInt(u16, src[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little);
    }
    try pack(&src, &quantized);
    const scale: f32 = @bitCast(std.mem.readInt(u32, quantized[0..4], .little));
    try std.testing.expectEqual(@as(i8, -127), @as(i8, @bitCast(quantized[4])));
    for (0..64) |i| {
        const actual = @as(f32, @floatFromInt(@as(i8, @bitCast(quantized[4 + i])))) * scale;
        const want = @as(f32, @floatFromInt(i)) - 32;
        try std.testing.expect(@abs(actual - want) <= scale * 0.501);
    }
    try std.testing.expectEqualSlices(u8, &@as([68]u8, @splat(0)), quantized[68..]);
}

test "Q8 refuses malformed and non-finite weights" {
    var src: [128]u8 = @splat(0);
    var dst: [68]u8 = undefined;
    try std.testing.expectError(error.Q8ShapeUnsupported, pack(src[0..126], &dst));
    std.mem.writeInt(u16, src[0..2], 0x7f80, .little);
    try std.testing.expectError(error.Q8NonFiniteWeight, pack(&src, &dst));
}
