const std = @import("std");
// Lab 17 pooled attention equality >=99%, indexed from zero.
pub fn mask(layer: usize) u32 {
    return switch (layer) {
        0 => 7,
        1, 33 => 4,
        6 => 12,
        16, 17, 24 => 1,
        18, 21, 22, 25 => 8,
        else => 0,
    };
}
pub fn chatPolicy(mode: []const u8) ?u8 {
    if (std.mem.eql(u8, mode, "adaptive")) return 18;
    if (std.mem.eql(u8, mode, "performance")) return 16;
    if (std.mem.eql(u8, mode, "fidelity")) return 19;
    return null;
}
test "chat modes never select residual suppression" {
    try std.testing.expect(chatPolicy("adaptive") == 18);
    try std.testing.expect(chatPolicy("performance") == 16);
    try std.testing.expect(chatPolicy("fidelity") == 19);
    try std.testing.expect(chatPolicy("0") == null and chatPolicy("1") == null);
}
pub const Stats = struct {
    measure: bool = true,
    lanes: usize = 0,
    kept: usize = 0,
    swaps: usize = 0,
    route: u64 = 0,
    pub fn select(self: *Stats, arm: u8, ids: []u32, w: []f32, logits: []const f32, slots: []const i32) usize {
        var n: usize = switch (arm) {
            15 => 6,
            16 => 4,
            else => 8,
        };
        if (arm == 18) {
            var sum: f32 = 0;
            for (w[0..8], 0..) |x, i| {
                sum += x;
                if (i >= 3 and sum >= 0.85) {
                    n = i + 1;
                    break;
                }
            }
        }
        var changed = false;
        if (arm == 17) {
            for (6..8) |i| {
                const old = ids[i];
                if (slots[old] >= 0) continue;
                var best: ?u32 = null;
                for (slots, 0..) |slot, k| {
                    if (slot < 0 or logits[k] < logits[old] - 0.5 or (best != null and logits[k] <= logits[best.?])) continue;
                    if (std.mem.indexOfScalar(u32, ids[0..8], @intCast(k)) == null) best = @intCast(k);
                }
                if (best) |alt| {
                    ids[i] = alt;
                    w[i] *= @exp(logits[alt] - logits[old]);
                    changed = true;
                    self.swaps += 1;
                }
            }
        }
        if (n < 8 or changed) {
            var sum: f32 = 0;
            for (w[0..n]) |x| sum += x;
            for (w[0..n]) |*x| x.* /= sum;
            @memset(w[n..8], 0);
        }
        if (!self.measure) return n;
        self.lanes += 1;
        self.kept += n;
        self.route = std.hash.Wyhash.hash(self.route, std.mem.sliceAsBytes(ids[0..n]));
        return n;
    }
};
test "masks and expert invariants" {
    var bits: usize = 0;
    for (0..40) |l| bits += @popCount(mask(l));
    try std.testing.expect(bits == 14);
    var s = Stats{};
    var slots: [256]i32 = @splat(-1);
    slots[9] = 0;
    slots[10] = 1;
    var logits: [256]f32 = @splat(0);
    logits[10] = -1;
    for (8..19) |arm| {
        var ids = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        var w = [_]f32{ 0.4, 0.2, 0.15, 0.06, 0.05, 0.05, 0.05, 0.04, 0.7 };
        const n = s.select(@intCast(arm), &ids, &w, &logits, &slots);
        try std.testing.expect(n == switch (arm) {
            15 => @as(usize, 6),
            16 => 4,
            18 => 5,
            else => 8,
        });
        var total: f32 = 0;
        for (w[0..8], 0..) |x, i| {
            total += x;
            try std.testing.expect((i < n) == (x > 0));
        }
        try std.testing.expect(@abs(total - 1) < 0.00001 and w[8] == 0.7);
        if (arm == 17) try std.testing.expect(ids[6] == 9 and ids[7] == 7 and s.swaps == 1);
    }
}
