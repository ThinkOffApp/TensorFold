const std = @import("std");

// Combine rank with score margin above each lane's eighth-place cutoff.
// Only the existing predicted candidates can move. Exact ties stay stable.
pub const Rank = struct {
    scores: [256]f32 = @splat(0),
    pub fn add(self: *Rank, picks: []const u32, logits: []const f32) void {
        if (picks.len != 8 or logits.len != 256) return;
        for (picks) |id| if (id >= 256 or !std.math.isFinite(logits[id])) return;
        const cutoff = logits[picks[7]];
        const span = @max(0.000001, logits[picks[0]] - cutoff);
        for (picks, 0..) |id, i| {
            const rank: f32 = @floatFromInt(8 - i);
            self.scores[id] += rank / 8.0 + (logits[id] - cutoff) / span;
        }
    }
    pub fn order(self: *const Rank, ids: []u32) bool {
        for (ids) |id| if (id >= 256) return false;
        var changed = false;
        for (ids, 0..) |id, i| {
            var pos = i;
            while (pos > 0 and self.scores[ids[pos - 1]] < self.scores[id]) : (pos -= 1) {
                ids[pos] = ids[pos - 1];
                changed = true;
            }
            ids[pos] = id;
        }
        return changed;
    }
};

const Counts = struct {
    samples: usize = 0,
    idle: usize = 0,
    equal: usize = 0,
    hash: u64 = 0,
    fn record(self: *Counts, before: []const u16, after: []const u16) void {
        var n: usize = 0;
        for (before, after) |a, b| n += @intFromBool(a == b);
        self.samples += 1;
        self.equal += n;
        self.idle += @intFromBool(n == before.len);
        self.hash = std.hash.Wyhash.hash(self.hash, std.mem.sliceAsBytes(after));
    }
};
pub const Census = struct {
    rows: [40][2][4]Counts = @splat(@splat(@splat(.{}))),
    pub fn sample(self: *Census, layer: usize, stage: usize, before: []const u16, after: []const u16, lanes: usize) void {
        for (0..lanes) |lane| for (0..4) |stream| {
            const start = (lane * 4 + stream) * 2048;
            self.rows[layer][stage][stream].record(before[start..][0..2048], after[start..][0..2048]);
        };
    }
    pub fn report(self: *const Census) void {
        for (&self.rows, 0..) |*layer, l| {
            for (layer, 0..) |stage, k| {
                for (stage, 0..) |r, s| {
                    std.debug.print("LAB_STREAM layer={d} stage={d} stream={d} samples={d} idle={d} equal={d} hash={x}\n", .{ l, k, s, r.samples, r.idle, r.equal, r.hash });
                }
            }
        }
    }
};

test "rank favors a strong single over two weak votes and preserves ties" {
    var rank = Rank{};
    var scores: [256]f32 = @splat(0);
    scores[5] = 3;
    scores[6] = 3;
    rank.add(&.{ 5, 2, 3, 4, 8, 9, 10, 7 }, &scores);
    rank.add(&.{ 6, 12, 13, 14, 18, 19, 20, 7 }, &scores);
    var ids = [_]u32{ 7, 6, 5 };
    try std.testing.expect(rank.order(&ids));
    try std.testing.expectEqualSlices(u32, &.{ 6, 5, 7 }, &ids);
    try std.testing.expect(!rank.order(&ids));
}
test "stream census counts signed zero and ignores unselected lane" {
    var census = Census{};
    const a: [16384]u16 = @splat(0);
    var b = a;
    b[2048] = 0x8000;
    b[8192] = 9;
    census.sample(39, 1, &a, &b, 1);
    try std.testing.expect(census.rows[39][1][0].idle == 1 and census.rows[39][1][1].equal == 2047);
}
