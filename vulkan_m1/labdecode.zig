// One bit per expert. Only a demand for the same resident copy earns credit.
const std = @import("std");
pub const Stats = struct {
    // One signed byte per (layer, expert). Two unused evictions suppress
    // the next three predictions. A later demand can rehabilitate a key.
    feedback: [41*256]i8 = @splat(0),
    learning: bool = false,
    skipped: u64 = 0,
    probes: u64 = 0,
    pending: std.StaticBitSet(41*256) = .empty,
    layers: u64 = 0,
    limited: u64 = 0,
    reordered: u64 = 0,
    issued: u64 = 0,
    consumed: u64 = 0,
    discarded: u64 = 0,

    pub fn admit(self: *Stats, key: usize) bool {
        const score = self.feedback[key];
        if (score > -2) return true;
        if (score <= -5) {
            self.feedback[key] = -2;
            self.probes += 1;
            return true;
        }
        self.feedback[key] -= 1;
        self.skipped += 1;
        return false;
    }
    pub fn issue(self: *Stats, key: usize) void {
        self.pending.set(key);
        self.issued += 1;
    }
    pub fn retire(self: *Stats, key: usize, used: bool) void {
        if (!self.pending.isSet(key)) {
            if (self.learning and used and self.feedback[key] < -1) self.feedback[key] = -1;
            return;
        }
        if (self.learning) self.feedback[key] = if (used) @min(3,self.feedback[key]+2) else @max(-2,self.feedback[key]-1);
        self.pending.unset(key);
        if (used) self.consumed += 1 else self.discarded += 1;
    }
};
test "prefetch credit stops at eviction and request boundary" {
    var s: Stats = .{};
    s.issue(42);
    s.issue(10239);
    s.retire(42, false);
    s.retire(42, true);
    s.issue(42);
    s.retire(42, true);
    s.retire(42, true);
    try std.testing.expect(s.consumed == 1 and s.discarded == 1 and s.pending.count() == 1 and s.issued == 3);
}

pub fn budget(gate: u8, common: usize, maximum: usize) usize {
    return switch (gate) {
        1 => @min(common, maximum),
        2 => @min(maximum, if (common < 2) @as(usize,1) else if (common < 4) @as(usize,2) else @as(usize,4)),
        else => maximum,
    };
}
test "agreement and overlap budgets" {
    try std.testing.expect(budget(1,0,4)==0 and budget(1,7,4)==4);
    try std.testing.expect(budget(2,0,4)==1 and budget(2,3,4)==2 and budget(2,4,4)==4);
    try std.testing.expect(budget(0,0,2)==2);
}

test "feedback isolates keys and explores after three skips" {
    var s: Stats = .{.learning=true};
    for (0..2) |_| { s.issue(1); s.retire(1,false); }
    for (0..3) |_| try std.testing.expect(!s.admit(1));
    try std.testing.expect(s.admit(257) and s.admit(1) and s.probes==1);
    s.issue(1); s.retire(1,true);
    try std.testing.expect(s.admit(1) and s.feedback[1]==0);
}
