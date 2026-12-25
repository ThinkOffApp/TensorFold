const std = @import("std");

pub fn residentFirst(ids: []u32, slots: anytype) void {
    var temp: [256]u32 = undefined;
    var n: usize = 0;
    for ([_]bool{ true, false }) |resident| {
        for (ids) |id| {
            if ((slots[id] >= 0) == resident) {
                temp[n] = id;
                n += 1;
            }
        }
    }
    @memcpy(ids, temp[0..n]);
}

test "stable order of hits and confirmed misses, all residency patterns" {
    for (0..256) |mask| {
        var slots: [8]i32 = undefined;
        var ids = [_]u32{ 5, 2, 7, 3, 6, 4, 0, 1 };
        const orig = ids;
        for (&slots, 0..) |*s, i| s.* = if ((mask >> @intCast(i)) & 1 != 0) 0 else -1;
        residentFirst(&ids, &slots);
        var hit: usize = 0;
        var miss: usize = @popCount(mask);
        for (orig) |id| {
            const p = if (slots[id] >= 0) &hit else &miss;
            try std.testing.expectEqual(id, ids[p.*]);
            p.* += 1;
        }
    }
}
