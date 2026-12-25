// Keep slot indices stable. All arrays retain their original allocation lengths
// for deinit. Rebuild the LRU over the live bank without allocating at pressure.
const std = @import("std");

pub fn retainLow(e: anytype) void {
    const n = e.half_slots;
    for (&e.key_to_slot) |*slot| {
        if (slot.* >= n) slot.* = -1;
    }
    @memset(e.slot_key[n..], -1);
    @memset(e.lru_next[0..], -1);
    @memset(e.lru_prev[0..], -1);
    for (1..n) |i| {
        e.lru_prev[i] = @intCast(i - 1);
        e.lru_next[i - 1] = @intCast(i);
    }
    e.lru_head = 0;
    e.lru_tail = @intCast(n - 1);
    e.slots = n;
}

test "no discarded key or LRU entry survives; retain valid slots and MTP" {
    const Mock = struct {
        half_slots: u32 = 3,
        slots: u32 = 6,
        key_to_slot: [8]i32 = .{ 5, 3, 0, -1, 4, 2, -1, 1 },
        slot_key: [6]i32 = .{ 2, 7, 5, 1, 4, 0 },
        lru_next: [6]i32 = @splat(4),
        lru_prev: [6]i32 = @splat(5),
        lru_head: i32 = 4,
        lru_tail: i32 = 5,
    };
    var e: Mock = .{};
    retainLow(&e);
    try std.testing.expect(e.slots == 3 and e.lru_head == 0 and e.lru_tail == 2);
    try std.testing.expectEqualSlices(i32, &.{ -1, -1, 0, -1, -1, 2, -1, 1 }, &e.key_to_slot);
    try std.testing.expectEqualSlices(i32, &.{ 2, 7, 5, -1, -1, -1 }, &e.slot_key);
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, -1, -1, -1, -1 }, &e.lru_next);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, -1, -1, -1 }, &e.lru_prev);
}
