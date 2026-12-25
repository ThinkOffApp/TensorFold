// Demand-only LRU simulations for relative capacity sensitivity. No weights,
// speculative loads, pinning or interaction with the live LFU eviction policy.
const std = @import("std");
const count = 41 * 256;
const none = count;
const Entry = struct { prev: u16 = none, next: u16 = none, live: bool = false };
const Cache = struct {
    entries: [count]Entry,
    head: u16,
    tail: u16,
    size: u16,
    capacity: u16,
    misses: u32,
    fn init(self: *Cache, capacity: usize) void {
        @memset(&self.entries, .{});
        self.head = none;
        self.tail = none;
        self.size = 0;
        self.capacity = @intCast(@max(1, @min(count, capacity)));
        self.misses = 0;
    }
    fn unlink(self: *Cache, i: u16) void {
        const node = self.entries[i];
        if (node.prev == none) self.head = node.next else self.entries[node.prev].next = node.next;
        if (node.next == none) self.tail = node.prev else self.entries[node.next].prev = node.prev;
        self.entries[i].live = false;
    }
    fn demand(self: *Cache, i: u16) void {
        if (self.head == i) return;
        if (self.entries[i].live) {
            self.unlink(i);
        } else {
            self.misses += 1;
            if (self.size == self.capacity) self.unlink(self.tail) else self.size += 1;
        }
        self.entries[i] = .{ .next = self.head, .live = true };
        if (self.head != none) self.entries[self.head].prev = i else self.tail = i;
        self.head = i;
    }
};
pub const Trace = struct {
    // The upper bit marks a demand miss. Emit after scoring, outside native_us.
    keys: [32768]u16,
    issued: u32,
    used: u32,
    pending: [4]usize,
    queued: usize,
    pf_ns: u64,
    chunk_sent: u32,
    chunk_used: u32,
    chunk_ns: u64,
    models: [3]Cache,
    refs: u32,
    pub fn predict(self: *Trace, key: usize) void {
        self.pending[self.queued] = key;
        self.queued += 1;
        self.issued += 1;
    }
    pub fn init(self: *Trace, per_slot: usize) void {
        for (&self.models, [_]usize{ 512, 1024, 2048 }) |*m, mb| m.init(mb * 1024 * 1024 / per_slot);
        self.begin();
    }
    pub fn begin(self: *Trace) void {
        self.chunk_sent = 0;
        self.chunk_used = 0;
        self.chunk_ns = 0;
        self.issued = 0;
        self.used = 0;
        self.queued = 0;
        self.pf_ns = 0;
        self.refs = 0;
        for (&self.models) |*m| m.misses = 0;
    }
    pub fn visit(self: *Trace, layer: usize, ids: []const u32) void {
        for (ids) |id| {
            const key = layer * 256 + id;
            if (key >= count) continue;
            if (self.refs < self.keys.len) self.keys[self.refs] = @intCast(key);
            self.refs += 1;
            for (&self.models) |*m| m.demand(@intCast(key));
        }
    }
};
test "demand replay separates capacity misses from repeated keys" {
    var t: Trace = undefined;
    t.init(256 * 1024 * 1024);
    t.visit(0, &.{ 0, 1, 0, 2, 1 });
    t.visit(1, &.{0});
    try std.testing.expect(t.refs == 6 and t.models[0].misses == 5 and t.models[1].misses == 4);
    t.begin();
    t.visit(0, &.{0});
    try std.testing.expect(t.refs == 1 and t.models[0].misses == 1 and t.models[1].misses == 0);
}
