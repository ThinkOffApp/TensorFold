// One engine owns this pool. All calls run under EngineBridge's device lock.
const std = @import("std");
const State = @import("labstate.zig").State;
const alloc = std.heap.c_allocator;
pub const mib = 1024 * 1024;
const Entry = struct {
    state: State = .{ .full = true },
    next: u32,
    last: u64,
    fn cost(self: *const Entry) usize {
        return @sizeOf(Entry) + self.state.data.len;
    }
};
pub const Pool = struct {
    slots: [8]?*Entry = @splat(null),
    bytes: usize = 0,
    count: usize = 0,
    clock: u64 = 0,
    evictions: usize = 0,
    budget: usize = 0,
    capacity: usize = 1,
    reduced: bool = false,

    pub fn configure(self: *Pool, experts: ?usize, single: bool) void {
        const hot = experts orelse 1024;
        const extra = if (self.reduced or single) 0 else @min(512, 1024 -| hot);
        self.limit(@as(usize, @max(96, extra)) * mib, if (extra == 0) 1 else self.slots.len);
    }
    pub fn limit(self: *Pool, budget: usize, capacity: usize) void {
        self.budget = budget;
        self.capacity = @min(capacity, self.slots.len);
        while (self.count > self.capacity or self.bytes > budget) self.evict();
    }
    fn drop(self: *Pool, i: usize) void {
        const entry = self.slots[i].?;
        self.bytes -= entry.cost();
        self.count -= 1;
        entry.state.free();
        alloc.destroy(entry);
        self.slots[i] = null;
    }
    fn evict(self: *Pool) void {
        var oldest: ?usize = null;
        for (self.slots, 0..) |opt, i| {
            const e = opt orelse continue;
            if (oldest == null or e.last < self.slots[oldest.?].?.last) oldest = i;
        }
        self.drop(oldest.?);
        self.evictions += 1;
    }
    pub fn clear(self: *Pool) void {
        for (self.slots, 0..) |opt, i| if (opt != null) self.drop(i);
    }
    pub fn pressure(self: *Pool) usize {
        const freed = self.bytes;
        self.clear();
        self.reduced = true;
        return freed;
    }
    fn match(e: *const Entry, ids: []const u32) bool {
        const n = e.state.len;
        return n != 0 and n < ids.len and ids[n] == e.next and e.state.matches(ids[0..n]);
    }
    pub fn lookup(self: *Pool, ids: []const u32) ?*State {
        var best: ?*Entry = null;
        for (self.slots) |opt| {
            const e = opt orelse continue;
            if ((best == null or e.state.len > best.?.state.len) and match(e, ids)) best = e;
        }
        const found = best orelse return null;
        self.clock += 1;
        found.last = self.clock;
        return &found.state;
    }
    pub fn insert(self: *Pool, eng: anytype, ids: []const u32) !bool {
        const n = eng.stepped_len;
        if (n == 0 or n >= ids.len or eng.pos != n or eng.mtp_pos != n or self.capacity == 0 or
            !std.mem.eql(u32, ids[0..n], eng.stepped_ids[0..n])) return false;
        const need = State.fullBytes(eng) + @sizeOf(Entry);
        if (need > self.budget) return false;
        // Release victims before allocating, including on an explicit re-seed.
        for (self.slots, 0..) |opt, i| {
            const old = opt orelse continue;
            if (old.state.len == n and match(old, ids)) self.drop(i);
        }
        while (self.count >= self.capacity or self.bytes > self.budget - need) self.evict();
        const e = try alloc.create(Entry);
        errdefer alloc.destroy(e);
        self.clock += 1;
        e.* = .{ .next = ids[n], .last = self.clock };
        try e.state.save(eng);
        std.debug.assert(e.cost() == need);
        for (&self.slots) |*slot| {
            if (slot.* != null) continue;
            slot.* = e;
            self.bytes += need;
            self.count += 1;
            return true;
        }
        unreachable;
    }
};
