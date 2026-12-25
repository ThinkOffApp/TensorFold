// Synchronous checkpoints at completed Vulkan submission boundaries.
// Only the active bank is live. The MTP head is never run on the decision path.
const std = @import("std");
pub const limit = 240;
pub const State = struct {
    data: []u8 = &.{},
    full: bool = false,
    used: usize = 0,
    pos: u32 = 0,
    bank: u32 = 0,
    mtp: u32 = 0,
    tail: [2]u32 = undefined,
    ids: [4096]u32 = undefined,
    len: u32 = 0,

    pub fn free(self: *State) void {
        if (self.data.len > 0) std.heap.c_allocator.free(self.data);
        self.* = .{};
    }
    pub fn matches(self: *const State, ids: []const u32) bool {
        return self.len != 0 and self.len == ids.len and std.mem.eql(u32, self.ids[0..self.len], ids);
    }
    const Mode = enum { size, save, restore };
    fn part(self: *State, comptime mode: Mode, buf: []u8) void {
        const offset = self.used;
        self.used += buf.len;
        switch (mode) {
            .size => {},
            .save => @memcpy(self.data[offset..self.used], buf),
            .restore => @memcpy(buf, self.data[offset..self.used]),
        }
    }
    fn walk(self: *State, e: anytype, comptime mode: Mode) void {
        self.used = 0;
        if (self.pos == 0) return;
        const banks: usize = if (e.has_mtp) 2 else 1;
        // Decisions can overwrite at most limit prompt tokens, eight prefix
        // advances and one speculative sibling. Later chat KV stays in place.
        const kv_bytes: usize = @as(usize, if (self.full) self.pos else @min(self.pos, limit + 9)) * e.NKV * e.HD * 2;
        for (&e.layers) |*l| {
            if (l.b_state) |b| {
                const size = b.len / banks;
                self.part(mode, b.ptr[size * self.bank ..][0..size]);
            }
            if (l.b_conv) |b| {
                const size = b.len / banks;
                self.part(mode, b.ptr[size * self.bank ..][0..size]);
            }
            if (l.lab_k) |b| self.part(mode, b.ptr[0..kv_bytes]);
            if (l.lab_v) |b| self.part(mode, b.ptr[0..kv_bytes]);
        }
        if (self.full) {
            const m = e.mtp.?;
            self.part(mode, m.kc.ptr[0..kv_bytes]);
            self.part(mode, m.vc.ptr[0..kv_bytes]);
            self.part(mode, m.b_saved_h.ptr[0..m.b_saved_h.len]);
        }
        const n = e.b_ple_tail.len / banks;
        self.part(mode, e.b_ple_tail.ptr[n * self.bank ..][0..n]);
    }
    pub fn fullBytes(e: anytype) usize {
        var probe: State = .{ .full = true, .pos = e.pos, .bank = e.cur_bank };
        probe.walk(e, .size);
        return probe.used;
    }
    pub fn save(self: *State, e: anytype) !void {
        self.len = 0;
        self.pos = e.pos;
        self.bank = e.cur_bank;
        self.mtp = e.mtp_pos;
        self.tail = e.ple_tail_toks;
        self.walk(e, .size);
        if (self.data.len < self.used) {
            const new = try std.heap.c_allocator.alloc(u8, self.used);
            if (self.data.len > 0) std.heap.c_allocator.free(self.data);
            self.data = new;
        }
        self.walk(e, .save);
        self.len = e.stepped_len;
        @memcpy(self.ids[0..self.len], e.stepped_ids[0..self.len]);
    }
    pub fn restore(self: *State, e: anytype) void {
        if (self.pos == 0) {
            e.reset();
            return;
        }
        self.walk(e, .restore);
        e.ec.stage_count = 0;
        e.pos = self.pos;
        e.cur_bank = self.bank;
        e.mtp_pos = self.mtp;
        e.ple_tail_toks = self.tail;
        e.stepped_len = self.len;
        @memcpy(e.stepped_ids[0..self.len], self.ids[0..self.len]);
    }
};
