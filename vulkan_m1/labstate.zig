// Synchronous checkpoints at completed Vulkan submission boundaries.
// Only the active bank is live. The MTP head is never run on the decision path.
const std = @import("std");
pub const limit = 240;
pub const format_version: u32 = 1;
const header_len = 64;

fn writeAll(fd: c_int, bytes: []const u8) !void {
    var at: usize = 0;
    while (at < bytes.len) {
        const n = std.c.write(fd, bytes[at..].ptr, bytes.len - at);
        if (n <= 0) return error.SnapshotWriteFailed;
        at += @intCast(n);
    }
}

fn readAll(fd: c_int, bytes: []u8) !void {
    var at: usize = 0;
    while (at < bytes.len) {
        const n = std.c.read(fd, bytes[at..].ptr, bytes.len - at);
        if (n <= 0) return error.SnapshotReadFailed;
        at += @intCast(n);
    }
}

pub const State = struct {
    data: []u8 = &.{},
    full: bool = false,
    used: usize = 0,
    pos: u32 = 0,
    bank: u32 = 0,
    mtp: u32 = 0,
    tail: [2]u32 = undefined,
    ids: [65536]u32 = undefined,
    len: u32 = 0,

    pub fn free(self: *State) void {
        if (self.data.len > 0) std.heap.c_allocator.free(self.data);
        self.* = .{};
    }
    pub fn matches(self: *const State, ids: []const u32) bool {
        return self.len != 0 and self.len == ids.len and std.mem.eql(u32, self.ids[0..self.len], ids);
    }
    const Mode = enum { size, save, restore, write_fd, read_fd };
    fn part(self: *State, comptime mode: Mode, buf: []u8, fd: ?c_int) !void {
        const offset = self.used;
        self.used += buf.len;
        switch (mode) {
            .size => {},
            .save => @memcpy(self.data[offset..self.used], buf),
            .restore => @memcpy(buf, self.data[offset..self.used]),
            .write_fd => try writeAll(fd orelse return error.MissingSnapshotFd, buf),
            .read_fd => try readAll(fd orelse return error.MissingSnapshotFd, buf),
        }
    }
    fn walk(self: *State, e: anytype, comptime mode: Mode, fd: ?c_int) !void {
        self.used = 0;
        if (self.pos == 0) return;
        const banks: usize = if (e.has_mtp) 2 else 1;
        // Decisions can overwrite at most limit prompt tokens, eight prefix
        // advances and one speculative sibling. Later chat KV stays in place.
        const kv_bytes: usize = @as(usize, if (self.full) self.pos else @min(self.pos, limit + 9)) * e.NKV * e.HD * 2;
        for (&e.layers) |*l| {
            if (l.b_state) |b| {
                const size = b.len / banks;
                try self.part(mode, b.ptr[size * self.bank ..][0..size], fd);
            }
            if (l.b_conv) |b| {
                const size = b.len / banks;
                try self.part(mode, b.ptr[size * self.bank ..][0..size], fd);
            }
            if (l.lab_k) |b| try self.part(mode, b.ptr[0..kv_bytes], fd);
            if (l.lab_v) |b| try self.part(mode, b.ptr[0..kv_bytes], fd);
        }
        if (self.full) {
            const m = e.mtp.?;
            try self.part(mode, m.kc.ptr[0..kv_bytes], fd);
            try self.part(mode, m.vc.ptr[0..kv_bytes], fd);
            try self.part(mode, m.b_saved_h.ptr[0..m.b_saved_h.len], fd);
        }
        const n = e.b_ple_tail.len / banks;
        try self.part(mode, e.b_ple_tail.ptr[n * self.bank ..][0..n], fd);
    }

    fn shape(e: anytype) u64 {
        var hash = std.hash.Wyhash.init(0x54464b56);
        const values = [_]u64{ @intCast(e.MAX_CTX), @intCast(e.NKV), @intCast(e.HD), @intCast(e.layers.len), @intCast(@intFromBool(e.has_mtp)), @intCast(e.b_ple_tail.len) };
        hash.update(std.mem.sliceAsBytes(&values));
        for (&e.layers) |*l| {
            const sizes = [_]u64{
                if (l.b_state) |b| @as(u64, @intCast(b.len)) else 0,
                if (l.b_conv) |b| @as(u64, @intCast(b.len)) else 0,
                if (l.lab_k) |b| @as(u64, @intCast(b.len)) else 0,
                if (l.lab_v) |b| @as(u64, @intCast(b.len)) else 0,
            };
            hash.update(std.mem.sliceAsBytes(&sizes));
        }
        if (e.mtp) |m| {
            const sizes = [_]u64{ @intCast(m.kc.len), @intCast(m.vc.len), @intCast(m.b_saved_h.len) };
            hash.update(std.mem.sliceAsBytes(&sizes));
        }
        return hash.final();
    }

    /// Write a full live session without allocating a second KV-sized heap buffer.
    pub fn writeSnapshot(e: anytype, fd: c_int) !usize {
        if (e.pos == 0 or e.stepped_len == 0) return 0;
        var state: State = .{ .full = true, .pos = e.pos, .bank = e.cur_bank, .mtp = e.mtp_pos,
            .tail = e.ple_tail_toks, .len = e.stepped_len };
        const payload = fullBytes(e);
        var header: [header_len]u8 = @splat(0);
        @memcpy(header[0..8], "TFKV0001");
        std.mem.writeInt(u32, header[8..12], format_version, .little);
        std.mem.writeInt(u32, header[12..16], state.pos, .little);
        std.mem.writeInt(u32, header[16..20], state.bank, .little);
        std.mem.writeInt(u32, header[20..24], state.mtp, .little);
        std.mem.writeInt(u32, header[24..28], state.tail[0], .little);
        std.mem.writeInt(u32, header[28..32], state.tail[1], .little);
        std.mem.writeInt(u32, header[32..36], state.len, .little);
        std.mem.writeInt(u64, header[40..48], shape(e), .little);
        std.mem.writeInt(u64, header[48..56], payload, .little);
        try writeAll(fd, &header);
        try writeAll(fd, std.mem.sliceAsBytes(e.stepped_ids[0..state.len]));
        try state.walk(e, .write_fd, fd);
        return header_len + @as(usize, state.len) * @sizeOf(u32) + state.used;
    }

    /// Restore only into an identical engine layout. Caller validates the token prefix after this succeeds.
    pub fn readSnapshot(e: anytype, fd: c_int) !usize {
        var header: [header_len]u8 = undefined;
        try readAll(fd, &header);
        if (!std.mem.eql(u8, header[0..8], "TFKV0001") or
            std.mem.readInt(u32, header[8..12], .little) != format_version or
            std.mem.readInt(u64, header[40..48], .little) != shape(e)) return error.IncompatibleSnapshot;
        var state: State = .{
            .full = true,
            .pos = std.mem.readInt(u32, header[12..16], .little),
            .bank = std.mem.readInt(u32, header[16..20], .little),
            .mtp = std.mem.readInt(u32, header[20..24], .little),
            .tail = .{ std.mem.readInt(u32, header[24..28], .little), std.mem.readInt(u32, header[28..32], .little) },
            .len = std.mem.readInt(u32, header[32..36], .little),
        };
        const bank_count: u32 = if (e.has_mtp) 2 else 1;
        if (state.pos == 0 or state.pos > e.MAX_CTX or state.mtp > e.MAX_CTX or state.len == 0 or @as(usize, state.len) > state.ids.len or
            state.bank >= bank_count) return error.IncompatibleSnapshot;
        const expected = fullBytesFor(e, state.pos);
        if (std.mem.readInt(u64, header[48..56], .little) != @as(u64, @intCast(expected)))
            return error.IncompatibleSnapshot;
        try readAll(fd, std.mem.sliceAsBytes(state.ids[0..state.len]));
        // read_fd copies directly into the Vulkan engine's mapped buffers.
        try state.walk(e, .read_fd, fd);
        e.ec.stage_count = 0;
        e.pos = state.pos;
        e.cur_bank = state.bank;
        e.mtp_pos = state.mtp;
        e.ple_tail_toks = state.tail;
        e.stepped_len = state.len;
        @memcpy(e.stepped_ids[0..state.len], state.ids[0..state.len]);
        return header_len + @as(usize, state.len) * @sizeOf(u32) + state.used;
    }

    fn fullBytesFor(e: anytype, pos: u32) usize {
        var probe: State = .{ .full = true, .pos = pos, .bank = 0 };
        probe.walk(e, .size, null) catch unreachable;
        return probe.used;
    }
    pub fn fullBytes(e: anytype) usize {
        var probe: State = .{ .full = true, .pos = e.pos, .bank = e.cur_bank };
        probe.walk(e, .size, null) catch unreachable;
        return probe.used;
    }
    pub fn save(self: *State, e: anytype) !void {
        self.len = 0;
        self.pos = e.pos;
        self.bank = e.cur_bank;
        self.mtp = e.mtp_pos;
        self.tail = e.ple_tail_toks;
        try self.walk(e, .size, null);
        if (self.data.len < self.used) {
            const new = try std.heap.c_allocator.alloc(u8, self.used);
            if (self.data.len > 0) std.heap.c_allocator.free(self.data);
            self.data = new;
        }
        try self.walk(e, .save, null);
        self.len = e.stepped_len;
        @memcpy(self.ids[0..self.len], e.stepped_ids[0..self.len]);
    }
    pub fn restore(self: *State, e: anytype) void {
        if (self.pos == 0) {
            e.reset();
            return;
        }
        self.walk(e, .restore, null) catch unreachable;
        e.ec.stage_count = 0;
        e.pos = self.pos;
        e.cur_bank = self.bank;
        e.mtp_pos = self.mtp;
        e.ple_tail_toks = self.tail;
        e.stepped_len = self.len;
        @memcpy(e.stepped_ids[0..self.len], self.ids[0..self.len]);
    }
};
