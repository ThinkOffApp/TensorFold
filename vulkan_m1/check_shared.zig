const std = @import("std");
const State = @import("labstate.zig").State;
const Buf = struct { ptr: [*]u8, len: usize };
const Layer = struct { b_state: ?Buf, b_conv: ?Buf, lab_k: ?Buf, lab_v: ?Buf };
const Engine = struct {
    has_mtp: bool = true,
    NKV: usize = 1,
    HD: usize = 1,
    layers: [1]Layer,
    b_ple_tail: Buf,
    mtp: ?struct { kc: Buf, vc: Buf, b_saved_h: Buf },
    ec: struct { stage_count: usize = 0 } = .{},
    pos: u32 = 576,
    mtp_pos: u32 = 576,
    cur_bank: u32 = 1,
    ple_tail_toks: [2]u32 = .{ 7, 8 },
    stepped_len: u32 = 576,
    stepped_ids: [4096]u32 = @splat(11),
    pub fn reset(_: *@This()) void {
        unreachable;
    }
};

test "restore active bank, full attention and MTP beyond decision limit" {
    var storage: [8][1200]u8 = undefined;
    var buffers: [8]Buf = undefined;
    for (&storage, 0..) |*b, i| {
        @memset(b, @intCast(i + 1));
        buffers[i] = .{ .ptr = b, .len = b.len };
    }
    var engine = Engine{
        .layers = .{.{ .b_state = buffers[0], .b_conv = buffers[1], .lab_k = buffers[2], .lab_v = buffers[3] }},
        .b_ple_tail = buffers[4],
        .mtp = .{ .kc = buffers[5], .vc = buffers[6], .b_saved_h = buffers[7] },
    };
    var state = State{ .full = true };
    defer state.free();
    try state.save(&engine);
    engine.stepped_ids[200] = 5;
    try std.testing.expect(!state.matches(engine.stepped_ids[0..576]));
    for (&storage) |*b| @memset(b, 0);
    engine.pos = 0;
    engine.mtp_pos = 0;
    engine.cur_bank = 0;
    engine.ec.stage_count = 4;
    state.restore(&engine);
    try std.testing.expect(engine.pos == 576 and engine.mtp_pos == 576 and engine.cur_bank == 1 and engine.ec.stage_count == 0);
    try std.testing.expect(state.matches(engine.stepped_ids[0..576]));
    for (&storage, 0..) |*b, i| {
        try std.testing.expect(b[1151] == i + 1);
        if (i == 0 or i == 1 or i == 4) try std.testing.expect(b[0] == 0);
        if (i == 2 or i == 3 or i == 5 or i == 6) try std.testing.expect(b[1152] == 0);
    }
}

test "pool checks lookahead, chooses longest exact prefix, and trims LRU by bytes" {
    const pool_mod = @import("chat_pool.zig");
    var pool: pool_mod.Pool = .{};
    defer pool.clear();
    pool.configure(512, false);
    try std.testing.expectEqual(512 * pool_mod.mib, pool.budget);
    var storage: [1200]u8 = @splat(42);
    const b = Buf{ .ptr = &storage, .len = storage.len };
    var eng = Engine{
        .layers = .{.{ .b_state = b, .b_conv = b, .lab_k = b, .lab_v = b }},
        .b_ple_tail = b,
        .mtp = .{ .kc = b, .vc = b, .b_saved_h = b },
    };
    const ids = &eng.stepped_ids;
    try std.testing.expect(try pool.insert(&eng, ids));
    const cost = pool.bytes;
    ids[576] = 99;
    try std.testing.expect(pool.lookup(ids) == null);
    ids[576] = 11;
    try std.testing.expect(pool.lookup(ids[0..576]) == null);
    eng.pos = 384;
    eng.stepped_len = 384;
    eng.mtp_pos = 384;
    try std.testing.expect(try pool.insert(&eng, ids));
    try std.testing.expectEqual(576, pool.lookup(ids).?.len);
    ids[500] = 33;
    try std.testing.expectEqual(384, pool.lookup(ids).?.len);
    ids[500] = 11;
    pool.limit(cost, 8);
    try std.testing.expectEqual(384, pool.lookup(ids).?.len);
    try std.testing.expectEqual(1, pool.evictions);
    try std.testing.expect(try pool.insert(&eng, ids));
    try std.testing.expectEqual(1, pool.count);
    ids[0] = 13;
    try std.testing.expect(pool.lookup(ids) == null);
    try std.testing.expect(try pool.insert(&eng, ids));
    try std.testing.expectEqual(2, pool.evictions);
    try std.testing.expect(pool.pressure() > 0);
    pool.configure(512, false);
    try std.testing.expect(pool.count == 0 and pool.bytes == 0 and pool.capacity == 1);
    pool.limit(1, 8);
    try std.testing.expect(!try pool.insert(&eng, ids));
}

test "two switching blocks start cold and the multi-entry arm reuses all six repeats" {
    const pool_mod = @import("chat_pool.zig");
    var pool: pool_mod.Pool = .{};
    defer pool.clear();
    for ([_]usize{ 768, 1024, 2048 }, [_]usize{ 256, 96, 96 }) |experts, expected| {
        pool.configure(experts, false);
        try std.testing.expectEqual(expected * pool_mod.mib, pool.budget);
    }
    var storage: [1200]u8 = @splat(42);
    const b = Buf{ .ptr = &storage, .len = storage.len };
    var eng = Engine{
        .layers = .{.{ .b_state = b, .b_conv = b, .lab_k = b, .lab_v = b }},
        .b_ple_tail = b,
        .mtp = .{ .kc = b, .vc = b, .b_saved_h = b },
    };
    for (0..2) |block| {
        for (0..2) |arm| {
            const multi = arm == block;
            for (0..6) |i| {
                pool.configure(512, !multi or i == 0);
                const key: u8 = @intCast(3 * block + i % 3);
                eng.stepped_ids[0] = key;
                eng.stepped_ids[590] = @intCast(i);
                const ids = &eng.stepped_ids;
                if (pool.lookup(ids)) |snapshot| {
                    try std.testing.expect(multi and i >= 3);
                    storage[0] = 255;
                    snapshot.restore(&eng);
                    try std.testing.expectEqual(key, storage[0]);
                } else {
                    try std.testing.expect(!multi or i < 3);
                    storage[0] = key;
                    try std.testing.expect(try pool.insert(&eng, ids));
                }
                try std.testing.expectEqual(if (multi) @min(i + 1, 3) else @as(usize, 1), pool.count);
            }
        }
    }
    const size = pool.bytes;
    try std.testing.expectEqual(size, pool.pressure());
    pool.configure(512, false);
    try std.testing.expectEqual(96 * pool_mod.mib, pool.budget);
    try std.testing.expect(pool.lookup(&eng.stepped_ids) == null);
}

test "fast readout rolls back only the overwritten window and leaves MTP in place" {
    var storage: [8][1200]u8 = undefined;
    var buffers: [8]Buf = undefined;
    for (&storage, 0..) |*b, i| {
        @memset(b, @intCast(i + 1));
        buffers[i] = .{ .ptr = b, .len = b.len };
    }
    var engine = Engine{
        .layers = .{.{ .b_state = buffers[0], .b_conv = buffers[1], .lab_k = buffers[2], .lab_v = buffers[3] }},
        .b_ple_tail = buffers[4],
        .mtp = .{ .kc = buffers[5], .vc = buffers[6], .b_saved_h = buffers[7] },
    };
    for ([_]u32{ 128, 576 }) |pos| {
        engine.pos = pos;
        engine.stepped_len = pos;
        engine.mtp_pos = pos;
        var chat = State{};
        defer chat.free();
        try chat.save(&engine);
        const touched: usize = 2 * @as(usize, @min(pos, 249));
        try std.testing.expectEqual(3 * 600 + 2 * touched, chat.used);
        for ([_]usize{ 0, 1, 4 }) |i| @memset(storage[i][600..], 0);
        for ([_]usize{ 2, 3 }) |i| @memset(storage[i][0..touched], 0);
        engine.cur_bank = 0;
        engine.stepped_ids[0] = 1234;
        engine.pos = 59;
        engine.mtp_pos = 0;
        engine.stepped_len = 59;
        chat.restore(&engine);
        try std.testing.expect(engine.pos == pos and engine.mtp_pos == pos and engine.stepped_len == pos);
        try std.testing.expect(engine.cur_bank == 1 and engine.stepped_ids[0] == 11);
        for (&storage, 0..) |*b, i| for (b) |x| try std.testing.expectEqual(i + 1, x);
    }
}
