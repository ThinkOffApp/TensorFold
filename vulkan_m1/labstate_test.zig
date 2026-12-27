const std = @import("std");
const State = @import("labstate.zig").State;
const Buf = struct { ptr: [*]u8, len: usize };
const Layer = struct { b_state: ?Buf, b_conv: ?Buf, lab_k: ?Buf, lab_v: ?Buf };
const Mock = struct {
    has_mtp: bool = true,
    cur_bank: u32 = 1,
    pos: u32 = 3,
    mtp_pos: u32 = 2,
    NKV: u32 = 1,
    HD: u32 = 1,
    ple_tail_toks: [2]u32 = .{ 3, 7 },
    stepped_ids: [3]u32 = .{ 1, 2, 3 },
    stepped_len: u32 = 3,
    ec: struct { stage_count: u32 = 2 } = .{},
    layers: [1]Layer,
    mtp: ?struct { kc: Buf, vc: Buf, b_saved_h: Buf } = null,
    b_ple_tail: Buf,
    pub fn reset(self: *Mock) void {
        self.pos = 0;
    }
};

const SnapshotBuf = struct { ptr: [*]u8, len: usize };
const SnapshotLayer = struct { b_state: ?SnapshotBuf, b_conv: ?SnapshotBuf, lab_k: ?SnapshotBuf, lab_v: ?SnapshotBuf };
const SnapshotMtp = struct { kc: SnapshotBuf, vc: SnapshotBuf, b_saved_h: SnapshotBuf };
const SnapshotMock = struct {
    has_mtp: bool = true,
    MAX_CTX: u32 = 4,
    cur_bank: u32 = 1,
    pos: u32 = 3,
    mtp_pos: u32 = 2,
    NKV: u32 = 1,
    HD: u32 = 1,
    ple_tail_toks: [2]u32 = .{ 3, 7 },
    stepped_ids: [16]u32 = .{ 11, 12, 13 } ++ @as([13]u32, @splat(0)),
    stepped_len: u32 = 3,
    ec: struct { stage_count: u32 = 2 } = .{},
    layers: [1]SnapshotLayer,
    mtp: ?SnapshotMtp,
    b_ple_tail: SnapshotBuf,
    pub fn reset(self: *SnapshotMock) void {
        self.pos = 0;
    }
};

fn snapshotBuf(bytes: []u8) SnapshotBuf {
    return .{ .ptr = bytes.ptr, .len = bytes.len };
}

test "a second prefix and changes to shared scratch cannot corrupt the chat" {
    var memory: [40]u8 = undefined;
    for (&memory, 0..) |*p, i| p.* = @intCast(i);
    const b = struct {
        fn at(p: [*]u8) Buf {
            return .{ .ptr = p, .len = 8 };
        }
    }.at;
    var m = Mock{ .layers = .{.{ .b_state = b(&memory), .b_conv = b(memory[8..].ptr), .lab_k = b(memory[16..].ptr), .lab_v = b(memory[24..].ptr) }}, .b_ple_tail = b(memory[32..].ptr) };
    var chat = State{};
    defer chat.free();
    var prefix = State{};
    defer prefix.free();
    try chat.save(&m);
    try std.testing.expect(chat.used == 24 and chat.matches(&.{ 1, 2, 3 }) and !chat.matches(&.{ 1, 3, 2 }));
    @memset(&memory, 55);
    m.cur_bank = 0;
    m.pos = 2;
    m.mtp_pos = 0;
    m.stepped_len = 2;
    m.stepped_ids[0] = 9;
    m.ple_tail_toks = .{ 8, 8 };
    try prefix.save(&m);
    @memset(&memory, 0);
    chat.restore(&m);
    try std.testing.expect(m.cur_bank == 1 and m.pos == 3 and m.stepped_ids[0] == 1 and m.mtp_pos == 2 and m.ple_tail_toks[0] == 3 and m.ec.stage_count == 0);
    for (memory, 0..) |v, i| {
        const live = if (i >= 16 and i < 32) i % 8 < 6 else i % 8 >= 4;
        try std.testing.expect(v == if (live) i else 0);
    }
    prefix.restore(&m);
    try std.testing.expect(m.cur_bank == 0 and m.pos == 2 and m.stepped_ids[0] == 9 and m.mtp_pos == 0 and m.ple_tail_toks[0] == 8);
    try std.testing.expect(memory[0] == 55 and memory[4] == 4 and memory[19] == 55 and memory[20] == 20);
}

test "full KV snapshot streams to and restores from a file descriptor" {
    var state_bytes: [16]u8 = undefined;
    var conv_bytes: [16]u8 = undefined;
    var key_bytes: [8]u8 = undefined;
    var value_bytes: [8]u8 = undefined;
    var mtp_key: [8]u8 = undefined;
    var mtp_value: [8]u8 = undefined;
    var saved_h: [4]u8 = undefined;
    var ple_tail: [4]u8 = undefined;
    for (&state_bytes, 0..) |*v, i| v.* = @intCast(i + 10);
    for (&conv_bytes, 0..) |*v, i| v.* = @intCast(i + 30);
    for (&key_bytes, 0..) |*v, i| v.* = @intCast(i + 50);
    for (&value_bytes, 0..) |*v, i| v.* = @intCast(i + 70);
    for (&mtp_key, 0..) |*v, i| v.* = @intCast(i + 90);
    for (&mtp_value, 0..) |*v, i| v.* = @intCast(i + 110);
    for (&saved_h, 0..) |*v, i| v.* = @intCast(i + 130);
    for (&ple_tail, 0..) |*v, i| v.* = @intCast(i + 150);

    var engine = SnapshotMock{
        .layers = .{.{
            .b_state = snapshotBuf(&state_bytes),
            .b_conv = snapshotBuf(&conv_bytes),
            .lab_k = snapshotBuf(&key_bytes),
            .lab_v = snapshotBuf(&value_bytes),
        }},
        .mtp = .{ .kc = snapshotBuf(&mtp_key), .vc = snapshotBuf(&mtp_value), .b_saved_h = snapshotBuf(&saved_h) },
        .b_ple_tail = snapshotBuf(&ple_tail),
    };
    var pipe_fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&pipe_fds));
    defer {
        _ = std.c.close(pipe_fds[0]);
        _ = std.c.close(pipe_fds[1]);
    }
    const written = try State.writeSnapshot(&engine, @intCast(pipe_fds[1]));
    _ = std.c.close(pipe_fds[1]);
    pipe_fds[1] = -1;
    try std.testing.expect(written > 64);

    @memset(&state_bytes, 0);
    @memset(&conv_bytes, 0);
    @memset(&key_bytes, 0);
    @memset(&value_bytes, 0);
    @memset(&mtp_key, 0);
    @memset(&mtp_value, 0);
    @memset(&saved_h, 0);
    @memset(&ple_tail, 0);
    engine.pos = 0;
    engine.stepped_len = 0;
    const restored = try State.readSnapshot(&engine, @intCast(pipe_fds[0]));
    try std.testing.expectEqual(written, restored);
    try std.testing.expectEqual(@as(u32, 3), engine.pos);
    try std.testing.expectEqual(@as(u32, 1), engine.cur_bank);
    try std.testing.expectEqual(@as(u32, 2), engine.mtp_pos);
    try std.testing.expectEqual(@as(u32, 0), engine.ec.stage_count);
    try std.testing.expectEqualSlices(u32, &.{ 11, 12, 13 }, engine.stepped_ids[0..3]);
    try std.testing.expectEqualSlices(u8, &.{ 18, 19, 20, 21, 22, 23, 24, 25 }, state_bytes[8..16]);
    try std.testing.expectEqualSlices(u8, &.{ 38, 39, 40, 41, 42, 43, 44, 45 }, conv_bytes[8..16]);
    try std.testing.expectEqualSlices(u8, &.{ 50, 51, 52, 53, 54, 55 }, key_bytes[0..6]);
    try std.testing.expectEqualSlices(u8, &.{ 70, 71, 72, 73, 74, 75 }, value_bytes[0..6]);
    try std.testing.expectEqualSlices(u8, &.{ 90, 91, 92, 93, 94, 95 }, mtp_key[0..6]);
    try std.testing.expectEqualSlices(u8, &.{ 110, 111, 112, 113, 114, 115 }, mtp_value[0..6]);
    try std.testing.expectEqualSlices(u8, &.{ 130, 131, 132, 133 }, saved_h[0..4]);
    try std.testing.expectEqualSlices(u8, &.{ 152, 153 }, ple_tail[2..4]);
}
