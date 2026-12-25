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
    b_ple_tail: Buf,
    pub fn reset(self: *Mock) void {
        self.pos = 0;
    }
};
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
