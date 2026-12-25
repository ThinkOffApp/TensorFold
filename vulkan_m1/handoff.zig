// One bounded, non-reentrant interrupt. Only the Vulkan owner touches model state.
const std = @import("std");
const Flag = std.atomic.Value(bool);
pub var parent = Flag.init(false);
pub var child = Flag.init(false);
pub var layer = std.atomic.Value(i32).init(0);
var mutex: std.atomic.Mutex = .unlocked;
var open = false;
var pending = Flag.init(false);
var next: i64 = 0;
var ticket: i64 = 0;
var claimed = false;
var input: [8192]u8 = undefined;
var output: [16384]u8 = undefined;
var n: usize = 0;
var used: usize = 0;

fn lock() void {
    while (!mutex.tryLock()) std.atomic.spinLoopHint();
}
pub fn window(value: bool) void {
    lock();
    defer mutex.unlock();
    open = value;
    if (!value) {
        layer.store(0, .release);
        if (pending.swap(false, .acq_rel)) ticket = 0;
    }
}
pub export fn lf_layer() i32 {
    return layer.load(.acquire);
}
pub export fn lf_offer(bytes: [*]const u8, size: usize) i64 {
    lock();
    defer mutex.unlock();
    if (!open or ticket != 0 or claimed or size == 0 or size > input.len or parent.load(.acquire)) return 0;
    @memcpy(input[0..size], bytes[0..size]);
    n = size;
    next += 1;
    ticket = next;
    used = 0;
    child.store(false, .release);
    pending.store(true, .release);
    return ticket;
}
pub fn take() ?[]const u8 {
    if (!pending.load(.acquire)) return null;
    lock();
    defer mutex.unlock();
    if (!pending.swap(false, .acq_rel)) return null;
    claimed = true;
    return input[0..n];
}
pub fn complete(bytes: []const u8) void {
    lock();
    defer mutex.unlock();
    claimed = false;
    if (ticket == 0 or bytes.len == 0 or bytes.len > output.len) {
        ticket = 0;
        return;
    }
    used = bytes.len;
    @memcpy(output[0..used], bytes);
}
pub export fn lf_poll(id: i64, dst: [*]u8) i32 {
    lock();
    defer mutex.unlock();
    if (id <= 0 or ticket != id) return -1;
    if (used == 0) return 0;
    @memcpy(dst[0..used], output[0..used]);
    ticket = 0;
    return @intCast(used);
}
pub export fn lf_withdraw(id: i64) void {
    lock();
    defer mutex.unlock();
    if (id <= 0 or id != ticket) return;
    ticket = 0;
    pending.store(false, .release);
    if (claimed) child.store(true, .release);
}
test "cancel pending and claimed, late stop, exit, fallback and reply ownership" {
    const expect = std.testing.expect;
    var dst: [16384]u8 = undefined;
    try expect(lf_offer("A", 1) == 0);
    window(true);
    const a = lf_offer("A", 1);
    try expect(a > 0 and lf_offer("B", 1) == 0);
    lf_withdraw(a);
    try expect(take() == null);
    const b = lf_offer("B", 1);
    try expect(take().?[0] == 'B');
    lf_withdraw(b);
    try expect(child.load(.acquire) and !parent.load(.acquire) and lf_offer("C", 1) == 0);
    complete("stale");
    const c = lf_offer("C", 1);
    lf_withdraw(b);
    try expect(take().?[0] == 'C' and !child.load(.acquire) and lf_poll(c, &dst) == 0);
    complete("ok");
    window(false);
    try expect(lf_poll(b, &dst) < 0 and lf_poll(c, &dst) == 2 and std.mem.eql(u8, dst[0..2], "ok"));
    window(true);
    const d = lf_offer("D", 1);
    window(false);
    try expect(lf_poll(d, &dst) < 0 and take() == null);
}
