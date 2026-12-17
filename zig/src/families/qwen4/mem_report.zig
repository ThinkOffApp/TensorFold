//! QWEN4_MEM lines: the process footprint (phys_footprint, what iOS jetsam counts: dirty and compressed pages and
//! the Metal heap, not clean file-backed pages) as each part of the engine is placed. Each line is
//! `QWEN4_MEM <part> <MB>`, the footprint the part added (MiB); `QWEN4_MEM footprint <MB>` is the total so far.
//! Darwin only (elsewhere every reading is 0). TF_QWEN4_MEM_REPORT=0 silences the lines.
const std = @import("std");
const builtin = @import("builtin");

pub fn footprint() u64 {
    if (comptime !builtin.os.tag.isDarwin()) return 0;
    const c = std.c;
    var info: c.task_vm_info_data_t = undefined;
    var count: c.mach_msg_type_number_t = c.TASK.VM.INFO_COUNT;
    if (c.task_info(c.mach_task_self(), c.TASK.VM.INFO, @ptrCast(&info), &count) != 0) return 0;
    return info.phys_footprint;
}

pub fn peak() u64 {
    if (comptime !builtin.os.tag.isDarwin()) return 0;
    const c = std.c;
    var info: c.task_vm_info_data_t = undefined;
    var count: c.mach_msg_type_number_t = c.TASK.VM.INFO_COUNT;
    if (c.task_info(c.mach_task_self(), c.TASK.VM.INFO, @ptrCast(&info), &count) != 0) return 0;
    return @intCast(@max(info.ledger_phys_footprint_peak, 0));
}

pub fn on() bool {
    const v = std.c.getenv("TF_QWEN4_MEM_REPORT") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

pub fn mib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 20);
}

/// Footprint steps: `mark(part)` prints what the footprint grew by since the previous mark.
pub const Steps = struct {
    last: u64,
    pub fn start() Steps {
        return .{ .last = footprint() };
    }
    pub fn mark(s: *Steps, part: []const u8) void {
        const now = footprint();
        if (on()) std.debug.print("QWEN4_MEM {s} {d:.1}\n", .{ part, mib(now) - mib(s.last) });
        s.last = now;
    }
    pub fn total(_: *Steps, part: []const u8) void {
        if (on()) std.debug.print("QWEN4_MEM {s} {d:.1} (peak {d:.1})\n", .{ part, mib(footprint()), mib(peak()) });
    }
};

/// A line for a part whose size is known (bytes it holds on the device), not measured from the footprint.
pub fn size(part: []const u8, bytes: u64) void {
    if (on()) std.debug.print("QWEN4_MEM {s} {d:.1}\n", .{ part, mib(bytes) });
}
