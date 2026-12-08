//! TF_QWEN4_EXPERT_TRACE=PATH (diagnostic; off unless set): the routing trace of the expert cache, one line per
//! routed layer's demand, `D layer rows id...` (rows x top_k expert ids in route order; an id the demand had to read,
//! a cache miss, carries a `!`; any other was resident or read ahead: a hit), and one per read-ahead request,
//! `F layer rows id...` (the predicted ids, best first; one whose read the forecast queued carries a `!`: it was
//! within the read-ahead width and not resident). A decode token is the run of rows=1 demands from layer 0 to the last.
const std = @import("std");

var file: ?*std.c.FILE = null;
var checked = false;
extern "c" fn fflush(?*std.c.FILE) c_int;

/// TF_QWEN4_EXPERT_CACHE_STATS=N (diagnostic): the cache reports its counters every N demands; 0 or unset: at close.
pub fn statsEvery() usize {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_CACHE_STATS") orelse return 0;
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0;
}

pub fn on() bool {
    if (!checked) {
        checked = true;
        if (std.c.getenv("TF_QWEN4_EXPERT_TRACE")) |path| file = std.c.fopen(path, "w");
    }
    return file != null;
}

/// `missed`: the read tickets of the demand or of the forecast (`.ticket.key` = `base` + id).
pub fn write(kind: u8, layer: usize, base: usize, picks: []const u32, rows: usize, stride: usize, topk: usize, missed: anytype) void {
    const f = file orelse return;
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    w.print("{c} {d} {d}", .{ kind, layer, rows }) catch return;
    for (0..rows) |r| for (picks[r * stride ..][0..topk]) |id| {
        if (w.end + 16 > buf.len) {
            _ = std.c.fwrite(&buf, 1, w.end, f);
            w.end = 0;
        }
        const miss = for (missed) |job| {
            if (job.ticket.key == base + id) break true;
        } else false;
        w.print(" {d}{s}", .{ id, if (miss) "!" else "" }) catch return;
    };
    w.writeByte('\n') catch return;
    _ = std.c.fwrite(&buf, 1, w.end, f);
    _ = fflush(f);
}
