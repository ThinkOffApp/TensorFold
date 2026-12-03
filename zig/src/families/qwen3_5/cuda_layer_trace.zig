//! Synchronous boundary probes for the one-layer test tool; compiled out of served roots.
const root = @import("root");
const E = @import("cuda_engine.zig");
pub const on = @hasDecl(root, "qwen35_layer_trace") and root.qwen35_layer_trace;
pub const Hook = struct {
    ctx: *anyopaque,
    f: *const fn (*anyopaque, *E.Engine, []const u8, u64, usize, usize, bool) anyerror!void,
};
pub var skip_warmup: if (on) bool else void = if (on) false else {};
pub var active: if (on) ?Hook else void = if (on) null else {};
pub inline fn record(e: *E.Engine, name: []const u8, ptr: u64, rows: usize, width: usize, f32_: bool) !void {
    if (on) if (active) |h| try h.f(h.ctx, e, name, ptr, rows, width, f32_);
}
