//! Opt-in test-tool snapshots, copied before scratch is reused; absent from served programs.
const std = @import("std");
const mtl = @import("metal");
const Ref = @import("projection.zig").Ref;
const root = @import("root");
pub const on = @hasDecl(root, "qwen27_stages") and root.qwen27_stages;
pub var mixer_layer: if (on) ?usize else void = if (on) null else {};
pub var active: if (on) ?*Trace else void = if (on) null else {};
const Entry = struct { layer: usize, name: []const u8, first: u32, rows: u32, width: u32, dtype: []const u8, file: []const u8 };
const Pending = struct { layer: usize, name: []const u8, rows: u32, width: u32, dtype: []const u8, buffer: mtl.Buffer };

pub const Trace = struct {
    a: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    glue: @import("glue_gpu.zig").Kernels,
    dir: []const u8,
    layers: []const usize,
    pending: std.ArrayList(Pending) = .empty,
    entries: std.ArrayList(Entry) = .empty,

    pub fn deinit(t: *Trace) void {
        for (t.pending.items) |p| p.buffer.deinit();
        t.pending.deinit(t.a);
        for (t.entries.items) |p| t.a.free(p.file);
        t.entries.deinit(t.a);
    }
    pub fn selected(t: *const Trace, layer: usize) bool {
        return std.mem.indexOfScalar(usize, t.layers, layer) != null;
    }
    fn capture(t: *Trace, e: mtl.ComputeEncoder, layer: usize, name: []const u8, x: Ref, rows: u32, width: u32, stride: u32, dtype: []const u8) !void {
        if (!t.selected(layer)) return;
        for (t.pending.items) |p| if (p.layer == layer and std.mem.eql(u8, p.name, name)) return error.DuplicateLayerPlane;
        const bytes: usize = @as(usize, rows) * width * 2;
        const buffer = try t.device.buffer(bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer buffer.deinit();
        try t.glue.unstack(e, x, .{ .buffer = buffer }, .{ .rows = rows, .width = width, .stride = stride, .offset = 0 });
        e.barrier();
        try t.pending.append(t.a, .{ .layer = layer, .name = name, .rows = rows, .width = width, .dtype = dtype, .buffer = buffer });
    }
    /// Called only after the round's command buffers have completed. Every chunk retains its actual position.
    pub fn end(t: *Trace, first: u32) !void {
        try std.Io.Dir.cwd().createDirPath(t.io, t.dir);
        for (t.pending.items) |p| {
            const file = try std.fmt.allocPrint(t.a, "l{d:0>2}.{s}.{d:0>6}.{s}", .{ p.layer, p.name, first, p.dtype });
            errdefer t.a.free(file);
            const path = try std.fmt.allocPrint(t.a, "{s}/{s}", .{ t.dir, file });
            defer t.a.free(path);
            try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = p.buffer.slice(u8, p.buffer.length()) });
            try t.entries.append(t.a, .{ .layer = p.layer, .name = p.name, .first = first, .rows = p.rows, .width = if (std.mem.eql(u8, p.dtype, "f32")) p.width / 2 else p.width, .dtype = p.dtype, .file = file });
        }
        for (t.pending.items) |p| p.buffer.deinit();
        t.pending.clearRetainingCapacity();
    }
    pub fn write(t: *Trace) !void {
        const data = try std.json.Stringify.valueAlloc(t.a, .{ .version = 1, .layout = "row-major; f32 copied as raw pairs of u16", .entries = t.entries.items }, .{});
        defer t.a.free(data);
        const path = try std.fmt.allocPrint(t.a, "{s}/layer-index.json", .{t.dir});
        defer t.a.free(path);
        try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = data });
    }
};
pub inline fn selected(layer: usize) bool {
    if (on) if (active) |t| return t.selected(layer);
    return false;
}
pub inline fn record(e: mtl.ComputeEncoder, layer: usize, name: []const u8, x: Ref, rows: u32, width: u32, stride: u32) !void {
    if (on) if (active) |t| try t.capture(e, layer, name, x, rows, width, stride, "bf16");
}
pub inline fn end(first: u32) !void {
    if (on) if (active) |t| try t.end(first);
}

pub inline fn typed(e: mtl.ComputeEncoder, layer: usize, name: []const u8, x: Ref, rows: u32, width: u32, stride: u32, dtype: []const u8) !void {
    if (on) if (active) |t| {
        const scale: u32 = if (std.mem.eql(u8, dtype, "f32")) 2 else 1;
        try t.capture(e, layer, name, x, rows, width * scale, stride * scale, dtype);
    };
}
pub inline fn here(e: mtl.ComputeEncoder, name: []const u8, x: Ref, rows: u32, width: u32) !void {
    if (on) if (mixer_layer) |layer| try record(e, layer, name, x, rows, width, width);
}
