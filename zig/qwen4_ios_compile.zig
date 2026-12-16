//! Compile-only root for `zig build compile-qwen4-ios`: the Qwen4 Metal engine (open, forward, close: device weights,
//! the routed forward and the bounded routed-expert cache over uncached F_NOCACHE reads) for aarch64-ios.
//! Never linked or executed here; no device deploy.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);

/// Zig 0.17's std.Io.Threaded does not compile for iOS (its process-replace path reads an fd field that iOS's
/// null-file struct lacks), and std.debug.print reaches it through the default debug Io. An app host supplies its
/// own Io; this compile root routes debug output through the failing Io (prints are dropped).
pub const std_options_debug_io: std.Io = std.Io.failing;

const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, problem: *F.Problem) !G {
        return G.load(a, b, c, problem, .hf);
    }
};

fn openForward(a: std.mem.Allocator, io: std.Io, dir: []const u8, b: *B, o: F.native_admission.Options, items: []const E.Segment) !void {
    var p: F.Problem = .{};
    const e = try E.open(a, io, dir, b, o, &p, Loader{});
    defer e.close() catch {};
    try e.forward(items, E.NoDraw{}, &p);
}

export fn tfQwen4IosCompiled() usize {
    return @intFromPtr(&openForward);
}
