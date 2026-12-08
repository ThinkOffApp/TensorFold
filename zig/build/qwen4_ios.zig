//! `compile-qwen4-ios`: the routed Qwen4 Metal engine (open, forward, bounded expert cache, uncached F_NOCACHE
//! reads) compiled for aarch64-ios as an object; the shared lane host is not part of it. Compile only: no link, no shaders, no device deploy.
const std = @import("std");
const metal_build = @import("metal_targets.zig");

pub fn steps(b: *std.Build, draft_ids: *std.Build.Module) void {
    if (b.graph.host.result.os.tag != .macos) return;
    const target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .ios, .os_version_min = .{ .semver = .{ .major = 17, .minor = 0, .patch = 0 } } });
    const optimize = b.option(std.builtin.OptimizeMode, "ios-optimize", "compile-qwen4-ios optimize mode (default fast)") orelse .fast;
    const m = metal_build.metalEngineModules(b, target, optimize, draft_ids);
    // Object-only: no Apple SDK link inputs, no packed shaders.
    m.metal.frameworks.clearRetainingCapacity();
    m.metal.link_objects.clearRetainingCapacity();
    m.sources.addImport("nemotron_packed_metallib", metal_build.embedded(b, b.addWriteFiles().add("qwen4-ios-no-shaders.metallib", ""), "nemotron_packed.metallib"));
    const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_ios_compile.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = m.metal }, .{ .name = "tensorfold", .module = m.engine } } });
    @import("qwen4.zig").metalNative(b, target, root);
    const object = b.addObject(.{ .name = "qwen4-ios", .root_module = root });
    b.step("compile-qwen4-ios", "Compile the routed Qwen4 Metal path with the expert cache for aarch64-ios (object only)").dependOn(&b.addInstallArtifact(object, .{ .dest_dir = .{ .override = .{ .custom = "ios" } } }).step);
}
