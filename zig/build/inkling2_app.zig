//! Minimal iOS/macOS app host library for Inkling 2 Mini on Metal:
//!   zig build inkling2-app-lib -Dios-zig-lib=DIR   -> zig-out/ios/libtfinkling2.a
//!   zig build inkling2-app-check                   -> zig-out/bin/inkling2-app-check
const std = @import("std");
const metal_build = @import("metal_targets.zig");

fn engine(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, draft_ids: *std.Build.Module, root: []const u8, object_only: bool) *std.Build.Module {
    const m = metal_build.metalEngineModules(b, target, optimize, draft_ids);
    if (object_only) {
        m.metal.frameworks.clearRetainingCapacity();
        m.metal.link_objects.clearRetainingCapacity();
    }
    m.sources.addImport("nemotron_packed_metallib", metal_build.embedded(b, b.addWriteFiles().add("inkling2-app-no-packed.metallib", ""), "nemotron_packed.metallib"));
    const mod = b.createModule(.{
        .root_source_file = b.path(root),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = m.metal },
            .{ .name = "tensorfold", .module = m.engine },
        },
    });
    mod.addImport("tokenizer", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    mod.addImport("template", b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    return mod;
}

pub fn steps(b: *std.Build, draft_ids: *std.Build.Module) void {
    if (b.graph.host.result.os.tag != .macos) return;
    const ios_lib = b.option([]const u8, "inkling2-ios-zig-lib", "Zig lib dir with the iOS Io.Threaded fix (tools/ios/zig_lib_ios.sh), for inkling2-app-lib");
    const ios = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .ios, .os_version_min = .{ .semver = .{ .major = 17, .minor = 0, .patch = 0 } } });
    const lib = b.addLibrary(.{ .name = "tfinkling2", .linkage = .static, .root_module = engine(b, ios, .fast, draft_ids, "zig/inkling2_app_lib.zig", true) });
    lib.bundle_compiler_rt = true;
    if (ios_lib) |dir| lib.zig_lib_dir = .{ .cwd_relative = dir };
    const step = b.step("inkling2-app-lib", "libtfinkling2.a: Inkling 2 Mini Metal engine for aarch64-ios (needs -Dios-zig-lib)");
    if (ios_lib == null) step.dependOn(&b.addFail("inkling2-app-lib needs -Dios-zig-lib=DIR from tools/ios/zig_lib_ios.sh").step);
    step.dependOn(&b.addInstallArtifact(lib, .{ .dest_dir = .{ .override = .{ .custom = "ios" } } }).step);
    step.dependOn(&b.addInstallFileWithDir(b.path("tools/ios/tfinkling2.h"), .{ .custom = "ios" }, "tfinkling2.h").step);

    const app = engine(b, b.graph.host, .fast, draft_ids, "zig/inkling2_app_lib.zig", false);
    const check_root = b.createModule(.{ .root_source_file = b.path("zig/inkling2_app_check.zig"), .target = b.graph.host, .optimize = .fast, .link_libc = true, .imports = &.{.{ .name = "app", .module = app }} });
    const exe = b.addExecutable(.{ .name = "inkling2-app-check", .root_module = check_root });
    b.step("inkling2-app-check", "macOS twin of Inkling 2 Mini iOS test app into zig-out/bin").dependOn(&b.addInstallArtifact(exe, .{}).step);
}
