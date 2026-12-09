//! The MTP head's experts at 4 bit (TF_QWEN4_MTP_EXPERTS).
//!
//! The checkpoint stores the head's experts as BF16, 6 MiB an expert: 1.5 GiB resident, which a phone does not have.
//! A file beside the checkpoint holds the same experts in the main layers' NVFP4 packing (1.7 MiB an expert), a
//! tensor a projection, named as the main layers name theirs:
//!
//!   mtp.layers.0.mlp.experts.{e}.{gate,up,down}_proj.weight          U8       [n, k / 2]   two FP4 codes a byte
//!   mtp.layers.0.mlp.experts.{e}.{gate,up,down}_proj.weight_scale    F8_E4M3  [n, k / 16]  a scale a group of 16
//!   mtp.layers.0.mlp.experts.{e}.{gate,up,down}_proj.weight_scale_2  F32      scalar
//!
//! With that file and the expert cache (TF_QWEN4_EXPERT_CACHE_MB) the head's experts are one more layer of the
//! cache's keys, after the model's own: read on demand into the same slots under the same byte budget, and computed
//! by the main expert kernels (mtp_gpu.zig). The head only has to guess well, and guesses nearly as well at 4 bit.
//!
//! TF_QWEN4_MTP_EXPERTS=PATH names the file. Unset: `file_name` in the checkpoint's directory when it is there,
//! else the checkpoint's BF16 experts. A file that is named or found but cannot be used is an error (the head does
//! not open, and decoding goes on a token a forward): falling back to 1.5 GiB of BF16 behind the caller's back
//! would be worse than not drafting.
const std = @import("std");
const st = @import("core").safetensors;
const cfg = @import("config.zig");
const cache = @import("expert_cache.zig");
const Reader = @import("reader.zig").Reader;

pub const file_name = "mtp_experts_nvfp4.safetensors";
/// An expert's tensors are `stem` + its number + "." + a projection + "." + a suffix.
pub const stem = "mtp.layers.0.mlp.experts.";

/// The opened file: its header only, nothing mapped (the cache reads the experts, `globals` the scalars).
pub const File = struct {
    st: st.File,

    /// Null: no file is named and none is beside the checkpoint at `dir`.
    pub fn find(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config) !?File {
        if (std.c.getenv("TF_QWEN4_MTP_EXPERTS")) |raw| {
            const path = std.mem.span(raw);
            if (path.len != 0) return try open(a, io, path, c);
        }
        const path = try std.fs.path.join(a, &.{ dir, file_name });
        defer a.free(path);
        return open(a, io, path, c) catch |err| switch (err) {
            error.FileNotFound => null,
            else => err,
        };
    }

    /// Every expert's nine tensors must be there, typed and shaped as the main layers' are.
    pub fn open(a: std.mem.Allocator, io: std.Io, path: []const u8, c: *const cfg.Config) !File {
        var file = try st.File.openLazy(a, io, path);
        errdefer file.close(io);
        var b: [160]u8 = undefined;
        for (0..c.experts) |e| for (cache.projections, 0..) |projection, p| {
            const n = if (p == 2) c.hidden else c.moe_intermediate;
            const k = if (p == 2) c.moe_intermediate else c.hidden;
            const w = file.names.get(try std.fmt.bufPrint(&b, stem ++ "{d}.{s}.weight", .{ e, projection })) orelse return error.Qwen4MtpExpertsMissing;
            if (w.dtype != .u8 or w.rank != 2 or w.shape[0] != n or w.shape[1] != k / 2) return error.Qwen4MtpExpertsLayout;
            const s = file.names.get(try std.fmt.bufPrint(&b, stem ++ "{d}.{s}.weight_scale", .{ e, projection })) orelse return error.Qwen4MtpExpertsMissing;
            if (s.dtype != .f8_e4m3 or s.rank != 2 or s.shape[0] != n or s.shape[1] != k / 16) return error.Qwen4MtpExpertsLayout;
            const g = file.names.get(try std.fmt.bufPrint(&b, stem ++ "{d}.{s}.weight_scale_2", .{ e, projection })) orelse return error.Qwen4MtpExpertsMissing;
            if (g.dtype != .f32 or g.end - g.begin != 4) return error.Qwen4MtpExpertsLayout;
        };
        return .{ .st = file };
    }

    pub fn close(f: *File, io: std.Io) void {
        f.st.close(io);
    }
};

/// Looks for the file, once a reader, and makes a usable one the checkpoint's last file: the expert cache then
/// catalogs its experts by name like the model's, and the checkpoint closes it.
pub fn attach(r: *Reader, c: *const cfg.Config) Reader.HeadExperts {
    if (r.head_experts) |known| return known;
    const ck = &r.checkpoint;
    const out: Reader.HeadExperts = blk: {
        if (ck.files.items.len == 0) break :blk .none;
        const dir = std.fs.path.dirname(ck.files.items[0].path) orelse ".";
        var f = (File.find(ck.gpa, ck.io, dir, c) catch |err| break :blk .{ .failed = err }) orelse break :blk .none;
        // a name the checkpoint has too would make the catalog (and with it the engine) fail
        for (ck.files.items) |*own| if (own.names.contains(stem ++ "0.gate_proj.weight")) {
            f.close(ck.io);
            break :blk .{ .failed = error.DuplicateTensor };
        };
        ck.files.append(ck.gpa, f.st) catch |err| {
            f.close(ck.io);
            break :blk .{ .failed = err };
        };
        break :blk .attached;
    };
    r.head_experts = out;
    return out;
}

/// Every expert's global scale of `projection` (gate, up, down), read from the attached file.
pub fn globals(r: *Reader, projection: usize, out: []f32) !void {
    var b: [160]u8 = undefined;
    for (out, 0..) |*v, e| {
        var raw: [4]u8 = undefined;
        try r.checkpoint.readAt(try std.fmt.bufPrint(&b, stem ++ "{d}.{s}.weight_scale_2", .{ e, cache.projections[projection] }), 0, &raw);
        v.* = @bitCast(std.mem.readInt(u32, &raw, .little));
    }
}
