//! The expert cache's read source: the checkpoint's files reopened for positional reads, and the runs a shard
//! boundary cuts (read as their pieces).
const std = @import("std");
const fsr = @import("core").fsr;
const read_pool = @import("read_pool.zig");
const lat = @import("expert_lat.zig");

/// One stored piece of a split run: `length` bytes of `file` at `offset` go `slot_offset` bytes into the slot.
pub const Piece = struct { file: usize, offset: u64, length: usize, slot_offset: usize };
/// A run whose pieces sit in different shards (an expert cut by a shard boundary): its span names the virtual file
/// (files.len) at `index << 32`, and the source reads the pieces.
pub const Split = struct { pieces: [3]Piece, count: usize };
pub const split_shift = 32;

/// The checkpoint's files reopened for positional reads with the Darwin (macOS, iOS) cache bypass; the mapped checkpoint is untouched.
pub const Source = struct {
    files: []fsr.file.File,
    splits: []const Split = &.{},
    pool: ?*read_pool.Pool = null,
    ahead: bool = false,
    pub const batch_width = 64;
    /// The forecast worker takes this many experts per batch.
    pub const ahead_batch = 4;
    /// TF_QWEN4_EXPERT_AHEAD_BATCH=1..4: fewer experts per batch, so a demand that needs one of them waits for
    /// less (a batch in flight cannot be cut short). Unset: `ahead_batch`.
    pub fn aheadBatch() usize {
        const v = std.c.getenv("TF_QWEN4_EXPERT_AHEAD_BATCH") orelse return ahead_batch;
        return std.fmt.parseInt(usize, std.mem.span(v), 10) catch ahead_batch;
    }
    pub fn forAhead(s: Source) Source {
        var out = s;
        out.ahead = true;
        return out;
    }
    /// The arena's read-ahead worker, at its entry (TF_QWEN4_EXPERT_AHEAD_QOS).
    pub fn aheadStarted(_: Source) void {
        if (read_pool.aheadQosFromEnv()) read_pool.raiseQos();
    }
    /// A forecast was issued (the owner's thread), and its worker has reads of it in hand: TF_QWEN4_LAT times the two.
    pub fn aheadIssued(_: Source) void {
        lat.issued();
    }
    pub fn aheadTook(_: Source) void {
        lat.took();
    }
    pub fn fileSize(s: Source, which: usize) !u64 {
        if (which == s.files.len) return @as(u64, s.splits.len + 1) << split_shift;
        if (which > s.files.len) return error.NoFile;
        return s.files[which].fileSize(0);
    }
    pub fn readAt(s: Source, which: usize, out: []u8, offset: u64) !usize {
        if (which >= s.files.len) return error.NoFile;
        return s.files[which].readAt(0, out, offset);
    }
    pub fn readMany(s: Source, requests: []const fsr.reader.Request, stats: *fsr.reader.Stats) !void {
        var expanded: [3 * batch_width]fsr.reader.Request = undefined;
        var n: usize = 0;
        for (requests) |r| {
            if (r.span.file != s.files.len) {
                expanded[n] = r;
                n += 1;
                continue;
            }
            // a whole split run, never a merged or cut one: the reader only merges or cuts within one file run
            const at = r.span.offset >> split_shift;
            if (at >= s.splits.len or r.span.offset & ((1 << split_shift) - 1) != 0) return error.InvalidTensorSpan;
            const sp = s.splits[at];
            for (sp.pieces[0..sp.count]) |piece| {
                if (piece.slot_offset + piece.length > r.destination.len) return error.InvalidTensorSpan;
                expanded[n] = .{ .span = .{ .file = piece.file, .offset = piece.offset, .length = piece.length }, .destination = r.destination[piece.slot_offset..][0..piece.length] };
                n += 1;
            }
        }
        if (n > expanded.len) return error.InvalidExpertComponents;
        if (s.pool) |p| return p.readMany(s.files, expanded[0..n], stats, s.ahead);
        var at: usize = 0;
        while (at < n) : (at += batch_width) try fsr.io_macos.readManyWide(batch_width, s.files, expanded[at..@min(n, at + batch_width)], stats);
    }
};
