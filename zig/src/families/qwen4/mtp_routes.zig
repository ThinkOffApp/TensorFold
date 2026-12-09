//! TF_QWEN4_MTP_MEASURE: how many routed experts two consecutive single-row forwards of the main model share, per
//! layer. A two-token forward would read the union of both rows' experts, so the share is what it saves. Fed from
//! the expert cache's demand (the one place every decode row's picks reach the host); `sink` is null unless a
//! measuring session set it, and then the demand costs one comparison of top_k ids a layer.
const std = @import("std");

pub const max_top_k = 16;

pub const Routes = struct {
    a: std.mem.Allocator,
    top_k: usize,
    /// The last single-row demand's picks of each layer, `top_k` a layer; `have` says the layer has one.
    last: []u32,
    have: []bool,
    shared: []u64,
    pairs: []u64,

    pub fn open(a: std.mem.Allocator, layers: usize, top_k: usize) !Routes {
        if (top_k == 0 or top_k > max_top_k) return error.Qwen4MtpLayout;
        const last = try a.alloc(u32, layers * top_k);
        errdefer a.free(last);
        const have = try a.alloc(bool, layers);
        errdefer a.free(have);
        const shared = try a.alloc(u64, layers);
        errdefer a.free(shared);
        const pairs = try a.alloc(u64, layers);
        @memset(have, false);
        @memset(shared, 0);
        @memset(pairs, 0);
        return .{ .a = a, .top_k = top_k, .last = last, .have = have, .shared = shared, .pairs = pairs };
    }
    pub fn close(r: *Routes) void {
        r.a.free(r.last);
        r.a.free(r.have);
        r.a.free(r.shared);
        r.a.free(r.pairs);
        r.* = undefined;
    }
    /// One demand of `layer`: `rows` x `stride` ids, the first `top_k` of a row routed. A demand of several rows
    /// (a prompt window) is not a decode token: the next single row of the layer has no predecessor to share with.
    pub fn note(r: *Routes, layer: usize, picks: []const u32, rows: usize, top_k: usize) void {
        if (layer >= r.have.len or top_k != r.top_k) return;
        if (rows != 1 or picks.len < top_k) {
            r.have[layer] = false;
            return;
        }
        const last = r.last[layer * top_k ..][0..top_k];
        if (r.have[layer]) {
            for (picks[0..top_k]) |id| r.shared[layer] += @intFromBool(std.mem.indexOfScalar(u32, last, id) != null);
            r.pairs[layer] += 1;
        }
        @memcpy(last, picks[0..top_k]);
        r.have[layer] = true;
    }
    /// The next single row of every layer follows a prompt, not a decode token.
    pub fn cut(r: *Routes) void {
        @memset(r.have, false);
    }
    pub fn clear(r: *Routes) void {
        @memset(r.shared, 0);
        @memset(r.pairs, 0);
    }
    /// Mean experts shared with the previous token, per layer into `per_layer` (NaN where no pair), and overall.
    pub fn means(r: *const Routes, per_layer: []f64) f64 {
        var shared: u64 = 0;
        var pairs: u64 = 0;
        for (r.shared, r.pairs, per_layer) |s, n, *out| {
            out.* = if (n == 0) std.math.nan(f64) else @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(n));
            shared += s;
            pairs += n;
        }
        return if (pairs == 0) std.math.nan(f64) else @as(f64, @floatFromInt(shared)) / @as(f64, @floatFromInt(pairs));
    }
};

/// Set by a measuring session before its first forward and cleared before it closes; the expert cache's thread
/// writes through it during a forward, the session reads between forwards (the forward waits for the cache).
pub var sink: ?*Routes = null;

test "Qwen4 MTP routes: consecutive single rows share, a prompt window cuts the chain" {
    const t = std.testing;
    var r = try Routes.open(t.allocator, 2, 4);
    defer r.close();
    r.note(0, &.{ 1, 2, 3, 4 }, 1, 4);
    r.note(0, &.{ 4, 3, 9, 8 }, 1, 4);
    r.note(1, &.{ 1, 2, 3, 4 }, 1, 4);
    r.note(0, &.{ 0, 0, 0, 0, 1, 1, 1, 1 }, 2, 4);
    r.note(0, &.{ 4, 3, 9, 8 }, 1, 4);
    r.note(0, &.{ 4, 3, 9, 8 }, 1, 4);
    var per: [2]f64 = undefined;
    try t.expectEqual(@as(f64, 3), r.means(&per));
    try t.expectEqual(@as(f64, 3), per[0]);
    try t.expect(std.math.isNan(per[1]));
    try t.expectEqual(@as(u64, 2), r.pairs[0]);
}
