//! End-of-prefill expert seeding by rank (TF_QWEN4_PREFILL_WARM_RANKED=N,K, off by default): per layer, the routed
//! experts of the prompt's last N rows ranked by how many of those rows picked them, the top K warmed into the
//! expert cache, so decode right after a long prompt starts with more of its experts resident. K is cut so the whole
//! warm (K a layer, every layer) fits in the cache's slots: the warm never asks for more than the cache holds.
//! It only decides which experts are read into the cache before decode; the replies do not change.
const std = @import("std");

pub const Ranked = struct { rows: usize, per_layer: usize };

/// TF_QWEN4_PREFILL_WARM_RANKED=N,K: rank the last N rows' experts, warm the top K a layer. Unset, empty, malformed
/// or with a zero: null (the trailing-rows warm, TF_QWEN4_PREFILL_WARM_ROWS, is used).
pub fn fromEnv() ?Ranked {
    const raw = std.c.getenv("TF_QWEN4_PREFILL_WARM_RANKED") orelse return null;
    return parse(std.mem.span(raw));
}

pub fn parse(text: []const u8) ?Ranked {
    var it = std.mem.splitScalar(u8, text, ',');
    const a = it.next() orelse return null;
    const b = it.next() orelse return null;
    if (it.next() != null) return null;
    const rows = std.fmt.parseInt(usize, std.mem.trim(u8, a, " "), 10) catch return null;
    const per = std.fmt.parseInt(usize, std.mem.trim(u8, b, " "), 10) catch return null;
    if (rows == 0 or per == 0) return null;
    return .{ .rows = rows, .per_layer = per };
}

/// The experts warmed a layer: K, cut to the cache's slots shared evenly by the layers (so the warm of every layer
/// together never exceeds the cache), and to the experts a layer has.
pub fn perLayer(want: usize, capacity: usize, layers: usize, experts: usize) usize {
    if (layers == 0) return 0;
    return @min(want, capacity / layers, experts);
}

/// Ranks the routed experts of rows `first .. rows` of `picks` (a row is `stride` ids, the first `top_k` routed) and
/// writes the top `out.len` ids into `out`, most picked first; ties go to the expert picked by the later row, then
/// to the lower id. `count` and `last` are scratch of the layer's expert count. Returns how many ids were written
/// (at most the distinct experts picked). Ids >= `count.len` are skipped.
pub fn rank(picks: []const u32, stride: usize, top_k: usize, first: usize, rows: usize, count: []u32, last: []u32, out: []u32) usize {
    @memset(count, 0);
    @memset(last, 0);
    var distinct: usize = 0;
    var r = first;
    while (r < rows) : (r += 1) {
        for (picks[r * stride ..][0..top_k]) |id| {
            if (id >= count.len) continue;
            if (count[id] == 0) distinct += 1;
            count[id] += 1;
            last[id] = @intCast(r + 1);
        }
    }
    const n = @min(out.len, distinct);
    if (n == 0) return 0;
    // Selection of the top n by (count desc, last desc, id asc): n and the experts a layer has are small (<= 256).
    var written: usize = 0;
    while (written < n) : (written += 1) {
        var best: ?u32 = null;
        for (count, 0..) |c, i| {
            if (c == 0) continue;
            const id: u32 = @intCast(i);
            if (best) |b| {
                const better = c > count[b] or (c == count[b] and last[i] > last[b]);
                if (!better) continue;
            }
            best = id;
        }
        out[written] = best.?;
        count[best.?] = 0; // taken
    }
    return n;
}

test "warm ranked: parse" {
    try std.testing.expectEqual(Ranked{ .rows = 40, .per_layer = 64 }, parse("40,64").?);
    try std.testing.expectEqual(Ranked{ .rows = 8, .per_layer = 16 }, parse(" 8 , 16 ").?);
    try std.testing.expect(parse("") == null);
    try std.testing.expect(parse("40") == null);
    try std.testing.expect(parse("40,0") == null);
    try std.testing.expect(parse("0,64") == null);
    try std.testing.expect(parse("40,64,1") == null);
    try std.testing.expect(parse("x,64") == null);
}

test "warm ranked: K is cut to the cache's slots a layer" {
    try std.testing.expectEqual(@as(usize, 64), perLayer(64, 2730, 40, 256));
    try std.testing.expectEqual(@as(usize, 68), perLayer(96, 2730, 40, 256));
    try std.testing.expectEqual(@as(usize, 256), perLayer(300, 1 << 20, 40, 256));
    try std.testing.expectEqual(@as(usize, 0), perLayer(64, 30, 40, 256));
}

test "warm ranked: most picked first, ties to the later row, then the lower id; only the window's rows count" {
    // 5 rows, stride 3 (top_k 2 routed + 1 unused id), 8 experts
    const picks = [_]u32{
        7, 6, 99, // row 0: outside the window (first = 1)
        1, 2, 99, // row 1
        2, 3, 99, // row 2
        4, 2, 99, // row 3
        3, 5, 99, // row 4
    };
    var count: [8]u32 = undefined;
    var last: [8]u32 = undefined;
    var out: [8]u32 = undefined;
    const n = rank(&picks, 3, 2, 1, 5, &count, &last, &out);
    // counts: 2:3, 3:2, 1:1 (row 1), 4:1 (row 3), 5:1 (row 4); 6 and 7 not in the window
    try std.testing.expectEqual(@as(usize, 5), n);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3, 5, 4, 1 }, out[0..n]);
    // K smaller than the distinct experts: the top K
    var top: [2]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 2), rank(&picks, 3, 2, 1, 5, &count, &last, &top));
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, &top);
    // equal counts and rows: the lower id
    const same = [_]u32{ 5, 1 };
    var two: [2]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 2), rank(&same, 2, 2, 0, 1, &count, &last, &two));
    try std.testing.expectEqualSlices(u32, &.{ 1, 5 }, &two);
    // an empty window
    try std.testing.expectEqual(@as(usize, 0), rank(&picks, 3, 2, 5, 5, &count, &last, &out));
}
