// Host experiment. Input has the same BF16 layout as b_logits.asU16().
// Only the final prompt row belongs to the current decision.
const std = @import("std");
const d = @import("labdata.zig");
const Entry = struct { id: u32, value: f64 };
const Readout = struct {
    top: u32,
    top_probability: f64,
    mass: f64,
    probabilities: [3]f64,
    bounded: usize,
};

const Distribution = struct {
    best: [100]Entry,
    count: usize,
    peak: f64,
    total: f64,
};

fn distribution(buffer: []const u16, vocab: usize, stream: usize) !Distribution {
    if (vocab == 0 or stream > 1 or buffer.len / vocab <= stream) return error.InvalidRow;
    const row = buffer[stream * vocab ..][0..vocab];
    var best: [100]Entry = undefined;
    var count: usize = 0;
    for (row, 0..) |bits, i| {
        const v: f64 = @as(f32, @bitCast(@as(u32, bits) << 16));
        if (v == -std.math.inf(f64)) continue;
        if (!std.math.isFinite(v)) return error.InvalidLogit;
        // Stable ties by ID for this probe. Check the backend's tie rule on hardware.
        if (count == best.len and v <= best[count - 1].value) continue;
        var j = @min(count, best.len - 1);
        while (j > 0 and v > best[j - 1].value) : (j -= 1) best[j] = best[j - 1];
        best[j] = .{ .id = @intCast(i), .value = v };
        count = @min(count + 1, best.len);
    }
    if (count == 0) return error.EmptyRow;
    const peak = best[0].value;
    var total: f64 = 0;
    for (row) |bits| {
        const v: f64 = @as(f32, @bitCast(@as(u32, bits) << 16));
        total += @exp(v - peak);
    }
    return .{ .best = best, .count = count, .peak = peak, .total = total };
}

// ForwardScorer transport. Only tokenizer IDs and model log probabilities cross
// this boundary. Callo owns the label sets, marginalization and readout.
pub fn forward(buf: []u8, ids: []const u32, buffer: []const u16, vocab: usize, stream: usize, reuse: usize) ![]const u8 {
    const dist = try distribution(buffer, vocab, stream);
    var writer = std.Io.Writer.fixed(buf);
    try writer.print("CALLO {d}", .{reuse});
    for (ids) |id| try writer.print(" {d}", .{id});
    try writer.writeAll("|");
    for (dist.best[0..dist.count]) |item| {
        try writer.print(" {d}:{d:.12}", .{item.id, (item.value - dist.peak) - @log(dist.total)});
    }
    return writer.buffered();
}

pub fn readRow(buffer: []const u16, vocab: usize, stream: usize) !Readout {
    const dist = try distribution(buffer, vocab, stream);
    const best = dist.best;
    const count = dist.count;
    const peak = dist.peak;
    const total = dist.total;
    var sums = [_]f64{ 0, 0, 0 };
    var n: usize = 0;
    var bounded: usize = 0;
    var mass: f64 = 0;
    for (d.counts, &sums) |len, *s| {
        for (best[0..count]) |item| {
            if (std.mem.indexOfScalar(u32, d.labels[n..][0..len], item.id) != null)
                s.* += @exp(item.value - peak);
        }
        mass += s.* / total; // option mass before bounding absent options
        if (s.* == 0) {
            bounded += 1;
            s.* = @exp(best[count - 1].value - peak);
        }
        n += len;
    }
    const denom = sums[0] + sums[1] + sums[2];
    if (denom == 0) return error.NoSignal;
    for (&sums) |*s| s.* /= denom;
    return .{ .top = best[0].id, .top_probability = 1 / total, .mass = mass, .probabilities = sums, .bounded = bounded };
}
fn bitsOf(x: f64) u16 {
    const raw: u32 = @bitCast(@as(f32, @floatCast(x)));
    return @intCast((raw +% 0x7fff +% ((raw >> 16) & 1)) >> 16);
}
const test_vocab = 248320;
test "Qwen4 single and paired BF16 prompt rows reproduce the synthetic reference" {
    const buf = try std.testing.allocator.alloc(u16, 2 * test_vocab);
    defer std.testing.allocator.free(buf);
    @memset(buf, bitsOf(-std.math.inf(f64)));
    for (d.firstPassLogProbs) |item| buf[item.id] = bitsOf(item.lp);
    for (d.secondPassLogProbs) |item| buf[test_vocab + item.id] = bitsOf(item.lp);
    const a = try readRow(buf, test_vocab, 0);
    const b = try readRow(buf, test_vocab, 1);
    try std.testing.expect(a.top == 7 and a.bounded == 2 and b.top == 32 and b.bounded == 0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.99), a.top_probability, 0.0003);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), a.mass, 0.0003);
    for (b.probabilities, d.probabilities) |p, q| try std.testing.expectApproxEqAbs(q, p, 0.003);
    try std.testing.expectError(error.InvalidRow, readRow(buf[0..test_vocab], test_vocab, 1));
    std.debug.print("BF16 result {d:.6} {d:.6} {d:.6}\n", .{ b.probabilities[0], b.probabilities[1], b.probabilities[2] });
}
test "rank 101 contributes to the denominator but not the top-100 label mass" {
    var row: [2048]u16 = undefined;
    @memset(&row, bitsOf(-std.math.inf(f64)));
    @memset(row[1000..1099], bitsOf(0));
    row[32] = bitsOf(1); // A
    row[33] = bitsOf(-1); // B just outside the window
    const out = try readRow(&row, row.len, 0);
    const e = @exp(@as(f64, 1));
    try std.testing.expect(out.bounded == 2);
    try std.testing.expectApproxEqAbs(e / (e + 99 + 1 / e), out.mass, 1e-10);
    try std.testing.expectApproxEqAbs(e / (e + 2), out.probabilities[0], 1e-10);
    row[0] = bitsOf(std.math.nan(f64));
    try std.testing.expectError(error.InvalidLogit, readRow(&row, row.len, 0));
}

test "shader BF16 raw bits, 16 versus 15" {
    var row: [64]u16 = undefined;
    @memset(&row, 0xff80);
    row[32] = 0x4180;
    row[33] = 0x4170;
    const r = try readRow(&row, 64, 0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.73105857863), r.top_probability, 1e-9);
}

test "Callo transport preserves IDs, stream, reuse and full-vocabulary normalization" {
    const logits = [_]u16{bitsOf(1),bitsOf(0),bitsOf(0),bitsOf(0),bitsOf(1),bitsOf(0)};
    var buf: [256]u8 = undefined;
    const s = try forward(&buf, &.{11,12}, &logits, 3, 1, 1);
    try std.testing.expect(std.mem.startsWith(u8, s, "CALLO 1 11 12| 1:-0.551444"));
}
