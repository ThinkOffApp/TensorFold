//! When the MTP head's guess is worth a second row (mtp_gpu.zig), and how likely it is to land.
//!
//! A forward of a token and the guess after it costs C2 and yields 1 + q tokens, q the chance that the guess is the
//! model's own token; a forward of the token alone costs C1 and yields one. The head has run by then either way
//! (H), so the second row pays when q > (H + C2) / (H + C1) - 1. Both sides are measured, neither is a constant:
//!
//!   q   the landing rate of guesses the head gave the same probability (its tenth): `landing`, a table measured
//!       once, and the session's own drafts on top of it. The head's raw probability is not that chance: it is
//!       over-sure at the top and under-sure at the bottom.
//!   C   the session's own pass times, so the threshold follows the device and the switch set: where a second row
//!       is nearly free every guess is drafted, where it costs a whole pass almost none is.
//!
//! TF_QWEN4_MTP_MIN_P=x fixes the least chance instead (0: every guess is drafted). The gate only decides whether
//! a forward carries a second row; the tokens are the main model's either way.
const std = @import("std");

pub const tenths = 10;

/// Percent of drafted tokens that were the model's own pick, by the head's probability for them in tenths (0.0 to
/// 0.1, ..., 0.9 to 1.0). Measured on the 13-turn measurement prompts (qwen4_mtp_measure_prompts.json), greedy,
/// every guess drafted; landed / drafted per tenth: 2/8, 7/24, 11/39, 19/57, 43/77, 29/60, 40/72, 64/90, 79/99,
/// 589/604 (883 of 1130 in all). Neighbours that came out in the wrong order share their pooled rate.
pub const landing = [tenths]u8{ 25, 29, 29, 33, 53, 53, 56, 71, 80, 97 };

pub fn bucket(p: f32) usize {
    if (!(p > 0)) return 0;
    return @min(tenths - 1, @as(usize, @intFromFloat(p * tenths)));
}

/// A running mean that follows a change within some tens of samples.
const Mean = struct {
    v: f64 = 0,
    n: u32 = 0,
    fn add(m: *Mean, x: f64) void {
        m.n +|= 1;
        m.v += (x - m.v) / @as(f64, @floatFromInt(@min(m.n, 24)));
    }
};

pub const Gate = struct {
    /// TF_QWEN4_MTP_MIN_P: the least chance of landing a guess is drafted at; null: the break-even of the session's
    /// own pass times.
    fixed: ?f32 = null,
    /// By the head's probability tenth: the session's drafts, and those that landed.
    drafted: [tenths]u32 = @splat(0),
    landed: [tenths]u32 = @splat(0),
    /// Seconds: a forward of one row, of two rows, marginal cost per extra verify row, and one head step.
    one: Mean = .{},
    two: Mean = .{},
    extra: Mean = .{},
    head: Mean = .{},
    /// Passes since a one-row forward, and guesses since a two-row one: the side that is not being taken is
    /// measured again now and then, or a threshold from a bad stretch would never be revised.
    since_one: u32 = 0,
    since_two: u32 = 0,
    guesses: u64 = 0,
    skipped: u64 = 0,

    /// The table's weight against the session's own drafts, in drafts.
    const prior_weight = 32;
    /// The break-even before both kinds of pass have been timed: a second row at 0.4 of a pass.
    const first_least = 0.4;
    const samples = 4;
    const probe_one = 64;
    const probe_two = 32;

    pub fn fromEnv() Gate {
        const raw = std.c.getenv("TF_QWEN4_MTP_MIN_P") orelse return .{};
        const v = std.fmt.parseFloat(f32, std.mem.span(raw)) catch return .{};
        return .{ .fixed = if (v >= 0 and v <= 1) v else null };
    }

    /// The chance that a guess the head gives probability `p` is the model's own token.
    pub fn chance(g: *const Gate, p: f32) f32 {
        const i = bucket(p);
        const prior = @as(f32, @floatFromInt(landing[i])) / 100;
        return (@as(f32, @floatFromInt(g.landed[i])) + prior_weight * prior) / (@as(f32, @floatFromInt(g.drafted[i])) + prior_weight);
    }

    /// The least chance a guess is drafted at.
    pub fn least(g: *const Gate) f32 {
        if (g.fixed) |f| return f;
        if (g.one.n < samples or g.two.n < samples) return first_least;
        const ratio = (g.head.v + g.two.v) / (g.head.v + g.one.v) - 1;
        return @floatCast(std.math.clamp(ratio, 0, 1));
    }

    /// Whether the head is asked for a guess at all: not where no guess could pay, but for a probe.
    pub fn ask(g: *const Gate) bool {
        if (g.fixed != null or g.since_two >= probe_two) return true;
        const least_now = g.least();
        for (0..tenths) |i| if (g.chance((@as(f32, @floatFromInt(i)) + 0.5) / tenths) >= least_now) return true;
        return false;
    }

    /// Whether the forward after a guess of probability `p` carries it. Call once a guess.
    pub fn draft(g: *Gate, p: f32) bool {
        g.guesses += 1;
        const yes = blk: {
            if (g.fixed) |f| break :blk g.chance(p) >= f;
            if (g.since_two >= probe_two) break :blk true;
            if (g.since_one >= probe_one) break :blk false;
            break :blk g.chance(p) >= g.least();
        };
        if (yes) g.drafted[bucket(p)] += 1 else g.skipped += 1;
        return yes;
    }

    /// Break-even cumulative reach probability for adding another speculative verify row (k >= 1).
    pub fn rowBreakEven(g: *const Gate) f32 {
        if (g.fixed) |f| return f;
        if (g.one.n < samples or g.extra.n < samples) return first_least;
        const denom = g.one.v + g.head.v;
        if (!(denom > 0)) return first_least;
        const ratio = (g.extra.v + g.head.v) / denom;
        return @floatCast(std.math.clamp(ratio, 0.05, 0.95));
    }

    /// Record an additional chained draft token (k >= 1) in the landing-rate calibration table.
    pub fn draftStep(g: *Gate, p: f32) void {
        g.drafted[bucket(p)] += 1;
    }

    /// The drafted token of probability `p` was the model's own.
    pub fn land(g: *Gate, p: f32) void {
        g.landed[bucket(p)] += 1;
    }

    /// A decode forward carrying `n_draft` speculative rows took `seconds`, after a head pass of `head_seconds` per step.
    pub fn passedRows(g: *Gate, n_draft: usize, head_seconds: ?f64, seconds: f64) void {
        if (head_seconds) |h| g.head.add(h);
        if (n_draft > 0) {
            if (n_draft == 1) g.two.add(seconds);
            if (g.one.n > 0) {
                const marginal = @max(0.0, (seconds - g.one.v) / @as(f64, @floatFromInt(n_draft)));
                g.extra.add(marginal);
            }
            g.since_two = 0;
            g.since_one +|= 1;
        } else {
            g.one.add(seconds);
            g.since_one = 0;
            g.since_two +|= 1;
        }
    }

    /// A decode forward took `seconds`, after a head pass of `head_seconds` (null: the head made no guess).
    pub fn passed(g: *Gate, two: bool, head_seconds: ?f64, seconds: f64) void {
        g.passedRows(if (two) 1 else 0, head_seconds, seconds);
    }
};

test "mtp gate: a guess is drafted when its measured chance beats what the second row costs" {
    var g: Gate = .{};
    // the session's drafts say: 0.9 and up lands 95%, 0.3 to 0.4 lands 30%, 0.2 to 0.3 lands 20%
    g.drafted[9] = 100000;
    g.landed[9] = 95000;
    g.drafted[3] = 100000;
    g.landed[3] = 30000;
    g.drafted[2] = 100000;
    g.landed[2] = 20000;
    // nothing timed yet: a second row is taken to cost 0.4 of a pass
    try std.testing.expect(g.draft(0.95));
    try std.testing.expect(!g.draft(0.35));
    // a second row at a quarter of a pass (head 5 ms, one row 50 ms, two rows 64 ms: 69 / 55 - 1 = 0.25)
    for (0..8) |_| {
        g.passed(false, 0.005, 0.050);
        g.passed(true, 0.005, 0.064);
    }
    try std.testing.expectApproxEqAbs(0.2545, g.least(), 0.001);
    try std.testing.expect(g.draft(0.35));
    try std.testing.expect(!g.draft(0.25));
    // a second row as dear as the first: the head is not asked, but for a probe now and then
    for (0..40) |_| g.passed(true, 0.005, 0.110);
    try std.testing.expect(g.least() > 0.97);
    g.since_one = 0;
    try std.testing.expect(!g.draft(0.99));
    try std.testing.expect(!g.ask());
    for (0..Gate.probe_two) |_| g.passed(false, null, 0.050);
    try std.testing.expect(g.ask());
    try std.testing.expect(g.draft(0.99));
}

test "mtp gate: the session's own drafts move a tenth's chance off the table" {
    var g: Gate = .{ .fixed = 0 };
    const prior = @as(f32, @floatFromInt(landing[5])) / 100;
    try std.testing.expectApproxEqAbs(prior, g.chance(0.55), 1e-6);
    // 96 drafts of that tenth, none landed
    for (0..96) |_| try std.testing.expect(g.draft(0.55));
    try std.testing.expectApproxEqAbs(prior * 32 / (96 + 32), g.chance(0.55), 1e-6);
    for (0..96) |_| g.land(0.55);
    try std.testing.expectApproxEqAbs((96 + prior * 32) / (96 + 32), g.chance(0.55), 1e-6);
    g.fixed = 0.999;
    try std.testing.expect(!g.draft(0.55));
    try std.testing.expectEqual(1, g.skipped);
    try std.testing.expectEqual(97, g.guesses);
}
