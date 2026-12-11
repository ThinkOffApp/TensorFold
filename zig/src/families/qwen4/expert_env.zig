//! The expert cache's switches that are read once at its opening.
const std = @import("std");

/// TF_QWEN4_EXPERT_POLICY: `lfu` (default) keeps the experts with the most demands lately (a count per expert, kept
/// while it is out of the cache too, a tenth of it wearing off per forward); `clock` is the arena's CLOCK.
pub fn heat() bool {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_POLICY") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "clock");
}

/// TF_QWEN4_NOCACHE (default 1): 1 reads the experts with F_NOCACHE, past the OS file cache; 0 reads them through it
/// (buffered, for A/B: the file cache then holds expert pages besides the slots).
pub fn nocache() bool {
    const raw = std.c.getenv("TF_QWEN4_NOCACHE") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

/// TF_QWEN4_EXPERT_FAIL_LAYER=L (diagnostic, fault injection): every demand of layer L fails as a short read would,
/// so a test can check that a failed read never yields tokens (the last layer's failure has no later demand).
pub fn failLayer() ?usize {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_FAIL_LAYER") orelse return null;
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch null;
}

/// TF_QWEN4_EXPERT_PIPELINE: 1 (default) makes demands on a thread of the cache's own while the GPU waits on a
/// shared event, so the forward is encoded and submitted without a host round trip per layer; 0 drains per layer.
pub fn pipeline() bool {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_PIPELINE") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

/// TF_QWEN4_EXPERT_Q2=1 (fast mode, default off): the cache's slots hold the experts' codes at 2 bits a weight
/// (expert_q2.zig), so the same slab holds about 1.8 times the experts; replies may differ from exact mode's.
pub fn q2() bool {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_Q2") orelse return false;
    return std.mem.eql(u8, std.mem.span(raw), "1");
}
