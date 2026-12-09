//! The GPU side of TF_QWEN4_EXPERT_FORECAST_SRC=1 (decode: one row, or a token and its drafted successor): the read-ahead's prediction of the next layer's
//! experts is that layer's own mlp mixer and router on the residual as it is when this layer is routed, instead of
//! its router on this layer's mlp input. What it leaves out is this layer's routed output and the next layer's
//! attention; three decode traces say its first four experts that are not resident are then routed 82-85% of the
//! time (57-62% for the router alone).
//!
//! The pass is encoded after the route's gate signal, so the GPU runs it while the host makes the demand, and it ends
//! its own command buffer with an event of its own (metal_gpu.zig aheadCut); the pipe reads the picks once that event
//! has reached the layer's ticket. It reads the residual and resident weights only: no expert slot, map or scale.
//! It only decides which experts are read ahead: the model's output does not depend on it.

/// Encodes layer `layer`'s mlp mixer on the residual `h` (no writeback pending) and its route `r` into `picks`; a
/// `picks` as wide as the router's logits takes those instead (TF_QWEN4_EXPERT_AHEAD_HOSTK: the pipe routes them).
pub fn encode(o: anytype, layer: usize, r: anytype, h: anytype, picks: anytype) !void {
    const G = @TypeOf(o.gpu.*);
    const c = o.model.c;
    const hc = o.model.layers[layer].mlp;
    const rows = h.rows;
    if (rows != picks.rows or h.width != c.wide()) return error.Qwen4HcGeometry;
    const mark = o.scratch.used;
    const sums = try o.scratch.take(rows, h.width / 256, .f32);
    const normed = try o.scratch.take(rows, h.width, .bf16);
    const x = try o.scratch.take(rows, c.hidden, .bf16);
    const fused = if (comptime @hasDecl(G, "hcWbNorm")) o.gpu.fused != null and o.trace == null and o.gpu.fusesDownInject(hc.down, null) and o.gpu.fusesUpMix(hc.up) else false;
    if (fused) {
        // the decode fusions' own kernels, without a writeback and without the inject projection
        const low = try o.scratch.take(rows, @intCast(hc.down.params.n), .bf16);
        try o.gpu.hcWbNorm(hc.norm, h, null, null, sums, normed, c.eps);
        try o.gpu.hcDownInject(hc.down, null, normed, low, null);
        try o.gpu.hcUpMix(hc.up, low, normed, x);
    } else {
        try o.gpu.hcNorm(hc.norm, h, sums, normed, c.eps);
        const down = try o.project(hc.down, normed);
        const low = try o.scratch.take(rows, down.width, .bf16);
        try o.gpu.hcActivation(down, low, c.streams, false);
        const up = try o.project(hc.up, low);
        try o.gpu.hcMix(up, normed, x, try o.scratch.take(rows, c.hidden / 32, .f32));
    }
    const host = picks.width == c.experts + 1;
    const logits = if (host) picks else try o.scratch.take(rows, c.experts + 1, .f32);
    try o.gpu.routerLogits(r.router, r.shared_gate, x, logits);
    if (!host) try o.gpu.moeRoute(logits, picks, try o.scratch.take(rows, c.top_k + 1, .f32), c.experts, c.top_k);
    try o.scratch.rewind(mark);
}
