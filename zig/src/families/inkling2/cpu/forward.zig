//! Exact 48-visit Inkling 2 Mini CPU forward pass (matching Metal shaders 1:1).
const std = @import("std");
const model_mod = @import("model.zig");
const math = @import("math.zig");
const layer_plan = @import("../plan.zig");

const Model = model_mod.Model;
const H = model_mod.H;
const Q_WIDTH = model_mod.Q_WIDTH;
const KV_WIDTH = model_mod.KV_WIDTH;
const REL_WIDTH = model_mod.REL_WIDTH;
const UNPADDED_VOCAB = model_mod.UNPADDED_VOCAB;

const HEADS: usize = 24;
const KV_HEADS: usize = 8;
const D: usize = 128;
const REL: usize = 16;
const EXTENT: usize = 1024;
const EPS: f32 = 1e-6;
const AR_SCALE: f32 = @bitCast(@as(u32, 0x3caaaaab)); // 1/48
const QK_CLIP: f32 = 22.627416997969522;
const REL_CLIP: f32 = 8.0;
const LOG_FLOOR: f32 = 8192.0;
const LOG_ALPHA: f32 = 0.1;
const LOG2E: f32 = 1.4426950408889634;
const ATTN_SCALE: f32 = 1.0 / @sqrt(@as(f32, D));

pub const VisitCache = struct {
    k: []u16, // [KV_HEADS * ring * D]
    v: []u16, // [KV_HEADS * ring * D]
    ring: usize,
    window: usize,
    k_hist: [3 * KV_WIDTH]u16 = @splat(0),
    v_hist: [3 * KV_WIDTH]u16 = @splat(0),
    attn_hist: [3 * H]u16 = @splat(0),
    mlp_hist: [3 * H]u16 = @splat(0),
};

pub const Cache = struct {
    gpa: std.mem.Allocator,
    visits: [48]VisitCache,
    len: usize = 0,
    capacity: usize,

    pub fn init(gpa: std.mem.Allocator, wp: *const layer_plan.Plan, max_context: usize) !Cache {
        var c: Cache = .{ .gpa = gpa, .visits = undefined, .capacity = max_context };
        for (0..48) |slot| {
            const v = wp.visit(@intCast(slot));
            const lp = wp.at(v.layer);
            const ring: usize = if (lp.kind == .local) 1024 else max_context;
            const win: usize = if (lp.kind == .local) 1024 else 0;
            const k = try gpa.alloc(u16, KV_HEADS * ring * D);
            const val = try gpa.alloc(u16, KV_HEADS * ring * D);
            @memset(k, 0);
            @memset(val, 0);
            c.visits[slot] = .{ .k = k, .v = val, .ring = ring, .window = win };
        }
        return c;
    }

    pub fn deinit(c: *Cache) void {
        for (&c.visits) |*vc| {
            c.gpa.free(vc.k);
            c.gpa.free(vc.v);
        }
    }

    pub fn reset(c: *Cache) void {
        c.len = 0;
        for (&c.visits) |*vc| {
            @memset(&vc.k_hist, 0);
            @memset(&vc.v_hist, 0);
            @memset(&vc.attn_hist, 0);
            @memset(&vc.mlp_hist, 0);
        }
    }
};

pub const Scratch = struct {
    p: [H]u16 = undefined,
    prelude: [H]u16 = undefined,
    partial: [H]f32 = undefined,
    blocks: [4][H]u16 = undefined,
    block_inv_rms: [4]f32 = undefined,
    bank0: [H]u16 = undefined,
    bank1: [H]u16 = undefined,
    messages: [48][H]f32 = undefined,
    ar: [3][H]f32 = undefined,
    gated: [3][H]f32 = undefined,
    q_norm: [H]f32 = undefined,
    k_norm: [H]f32 = undefined,
    v_norm: [H]f32 = undefined,
    q_raw: [Q_WIDTH]u16 = undefined,
    k_raw: [KV_WIDTH]u16 = undefined,
    v_raw: [KV_WIDTH]u16 = undefined,
    rel_raw: [REL_WIDTH]u16 = undefined,
    sink: [HEADS]u16 = undefined,
    gate: [Q_WIDTH]u16 = undefined,
    k_conv: [KV_WIDTH]u16 = undefined,
    v_conv: [KV_WIDTH]u16 = undefined,
    q_prep: [Q_WIDTH]u16 = undefined,
    rel_prep: [REL_WIDTH]u16 = undefined,
    att: [Q_WIDTH]u16 = undefined,
    att_f32: [Q_WIDTH]f32 = undefined,
    attn_dense: [H]u16 = undefined,
    attn_conv: [H]u16 = undefined,
    mlp_ar: [H]f32 = undefined,
    mlp_gated: [H]f32 = undefined,
    mlp_normed_f32: [H]f32 = undefined,
    mlp_out: [H]u16 = undefined,
    mlp_conv: [H]u16 = undefined,
    expert_outs: [8][H]u16 = undefined,
    logits: []f32,
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator) !*Scratch {
        const s = try gpa.create(Scratch);
        s.* = .{ .logits = try gpa.alloc(f32, UNPADDED_VOCAB), .gpa = gpa };
        return s;
    }

    pub fn deinit(s: *Scratch) void {
        s.gpa.free(s.logits);
        s.gpa.destroy(s);
    }
};

fn rmsInvBf16(x: []const u16) f32 {
    var ss: f32 = 0.0;
    for (x) |h| {
        const v = math.bf16ToF32(h);
        ss += v * v;
    }
    return 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + EPS);
}

fn rmsInvF32(x: []const f32) f32 {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    return 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + EPS);
}

fn rmsNormF32ToF32Rounded(x: *const [H]f32, w: []const u16, out: *[H]f32) void {
    const inv = rmsInvF32(x);
    for (0..H) |d| {
        out[d] = math.roundBf16(math.bf16ToF32(w[d]) * (x[d] * inv));
    }
}

fn rmsNormBf16ToF32Rounded(x: *const [H]u16, w: []const u16, out: *[H]f32) void {
    const inv = rmsInvBf16(x);
    for (0..H) |d| {
        out[d] = math.roundBf16(math.bf16ToF32(w[d]) * (math.bf16ToF32(x[d]) * inv));
    }
}

fn computeAR(
    blocks: *const [4][H]u16,
    block_inv: *const [4]f32,
    partial: *const [H]f32,
    sources: usize,
    queries: []const f32,
    n_queries: usize,
    out: *[3][H]f32,
) void {
    var means: [5]f32 = undefined;
    for (0..sources - 1) |s| means[s] = block_inv[s];
    means[sources - 1] = rmsInvF32(partial);

    for (0..n_queries) |q| {
        const qvec = queries[q * H .. (q + 1) * H];
        var logits: [5]f32 = undefined;
        var peak: f32 = -std.math.inf(f32);
        for (0..sources) |s| {
            var dot: f32 = 0.0;
            if (s + 1 == sources) {
                for (0..H) |d| dot += qvec[d] * (partial[d] * means[s]);
            } else {
                for (0..H) |d| dot += qvec[d] * (math.bf16ToF32(blocks[s][d]) * means[s]);
            }
            logits[s] = dot * AR_SCALE;
            if (logits[s] > peak) peak = logits[s];
        }
        var weights: [5]f32 = undefined;
        var den: f32 = 0.0;
        for (0..sources) |s| {
            weights[s] = @exp(logits[s] - peak);
            den += weights[s];
        }
        for (0..sources) |s| weights[s] /= den;
        for (0..H) |d| {
            var acc: f32 = 0.0;
            for (0..sources - 1) |s| acc += weights[s] * (math.bf16ToF32(blocks[s][d]) * means[s]);
            acc += weights[sources - 1] * (partial[d] * means[sources - 1]);
            out[q][d] = acc;
        }
    }
}

fn bankAndReset(m: *const Model, s: *Scratch) void {
    // bank0 = blocks[2], bank1 = p
    s.bank0 = s.blocks[2];
    s.bank1 = s.p;
    const inv0 = rmsInvBf16(&s.bank0);
    const inv1 = rmsInvBf16(&s.bank1);
    var beta0: [H]f32 = undefined;
    var beta1: [H]f32 = undefined;
    for (0..H) |d| {
        beta0[d] = math.bf16ToF32(s.bank0[d]) * inv0;
        beta1[d] = math.bf16ToF32(s.bank1[d]) * inv1;
    }
    for (0..48) |entry| {
        const layer = entry / 4;
        const role = entry % 4;
        const queries = if (role == 0 or role == 3) m.cross_queries else m.cross_kv_queries;
        const qrow = (2 * layer + (if (role >= 2) @as(usize, 1) else 0)) * H;
        const q = queries[qrow .. qrow + H];
        var d0: f32 = 0.0;
        var d1: f32 = 0.0;
        for (0..H) |d| {
            d0 += q[d] * beta0[d];
            d1 += q[d] * beta1[d];
        }
        const l0 = d0 * AR_SCALE;
        const l1 = d1 * AR_SCALE;
        const peak = @max(l0, l1);
        const e0 = @exp(l0 - peak);
        const e1 = @exp(l1 - peak);
        const w0 = e0 / (e0 + e1);
        const w1 = e1 / (e0 + e1);
        for (0..H) |d| s.messages[entry][d] = w0 * beta0[d] + w1 * beta1[d];
    }
    s.p = s.prelude;
}

fn applyLoopGate(h: *const [H]f32, msg: *const [H]f32, c: model_mod.Controller, out: *[H]f32) void {
    const inv_h = rmsInvF32(h);
    const inv_m = rmsInvF32(msg);
    var norm_hm: [2 * H]f32 = undefined;
    for (0..H) |d| {
        norm_hm[d] = math.roundBf16(h[d] * inv_h);
        norm_hm[H + d] = math.roundBf16(msg[d] * inv_m);
    }
    var zeta: [64]f32 = undefined;
    for (0..64) |r| {
        const dot = math.dotBf16F32(c.down.ptr + r * (2 * H), &norm_hm, 2 * H);
        zeta[r] = math.roundBf16(dot);
    }
    for (0..H) |d| {
        const fdot = math.dotBf16F32(c.forget.ptr + d * 64, &zeta, 64);
        const gdot = math.dotBf16F32(c.gain.ptr + d * 64, &zeta, 64);
        const fv = std.math.tanh(fdot);
        const gv = std.math.tanh(gdot);
        const keep = 1.0 - fv;
        const left = keep * h[d];
        const right = gv * msg[d];
        out[d] = left + right;
    }
}

fn convStaticStep(hist: []u16, raw: []const u16, weight: []const u16, out: []u16) void {
    const ch = raw.len;
    const inv_sqrt5 = 1.0 / @sqrt(@as(f32, 5.0));
    for (0..ch) |c| {
        const t0 = math.bf16ToF32(hist[0 * ch + c]);
        const t1 = math.bf16ToF32(hist[1 * ch + c]);
        const t2 = math.bf16ToF32(hist[2 * ch + c]);
        const t3 = math.bf16ToF32(raw[c]);
        const wbase = c * 4;
        const sum = t3 +
            math.bf16ToF32(weight[wbase + 0]) * t0 +
            math.bf16ToF32(weight[wbase + 1]) * t1 +
            math.bf16ToF32(weight[wbase + 2]) * t2 +
            math.bf16ToF32(weight[wbase + 3]) * t3;
        out[c] = math.f32ToBf16(sum * inv_sqrt5);
    }
    // Shift history: hist[0] = hist[1], hist[1] = hist[2], hist[2] = raw
    @memcpy(hist[0..ch], hist[ch .. 2 * ch]);
    @memcpy(hist[ch .. 2 * ch], hist[2 * ch .. 3 * ch]);
    @memcpy(hist[2 * ch .. 3 * ch], raw);
}

fn convDynamicStep(hist: []u16, raw: []const u16, input_f32: *const [H]f32, dc: model_mod.DynamicConv, out: []u16) void {
    const ch = raw.len; // 1024
    var proj: [32]f32 = undefined;
    for (0..32) |t| {
        proj[t] = math.roundBf16(math.dotBf16F32(dc.projection.ptr + t * H, input_f32, H));
    }
    for (0..ch) |c| {
        const taps = [4]f32{
            math.bf16ToF32(raw[c]),
            math.bf16ToF32(hist[2 * ch + c]),
            math.bf16ToF32(hist[1 * ch + c]),
            math.bf16ToF32(hist[0 * ch + c]),
        };
        var sum = taps[0];
        const pbase = 4 * (c / 128);
        inline for (0..4) |lag| {
            const w = math.bf16ToF32(dc.static_w[lag * ch + c]) + proj[pbase + lag];
            sum += w * taps[lag];
        }
        out[c] = math.f32ToBf16(sum / 3.0);
    }
    @memcpy(hist[0..ch], hist[ch .. 2 * ch]);
    @memcpy(hist[ch .. 2 * ch], hist[2 * ch .. 3 * ch]);
    @memcpy(hist[2 * ch .. 3 * ch], raw);
}

inline fn clipFactor(ss: f32, threshold: f32) f32 {
    return @min(threshold / (@sqrt(ss) + 1e-6), 1.0);
}

fn attendOneToken(
    lw: *const model_mod.LayerWeights,
    vc: *VisitCache,
    is_global: bool,
    pos: usize,
    q_raw: *const [Q_WIDTH]u16,
    k_conv: *const [KV_WIDTH]u16,
    v_conv: *const [KV_WIDTH]u16,
    rel_raw: *const [REL_WIDTH]u16,
    sink: *const [HEADS]u16,
    gate: *const [Q_WIDTH]u16,
    q_prep: *[Q_WIDTH]u16,
    rel_prep: *[REL_WIDTH]u16,
    att_out: *[Q_WIDTH]u16,
) void {
    const tau: f32 = if (is_global) 1.0 + LOG_ALPHA * @log(@max(@as(f32, @floatFromInt(pos + 1)) / LOG_FLOOR, 1.0)) else 1.0;

    // 1. Prep Q and Rel
    for (0..HEADS) |h| {
        var qx: [D]f32 = undefined;
        var ss: f32 = 0.0;
        for (0..D) |d| {
            const v = math.bf16ToF32(q_raw[h * D + d]) * math.bf16ToF32(lw.q_scale[h * D + d]);
            qx[d] = v;
            ss += v * v;
        }
        const f = clipFactor(ss, QK_CLIP);
        for (0..D) |d| {
            const once = math.f32ToBf16(qx[d] * f);
            q_prep[h * D + d] = if (is_global) math.f32ToBf16(math.bf16ToF32(once) * tau) else once;
        }
        var rx: [REL]f32 = undefined;
        var rss: f32 = 0.0;
        for (0..REL) |j| {
            const v = math.bf16ToF32(rel_raw[h * REL + j]) * math.bf16ToF32(lw.rel_scale[h * REL + j]);
            rx[j] = v;
            rss += v * v;
        }
        const rf = clipFactor(rss, REL_CLIP);
        for (0..REL) |j| {
            const once = math.f32ToBf16(rx[j] * rf);
            rel_prep[h * REL + j] = if (is_global) math.f32ToBf16(math.bf16ToF32(once) * tau) else once;
        }
    }

    // 2. Prep K and V into ring cache
    const slot_pos = pos % vc.ring;
    for (0..KV_HEADS) |kvh| {
        var kx: [D]f32 = undefined;
        var kss: f32 = 0.0;
        for (0..D) |d| {
            const v = math.bf16ToF32(k_conv[kvh * D + d]);
            kx[d] = v;
            kss += v * v;
        }
        const kf = clipFactor(kss, QK_CLIP);
        const kdst = vc.k[(kvh * vc.ring + slot_pos) * D ..][0..D];
        for (0..D) |d| kdst[d] = math.f32ToBf16(kx[d] * kf);

        var vx: [D]f32 = undefined;
        var vss: f32 = 0.0;
        for (0..D) |d| {
            const v = math.bf16ToF32(v_conv[kvh * D + d]);
            vx[d] = v;
            vss += v * v;
        }
        const vf = 1.0 / @sqrt(vss / @as(f32, D) + EPS);
        const vdst = vc.v[(kvh * vc.ring + slot_pos) * D ..][0..D];
        for (0..D) |d| vdst[d] = math.f32ToBf16(vx[d] * vf);
    }

    // 3. Attention over [lo, pos] + sink + gate
    const lo: usize = if (vc.window > 0 and pos + 1 > vc.window) pos + 1 - vc.window else 0;
    for (0..HEADS) |h| {
        const kvh = h / 3;
        var qf: [D]f32 = undefined;
        for (0..D) |d| qf[d] = math.bf16ToF32(q_prep[h * D + d]);
        var rf: [REL]f32 = undefined;
        for (0..REL) |j| rf[j] = math.bf16ToF32(rel_prep[h * REL + j]);

        var acc: [D]f32 = @splat(0.0);
        var top: f32 = -std.math.inf(f32);
        var total: f32 = 0.0;

        for (lo..pos + 1) |kp| {
            const at_off = (kvh * vc.ring + (kp % vc.ring)) * D;
            const dot_score = math.dotBf16F32(vc.k.ptr + at_off, &qf, D);
            const dist = pos - kp;
            var bias: f32 = 0.0;
            if (dist < EXTENT) {
                var acc_b: f32 = 0.0;
                for (0..REL) |j| acc_b += rf[j] * math.bf16ToF32(lw.rel_projection[j * EXTENT + dist]);
                bias = math.roundBf16(acc_b);
            }
            const score = (dot_score * ATTN_SCALE + bias) * LOG2E;
            const next = @max(top, score);
            const a0 = @exp2(top - next);
            const b0 = @exp2(score - next);
            const p = math.roundBf16(b0);
            total = total * a0 + p;
            const vrow = vc.v[at_off .. at_off + D];
            for (0..D) |d| acc[d] = acc[d] * a0 + p * math.bf16ToF32(vrow[d]);
            top = next;
        }

        const sk = math.bf16ToF32(sink[h]) * LOG2E;
        const mf = @max(top, sk);
        const a0 = @exp2(top - mf);
        const denom = total * a0 + @exp2(sk - mf);
        const inv_denom = a0 / denom;
        for (0..D) |d| {
            const y = acc[d] * inv_denom;
            const gv = math.bf16ToF32(gate[h * D + d]);
            att_out[h * D + d] = math.f32ToBf16(y * (1.0 / (1.0 + @exp(-gv))));
        }
    }
}

fn routeTop8(lw: *const model_mod.LayerWeights, x: *const [H]f32, out_ids: *[8]u32, out_w: *[8]f32) void {
    var scores: [128]f32 = undefined;
    var keys: [128]f32 = undefined;
    for (0..128) |e| {
        const dot = math.dotBf16F32(lw.router_weight.ptr + e * H, x, H);
        scores[e] = math.inkSigmoid(dot);
        keys[e] = scores[e] + lw.router_bias[e];
    }
    var used: [128]bool = @splat(false);
    var picked: [8]u32 = undefined;
    var chosen: [8]f32 = undefined;
    for (0..8) |j| {
        var best: usize = 128;
        for (0..128) |e| {
            if (used[e]) continue;
            if (best == 128 or keys[e] > keys[best]) best = e;
        }
        used[best] = true;
        picked[j] = @intCast(best);
        chosen[j] = scores[best];
    }
    // Sort ascending by expert id (matching glue.metal)
    for (1..8) |j| {
        const id = picked[j];
        const sc = chosen[j];
        var k = j;
        while (k > 0 and picked[k - 1] > id) {
            picked[k] = picked[k - 1];
            chosen[k] = chosen[k - 1];
            k -= 1;
        }
        picked[k] = id;
        chosen[k] = sc;
    }
    var den: f32 = 1e-20;
    for (0..8) |j| den += chosen[j];
    for (0..8) |j| {
        out_ids[j] = picked[j];
        out_w[j] = (chosen[j] / den) * 8.0;
    }
}

pub fn stepToken(m: *Model, s: *Scratch, cache: *Cache, token_id: u32, compute_logits: bool) !void {
    const pos = cache.len;
    if (pos >= cache.capacity) return error.ContextFull;

    // 1. Embed + embed_norm -> p[H] (bf16)
    var raw_emb: [H]u16 = undefined;
    try m.readEmbedRow(token_id, &raw_emb);
    const emb_inv = rmsInvBf16(&raw_emb);
    for (0..H) |d| {
        s.p[d] = math.f32ToBf16(math.bf16ToF32(m.embed_norm[d]) * (math.bf16ToF32(raw_emb[d]) * emb_inv));
    }

    // 2. 48 visits
    for (0..48) |vi| {
        const v = m.plan.visit(@intCast(vi));
        const lp = m.plan.at(v.layer);
        const lw = &m.layers[v.layer];
        const gated = v.hasMessages();

        if (v.pass > 1 and v.layer == 6) {
            bankAndReset(m, s);
        }

        if (v.layer != 0) {
            for (0..H) |d| s.partial[d] = math.bf16ToF32(s.p[d]);
        }

        // Prepare attention inputs (q_norm, k_norm, v_norm)
        if (v.layer == 0) {
            rmsNormBf16ToF32Rounded(&s.p, lw.q_norm, &s.q_norm);
        } else {
            computeAR(&s.blocks, &s.block_inv_rms, &s.partial, lp.attn_sources, m.attn_queries[v.layer - 1], lp.attn_queries, &s.ar);
            if (gated) {
                const ctrls = lw.controllers.?;
                const core = v.layer - 6;
                for (0..3) |role| {
                    const src_role: usize = if (lp.kind == .local) 0 else role;
                    applyLoopGate(&s.ar[src_role], &s.messages[core * 4 + role], ctrls[role], &s.gated[role]);
                }
                rmsNormF32ToF32Rounded(&s.gated[0], lw.q_norm, &s.q_norm);
                rmsNormF32ToF32Rounded(&s.gated[1], lw.k_norm, &s.k_norm);
                rmsNormF32ToF32Rounded(&s.gated[2], lw.v_norm, &s.v_norm);
            } else if (lp.kind == .local) {
                rmsNormF32ToF32Rounded(&s.ar[0], lw.q_norm, &s.q_norm);
            } else {
                rmsNormF32ToF32Rounded(&s.ar[0], lw.q_norm, &s.q_norm);
                rmsNormF32ToF32Rounded(&s.ar[1], lw.k_norm, &s.k_norm);
                rmsNormF32ToF32Rounded(&s.ar[2], lw.v_norm, &s.v_norm);
            }
        }
        const knorm = if (gated or lp.kind == .global) &s.k_norm else &s.q_norm;
        const vnorm = if (gated or lp.kind == .global) &s.v_norm else &s.q_norm;

        // Attention projections
        math.matvecBf16Out(m.pool, lw.wq, &s.q_norm, &s.q_raw);
        math.matvecBf16Out(m.pool, lw.wk, knorm, &s.k_raw);
        math.matvecBf16Out(m.pool, lw.wv, vnorm, &s.v_raw);
        math.matvecBf16Out(m.pool, .{ .bf16 = .{ .data = lw.wr, .n = REL_WIDTH, .k = H } }, &s.q_norm, &s.rel_raw);
        math.matvecBf16Out(m.pool, .{ .bf16 = .{ .data = lw.sink, .n = HEADS, .k = H } }, &s.q_norm, &s.sink);
        math.matvecBf16Out(m.pool, lw.gate, &s.q_norm, &s.gate);

        // K/V short convs
        const vc = &cache.visits[v.cache_slot];
        switch (lw.k_conv) {
            .static => |w| convStaticStep(&vc.k_hist, &s.k_raw, w, &s.k_conv),
            .dynamic => |dc| convDynamicStep(&vc.k_hist, &s.k_raw, knorm, dc, &s.k_conv),
        }
        switch (lw.v_conv) {
            .static => |w| convStaticStep(&vc.v_hist, &s.v_raw, w, &s.v_conv),
            .dynamic => |dc| convDynamicStep(&vc.v_hist, &s.v_raw, vnorm, dc, &s.v_conv),
        }

        // Attention
        attendOneToken(lw, vc, lp.kind == .global, pos, &s.q_raw, &s.k_conv, &s.v_conv, &s.rel_raw, &s.sink, &s.gate, &s.q_prep, &s.rel_prep, &s.att);

        // O projection + post-attn conv
        for (0..Q_WIDTH) |d| s.att_f32[d] = math.bf16ToF32(s.att[d]);
        math.matvecBf16Out(m.pool, lw.wo, &s.att_f32, &s.attn_dense);
        convStaticStep(&vc.attn_hist, &s.attn_dense, lw.attn_conv, &s.attn_conv);

        // Attention partial + block boundary + MLP AR
        if (lp.boundary) {
            const slot = lp.blocks_in;
            s.blocks[slot] = s.p;
            s.block_inv_rms[slot] = rmsInvBf16(&s.p);
            for (0..H) |d| s.partial[d] = math.bf16ToF32(s.attn_conv[d]);
        } else {
            for (0..H) |d| s.partial[d] = math.bf16ToF32(s.p[d]) + math.bf16ToF32(s.attn_conv[d]);
        }

        var mlp_ar_arr: [3][H]f32 = undefined;
        computeAR(&s.blocks, &s.block_inv_rms, &s.partial, lp.mlp_sources, m.mlp_queries[v.layer], 1, &mlp_ar_arr);
        s.mlp_ar = mlp_ar_arr[0];

        if (gated) {
            const c = lw.controllers.?[3];
            const core = v.layer - 6;
            applyLoopGate(&s.mlp_ar, &s.messages[core * 4 + 3], c, &s.mlp_gated);
            rmsNormF32ToF32Rounded(&s.mlp_gated, lw.mlp_norm, &s.mlp_normed_f32);
        } else {
            rmsNormF32ToF32Rounded(&s.mlp_ar, lw.mlp_norm, &s.mlp_normed_f32);
        }

        // Router + routed experts
        var route_ids: [8]u32 = undefined;
        var route_w: [8]f32 = undefined;
        routeTop8(lw, &s.mlp_normed_f32, &route_ids, &route_w);

        switch (lw.precision) {
            .nvfp4 => {
                var tasks: [8]math.Nvfp4ExpertTask = undefined;
                try m.expert_cache.fetchNvfp4(m.pool, &m.store, v.layer, lw, &route_ids, &tasks);
                math.runNvfp4Experts(m.pool, &tasks, &route_w, &s.mlp_normed_f32, &s.mlp_out, &s.expert_outs);
            },
            .mxfp8 => {
                var tasks: [8]math.Mxfp8ExpertTask = undefined;
                try m.expert_cache.fetchMxfp8(m.pool, &m.store, v.layer, lw, &route_ids, &tasks);
                math.runMxfp8Experts(m.pool, &tasks, &route_w, &s.mlp_normed_f32, &s.mlp_out, &s.expert_outs);
            },
            else => return error.UnsupportedPrecision,
        }

        // Post-MLP conv + residual update
        convStaticStep(&vc.mlp_hist, &s.mlp_out, lw.mlp_conv, &s.mlp_conv);
        for (0..H) |d| {
            const next_p = math.f32ToBf16(s.partial[d] + math.bf16ToF32(s.mlp_conv[d]));
            s.p[d] = next_p;
            s.partial[d] = math.bf16ToF32(next_p);
        }
        if (v.cache_slot == 5) {
            s.prelude = s.p;
        }
    }

    cache.len += 1;

    if (compute_logits) {
        var out_ar: [3][H]f32 = undefined;
        computeAR(&s.blocks, &s.block_inv_rms, &s.partial, m.plan.final_sources, m.output_query, 1, &out_ar);
        rmsNormF32ToF32Rounded(&out_ar[0], m.norm, &s.mlp_normed_f32);
        math.matvecLogits(m.pool, m.unembed, &s.mlp_normed_f32, s.logits, UNPADDED_VOCAB);
    }
}

pub fn argmax(logits: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}
