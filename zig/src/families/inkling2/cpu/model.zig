//! Inkling 2 Mini CPU model loader: resident Q8 (1100.4 MiB) + deferred embed + CLOCK expert cache.
const std = @import("std");
const st = @import("safetensors.zig");
const math = @import("math.zig");
const pool_mod = @import("pool.zig");
const layer_plan = @import("../plan.zig");
const cfg = @import("../config.zig");

pub const H: usize = 2304;
pub const INTER: usize = 1152;
pub const Q_WIDTH: usize = 24 * 128; // 3072
pub const KV_WIDTH: usize = 8 * 128; // 1024
pub const REL_WIDTH: usize = 24 * 16; // 384
pub const VOCAB: usize = 201024;
pub const UNPADDED_VOCAB: usize = 200058;

// Exact per-expert byte sizes in ModelOpt safetensors:
pub const NV_W13_BYTES: usize = 2304 * (2304 / 2); // 2,654,208
pub const NV_S13_BYTES: usize = 2304 * (2304 / 16); // 331,776
pub const NV_W2_BYTES: usize = 2304 * (1152 / 2); // 1,327,104
pub const NV_S2_BYTES: usize = 2304 * (1152 / 16); // 165,888
pub const NV_EXPERT_BYTES: usize = NV_W13_BYTES + NV_S13_BYTES + NV_W2_BYTES + NV_S2_BYTES; // 4,478,976

pub const MX_W13_BYTES: usize = 2304 * 2304; // 5,308,416
pub const MX_S13_BYTES: usize = 2304 * (2304 / 32); // 165,888
pub const MX_W2_BYTES: usize = 2304 * 1152; // 2,654,208
pub const MX_S2_BYTES: usize = 2304 * (1152 / 32); // 82,944
pub const MX_EXPERT_BYTES: usize = MX_W13_BYTES + MX_S13_BYTES + MX_W2_BYTES + MX_S2_BYTES; // 8,211,456

pub const DynamicConv = struct {
    static_w: []u16, // [4, 1024]
    projection: []u16, // [32, 2304]
};
pub const Conv = union(enum) {
    static: []u16, // [1024, 4]
    dynamic: DynamicConv,
};
pub const Controller = struct {
    down: []u16, // [64, 4608]
    forget: []u16, // [2304, 64]
    gain: []u16, // [2304, 64]
};

pub const LayerWeights = struct {
    wq: math.Matrix,
    wk: math.Matrix,
    wv: math.Matrix,
    wr: []u16, // [384, 2304]
    wo: math.Matrix,
    gate: math.Matrix,
    sink: []u16, // [24, 2304]
    q_scale: []u16, // [24, 128]
    rel_scale: []u16, // [24, 16]
    rel_projection: []u16, // [16, 1024]
    k_conv: Conv,
    v_conv: Conv,
    q_norm: []u16, // [2304]
    k_norm: []u16, // [2304]
    v_norm: []u16, // [2304]
    attn_conv: []u16, // [2304, 4]
    mlp_norm: []u16, // [2304]
    mlp_conv: []u16, // [2304, 4]
    router_weight: []u16, // [128, 2304]
    router_bias: []f32, // [128]
    controllers: ?[4]Controller,
    precision: layer_plan.Precision,
    // Disk metadata for routed experts:
    w13_entry: st.TensorEntry,
    s13_entry: st.TensorEntry,
    w2_entry: st.TensorEntry,
    s2_entry: st.TensorEntry,
    amax13: ?[]f32 = null,
    denom13: f32 = 1.0,
    amax2: ?[]f32 = null,
    denom2: f32 = 1.0,
};

const CacheSlot = struct {
    key: u32 = 0xffffffff, // (layer << 8) | expert
    used: bool = false,
};

pub const ExpertCache = struct {
    gpa: std.mem.Allocator,
    nv_slab: []u8,
    nv_slots: []CacheSlot,
    nv_map: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    nv_hand: usize = 0,
    mx_slab: []u8,
    mx_slots: []CacheSlot,
    mx_map: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    mx_hand: usize = 0,
    nv_hits: u64 = 0,
    nv_misses: u64 = 0,
    mx_hits: u64 = 0,
    mx_misses: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, budget_mb: usize) !ExpertCache {
        const budget = @max(budget_mb, 64) * 1024 * 1024;
        // Keep mx_cap=8 unless budget >= 2 GiB so NVFP4 gets maximum slots (same policy as Metal).
        const mx_cap: usize = if (budget >= 2048 * 1024 * 1024) 24 else 8;
        const mx_bytes = mx_cap * MX_EXPERT_BYTES;
        const nv_cap: usize = @max(8, (budget -| mx_bytes) / NV_EXPERT_BYTES);
        const nv_bytes = nv_cap * NV_EXPERT_BYTES;
        std.log.info("inkling2 cpu expert_cache: nvfp4={d} slots ({d:.1} MiB), mxfp8={d} slots ({d:.1} MiB), total={d:.1} MiB", .{
            nv_cap,
            @as(f64, @floatFromInt(nv_bytes)) / (1024.0 * 1024.0),
            mx_cap,
            @as(f64, @floatFromInt(mx_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(nv_bytes + mx_bytes)) / (1024.0 * 1024.0),
        });
        const nv_slab = try gpa.alloc(u8, nv_bytes);
        errdefer gpa.free(nv_slab);
        const nv_slots = try gpa.alloc(CacheSlot, nv_cap);
        errdefer gpa.free(nv_slots);
        @memset(nv_slots, .{});
        const mx_slab = try gpa.alloc(u8, mx_bytes);
        errdefer gpa.free(mx_slab);
        const mx_slots = try gpa.alloc(CacheSlot, mx_cap);
        errdefer gpa.free(mx_slots);
        @memset(mx_slots, .{});
        return .{
            .gpa = gpa,
            .nv_slab = nv_slab,
            .nv_slots = nv_slots,
            .mx_slab = mx_slab,
            .mx_slots = mx_slots,
        };
    }

    pub fn deinit(c: *ExpertCache) void {
        c.nv_map.deinit(c.gpa);
        c.mx_map.deinit(c.gpa);
        c.gpa.free(c.nv_slots);
        c.gpa.free(c.nv_slab);
        c.gpa.free(c.mx_slots);
        c.gpa.free(c.mx_slab);
    }

    pub fn residentBytes(c: *const ExpertCache) usize {
        return c.nv_slab.len + c.mx_slab.len;
    }

    fn allocSlot(slots: []CacheSlot, map: *std.AutoHashMapUnmanaged(u32, u32), hand: *usize, pinned: []const u32) u32 {
        while (true) {
            const idx = hand.*;
            hand.* = (idx + 1) % slots.len;
            const s = &slots[idx];
            if (s.key == 0xffffffff) return @intCast(idx);
            var is_pinned = false;
            for (pinned) |pk| if (pk == s.key) {
                is_pinned = true;
                break;
            };
            if (is_pinned) {
                s.used = true;
                continue;
            }
            if (s.used) {
                s.used = false;
                continue;
            }
            _ = map.remove(s.key);
            s.key = 0xffffffff;
            return @intCast(idx);
        }
    }

    pub fn fetchNvfp4(
        c: *ExpertCache,
        pool: *pool_mod.Pool,
        store: *const st.Store,
        layer: u32,
        lw: *const LayerWeights,
        ids: *const [8]u32,
        out_tasks: *[8]math.Nvfp4ExpertTask,
    ) !void {
        var keys: [8]u32 = undefined;
        var slot_idx: [8]u32 = undefined;
        var miss_idx: [8]usize = undefined;
        var n_miss: usize = 0;

        for (0..8) |i| keys[i] = (layer << 8) | ids[i];
        for (0..8) |i| {
            if (c.nv_map.get(keys[i])) |si| {
                c.nv_slots[si].used = true;
                slot_idx[i] = si;
                c.nv_hits += 1;
            } else {
                const si = allocSlot(c.nv_slots, &c.nv_map, &c.nv_hand, &keys);
                c.nv_slots[si] = .{ .key = keys[i], .used = true };
                try c.nv_map.put(c.gpa, keys[i], si);
                slot_idx[i] = si;
                miss_idx[n_miss] = i;
                n_miss += 1;
                c.nv_misses += 1;
            }
        }

        if (n_miss > 0) {
            const Ctx = struct {
                store: *const st.Store,
                lw: *const LayerWeights,
                slab: []u8,
                ids: *const [8]u32,
                slot_idx: *const [8]u32,
                miss_idx: *const [8]usize,
                n_miss: usize,
                err: std.atomic.Value(u32) = .init(0),
            };
            var ctx = Ctx{
                .store = store,
                .lw = lw,
                .slab = c.nv_slab,
                .ids = ids,
                .slot_idx = &slot_idx,
                .miss_idx = &miss_idx,
                .n_miss = n_miss,
            };
            pool.run(&ctx, struct {
                fn work(raw: *anyopaque, wid: usize, nw: usize) void {
                    const cx: *Ctx = @ptrCast(@alignCast(raw));
                    var m: usize = wid;
                    while (m < cx.n_miss) : (m += nw) {
                        const i = cx.miss_idx[m];
                        const exp: u64 = cx.ids[i];
                        const base = @as(usize, cx.slot_idx[i]) * NV_EXPERT_BYTES;
                        const dst = cx.slab[base .. base + NV_EXPERT_BYTES];
                        cx.store.readSlice(cx.lw.w13_entry, exp * NV_W13_BYTES, dst[0..NV_W13_BYTES]) catch {
                            cx.err.store(1, .release);
                            return;
                        };
                        cx.store.readSlice(cx.lw.s13_entry, exp * NV_S13_BYTES, dst[NV_W13_BYTES .. NV_W13_BYTES + NV_S13_BYTES]) catch {
                            cx.err.store(1, .release);
                            return;
                        };
                        const off2 = NV_W13_BYTES + NV_S13_BYTES;
                        cx.store.readSlice(cx.lw.w2_entry, exp * NV_W2_BYTES, dst[off2 .. off2 + NV_W2_BYTES]) catch {
                            cx.err.store(1, .release);
                            return;
                        };
                        cx.store.readSlice(cx.lw.s2_entry, exp * NV_S2_BYTES, dst[off2 + NV_W2_BYTES .. off2 + NV_W2_BYTES + NV_S2_BYTES]) catch {
                            cx.err.store(1, .release);
                            return;
                        };
                    }
                }
            }.work);
            if (ctx.err.load(.acquire) != 0) {
                for (0..n_miss) |m| {
                    const i = miss_idx[m];
                    _ = c.nv_map.remove(keys[i]);
                    c.nv_slots[slot_idx[i]] = .{};
                }
                return error.ExpertReadFailed;
            }
        }

        const am13 = lw.amax13.?;
        const am2 = lw.amax2.?;
        const d13 = math.roundBf16(lw.denom13);
        const d2 = math.roundBf16(lw.denom2);
        for (0..8) |i| {
            const base = @as(usize, slot_idx[i]) * NV_EXPERT_BYTES;
            const p = c.nv_slab.ptr + base;
            out_tasks[i] = .{
                .w13 = p,
                .s13 = p + NV_W13_BYTES,
                .w2 = p + NV_W13_BYTES + NV_S13_BYTES,
                .s2 = p + NV_W13_BYTES + NV_S13_BYTES + NV_W2_BYTES,
                .phi13 = math.roundBf16(am13[ids[i]]) / d13,
                .phi2 = math.roundBf16(am2[ids[i]]) / d2,
            };
        }
    }

    pub fn fetchMxfp8(
        c: *ExpertCache,
        pool: *pool_mod.Pool,
        store: *const st.Store,
        layer: u32,
        lw: *const LayerWeights,
        ids: *const [8]u32,
        out_tasks: *[8]math.Mxfp8ExpertTask,
    ) !void {
        var keys: [8]u32 = undefined;
        var slot_idx: [8]u32 = undefined;
        var miss_idx: [8]usize = undefined;
        var n_miss: usize = 0;

        for (0..8) |i| keys[i] = (layer << 8) | ids[i];
        for (0..8) |i| {
            if (c.mx_map.get(keys[i])) |si| {
                c.mx_slots[si].used = true;
                slot_idx[i] = si;
                c.mx_hits += 1;
            } else {
                const si = allocSlot(c.mx_slots, &c.mx_map, &c.mx_hand, &keys);
                c.mx_slots[si] = .{ .key = keys[i], .used = true };
                try c.mx_map.put(c.gpa, keys[i], si);
                slot_idx[i] = si;
                miss_idx[n_miss] = i;
                n_miss += 1;
                c.mx_misses += 1;
            }
        }

        if (n_miss > 0) {
            const Ctx = struct {
                store: *const st.Store,
                lw: *const LayerWeights,
                slab: []u8,
                ids: *const [8]u32,
                slot_idx: *const [8]u32,
                miss_idx: *const [8]usize,
                n_miss: usize,
                err: std.atomic.Value(u32) = .init(0),
            };
            var ctx = Ctx{
                .store = store,
                .lw = lw,
                .slab = c.mx_slab,
                .ids = ids,
                .slot_idx = &slot_idx,
                .miss_idx = &miss_idx,
                .n_miss = n_miss,
            };
            pool.run(&ctx, struct {
                fn work(raw: *anyopaque, wid: usize, nw: usize) void {
                    const cx: *Ctx = @ptrCast(@alignCast(raw));
                    var m: usize = wid;
                    while (m < cx.n_miss) : (m += nw) {
                        const i = cx.miss_idx[m];
                        const exp: u64 = cx.ids[i];
                        const base = @as(usize, cx.slot_idx[i]) * MX_EXPERT_BYTES;
                        const dst = cx.slab[base .. base + MX_EXPERT_BYTES];
                        cx.store.readSlice(cx.lw.w13_entry, exp * MX_W13_BYTES, dst[0..MX_W13_BYTES]) catch {
                            cx.err.store(1, .release);
                            return;
                        };
                        cx.store.readSlice(cx.lw.s13_entry, exp * MX_S13_BYTES, dst[MX_W13_BYTES .. MX_W13_BYTES + MX_S13_BYTES]) catch {
                            cx.err.store(1, .release);
                            return;
                        };
                        const off2 = MX_W13_BYTES + MX_S13_BYTES;
                        cx.store.readSlice(cx.lw.w2_entry, exp * MX_W2_BYTES, dst[off2 .. off2 + MX_W2_BYTES]) catch {
                            cx.err.store(1, .release);
                            return;
                        };
                        cx.store.readSlice(cx.lw.s2_entry, exp * MX_S2_BYTES, dst[off2 + MX_W2_BYTES .. off2 + MX_W2_BYTES + MX_S2_BYTES]) catch {
                            cx.err.store(1, .release);
                            return;
                        };
                    }
                }
            }.work);
            if (ctx.err.load(.acquire) != 0) {
                for (0..n_miss) |m| {
                    const i = miss_idx[m];
                    _ = c.mx_map.remove(keys[i]);
                    c.mx_slots[slot_idx[i]] = .{};
                }
                return error.ExpertReadFailed;
            }
        }

        for (0..8) |i| {
            const base = @as(usize, slot_idx[i]) * MX_EXPERT_BYTES;
            const p = c.mx_slab.ptr + base;
            out_tasks[i] = .{
                .w13 = p,
                .s13 = p + MX_W13_BYTES,
                .w2 = p + MX_W13_BYTES + MX_S13_BYTES,
                .s2 = p + MX_W13_BYTES + MX_S13_BYTES + MX_W2_BYTES,
            };
        }
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    store: st.Store,
    pool: *pool_mod.Pool,
    expert_cache: ExpertCache,
    plan: layer_plan.Plan,
    embed_entry: st.TensorEntry,
    embed_norm: []u16,
    norm: []u16,
    unembed: math.Matrix,
    output_query: []f32,
    cross_queries: []f32,
    cross_kv_queries: []f32,
    attn_queries: [23][]f32,
    mlp_queries: [24][]f32,
    layers: [24]LayerWeights,
    q8_bytes: usize = 0,
    resident_other_bytes: usize = 0,

    fn loadMatrix(gpa: std.mem.Allocator, store: *const st.Store, name: []const u8, n: usize, k: usize, use_q8: bool, q8_bytes: *usize, other_bytes: *usize) !math.Matrix {
        const entry = try store.get(name);
        if (!use_q8) {
            const buf = try store.loadAlloc(u16, name);
            other_bytes.* += buf.len * 2;
            return .{ .bf16 = .{ .data = buf, .n = n, .k = k } };
        }
        const q = try gpa.alloc(i8, n * k);
        errdefer gpa.free(q);
        const scales = try gpa.alloc(f32, n);
        errdefer gpa.free(scales);

        // Stream-quantize in <= 16 MiB chunks so load peak stays low.
        const chunk_rows: usize = @max(1, (8 * 1024 * 1024) / (k * 2));
        const scratch = try gpa.alloc(u16, @min(n, chunk_rows) * k);
        defer gpa.free(scratch);

        var row0: usize = 0;
        while (row0 < n) {
            const take = @min(n - row0, chunk_rows);
            const slice_bytes = take * k * 2;
            try store.readSlice(entry, @as(u64, row0) * k * 2, std.mem.sliceAsBytes(scratch[0 .. take * k]));
            for (0..take) |r| {
                const src = scratch[r * k .. (r + 1) * k];
                var amax: f32 = 0.0;
                for (src) |h| {
                    const a = @abs(math.bf16ToF32(h));
                    if (a > amax) amax = a;
                }
                const scale: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                scales[row0 + r] = scale;
                const dst = q[(row0 + r) * k .. (row0 + r + 1) * k];
                for (src, dst) |h, *o| {
                    const v = math.bf16ToF32(h) * inv;
                    const rounded = @round(v);
                    o.* = @intFromFloat(std.math.clamp(rounded, -127.0, 127.0));
                }
            }
            _ = slice_bytes;
            row0 += take;
        }
        q8_bytes.* += q.len + scales.len * 4;
        return .{ .q8 = .{ .q = q, .scales = scales, .n = n, .k = k } };
    }

    fn loadMatrixFmt(gpa: std.mem.Allocator, store: *const st.Store, comptime fmt: []const u8, args: anytype, n: usize, k: usize, use_q8: bool, q8_bytes: *usize, other_bytes: *usize) !math.Matrix {
        var nbuf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&nbuf, fmt, args);
        return loadMatrix(gpa, store, name, n, k, use_q8, q8_bytes, other_bytes);
    }

    pub fn load(gpa: std.mem.Allocator, dir: []const u8, cache_mb: usize, use_q8: bool, num_threads: usize) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);

        var store = try st.Store.open(gpa, dir);
        errdefer store.deinit();

        const pool = try pool_mod.Pool.init(gpa, num_threads);
        errdefer pool.deinit();

        // Determine per-layer expert precision by checking whether w13_weight_amax exists.
        var precs: [24]layer_plan.Precision = undefined;
        for (0..24) |i| {
            var nbuf: [256]u8 = undefined;
            const amax_name = try std.fmt.bufPrint(&nbuf, "model.llm.layers.{d}.mlp.experts.w13_weight_amax", .{i});
            precs[i] = if (store.has(amax_name)) .nvfp4 else .mxfp8;
        }
        const text_cfg = cfg.Text{
            .hidden = 2304,
            .layers = 24,
            .vocab = 201024,
            .unpadded_vocab = 200058,
            .window = 1024,
            .d_rel = 16,
            .rel_extent = 1024,
            .log_floor = 8192,
            .block = 6,
            .experts = 128,
            .topk = 8,
            .expert_inter = 1152,
            .max_context = 1048576,
            .local = .{ .q = 24, .kv = 8, .dim = 128 },
            .global = .{ .q = 24, .kv = 8, .dim = 128 },
            .eps = 1e-6,
            .log_alpha = 0.1,
            .qk_clip = 22.627416997969522,
            .rel_clip = 8.0,
            .route_scale = 8.0,
            .gate_cap = 4.0,
            .up_cap = 25.0,
            .logit_cap = 30.0,
            .loop = .{ .passes = 3, .core_start = 6, .core_end = 18, .gate_rank = 64 },
        };
        const wp = try layer_plan.build(&text_cfg, &precs);

        var q8_bytes: usize = 0;
        var other_bytes: usize = 0;

        m.* = .{
            .gpa = gpa,
            .store = store,
            .pool = pool,
            .expert_cache = try ExpertCache.init(gpa, cache_mb),
            .plan = wp,
            .embed_entry = try store.get("model.llm.embed.weight"),
            .embed_norm = try store.loadAlloc(u16, "model.llm.embed_norm.weight"),
            .norm = try store.loadAlloc(u16, "model.llm.norm.weight"),
            .unembed = try loadMatrix(gpa, &store, "model.llm.unembed.weight", VOCAB, H, use_q8, &q8_bytes, &other_bytes),
            .output_query = try store.loadAlloc(f32, "model.llm.attn_res.output_query"),
            .cross_queries = try store.loadAlloc(f32, "model.llm.middle_cycle_cross_pass_queries"),
            .cross_kv_queries = try store.loadAlloc(f32, "model.llm.middle_cycle_cross_pass_kv_queries"),
            .attn_queries = undefined,
            .mlp_queries = undefined,
            .layers = undefined,
        };
        other_bytes += (m.embed_norm.len + m.norm.len) * 2 + (m.output_query.len + m.cross_queries.len + m.cross_kv_queries.len) * 4;

        for (&m.attn_queries, 0..) |*q, i| {
            q.* = try m.store.loadFmt(f32, "model.llm.attn_res.attn_queries.{d}", .{i});
            other_bytes += q.*.len * 4;
        }
        for (&m.mlp_queries, 0..) |*q, i| {
            q.* = try m.store.loadFmt(f32, "model.llm.attn_res.mlp_queries.{d}", .{i});
            other_bytes += q.*.len * 4;
        }

        for (&m.layers, 0..) |*l, i| {
            const layer: u32 = @intCast(i);
            const lp = wp.at(layer);
            const global = lp.kind == .global;
            const local_norm: []u16 = if (!global) try m.store.loadFmt(u16, "model.llm.layers.{d}.attn_norm.weight", .{layer}) else &.{};
            const q_norm = if (global) try m.store.loadFmt(u16, "model.llm.layers.{d}.q_input_norm.weight", .{layer}) else local_norm;
            const k_norm = if (global) try m.store.loadFmt(u16, "model.llm.layers.{d}.k_input_norm.weight", .{layer}) else local_norm;
            const v_norm = if (global) try m.store.loadFmt(u16, "model.llm.layers.{d}.v_input_norm.weight", .{layer}) else local_norm;

            const k_conv: Conv = if (!global)
                .{ .static = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.k_sconv.weight", .{layer}) }
            else
                .{ .dynamic = .{
                    .static_w = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.k_sconv.static_w", .{layer}),
                    .projection = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{layer}),
                } };
            const v_conv: Conv = if (!global)
                .{ .static = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.v_sconv.weight", .{layer}) }
            else
                .{ .dynamic = .{
                    .static_w = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.v_sconv.static_w", .{layer}),
                    .projection = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{layer}),
                } };

            var ctrls: ?[4]Controller = null;
            if (layer >= 6 and layer < 18) {
                var c_arr: [4]Controller = undefined;
                inline for (.{ "attn", "k", "v", "mlp" }, 0..) |role, j| {
                    c_arr[j] = .{
                        .down = try m.store.loadFmt(u16, "model.llm.layers.{d}.controllers." ++ role ++ ".down_weight", .{layer}),
                        .forget = try m.store.loadFmt(u16, "model.llm.layers.{d}.controllers." ++ role ++ ".forget_weight", .{layer}),
                        .gain = try m.store.loadFmt(u16, "model.llm.layers.{d}.controllers." ++ role ++ ".gain_weight", .{layer}),
                    };
                }
                ctrls = c_arr;
            }

            var am13: ?[]f32 = null;
            var d13: f32 = 1.0;
            var am2: ?[]f32 = null;
            var d2: f32 = 1.0;
            if (lp.precision == .nvfp4) {
                am13 = try m.store.loadFmt(f32, "model.llm.layers.{d}.mlp.experts.w13_weight_amax", .{layer});
                const d13s = try m.store.loadFmt(f32, "model.llm.layers.{d}.mlp.experts.w13_weight_outer_scale_denominator", .{layer});
                d13 = d13s[0];
                gpa.free(d13s);
                am2 = try m.store.loadFmt(f32, "model.llm.layers.{d}.mlp.experts.w2_weight_amax", .{layer});
                const d2s = try m.store.loadFmt(f32, "model.llm.layers.{d}.mlp.experts.w2_weight_outer_scale_denominator", .{layer});
                d2 = d2s[0];
                gpa.free(d2s);
            }

            l.* = .{
                .wq = try loadMatrixFmt(gpa, &m.store, "model.llm.layers.{d}.attn.wq_du.weight", .{layer}, Q_WIDTH, H, use_q8, &q8_bytes, &other_bytes),
                .wk = try loadMatrixFmt(gpa, &m.store, "model.llm.layers.{d}.attn.wk_dv.weight", .{layer}, KV_WIDTH, H, use_q8, &q8_bytes, &other_bytes),
                .wv = try loadMatrixFmt(gpa, &m.store, "model.llm.layers.{d}.attn.wv_dv.weight", .{layer}, KV_WIDTH, H, use_q8, &q8_bytes, &other_bytes),
                .wr = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.wr_du.weight", .{layer}),
                .wo = try loadMatrixFmt(gpa, &m.store, "model.llm.layers.{d}.attn.wo_ud.weight", .{layer}, H, Q_WIDTH, use_q8, &q8_bytes, &other_bytes),
                .gate = try loadMatrixFmt(gpa, &m.store, "model.llm.layers.{d}.attn.gate_attn.weight", .{layer}, Q_WIDTH, H, use_q8, &q8_bytes, &other_bytes),
                .sink = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{layer}),
                .q_scale = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{layer}),
                .rel_scale = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{layer}),
                .rel_projection = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{layer}),
                .k_conv = k_conv,
                .v_conv = v_conv,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .v_norm = v_norm,
                .attn_conv = try m.store.loadFmt(u16, "model.llm.layers.{d}.attn_sconv.weight", .{layer}),
                .mlp_norm = try m.store.loadFmt(u16, "model.llm.layers.{d}.mlp_norm.weight", .{layer}),
                .mlp_conv = try m.store.loadFmt(u16, "model.llm.layers.{d}.mlp_sconv.weight", .{layer}),
                .router_weight = try m.store.loadFmt(u16, "model.llm.layers.{d}.mlp.gate.weight", .{layer}),
                .router_bias = try m.store.loadFmt(f32, "model.llm.layers.{d}.mlp.gate.bias", .{layer}),
                .controllers = ctrls,
                .precision = lp.precision,
                .w13_entry = try m.store.getFmt("model.llm.layers.{d}.mlp.experts.w13_weight", .{layer}),
                .s13_entry = try m.store.getFmt("model.llm.layers.{d}.mlp.experts.w13_weight_scale", .{layer}),
                .w2_entry = try m.store.getFmt("model.llm.layers.{d}.mlp.experts.w2_weight", .{layer}),
                .s2_entry = try m.store.getFmt("model.llm.layers.{d}.mlp.experts.w2_weight_scale", .{layer}),
                .amax13 = am13,
                .denom13 = d13,
                .amax2 = am2,
                .denom2 = d2,
            };
        }

        m.q8_bytes = q8_bytes;
        m.resident_other_bytes = other_bytes;
        m.store.setNoCache();
        if (use_q8) {
            std.log.info("inkling2 cpu resident_q8: 121 matrices -> {d:.1} MiB", .{@as(f64, @floatFromInt(q8_bytes)) / (1024.0 * 1024.0)});
        }
        return m;
    }

    pub fn deinit(m: *Model) void {
        m.expert_cache.deinit();
        m.pool.deinit();
        m.store.deinit();
        // OS reclaims remaining allocations on process exit or we can free explicitly if needed.
        m.gpa.destroy(m);
    }

    pub fn readEmbedRow(m: *const Model, token_id: u32, dst_bf16: *[H]u16) !void {
        const off: u64 = @as(u64, token_id) * H * 2;
        try m.store.readSlice(m.embed_entry, off, std.mem.sliceAsBytes(dst_bf16));
    }
};
