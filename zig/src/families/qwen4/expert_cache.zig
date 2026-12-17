//! Bounded routed-expert residency for the Metal pooled path (TF_QWEN4_EXPERT_CACHE_MB). Each layer's NVFP4 experts
//! stay in the checkpoint and are read on demand (uncached reads) into fixed shared-buffer slots through the core FSR
//! arena and its CLOCK eviction; the arena's persistent map is the indexed expert kernels' slot map, so the kernels,
//! their arithmetic and their bytes are those of the resident pool. Catalog after the Android NVFP4 pool.
const std = @import("std");
const fsr = @import("core").fsr;

/// The byte cap for the routed-expert slots, or null (unset, empty or 0): every expert stays resident.
pub fn budget() !?u64 {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_CACHE_MB") orelse return null;
    const text = std.mem.span(raw);
    if (text.len == 0) return null;
    const mb = std.fmt.parseInt(u64, text, 10) catch return error.Qwen4ExpertCacheBudget;
    if (mb == 0) return null;
    return try std.math.mul(u64, mb, 1 << 20);
}

const heat_one: u32 = 1 << 16;

pub const projections = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
pub const suffixes = [_][]const u8{ "weight", "weight_scale" };
/// An expert's stored components: its three projections' codes as one span, and their scales as another (the
/// checkpoint keeps each run contiguous), so a miss is two reads. The 4-byte global scales live on the host.
pub const components = 2;
pub const Expert = [components]fsr.reader.Span;
pub const Plan = fsr.plan.Pool;
const read_pool = @import("read_pool.zig");
const trace = @import("expert_trace.zig");
const ahead = @import("expert_forecast.zig");
const lat = @import("expert_lat.zig");
const warm = @import("gpu_warm.zig");
const env = @import("expert_env.zig");
const Trust = @import("expert_split.zig").Trust;
/// Where each projection's codes and scales sit inside a slot (the same for every expert).
pub const Layout = struct { w_off: [3]usize, w_len: [3]usize, s_off: [3]usize, s_len: [3]usize };

/// Keys run layer * (experts + 1) + id: the route's sentinel id (= experts, the shared expert's slot) owns a key per
/// layer that is never demanded, so its map entry stays absent (0xffffffff, the kernels' unmapped slot).
pub fn keysPerLayer(experts: usize) usize {
    return experts + 1;
}

/// The slab strides, the plan for `requested` bytes and the persistent map, before any allocation.
pub fn plan(requested: u64, strides: [components]usize, layers: usize, experts: usize, topk: usize) !Plan {
    var parts: [components]u64 = undefined;
    for (strides, 0..) |s, i| parts[i] = s;
    return fsr.plan.poolOf(components, requested, parts, layers * keysPerLayer(experts), topk);
}

/// The slot map: a row of ids per layer, and one more for the split's late map (expert_split.zig).
pub fn mapBytes(layers: usize, experts: usize) usize {
    return (layers + 1) * keysPerLayer(experts) * 4;
}

const source = @import("expert_source.zig");
const q2_file = @import("expert_q2_file.zig");
pub const Piece = source.Piece;
pub const Split = source.Split;
pub const Source = source.Source;
const split_shift = source.split_shift;

fn span(ck: anytype, name: []const u8) !fsr.reader.Span {
    var found: ?fsr.reader.Span = null;
    for (ck.files.items, 0..) |*f, i| if (f.names.get(name)) |e| {
        if (found != null) return error.DuplicateTensor;
        found = .{ .file = i, .offset = try std.math.add(u64, f.data, e.begin), .length = e.end - e.begin };
    };
    return found orelse error.MissingTensor;
}

/// Header-only spans of every expert's two stored runs (codes, scales). A slot lays each run out as the first
/// expert stores it; an expert stored the same way is one span, one cut by a shard boundary or stored in another
/// order a Split of its pieces.
/// `extra`: one more layer of experts after the model's, each expert's tensors named `extra` + its number + "." +
/// projection + "." + suffix (the MTP head's 4-bit experts, mtp_experts.zig); its keys follow the last layer's.
pub fn catalog(a: std.mem.Allocator, ck: anytype, prefix: []const u8, layers: usize, experts: usize, extra: ?[]const u8) !struct { spans: []Expert, strides: [components]usize, layout: Layout, splits: []Split } {
    if (layers == 0 or experts == 0) return error.InvalidPoolShape;
    const per = keysPerLayer(experts);
    const all = layers + @intFromBool(extra != null);
    const spans = try a.alloc(Expert, all * per);
    errdefer a.free(spans);
    var splits: std.ArrayList(Split) = .empty;
    errdefer splits.deinit(a);
    var layout: ?Layout = null;
    var name: [320]u8 = undefined;
    const virtual = ck.files.items.len;
    for (0..all) |layer| {
        for (0..experts) |expert| {
            const key = layer * per + expert;
            var parts: [2][3]fsr.reader.Span = undefined;
            for (projections, 0..) |projection, p| for (suffixes, 0..) |suffix, c| {
                const s = try span(ck, if (layer < layers)
                    try std.fmt.bufPrint(&name, "{s}layers.{d}.mlp.experts.{d}.{s}.{s}", .{ prefix, layer, expert, projection, suffix })
                else
                    try std.fmt.bufPrint(&name, "{s}{d}.{s}.{s}", .{ extra.?, expert, projection, suffix }));
                if (s.length == 0) return error.BadExpertTensor;
                parts[c][p] = s;
            };
            for (0..3) |p| if (parts[0][p].length % 8 != 0 or parts[0][p].length / 8 != parts[1][p].length) return error.InvalidNvfp4ExpertLayout;
            if (layout == null) {
                // the first expert fixes the slot layout: each run as stored, which must be one contiguous range
                var l: Layout = undefined;
                for (parts, 0..) |run, c| {
                    var lo: u64 = std.math.maxInt(u64);
                    var total: usize = 0;
                    for (run) |sp| {
                        if (sp.file != run[0].file) return error.Qwen4ExpertRunNotContiguous;
                        lo = @min(lo, sp.offset);
                        total += sp.length;
                    }
                    for (run, 0..) |sp, i| for (run[i + 1 ..]) |t| {
                        if (sp.offset < t.offset + t.length and t.offset < sp.offset + sp.length) return error.Qwen4ExpertRunNotContiguous;
                    };
                    for (run, 0..) |sp, p| {
                        if (sp.offset + sp.length > lo + total) return error.Qwen4ExpertRunNotContiguous;
                        if (c == 0) {
                            l.w_off[p] = @intCast(sp.offset - lo);
                            l.w_len[p] = sp.length;
                        } else {
                            l.s_off[p] = @intCast(sp.offset - lo);
                            l.s_len[p] = sp.length;
                        }
                    }
                }
                layout = l;
            }
            const l = layout.?;
            for (parts, 0..) |run, c| {
                const off = if (c == 0) l.w_off else l.s_off;
                const len = if (c == 0) l.w_len else l.s_len;
                const total = len[0] + len[1] + len[2];
                var lo: u64 = std.math.maxInt(u64);
                for (run, 0..) |sp, p| {
                    if (sp.length != len[p]) return error.Qwen4ExpertLayoutVaries;
                    lo = @min(lo, sp.offset);
                }
                const same = for (run, 0..) |sp, p| {
                    if (sp.file != run[0].file or sp.offset != lo + off[p]) break false;
                } else true;
                if (same) {
                    spans[key][c] = .{ .file = run[0].file, .offset = lo, .length = total };
                    continue;
                }
                // pieces in slot order, neighbours merged when contiguous both in the file and in the slot
                var order: [3]usize = .{ 0, 1, 2 };
                std.mem.sort(usize, &order, off, struct {
                    fn lt(o: [3]usize, x: usize, y: usize) bool {
                        return o[x] < o[y];
                    }
                }.lt);
                var sp: Split = .{ .pieces = undefined, .count = 0 };
                for (order) |p| {
                    const r = run[p];
                    if (sp.count > 0) {
                        const last = &sp.pieces[sp.count - 1];
                        if (last.file == r.file and last.offset + last.length == r.offset and last.slot_offset + last.length == off[p]) {
                            last.length += r.length;
                            continue;
                        }
                    }
                    sp.pieces[sp.count] = .{ .file = r.file, .offset = r.offset, .length = r.length, .slot_offset = off[p] };
                    sp.count += 1;
                }
                spans[key][c] = .{ .file = virtual, .offset = @as(u64, splits.items.len) << split_shift, .length = total };
                try splits.append(a, sp);
            }
        }
        // The sentinel's key is never demanded or read; it carries a valid span only for the arena's admission.
        spans[layer * per + experts] = spans[layer * per];
    }
    const l = layout.?;
    return .{ .spans = spans, .strides = .{ l.w_len[0] + l.w_len[1] + l.w_len[2], l.s_len[0] + l.s_len[1] + l.s_len[2] }, .layout = l, .splits = try splits.toOwnedSlice(a) };
}

pub const Gate = @import("expert_gate.zig").Gate;

pub fn Cache(comptime B: type) type {
    return struct {
        const Self = @This();
        const Arena = fsr.arena.ArenaOf(Source, components);
        a: std.mem.Allocator,
        files: []fsr.file.File,
        spans: []Expert,
        splits: []Split,
        /// TF_QWEN4_EXPERT_Q2: every key's FP4 codes run as cataloged; its span in `spans` names the slot's 2-bit
        /// codes (expert_source.zig q2File). Empty: the slots hold the codes as stored.
        q2_runs: []fsr.reader.Span = &.{},
        /// TF_QWEN4_EXPERT_Q2_FILE: `files` and then the pre-converted 2-bit file (its last); empty: none.
        pre_files: []fsr.file.File = &.{},
        arena: Arena,
        /// codes and scales: one slot per expert, `plan.slots` slots; `globals` per projection: a float per slot.
        buffers: [components]B.Buffer,
        globals: [projections.len][*]f32,
        /// every key's three global scales (gate, up, down), written into its slot at each demand
        host_globals: []f32,
        /// every key's demand count, aged per forward (the arena's victims are its coldest); empty under `clock`
        heat: []u32,
        /// which predicted experts are read ahead (TF_QWEN4_EXPERT_FORECAST_MIN); null: the ranks in order
        odds: ?ahead.Odds,
        /// per-(layer, expert) residual logit bias (TF_QWEN4_EXPERT_FORECAST_HIST); null: off
        history: ?ahead.History = null,
        /// TF_QWEN4_EXPERT_SPLIT: which resident experts the GPU may compute before the gate; null: none.
        split: ?Trust,
        layout: Layout,
        readers: *read_pool.Pool,
        map: B.Buffer,
        plan: Plan,
        experts: usize,
        keys: []usize,
        demands: usize = 0,
        pipe: ?*Pipe = null,
        /// The next gate value: the GPU sets `ticket`, the host `ticket + 1`.
        ticket: u64 = 0,
        every: usize,
        forecast_width: usize,
        hit_cap: u32 = 0,
        hit_unique: [hit_window]u8 = @splat(0),
        hit_misses: [hit_window]u8 = @splat(0),
        hit_pos: usize = 0,
        hit_filled: usize = 0,
        hit_sum_unique: u32 = 0,
        hit_sum_misses: u32 = 0,
        adaptive_paused: std.atomic.Value(bool) = .init(false),
        adaptive_skips: u64 = 0,
        fail_layer: ?usize,
        forecasts: usize = 0,
        /// Host wall time (ns) per phase of routedPooled: the route's drain, demand (reads and waits), forecast setup.
        ns_drain: u64 = 0,
        ns_demand: u64 = 0,
        ns_forecast: u64 = 0,
        /// The layer after the model's whose experts come from the extra file (`open`), or null.
        extra_layer: ?usize = null,
        /// The rows of a decode forward: 1, or 2 while a drafted token rides with every decode token (mtp_gpu.zig).
        /// A demand of up to this many rows is split and its read-ahead is chosen like one row's.
        pair_rows: usize = 1,
        /// Percent: the chance that the drafted token of the forward under way is the model's own (the caller's
        /// estimate); the second row's read-ahead chances are scaled by it.
        second_chance: u32 = 100,

        const hit_window = 64;

        /// `buffers` and `map` come from the caller's tracked allocations (shared storage) and outlive the cache.
        /// `extra` (see `catalog`): a layer of keys after the model's `model_layers`, demanded as layer
        /// `model_layers`; the plan and the map are for the layers with it.
        /// `q2` (TF_QWEN4_EXPERT_Q2, fast mode): a slot holds the codes at 2 bits a weight (expert_q2.zig), so its
        /// codes stride, and the plan's, is half the catalog's; `layout` stays the catalog's (FP4) one.
        pub fn open(a: std.mem.Allocator, ck: anytype, prefix: []const u8, model_layers: usize, experts: usize, topk: usize, p: Plan, buffers: [components]B.Buffer, globals: [projections.len]B.Buffer, map: B.Buffer, extra: ?[]const u8, q2: bool) !*Self {
            const out = try a.create(Self);
            errdefer a.destroy(out);
            const cat = try catalog(a, ck, prefix, model_layers, experts, extra);
            const layers = model_layers + @intFromBool(extra != null);
            errdefer a.free(cat.spans);
            errdefer a.free(cat.splits);
            var strides = cat.strides;
            var q2_runs: []fsr.reader.Span = &.{};
            errdefer a.free(q2_runs);
            if (q2) {
                if (strides[0] % 2 != 0) return error.Qwen4ExpertQ2Layout;
                strides[0] /= 2;
                q2_runs = try a.alloc(fsr.reader.Span, cat.spans.len);
                for (cat.spans, q2_runs, 0..) |*sp, *fp4, key| {
                    fp4.* = sp[0];
                    sp[0] = .{ .file = source.q2File(ck.files.items.len), .offset = @as(u64, key) << split_shift, .length = strides[0] };
                }
            }
            const files = try a.alloc(fsr.file.File, ck.files.items.len);
            errdefer a.free(files);
            var opened: usize = 0;
            errdefer for (files[0..opened]) |f| f.close();
            const nocache = env.nocache();
            for (ck.files.items, files) |*f, *dst| {
                dst.* = if (nocache) try fsr.file.File.open(f.path) else try fsr.file.File.openCached(f.path);
                opened += 1;
            }
            var slabs: [components][]u8 = undefined;
            for (&slabs, buffers, strides) |*slab, buffer, stride| {
                const n = try std.math.mul(usize, p.slots, stride);
                if (buffer.length() < n) return error.Qwen4ExpertCacheSlab;
                slab.* = buffer.contents()[0..n];
            }
            const n_keys = layers * keysPerLayer(experts);
            if (map.length() < mapBytes(layers, experts)) return error.Qwen4ExpertCacheSlab;
            const m: [*]i32 = @ptrCast(@alignCast(map.contents()));
            const late: []u32 = @ptrCast(m[n_keys..][0..keysPerLayer(experts)]);
            var split: ?Trust = if (@import("expert_split.zig").fromEnv() and topk <= @import("expert_split.zig").max) try Trust.init(a, p.slots, late) else null;
            errdefer if (split) |*x| x.deinit(a);
            const keys = try a.alloc(usize, @max(p.slots, topk));
            errdefer a.free(keys);
            for (globals) |g| if (g.length() < p.slots * 4) return error.Qwen4ExpertCacheSlab;
            const host_globals = try a.alloc(f32, n_keys * projections.len);
            errdefer a.free(host_globals);
            @memset(host_globals, 0);
            const heat = try a.alloc(u32, if (env.heat()) n_keys else 0);
            errdefer a.free(heat);
            @memset(heat, 0);
            const least = if (heat.len != 0) ahead.minFromEnv() else 0;
            var odds: ?ahead.Odds = if (least != 0) try ahead.Odds.init(a, n_keys, layers, least) else null;
            errdefer if (odds) |*o| o.deinit(a);
            const use_hist = ahead.histFromEnv();
            var history: ?ahead.History = if (use_hist) try ahead.History.init(a, layers, experts) else null;
            errdefer if (history) |*h| h.deinit(a);
            const hit_cap = ahead.hitCapFromEnv();
            // a 2-bit read's FP4 codes go through a reader's scratch: one whole run of them
            const readers = try read_pool.Pool.create(a, read_pool.threadsFromEnv(), if (q2) cat.strides[0] else 0);
            errdefer readers.destroy();
            // TF_QWEN4_EXPERT_Q2_FILE: the codes already at 2 bits (written here first with TF_QWEN4_EXPERT_Q2_WRITE=1)
            var pre_files: []fsr.file.File = &.{};
            var pre_keys: usize = 0;
            errdefer if (pre_files.len != 0) {
                pre_files[files.len].close();
                a.free(pre_files);
            };
            if (q2) if (q2_file.pathFromEnv()) |name| {
                var path_buf: [std.fs.max_path_bytes]u8 = undefined;
                const path = try q2_file.resolve(&path_buf, name, ck.files.items[0].path);
                // the file holds the model's own layers; an MTP head's layer after them converts as it is read
                const own_keys = model_layers * keysPerLayer(experts);
                const own_files = files.len - @intFromBool(extra != null);
                const layout: q2_file.Layout = .{ .files = files, .own = own_files, .runs = q2_runs, .splits = cat.splits, .stride = strides[0] };
                if (q2_file.writeFromEnv()) try q2_file.write(a, path, .{ .files = files, .splits = cat.splits, .q2_runs = q2_runs, .pool = readers }, own_keys, strides[0], q2_file.fingerprint(files, own_files, q2_runs[0..own_keys], cat.splits, strides[0]));
                const opened_file = try q2_file.open(path, layout, !nocache);
                const pre = opened_file.file;
                errdefer pre.close();
                pre_keys = opened_file.keys;
                pre_files = try a.alloc(fsr.file.File, files.len + 1);
                @memcpy(pre_files[0..files.len], files);
                pre_files[files.len] = pre;
            };
            out.* = .{
                .a = a,
                .files = files,
                .spans = cat.spans,
                .splits = cat.splits,
                .q2_runs = q2_runs,
                .pre_files = pre_files,
                .arena = try Arena.initMapped(a, .{ .files = files, .splits = cat.splits, .q2_runs = q2_runs, .pre_files = pre_files, .pre_keys = pre_keys, .pool = readers }, cat.spans, strides, slabs, m[0..n_keys]),
                .buffers = buffers,
                .globals = .{ @ptrCast(@alignCast(globals[0].contents())), @ptrCast(@alignCast(globals[1].contents())), @ptrCast(@alignCast(globals[2].contents())) },
                .host_globals = host_globals,
                .heat = heat,
                .odds = odds,
                .history = history,
                .split = split,
                .layout = cat.layout,
                .readers = readers,
                .map = map,
                .plan = p,
                .experts = experts,
                .keys = keys,
                .every = trace.statsEvery(),
                .forecast_width = ahead.widthFromEnv(),
                .hit_cap = hit_cap,
                .fail_layer = env.failLayer(),
                .extra_layer = if (extra != null) model_layers else null,
            };
            if (heat.len != 0) out.arena.clock.heat = .{ .of = heat, .per = keysPerLayer(experts), .groups = layers };
            lat.init(model_layers);
            // fast mode: how many slots the same request gives at 4 bits, beside the 2-bit count
            var tail: [64]u8 = undefined;
            const q2_text = if (!q2) "" else std.fmt.bufPrint(&tail, " q2=1 slots_4bit={d} q2_file_keys={d}", .{ if (plan(p.requested, cat.strides, layers, experts, topk)) |four| four.slots else |_| 0, pre_keys }) catch "";
            std.debug.print("QWEN4_EXPERT_CACHE slots={d} ({d:.1} per layer) slab_mb={d:.1} expert_kb={d:.1} requested_mb={d} split_runs={d} readers={d} policy={s} nocache={d} thread_qos={d} forecast_min={d} forecast_src={s} ahead_join={d} ahead_hostk={d} ahead_qos={d} ahead_chunk_kb={d} preempt={d} forecast_hist={d} forecast_hit_cap={d}{s}\n", .{ p.slots, @as(f64, @floatFromInt(p.slots)) / @as(f64, @floatFromInt(layers)), mb(p.slabs), @as(f64, @floatFromInt(p.stride)) / 1024.0, p.requested >> 20, cat.splits.len, readers.threads.len, if (heat.len != 0) "lfu" else "clock", @intFromBool(nocache), @intFromBool(read_pool.qosFromEnv()), least, @tagName(ahead.source()), @intFromBool(ahead.joined()), @intFromBool(ahead.hostTopK()), @intFromBool(read_pool.aheadQosFromEnv()), readers.ahead_chunk >> 10, @intFromBool(readers.preempt), @intFromBool(use_hist), hit_cap, q2_text });
            return out;
        }

        pub fn close(s: *Self) void {
            if (s.pipe) |p| {
                p.stopAndJoin();
                s.a.free(p.ids);
                if (p.logits.len != 0) s.a.free(p.logits);
                s.a.destroy(p);
                s.pipe = null;
            }
            s.report("close");
            if (s.readers.times) |t| t.print();
            lat.summary();
            @import("gpu_stages.zig").summary();
            s.arena.deinit();
            s.readers.destroy();
            s.a.free(s.host_globals);
            s.a.free(s.heat);
            if (s.odds) |*o| o.deinit(s.a);
            if (s.history) |*h| h.deinit(s.a);
            if (s.split) |*x| x.deinit(s.a);
            for (s.files) |f| f.close();
            s.a.free(s.files);
            s.a.free(s.spans);
            s.a.free(s.splits);
            s.a.free(s.q2_runs);
            if (s.pre_files.len != 0) {
                s.pre_files[s.files.len].close();
                s.a.free(s.pre_files);
            }
            s.a.free(s.keys);
            s.a.destroy(s);
        }

        /// `layer`'s experts' global scales of projection `p` (gate, up, down).
        pub fn setGlobals(s: *Self, layer: usize, p: usize, values: []const f32) !void {
            if (p >= projections.len or values.len != s.experts) return error.Qwen4ExpertPool;
            const base = layer * keysPerLayer(s.experts);
            for (values, 0..) |v, e| s.host_globals[(base + e) * projections.len + p] = v;
        }

        pub fn capacity(s: *const Self) usize {
            return s.plan.slots;
        }

        /// The byte offset of `layer`'s experts + 1 entries in the slot map.
        pub fn mapOffset(s: *const Self, layer: usize) usize {
            return layer * keysPerLayer(s.experts) * 4;
        }

        /// The late map's offset in the slot map when a demand of `rows` rows is split (expert_split.zig), else null.
        pub fn splitOffset(s: *const Self, rows: usize) ?usize {
            return if (s.split != null and rows <= s.pair_rows) s.arena.clock.map.len * 4 else null;
        }

        /// The caller has drained every command that read the previous demand. `picks` holds rows x `stride` ids,
        /// the first `topk` of each row routed; on return those experts are published in the slot map and leased
        /// until the next demand.
        pub fn demand(s: *Self, layer: usize, picks: []const u32, rows: usize, stride: usize, topk: usize) !void {
            if (rows * topk > s.keys.len or picks.len < rows * stride) return error.Qwen4ExpertCacheUnion;
            // the extra layer's demand comes between forwards: it is none of the latency log's
            const logged = lat.on and layer != s.extra_layer;
            if (layer != s.extra_layer) lat.forward(rows);
            if (s.fail_layer == layer) return error.ShortRead;
            var n: usize = 0;
            const base = layer * keysPerLayer(s.experts);
            for (0..rows) |r| for (picks[r * stride ..][0..topk]) |id| {
                if (id >= s.experts) return error.InvalidExpert;
                s.keys[n] = base + id;
                n += 1;
            };
            if (s.arena.clock.heat) |*h| {
                // a lower layer than the last demand's: a new forward
                if (layer < h.here) {
                    for (s.heat) |*x| x.* = @intCast(@as(u64, x.*) * 9 / 10);
                    if (s.odds) |*o| o.age();
                }
                h.here = layer;
            }
            const prev_unique = s.arena.unique_demand_keys;
            const misses = s.arena.demand_misses;
            if (s.split) |*x| if (rows <= s.pair_rows) x.before(&s.arena.clock, s.keys[0..n]);
            if (logged) lat.routed(layer, rows, s.arena.aheadState(s.keys[0..n]));
            try s.arena.demand(s.keys[0..n]);
            if (s.hit_cap != 0 and rows <= s.pair_rows and layer != s.extra_layer) {
                const du: u32 = @intCast(@min(s.arena.unique_demand_keys - prev_unique, 255));
                const dm: u32 = @intCast(@min(s.arena.demand_misses - misses, 255));
                s.hit_sum_unique = s.hit_sum_unique - s.hit_unique[s.hit_pos] + du;
                s.hit_sum_misses = s.hit_sum_misses - s.hit_misses[s.hit_pos] + dm;
                s.hit_unique[s.hit_pos] = @intCast(du);
                s.hit_misses[s.hit_pos] = @intCast(dm);
                s.hit_pos = (s.hit_pos + 1) % hit_window;
                if (s.hit_filled < hit_window) s.hit_filled += 1;
                if (s.hit_filled >= 32 and s.hit_sum_unique > 0) {
                    const hits = s.hit_sum_unique - s.hit_sum_misses;
                    const hit_pct = hits * 100 / s.hit_sum_unique;
                    const was_paused = s.adaptive_paused.load(.monotonic);
                    const resume_at = if (s.hit_cap > 4) s.hit_cap - 4 else 0;
                    const now_paused = if (was_paused) hit_pct >= resume_at else hit_pct >= s.hit_cap;
                    if (now_paused != was_paused) s.adaptive_paused.store(now_paused, .release);
                }
            }
            s.arena.clock.passed(base, keysPerLayer(s.experts));
            if (s.odds) |*o| o.settle(layer, s.keys[0..n]);
            // the arena's read tickets of this demand (its misses) are still in `jobs`
            if (trace.on()) trace.write('D', layer, base, picks, rows, stride, topk, s.arena.jobs[0..@intCast(s.arena.demand_misses - misses)]);
            if (@import("mtp_routes.zig").sink) |routes| routes.note(layer, picks, rows, topk);
            // Each leased slot's global scales: nothing in flight reads these slots (the caller drained).
            const clock = &s.arena.clock;
            for (clock.current[0..clock.current_count]) |key| {
                const at = clock.map[key];
                if (at < 0) return error.ExpertNotReady;
                // split: a slot that already holds this key's scales is not written (the GPU may be reading it)
                if (s.split == null or s.split.?.dress(@intCast(at), key)) for (s.globals, 0..) |g, p| {
                    g[@intCast(at)] = s.host_globals[key * projections.len + p];
                };
                if (s.heat.len != 0) s.heat[key] +|= heat_one;
            }
            if (s.split) |*x| if (rows <= s.pair_rows) x.after(clock.map, s.keys[0..n], base);
            clock.epoch +%= 1; // what is resident now was so before this demand's gate is set (Cache.steady)
            s.demands += 1;
            if (s.every != 0 and s.demands % s.every == 0) s.report("run");
        }

        /// Whole-prompt layer-major prefill demand: `unique_ids` holds the deduplicated expert ids for `layer`
        /// across all `rows` prompt tokens (at most `s.experts <= s.plan.slots`), made resident in one pass.
        pub fn demandUnique(s: *Self, layer: usize, unique_ids: []const u32, rows: usize) !void {
            if (unique_ids.len > s.keys.len) return error.Qwen4ExpertCacheUnion;
            lat.forward(rows);
            if (s.fail_layer == layer) return error.ShortRead;
            const base = layer * keysPerLayer(s.experts);
            for (unique_ids, 0..) |id, i| {
                if (id >= s.experts) return error.InvalidExpert;
                s.keys[i] = base + id;
            }
            const n = unique_ids.len;
            if (s.arena.clock.heat) |*h| {
                if (layer < h.here) {
                    for (s.heat) |*x| x.* = @intCast(@as(u64, x.*) * 9 / 10);
                    if (s.odds) |*o| o.age();
                }
                h.here = layer;
            }
            if (lat.on) lat.routed(layer, rows, s.arena.aheadState(s.keys[0..n]));
            try s.arena.demand(s.keys[0..n]);
            s.arena.clock.passed(base, keysPerLayer(s.experts));
            if (s.odds) |*o| o.settle(layer, s.keys[0..n]);
            const clock = &s.arena.clock;
            for (clock.current[0..clock.current_count]) |key| {
                const at = clock.map[key];
                if (at < 0) return error.ExpertNotReady;
                if (s.split == null or s.split.?.dress(@intCast(at), key)) for (s.globals, 0..) |g, p| {
                    g[@intCast(at)] = s.host_globals[key * projections.len + p];
                };
                if (s.heat.len != 0) s.heat[key] +|= heat_one;
            }
            clock.epoch +%= 1;
            s.demands += 1;
            if (s.every != 0 and s.demands % s.every == 0) s.report("run");
        }

        /// Whole-layer async read-ahead for layer-major prefill: schedules all experts of `layer` onto the
        /// arena's background read-ahead worker into unleased slots, overlapping flash I/O with GPU execution
        /// of the current layer's Pass 2 and the next layer's Pass 1.
        pub fn forecastLayer(s: *Self, layer: usize) !void {
            const base = layer * keysPerLayer(s.experts);
            const n = @min(s.experts, s.keys.len);
            if (n == 0) return;
            for (0..n) |id| s.keys[id] = base + id;
            try s.arena.forecast(s.keys[0..n]);
            s.forecasts += 1;
        }

        /// Post-prefill cache warm-up: releases the last prefill layer's leases (caller has drained the GPU) and
        /// reads ahead `keys` (global expert keys across layers) via the arena's read-ahead worker so the first
        /// decode tokens hit early layers instead of starting cold.
        /// `keep`: the warm's experts already resident are marked used (their heat raised, or a CLOCK use) before
        /// the reads choose their victims, so a large warm (TF_QWEN4_PREFILL_WARM_RANKED) does not push out the experts
        /// it asks for; the heat each warmed expert ends with is the same.
        pub fn warmKeys(s: *Self, keys: []const usize, keep: bool) !void {
            if (keys.len == 0) return;
            try s.quiesce();
            try s.arena.join();
            s.arena.clock.release();
            const n = @min(keys.len, s.keys.len);
            const clock = &s.arena.clock;
            if (keep) for (keys[0..n]) |key| {
                if (s.heat.len != 0) s.heat[key] +|= heat_one else if (clock.map[key] >= 0) {
                    clock.slots[@intCast(clock.map[key])].uses +|= 1;
                }
            };
            try s.arena.forecast(keys[0..n]);
            try s.arena.finishAhead();
            for (keys[0..n]) |key| {
                const at = clock.map[key];
                if (at < 0) continue;
                if (s.split == null or s.split.?.dress(@intCast(at), key)) for (s.globals, 0..) |g, p| {
                    g[@intCast(at)] = s.host_globals[key * projections.len + p];
                };
                if (s.heat.len != 0 and !keep) s.heat[key] +|= heat_one;
            }
            clock.epoch +%= 1;
        }

        /// One routed layer's demand for the pipe: `picks` (rows x stride ids, then as many predicted rows when
        /// `predicted`) are read once the GPU sets the gate to `reached`; the demand thread then sets `reached + 1`.
        pub const Job = struct { layer: usize, picks: [*]const u32, rows: usize, stride: usize, topk: usize, predicted: bool, reached: u64, gate: Gate, told: ?ahead.Told = null, logits: ?[*]const f32 = null, logit_stride: usize = 0 };

        pub const Pipe = struct {
            mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
            cond: std.c.pthread_cond_t = .{},
            idle: std.c.pthread_cond_t = .{},
            jobs: [64]Job = undefined,
            head: usize = 0,
            len: usize = 0,
            busy: bool = false,
            stop: bool = false,
            failure: ?anyerror = null,
            thread: ?std.Thread = null,
            ids: []u32 = &.{},
            logits: []f32 = &.{},

            fn stopAndJoin(p: *Pipe) void {
                _ = std.c.pthread_mutex_lock(&p.mu);
                p.stop = true;
                _ = std.c.pthread_mutex_unlock(&p.mu);
                _ = std.c.pthread_cond_broadcast(&p.cond);
                if (p.thread) |t| t.join();
                p.thread = null;
            }
        };

        /// Whether a demand of `rows` rows can go through the pipe (one block: the union fits the slots).
        pub fn pipelined(s: *Self, rows: usize, topk: usize) bool {
            if (rows * topk > s.plan.slots or rows * topk > s.keys.len) return false;
            if (s.pipe == null) {
                if (!env.pipeline()) return false;
                const p = s.a.create(Pipe) catch return false;
                p.* = .{};
                p.ids = s.a.alloc(u32, 2 * s.keys.len * (topk + 1)) catch {
                    s.a.destroy(p);
                    return false;
                };
                if (s.history != null) {
                    p.logits = s.a.alloc(f32, 2 * (s.experts + 1)) catch {
                        s.a.free(p.ids);
                        s.a.destroy(p);
                        return false;
                    };
                }
                // The pipe is published before its thread starts, and the thread gets it as an argument.
                s.pipe = p;
                p.thread = std.Thread.spawn(.{ .stack_size = fsr.arena.worker_stack_bytes }, run, .{ s, p }) catch {
                    s.pipe = null;
                    if (p.logits.len != 0) s.a.free(p.logits);
                    s.a.free(p.ids);
                    s.a.destroy(p);
                    return false;
                };
            }
            return true;
        }

        /// The next gate value pair for a pipelined demand.
        pub fn nextTicket(s: *Self) u64 {
            s.ticket += 2;
            return s.ticket - 1;
        }

        /// Queues a demand for the pipe; a failed earlier demand is returned here (its gate was still set, so the
        /// GPU never hangs, but what it computed is not to be used).
        pub fn post(s: *Self, job: Job) !void {
            const p = s.pipe orelse return error.Qwen4ExpertPipe;
            lat.posted(job.layer, job.rows);
            _ = std.c.pthread_mutex_lock(&p.mu);
            defer _ = std.c.pthread_mutex_unlock(&p.mu);
            if (p.failure) |err| return err;
            while (p.len == p.jobs.len) _ = std.c.pthread_cond_wait(&p.idle, &p.mu);
            p.jobs[(p.head + p.len) % p.jobs.len] = job;
            p.len += 1;
            _ = std.c.pthread_cond_signal(&p.cond);
        }

        /// Waits until the pipe has made every queued demand (the caller then owns the cache again); returns a
        /// demand or read-ahead failure the pipe recorded (it releases the GPU's gate either way).
        pub fn quiesce(s: *Self) !void {
            const p = s.pipe orelse return;
            _ = std.c.pthread_mutex_lock(&p.mu);
            defer _ = std.c.pthread_mutex_unlock(&p.mu);
            while (p.len > 0 or p.busy) _ = std.c.pthread_cond_wait(&p.idle, &p.mu);
            if (p.failure) |err| return err;
        }

        fn run(s: *Self, p: *Pipe) void {
            read_pool.raiseQos();
            _ = std.c.pthread_mutex_lock(&p.mu);
            while (true) {
                if (p.len == 0) {
                    p.busy = false;
                    _ = std.c.pthread_cond_broadcast(&p.idle);
                    if (p.stop) break;
                    _ = std.c.pthread_cond_wait(&p.cond, &p.mu);
                    continue;
                }
                const job = p.jobs[p.head];
                p.head = (p.head + 1) % p.jobs.len;
                p.len -= 1;
                p.busy = true;
                const failed = p.failure != null;
                _ = std.c.pthread_mutex_unlock(&p.mu);
                _ = std.c.pthread_cond_broadcast(&p.idle);
                const err = if (failed) null else s.serve(job, p.ids, p.logits);
                // The GPU resumes whatever happened; a failure poisons the pipe and surfaces at the next post.
                warm.end(.gate);
                lat.pipe(.set, job.layer, job.rows);
                job.gate.set(job.gate.ctx, job.reached + 1);
                if (!failed and err == null) {
                    if (s.history) |*hist| if (job.rows == 1 and job.logits != null and job.logit_stride >= s.experts and p.logits.len >= s.experts) {
                        hist.observe(job.layer, p.logits[0..s.experts]);
                    };
                }
                const err2 = if (failed or err != null or !job.predicted) err else s.forecastAfter(job, p.ids, p.logits);
                _ = std.c.pthread_mutex_lock(&p.mu);
                if (err2) |e| p.failure = p.failure orelse e;
            }
            _ = std.c.pthread_mutex_unlock(&p.mu);
        }

        fn serve(s: *Self, job: Job, ids: []u32, logits: []f32) ?anyerror {
            const t0 = now();
            lat.pipe(.asked, job.layer, job.rows);
            if (!job.gate.reach(job.reached)) return error.Qwen4ExpertGateTimeout;
            lat.ids(job.layer, job.rows, s.arena.demand_misses, s.arena.ns_join, s.arena.ns_read, @import("expert_gate.zig").blocked);
            warm.begin(.gate, if (s.splitOffset(job.rows) != null) job.reached else 0);
            s.ns_drain += now() - t0;
            const n = (if (job.predicted and job.told == null) 2 * job.rows else job.rows) * job.stride;
            if (n > ids.len) return error.Qwen4ExpertCacheUnion;
            // the route wrote these before the gate; nothing writes them until the host sets it again
            @memcpy(ids[0..n], job.picks[0..n]);
            if (s.history != null and job.rows == 1 and job.logits != null and job.logit_stride >= s.experts) {
                const lrows: usize = if (job.predicted and job.told == null) 2 else 1;
                const lcount = lrows * job.logit_stride;
                if (lcount <= logits.len) @memcpy(logits[0..lcount], job.logits.?[0..lcount]);
            }
            const t = now();
            s.demand(job.layer, ids[0 .. job.rows * job.stride], job.rows, job.stride, job.topk) catch |err| return err;
            lat.demanded(job.layer, job.rows, s.arena.demand_misses, s.arena.ns_join, s.arena.ns_read);
            s.ns_demand += now() - t;
            return null;
        }

        fn forecastAfter(s: *Self, job: Job, ids: []u32, logits: []const f32) ?anyerror {
            if (s.adaptive_paused.load(.acquire)) {
                s.adaptive_skips += 1;
                return null;
            }
            if (job.told) |t| if (!t.fetch(job.reached, ids[job.rows * job.stride ..][0 .. job.rows * job.stride])) return null;
            if (job.told == null and job.rows == 1 and job.logits != null and job.logit_stride >= s.experts and logits.len >= 2 * job.logit_stride) {
                if (s.history) |*hist| {
                    hist.predict(job.layer + 1, logits[job.logit_stride..][0..s.experts], ids[job.rows * job.stride ..][0..job.topk]);
                }
            }
            s.forecast(job.layer + 1, ids[job.rows * job.stride ..][0 .. job.rows * job.stride], job.rows, job.stride, job.topk) catch |err| return err;
            return null;
        }

        pub fn forecasting(s: *const Self) bool {
            return s.forecast_width != 0 and !s.adaptive_paused.load(.acquire);
        }

        /// Reads ahead the experts `picks` predicts for `layer` (rows x `stride` ids, the first `topk` routed) on a
        /// worker, into slots no lease holds; capacity pressure drops predictions. The caller has submitted every
        /// command that reads the current demand's slots; none of those slots is evicted or written here.
        pub fn forecast(s: *Self, layer: usize, picks: []const u32, rows: usize, stride: usize, topk: usize) !void {
            if (picks.len < rows * stride) return error.Qwen4ExpertCacheUnion;
            var n: usize = 0;
            const base = layer * keysPerLayer(s.experts);
            const chosen = s.odds != null and rows <= s.pair_rows;
            if (chosen) {
                // each row's ranks by their chance (the drafted row's scaled), then the rows' choices as one list
                for (0..rows) |r| {
                    var row: [ahead.ranks]usize = undefined;
                    var m: usize = 0;
                    for (picks[r * stride ..][0..@min(topk, ahead.ranks)]) |id| {
                        if (id >= s.experts) continue;
                        row[m] = base + id;
                        m += 1;
                    }
                    const kept = try s.odds.?.chooseRow(layer, r, if (r == 0) 100 else s.second_chance, row[0..m], s.heat, heat_one, &s.arena.clock, s.forecast_width);
                    for (row[0..kept]) |key| if (n < s.keys.len and std.mem.indexOfScalar(usize, s.keys[0..n], key) == null) {
                        s.keys[n] = key;
                        n += 1;
                    };
                }
            } else outer: for (0..rows) |r| for (picks[r * stride ..][0..@min(topk, s.forecast_width)]) |id| {
                if (id >= s.experts) continue;
                if (n == s.keys.len) break :outer;
                s.keys[n] = base + id;
                n += 1;
            };
            const queued = s.arena.forecast_misses;
            if (n != 0) try s.arena.forecast(s.keys[0..n]);
            // the reads this forecast queued are the arena's `ahead` tickets (none when it had nothing to read or
            // the last forecast's read was still under way)
            if (trace.on()) trace.write('F', layer, base, picks, rows, stride, topk, s.arena.ahead[0..@intCast(s.arena.forecast_misses - queued)]);
            if (n == 0) return;
            s.forecasts += 1;
        }

        fn ms(ns: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / 1e6;
        }

        pub fn now() u64 {
            var t: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
            return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
        }

        fn mb(bytes: u64) f64 {
            return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0);
        }

        pub fn report(s: *const Self, when: []const u8) void {
            const ar = &s.arena;
            const unique = ar.unique_demand_keys;
            const hit = if (unique == 0) 0 else 1.0 - @as(f64, @floatFromInt(ar.demand_misses)) / @as(f64, @floatFromInt(unique));
            const held = ar.clock.occupancy();
            std.debug.print("QWEN4_EXPERT_CACHE_TIME {s} drain_ms={d:.1} demand_ms={d:.1} (join_ms={d:.1} read_ms={d:.1}) host_after_drain_ms={d:.1}\n", .{ when, ms(s.ns_drain), ms(s.ns_demand), ms(s.arena.ns_join), ms(s.arena.ns_read), ms(s.ns_forecast) });
            std.debug.print("QWEN4_EXPERT_CACHE {s} demands={d} keys={d} unique={d} misses={d} hit_rate={d:.4} evictions={d} held={d}/{d} read_mb={d:.1} reads={d} forecasts={d} forecast_reads={d} forecast_cancelled={d} forecast_used={d} forecast_late={d} forecast_wasted={d} forecast_resident_unused={d} adaptive_paused={d} adaptive_skips={d}\n", .{ when, s.demands, ar.demand_keys, unique, ar.demand_misses, hit, held.evictions, held.held, held.capacity, mb(ar.io.bytes + ar.ahead_io.bytes), ar.io.calls + ar.ahead_io.calls, s.forecasts, ar.forecast_misses, ar.cancelled_forecasts, ar.clock.ahead_used, ar.clock.ahead_late, ar.clock.ahead_wasted, ar.clock.aheadResidentUnused(), @intFromBool(s.adaptive_paused.load(.acquire)), s.adaptive_skips });
        }
    };
}

test "Qwen4 expert cache: sentinel keys stay absent, runs merge per expert, plan charges the slots" {
    _ = ahead;
    const Entry = struct { begin: usize, end: usize };
    const FakeFile = struct {
        names: std.StringHashMapUnmanaged(Entry) = .empty,
        data: usize = 100,
    };
    const a = std.testing.allocator;
    var file: FakeFile = .{};
    defer {
        var it = file.names.keyIterator();
        while (it.next()) |k| a.free(k.*);
        file.names.deinit(a);
    }
    // the checkpoint's order: an expert's codes (down, gate, up) together, then its scales together
    var at: usize = 0;
    const stored = [_][]const u8{ "down_proj", "gate_proj", "up_proj" };
    for (0..2) |layer| for (0..3) |expert| for (suffixes) |suffix| for (stored) |projection| {
        const len: usize = if (std.mem.eql(u8, suffix, "weight")) 64 else 8;
        const name = try std.fmt.allocPrint(a, "m.layers.{d}.mlp.experts.{d}.{s}.{s}", .{ layer, expert, projection, suffix });
        try file.names.put(a, name, .{ .begin = at, .end = at + len });
        at += len;
    };
    var files = [_]FakeFile{file};
    const ck = .{ .files = .{ .items = files[0..] } };
    const cat = try catalog(a, &ck, "m.", 2, 3, null);
    defer a.free(cat.spans);
    defer a.free(cat.splits);
    try std.testing.expectEqual(@as(usize, 0), cat.splits.len);
    try std.testing.expectEqual(@as(usize, 8), cat.spans.len);
    try std.testing.expectEqualSlices(usize, &.{ 192, 24 }, &cat.strides);
    try std.testing.expectEqualSlices(usize, &.{ 64, 128, 0 }, &cat.layout.w_off);
    try std.testing.expectEqualSlices(usize, &.{ 8, 16, 0 }, &cat.layout.s_off);
    try std.testing.expectEqual(@as(u64, 100), cat.spans[0][0].offset);
    try std.testing.expectEqual(@as(u64, 100 + 192), cat.spans[0][1].offset);
    try std.testing.expectEqual(@as(u64, 100 + 3 * 216), cat.spans[keysPerLayer(3)][0].offset);
    try std.testing.expectEqual(cat.spans[keysPerLayer(3)][0].offset, cat.spans[2 * keysPerLayer(3) - 1][0].offset);
    const p = try plan(10 * 216, cat.strides, 2, 3, 2);
    try std.testing.expectEqual(@as(usize, 8), p.slots); // at most one slot per key
    try std.testing.expectError(error.ExpertPoolTooSmall, plan(216, cat.strides, 2, 3, 2));
    try std.testing.expectEqual(@as(usize, 48), mapBytes(2, 3));
    _ = @import("expert_split.zig");
    _ = @import("prefill_warm_rank.zig");
    _ = @import("expert_q2.zig");
    _ = @import("expert_q2_file.zig");
    _ = source;
}

test "expert cache: an extra layer stored a projection at a time in its own file is read as pieces of the slot layout" {
    const Entry = struct { begin: usize, end: usize };
    const FakeFile = struct {
        names: std.StringHashMapUnmanaged(Entry) = .empty,
        data: usize,
    };
    const a = std.testing.allocator;
    var files = [_]FakeFile{ .{ .data = 100 }, .{ .data = 8 } };
    defer for (&files) |*f| {
        var it = f.names.keyIterator();
        while (it.next()) |k| a.free(k.*);
        f.names.deinit(a);
    };
    // the model's file: an expert's codes (down, gate, up) together, then its scales together
    var at: usize = 0;
    for (0..2) |expert| for (suffixes) |suffix| for ([_][]const u8{ "down_proj", "gate_proj", "up_proj" }) |projection| {
        const len: usize = if (std.mem.eql(u8, suffix, "weight")) 64 else 8;
        try files[0].names.put(a, try std.fmt.allocPrint(a, "m.layers.0.mlp.experts.{d}.{s}.{s}", .{ expert, projection, suffix }), .{ .begin = at, .end = at + len });
        at += len;
    };
    // the extra file: an expert's projections in turn (gate, up, down), each its codes, its scales and a scalar
    at = 0;
    for (0..2) |expert| for (projections) |projection| {
        try files[1].names.put(a, try std.fmt.allocPrint(a, "x.{d}.{s}.weight", .{ expert, projection }), .{ .begin = at, .end = at + 64 });
        try files[1].names.put(a, try std.fmt.allocPrint(a, "x.{d}.{s}.weight_scale", .{ expert, projection }), .{ .begin = at + 64, .end = at + 72 });
        at += 76;
    };
    const ck = .{ .files = .{ .items = files[0..] } };
    const cat = try catalog(a, &ck, "m.", 1, 2, "x.");
    defer a.free(cat.spans);
    defer a.free(cat.splits);
    try std.testing.expectEqual(@as(usize, 2 * keysPerLayer(2)), cat.spans.len);
    try std.testing.expectEqualSlices(usize, &.{ 192, 24 }, &cat.strides);
    // the model's experts are one span a run; the extra layer's are a split a run, named by the virtual file
    try std.testing.expectEqual(@as(usize, 0), cat.spans[1][0].file);
    try std.testing.expectEqual(@as(usize, 4), cat.splits.len);
    const codes = cat.spans[keysPerLayer(2) + 1][0];
    try std.testing.expectEqual(@as(usize, 2), codes.file);
    try std.testing.expectEqual(@as(usize, 192), codes.length);
    const sp = cat.splits[@intCast(codes.offset >> split_shift)];
    try std.testing.expectEqual(@as(usize, 3), sp.count);
    // in slot order: down at 0, gate at 64, up at 128; expert 1 starts 228 bytes into the extra file's data
    try std.testing.expectEqual(Piece{ .file = 1, .offset = 8 + 228 + 152, .length = 64, .slot_offset = 0 }, sp.pieces[0]);
    try std.testing.expectEqual(Piece{ .file = 1, .offset = 8 + 228, .length = 64, .slot_offset = 64 }, sp.pieces[1]);
    try std.testing.expectEqual(Piece{ .file = 1, .offset = 8 + 228 + 76, .length = 64, .slot_offset = 128 }, sp.pieces[2]);
    const scales = cat.splits[@intCast(cat.spans[keysPerLayer(2) + 1][1].offset >> split_shift)];
    try std.testing.expectEqual(Piece{ .file = 1, .offset = 8 + 228 + 152 + 64, .length = 8, .slot_offset = 0 }, scales.pieces[0]);
    // a model without the extra layer catalogs as before
    const plain = try catalog(a, &ck, "m.", 1, 2, null);
    defer a.free(plain.spans);
    defer a.free(plain.splits);
    try std.testing.expectEqual(@as(usize, keysPerLayer(2)), plain.spans.len);
    try std.testing.expectEqual(@as(usize, 0), plain.splits.len);
}
