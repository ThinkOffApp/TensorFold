//! Bounded routed-expert residency for the Metal pooled path (TF_QWEN4_EXPERT_CACHE_MB). Each layer's NVFP4 experts
//! stay in the checkpoint and are read on demand (uncached reads) into fixed shared-buffer slots through the core FSR
//! arena and its CLOCK eviction; the arena's persistent map is the indexed expert kernels' slot map, so the kernels,
//! their arithmetic and their bytes are those of the resident pool. Catalog after codexmb's Android NVFP4 pool.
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

/// TF_QWEN4_EXPERT_FORECAST: how many of each row's predicted next-layer experts (best first) are read ahead;
/// 0 turns read-ahead off; unset reads all top_k.
fn forecastWidth() usize {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_FORECAST") orelse return std.math.maxInt(usize);
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch std.math.maxInt(usize);
}

fn statsEvery() usize {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_CACHE_STATS") orelse return 0;
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0;
}

pub const projections = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
pub const suffixes = [_][]const u8{ "weight", "weight_scale" };
/// An expert's stored components: its three projections' codes as one span, and their scales as another (the
/// checkpoint keeps each run contiguous), so a miss is two reads. The 4-byte global scales live on the host.
pub const components = 2;
pub const Expert = [components]fsr.reader.Span;
pub const Plan = fsr.plan.Pool;
const read_pool = @import("read_pool.zig");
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

pub fn mapBytes(layers: usize, experts: usize) usize {
    return layers * keysPerLayer(experts) * 4;
}

/// One stored piece of a split run: `length` bytes of `file` at `offset` go `slot_offset` bytes into the slot.
pub const Piece = struct { file: usize, offset: u64, length: usize, slot_offset: usize };
/// A run whose pieces sit in different shards (an expert cut by a shard boundary): its span names the virtual file
/// (files.len) at `index << 32`, and the source reads the pieces.
pub const Split = struct { pieces: [3]Piece, count: usize };
const split_shift = 32;

/// The checkpoint's files reopened for positional reads with the Darwin (macOS, iOS) cache bypass; the mapped checkpoint is untouched.
pub const Source = struct {
    files: []fsr.file.File,
    splits: []const Split = &.{},
    pool: ?*read_pool.Pool = null,
    ahead: bool = false,
    pub const batch_width = 64;
    /// The forecast worker takes this many experts per batch.
    pub const ahead_batch = 4;
    pub fn forAhead(s: Source) Source {
        var out = s;
        out.ahead = true;
        return out;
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

fn span(ck: anytype, name: []const u8) !fsr.reader.Span {
    var found: ?fsr.reader.Span = null;
    for (ck.files.items, 0..) |*f, i| if (f.names.get(name)) |e| {
        if (found != null) return error.DuplicateTensor;
        found = .{ .file = i, .offset = try std.math.add(u64, f.data, e.begin), .length = e.end - e.begin };
    };
    return found orelse error.MissingTensor;
}

/// Header-only spans of every expert's two stored runs (codes, scales). A slot lays each run out as the first
/// expert stores it; an expert stored the same way is one span, one cut by a shard boundary a Split of its pieces.
pub fn catalog(a: std.mem.Allocator, ck: anytype, prefix: []const u8, layers: usize, experts: usize) !struct { spans: []Expert, strides: [components]usize, layout: Layout, splits: []Split } {
    if (layers == 0 or experts == 0) return error.InvalidPoolShape;
    const per = keysPerLayer(experts);
    const spans = try a.alloc(Expert, layers * per);
    errdefer a.free(spans);
    var splits: std.ArrayList(Split) = .empty;
    errdefer splits.deinit(a);
    var layout: ?Layout = null;
    var name: [320]u8 = undefined;
    const virtual = ck.files.items.len;
    for (0..layers) |layer| {
        for (0..experts) |expert| {
            const key = layer * per + expert;
            var parts: [2][3]fsr.reader.Span = undefined;
            for (projections, 0..) |projection, p| for (suffixes, 0..) |suffix, c| {
                const s = try span(ck, try std.fmt.bufPrint(&name, "{s}layers.{d}.mlp.experts.{d}.{s}.{s}", .{ prefix, layer, expert, projection, suffix }));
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

/// TF_QWEN4_EXPERT_PIPELINE: 1 (default) makes demands on a thread of the cache's own while the GPU waits on a
/// shared event, so the forward is encoded and submitted without a host round trip per layer; 0 drains per layer.
fn pipelineFromEnv() bool {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_PIPELINE") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

/// The host side of the GPU's gate (an MTLSharedEvent): the GPU sets it after a route, the host after the demand.
pub const Gate = struct {
    ctx: *anyopaque,
    value: *const fn (*anyopaque) u64,
    set: *const fn (*anyopaque, u64) void,
    wait: *const fn (*anyopaque, u64, u64) bool,

    pub fn of(comptime Ev: type, ev: Ev) Gate {
        const F = struct {
            fn get(c: *anyopaque) Ev {
                return .{ .id = @ptrCast(@alignCast(c)) };
            }
            fn value(c: *anyopaque) u64 {
                return get(c).value();
            }
            fn set(c: *anyopaque, v: u64) void {
                get(c).set(v);
            }
            fn wait(c: *anyopaque, v: u64, ms: u64) bool {
                return get(c).wait(v, ms);
            }
        };
        return .{ .ctx = @ptrCast(ev.id), .value = F.value, .set = F.set, .wait = F.wait };
    }

    /// Spins briefly (the route usually lands within microseconds of the host asking), then blocks.
    fn reach(g: Gate, v: u64) bool {
        var spins: usize = 0;
        while (spins < 4000) : (spins += 1) {
            if (g.value(g.ctx) >= v) return true;
            std.atomic.spinLoopHint();
        }
        return g.wait(g.ctx, v, 20_000);
    }
};

/// TF_QWEN4_EXPERT_TRACE=PATH (diagnostic): one line per demand / forecast: kind layer rows ids...
var trace_file: ?*std.c.FILE = null;
extern "c" fn fflush(?*std.c.FILE) c_int;
var trace_checked = false;
fn traceWrite(kind: u8, layer: usize, picks: []const u32, rows: usize, stride: usize, topk: usize) void {
    if (!trace_checked) {
        trace_checked = true;
        if (std.c.getenv("TF_QWEN4_EXPERT_TRACE")) |path| trace_file = std.c.fopen(path, "w");
    }
    const f = trace_file orelse return;
    var buf: [8192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    w.print("{c} {d} {d}", .{ kind, layer, rows }) catch return;
    for (0..rows) |r| for (picks[r * stride ..][0..topk]) |id| w.print(" {d}", .{id}) catch return;
    w.writeByte('\n') catch return;
    _ = std.c.fwrite(&buf, 1, w.end, f);
    _ = fflush(f);
}

pub fn Cache(comptime B: type) type {
    return struct {
        const Self = @This();
        const Arena = fsr.arena.ArenaOf(Source, components);
        a: std.mem.Allocator,
        files: []fsr.file.File,
        spans: []Expert,
        splits: []Split,
        arena: Arena,
        /// codes and scales: one slot per expert, `plan.slots` slots; `globals` per projection: a float per slot.
        buffers: [components]B.Buffer,
        globals: [projections.len][*]f32,
        /// every key's three global scales (gate, up, down), written into its slot at each demand
        host_globals: []f32,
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
        forecasts: usize = 0,
        /// Host wall time (ns) per phase of routedPooled: the route's drain, demand (reads and waits), forecast setup.
        ns_drain: u64 = 0,
        ns_demand: u64 = 0,
        ns_forecast: u64 = 0,

        /// `buffers` and `map` come from the caller's tracked allocations (shared storage) and outlive the cache.
        pub fn open(a: std.mem.Allocator, ck: anytype, prefix: []const u8, layers: usize, experts: usize, topk: usize, p: Plan, buffers: [components]B.Buffer, globals: [projections.len]B.Buffer, map: B.Buffer) !*Self {
            const out = try a.create(Self);
            errdefer a.destroy(out);
            const cat = try catalog(a, ck, prefix, layers, experts);
            errdefer a.free(cat.spans);
            errdefer a.free(cat.splits);
            const files = try a.alloc(fsr.file.File, ck.files.items.len);
            errdefer a.free(files);
            var opened: usize = 0;
            errdefer for (files[0..opened]) |f| f.close();
            for (ck.files.items, files) |*f, *dst| {
                dst.* = try fsr.file.File.open(f.path);
                opened += 1;
            }
            var slabs: [components][]u8 = undefined;
            for (&slabs, buffers, cat.strides) |*slab, buffer, stride| {
                const n = try std.math.mul(usize, p.slots, stride);
                if (buffer.length() < n) return error.Qwen4ExpertCacheSlab;
                slab.* = buffer.contents()[0..n];
            }
            const n_keys = layers * keysPerLayer(experts);
            if (map.length() < n_keys * 4) return error.Qwen4ExpertCacheSlab;
            const m: [*]i32 = @ptrCast(@alignCast(map.contents()));
            const keys = try a.alloc(usize, @max(p.slots, topk));
            errdefer a.free(keys);
            for (globals) |g| if (g.length() < p.slots * 4) return error.Qwen4ExpertCacheSlab;
            const host_globals = try a.alloc(f32, n_keys * projections.len);
            errdefer a.free(host_globals);
            @memset(host_globals, 0);
            const readers = try read_pool.Pool.create(a, read_pool.threadsFromEnv());
            errdefer readers.destroy();
            out.* = .{
                .a = a,
                .files = files,
                .spans = cat.spans,
                .splits = cat.splits,
                .arena = try Arena.initMapped(a, .{ .files = files, .splits = cat.splits, .pool = readers }, cat.spans, cat.strides, slabs, m[0..n_keys]),
                .buffers = buffers,
                .globals = .{ @ptrCast(@alignCast(globals[0].contents())), @ptrCast(@alignCast(globals[1].contents())), @ptrCast(@alignCast(globals[2].contents())) },
                .host_globals = host_globals,
                .layout = cat.layout,
                .readers = readers,
                .map = map,
                .plan = p,
                .experts = experts,
                .keys = keys,
                .every = statsEvery(),
                .forecast_width = forecastWidth(),
            };
            std.debug.print("QWEN4_EXPERT_CACHE slots={d} ({d:.1} per layer) slab_mb={d:.1} expert_kb={d:.1} requested_mb={d} split_runs={d} readers={d}\n", .{ p.slots, @as(f64, @floatFromInt(p.slots)) / @as(f64, @floatFromInt(layers)), mb(p.slabs), @as(f64, @floatFromInt(p.stride)) / 1024.0, p.requested >> 20, cat.splits.len, readers.threads.len });
            return out;
        }

        pub fn close(s: *Self) void {
            if (s.pipe) |p| {
                p.stopAndJoin();
                s.a.destroy(p);
                s.pipe = null;
            }
            s.report("close");
            s.arena.deinit();
            s.readers.destroy();
            s.a.free(s.host_globals);
            for (s.files) |f| f.close();
            s.a.free(s.files);
            s.a.free(s.spans);
            s.a.free(s.splits);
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

        /// The caller has drained every command that read the previous demand. `picks` holds rows x `stride` ids,
        /// the first `topk` of each row routed; on return those experts are published in the slot map and leased
        /// until the next demand.
        pub fn demand(s: *Self, layer: usize, picks: []const u32, rows: usize, stride: usize, topk: usize) !void {
            if (rows * topk > s.keys.len or picks.len < rows * stride) return error.Qwen4ExpertCacheUnion;
            traceWrite('D', layer, picks, rows, stride, topk);
            var n: usize = 0;
            const base = layer * keysPerLayer(s.experts);
            for (0..rows) |r| for (picks[r * stride ..][0..topk]) |id| {
                if (id >= s.experts) return error.InvalidExpert;
                s.keys[n] = base + id;
                n += 1;
            };
            try s.arena.demand(s.keys[0..n]);
            // Each leased slot's global scales: nothing in flight reads these slots (the caller drained).
            const clock = &s.arena.clock;
            for (clock.current[0..clock.current_count]) |key| {
                const at = clock.map[key];
                if (at < 0) return error.ExpertNotReady;
                for (s.globals, 0..) |g, p| g[@intCast(at)] = s.host_globals[key * projections.len + p];
            }
            s.demands += 1;
            if (s.every != 0 and s.demands % s.every == 0) s.report("run");
        }

        /// One routed layer's demand for the pipe: `picks` (rows x stride ids, then as many predicted rows when
        /// `predicted`) are read once the GPU sets the gate to `reached`; the demand thread then sets `reached + 1`.
        pub const Job = struct { layer: usize, picks: [*]const u32, rows: usize, stride: usize, topk: usize, predicted: bool, reached: u64, gate: Gate };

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
                if (!pipelineFromEnv()) return false;
                const p = s.a.create(Pipe) catch return false;
                p.* = .{};
                p.ids = s.a.alloc(u32, 2 * s.keys.len * (topk + 1)) catch {
                    s.a.destroy(p);
                    return false;
                };
                p.thread = std.Thread.spawn(.{ .stack_size = fsr.arena.worker_stack_bytes }, run, .{s}) catch {
                    s.a.free(p.ids);
                    s.a.destroy(p);
                    return false;
                };
                s.pipe = p;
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
            _ = std.c.pthread_mutex_lock(&p.mu);
            defer _ = std.c.pthread_mutex_unlock(&p.mu);
            if (p.failure) |err| return err;
            while (p.len == p.jobs.len) _ = std.c.pthread_cond_wait(&p.idle, &p.mu);
            p.jobs[(p.head + p.len) % p.jobs.len] = job;
            p.len += 1;
            _ = std.c.pthread_cond_signal(&p.cond);
        }

        /// Waits until the pipe has made every queued demand (the caller then owns the cache again).
        pub fn quiesce(s: *Self) !void {
            const p = s.pipe orelse return;
            _ = std.c.pthread_mutex_lock(&p.mu);
            defer _ = std.c.pthread_mutex_unlock(&p.mu);
            while (p.len > 0 or p.busy) _ = std.c.pthread_cond_wait(&p.idle, &p.mu);
            if (p.failure) |err| return err;
        }

        fn run(s: *Self) void {
            const p = s.pipe.?;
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
                const err = if (failed) null else s.serve(job, p.ids);
                // The GPU resumes whatever happened; a failure poisons the pipe and surfaces at the next post.
                job.gate.set(job.gate.ctx, job.reached + 1);
                const err2 = if (failed or err != null or !job.predicted) err else s.forecastAfter(job, p.ids);
                _ = std.c.pthread_mutex_lock(&p.mu);
                if (err2) |e| p.failure = p.failure orelse e;
            }
            _ = std.c.pthread_mutex_unlock(&p.mu);
        }

        fn serve(s: *Self, job: Job, ids: []u32) ?anyerror {
            const t0 = now();
            if (!job.gate.reach(job.reached)) return error.Qwen4ExpertGateTimeout;
            s.ns_drain += now() - t0;
            const n = (if (job.predicted) 2 * job.rows else job.rows) * job.stride;
            if (n > ids.len) return error.Qwen4ExpertCacheUnion;
            // the route wrote these before the gate; nothing writes them until the host sets it again
            @memcpy(ids[0..n], job.picks[0..n]);
            const t = now();
            s.demand(job.layer, ids[0 .. job.rows * job.stride], job.rows, job.stride, job.topk) catch |err| return err;
            s.ns_demand += now() - t;
            return null;
        }

        fn forecastAfter(s: *Self, job: Job, ids: []u32) ?anyerror {
            s.forecast(job.layer + 1, ids[job.rows * job.stride ..][0 .. job.rows * job.stride], job.rows, job.stride, job.topk) catch |err| return err;
            return null;
        }

        pub fn forecasting(s: *const Self) bool {
            return s.forecast_width != 0;
        }

        /// Reads ahead the experts `picks` predicts for `layer` (rows x `stride` ids, the first `topk` routed) on a
        /// worker, into slots no lease holds; capacity pressure drops predictions. The caller has submitted every
        /// command that reads the current demand's slots; none of those slots is evicted or written here.
        pub fn forecast(s: *Self, layer: usize, picks: []const u32, rows: usize, stride: usize, topk: usize) !void {
            if (picks.len < rows * stride) return error.Qwen4ExpertCacheUnion;
            traceWrite('F', layer, picks, rows, stride, topk);
            var n: usize = 0;
            const base = layer * keysPerLayer(s.experts);
            outer: for (0..rows) |r| for (picks[r * stride ..][0..@min(topk, s.forecast_width)]) |id| {
                if (id >= s.experts) continue;
                if (n == s.keys.len) break :outer;
                s.keys[n] = base + id;
                n += 1;
            };
            if (n == 0) return;
            try s.arena.forecast(s.keys[0..n]);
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
            std.debug.print("QWEN4_EXPERT_CACHE {s} demands={d} keys={d} unique={d} misses={d} hit_rate={d:.4} evictions={d} held={d}/{d} read_mb={d:.1} reads={d} forecasts={d} forecast_reads={d} forecast_cancelled={d}\n", .{ when, s.demands, ar.demand_keys, unique, ar.demand_misses, hit, held.evictions, held.held, held.capacity, mb(ar.io.bytes + ar.ahead_io.bytes), ar.io.calls + ar.ahead_io.calls, s.forecasts, ar.forecast_misses, ar.cancelled_forecasts });
        }
    };
}

test "Qwen4 expert cache: sentinel keys stay absent, runs merge per expert, plan charges the slots" {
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
    const cat = try catalog(a, &ck, "m.", 2, 3);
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
    try std.testing.expectEqual(@as(usize, 32), mapBytes(2, 3));
}
