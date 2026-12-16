//! Bounded routed-expert cache and deferred embedding reader for Inkling 2 Mini on Metal
//! (TF_INKLING2_EXPERT_CACHE_MB). Keeps NVFP4 (layers 0..19) and MXFP8 (layers 20..23)
//! experts in the checkpoint file and streams misses into fixed shared Metal slabs with
//! CLOCK eviction and Darwin F_NOCACHE positional reads, without changing any expert kernel.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const state = @import("state.zig");
const gpu_warm = @import("gpu_warm.zig");

pub const nv_layers: usize = 20;
pub const mx_layers: usize = 4;
pub const total_layers: usize = 24;
pub const experts_per_layer: usize = 128;
pub const topk: usize = 8;

pub const nv_gu_w_bytes: usize = 2304 * 1152;
pub const nv_gu_s_bytes: usize = 2304 * 144;
pub const nv_down_w_bytes: usize = 2304 * 576;
pub const nv_down_s_bytes: usize = 2304 * 72;
pub const nv_slot_bytes: usize = nv_gu_w_bytes + nv_gu_s_bytes + nv_down_w_bytes + nv_down_s_bytes;

pub const mx_gu_w_bytes: usize = 2304 * 2304;
pub const mx_gu_s_bytes: usize = 2304 * 72;
pub const mx_down_w_bytes: usize = 2304 * 1152;
pub const mx_down_s_bytes: usize = 2304 * 36;
pub const mx_slot_bytes: usize = mx_gu_w_bytes + mx_gu_s_bytes + mx_down_w_bytes + mx_down_s_bytes;

pub const embed_row_bytes: usize = state.hidden * 2;
const empty_slot: u32 = std.math.maxInt(u32);

/// Byte cap for the routed-expert slabs from TF_INKLING2_EXPERT_CACHE_MB, or null if uncapped.
pub fn budgetFromEnv() !?u64 {
    const raw = std.c.getenv("TF_INKLING2_EXPERT_CACHE_MB") orelse return null;
    const text = std.mem.span(raw);
    if (text.len == 0) return null;
    const mb = std.fmt.parseInt(u64, text, 10) catch return error.Inkling2ExpertCacheBudget;
    if (mb == 0) return null;
    return try std.math.mul(u64, mb, 1 << 20);
}

fn readersFromEnv() usize {
    const raw = std.c.getenv("TF_INKLING2_EXPERT_READERS") orelse return 8;
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 8;
}

fn statsEveryFromEnv() usize {
    const raw = std.c.getenv("TF_INKLING2_EXPERT_CACHE_STATS") orelse return 0;
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0;
}

/// Predicate for Checkpoint.addFileSplit: defer embed and routed-expert weight/scale tensors.
pub fn deferForCache(name: []const u8, _: usize) bool {
    if (std.mem.eql(u8, name, "model.llm.embed.weight")) return true;
    return std.mem.endsWith(u8, name, ".mlp.experts.w13_weight") or
        std.mem.endsWith(u8, name, ".mlp.experts.w13_weight_scale") or
        std.mem.endsWith(u8, name, ".mlp.experts.w2_weight") or
        std.mem.endsWith(u8, name, ".mlp.experts.w2_weight_scale");
}

/// Apply Darwin F_NOCACHE (48) to an open fd so streamed reads do not bloat page cache / jetsam.
pub fn setNoCache(fd: std.c.fd_t) void {
    if (comptime builtin.os.tag.isDarwin()) {
        const raw = std.c.getenv("TF_INKLING2_NOCACHE");
        if (raw != null and std.mem.eql(u8, std.mem.span(raw.?), "0")) return;
        _ = std.c.fcntl(fd, @as(c_int, 48), @as(c_int, 1));
    }
}

extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;

fn promoteThreadQoS() void {
    if (comptime builtin.os.tag.isDarwin()) {
        if (std.c.getenv("TF_INKLING2_QOS")) |raw| {
            if (std.mem.eql(u8, std.mem.span(raw), "0")) return;
        }
        // QOS_CLASS_USER_INTERACTIVE = 0x21: keep reader + pipe threads on P-cores on iOS even when warm.
        _ = pthread_set_qos_class_self_np(0x21, 0);
    }
}

const ReadReq = struct {
    fd: std.c.fd_t,
    offset: u64,
    dst: []u8,
};

var flash_busy_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var flash_busy_active: u32 = 0;
var flash_busy_start_ns: u64 = 0;
var flash_busy_total_ns: u64 = 0;

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn flashBusyEnter() void {
    _ = std.c.pthread_mutex_lock(&flash_busy_mu);
    if (flash_busy_active == 0) flash_busy_start_ns = monotonicNs();
    flash_busy_active += 1;
    _ = std.c.pthread_mutex_unlock(&flash_busy_mu);
}

fn flashBusyLeave() void {
    _ = std.c.pthread_mutex_lock(&flash_busy_mu);
    if (flash_busy_active > 0) {
        flash_busy_active -= 1;
        if (flash_busy_active == 0) {
            const now = monotonicNs();
            if (now > flash_busy_start_ns) flash_busy_total_ns += now - flash_busy_start_ns;
        }
    }
    _ = std.c.pthread_mutex_unlock(&flash_busy_mu);
}

fn flashBusyReadNs() u64 {
    _ = std.c.pthread_mutex_lock(&flash_busy_mu);
    var total = flash_busy_total_ns;
    if (flash_busy_active > 0) {
        const now = monotonicNs();
        if (now > flash_busy_start_ns) total += now - flash_busy_start_ns;
    }
    _ = std.c.pthread_mutex_unlock(&flash_busy_mu);
    return total;
}

var trace_route_fd: ?std.c.fd_t = null;
var trace_route_init: bool = false;
var trace_visit_seq: u64 = 0;

fn traceRouteFd() ?std.c.fd_t {
    if (!trace_route_init) {
        trace_route_init = true;
        if (std.c.getenv("TF_INKLING2_TRACE_ROUTE")) |p| {
            const fd = std.c.open(p, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd >= 0) trace_route_fd = fd;
        }
    }
    return trace_route_fd;
}

fn traceDemand(layer: usize, ids: []const u32) void {
    const fd = traceRouteFd() orelse return;
    const tok = trace_visit_seq / 48;
    trace_visit_seq += 1;
    var buf: [160]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "D {d} {d} {d} {d} {d} {d} {d} {d} {d} {d}\n", .{
        tok, layer, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7],
    }) catch return;
    _ = std.c.write(fd, s.ptr, s.len);
}

fn tracePrefetch(layer: usize, cands: []const u32, scores: []const u32, submitted: []const u32) void {
    const fd = traceRouteFd() orelse return;
    const tok = if (trace_visit_seq > 0) (trace_visit_seq - 1) / 48 else 0;
    var buf: [256]u8 = undefined;
    var pos: usize = (std.fmt.bufPrint(&buf, "P {d} {d}", .{ tok, layer }) catch return).len;
    for (cands, 0..) |id, i| {
        const sc: u32 = if (i < scores.len) scores[i] else 0;
        const part = std.fmt.bufPrint(buf[pos..], " {d}:{d}", .{ id, sc }) catch return;
        pos += part.len;
    }
    if (pos + 2 >= buf.len) return;
    buf[pos] = ' ';
    buf[pos + 1] = '|';
    pos += 2;
    for (submitted) |id| {
        const part = std.fmt.bufPrint(buf[pos..], " {d}", .{id}) catch return;
        pos += part.len;
    }
    if (pos + 1 >= buf.len) return;
    buf[pos] = '\n';
    pos += 1;
    _ = std.c.write(fd, &buf, pos);
}

fn preadAll(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    flashBusyEnter();
    defer flashBusyLeave();
    var at: usize = 0;
    while (at < dst.len) {
        const n = std.c.pread(fd, dst.ptr + at, dst.len - at, @intCast(offset + at));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.ShortRead;
        at += @intCast(n);
    }
}

const ReadPool = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work_cv: std.c.pthread_cond_t = .{},
    done_cv: std.c.pthread_cond_t = .{},
    reqs: []const ReadReq = &.{},
    next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    done: usize = 0,
    active: usize = 0,
    failed: bool = false,
    batch_open: bool = false,
    gen: u64 = 0,
    stop: bool = false,
    threads: []std.Thread = &.{},
    gpa: std.mem.Allocator,

    fn create(gpa: std.mem.Allocator, n: usize) !*ReadPool {
        const p = try gpa.create(ReadPool);
        errdefer gpa.destroy(p);
        p.* = .{ .gpa = gpa };
        if (n == 0) return p;
        p.threads = try gpa.alloc(std.Thread, n);
        var made: usize = 0;
        errdefer {
            p.shutdown(made);
            gpa.free(p.threads);
        }
        for (p.threads) |*t| {
            t.* = try std.Thread.spawn(.{ .stack_size = 512 << 10 }, worker, .{p});
            made += 1;
        }
        return p;
    }

    fn shutdown(p: *ReadPool, made: usize) void {
        _ = std.c.pthread_mutex_lock(&p.mu);
        p.stop = true;
        _ = std.c.pthread_cond_broadcast(&p.work_cv);
        _ = std.c.pthread_mutex_unlock(&p.mu);
        for (p.threads[0..made]) |t| t.join();
    }

    fn destroy(p: *ReadPool) void {
        p.shutdown(p.threads.len);
        if (p.threads.len > 0) p.gpa.free(p.threads);
        p.gpa.destroy(p);
    }

    fn worker(p: *ReadPool) void {
        promoteThreadQoS();
        var seen: u64 = 0;
        _ = std.c.pthread_mutex_lock(&p.mu);
        while (true) {
            while (!p.stop and (!p.batch_open or p.gen == seen)) {
                _ = std.c.pthread_cond_wait(&p.work_cv, &p.mu);
            }
            if (p.stop) break;
            seen = p.gen;
            p.active += 1;
            const reqs = p.reqs;
            _ = std.c.pthread_mutex_unlock(&p.mu);

            var local_done: usize = 0;
            var local_fail = false;
            while (true) {
                const idx = p.next.fetchAdd(1, .monotonic);
                if (idx >= reqs.len) break;
                const r = reqs[idx];
                preadAll(r.fd, r.dst, r.offset) catch {
                    local_fail = true;
                };
                local_done += 1;
            }

            _ = std.c.pthread_mutex_lock(&p.mu);
            if (local_fail) p.failed = true;
            p.done += local_done;
            p.active -= 1;
            if (p.done >= reqs.len and p.active == 0) {
                p.batch_open = false;
                _ = std.c.pthread_cond_broadcast(&p.done_cv);
            }
        }
        _ = std.c.pthread_mutex_unlock(&p.mu);
    }

    fn readMany(p: *ReadPool, reqs: []const ReadReq) !void {
        if (reqs.len == 0) return;
        if (p.threads.len == 0 or reqs.len == 1) {
            for (reqs) |r| try preadAll(r.fd, r.dst, r.offset);
            return;
        }
        _ = std.c.pthread_mutex_lock(&p.mu);
        p.reqs = reqs;
        p.next.store(0, .monotonic);
        p.done = 0;
        p.failed = false;
        p.batch_open = true;
        p.gen += 1;
        _ = std.c.pthread_cond_broadcast(&p.work_cv);
        while (p.batch_open or p.active > 0) {
            _ = std.c.pthread_cond_wait(&p.done_cv, &p.mu);
        }
        const failed = p.failed;
        p.reqs = &.{};
        _ = std.c.pthread_mutex_unlock(&p.mu);
        if (failed) return error.ReadFailed;
    }
};

const LayerSpan = struct {
    gu_w: ck.Deferred,
    gu_s: ck.Deferred,
    down_w: ck.Deferred,
    down_s: ck.Deferred,
};

pub const Pool = struct {
    capacity: usize,
    layer_base: usize,
    num_layers: usize,
    gu_w_stride: usize,
    gu_s_stride: usize,
    down_w_stride: usize,
    down_s_stride: usize,

    gu_w: mtl.Buffer,
    gu_s: mtl.Buffer,
    down_w: mtl.Buffer,
    down_s: mtl.Buffer,
    gu_amax: ?mtl.Buffer = null,
    down_amax: ?mtl.Buffer = null,

    /// key = (layer - layer_base) * 128 + expert_id -> slot index or empty_slot
    key_to_slot: []u32,
    slot_to_key: []u32,
    used: []u8,
    pinned: []bool,
    pf_tag: []bool, // true if slot was populated by speculative prefetch and not yet consumed by demand()
    clock_cold: bool = false,
    hand: usize = 0,
    bytes: usize,

    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    read_bytes: u64 = 0,
    read_ns: u64 = 0,
    join_ns: u64 = 0,
    pf_submitted: u64 = 0,
    pf_used: u64 = 0,
    pf_late: u64 = 0,
    pf_wasted: u64 = 0,

    fn init(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        layer_base: usize,
        num_layers: usize,
        capacity: usize,
        gu_w_stride: usize,
        gu_s_stride: usize,
        down_w_stride: usize,
        down_s_stride: usize,
        with_amax: bool,
    ) !Pool {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const gu_w = try device.buffer(capacity * gu_w_stride, opts);
        errdefer gu_w.deinit();
        const gu_s = try device.buffer(capacity * gu_s_stride, opts);
        errdefer gu_s.deinit();
        const down_w = try device.buffer(capacity * down_w_stride, opts);
        errdefer down_w.deinit();
        const down_s = try device.buffer(capacity * down_s_stride, opts);
        errdefer down_s.deinit();
        var gu_amax: ?mtl.Buffer = null;
        var down_amax: ?mtl.Buffer = null;
        if (with_amax) {
            gu_amax = try device.buffer(@max(capacity * @sizeOf(f32), 16), opts);
            errdefer if (gu_amax) |b| b.deinit();
            down_amax = try device.buffer(@max(capacity * @sizeOf(f32), 16), opts);
        }
        errdefer {
            if (gu_amax) |b| b.deinit();
            if (down_amax) |b| b.deinit();
        }

        const n_keys = num_layers * experts_per_layer;
        const key_to_slot = try gpa.alloc(u32, n_keys);
        errdefer gpa.free(key_to_slot);
        @memset(key_to_slot, empty_slot);
        const slot_to_key = try gpa.alloc(u32, capacity);
        errdefer gpa.free(slot_to_key);
        @memset(slot_to_key, empty_slot);
        const used = try gpa.alloc(u8, capacity);
        errdefer gpa.free(used);
        @memset(used, 0);
        const pinned = try gpa.alloc(bool, capacity);
        errdefer gpa.free(pinned);
        @memset(pinned, false);
        const pf_tag = try gpa.alloc(bool, capacity);
        errdefer gpa.free(pf_tag);
        @memset(pf_tag, false);

        const bytes = capacity * (gu_w_stride + gu_s_stride + down_w_stride + down_s_stride) +
            (if (with_amax) 2 * @max(capacity * @sizeOf(f32), 16) else 0);

        return .{
            .capacity = capacity,
            .layer_base = layer_base,
            .num_layers = num_layers,
            .gu_w_stride = gu_w_stride,
            .gu_s_stride = gu_s_stride,
            .down_w_stride = down_w_stride,
            .down_s_stride = down_s_stride,
            .gu_w = gu_w,
            .gu_s = gu_s,
            .down_w = down_w,
            .down_s = down_s,
            .gu_amax = gu_amax,
            .down_amax = down_amax,
            .key_to_slot = key_to_slot,
            .slot_to_key = slot_to_key,
            .used = used,
            .pinned = pinned,
            .pf_tag = pf_tag,
            .bytes = bytes,
        };
    }

    fn deinit(p: *Pool, gpa: std.mem.Allocator) void {
        gpa.free(p.pf_tag);
        gpa.free(p.pinned);
        gpa.free(p.used);
        gpa.free(p.slot_to_key);
        gpa.free(p.key_to_slot);
        if (p.down_amax) |b| b.deinit();
        if (p.gu_amax) |b| b.deinit();
        p.down_s.deinit();
        p.down_w.deinit();
        p.gu_s.deinit();
        p.gu_w.deinit();
    }

    inline fn touchHit(p: *Pool, s: u32) void {
        if (p.clock_cold) {
            p.used[s] = @min(@as(u8, 7), p.used[s] +| 2);
        } else {
            p.used[s] = 1;
        }
    }

    inline fn touchInsert(p: *Pool, s: u32, is_prefetch: bool) void {
        if (p.clock_cold) {
            // Demand misses insert cold (ref=0) so one-shot experts don't evict hot ones;
            // prefetches insert with ref=1 so they survive until their target visit.
            p.used[s] = if (is_prefetch) 1 else 0;
        } else {
            p.used[s] = 1;
        }
    }

    fn allocSlot(p: *Pool) !u32 {
        const limit: usize = p.capacity * (if (p.clock_cold) @as(usize, 8) else @as(usize, 2)) + 1;
        var scanned: usize = 0;
        while (scanned < limit) : (scanned += 1) {
            const s = p.hand;
            p.hand = (p.hand + 1) % p.capacity;
            if (p.pinned[s]) continue;
            if (p.slot_to_key[s] == empty_slot) return @intCast(s);
            if (p.used[s] == 0) {
                const old_key = p.slot_to_key[s];
                if (p.pf_tag[s]) {
                    p.pf_wasted += 1;
                    p.pf_tag[s] = false;
                }
                p.key_to_slot[old_key] = empty_slot;
                p.slot_to_key[s] = empty_slot;
                p.evictions += 1;
                return @intCast(s);
            }
            p.used[s] -= 1;
        }
        return error.ExpertCacheExhausted;
    }
};

pub const ExpertCache = struct {
    gpa: std.mem.Allocator,
    nv: Pool,
    mx: Pool,
    layers: [total_layers]LayerSpan,
    readers: *ReadPool,
    /// Shared Metal buffer holding remapped slot IDs for the current chunk ([max_rows * topk] u32).
    slot_ids: mtl.Buffer,
    /// Shared Metal buffers for split hit/miss decode ([topk] u32 each; empty_slot skips that lane).
    early_slot_ids: mtl.Buffer,
    late_slot_ids: mtl.Buffer,
    expert_split: bool = false,
    /// Shared Metal buffers for GPU-predicted next-visit router read-ahead ([topk] u32 / f32).
    pred_ids: mtl.Buffer,
    pred_weights: mtl.Buffer,
    /// Shared Metal buffers for GPU-predicted 2-visit-ahead router read-ahead ([topk] u32 / f32).
    pred2_ids: mtl.Buffer,
    pred2_weights: mtl.Buffer,
    /// Shared Metal buffer holding host-staged embedding rows ([max_rows, hidden] bf16).
    embed_rows: mtl.Buffer,
    /// Shared Metal buffer holding [0, 1, ..., max_rows - 1] u32 for embedNorm on staged rows.
    embed_seq: mtl.Buffer,
    pipe: ?*Pipe = null,
    leased_pool_nv: bool = true,
    leased_slots: [topk]u32 = undefined,
    n_leased: usize = 0,
    readahead_enabled: bool = true,
    ra_top_k: usize = 4, // prefetch top-k predicted experts (when ra_min_pct == 0)
    ra_max_miss: usize = 2,
    ra_min_pct: u32 = 0, // >0: score all 8 predicted experts by empirical hit rate + rank prior, skip below threshold
    ra_lookahead: usize = 1, // 1 = next visit only; 2 = also speculate visit+2 to reduce late prefetches
    ra2_min_pct: u32 = 70, // per-distance precision gate for L+2 lookahead
    ra2_max_miss: usize = 1, // max L+2 speculative misses per visit
    pred_seen: [total_layers * experts_per_layer]u16 = @splat(0),
    pred_hit: [total_layers * experts_per_layer]u16 = @splat(0),
    pred2_seen: [total_layers * experts_per_layer]u16 = @splat(0),
    pred2_hit: [total_layers * experts_per_layer]u16 = @splat(0),
    last_pred_layer: ?usize = null,
    last_pred_ids: [topk]u32 = @splat(0),
    last_pred2_layer: [2]?usize = .{ null, null },
    last_pred2_ids: [2][topk]u32 = .{ @splat(0), @splat(0) },
    pred2_ring_idx: usize = 0,
    last_demand_misses: u32 = 0,
    handoff: ?*HandoffTrace = null,
    async_pf: ?*AsyncPrefetcher = null,
    stats_every: usize,
    demands: usize = 0,

    pub const AsyncPrefetcher = struct {
        const max_slots: usize = 4;
        const max_workers: usize = 8;
        const PfState = enum(u8) { empty, running, done, failed };
        const PfSlot = struct {
            pool_nv: bool = true,
            slot: u32 = 0,
            key: u32 = 0,
            reqs: [4]ReadReq = undefined,
            next_req: u8 = 0,
            done_reqs: u8 = 0,
            had_fail: bool = false,
            state: PfState = .empty,
        };

        mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        work_cv: std.c.pthread_cond_t = .{},
        done_cv: std.c.pthread_cond_t = .{},
        slots: [max_slots]PfSlot = @splat(.{}),
        stop: bool = false,
        threads: [max_workers]std.Thread = undefined,
        made: usize = 0,
        gpa: std.mem.Allocator,

        fn create(gpa: std.mem.Allocator, n_workers: usize) !*AsyncPrefetcher {
            const nw = @max(@as(usize, 1), @min(n_workers, max_workers));
            const pf = try gpa.create(AsyncPrefetcher);
            errdefer gpa.destroy(pf);
            pf.* = .{ .gpa = gpa };
            errdefer pf.shutdown();
            for (0..nw) |i| {
                pf.threads[i] = try std.Thread.spawn(.{ .stack_size = 512 << 10 }, worker, .{pf});
                pf.made += 1;
            }
            return pf;
        }

        fn shutdown(pf: *AsyncPrefetcher) void {
            _ = std.c.pthread_mutex_lock(&pf.mu);
            pf.stop = true;
            _ = std.c.pthread_cond_broadcast(&pf.work_cv);
            _ = std.c.pthread_mutex_unlock(&pf.mu);
            for (0..pf.made) |i| pf.threads[i].join();
        }

        fn destroy(pf: *AsyncPrefetcher) void {
            pf.shutdown();
            pf.gpa.destroy(pf);
        }

        fn worker(pf: *AsyncPrefetcher) void {
            promoteThreadQoS();
            _ = std.c.pthread_mutex_lock(&pf.mu);
            while (true) {
                var pick_slot: ?usize = null;
                var pick_req: usize = 0;
                while (!pf.stop) {
                    for (0..max_slots) |i| {
                        if (pf.slots[i].state == .running and pf.slots[i].next_req < 4) {
                            pick_slot = i;
                            pick_req = pf.slots[i].next_req;
                            pf.slots[i].next_req += 1;
                            break;
                        }
                    }
                    if (pick_slot != null) break;
                    _ = std.c.pthread_cond_wait(&pf.work_cv, &pf.mu);
                }
                if (pick_slot == null) break;
                const idx = pick_slot.?;
                const req = pf.slots[idx].reqs[pick_req];
                _ = std.c.pthread_mutex_unlock(&pf.mu);

                var ok = true;
                preadAll(req.fd, req.dst, req.offset) catch {
                    ok = false;
                };

                _ = std.c.pthread_mutex_lock(&pf.mu);
                if (!ok) pf.slots[idx].had_fail = true;
                pf.slots[idx].done_reqs += 1;
                if (pf.slots[idx].done_reqs == 4) {
                    pf.slots[idx].state = if (pf.slots[idx].had_fail) .failed else .done;
                    _ = std.c.pthread_cond_broadcast(&pf.done_cv);
                }
            }
            _ = std.c.pthread_mutex_unlock(&pf.mu);
        }

        fn reapLocked(pf: *AsyncPrefetcher, ec: *ExpertCache) void {
            for (&pf.slots) |*sl| {
                if (sl.state == .done) {
                    const p = if (sl.pool_nv) &ec.nv else &ec.mx;
                    p.pinned[sl.slot] = false;
                    sl.state = .empty;
                } else if (sl.state == .failed) {
                    const p = if (sl.pool_nv) &ec.nv else &ec.mx;
                    p.key_to_slot[sl.key] = empty_slot;
                    p.slot_to_key[sl.slot] = empty_slot;
                    p.used[sl.slot] = 0;
                    p.pinned[sl.slot] = false;
                    sl.state = .empty;
                }
            }
        }

        fn reapFinished(pf: *AsyncPrefetcher, ec: *ExpertCache) void {
            _ = std.c.pthread_mutex_lock(&pf.mu);
            pf.reapLocked(ec);
            _ = std.c.pthread_mutex_unlock(&pf.mu);
        }

        fn waitSlot(pf: *AsyncPrefetcher, ec: *ExpertCache, pool_nv: bool, slot: u32) void {
            var ts0: std.c.timespec = undefined;
            var ts1: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
            _ = std.c.pthread_mutex_lock(&pf.mu);
            while (true) {
                var active = false;
                for (pf.slots) |sl| {
                    if (sl.state == .running and sl.pool_nv == pool_nv and sl.slot == slot) {
                        active = true;
                        break;
                    }
                }
                if (!active) break;
                _ = std.c.pthread_cond_wait(&pf.done_cv, &pf.mu);
            }
            pf.reapLocked(ec);
            _ = std.c.pthread_mutex_unlock(&pf.mu);
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
            const dt = (@as(i128, ts1.sec) - @as(i128, ts0.sec)) * 1_000_000_000 + (@as(i128, ts1.nsec) - @as(i128, ts0.nsec));
            if (dt > 0) {
                const p = if (pool_nv) &ec.nv else &ec.mx;
                p.read_ns += @intCast(dt);
                p.join_ns += @intCast(dt);
            }
        }

        fn waitAll(pf: *AsyncPrefetcher, ec: *ExpertCache) void {
            _ = std.c.pthread_mutex_lock(&pf.mu);
            while (true) {
                var active = false;
                for (pf.slots) |sl| {
                    if (sl.state == .running) {
                        active = true;
                        break;
                    }
                }
                if (!active) break;
                _ = std.c.pthread_cond_wait(&pf.done_cv, &pf.mu);
            }
            pf.reapLocked(ec);
            _ = std.c.pthread_mutex_unlock(&pf.mu);
        }

        fn inFlightCount(pf: *AsyncPrefetcher, ec: *ExpertCache) usize {
            _ = std.c.pthread_mutex_lock(&pf.mu);
            pf.reapLocked(ec);
            var n: usize = 0;
            for (pf.slots) |sl| {
                if (sl.state == .running) n += 1;
            }
            _ = std.c.pthread_mutex_unlock(&pf.mu);
            return n;
        }

        fn submit(pf: *AsyncPrefetcher, pool_nv: bool, slot: u32, key: u32, reqs: [4]ReadReq) bool {
            _ = std.c.pthread_mutex_lock(&pf.mu);
            defer _ = std.c.pthread_mutex_unlock(&pf.mu);
            for (&pf.slots) |*sl| {
                if (sl.state == .empty) {
                    sl.* = .{ .pool_nv = pool_nv, .slot = slot, .key = key, .reqs = reqs, .next_req = 0, .done_reqs = 0, .had_fail = false, .state = .running };
                    _ = std.c.pthread_cond_broadcast(&pf.work_cv);
                    return true;
                }
            }
            return false;
        }
    };

    pub const HandoffTrace = struct {
        const max_samples: usize = 16384;
        cbs: [49]?mtl.CommandBuffer = @splat(null),
        n_cbs: usize = 0,
        t_wake: [48]f64 = @splat(0),
        t_sig: [48]f64 = @splat(0),
        t_pf_end: [48]f64 = @splat(0),
        misses: [48]u32 = @splat(0),
        tokens: u64 = 0,
        t0: f64 = 0,
        gpu_busy_ms_sum: f64 = 0,
        g2h_sum_ms: f64 = 0,
        h2g_sum_ms: f64 = 0,
        pf_spill_sum_ms: f64 = 0,
        win_tokens: u64 = 0,
        win_gpu_busy_ms: f64 = 0,
        win_g2h_ms: f64 = 0,
        win_h2g_ms: f64 = 0,
        win_pf_spill_ms: f64 = 0,
        zero_miss_visits: u64 = 0,
        all_visits: u64 = 0,
        zm_g2h: [max_samples]f32 = undefined,
        zm_h2g: [max_samples]f32 = undefined,
        zm_rt: [max_samples]f32 = undefined,
        zm_n: usize = 0,
        all_g2h: [max_samples]f32 = undefined,
        all_h2g: [max_samples]f32 = undefined,
        all_n: usize = 0,
        prev_t_sig47: f64 = 0,
        visit_gap_ms_sum: [48]f64 = @splat(0),
        visit_gap_n: [48]u64 = @splat(0),
        cb_gpu_ms_sum: [49]f64 = @splat(0),

        pub fn beginToken(h: *HandoffTrace) void {
            h.clearCbs();
            @memset(&h.t_wake, 0);
            @memset(&h.t_sig, 0);
            @memset(&h.t_pf_end, 0);
            @memset(&h.misses, 0);
        }

        pub fn recordCb(h: *HandoffTrace, cb: mtl.CommandBuffer) void {
            if (h.n_cbs < h.cbs.len) {
                h.cbs[h.n_cbs] = cb.retain();
                h.n_cbs += 1;
            }
        }

        pub fn clearCbs(h: *HandoffTrace) void {
            for (0..h.n_cbs) |i| {
                if (h.cbs[i]) |cb| cb.release();
                h.cbs[i] = null;
            }
            h.n_cbs = 0;
        }

        pub fn finishToken(h: *HandoffTrace) void {
            defer h.clearCbs();
            if (h.n_cbs != 49) return;
            if (h.t0 == 0) h.t0 = h.cbs[0].?.gpuStart();
            h.tokens += 1;
            h.win_tokens += 1;
            var busy_s: f64 = 0;
            for (0..49) |i| {
                const cb = h.cbs[i].?;
                const dt = cb.gpuEnd() - cb.gpuStart();
                if (dt > 0) {
                    busy_s += dt;
                    h.cb_gpu_ms_sum[i] += dt * 1000.0;
                }
            }
            if (h.prev_t_sig47 > 0 and h.t_wake[0] > h.prev_t_sig47) {
                h.visit_gap_ms_sum[47] += (h.t_wake[0] - h.prev_t_sig47) * 1000.0;
                h.visit_gap_n[47] += 1;
            }
            for (0..47) |v| {
                if (h.t_sig[v] > 0 and h.t_wake[v + 1] > h.t_sig[v]) {
                    h.visit_gap_ms_sum[v] += (h.t_wake[v + 1] - h.t_sig[v]) * 1000.0;
                    h.visit_gap_n[v] += 1;
                }
            }
            h.prev_t_sig47 = h.t_sig[47];
            const tok_busy_ms = busy_s * 1000.0;
            h.gpu_busy_ms_sum += tok_busy_ms;
            h.win_gpu_busy_ms += tok_busy_ms;
            var tok_g2h_ms: f64 = 0;
            var tok_h2g_ms: f64 = 0;
            var tok_spill_ms: f64 = 0;
            for (0..48) |v| {
                const prev_end = h.cbs[v].?.gpuEnd();
                const next_start = h.cbs[v + 1].?.gpuStart();
                const next_end = h.cbs[v + 1].?.gpuEnd();
                const g2h_us = (h.t_wake[v] - prev_end) * 1e6;
                const h2g_us = (next_start - h.t_sig[v]) * 1e6;
                const spill_us = @max(0.0, (h.t_pf_end[v] - next_end) * 1e6);
                tok_g2h_ms += g2h_us * 1e-3;
                tok_h2g_ms += h2g_us * 1e-3;
                tok_spill_ms += spill_us * 1e-3;
                h.all_visits += 1;
                if (h.all_n < max_samples) {
                    h.all_g2h[h.all_n] = @floatCast(g2h_us);
                    h.all_h2g[h.all_n] = @floatCast(h2g_us);
                    h.all_n += 1;
                }
                if (h.misses[v] == 0) {
                    h.zero_miss_visits += 1;
                    if (h.zm_n < max_samples) {
                        h.zm_g2h[h.zm_n] = @floatCast(g2h_us);
                        h.zm_h2g[h.zm_n] = @floatCast(h2g_us);
                        h.zm_rt[h.zm_n] = @floatCast(g2h_us + h2g_us);
                        h.zm_n += 1;
                    }
                }
            }
            h.g2h_sum_ms += tok_g2h_ms;
            h.h2g_sum_ms += tok_h2g_ms;
            h.pf_spill_sum_ms += tok_spill_ms;
            h.win_g2h_ms += tok_g2h_ms;
            h.win_h2g_ms += tok_h2g_ms;
            h.win_pf_spill_ms += tok_spill_ms;
            if (h.win_tokens == 20) {
                const wt: f64 = @floatFromInt(h.win_tokens);
                const elapsed_s = h.cbs[48].?.gpuEnd() - h.t0;
                std.log.info("TFI2 handoff win tok={d} t={d:.1}s: gpu_busy={d:.1} g2h={d:.1} h2g={d:.1} pf_spill={d:.1} ms/tok", .{
                    h.tokens,
                    elapsed_s,
                    h.win_gpu_busy_ms / wt,
                    h.win_g2h_ms / wt,
                    h.win_h2g_ms / wt,
                    h.win_pf_spill_ms / wt,
                });
                h.win_tokens = 0;
                h.win_gpu_busy_ms = 0;
                h.win_g2h_ms = 0;
                h.win_h2g_ms = 0;
                h.win_pf_spill_ms = 0;
            }
        }

        fn pct(vals: []f32, p: usize) f32 {
            if (vals.len == 0) return 0;
            std.mem.sort(f32, vals, {}, std.sort.asc(f32));
            const idx = @min(vals.len - 1, (vals.len * p) / 100);
            return vals[idx];
        }

        pub fn logSummary(h: *HandoffTrace) void {
            if (h.tokens == 0) return;
            const toks = @as(f64, @floatFromInt(h.tokens));
            const zm_g2h_p50 = pct(h.zm_g2h[0..h.zm_n], 50);
            const zm_g2h_p90 = pct(h.zm_g2h[0..h.zm_n], 90);
            const zm_h2g_p50 = pct(h.zm_h2g[0..h.zm_n], 50);
            const zm_h2g_p90 = pct(h.zm_h2g[0..h.zm_n], 90);
            const zm_rt_p50 = pct(h.zm_rt[0..h.zm_n], 50);
            const zm_rt_p90 = pct(h.zm_rt[0..h.zm_n], 90);
            const all_g2h_p50 = pct(h.all_g2h[0..h.all_n], 50);
            const all_g2h_p90 = pct(h.all_g2h[0..h.all_n], 90);
            const all_h2g_p50 = pct(h.all_h2g[0..h.all_n], 50);
            const all_h2g_p90 = pct(h.all_h2g[0..h.all_n], 90);
            std.log.info(
                "TFI2 handoff ({d} tok): gpu_busy={d:.1} ms/tok | g2h_sum={d:.1} ms/tok h2g_sum={d:.1} ms/tok pf_spill={d:.1} ms/tok | 0-miss({d}/{d}): g2h p50={d:.0}/p90={d:.0}us h2g p50={d:.0}/p90={d:.0}us rt p50={d:.0}/p90={d:.0}us | all: g2h p50={d:.0}/p90={d:.0}us h2g p50={d:.0}/p90={d:.0}us",
                .{
                    h.tokens,
                    h.gpu_busy_ms_sum / toks,
                    h.g2h_sum_ms / toks,
                    h.h2g_sum_ms / toks,
                    h.pf_spill_sum_ms / toks,
                    h.zero_miss_visits,
                    h.all_visits,
                    zm_g2h_p50,
                    zm_g2h_p90,
                    zm_h2g_p50,
                    zm_h2g_p90,
                    zm_rt_p50,
                    zm_rt_p90,
                    all_g2h_p50,
                    all_g2h_p90,
                    all_h2g_p50,
                    all_h2g_p90,
                },
            );
            var gap_buf: [1024]u8 = undefined;
            var gap_pos: usize = 0;
            for (0..48) |v| {
                const mean_ms = if (h.visit_gap_n[v] > 0) h.visit_gap_ms_sum[v] / @as(f64, @floatFromInt(h.visit_gap_n[v])) else 0.0;
                const s = std.fmt.bufPrint(gap_buf[gap_pos..], "{s}{d:.2}", .{ if (v == 0) "" else " ", mean_ms }) catch break;
                gap_pos += s.len;
            }
            std.log.info("TFI2 handoff visit_gap_ms (v=0..47): {s}", .{gap_buf[0..gap_pos]});
            var cb_buf: [1024]u8 = undefined;
            var cb_pos: usize = 0;
            for (0..49) |i| {
                const mean_ms = h.cb_gpu_ms_sum[i] / toks;
                const s = std.fmt.bufPrint(cb_buf[cb_pos..], "{s}{d:.2}", .{ if (i == 0) "" else " ", mean_ms }) catch break;
                cb_pos += s.len;
            }
            std.log.info("TFI2 handoff cb_gpu_ms (cb=0..48): {s}", .{cb_buf[0..cb_pos]});
        }
    };

    pub const Gate = struct { in: u64, hits: u64 = 0, out: u64 };

    pub const PipeJob = struct {
        gate_in: u64,
        gate_hits: u64 = 0,
        gate_out: u64,
        checkpoint: *const ck.Checkpoint,
        layer: usize,
        visit_index: usize,
        next_layer: ?usize,
        next_gu_amax: ?[]const f32,
        next_down_amax: ?[]const f32,
        next2_layer: ?usize = null,
        next2_gu_amax: ?[]const f32 = null,
        next2_down_amax: ?[]const f32 = null,
        count: usize,
        ids_ptr: [*]const u32,
        gu_amax: ?[]const f32,
        down_amax: ?[]const f32,
    };

    pub const Pipe = struct {
        const cap = 64;
        ev: mtl.SharedEvent,
        gate: u64 = 0,
        mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        work_cv: std.c.pthread_cond_t = .{},
        idle_cv: std.c.pthread_cond_t = .{},
        ring: [cap]PipeJob = undefined,
        head: usize = 0,
        tail: usize = 0,
        in_flight: usize = 0,
        failed: bool = false,
        stop: bool = false,
        thread: std.Thread = undefined,
        gpa: std.mem.Allocator,

        fn create(gpa: std.mem.Allocator, device: mtl.Device, ec: *ExpertCache) !*Pipe {
            const p = try gpa.create(Pipe);
            errdefer gpa.destroy(p);
            const ev = try device.sharedEvent();
            errdefer ev.deinit();
            p.* = .{ .ev = ev, .gpa = gpa };
            p.thread = try std.Thread.spawn(.{ .stack_size = 512 << 10 }, pipeWorker, .{ ec, p });
            return p;
        }

        fn destroy(p: *Pipe) void {
            _ = std.c.pthread_mutex_lock(&p.mu);
            p.stop = true;
            _ = std.c.pthread_cond_broadcast(&p.work_cv);
            _ = std.c.pthread_mutex_unlock(&p.mu);
            p.thread.join();
            p.ev.deinit();
            p.gpa.destroy(p);
        }

        fn pipeWorker(ec: *ExpertCache, p: *Pipe) void {
            promoteThreadQoS();
            var local_ids: [state.max_rows * topk]u32 = undefined;
            var local_pred: [topk]u32 = undefined;
            var local_pred2: [topk]u32 = undefined;
            _ = std.c.pthread_mutex_lock(&p.mu);
            while (true) {
                while (!p.stop and p.head == p.tail) {
                    _ = std.c.pthread_cond_wait(&p.work_cv, &p.mu);
                }
                if (p.stop and p.head == p.tail) break;
                const job = p.ring[p.head % cap];
                p.head += 1;
                _ = std.c.pthread_mutex_unlock(&p.mu);

                // Wait for GPU to signal job.gate_in (router outputs visible in shared memory).
                var spins: usize = 0;
                while (p.ev.value() < job.gate_in) {
                    if (spins < 65536) {
                        std.atomic.spinLoopHint();
                        spins += 1;
                    } else {
                        _ = p.ev.wait(job.gate_in, 10);
                    }
                }
                const t_wake = if (ec.handoff != null and job.count == topk and job.visit_index < 48) mtl.clock.seconds() else 0.0;
                @memcpy(local_ids[0..job.count], job.ids_ptr[0..job.count]);
                const is_decode = (job.count == topk and job.visit_index < 48);
                const has_pred = is_decode and ec.readahead_enabled and job.next_layer != null;
                const has_pred2 = is_decode and ec.readahead_enabled and ec.ra_lookahead >= 2 and job.next2_layer != null;
                if (has_pred) {
                    const pred_ptr: [*]const u32 = @ptrCast(@alignCast(ec.pred_ids.contents()));
                    const pw_ptr: [*]const f32 = @ptrCast(@alignCast(ec.pred_weights.contents()));
                    @memcpy(&local_pred, pred_ptr[0..topk]);
                    var local_w: [topk]f32 = undefined;
                    @memcpy(&local_w, pw_ptr[0..topk]);
                    // Sort local_pred descending by router weight so ra_top_k prefetches the highest-probability experts.
                    for (1..topk) |i| {
                        const id = local_pred[i];
                        const w = local_w[i];
                        var j = i;
                        while (j > 0 and local_w[j - 1] < w) : (j -= 1) {
                            local_pred[j] = local_pred[j - 1];
                            local_w[j] = local_w[j - 1];
                        }
                        local_pred[j] = id;
                        local_w[j] = w;
                    }
                }
                if (has_pred2) {
                    const pred2_ptr: [*]const u32 = @ptrCast(@alignCast(ec.pred2_ids.contents()));
                    const pw2_ptr: [*]const f32 = @ptrCast(@alignCast(ec.pred2_weights.contents()));
                    @memcpy(&local_pred2, pred2_ptr[0..topk]);
                    var local_w2: [topk]f32 = undefined;
                    @memcpy(&local_w2, pw2_ptr[0..topk]);
                    for (1..topk) |i| {
                        const id = local_pred2[i];
                        const w = local_w2[i];
                        var j = i;
                        while (j > 0 and local_w2[j - 1] < w) : (j -= 1) {
                            local_pred2[j] = local_pred2[j - 1];
                            local_w2[j] = local_w2[j - 1];
                        }
                        local_pred2[j] = id;
                        local_w2[j] = w;
                    }
                }
                var failed = false;
                if (job.gate_hits != 0) {
                    ec.demandSplit(p, job.gate_hits, job.checkpoint, job.layer, local_ids[0..job.count], job.gu_amax, job.down_amax) catch {
                        failed = true;
                        p.ev.set(job.gate_hits);
                    };
                } else {
                    if (is_decode) gpu_warm.begin(.gate);
                    ec.demand(job.checkpoint, job.layer, local_ids[0..job.count], job.gu_amax, job.down_amax) catch {
                        failed = true;
                    };
                    if (is_decode) gpu_warm.end(.gate);
                }
                if (is_decode and !failed) {
                    const out_slots: [*]const u32 = @ptrCast(@alignCast(ec.slot_ids.contents()));
                    @memcpy(&ec.leased_slots, out_slots[0..topk]);
                    ec.leased_pool_nv = (job.layer < nv_layers);
                    ec.n_leased = topk;
                } else {
                    ec.n_leased = 0;
                }
                // Always signal gate_out so the GPU never hangs even on read error.
                if (ec.handoff) |h| {
                    if (is_decode) {
                        h.t_wake[job.visit_index] = t_wake;
                        h.misses[job.visit_index] = ec.last_demand_misses;
                        h.t_sig[job.visit_index] = mtl.clock.seconds();
                    }
                }
                p.ev.set(job.gate_out);

                // Overlap GPU-predicted next-visit read-ahead with the GPU executing this visit's experts + next visit's attention.
                if (has_pred and !failed) {
                    if (job.next_layer) |nl| {
                        ec.last_pred_layer = nl;
                        ec.last_pred_ids = local_pred;
                        if (p.ev.value() < job.gate_out + 1) {
                            const cand_slice = if (ec.ra_min_pct > 0) local_pred[0..topk] else local_pred[0..ec.ra_top_k];
                            const cap_l1: usize = if (ec.ra_lookahead >= 2) @min(AsyncPrefetcher.max_slots, ec.ra_max_miss + ec.ra2_max_miss) else ec.ra_max_miss;
                            ec.prefetch(job.checkpoint, nl, cand_slice, job.next_gu_amax, job.next_down_amax, cap_l1, false);
                            if (has_pred2) {
                                if (job.next2_layer) |nl2| {
                                    const slot2 = ec.pred2_ring_idx & 1;
                                    ec.last_pred2_layer[slot2] = nl2;
                                    ec.last_pred2_ids[slot2] = local_pred2;
                                    ec.pred2_ring_idx += 1;
                                    const cand2 = if (ec.ra2_min_pct > 0) local_pred2[0..topk] else local_pred2[0..ec.ra_top_k];
                                    ec.prefetch(job.checkpoint, nl2, cand2, job.next2_gu_amax, job.next2_down_amax, cap_l1, true);
                                }
                            }
                        }
                    } else {
                        ec.last_pred_layer = null;
                    }
                } else {
                    ec.last_pred_layer = null;
                }
                if (ec.handoff) |h| {
                    if (is_decode) h.t_pf_end[job.visit_index] = mtl.clock.seconds();
                }
                ec.n_leased = 0;

                _ = std.c.pthread_mutex_lock(&p.mu);
                if (failed) p.failed = true;
                p.in_flight -= 1;
                if (p.in_flight == 0) _ = std.c.pthread_cond_broadcast(&p.idle_cv);
            }
            _ = std.c.pthread_mutex_unlock(&p.mu);
        }
    };

    pub fn nextGate(ec: *ExpertCache) Gate {
        const p = ec.pipe.?;
        const in_v = p.gate + 1;
        const out_v = p.gate + 2;
        p.gate = out_v;
        return .{ .in = in_v, .out = out_v };
    }

    pub fn nextSplitGate(ec: *ExpertCache) Gate {
        const p = ec.pipe.?;
        const in_v = p.gate + 1;
        const hits_v = p.gate + 2;
        const out_v = p.gate + 3;
        p.gate = out_v;
        return .{ .in = in_v, .hits = hits_v, .out = out_v };
    }

    pub fn postPipe(ec: *ExpertCache, job: PipeJob) !void {
        const p = ec.pipe.?;
        _ = std.c.pthread_mutex_lock(&p.mu);
        defer _ = std.c.pthread_mutex_unlock(&p.mu);
        if (p.failed) {
            p.failed = false;
            return error.ReadFailed;
        }
        while (p.tail - p.head >= Pipe.cap) {
            _ = std.c.pthread_cond_wait(&p.idle_cv, &p.mu);
        }
        p.ring[p.tail % Pipe.cap] = job;
        p.tail += 1;
        p.in_flight += 1;
        _ = std.c.pthread_cond_broadcast(&p.work_cv);
    }

    pub fn quiescePipe(ec: *ExpertCache) !void {
        if (ec.pipe) |p| {
            _ = std.c.pthread_mutex_lock(&p.mu);
            defer _ = std.c.pthread_mutex_unlock(&p.mu);
            while (p.in_flight > 0) {
                _ = std.c.pthread_cond_wait(&p.idle_cv, &p.mu);
            }
            if (p.failed) {
                p.failed = false;
                if (ec.async_pf) |pf| pf.waitAll(ec);
                return error.ReadFailed;
            }
        }
        if (ec.async_pf) |pf| pf.waitAll(ec);
    }

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, checkpoint: *const ck.Checkpoint, budget: u64) !*ExpertCache {
        for (checkpoint.files.items) |f| if (f.fd >= 0) setNoCache(f.fd);

        // At 1 GiB, taking 188 MiB away from NVFP4 for 32 MXFP8 slots drops nv_hit 62.1% -> 45.3% and
        // increases reads 819.8 -> 990.6 MiB/tok; only expand MXFP8 to >=32 slots when budget >= 2 GiB.
        const min_nv: usize = topk;
        const min_mx: usize = topk;
        const mx_cap: usize = if (budget >= 2048 * (1 << 20))
            @max(@as(usize, 32), @min(mx_layers * experts_per_layer, @as(usize, @intCast(((budget * 20) / 100) / mx_slot_bytes))))
        else
            min_mx;
        const mx_budget: u64 = @as(u64, mx_cap) * mx_slot_bytes;
        const nv_budget: u64 = if (budget > mx_budget) budget - mx_budget else 0;
        const nv_cap = @max(min_nv, @min(nv_layers * experts_per_layer, @as(usize, @intCast(nv_budget / nv_slot_bytes))));

        var layers: [total_layers]LayerSpan = undefined;
        var name_buf: [128]u8 = undefined;
        for (0..total_layers) |l| {
            const gu_w = checkpoint.deferred.get(try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.w13_weight", .{l})) orelse return error.MissingTensor;
            const gu_s = checkpoint.deferred.get(try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.w13_weight_scale", .{l})) orelse return error.MissingTensor;
            const down_w = checkpoint.deferred.get(try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.w2_weight", .{l})) orelse return error.MissingTensor;
            const down_s = checkpoint.deferred.get(try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.w2_weight_scale", .{l})) orelse return error.MissingTensor;
            layers[l] = .{ .gu_w = gu_w, .gu_s = gu_s, .down_w = down_w, .down_s = down_s };
        }

        const out = try gpa.create(ExpertCache);
        errdefer gpa.destroy(out);
        const clock_cold = if (std.c.getenv("TF_INKLING2_CLOCK_COLD")) |s|
            std.mem.eql(u8, std.mem.span(s), "1")
        else
            false;
        var nv = try Pool.init(gpa, device, 0, nv_layers, nv_cap, nv_gu_w_bytes, nv_gu_s_bytes, nv_down_w_bytes, nv_down_s_bytes, true);
        nv.clock_cold = clock_cold;
        errdefer nv.deinit(gpa);
        var mx = try Pool.init(gpa, device, nv_layers, mx_layers, mx_cap, mx_gu_w_bytes, mx_gu_s_bytes, mx_down_w_bytes, mx_down_s_bytes, false);
        mx.clock_cold = clock_cold;
        errdefer mx.deinit(gpa);
        const readers = try ReadPool.create(gpa, readersFromEnv());
        errdefer readers.destroy();

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const slot_ids = try device.buffer(state.max_rows * topk * @sizeOf(u32), opts);
        errdefer slot_ids.deinit();
        const early_slot_ids = try device.buffer(topk * @sizeOf(u32), opts);
        errdefer early_slot_ids.deinit();
        const late_slot_ids = try device.buffer(topk * @sizeOf(u32), opts);
        errdefer late_slot_ids.deinit();
        const expert_split = if (std.c.getenv("TF_INKLING2_EXPERT_SPLIT")) |s|
            std.mem.eql(u8, std.mem.span(s), "1")
        else
            false;
        const pred_ids = try device.buffer(topk * @sizeOf(u32), opts);
        errdefer pred_ids.deinit();
        const pred_weights = try device.buffer(topk * @sizeOf(f32), opts);
        errdefer pred_weights.deinit();
        const pred2_ids = try device.buffer(topk * @sizeOf(u32), opts);
        errdefer pred2_ids.deinit();
        const pred2_weights = try device.buffer(topk * @sizeOf(f32), opts);
        errdefer pred2_weights.deinit();
        const embed_rows = try device.buffer(state.max_rows * embed_row_bytes, opts);
        errdefer embed_rows.deinit();
        const embed_seq = try device.buffer(state.max_rows * @sizeOf(u32), opts);
        errdefer embed_seq.deinit();
        const seq_slice: [*]u32 = @ptrCast(@alignCast(embed_seq.contents()));
        for (0..state.max_rows) |i| seq_slice[i] = @intCast(i);

        const use_pipe = if (std.c.getenv("TF_INKLING2_EXPERT_PIPELINE")) |s|
            !std.mem.eql(u8, std.mem.span(s), "0")
        else
            true;
        const use_ra = if (std.c.getenv("TF_INKLING2_EXPERT_READAHEAD")) |s|
            !std.mem.eql(u8, std.mem.span(s), "0")
        else
            true;
        const ra_k: usize = if (std.c.getenv("TF_INKLING2_EXPERT_READAHEAD_K")) |s|
            @min(topk, std.fmt.parseInt(usize, std.mem.span(s), 10) catch 4)
        else
            4;
        const ra_max_miss: usize = if (std.c.getenv("TF_INKLING2_EXPERT_READAHEAD_MAX_MISS")) |s|
            @min(topk, std.fmt.parseInt(usize, std.mem.span(s), 10) catch 2)
        else
            2;
        const ra_min_pct: u32 = if (std.c.getenv("TF_INKLING2_EXPERT_READAHEAD_MIN_PCT")) |s|
            @min(@as(u32, 100), std.fmt.parseInt(u32, std.mem.span(s), 10) catch 45)
        else
            45;
        const ra_lookahead: usize = if (std.c.getenv("TF_INKLING2_RA_LOOKAHEAD")) |s|
            @max(@as(usize, 1), @min(@as(usize, 2), std.fmt.parseInt(usize, std.mem.span(s), 10) catch 1))
        else
            1;
        const ra2_min_pct: u32 = if (std.c.getenv("TF_INKLING2_RA2_MIN_PCT")) |s|
            @min(@as(u32, 100), std.fmt.parseInt(u32, std.mem.span(s), 10) catch 70)
        else
            70;
        const ra2_max_miss: usize = if (std.c.getenv("TF_INKLING2_RA2_MAX_MISS")) |s|
            @min(topk, std.fmt.parseInt(usize, std.mem.span(s), 10) catch 1)
        else
            1;
        const use_handoff = if (std.c.getenv("TF_INKLING2_HANDOFF_TRACE")) |s|
            std.mem.eql(u8, std.mem.span(s), "1")
        else
            false;
        const handoff: ?*HandoffTrace = if (use_handoff) blk: {
            const h = try gpa.create(HandoffTrace);
            h.* = .{};
            break :blk h;
        } else null;
        errdefer if (handoff) |h| gpa.destroy(h);
        const use_async_pf = if (std.c.getenv("TF_INKLING2_ASYNC_PREFETCH")) |s|
            std.mem.eql(u8, std.mem.span(s), "1")
        else
            false;
        const pf_workers: usize = if (std.c.getenv("TF_INKLING2_PF_WORKERS")) |s|
            @max(@as(usize, 1), @min(AsyncPrefetcher.max_workers, std.fmt.parseInt(usize, std.mem.span(s), 10) catch 4))
        else
            4;
        const async_pf: ?*AsyncPrefetcher = if (use_pipe and use_ra and ra_k > 0 and ra_max_miss > 0 and use_async_pf)
            try AsyncPrefetcher.create(gpa, pf_workers)
        else
            null;
        errdefer if (async_pf) |pf| pf.destroy();
        out.* = .{
            .gpa = gpa,
            .nv = nv,
            .mx = mx,
            .layers = layers,
            .readers = readers,
            .slot_ids = slot_ids,
            .early_slot_ids = early_slot_ids,
            .late_slot_ids = late_slot_ids,
            .expert_split = expert_split,
            .pred_ids = pred_ids,
            .pred_weights = pred_weights,
            .pred2_ids = pred2_ids,
            .pred2_weights = pred2_weights,
            .embed_rows = embed_rows,
            .embed_seq = embed_seq,
            .pipe = null,
            .readahead_enabled = use_ra and ra_k > 0 and ra_max_miss > 0,
            .ra_top_k = ra_k,
            .ra_max_miss = ra_max_miss,
            .ra_min_pct = ra_min_pct,
            .ra_lookahead = ra_lookahead,
            .ra2_min_pct = ra2_min_pct,
            .ra2_max_miss = ra2_max_miss,
            .handoff = handoff,
            .async_pf = async_pf,
            .stats_every = statsEveryFromEnv(),
        };
        if (use_pipe) {
            out.pipe = try Pipe.create(gpa, device, out);
        }
        gpu_warm.open(device);
        std.log.info("inkling2 expert_cache: nvfp4={d} slots ({d:.1} MiB), mxfp8={d} slots ({d:.1} MiB), total={d:.1} MiB, readers={d}, pipeline={any}, split={any}, readahead={any}(k={d},max_miss={d},min_pct={d},async={any})", .{
            nv_cap,
            @as(f64, @floatFromInt(nv.bytes)) / (1024.0 * 1024.0),
            mx_cap,
            @as(f64, @floatFromInt(mx.bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(out.residentBytes())) / (1024.0 * 1024.0),
            readers.threads.len,
            out.pipe != null,
            out.expert_split,
            out.readahead_enabled,
            out.ra_top_k,
            out.ra_max_miss,
            out.ra_min_pct,
            out.async_pf != null,
        });
        return out;
    }

    pub fn deinit(ec: *ExpertCache) void {
        if (ec.pipe) |p| p.destroy();
        gpu_warm.close();
        if (ec.async_pf) |pf| pf.destroy();
        if (ec.handoff) |h| {
            h.clearCbs();
            ec.gpa.destroy(h);
        }
        ec.embed_seq.deinit();
        ec.embed_rows.deinit();
        ec.pred2_weights.deinit();
        ec.pred2_ids.deinit();
        ec.pred_weights.deinit();
        ec.pred_ids.deinit();
        ec.late_slot_ids.deinit();
        ec.early_slot_ids.deinit();
        ec.slot_ids.deinit();
        ec.readers.destroy();
        ec.mx.deinit(ec.gpa);
        ec.nv.deinit(ec.gpa);
        ec.gpa.destroy(ec);
    }

    pub fn residentBytes(ec: *const ExpertCache) usize {
        return ec.nv.bytes + ec.mx.bytes + ec.slot_ids.length() + ec.embed_rows.length() + ec.embed_seq.length();
    }

    /// Read the requested token rows from deferred model.llm.embed.weight into embed_rows.
    pub fn stageEmbed(ec: *ExpertCache, checkpoint: *const ck.Checkpoint, ids: []const u32) !void {
        const dst = ec.embed_rows.contents();
        for (ids, 0..) |id, i| {
            try checkpoint.read("model.llm.embed.weight", @as(usize, id) * embed_row_bytes, dst[i * embed_row_bytes ..][0..embed_row_bytes]);
        }
    }

    pub fn poolFor(ec: *ExpertCache, layer: usize) *Pool {
        return if (layer < nv_layers) &ec.nv else &ec.mx;
    }

    /// Demand all experts referenced by `logical_ids` (length = rows * topk) for `layer`,
    /// populating `ec.slot_ids[0..logical_ids.len]` with the cache slot indices.
    pub fn demand(
        ec: *ExpertCache,
        checkpoint: *const ck.Checkpoint,
        layer: usize,
        logical_ids: []const u32,
        gu_amax_host: ?[]const f32,
        down_amax_host: ?[]const f32,
    ) !void {
        const p = ec.poolFor(layer);
        const span = ec.layers[layer];
        const out_slots: [*]u32 = @ptrCast(@alignCast(ec.slot_ids.contents()));
        if (logical_ids.len == topk) traceDemand(layer, logical_ids);

        // Update track-record precision stats for the previous visit's predicted experts.
        if (ec.ra_min_pct > 0 and logical_ids.len == topk) {
            if (ec.last_pred_layer) |pl| {
                if (pl == layer) {
                    for (ec.last_pred_ids) |pid| {
                        const gk = layer * experts_per_layer + pid;
                        var hit = false;
                        for (logical_ids) |rid| {
                            if (rid == pid) {
                                hit = true;
                                break;
                            }
                        }
                        if (ec.pred_seen[gk] >= 64) {
                            ec.pred_seen[gk] >>= 1;
                            ec.pred_hit[gk] >>= 1;
                        }
                        ec.pred_seen[gk] += 1;
                        if (hit) ec.pred_hit[gk] += 1;
                    }
                }
            }
            ec.last_pred_layer = null;
        }
        if (ec.ra_lookahead >= 2 and ec.ra2_min_pct > 0 and logical_ids.len == topk) {
            for (0..2) |slot2| {
                if (ec.last_pred2_layer[slot2]) |pl2| {
                    if (pl2 == layer) {
                        for (ec.last_pred2_ids[slot2]) |pid| {
                            const gk = layer * experts_per_layer + pid;
                            var hit = false;
                            for (logical_ids) |rid| {
                                if (rid == pid) {
                                    hit = true;
                                    break;
                                }
                            }
                            if (ec.pred2_seen[gk] >= 64) {
                                ec.pred2_seen[gk] >>= 1;
                                ec.pred2_hit[gk] >>= 1;
                            }
                            ec.pred2_seen[gk] += 1;
                            if (hit) ec.pred2_hit[gk] += 1;
                        }
                        ec.last_pred2_layer[slot2] = null;
                    }
                }
            }
        }

        // Reap any completed async prefetches, and wait ONLY for slots specifically needed by this demand.
        if (ec.async_pf) |pf| {
            if (logical_ids.len > topk) {
                pf.waitAll(ec);
            } else {
                pf.reapFinished(ec);
                const pool_nv = (layer < nv_layers);
                for (logical_ids) |id| {
                    const key = (layer - p.layer_base) * experts_per_layer + id;
                    const s = p.key_to_slot[key];
                    if (s != empty_slot and p.pinned[s]) {
                        p.pf_late += 1;
                        pf.waitSlot(ec, pool_nv, s);
                    }
                }
            }
        }

        // Pin any already-cached experts needed by this chunk first so evictions never touch them.
        var pinned_slots: [state.max_rows * topk]u32 = undefined;
        var n_pinned: usize = 0;
        defer for (pinned_slots[0..n_pinned]) |s| {
            p.pinned[s] = false;
        };

        for (logical_ids) |id| {
            const key = (layer - p.layer_base) * experts_per_layer + id;
            const s = p.key_to_slot[key];
            if (s != empty_slot and !p.pinned[s]) {
                p.pinned[s] = true;
                pinned_slots[n_pinned] = s;
                n_pinned += 1;
            }
        }

        // Collect reads for misses and fill out_slots. Roll back any added keys if allocSlot or readMany fails.
        var reqs_buf: [state.max_rows * topk * 4]ReadReq = undefined;
        var n_reqs: usize = 0;
        var added_keys: [state.max_rows * topk]u32 = undefined;
        var added_slots: [state.max_rows * topk]u32 = undefined;
        var n_added: usize = 0;
        errdefer {
            for (0..n_added) |j| {
                p.key_to_slot[added_keys[j]] = empty_slot;
                p.slot_to_key[added_slots[j]] = empty_slot;
                p.used[added_slots[j]] = 0;
            }
        }

        const gu_w_base = p.gu_w.contents();
        const gu_s_base = p.gu_s.contents();
        const down_w_base = p.down_w.contents();
        const down_s_base = p.down_s.contents();
        const gu_amax_dst: ?[*]f32 = if (p.gu_amax) |b| @ptrCast(@alignCast(b.contents())) else null;
        const down_amax_dst: ?[*]f32 = if (p.down_amax) |b| @ptrCast(@alignCast(b.contents())) else null;

        const fd_gu_w = checkpoint.files.items[span.gu_w.file].fd;
        const fd_gu_s = checkpoint.files.items[span.gu_s.file].fd;
        const fd_down_w = checkpoint.files.items[span.down_w.file].fd;
        const fd_down_s = checkpoint.files.items[span.down_s.file].fd;

        for (logical_ids, 0..) |id, i| {
            const key = (layer - p.layer_base) * experts_per_layer + id;
            var s = p.key_to_slot[key];
            if (s != empty_slot) {
                p.hits += 1;
                p.touchHit(s);
                if (p.pf_tag[s]) {
                    p.pf_used += 1;
                    p.pf_tag[s] = false;
                }
                out_slots[i] = s;
                continue;
            }
            p.misses += 1;
            s = try p.allocSlot();
            p.key_to_slot[key] = s;
            p.slot_to_key[s] = @intCast(key);
            p.touchInsert(s, false);
            p.pf_tag[s] = false;
            p.pinned[s] = true;
            added_keys[n_added] = @intCast(key);
            added_slots[n_added] = s;
            n_added += 1;
            pinned_slots[n_pinned] = s;
            n_pinned += 1;
            out_slots[i] = s;

            const su: usize = s;
            const eu: usize = id;
            if (gu_amax_dst) |dst| dst[su] = gu_amax_host.?[eu];
            if (down_amax_dst) |dst| dst[su] = down_amax_host.?[eu];

            reqs_buf[n_reqs] = .{
                .fd = fd_gu_w,
                .offset = span.gu_w.at + eu * p.gu_w_stride,
                .dst = gu_w_base[su * p.gu_w_stride ..][0..p.gu_w_stride],
            };
            n_reqs += 1;
            reqs_buf[n_reqs] = .{
                .fd = fd_gu_s,
                .offset = span.gu_s.at + eu * p.gu_s_stride,
                .dst = gu_s_base[su * p.gu_s_stride ..][0..p.gu_s_stride],
            };
            n_reqs += 1;
            reqs_buf[n_reqs] = .{
                .fd = fd_down_w,
                .offset = span.down_w.at + eu * p.down_w_stride,
                .dst = down_w_base[su * p.down_w_stride ..][0..p.down_w_stride],
            };
            n_reqs += 1;
            reqs_buf[n_reqs] = .{
                .fd = fd_down_s,
                .offset = span.down_s.at + eu * p.down_s_stride,
                .dst = down_s_base[su * p.down_s_stride ..][0..p.down_s_stride],
            };
            n_reqs += 1;
            p.read_bytes += p.gu_w_stride + p.gu_s_stride + p.down_w_stride + p.down_s_stride;
        }

        ec.last_demand_misses = @intCast(n_added);
        if (n_reqs > 0) {
            var ts0: std.c.timespec = undefined;
            var ts1: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
            try ec.readers.readMany(reqs_buf[0..n_reqs]);
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
            const dt = (@as(i128, ts1.sec) - @as(i128, ts0.sec)) * 1_000_000_000 + (@as(i128, ts1.nsec) - @as(i128, ts0.nsec));
            if (dt > 0) p.read_ns += @intCast(dt);
        }

        ec.demands += 1;
        if (ec.stats_every > 0 and ec.demands % ec.stats_every == 0) {
            const total_hits = ec.nv.hits + ec.mx.hits;
            const total_misses = ec.nv.misses + ec.mx.misses;
            const total = total_hits + total_misses;
            const hit_pct = if (total > 0) 100.0 * @as(f64, @floatFromInt(total_hits)) / @as(f64, @floatFromInt(total)) else 0.0;
            std.log.info("inkling2 expert_cache[{d}]: hit={d:.1}% ({d}/{d}) nv_hit={d}/{d} mx_hit={d}/{d} read={d:.1} MiB", .{
                ec.demands,
                hit_pct,
                total_hits,
                total,
                ec.nv.hits,
                ec.nv.hits + ec.nv.misses,
                ec.mx.hits,
                ec.mx.hits + ec.mx.misses,
                @as(f64, @floatFromInt(ec.nv.read_bytes + ec.mx.read_bytes)) / (1024.0 * 1024.0),
            });
        }
    }

    /// Split hit/miss demand for rows=1 decode: populates early_slot_ids (resident hits) and signals
    /// `gate_hits` immediately so the GPU computes all hit experts while ReadPool loads misses from flash.
    fn demandSplit(
        ec: *ExpertCache,
        pipe: *Pipe,
        gate_hits: u64,
        checkpoint: *const ck.Checkpoint,
        layer: usize,
        logical_ids: []const u32,
        gu_amax_host: ?[]const f32,
        down_amax_host: ?[]const f32,
    ) !void {
        const p = ec.poolFor(layer);
        const span = ec.layers[layer];
        const out_slots: [*]u32 = @ptrCast(@alignCast(ec.slot_ids.contents()));
        if (logical_ids.len == topk) traceDemand(layer, logical_ids);
        const early_slots: [*]u32 = @ptrCast(@alignCast(ec.early_slot_ids.contents()));
        const late_slots: [*]u32 = @ptrCast(@alignCast(ec.late_slot_ids.contents()));

        if (ec.ra_min_pct > 0 and logical_ids.len == topk) {
            if (ec.last_pred_layer) |pl| {
                if (pl == layer) {
                    for (ec.last_pred_ids) |pid| {
                        const gk = layer * experts_per_layer + pid;
                        var hit = false;
                        for (logical_ids) |rid| {
                            if (rid == pid) {
                                hit = true;
                                break;
                            }
                        }
                        if (ec.pred_seen[gk] >= 64) {
                            ec.pred_seen[gk] >>= 1;
                            ec.pred_hit[gk] >>= 1;
                        }
                        ec.pred_seen[gk] += 1;
                        if (hit) ec.pred_hit[gk] += 1;
                    }
                }
            }
            ec.last_pred_layer = null;
        }
        if (ec.ra_lookahead >= 2 and ec.ra2_min_pct > 0 and logical_ids.len == topk) {
            for (0..2) |slot2| {
                if (ec.last_pred2_layer[slot2]) |pl2| {
                    if (pl2 == layer) {
                        for (ec.last_pred2_ids[slot2]) |pid| {
                            const gk = layer * experts_per_layer + pid;
                            var hit = false;
                            for (logical_ids) |rid| {
                                if (rid == pid) {
                                    hit = true;
                                    break;
                                }
                            }
                            if (ec.pred2_seen[gk] >= 64) {
                                ec.pred2_seen[gk] >>= 1;
                                ec.pred2_hit[gk] >>= 1;
                            }
                            ec.pred2_seen[gk] += 1;
                            if (hit) ec.pred2_hit[gk] += 1;
                        }
                        ec.last_pred2_layer[slot2] = null;
                    }
                }
            }
        }

        if (ec.async_pf) |pf| {
            pf.reapFinished(ec);
        }

        // Pin all already-resident non-loading hits first so allocSlot never evicts them.
        var pinned_slots: [topk]u32 = undefined;
        var n_pinned: usize = 0;
        defer for (pinned_slots[0..n_pinned]) |s| {
            p.pinned[s] = false;
        };

        var n_hits: usize = 0;
        var wait_pf_slots: [topk]u32 = undefined;
        var n_wait_pf: usize = 0;
        for (logical_ids, 0..) |id, i| {
            const key = (layer - p.layer_base) * experts_per_layer + id;
            const s = p.key_to_slot[key];
            if (s != empty_slot and !p.pinned[s]) {
                p.hits += 1;
                p.touchHit(s);
                p.pinned[s] = true;
                pinned_slots[n_pinned] = s;
                n_pinned += 1;
                out_slots[i] = s;
                early_slots[i] = s;
                late_slots[i] = empty_slot;
                n_hits += 1;
            } else {
                early_slots[i] = empty_slot;
                late_slots[i] = empty_slot;
                if (s != empty_slot and p.pinned[s]) {
                    wait_pf_slots[n_wait_pf] = s;
                    n_wait_pf += 1;
                }
            }
        }

        // Release GPU early pass IMMEDIATELY to compute all resident hits in parallel with flash reads!
        pipe.ev.set(gate_hits);

        // Wait for any in-flight async prefetch slots that were routed.
        if (ec.async_pf) |pf| {
            const pool_nv = (layer < nv_layers);
            for (wait_pf_slots[0..n_wait_pf]) |ws| {
                pf.waitSlot(ec, pool_nv, ws);
            }
        }

        var reqs_buf: [topk * 4]ReadReq = undefined;
        var n_reqs: usize = 0;
        var added_keys: [topk]u32 = undefined;
        var added_slots: [topk]u32 = undefined;
        var n_added: usize = 0;
        errdefer {
            for (0..n_added) |j| {
                p.key_to_slot[added_keys[j]] = empty_slot;
                p.slot_to_key[added_slots[j]] = empty_slot;
                p.used[added_slots[j]] = 0;
            }
        }

        const gu_w_base = p.gu_w.contents();
        const gu_s_base = p.gu_s.contents();
        const down_w_base = p.down_w.contents();
        const down_s_base = p.down_s.contents();
        const gu_amax_dst: ?[*]f32 = if (p.gu_amax) |b| @ptrCast(@alignCast(b.contents())) else null;
        const down_amax_dst: ?[*]f32 = if (p.down_amax) |b| @ptrCast(@alignCast(b.contents())) else null;

        const fd_gu_w = checkpoint.files.items[span.gu_w.file].fd;
        const fd_gu_s = checkpoint.files.items[span.gu_s.file].fd;
        const fd_down_w = checkpoint.files.items[span.down_w.file].fd;
        const fd_down_s = checkpoint.files.items[span.down_s.file].fd;

        for (logical_ids, 0..) |id, i| {
            if (early_slots[i] != empty_slot) continue;
            const key = (layer - p.layer_base) * experts_per_layer + id;
            var s = p.key_to_slot[key];
            if (s != empty_slot) {
                // Async prefetch just completed for this expert; run it in late pass.
                p.hits += 1;
                p.touchHit(s);
                if (!p.pinned[s]) {
                    p.pinned[s] = true;
                    pinned_slots[n_pinned] = s;
                    n_pinned += 1;
                }
                out_slots[i] = s;
                late_slots[i] = s;
                continue;
            }
            p.misses += 1;
            s = try p.allocSlot();
            p.key_to_slot[key] = s;
            p.slot_to_key[s] = @intCast(key);
            p.touchInsert(s, false);
            p.pf_tag[s] = false;
            p.pinned[s] = true;
            added_keys[n_added] = @intCast(key);
            added_slots[n_added] = s;
            n_added += 1;
            pinned_slots[n_pinned] = s;
            n_pinned += 1;
            out_slots[i] = s;
            late_slots[i] = s;

            const su: usize = s;
            const eu: usize = id;
            if (gu_amax_dst) |dst| dst[su] = gu_amax_host.?[eu];
            if (down_amax_dst) |dst| dst[su] = down_amax_host.?[eu];

            reqs_buf[n_reqs] = .{ .fd = fd_gu_w, .offset = span.gu_w.at + eu * p.gu_w_stride, .dst = gu_w_base[su * p.gu_w_stride ..][0..p.gu_w_stride] };
            n_reqs += 1;
            reqs_buf[n_reqs] = .{ .fd = fd_gu_s, .offset = span.gu_s.at + eu * p.gu_s_stride, .dst = gu_s_base[su * p.gu_s_stride ..][0..p.gu_s_stride] };
            n_reqs += 1;
            reqs_buf[n_reqs] = .{ .fd = fd_down_w, .offset = span.down_w.at + eu * p.down_w_stride, .dst = down_w_base[su * p.down_w_stride ..][0..p.down_w_stride] };
            n_reqs += 1;
            reqs_buf[n_reqs] = .{ .fd = fd_down_s, .offset = span.down_s.at + eu * p.down_s_stride, .dst = down_s_base[su * p.down_s_stride ..][0..p.down_s_stride] };
            n_reqs += 1;
            p.read_bytes += p.gu_w_stride + p.gu_s_stride + p.down_w_stride + p.down_s_stride;
        }

        ec.last_demand_misses = @intCast(n_added);
        if (n_reqs > 0) {
            if (n_hits == 0) gpu_warm.begin(.gate);
            defer if (n_hits == 0) gpu_warm.end(.gate);
            var ts0: std.c.timespec = undefined;
            var ts1: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
            try ec.readers.readMany(reqs_buf[0..n_reqs]);
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
            const dt = (@as(i128, ts1.sec) - @as(i128, ts0.sec)) * 1_000_000_000 + (@as(i128, ts1.nsec) - @as(i128, ts0.nsec));
            if (dt > 0) p.read_ns += @intCast(dt);
        }
        ec.demands += 1;
    }

    /// Speculatively read-ahead predicted experts for `layer` while the GPU runs the previous visit.
    /// Never evicts slots currently leased by the GPU (`ec.leased_slots`), and ignores errors silently.
    fn prefetch(
        ec: *ExpertCache,
        checkpoint: *const ck.Checkpoint,
        layer: usize,
        predicted_ids: []const u32,
        gu_amax_host: ?[]const f32,
        down_amax_host: ?[]const f32,
        max_in_flight: usize,
        is_dist2: bool,
    ) void {
        const p = ec.poolFor(layer);
        if (p.capacity < 2 * topk) return;
        const span = ec.layers[layer];

        var pinned_slots: [2 * topk]u32 = undefined;
        var n_pinned: usize = 0;
        defer for (pinned_slots[0..n_pinned]) |s| {
            p.pinned[s] = false;
        };

        // Pin active GPU-leased slots if in the same pool so we never overwrite in-flight GPU weights.
        if (ec.n_leased > 0 and ec.leased_pool_nv == (layer < nv_layers)) {
            for (ec.leased_slots[0..ec.n_leased]) |s| {
                if (!p.pinned[s]) {
                    p.pinned[s] = true;
                    pinned_slots[n_pinned] = s;
                    n_pinned += 1;
                }
            }
        }
        // Pin already-resident predicted experts.
        for (predicted_ids) |id| {
            const key = (layer - p.layer_base) * experts_per_layer + id;
            const s = p.key_to_slot[key];
            if (s != empty_slot and !p.pinned[s]) {
                p.pinned[s] = true;
                pinned_slots[n_pinned] = s;
                n_pinned += 1;
            }
        }

        var reqs_buf: [topk * 4]ReadReq = undefined;
        var n_reqs: usize = 0;
        var added_keys: [topk]u32 = undefined;
        var added_slots: [topk]u32 = undefined;
        var n_added: usize = 0;

        const gu_w_base = p.gu_w.contents();
        const gu_s_base = p.gu_s.contents();
        const down_w_base = p.down_w.contents();
        const down_s_base = p.down_s.contents();
        const gu_amax_dst: ?[*]f32 = if (p.gu_amax) |b| @ptrCast(@alignCast(b.contents())) else null;
        const down_amax_dst: ?[*]f32 = if (p.down_amax) |b| @ptrCast(@alignCast(b.contents())) else null;

        const fd_gu_w = checkpoint.files.items[span.gu_w.file].fd;
        const fd_gu_s = checkpoint.files.items[span.gu_s.file].fd;
        const fd_down_w = checkpoint.files.items[span.down_w.file].fd;
        const fd_down_s = checkpoint.files.items[span.down_s.file].fd;

        // Optional track-record scoring: sort non-resident candidates by empirical precision (with rank prior) and gate by min_pct.
        const min_pct = if (is_dist2) ec.ra2_min_pct else ec.ra_min_pct;
        const per_visit_cap = if (is_dist2) ec.ra2_max_miss else ec.ra_max_miss;
        var ordered_ids: [topk]u32 = undefined;
        var n_ordered: usize = 0;
        var all_scores: [topk]u32 = @splat(0);
        const rank_prior = if (is_dist2)
            [topk]u32{ 68, 60, 52, 44, 36, 28, 22, 16 }
        else
            [topk]u32{ 82, 74, 66, 58, 50, 42, 34, 26 };
        if (min_pct > 0) {
            var scores: [topk]u32 = undefined;
            for (predicted_ids, 0..) |id, rank| {
                const gk = layer * experts_per_layer + id;
                const seen: u32 = if (is_dist2) ec.pred2_seen[gk] else ec.pred_seen[gk];
                const hits: u32 = if (is_dist2) ec.pred2_hit[gk] else ec.pred_hit[gk];
                const prior: u32 = rank_prior[@min(rank, topk - 1)];
                const score: u32 = (hits * 100 + prior * 4) / (seen + 4);
                all_scores[rank] = score;
                const key = (layer - p.layer_base) * experts_per_layer + id;
                if (p.key_to_slot[key] != empty_slot) continue;
                if (score < min_pct) continue;
                ordered_ids[n_ordered] = id;
                scores[n_ordered] = score;
                n_ordered += 1;
            }
            // Insertion sort descending by score.
            if (n_ordered > 1) {
                for (1..n_ordered) |i| {
                    const id = ordered_ids[i];
                    const sc = scores[i];
                    var j = i;
                    while (j > 0 and scores[j - 1] < sc) : (j -= 1) {
                        ordered_ids[j] = ordered_ids[j - 1];
                        scores[j] = scores[j - 1];
                    }
                    ordered_ids[j] = id;
                    scores[j] = sc;
                }
            }
        } else {
            for (predicted_ids, 0..) |id, rank| {
                all_scores[rank] = rank_prior[@min(rank, topk - 1)];
                ordered_ids[n_ordered] = id;
                n_ordered += 1;
            }
        }

        var submitted_ids: [topk]u32 = undefined;
        var n_submitted: usize = 0;
        var max_add: usize = per_visit_cap;
        if (ec.async_pf) |pf| {
            const in_f = pf.inFlightCount(ec);
            if (in_f >= max_in_flight) {
                tracePrefetch(layer, predicted_ids, all_scores[0..predicted_ids.len], submitted_ids[0..0]);
                return;
            }
            max_add = @min(per_visit_cap, max_in_flight - in_f);
        }

        for (ordered_ids[0..n_ordered]) |id| {
            if (n_added >= max_add) break; // cap speculative misses per visit so prefetch never stalls visit k+1
            const key = (layer - p.layer_base) * experts_per_layer + id;
            if (p.key_to_slot[key] != empty_slot) continue;
            const s = p.allocSlot() catch break;
            p.key_to_slot[key] = s;
            p.slot_to_key[s] = @intCast(key);
            p.touchInsert(s, true);
            p.pf_tag[s] = true;
            p.pinned[s] = true;
            p.pf_submitted += 1;
            const su: usize = s;
            const eu: usize = id;
            if (gu_amax_dst) |dst| dst[su] = gu_amax_host.?[eu];
            if (down_amax_dst) |dst| dst[su] = down_amax_host.?[eu];

            const r4 = [4]ReadReq{
                .{ .fd = fd_gu_w, .offset = span.gu_w.at + eu * p.gu_w_stride, .dst = gu_w_base[su * p.gu_w_stride ..][0..p.gu_w_stride] },
                .{ .fd = fd_gu_s, .offset = span.gu_s.at + eu * p.gu_s_stride, .dst = gu_s_base[su * p.gu_s_stride ..][0..p.gu_s_stride] },
                .{ .fd = fd_down_w, .offset = span.down_w.at + eu * p.down_w_stride, .dst = down_w_base[su * p.down_w_stride ..][0..p.down_w_stride] },
                .{ .fd = fd_down_s, .offset = span.down_s.at + eu * p.down_s_stride, .dst = down_s_base[su * p.down_s_stride ..][0..p.down_s_stride] },
            };
            if (ec.async_pf) |pf| {
                // Keep p.pinned[s] = true until AsyncPrefetcher finishes and pipeWorker reaps it.
                if (!pf.submit(layer < nv_layers, s, @intCast(key), r4)) {
                    p.key_to_slot[key] = empty_slot;
                    p.slot_to_key[s] = empty_slot;
                    p.used[s] = 0;
                    p.pinned[s] = false;
                    break;
                }
                submitted_ids[n_submitted] = id;
                n_submitted += 1;
                n_added += 1;
                p.read_bytes += p.gu_w_stride + p.gu_s_stride + p.down_w_stride + p.down_s_stride;
            } else {
                added_keys[n_added] = @intCast(key);
                added_slots[n_added] = s;
                submitted_ids[n_submitted] = id;
                n_submitted += 1;
                n_added += 1;
                pinned_slots[n_pinned] = s;
                n_pinned += 1;
                for (r4) |rq| {
                    reqs_buf[n_reqs] = rq;
                    n_reqs += 1;
                }
                p.read_bytes += p.gu_w_stride + p.gu_s_stride + p.down_w_stride + p.down_s_stride;
            }
        }
        tracePrefetch(layer, predicted_ids, all_scores[0..predicted_ids.len], submitted_ids[0..n_submitted]);

        if (n_reqs > 0) {
            ec.readers.readMany(reqs_buf[0..n_reqs]) catch {
                for (0..n_added) |j| {
                    p.key_to_slot[added_keys[j]] = empty_slot;
                    p.slot_to_key[added_slots[j]] = empty_slot;
                    p.used[added_slots[j]] = 0;
                }
            };
        }
    }

    pub const Snapshot = struct {
        nv_hits: u64,
        nv_misses: u64,
        mx_hits: u64,
        mx_misses: u64,
        read_bytes: u64,
        read_ns: u64,
        join_ns: u64,
        pf_submitted: u64,
        pf_used: u64,
        pf_late: u64,
        pf_wasted: u64,
        flash_busy_ns: u64,
    };

    pub fn snapshot(ec: *const ExpertCache) Snapshot {
        return .{
            .nv_hits = ec.nv.hits,
            .nv_misses = ec.nv.misses,
            .mx_hits = ec.mx.hits,
            .mx_misses = ec.mx.misses,
            .read_bytes = ec.nv.read_bytes + ec.mx.read_bytes,
            .read_ns = ec.nv.read_ns + ec.mx.read_ns,
            .join_ns = ec.nv.join_ns + ec.mx.join_ns,
            .pf_submitted = ec.nv.pf_submitted + ec.mx.pf_submitted,
            .pf_used = ec.nv.pf_used + ec.mx.pf_used,
            .pf_late = ec.nv.pf_late + ec.mx.pf_late,
            .pf_wasted = ec.nv.pf_wasted + ec.mx.pf_wasted,
            .flash_busy_ns = flashBusyReadNs(),
        };
    }
};
