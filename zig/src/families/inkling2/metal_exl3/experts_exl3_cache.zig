//! Bounded-RAM routed EXL3 expert cache for mobile Metal (TF_INK_EXL3_CACHE_MB / TF_INKLING2_EXPERT_CACHE_MB).
//! Keeps routed expert `.trellis` tensors in checkpoint shard files and streams misses into fixed
//! shared Metal slabs with CLOCK eviction and multi-threaded Darwin F_NOCACHE pread, updating
//! `store.descriptors` GPU pointers in place with zero shader changes.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const exl3 = @import("../../../core/exl3_projection.zig");

const empty_slot: i32 = -1;
const max_slab_bytes: usize = 256 << 20; // 256 MiB per Metal buffer (safe for iOS maxBufferLength)
const max_readers: usize = 8;

extern "c" fn os_proc_available_memory() usize;

/// Byte cap for the routed-expert trellis slabs from TF_INK_EXL3_CACHE_MB (or TF_INKLING2_EXPERT_CACHE_MB).
/// On iOS, defaults automatically from `os_proc_available_memory()` so the app never hits Jetsam.
/// On macOS, returns null (full-resident) unless an env var is explicitly set.
pub fn budgetFromEnv() !?u64 {
    if (std.c.getenv("TF_INK_EXL3_CACHE_MB") orelse std.c.getenv("TF_INKLING2_EXPERT_CACHE_MB")) |raw| {
        const text = std.mem.span(raw);
        if (text.len == 0) return null;
        const mb = std.fmt.parseInt(u64, text, 10) catch return error.Inkling2ExpertCacheBudget;
        if (mb == 0) return null;
        return try std.math.mul(u64, mb, 1 << 20);
    }
    if (comptime builtin.os.tag == .ios) {
        const avail: u64 = @intCast(os_proc_available_memory());
        const reserve: u64 = 2100 * (1 << 20); // ~1.4 GiB dense + ~0.3 GiB KV/scratch + ~0.4 GiB iOS headroom (measured 5.65/5.98 GiB on Duo)
        const min_budget: u64 = 512 * (1 << 20);
        const max_budget: u64 = 4096 * (1 << 20);
        const auto = if (avail > reserve + min_budget) @min(avail - reserve, max_budget) else min_budget;
        std.log.info("exl3 expert cache (iOS auto): avail={d:.1} MiB -> budget={d:.1} MiB", .{
            @as(f64, @floatFromInt(avail)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(auto)) / (1024.0 * 1024.0),
        });
        return auto;
    }
    return null;
}

fn readersFromEnv() usize {
    const raw = std.c.getenv("TF_INK_EXL3_READERS") orelse std.c.getenv("TF_INKLING2_EXPERT_READERS") orelse return max_readers;
    const n = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch max_readers;
    return std.math.clamp(n, 1, max_readers);
}

/// Predicate for Checkpoint.addFileSplit: defer routed-expert `.trellis` tensors while keeping scales & dense weights resident.
pub fn deferExl3Trellis(name: []const u8, _: usize) bool {
    return std.mem.indexOf(u8, name, ".mlp.experts.") != null and std.mem.endsWith(u8, name, ".trellis");
}

fn setNoCache(fd: std.c.fd_t) void {
    if (comptime builtin.os.tag.isDarwin()) {
        const raw = std.c.getenv("TF_INKLING2_NOCACHE");
        if (comptime builtin.os.tag == .ios) {
            // On iOS, clean file-backed page cache is purgeable (does not count toward phys_footprint) and boosts flash read throughput.
            if (raw == null or !std.mem.eql(u8, std.mem.span(raw.?), "1")) return;
        } else {
            if (raw != null and std.mem.eql(u8, std.mem.span(raw.?), "0")) return;
        }
        _ = std.c.fcntl(fd, @as(c_int, 48), @as(c_int, 1));
    }
}

fn useRdAdvise() bool {
    if (comptime !builtin.os.tag.isDarwin()) return false;
    const raw = std.c.getenv("TF_INK_EXL3_RDADVISE");
    if (comptime builtin.os.tag == .ios) {
        if (raw == null) return true;
        return !std.mem.eql(u8, std.mem.span(raw.?), "0");
    }
    if (raw == null) return false;
    return std.mem.eql(u8, std.mem.span(raw.?), "1");
}

const Radvisory = extern struct {
    ra_offset: i64,
    ra_count: c_int,
};

fn rdAdviseBatch(reqs: []const ReadReq) void {
    if (comptime builtin.os.tag.isDarwin()) {
        for (reqs) |r| {
            var radv = Radvisory{ .ra_offset = @intCast(r.off), .ra_count = @intCast(r.dst.len) };
            _ = std.c.fcntl(r.fd, @as(c_int, 44), &radv); // F_RDADVISE = 44 on Darwin
        }
    }
}

extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;

fn promoteThreadQoS() void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = pthread_set_qos_class_self_np(0x21, 0);
    }
}

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn preadAll(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(offset + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.UnexpectedEof;
        done += @intCast(n);
    }
}

pub const ExpertLoc = struct {
    fd: [3]std.c.fd_t,
    off: [3]u64,
    bytes: [3]u32,
    proj_off: [3]u32,
};

const ReadReq = struct {
    fd: std.c.fd_t,
    off: u64,
    dst: []u8,
};

const Pool = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work_cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    done_cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    threads: [max_readers]?std.Thread = @splat(null),
    n_threads: usize = 0,
    reqs: []const ReadReq = &.{},
    next_idx: usize = 0,
    active_workers: usize = 0,
    generation: u64 = 0,
    failed: bool = false,
    stop: bool = false,

    fn start(self: *Pool, count: usize) !void {
        self.n_threads = std.math.clamp(count, 1, max_readers);
        for (0..self.n_threads) |i| {
            self.threads[i] = try std.Thread.spawn(.{}, workerMain, .{self});
        }
    }

    fn deinit(self: *Pool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.stop = true;
        _ = std.c.pthread_cond_broadcast(&self.work_cv);
        _ = std.c.pthread_mutex_unlock(&self.mu);
        for (0..self.n_threads) |i| {
            if (self.threads[i]) |t| {
                t.join();
                self.threads[i] = null;
            }
        }
    }

    fn workerMain(self: *Pool) void {
        promoteThreadQoS();
        var seen_gen: u64 = 0;
        while (true) {
            _ = std.c.pthread_mutex_lock(&self.mu);
            while (!self.stop and self.generation == seen_gen) {
                _ = std.c.pthread_cond_wait(&self.work_cv, &self.mu);
            }
            if (self.stop) {
                _ = std.c.pthread_mutex_unlock(&self.mu);
                return;
            }
            seen_gen = self.generation;
            const reqs = self.reqs;
            while (true) {
                const idx = self.next_idx;
                if (idx >= reqs.len) break;
                self.next_idx = idx + 1;
                _ = std.c.pthread_mutex_unlock(&self.mu);
                const r = reqs[idx];
                preadAll(r.fd, r.dst, r.off) catch {
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    self.failed = true;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                };
                _ = std.c.pthread_mutex_lock(&self.mu);
            }
            self.active_workers -= 1;
            if (self.active_workers == 0) {
                _ = std.c.pthread_cond_signal(&self.done_cv);
            }
            _ = std.c.pthread_mutex_unlock(&self.mu);
        }
    }

    fn run(self: *Pool, reqs: []const ReadReq) !void {
        if (reqs.len == 0) return;
        if (reqs.len == 1 or self.n_threads <= 1) {
            for (reqs) |r| try preadAll(r.fd, r.dst, r.off);
            return;
        }
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.reqs = reqs;
        self.next_idx = 0;
        self.active_workers = self.n_threads;
        self.failed = false;
        self.generation += 1;
        _ = std.c.pthread_cond_broadcast(&self.work_cv);
        while (self.active_workers > 0) {
            _ = std.c.pthread_cond_wait(&self.done_cv, &self.mu);
        }
        const bad = self.failed;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        if (bad) return error.ReadFailed;
    }
};

pub const Stats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    read_bytes: u64 = 0,
    read_ns: u64 = 0,
};

pub const Cache = struct {
    gpa: std.mem.Allocator,
    layers: usize,
    experts: usize,
    slot_bytes: usize,
    slots_per_slab: usize,
    num_slots: usize,
    slabs: []mtl.Buffer,
    slab_cpu: [][*]u8,
    slab_gpu: []u64,
    locs: []ExpertLoc,
    resident_slot: []i32,
    slot_owner: []i32,
    slot_ref: []u8,
    hit_ids: mtl.Buffer,
    miss_ids: mtl.Buffer,
    clock_hand: usize = 0,
    pool: Pool = .{},
    stats: Stats = .{},

    pub fn init(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        cp: *const ck.Checkpoint,
        layers: usize,
        experts: usize,
        locs: []ExpertLoc,
        slot_bytes: usize,
        budget_bytes: u64,
    ) !*Cache {
        // Apply F_NOCACHE to all open checkpoint shard descriptors once.
        for (cp.files.items) |f| setNoCache(f.fd);

        const total_experts = layers * experts;
        const aligned_slot = std.mem.alignForward(usize, slot_bytes, 64);
        const raw_slots: usize = @intCast(budget_bytes / aligned_slot);
        // Minimum 128 slots so a full single-layer prefill visit never evicts its own active experts.
        const num_slots = @min(total_experts, @max(@as(usize, 128), raw_slots));
        const slots_per_slab = @max(@as(usize, 1), max_slab_bytes / aligned_slot);
        const n_slabs = (num_slots + slots_per_slab - 1) / slots_per_slab;

        const self = try gpa.create(Cache);
        errdefer gpa.destroy(self);

        const slabs = try gpa.alloc(mtl.Buffer, n_slabs);
        errdefer gpa.free(slabs);
        const slab_cpu = try gpa.alloc([*]u8, n_slabs);
        errdefer gpa.free(slab_cpu);
        const slab_gpu = try gpa.alloc(u64, n_slabs);
        errdefer gpa.free(slab_gpu);

        var made_slabs: usize = 0;
        errdefer for (slabs[0..made_slabs]) |b| b.deinit();
        var remaining = num_slots;
        for (0..n_slabs) |si| {
            const take = @min(remaining, slots_per_slab);
            const buf = try device.buffer(take * aligned_slot, mtl.ResourceOptions.shared);
            slabs[si] = buf;
            slab_cpu[si] = buf.contents();
            slab_gpu[si] = buf.gpuAddress();
            made_slabs += 1;
            remaining -= take;
        }

        const resident_slot = try gpa.alloc(i32, total_experts);
        errdefer gpa.free(resident_slot);
        @memset(resident_slot, empty_slot);

        const slot_owner = try gpa.alloc(i32, num_slots);
        errdefer gpa.free(slot_owner);
        @memset(slot_owner, empty_slot);

        const slot_ref = try gpa.alloc(u8, num_slots);
        errdefer gpa.free(slot_ref);
        @memset(slot_ref, 0);

        const hit_ids = try device.buffer(64, mtl.ResourceOptions.shared);
        errdefer hit_ids.deinit();
        const miss_ids = try device.buffer(64, mtl.ResourceOptions.shared);
        errdefer miss_ids.deinit();

        self.* = .{
            .gpa = gpa,
            .layers = layers,
            .experts = experts,
            .slot_bytes = aligned_slot,
            .slots_per_slab = slots_per_slab,
            .num_slots = num_slots,
            .slabs = slabs,
            .slab_cpu = slab_cpu,
            .slab_gpu = slab_gpu,
            .locs = locs,
            .resident_slot = resident_slot,
            .slot_owner = slot_owner,
            .slot_ref = slot_ref,
            .hit_ids = hit_ids,
            .miss_ids = miss_ids,
        };
        try self.pool.start(readersFromEnv());

        std.log.info(
            "exl3 expert cache: {d} slots ({d:.1} MiB in {d} slab(s), {d} bytes/slot, {d} readers)",
            .{ num_slots, @as(f64, @floatFromInt(self.ownedBytes())) / (1024.0 * 1024.0), n_slabs, aligned_slot, self.pool.n_threads },
        );
        return self;
    }

    pub fn ownedBytes(self: *const Cache) usize {
        var total: usize = 0;
        for (self.slabs) |b| total += b.length();
        return total;
    }

    pub fn deinit(self: *Cache) void {
        self.pool.deinit();
        self.miss_ids.deinit();
        self.hit_ids.deinit();
        for (self.slabs) |b| b.deinit();
        self.gpa.free(self.slabs);
        self.gpa.free(self.slab_cpu);
        self.gpa.free(self.slab_gpu);
        self.gpa.free(self.locs);
        self.gpa.free(self.resident_slot);
        self.gpa.free(self.slot_owner);
        self.gpa.free(self.slot_ref);
        self.gpa.destroy(self);
    }

    fn slotCpu(self: *const Cache, slot: usize) [*]u8 {
        const si = slot / self.slots_per_slab;
        const li = slot % self.slots_per_slab;
        return self.slab_cpu[si] + li * self.slot_bytes;
    }

    fn slotGpu(self: *const Cache, slot: usize) u64 {
        const si = slot / self.slots_per_slab;
        const li = slot % self.slots_per_slab;
        return self.slab_gpu[si] + @as(u64, li * self.slot_bytes);
    }

    fn pickVictim(self: *Cache, layer: usize, needed: *const [128]bool) usize {
        const layer_base: i32 = @intCast(layer * self.experts);
        const layer_end: i32 = layer_base + @as(i32, @intCast(self.experts));
        // Scan up to 2 full rotations to find an unpinned, unreferenced victim.
        for (0..self.num_slots * 2 + 1) |_| {
            const slot = self.clock_hand;
            self.clock_hand = (slot + 1) % self.num_slots;
            const owner = self.slot_owner[slot];
            if (owner == empty_slot) return slot;
            if (owner >= layer_base and owner < layer_end) {
                const e: usize = @intCast(owner - layer_base);
                if (needed[e]) continue;
            }
            if (self.slot_ref[slot] != 0) {
                self.slot_ref[slot] = 0;
                continue;
            }
            return slot;
        }
        unreachable;
    }

    fn reqLessThan(_: void, a: ReadReq, b: ReadReq) bool {
        if (a.fd != b.fd) return a.fd < b.fd;
        return a.off < b.off;
    }

    pub const SplitPlan = struct {
        n_hits: usize = 0,
        n_misses: usize = 0,
        misses: [128]u32 = undefined,
        needed: [128]bool = @splat(false),
    };

    /// Classifies `route_ids` (single decode token, <= 16 pairs) into HITs (already resident)
    /// and MISSes (need flash read), pinning HITs and populating `hit_ids` / `miss_ids`.
    pub fn planLayerSplit(self: *Cache, layer: usize, route_ids: []const u32) SplitPlan {
        var sp: SplitPlan = .{};
        const h_dst = self.hit_ids.slice(u32, route_ids.len);
        const m_dst = self.miss_ids.slice(u32, route_ids.len);
        var seen_miss: [128]bool = @splat(false);
        for (route_ids, 0..) |id, i| {
            if (id >= self.experts) {
                h_dst[i] = std.math.maxInt(u32);
                m_dst[i] = std.math.maxInt(u32);
                continue;
            }
            sp.needed[id] = true;
            const key = layer * self.experts + id;
            const slot = self.resident_slot[key];
            if (slot != empty_slot) {
                self.slot_ref[@intCast(slot)] = 1;
                h_dst[i] = id;
                m_dst[i] = std.math.maxInt(u32);
                sp.n_hits += 1;
                self.stats.hits += 1;
            } else {
                h_dst[i] = std.math.maxInt(u32);
                m_dst[i] = id;
                if (!seen_miss[id]) {
                    seen_miss[id] = true;
                    sp.misses[sp.n_misses] = id;
                    sp.n_misses += 1;
                    self.stats.misses += 1;
                }
            }
        }
        return sp;
    }

    /// Streams all planned misses from flash into unpinned cache slots and updates `descriptors`.
    /// Safe to run concurrently while the GPU executes the HIT experts in `sp` (disjoint slots & descriptors).
    pub fn loadPlannedMisses(
        self: *Cache,
        layer: usize,
        sp: *const SplitPlan,
        descriptors: []exl3.ExpertDescriptor,
    ) !void {
        if (sp.n_misses == 0) return;
        var reqs: [128 * 3]ReadReq = undefined;
        var n_reqs: usize = 0;
        var bytes_this_visit: u64 = 0;

        for (sp.misses[0..sp.n_misses]) |e| {
            const key = layer * self.experts + e;
            const slot = self.pickVictim(layer, &sp.needed);
            const old_owner = self.slot_owner[slot];
            if (old_owner != empty_slot) {
                self.resident_slot[@intCast(old_owner)] = empty_slot;
            }
            self.resident_slot[key] = @intCast(slot);
            self.slot_owner[slot] = @intCast(key);
            self.slot_ref[slot] = 1;

            const loc = self.locs[key];
            const cpu_base = self.slotCpu(slot);
            const gpu_base = self.slotGpu(slot);
            for (0..3) |p| {
                const dst = (cpu_base + loc.proj_off[p])[0..loc.bytes[p]];
                reqs[n_reqs] = .{ .fd = loc.fd[p], .off = loc.off[p], .dst = dst };
                n_reqs += 1;
                bytes_this_visit += loc.bytes[p];
                const d_idx = (layer * 3 + p) * self.experts + e;
                descriptors[d_idx].trellis = gpu_base + loc.proj_off[p];
            }
        }

        if (n_reqs > 1) {
            std.mem.sort(ReadReq, reqs[0..n_reqs], {}, reqLessThan);
        }
        if (useRdAdvise()) rdAdviseBatch(reqs[0..n_reqs]);
        const t0 = monotonicNs();
        try self.pool.run(reqs[0..n_reqs]);
        const t1 = monotonicNs();
        self.stats.read_bytes += bytes_this_visit;
        self.stats.read_ns += (t1 - t0);
    }

    /// Ensures every routed expert in `route_ids` for `layer` is resident in the cache slabs
    /// and updates `descriptors` GPU trellis pointers in place.
    pub fn ensureLayerExperts(
        self: *Cache,
        layer: usize,
        route_ids: []const u32,
        descriptors: []exl3.ExpertDescriptor,
    ) !void {
        var needed: [128]bool = @splat(false);
        var unique_ids: [128]u32 = undefined;
        var n_unique: usize = 0;
        for (route_ids) |id| {
            if (id >= self.experts) continue;
            if (!needed[id]) {
                needed[id] = true;
                unique_ids[n_unique] = id;
                n_unique += 1;
            }
        }

        var misses: [128]u32 = undefined;
        var n_misses: usize = 0;
        for (unique_ids[0..n_unique]) |e| {
            const key = layer * self.experts + e;
            const slot = self.resident_slot[key];
            if (slot != empty_slot) {
                self.slot_ref[@intCast(slot)] = 1;
                self.stats.hits += 1;
            } else {
                misses[n_misses] = e;
                n_misses += 1;
                self.stats.misses += 1;
            }
        }
        if (n_misses == 0) return;

        var reqs: [128 * 3]ReadReq = undefined;
        var n_reqs: usize = 0;
        var bytes_this_visit: u64 = 0;

        for (misses[0..n_misses]) |e| {
            const key = layer * self.experts + e;
            const slot = self.pickVictim(layer, &needed);
            const old_owner = self.slot_owner[slot];
            if (old_owner != empty_slot) {
                self.resident_slot[@intCast(old_owner)] = empty_slot;
            }
            self.resident_slot[key] = @intCast(slot);
            self.slot_owner[slot] = @intCast(key);
            self.slot_ref[slot] = 1;

            const loc = self.locs[key];
            const cpu_base = self.slotCpu(slot);
            const gpu_base = self.slotGpu(slot);
            for (0..3) |p| {
                const dst = (cpu_base + loc.proj_off[p])[0..loc.bytes[p]];
                reqs[n_reqs] = .{ .fd = loc.fd[p], .off = loc.off[p], .dst = dst };
                n_reqs += 1;
                bytes_this_visit += loc.bytes[p];
                const d_idx = (layer * 3 + p) * self.experts + e;
                descriptors[d_idx].trellis = gpu_base + loc.proj_off[p];
            }
        }

        if (n_reqs > 1) {
            std.mem.sort(ReadReq, reqs[0..n_reqs], {}, reqLessThan);
        }
        if (useRdAdvise()) rdAdviseBatch(reqs[0..n_reqs]);
        const t0 = monotonicNs();
        try self.pool.run(reqs[0..n_reqs]);
        const t1 = monotonicNs();
        self.stats.read_bytes += bytes_this_visit;
        self.stats.read_ns += (t1 - t0);
    }
};
