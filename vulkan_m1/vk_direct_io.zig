//! Shared parallel O_DIRECT storage reader for Android Vulkan MoE engines
//! (vk_minicpm5.zig and vk_inkling2.zig).
//! - Persistent worker pool (default 6 threads, configurable via TF_VK_IO_THREADS) woken via
//!   Linux futex / macOS __ulock_wait (sub-microsecond wakeup, zero per-layer thread spawn).
//! - Per-worker 4096-byte aligned bounce buffer (4 MiB) for O_DIRECT pread (bypasses Android
//!   page cache so read-once experts don't evict MemAvailable).
//! - Automatic span coalescing: adjacent tensors (e.g. all 9 tensors of an Inkling EXL3 expert
//!   or MiniCPM5 gate+up weights/scales) are fetched in ONE single aligned O_DIRECT pread.
const std = @import("std");
const builtin = @import("builtin");

pub fn openDirect(path: [*:0]const u8) std.c.fd_t {
    if (std.c.getenv("TF_VK_NO_ODIRECT")) |v| {
        const s = std.mem.span(v);
        if (s.len > 0 and s[0] != '0') return -1;
    }
    if (comptime @hasField(std.c.O, "DIRECT")) {
        var flags: std.c.O = .{ .ACCMODE = .RDONLY };
        @field(flags, "DIRECT") = true;
        const fd = std.c.open(path, flags, @as(std.c.mode_t, 0));
        if (fd < 0) return fd;
        if (directMatchesCached(path, fd)) return fd;
        _ = std.c.close(fd);
        std.debug.print("VK_ODIRECT off: direct reads differ from ordinary reads, using ordinary reads for {s}\n", .{std.fs.path.basename(std.mem.span(path))});
        return -1;
    } else return -1;
}

const PROBE_BYTES: usize = 64 * 1024;

/// Some phones return success and all zeros for O_DIRECT reads from shared storage (seen on a RedMagic
/// NX819J, SM8975, on /storage/emulated through FUSE), which fills the weights with zeros and ends in
/// NonfiniteLogit. Reads blocks at the start, middle and end both ways; false if any differs.
/// The direct read comes first, so that pages cached by the ordinary read cannot answer it.
fn directMatchesCached(path: [*:0]const u8, direct_fd: std.c.fd_t) bool {
    const cfd = std.c.open(path, .{ .ACCMODE = .RDONLY });
    if (cfd < 0) return false;
    defer _ = std.c.close(cfd);
    const end = std.c.lseek(cfd, 0, std.c.SEEK.END);
    if (end <= 0) return false;
    const size: u64 = @intCast(end);
    const S = struct {
        threadlocal var direct: [PROBE_BYTES]u8 align(4096) = undefined;
        threadlocal var cached: [PROBE_BYTES]u8 = undefined;
    };
    const page_mask = ~@as(u64, 4095);
    const last: u64 = if (size > PROBE_BYTES) (size - PROBE_BYTES + 4095) & page_mask else 0;
    for ([_]u64{ 0, (size / 2) & page_mask, last }) |off| {
        if (off >= size) continue;
        const want: usize = @intCast(@min(@as(u64, PROBE_BYTES), size - off));
        // A direct read asks for whole pages; at the end of the file it returns fewer bytes.
        if (!readFull(direct_fd, S.direct[0..std.mem.alignForward(usize, want, 4096)], want, off)) return false;
        if (!readFull(cfd, S.cached[0..want], want, off)) return false;
        if (!std.mem.eql(u8, S.direct[0..want], S.cached[0..want])) return false;
    }
    return true;
}

fn readFull(fd: std.c.fd_t, buf: []u8, need: usize, off: u64) bool {
    var done: usize = 0;
    while (done < need) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(off + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        done += @intCast(n);
    }
    return true;
}

fn futexWait(ptr: *const std.atomic.Value(u32), expected: u32) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.__ulock_wait(.{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true }, @constCast(&ptr.raw), expected, 0);
        return;
    }
    const linux = std.os.linux;
    _ = linux.syscall4(.futex, @intFromPtr(&ptr.raw), 128, expected, 0); // FUTEX_WAIT_PRIVATE
}

fn futexWakeAll(ptr: *const std.atomic.Value(u32)) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.__ulock_wake(.{ .op = .COMPARE_AND_WAIT, .WAKE_ALL = true, .NO_ERRNO = true }, @constCast(&ptr.raw), 0);
        return;
    }
    const linux = std.os.linux;
    _ = linux.syscall3(.futex, @intFromPtr(&ptr.raw), 129, 0x7fffffff); // FUTEX_WAKE_PRIVATE
}

pub fn preadAll(fd: std.c.fd_t, dst: []u8, off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(off + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        done += @intCast(n);
    }
    return true;
}

pub const SubCopy = struct {
    rel_off: usize,
    dst: []u8,
};

pub const SpanTask = struct {
    fd_direct: std.c.fd_t,
    fd_cached: std.c.fd_t,
    span_off: u64,
    span_len: usize,
    copies: [10]SubCopy = undefined,
    n_copies: u8 = 0,
};

pub const ReadItem = struct {
    fd_direct: std.c.fd_t,
    fd_cached: std.c.fd_t,
    file_off: u64,
    dst: []u8,
};

const BOUNCE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB aligned bounce buffer per worker
const MAX_COALESCE_GAP: u64 = 16 * 1024; // coalesce spans separated by <= 16 KiB
const MAX_COALESCE_LEN: usize = 3584 * 1024; // max 3.5 MiB per coalesced span
const MAX_BG_WORKERS: usize = 7; // + caller thread = up to 8 total workers

/// Coalesces a small list of ReadItems (typically 1 expert's 6..9 tensors) into SpanTasks.
/// Sorts by (fd_cached, file_off) and merges adjacent items on the same fd within MAX_COALESCE_GAP.
pub fn coalesceItems(items: []ReadItem, out_tasks: []SpanTask) usize {
    // Insertion sort by (fd_cached, file_off)
    for (1..items.len) |i| {
        const cur = items[i];
        var j = i;
        while (j > 0) : (j -= 1) {
            const prev = items[j - 1];
            if (prev.fd_cached < cur.fd_cached or (prev.fd_cached == cur.fd_cached and prev.file_off <= cur.file_off)) break;
            items[j] = prev;
        }
        items[j] = cur;
    }

    var n_tasks: usize = 0;
    for (items) |it| {
        if (it.dst.len == 0) continue;
        if (n_tasks > 0) {
            var last = &out_tasks[n_tasks - 1];
            const last_end = last.span_off + last.span_len;
            const new_end = @max(last_end, it.file_off + it.dst.len);
            if (last.fd_cached == it.fd_cached and
                it.file_off >= last.span_off and
                it.file_off <= last_end + MAX_COALESCE_GAP and
                new_end - last.span_off <= MAX_COALESCE_LEN and
                last.n_copies < last.copies.len)
            {
                last.span_len = @intCast(new_end - last.span_off);
                last.copies[last.n_copies] = .{
                    .rel_off = @intCast(it.file_off - last.span_off),
                    .dst = it.dst,
                };
                last.n_copies += 1;
                continue;
            }
        }
        if (n_tasks >= out_tasks.len) break;
        var t = SpanTask{
            .fd_direct = it.fd_direct,
            .fd_cached = it.fd_cached,
            .span_off = it.file_off,
            .span_len = it.dst.len,
            .n_copies = 1,
        };
        t.copies[0] = .{ .rel_off = 0, .dst = it.dst };
        out_tasks[n_tasks] = t;
        n_tasks += 1;
    }
    return n_tasks;
}

fn execTask(task: *const SpanTask, scratch: []align(4096) u8) bool {
    if (task.fd_direct >= 0) {
        const lo = task.span_off & ~@as(u64, 4095);
        const lead: usize = @intCast(task.span_off - lo);
        const need = lead + task.span_len;
        const total = (need + 4095) & ~@as(usize, 4095);
        if (total <= scratch.len) {
            var done: usize = 0;
            var ok = true;
            while (done < total) {
                const n = std.c.pread(task.fd_direct, scratch.ptr + done, total - done, @intCast(lo + done));
                if (n < 0) {
                    if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
                    ok = false;
                    break;
                }
                if (n == 0) {
                    if (done < need) ok = false;
                    break;
                }
                done += @intCast(n);
            }
            if (ok) {
                for (task.copies[0..task.n_copies]) |cp| {
                    @memcpy(cp.dst, scratch[lead + cp.rel_off ..][0..cp.dst.len]);
                }
                return true;
            }
        }
    }
    // Cached fallback (macOS or unaligned/short O_DIRECT fallback)
    if (task.span_len <= scratch.len) {
        if (preadAll(task.fd_cached, scratch[0..task.span_len], task.span_off)) {
            for (task.copies[0..task.n_copies]) |cp| {
                @memcpy(cp.dst, scratch[cp.rel_off ..][0..cp.dst.len]);
            }
            return true;
        }
    }
    for (task.copies[0..task.n_copies]) |cp| {
        if (!preadAll(task.fd_cached, cp.dst, task.span_off + cp.rel_off)) return false;
    }
    return true;
}

pub const DirectIoPool = struct {
    a: std.mem.Allocator,
    n_bg: usize,
    threads: [MAX_BG_WORKERS]?std.Thread = @splat(null),
    scratches: [MAX_BG_WORKERS + 1][]align(4096) u8 = undefined,

    // Synchronized job state (single caller at a time)
    gen: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    tasks_ptr: [*]const SpanTask = undefined,
    tasks_len: usize = 0,
    next_idx: std.atomic.Value(usize) = .init(0),
    done_workers: std.atomic.Value(u32) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),

    pub fn init(a: std.mem.Allocator) !*DirectIoPool {
        const self = try a.create(DirectIoPool);
        errdefer a.destroy(self);
        const want_total: usize = blk: {
            if (std.c.getenv("TF_VK_IO_THREADS")) |v| {
                const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 6;
                break :blk @max(1, @min(MAX_BG_WORKERS + 1, n));
            }
            break :blk 6;
        };
        const n_bg = want_total - 1;
        self.* = .{ .a = a, .n_bg = n_bg };

        var alloced: usize = 0;
        errdefer for (0..alloced) |i| a.free(self.scratches[i]);
        for (0..want_total) |i| {
            self.scratches[i] = try a.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(4096), BOUNCE_BYTES);
            alloced += 1;
        }

        for (0..n_bg) |bi| {
            self.threads[bi] = std.Thread.spawn(.{}, workerMain, .{ self, bi + 1 }) catch null;
        }
        return self;
    }

    pub fn deinit(self: *DirectIoPool) void {
        self.stop.store(true, .release);
        _ = self.gen.fetchAdd(1, .acq_rel);
        futexWakeAll(&self.gen);
        for (0..self.n_bg) |bi| {
            if (self.threads[bi]) |th| th.join();
        }
        for (0..self.n_bg + 1) |i| self.a.free(self.scratches[i]);
        self.a.destroy(self);
    }

    fn workerMain(self: *DirectIoPool, slot: usize) void {
        const scratch = self.scratches[slot];
        var seen_gen: u32 = 0;
        while (true) {
            while (true) {
                const cur = self.gen.load(.acquire);
                if (cur != seen_gen) {
                    seen_gen = cur;
                    break;
                }
                futexWait(&self.gen, seen_gen);
            }
            if (self.stop.load(.acquire)) return;
            self.drainTasks(scratch);
            _ = self.done_workers.fetchAdd(1, .acq_rel);
            futexWakeAll(&self.done_workers);
        }
    }

    fn drainTasks(self: *DirectIoPool, scratch: []align(4096) u8) void {
        const len = self.tasks_len;
        const ptr = self.tasks_ptr;
        while (true) {
            const idx = self.next_idx.fetchAdd(1, .monotonic);
            if (idx >= len) return;
            if (!execTask(&ptr[idx], scratch)) {
                self.failed.store(true, .release);
            }
        }
    }

    pub fn run(self: *DirectIoPool, tasks: []const SpanTask) !void {
        if (tasks.len == 0) return;
        if (tasks.len == 1 or self.n_bg == 0) {
            for (tasks) |*t| {
                if (!execTask(t, self.scratches[0])) return error.DirectIoReadFailed;
            }
            return;
        }
        var active_bg: u32 = 0;
        for (0..self.n_bg) |bi| if (self.threads[bi] != null) {
            active_bg += 1;
        };
        if (active_bg == 0) {
            for (tasks) |*t| {
                if (!execTask(t, self.scratches[0])) return error.DirectIoReadFailed;
            }
            return;
        }

        self.tasks_ptr = tasks.ptr;
        self.tasks_len = tasks.len;
        self.next_idx.store(0, .release);
        self.done_workers.store(0, .release);
        self.failed.store(false, .release);

        _ = self.gen.fetchAdd(1, .acq_rel);
        futexWakeAll(&self.gen);

        // Caller participates as worker 0!
        self.drainTasks(self.scratches[0]);

        // Wait for all background workers to finish this batch
        while (true) {
            const d = self.done_workers.load(.acquire);
            if (d >= active_bg) break;
            futexWait(&self.done_workers, d);
        }
        if (self.failed.load(.acquire)) return error.DirectIoReadFailed;
    }
};
