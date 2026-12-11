//! Reader threads for the expert cache's uncached positional reads. Darwin's POSIX AIO runs on a few kernel threads
//! shared by every process (kern.aiothreads, 4 here), so whole-expert reads queue behind each other; blocking preads
//! on our own threads keep `threads` reads in flight. Demand reads go ahead of read-ahead ones. Several callers (the
//! demand owner and the forecast worker) may wait on the pool at once; each waits for its own batch.
const std = @import("std");
const builtin = @import("builtin");
const fsr = @import("core").fsr;
const q2 = @import("expert_q2.zig");

/// TF_QWEN4_EXPERT_READERS: reader threads (default 8; 0 reads serially on the caller's thread).
pub fn threadsFromEnv() usize {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_READERS") orelse return 8;
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 8;
}

/// TF_QWEN4_EXPERT_READ_CHUNK_KB (experiment, default 0: off): a read longer than this many KiB goes to the reader
/// threads as pieces of that size, cut at multiples of it in the file, so one expert's bytes are in flight on several
/// threads at once instead of one. The bytes read are the same; only how many preads carry them differs.
pub fn chunkFromEnv() usize {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_READ_CHUNK_KB") orelse return 0;
    return (std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0) << 10;
}

/// TF_QWEN4_EXPERT_READ_MBPS (diagnostic): emulate a slower flash device. Each read completes no earlier than an
/// emulated device moving bytes one read after another at this rate (MB/s) would finish it; 0 or unset: off.
fn emulatedRate() f64 {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_READ_MBPS") orelse return 0;
    const v = std.fmt.parseFloat(f64, std.mem.span(raw)) catch return 0;
    return v * 1e6;
}

/// TF_QWEN4_THREAD_QOS (default 1; 0 turns it off, for A/B): whether the cache's threads ask for a QoS class.
pub fn qosFromEnv() bool {
    const raw = std.c.getenv("TF_QWEN4_THREAD_QOS") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

/// TF_QWEN4_EXPERT_AHEAD_QOS=1 (experiment, default off): the cache's read-ahead worker asks for the readers' QoS
/// class too. Without it that thread, which every forecast must wake before a read is queued, has no class.
pub fn aheadQosFromEnv() bool {
    const raw = std.c.getenv("TF_QWEN4_EXPERT_AHEAD_QOS") orelse return false;
    return std.mem.eql(u8, std.mem.span(raw), "1");
}

extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) c_int;
/// For a thread's entry on Apple systems: QOS_CLASS_USER_INTERACTIVE, as the thread that waits for it has. A thread
/// spawned without a class may be scheduled on the efficiency cores (iOS), where a token's reads and demands lag.
pub fn raiseQos() void {
    if (comptime !builtin.os.tag.isDarwin()) return;
    if (qosFromEnv()) _ = pthread_set_qos_class_self_np(0x21, 0);
}

fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

pub const Pool = struct {
    const Batch = struct { left: usize, failed: bool = false, bytes: u64 = 0 };
    /// `q2`: `request.span` is a run of FP4 codes twice the destination's length, read into the thread's scratch and
    /// written to the destination as 2-bit codes (expert_q2.zig).
    const Item = struct { fd: c_int, request: fsr.reader.Request, batch: *Batch, q2: bool = false };
    const capacity = 256;

    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work: std.c.pthread_cond_t = .{},
    done: std.c.pthread_cond_t = .{},
    /// [0] demand, [1] read-ahead: rings of pending reads.
    queues: [2]struct { items: [capacity]Item = undefined, head: usize = 0, len: usize = 0 } = .{ .{}, .{} },
    stop: bool = false,
    threads: []std.Thread = &.{},
    a: std.mem.Allocator,
    rate: f64 = 0,
    chunk: usize = 0,
    device_free_ns: u64 = 0, // under mu: when the emulated device finishes its queued bytes
    /// A thread's buffer for the FP4 codes of a 2-bit read (`create`'s `scratch` bytes each; none without it).
    scratch: [][]u8 = &.{},

    /// `scratch`: the longest 2-bit read's FP4 bytes (a longer one is read in pieces of this size), or 0.
    pub fn create(a: std.mem.Allocator, n: usize, scratch: usize) !*Pool {
        const p = try a.create(Pool);
        errdefer a.destroy(p);
        p.* = .{ .a = a, .rate = emulatedRate(), .chunk = chunkFromEnv() };
        if (n == 0) return p;
        if (scratch != 0) {
            p.scratch = try a.alloc([]u8, n);
            @memset(p.scratch, &.{});
        }
        errdefer p.freeScratch();
        for (p.scratch) |*s| s.* = try std.heap.page_allocator.alloc(u8, scratch & ~@as(usize, 1));
        p.threads = try a.alloc(std.Thread, n);
        var made: usize = 0;
        errdefer {
            p.shutdown(made);
            a.free(p.threads);
        }
        for (p.threads, 0..) |*t, i| {
            t.* = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, worker, .{ p, i });
            made += 1;
        }
        return p;
    }

    fn freeScratch(p: *Pool) void {
        for (p.scratch) |s| if (s.len != 0) std.heap.page_allocator.free(s);
        if (p.scratch.len != 0) p.a.free(p.scratch);
        p.scratch = &.{};
    }

    fn shutdown(p: *Pool, made: usize) void {
        _ = std.c.pthread_mutex_lock(&p.mu);
        p.stop = true;
        _ = std.c.pthread_mutex_unlock(&p.mu);
        _ = std.c.pthread_cond_broadcast(&p.work);
        for (p.threads[0..made]) |t| t.join();
    }

    pub fn destroy(p: *Pool) void {
        p.shutdown(p.threads.len);
        if (p.threads.len > 0) p.a.free(p.threads);
        p.freeScratch();
        p.a.destroy(p);
    }

    fn worker(p: *Pool, index: usize) void {
        raiseQos();
        _ = std.c.pthread_mutex_lock(&p.mu);
        while (true) {
            const q = if (p.queues[0].len > 0) &p.queues[0] else if (p.queues[1].len > 0) &p.queues[1] else {
                if (p.stop) break;
                _ = std.c.pthread_cond_wait(&p.work, &p.mu);
                continue;
            };
            const item = q.items[q.head];
            q.head = (q.head + 1) % capacity;
            q.len -= 1;
            var until: u64 = 0;
            if (p.rate > 0) {
                const start = @max(nowNs(), p.device_free_ns);
                p.device_free_ns = start + @as(u64, @intFromFloat(@as(f64, @floatFromInt(item.request.span.length)) / p.rate * 1e9));
                until = p.device_free_ns;
            }
            _ = std.c.pthread_mutex_unlock(&p.mu);
            const ok = if (item.q2) (if (readQ2(item.fd, item.request, if (p.scratch.len != 0) p.scratch[index] else &.{})) true else |_| false) else if (readAll(item.fd, item.request)) true else |_| false;
            if (until != 0) {
                const t = nowNs();
                if (t < until) {
                    const d = until - t;
                    var ts: std.c.timespec = .{ .sec = @intCast(d / std.time.ns_per_s), .nsec = @intCast(d % std.time.ns_per_s) };
                    _ = std.c.nanosleep(&ts, &ts);
                }
            }
            _ = std.c.pthread_mutex_lock(&p.mu);
            const b = item.batch;
            if (ok) b.bytes += item.request.span.length else b.failed = true;
            b.left -= 1;
            // also wakes a caller waiting for queue room
            _ = std.c.pthread_cond_broadcast(&p.done);
        }
        _ = std.c.pthread_mutex_unlock(&p.mu);
    }

    fn readAll(fd: c_int, request: fsr.reader.Request) !void {
        var at: usize = 0;
        const dst = request.destination;
        while (at < dst.len) {
            const n = std.c.pread(fd, dst.ptr + at, dst.len - at, @intCast(request.span.offset + at));
            if (n < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                return error.ReadFailed;
            }
            if (n == 0) return error.ShortRead;
            at += @intCast(n);
        }
    }

    /// A 2-bit read: the span's FP4 codes, through `scratch` a piece at a time (a scratch buffer of the read's
    /// own when `scratch` is empty), written to the destination at half their length.
    fn readQ2(fd: c_int, request: fsr.reader.Request, scratch: []u8) !void {
        const span = request.span;
        if (span.length != 2 * request.destination.len) return error.InvalidTensorSpan;
        const own: []u8 = if (scratch.len < 2) try std.heap.page_allocator.alloc(u8, span.length) else &.{};
        defer if (own.len != 0) std.heap.page_allocator.free(own);
        const buf = if (own.len != 0) own else scratch;
        var at: usize = 0;
        while (at < span.length) {
            const n = @min(buf.len & ~@as(usize, 1), span.length - at);
            try readAll(fd, .{ .span = .{ .file = span.file, .offset = span.offset + at, .length = n }, .destination = buf[0..n] });
            q2.transcode(request.destination[at / 2 ..][0 .. n / 2], buf[0..n]);
            at += n;
        }
    }

    /// The length of the piece that starts `offset` into the file with `left` bytes of its read to go: up to the
    /// next multiple of `chunk` in the file (0: the whole read is one piece).
    fn pieceLen(chunk: usize, offset: u64, left: usize) usize {
        if (chunk == 0) return left;
        const to_cut: usize = chunk - @as(usize, @intCast(offset % chunk));
        return @min(left, to_cut);
    }

    /// A 2-bit read's pieces: `chunk` FP4 bytes each from the read's start (0: the whole read), so each is even.
    fn q2Pieces(chunk: usize, request: fsr.reader.Request) usize {
        return if (chunk == 0) 1 else std.math.divCeil(usize, request.span.length, chunk) catch unreachable;
    }

    fn pieces(chunk: usize, request: fsr.reader.Request) usize {
        var n: usize = 0;
        var at: usize = 0;
        while (at < request.destination.len) : (n += 1) at += pieceLen(chunk, request.span.offset + at, request.destination.len - at);
        return n;
    }

    /// Every request read in full before return (`ahead` queues behind demand reads); the first failure is returned.
    pub fn readMany(p: *Pool, files: []const fsr.file.File, requests: []const fsr.reader.Request, stats: *fsr.reader.Stats, ahead: bool) !void {
        return p.readKinds(files, requests, null, stats, ahead);
    }

    /// The same, request i a 2-bit read (`Item.q2`) when `q2s[i]`; with TF_QWEN4_EXPERT_READ_CHUNK_KB such a read
    /// is cut every that many FP4 bytes from its start, so its pieces are read and converted on several threads.
    pub fn readKinds(p: *Pool, files: []const fsr.file.File, requests: []const fsr.reader.Request, q2s: ?[]const bool, stats: *fsr.reader.Stats, ahead: bool) !void {
        if (q2s) |k| if (k.len != requests.len) return error.InvalidTensorSpan;
        for (requests, 0..) |request, i| {
            const two = if (q2s) |k| k[i] else false;
            if (request.span.file >= files.len) return error.NoFile;
            if (request.span.length != (if (two) 2 * request.destination.len else request.destination.len) or request.span.offset > std.math.maxInt(i64)) return error.InvalidTensorSpan;
        }
        if (requests.len == 0) return;
        if (p.threads.len == 0) {
            for (requests, 0..) |request, i| {
                const fd = files[request.span.file].fd;
                if (q2s != null and q2s.?[i]) try readQ2(fd, request, &.{}) else try readAll(fd, request);
            }
        } else {
            var batch: Batch = .{ .left = 0 };
            for (requests, 0..) |request, i| batch.left += if (q2s != null and q2s.?[i]) q2Pieces(p.chunk, request) else pieces(p.chunk, request);
            const q = &p.queues[@intFromBool(ahead)];
            _ = std.c.pthread_mutex_lock(&p.mu);
            defer _ = std.c.pthread_mutex_unlock(&p.mu);
            for (requests, 0..) |request, i| {
                const fd = files[request.span.file].fd;
                if (q2s != null and q2s.?[i]) {
                    var at: usize = 0;
                    while (at < request.span.length) {
                        const len = if (p.chunk == 0) request.span.length else @min(p.chunk, request.span.length - at);
                        while (q.len == capacity) _ = std.c.pthread_cond_wait(&p.done, &p.mu);
                        q.items[(q.head + q.len) % capacity] = .{
                            .fd = fd,
                            .request = .{ .span = .{ .file = request.span.file, .offset = request.span.offset + at, .length = len }, .destination = request.destination[at / 2 ..][0 .. len / 2] },
                            .batch = &batch,
                            .q2 = true,
                        };
                        q.len += 1;
                        at += len;
                        _ = std.c.pthread_cond_signal(&p.work);
                    }
                    continue;
                }
                var at: usize = 0;
                while (at < request.destination.len) {
                    const len = pieceLen(p.chunk, request.span.offset + at, request.destination.len - at);
                    while (q.len == capacity) _ = std.c.pthread_cond_wait(&p.done, &p.mu);
                    q.items[(q.head + q.len) % capacity] = .{
                        .fd = fd,
                        .request = .{ .span = .{ .file = request.span.file, .offset = request.span.offset + at, .length = len }, .destination = request.destination[at..][0..len] },
                        .batch = &batch,
                    };
                    q.len += 1;
                    at += len;
                    _ = std.c.pthread_cond_signal(&p.work);
                }
            }
            while (batch.left > 0) _ = std.c.pthread_cond_wait(&p.done, &p.mu);
            if (batch.failed) return error.ReadFailed;
        }
        stats.calls += requests.len;
        // the bytes read from the file: a 2-bit read's FP4 codes, twice what it writes
        for (requests) |request| stats.bytes += request.span.length;
    }
};
