//! Persistent worker thread pool for Inkling 2 Mini CPU (blocks on pthread_cond when idle).
const std = @import("std");

pub const TaskFn = *const fn (ctx: *anyopaque, worker_id: usize, num_workers: usize) void;

pub const Pool = struct {
    gpa: std.mem.Allocator,
    num_workers: usize, // total workers including main thread (index 0)
    threads: []std.Thread,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work_cv: std.c.pthread_cond_t = .{},
    done_cv: std.c.pthread_cond_t = .{},
    epoch: u64 = 0,
    done_count: usize = 0,
    stop: bool = false,
    task_fn: ?TaskFn = null,
    task_ctx: *anyopaque = undefined,

    pub fn init(gpa: std.mem.Allocator, num_workers: usize) !*Pool {
        const nw = @max(1, @min(num_workers, 16));
        const p = try gpa.create(Pool);
        errdefer gpa.destroy(p);
        p.* = .{
            .gpa = gpa,
            .num_workers = nw,
            .threads = try gpa.alloc(std.Thread, nw - 1),
        };
        errdefer gpa.free(p.threads);
        var spawned: usize = 0;
        errdefer {
            _ = std.c.pthread_mutex_lock(&p.mu);
            p.stop = true;
            _ = std.c.pthread_cond_broadcast(&p.work_cv);
            _ = std.c.pthread_mutex_unlock(&p.mu);
            for (p.threads[0..spawned]) |t| t.join();
        }
        for (0..nw - 1) |i| {
            p.threads[i] = try std.Thread.spawn(.{}, workerLoop, .{ p, i + 1 });
            spawned += 1;
        }
        return p;
    }

    pub fn deinit(p: *Pool) void {
        _ = std.c.pthread_mutex_lock(&p.mu);
        p.stop = true;
        _ = std.c.pthread_cond_broadcast(&p.work_cv);
        _ = std.c.pthread_mutex_unlock(&p.mu);
        for (p.threads) |t| t.join();
        p.gpa.free(p.threads);
        p.gpa.destroy(p);
    }

    pub fn run(p: *Pool, ctx: *anyopaque, func: TaskFn) void {
        if (p.num_workers == 1) {
            func(ctx, 0, 1);
            return;
        }
        _ = std.c.pthread_mutex_lock(&p.mu);
        p.task_ctx = ctx;
        p.task_fn = func;
        p.done_count = 0;
        p.epoch += 1;
        _ = std.c.pthread_cond_broadcast(&p.work_cv);
        _ = std.c.pthread_mutex_unlock(&p.mu);

        // Main thread runs worker 0.
        func(ctx, 0, p.num_workers);

        const need = p.num_workers - 1;
        _ = std.c.pthread_mutex_lock(&p.mu);
        while (p.done_count < need) {
            _ = std.c.pthread_cond_wait(&p.done_cv, &p.mu);
        }
        _ = std.c.pthread_mutex_unlock(&p.mu);
    }

    fn workerLoop(p: *Pool, wid: usize) void {
        var seen: u64 = 0;
        _ = std.c.pthread_mutex_lock(&p.mu);
        while (true) {
            while (!p.stop and p.epoch == seen) {
                _ = std.c.pthread_cond_wait(&p.work_cv, &p.mu);
            }
            if (p.stop) break;
            seen = p.epoch;
            const func = p.task_fn.?;
            const ctx = p.task_ctx;
            _ = std.c.pthread_mutex_unlock(&p.mu);

            func(ctx, wid, p.num_workers);

            _ = std.c.pthread_mutex_lock(&p.mu);
            p.done_count += 1;
            if (p.done_count >= p.num_workers - 1) {
                _ = std.c.pthread_cond_broadcast(&p.done_cv);
            }
        }
        _ = std.c.pthread_mutex_unlock(&p.mu);
    }
};
