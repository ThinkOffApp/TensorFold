//! TF_INKLING2_GPU_WARM (experiment, default off): keeps the GPU from dropping P-states while waiting at
//! the expert-cache gate or between tokens. Commits tiny compute fillers (default 1024 threads, ~2.5 us GPU)
//! one at a time on a second MTLCommandQueue. Touches no model buffers, so outputs are 100% bit-exact.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");

extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;

pub fn enabledFromEnv() bool {
    const raw = std.c.getenv("TF_INKLING2_GPU_WARM") orelse return false;
    return std.mem.eql(u8, std.mem.span(raw), "1");
}

fn gapNsFromEnv() u64 {
    const raw = std.c.getenv("TF_INKLING2_GPU_WARM_GAP_US") orelse return 1000 * std.time.ns_per_us;
    const us = std.fmt.parseInt(u64, std.mem.span(raw), 10) catch 1000;
    return @min(us, 50_000) * std.time.ns_per_us;
}

fn groupsFromEnv() usize {
    const raw = std.c.getenv("TF_INKLING2_GPU_WARM_THREADS") orelse return 1024 / threads;
    const n = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 1024;
    return @max(1, @min(n, 1 << 22) / threads);
}

const kernel =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void tf_ink2_warm(device uint* b [[buffer(0)]], uint3 gid [[thread_position_in_grid]]) {
    \\    uint v = b[gid.x];
    \\    for (uint i = 0; i < 16; i++) v = v * 1664525u + 1013904223u;
    \\    b[gid.x] = v;
    \\}
;

const threads: usize = 32;
const budget_ns: u64 = 250 * std.time.ns_per_ms;

pub const Why = enum { gate, idle };

const State = struct {
    queue: mtl.Queue,
    pipeline: mtl.Pipeline,
    scratch: mtl.Buffer,
    groups: usize,
    gap_ns: u64,
    thread: ?std.Thread = null,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cond: std.c.pthread_cond_t = .{},
    until: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) },
    quit: std.atomic.Value(bool) = .init(false),
    asked: [2]u64 = .{ 0, 0 },
    fills: u64 = 0,
    ns: u64 = 0,
    gpu: f64 = 0,

    fn wanted(s: *const State, now: u64) bool {
        return !s.quit.load(.acquire) and now < @max(s.until[0].load(.acquire), s.until[1].load(.acquire));
    }

    fn fillOnce(s: *State) f64 {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = s.queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(s.pipeline);
        e.setBuffer(s.scratch, 0, 0);
        e.dispatchGroups(mtl.Size.of(s.groups, 1, 1), mtl.Size.of(threads, 1, 1));
        e.end();
        mtl.objc.msg(void, cb.id, "commit", .{});
        mtl.objc.msg(void, cb.id, "waitUntilCompleted", .{});
        return mtl.objc.msg(f64, cb.id, "GPUEndTime", .{}) - mtl.objc.msg(f64, cb.id, "GPUStartTime", .{});
    }
};

var state: ?*State = null;

fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

fn run(s: *State) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = pthread_set_qos_class_self_np(0x21, 0);
    }
    _ = std.c.pthread_mutex_lock(&s.mu);
    while (!s.quit.load(.acquire)) {
        if (!s.wanted(nowNs())) {
            _ = std.c.pthread_cond_wait(&s.cond, &s.mu);
            continue;
        }
        _ = std.c.pthread_mutex_unlock(&s.mu);
        const t0 = nowNs();
        var t = t0;
        while (s.wanted(t)) : (t = nowNs()) {
            s.gpu += s.fillOnce();
            s.fills += 1;
            if (s.gap_ns > 0 and s.wanted(nowNs())) {
                var req: std.c.timespec = .{
                    .sec = @intCast(s.gap_ns / std.time.ns_per_s),
                    .nsec = @intCast(s.gap_ns % std.time.ns_per_s),
                };
                _ = std.c.nanosleep(&req, null);
            }
        }
        s.ns += t - t0;
        _ = std.c.pthread_mutex_lock(&s.mu);
    }
    _ = std.c.pthread_mutex_unlock(&s.mu);
}

pub fn open(device: mtl.Device) void {
    if (!enabledFromEnv() or state != null) return;
    const groups = groupsFromEnv();
    const lib = mtl.Library.fromSource(device, kernel, mtl.CompileOptions.mlx()) catch return;
    defer lib.deinit();
    const pipeline = mtl.Pipeline.init(device, lib, "tf_ink2_warm", false) catch return;
    const queue = device.queue() catch {
        pipeline.deinit();
        return;
    };
    const scratch = device.buffer(groups * threads * @sizeOf(u32), mtl.ResourceOptions.private) catch {
        queue.deinit();
        pipeline.deinit();
        return;
    };
    const s = std.heap.page_allocator.create(State) catch {
        scratch.deinit();
        queue.deinit();
        pipeline.deinit();
        return;
    };
    const gap_ns = gapNsFromEnv();
    s.* = .{ .queue = queue, .pipeline = pipeline, .scratch = scratch, .groups = groups, .gap_ns = gap_ns };
    s.thread = std.Thread.spawn(.{ .stack_size = 512 << 10 }, run, .{s}) catch {
        scratch.deinit();
        queue.deinit();
        pipeline.deinit();
        std.heap.page_allocator.destroy(s);
        return;
    };
    state = s;
    std.log.info("inkling2 gpu_warm: enabled (filler_threads={d}, gap_us={d})", .{ groups * threads, gap_ns / std.time.ns_per_us });
}

pub fn begin(why: Why) void {
    const s = state orelse return;
    s.asked[@intFromEnum(why)] += 1;
    s.until[@intFromEnum(why)].store(nowNs() + budget_ns, .release);
    _ = std.c.pthread_mutex_lock(&s.mu);
    _ = std.c.pthread_mutex_unlock(&s.mu);
    _ = std.c.pthread_cond_signal(&s.cond);
}

pub fn end(why: Why) void {
    const s = state orelse return;
    s.until[@intFromEnum(why)].store(0, .release);
}

pub fn close() void {
    const s = state orelse return;
    state = null;
    s.quit.store(true, .release);
    _ = std.c.pthread_mutex_lock(&s.mu);
    _ = std.c.pthread_mutex_unlock(&s.mu);
    _ = std.c.pthread_cond_signal(&s.cond);
    if (s.thread) |t| t.join();
    const n: f64 = @floatFromInt(@max(s.fills, 1));
    std.log.info("TFI2 gpu_warm: fillers={d} gate_waits={d} idle_gaps={d} filler_wall_ms={d:.1} filler_gpu_ms={d:.1} gpu_us_per_filler={d:.1}", .{
        s.fills,
        s.asked[0],
        s.asked[1],
        @as(f64, @floatFromInt(s.ns)) / 1e6,
        s.gpu * 1e3,
        s.gpu * 1e6 / n,
    });
    s.scratch.deinit();
    s.queue.deinit();
    s.pipeline.deinit();
}
