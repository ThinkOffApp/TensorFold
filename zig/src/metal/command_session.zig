//! One queue's compute/blit order and retained command buffers, with nonblocking retirement and sticky device faults.
const std = @import("std");
pub fn Session(comptime M: type) type {
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        queue: M.Queue,
        active: ?M.CommandBuffer = null,
        encoding: ?M.ComputeEncoder = null,
        pool: ?M.objc.Pool = null,
        pending: std.ArrayList(M.CommandBuffer) = .empty,
        failed: bool = false,
        /// GPU execution seconds of every retired command buffer (diagnostics).
        gpu_seconds: f64 = 0,
        /// Diagnostics: told of each commit (true) and, at its retirement, of each command buffer's GPU start and end
        /// and kernel start and end (seconds on the host clock; the kernel's are 0 on a Metal 4 queue).
        watch: ?*const fn (commit: bool, times: [4]f64) void = null,
        /// Diagnostics (a GPU time split by stage): `open` makes the compute encoder, given the one kept open, and
        /// may end that and begin a new pass; `drained` is told of each drain, with the two counts below.
        /// `side` asks for a concurrent pass (see `sideBySide`).
        stage: ?struct { open: *const fn (cb: M.CommandBuffer, was: ?M.ComputeEncoder, side: bool) M.ComputeEncoder, drained: *const fn (commits: u64, blits: u64) void } = null,
        /// The dispatches encoded while this is set share one concurrent pass.
        side: bool = false,
        /// Command buffers committed and blit passes encoded (diagnostics).
        commits: u64 = 0,
        blits: u64 = 0,
        pub fn init(a: std.mem.Allocator, queue: M.Queue) Self {
            return .{ .a = a, .queue = queue };
        }
        pub fn begin(s: *Self) !void {
            if (s.active != null) return error.MetalCommandActive;
            try s.poll();
            if (s.failed) return error.MetalDeviceFailed;
            s.pool = M.objc.Pool.push();
            s.active = s.queue.commandBuffer().retain();
        }
        fn endCompute(s: *Self) void {
            if (s.encoding) |e| {
                e.end();
                s.encoding = null;
            }
        }
        pub fn encoder(s: *Self) !M.ComputeEncoder {
            if (s.failed) return error.MetalDeviceFailed;
            const cb = s.active orelse return error.MetalCommandMissing;
            if (s.stage) |h| s.encoding = h.open(cb, s.encoding, s.side) else if (s.encoding == null) s.encoding = cb.compute(if (s.side) .concurrent else .serial);
            return s.encoding.?;
        }
        pub fn commandBufferForMps(s: *Self) !M.CommandBuffer {
            if (s.failed) return error.MetalDeviceFailed;
            const cb = s.active orelse return error.MetalCommandMissing;
            s.endCompute();
            return cb;
        }
        /// From `true` to `false` the dispatches encoded are independent: none reads what another of them writes, so
        /// the GPU may run them side by side. A pass ends at both calls: the group sees every earlier write, and
        /// what follows sees the group's.
        pub fn sideBySide(s: *Self, on: bool) void {
            if (s.side == on) return;
            s.endCompute();
            s.side = on;
            if (comptime @hasDecl(M.ComputeEncoder, "unordered")) M.ComputeEncoder.unordered = on;
        }
        /// Transfer the retained command buffer after list admission; failures remain owned.
        pub fn submit(s: *Self) !void {
            if (s.failed) return error.MetalDeviceFailed;
            const cb = s.active orelse return error.MetalCommandMissing;
            s.sideBySide(false);
            s.endCompute();
            try s.pending.ensureUnusedCapacity(s.a, 1);
            s.pending.appendAssumeCapacity(cb);
            cb.commit();
            s.commits += 1;
            if (s.watch) |w| w(true, @splat(0));
            s.active = null;
            s.pool.?.pop();
            s.pool = null;
        }
        pub fn discard(s: *Self) void {
            s.sideBySide(false);
            s.endCompute();
            if (s.active) |cb| cb.release();
            s.active = null;
            if (s.pool) |pool| pool.pop();
            s.pool = null;
        }
        pub fn copy(s: *Self, to: M.Buffer, to_offset: usize, from: M.Buffer, from_offset: usize, n: usize) !void {
            if (s.failed) return error.MetalDeviceFailed;
            if (n == 0) return;
            const own = s.active == null;
            if (own) try s.begin();
            errdefer if (own) s.discard();
            s.endCompute();
            s.blits += 1;
            const e = s.active.?.blit();
            e.copy(from, from_offset, to, to_offset, n);
            e.end();
            if (own) try s.submit();
        }
        pub fn zero(s: *Self, b: M.Buffer, offset: usize, n: usize) !void {
            if (s.failed) return error.MetalDeviceFailed;
            if (n == 0) return;
            const own = s.active == null;
            if (own) try s.begin();
            errdefer if (own) s.discard();
            s.endCompute();
            s.blits += 1;
            const e = s.active.?.blit();
            e.fill(b, offset, n, 0);
            e.end();
            if (own) try s.submit();
        }
        fn retire(s: *Self, wait: bool) !void {
            var bad = false;
            while (s.pending.items.len > 0) {
                const cb = s.pending.items[0];
                if (wait) try cb.waitWithin(@import("command.zig").wait_ms); // a GPU that never signals fails the drain by name
                const status = cb.status();
                if (status != .completed and status != .@"error") break;
                bad = bad or cb.failure() != null;
                s.gpu_seconds += cb.gpuSeconds();
                if (s.watch) |w| {
                    const plain = cb.m4 == null;
                    w(false, .{ cb.gpuStart(), cb.gpuEnd(), if (plain) M.objc.msg(f64, cb.id, "kernelStartTime", .{}) else 0, if (plain) M.objc.msg(f64, cb.id, "kernelEndTime", .{}) else 0 });
                }
                cb.release();
                _ = s.pending.orderedRemove(0);
            }
            s.failed = s.failed or bad;
            if (bad) return error.MetalDeviceFailed;
        }
        /// A failed completion poisons later submissions. Poll never waits.
        pub fn poll(s: *Self) !void {
            return s.retire(false);
        }
        pub fn drain(s: *Self) !void {
            if (s.active != null) return error.MetalCommandUnsubmitted;
            try s.retire(true);
            if (s.pending.items.len != 0) return error.MetalCommandIncomplete;
            if (s.stage) |h| h.drained(s.commits, s.blits);
        }
        /// A reported completed fault permits teardown on retry; failed completion retains every owner.
        pub fn deinit(s: *Self) !void {
            try s.drain();
            s.pending.deinit(s.a);
            s.* = undefined;
        }
    };
}
