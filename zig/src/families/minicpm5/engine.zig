//! Full 28-layer MiniCPM5-15B-A2.5B Metal engine (BF16 dense + RadixArk NVFP4 routed experts).
const std = @import("std");
const mc = @import("metal_kernels.zig");
const qmoe = @import("../qwen4/metal_moe.zig");

pub const Config = struct {
    hidden: u32 = 2048,
    layers: u32 = 28,
    nq: u32 = 32,
    nkv: u32 = 2,
    hd: u32 = 128,
    intermediate: u32 = 8192,
    moe_intermediate: u32 = 512,
    experts: u32 = 160,
    topk: u32 = 16,
    first_k_dense: u32 = 1,
    routed_scaling: f32 = 3.66,
    eps: f32 = 1e-6,
    rope_theta: f64 = 5_000_000.0,
    vocab: u32 = 130560,

    pub fn pw(self: Config) u32 {
        return self.nq * 2 * self.hd + 2 * self.nkv * self.hd;
    }

    pub fn parseJson(a: std.mem.Allocator, bytes: []const u8) !Config {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        var c: Config = .{};
        if (obj.get("hidden_size")) |v| c.hidden = @intCast(v.integer);
        if (obj.get("num_hidden_layers")) |v| c.layers = @intCast(v.integer);
        if (obj.get("num_attention_heads")) |v| c.nq = @intCast(v.integer);
        if (obj.get("num_key_value_heads")) |v| c.nkv = @intCast(v.integer);
        if (obj.get("head_dim")) |v| c.hd = @intCast(v.integer);
        if (obj.get("intermediate_size")) |v| c.intermediate = @intCast(v.integer);
        if (obj.get("moe_intermediate_size")) |v| c.moe_intermediate = @intCast(v.integer);
        if (obj.get("n_routed_experts")) |v| c.experts = @intCast(v.integer);
        if (obj.get("num_experts_per_tok")) |v| c.topk = @intCast(v.integer);
        if (obj.get("first_k_dense_replace")) |v| c.first_k_dense = @intCast(v.integer);
        if (obj.get("routed_scaling_factor")) |v| c.routed_scaling = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => c.routed_scaling,
        };
        if (obj.get("rms_norm_eps")) |v| c.eps = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => c.eps,
        };
        if (obj.get("rope_theta")) |v| c.rope_theta = switch (v) {
            .float => v.float,
            .integer => @floatFromInt(v.integer),
            else => c.rope_theta,
        };
        if (obj.get("vocab_size")) |v| c.vocab = @intCast(v.integer);
        return c;
    }
};

const TensorLoc = struct {
    file_idx: usize,
    offset: u64,
    len: usize,
    dtype_bf16: bool,
};

const ExpertFileLoc = struct {
    gw: TensorLoc,
    gs_blk: TensorLoc,
    uw: TensorLoc,
    us_blk: TensorLoc,
    dw: TensorLoc,
    ds_blk: TensorLoc,
    gs2_val: f32,
    us2_val: f32,
    ds2_val: f32,
};

extern "c" fn preadv(fd: std.c.fd_t, iov: [*]const std.posix.iovec, iovcnt: c_int, offset: i64) isize;

fn preadvExact2(fd: std.c.fd_t, dst0: []u8, dst1: []u8, offset: u64) !void {
    const total = dst0.len + dst1.len;
    var done: usize = 0;
    while (done < total) {
        var iov: [2]std.posix.iovec = undefined;
        var cnt: c_int = 0;
        if (done < dst0.len) {
            iov[0] = .{ .base = dst0.ptr + done, .len = dst0.len - done };
            iov[1] = .{ .base = dst1.ptr, .len = dst1.len };
            cnt = 2;
        } else {
            const d1 = done - dst0.len;
            iov[0] = .{ .base = dst1.ptr + d1, .len = dst1.len - d1 };
            cnt = 1;
        }
        const rc = preadv(fd, &iov, cnt, @intCast(offset + done));
        if (rc <= 0) return error.UnexpectedEof;
        done += @intCast(rc);
    }
}

const SafetensorsDir = struct {
    a: std.mem.Allocator,
    fds: []std.c.fd_t,
    map: std.StringHashMap(TensorLoc),

    fn dupeZ(a: std.mem.Allocator, s: []const u8) ![:0]u8 {
        const out = try a.allocSentinel(u8, s.len, 0);
        @memcpy(out[0..s.len], s);
        return out;
    }

    fn readAllFile(a: std.mem.Allocator, path: []const u8) ![]u8 {
        const zpath = try dupeZ(a, path);
        defer a.free(zpath);
        const fd = std.c.open(zpath, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        defer _ = std.c.close(fd);
        var st_buf: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_buf) != 0) return error.StatFailed;
        const size: usize = @intCast(st_buf.size);
        const buf = try a.alloc(u8, size);
        errdefer a.free(buf);
        try preadExact(fd, buf, 0);
        return buf;
    }

    fn preadExact(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
        var done: usize = 0;
        while (done < dst.len) {
            const rc = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(offset + done));
            if (rc <= 0) return error.UnexpectedEof;
            done += @intCast(rc);
        }
    }

    fn open(a: std.mem.Allocator, dir_path: []const u8) !SafetensorsDir {
        var file_names: std.ArrayList([]u8) = .empty;
        defer {
            for (file_names.items) |n| a.free(n);
            file_names.deinit(a);
        }

        const idx_path = try std.fs.path.join(a, &.{ dir_path, "model.safetensors.index.json" });
        defer a.free(idx_path);
        if (readAllFile(a, idx_path)) |idx_bytes| {
            defer a.free(idx_bytes);
            var parsed = try std.json.parseFromSlice(std.json.Value, a, idx_bytes, .{});
            defer parsed.deinit();
            const wm = parsed.value.object.get("weight_map").?.object;
            var seen = std.StringHashMap(void).init(a);
            defer seen.deinit();
            var it = wm.iterator();
            while (it.next()) |entry| {
                const fname = entry.value_ptr.string;
                if (!seen.contains(fname)) {
                    try seen.put(fname, {});
                    try file_names.append(a, try a.dupe(u8, fname));
                }
            }
        } else |_| {
            try file_names.append(a, try a.dupe(u8, "model.safetensors"));
        }

        var fds = try a.alloc(std.c.fd_t, file_names.items.len);
        var opened: usize = 0;
        errdefer {
            for (fds[0..opened]) |fd| _ = std.c.close(fd);
            a.free(fds);
        }

        var map = std.StringHashMap(TensorLoc).init(a);
        errdefer {
            var kit = map.keyIterator();
            while (kit.next()) |k| a.free(k.*);
            map.deinit();
        }

        for (file_names.items, 0..) |fname, fi| {
            const full = try std.fs.path.join(a, &.{ dir_path, fname });
            defer a.free(full);
            const zfull = try dupeZ(a, full);
            defer a.free(zfull);
            const fd = std.c.open(zfull, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.FileNotFound;
            fds[fi] = fd;
            opened += 1;

            var hdr_len_bytes: [8]u8 = undefined;
            try preadExact(fd, &hdr_len_bytes, 0);
            const hdr_len = std.mem.readInt(u64, &hdr_len_bytes, .little);
            const hdr = try a.alloc(u8, @intCast(hdr_len));
            defer a.free(hdr);
            try preadExact(fd, hdr, 8);

            const data_start: u64 = 8 + hdr_len;
            var parsed = try std.json.parseFromSlice(std.json.Value, a, hdr, .{});
            defer parsed.deinit();
            var it = parsed.value.object.iterator();
            while (it.next()) |entry| {
                if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
                const to = entry.value_ptr.object;
                const offs = to.get("data_offsets").?.array.items;
                const s0: u64 = @intCast(offs[0].integer);
                const s1: u64 = @intCast(offs[1].integer);
                const dtype = to.get("dtype").?.string;
                try map.put(try a.dupe(u8, entry.key_ptr.*), .{
                    .file_idx = fi,
                    .offset = data_start + s0,
                    .len = @intCast(s1 - s0),
                    .dtype_bf16 = std.mem.eql(u8, dtype, "BF16"),
                });
            }
        }

        return .{ .a = a, .fds = fds, .map = map };
    }

    fn deinit(self: *SafetensorsDir) void {
        var kit = self.map.keyIterator();
        while (kit.next()) |k| self.a.free(k.*);
        self.map.deinit();
        for (self.fds) |fd| _ = std.c.close(fd);
        self.a.free(self.fds);
    }

    fn preadLoc(self: *const SafetensorsDir, loc: TensorLoc, dst: []u8) !void {
        if (loc.len != dst.len) return error.TensorSizeMismatch;
        try preadExact(self.fds[loc.file_idx], dst, loc.offset);
    }

    fn setNoCache(self: *const SafetensorsDir) void {
        const F_NOCACHE: c_int = 48;
        for (self.fds) |fd| {
            _ = std.c.fcntl(fd, F_NOCACHE, @as(c_int, 1));
        }
    }

    fn readInto(self: *const SafetensorsDir, name: []const u8, dst: []u8) !void {
        const loc = self.map.get(name) orelse {
            std.debug.print("missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        if (loc.len != dst.len) {
            std.debug.print("size mismatch for {s}: file={d} want={d}\n", .{ name, loc.len, dst.len });
            return error.TensorSizeMismatch;
        }
        try preadExact(self.fds[loc.file_idx], dst, loc.offset);
    }

    fn readF32Vec(self: *const SafetensorsDir, name: []const u8, dst: []f32) !void {
        const loc = self.map.get(name) orelse {
            std.debug.print("missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        if (loc.dtype_bf16) {
            const tmp = try self.a.alloc(u16, dst.len);
            defer self.a.free(tmp);
            try self.readInto(name, std.mem.sliceAsBytes(tmp));
            for (tmp, 0..) |b, i| dst[i] = @bitCast(@as(u32, b) << 16);
        } else {
            try self.readInto(name, std.mem.sliceAsBytes(dst));
        }
    }
};

pub fn Engine(comptime mtl: type) type {
    return struct {
        const Self = @This();

        const Nvfp4Stack = struct {
            w: mtl.Buffer,
            s: mtl.Buffer,
            gs: mtl.Buffer,
            w_stride: u64,
            s_stride: u64,

            fn deinit(self: Nvfp4Stack) void {
                self.gs.deinit();
                self.s.deinit();
                self.w.deinit();
            }
        };

        const IoJob = struct {
            fd: std.c.fd_t,
            offset: u64,
            dst0: [*]u8,
            len0: usize,
            dst1: ?[*]u8 = null,
            len1: usize = 0,

            fn exec(self: IoJob) !void {
                if (self.dst1) |p1| {
                    try preadvExact2(self.fd, self.dst0[0..self.len0], p1[0..self.len1], self.offset);
                } else {
                    try SafetensorsDir.preadExact(self.fd, self.dst0[0..self.len0], self.offset);
                }
            }
        };

        /// Persistent 7-worker (+ main thread = 8 concurrent NVMe readers) pool for zero-spawn-overhead parallel preadv.
        const IoPool = struct {
            const num_workers = 7;
            const max_jobs = 256 * 6;

            mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
            cv_work: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
            cv_done: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
            threads: [num_workers]?std.Thread = @splat(null),
            live_workers: usize = 0,
            stop: bool = false,
            epoch: u64 = 0,
            active_workers: usize = 0,
            job_count: usize = 0,
            next_job: std.atomic.Value(usize) = .init(0),
            failed: std.atomic.Value(bool) = .init(false),
            jobs: [max_jobs]IoJob = undefined,

            fn create(a: std.mem.Allocator) !*IoPool {
                const p = try a.create(IoPool);
                p.* = .{};
                for (0..num_workers) |i| {
                    if (std.Thread.spawn(.{}, workerMain, .{p})) |t| {
                        p.threads[i] = t;
                        p.live_workers += 1;
                    } else |_| {}
                }
                return p;
            }

            fn destroy(p: *IoPool, a: std.mem.Allocator) void {
                _ = std.c.pthread_mutex_lock(&p.mu);
                p.stop = true;
                _ = std.c.pthread_cond_broadcast(&p.cv_work);
                _ = std.c.pthread_mutex_unlock(&p.mu);
                for (p.threads) |maybe_t| {
                    if (maybe_t) |t| t.join();
                }
                _ = std.c.pthread_cond_destroy(&p.cv_done);
                _ = std.c.pthread_cond_destroy(&p.cv_work);
                _ = std.c.pthread_mutex_destroy(&p.mu);
                a.destroy(p);
            }

            fn drainJobs(p: *IoPool) void {
                const n = p.job_count;
                while (true) {
                    const idx = p.next_job.fetchAdd(1, .monotonic);
                    if (idx >= n) break;
                    if (p.failed.load(.monotonic)) break;
                    p.jobs[idx].exec() catch {
                        p.failed.store(true, .monotonic);
                        return;
                    };
                }
            }

            fn workerMain(p: *IoPool) void {
                var seen_epoch: u64 = 0;
                while (true) {
                    _ = std.c.pthread_mutex_lock(&p.mu);
                    while (!p.stop and p.epoch == seen_epoch) {
                        _ = std.c.pthread_cond_wait(&p.cv_work, &p.mu);
                    }
                    if (p.stop) {
                        _ = std.c.pthread_mutex_unlock(&p.mu);
                        return;
                    }
                    seen_epoch = p.epoch;
                    _ = std.c.pthread_mutex_unlock(&p.mu);

                    p.drainJobs();

                    _ = std.c.pthread_mutex_lock(&p.mu);
                    p.active_workers -= 1;
                    if (p.active_workers == 0) {
                        _ = std.c.pthread_cond_signal(&p.cv_done);
                    }
                    _ = std.c.pthread_mutex_unlock(&p.mu);
                }
            }

            fn runBatch(p: *IoPool, count: usize) !void {
                if (count == 0) return;
                p.job_count = count;
                p.next_job.store(0, .monotonic);
                p.failed.store(false, .monotonic);
                if (count == 1 or p.live_workers == 0) {
                    p.drainJobs();
                    if (p.failed.load(.monotonic)) return error.UnexpectedEof;
                    return;
                }
                _ = std.c.pthread_mutex_lock(&p.mu);
                p.active_workers = p.live_workers;
                p.epoch += 1;
                _ = std.c.pthread_cond_broadcast(&p.cv_work);
                _ = std.c.pthread_mutex_unlock(&p.mu);

                p.drainJobs();

                _ = std.c.pthread_mutex_lock(&p.mu);
                while (p.active_workers > 0) {
                    _ = std.c.pthread_cond_wait(&p.cv_done, &p.mu);
                }
                _ = std.c.pthread_mutex_unlock(&p.mu);
                if (p.failed.load(.monotonic)) return error.UnexpectedEof;
            }
        };

        const ExpertCache = struct {
            a: std.mem.Allocator,
            st: SafetensorsDir,
            io_pool: *IoPool,
            pool_slots: u32,
            experts_per_layer: u32,
            layers: u32,
            gw_stride: usize,
            gs_stride: usize,
            dw_stride: usize,
            ds_stride: usize,
            pool_gate: Nvfp4Stack,
            pool_up: Nvfp4Stack,
            pool_down: Nvfp4Stack,
            slot_maps: []mtl.Buffer,
            locs: []ExpertFileLoc,
            owner_layer: []u32,
            owner_exp: []u32,
            last_tick: []u64,
            use_count: []u32,
            pin_mark: []u64,
            tick: u64 = 0,
            pin_epoch: u64 = 0,
            hits: u64 = 0,
            misses: u64 = 0,

            fn init(a: std.mem.Allocator, device: mtl.Device, st: SafetensorsDir, cfg: Config, cache_mb: usize, opts: usize) !ExpertCache {
                const gw_stride: usize = @as(usize, cfg.moe_intermediate) * (cfg.hidden / 2);
                const gs_stride: usize = @as(usize, cfg.moe_intermediate) * (cfg.hidden / 16);
                const dw_stride: usize = @as(usize, cfg.hidden) * (cfg.moe_intermediate / 2);
                const ds_stride: usize = @as(usize, cfg.hidden) * (cfg.moe_intermediate / 16);
                const per_exp = 2 * (gw_stride + gs_stride + 4) + (dw_stride + ds_stride + 4);
                const total_exp: usize = @as(usize, cfg.layers - cfg.first_k_dense) * cfg.experts;
                const want_slots = @max(@as(usize, cfg.experts), (cache_mb * 1024 * 1024) / per_exp);
                const pool_slots: u32 = @intCast(@min(want_slots, total_exp));

                const pool_gate: Nvfp4Stack = .{
                    .w = try device.buffer(@as(usize, pool_slots) * gw_stride, opts),
                    .s = try device.buffer(@as(usize, pool_slots) * gs_stride, opts),
                    .gs = try device.buffer(@as(usize, pool_slots) * @sizeOf(f32), opts),
                    .w_stride = @intCast(gw_stride),
                    .s_stride = @intCast(gs_stride),
                };
                errdefer pool_gate.deinit();
                const pool_up: Nvfp4Stack = .{
                    .w = try device.buffer(@as(usize, pool_slots) * gw_stride, opts),
                    .s = try device.buffer(@as(usize, pool_slots) * gs_stride, opts),
                    .gs = try device.buffer(@as(usize, pool_slots) * @sizeOf(f32), opts),
                    .w_stride = @intCast(gw_stride),
                    .s_stride = @intCast(gs_stride),
                };
                errdefer pool_up.deinit();
                const pool_down: Nvfp4Stack = .{
                    .w = try device.buffer(@as(usize, pool_slots) * dw_stride, opts),
                    .s = try device.buffer(@as(usize, pool_slots) * ds_stride, opts),
                    .gs = try device.buffer(@as(usize, pool_slots) * @sizeOf(f32), opts),
                    .w_stride = @intCast(dw_stride),
                    .s_stride = @intCast(ds_stride),
                };
                errdefer pool_down.deinit();

                const slot_maps = try a.alloc(mtl.Buffer, cfg.layers);
                for (0..cfg.layers) |li| {
                    slot_maps[li] = try device.buffer(@as(usize, cfg.experts) * @sizeOf(u32), opts);
                    @memset(slot_maps[li].slice(u32, cfg.experts), qmoe.unmapped_slot);
                }

                const locs = try a.alloc(ExpertFileLoc, @as(usize, cfg.layers) * cfg.experts);
                var nb: [256]u8 = undefined;
                for (cfg.first_k_dense..cfg.layers) |li| {
                    for (0..cfg.experts) |e| {
                        const idx = li * cfg.experts + e;
                        const gs2_loc = st.map.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight_scale_2", .{ li, e })) orelse return error.MissingTensor;
                        const us2_loc = st.map.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.up_proj.weight_scale_2", .{ li, e })) orelse return error.MissingTensor;
                        const ds2_loc = st.map.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.down_proj.weight_scale_2", .{ li, e })) orelse return error.MissingTensor;
                        var gs2_v: f32 = 1.0;
                        var us2_v: f32 = 1.0;
                        var ds2_v: f32 = 1.0;
                        try st.preadLoc(gs2_loc, std.mem.asBytes(&gs2_v));
                        try st.preadLoc(us2_loc, std.mem.asBytes(&us2_v));
                        try st.preadLoc(ds2_loc, std.mem.asBytes(&ds2_v));
                        locs[idx] = .{
                            .gw = st.map.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ li, e })) orelse return error.MissingTensor,
                            .gs_blk = st.map.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight_scale", .{ li, e })) orelse return error.MissingTensor,
                            .uw = st.map.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.up_proj.weight", .{ li, e })) orelse return error.MissingTensor,
                            .us_blk = st.map.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.up_proj.weight_scale", .{ li, e })) orelse return error.MissingTensor,
                            .dw = st.map.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.down_proj.weight", .{ li, e })) orelse return error.MissingTensor,
                            .ds_blk = st.map.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.down_proj.weight_scale", .{ li, e })) orelse return error.MissingTensor,
                            .gs2_val = gs2_v,
                            .us2_val = us2_v,
                            .ds2_val = ds2_v,
                        };
                    }
                }

                const io_pool = try IoPool.create(a);
                errdefer io_pool.destroy(a);

                const owner_layer = try a.alloc(u32, pool_slots);
                const owner_exp = try a.alloc(u32, pool_slots);
                const last_tick = try a.alloc(u64, pool_slots);
                const use_count = try a.alloc(u32, pool_slots);
                const pin_mark = try a.alloc(u64, pool_slots);
                @memset(owner_layer, qmoe.unmapped_slot);
                @memset(owner_exp, 0);
                @memset(last_tick, 0);
                @memset(use_count, 0);
                @memset(pin_mark, 0);

                return .{
                    .a = a,
                    .st = st,
                    .io_pool = io_pool,
                    .pool_slots = pool_slots,
                    .experts_per_layer = cfg.experts,
                    .layers = cfg.layers,
                    .gw_stride = gw_stride,
                    .gs_stride = gs_stride,
                    .dw_stride = dw_stride,
                    .ds_stride = ds_stride,
                    .pool_gate = pool_gate,
                    .pool_up = pool_up,
                    .pool_down = pool_down,
                    .slot_maps = slot_maps,
                    .locs = locs,
                    .owner_layer = owner_layer,
                    .owner_exp = owner_exp,
                    .last_tick = last_tick,
                    .use_count = use_count,
                    .pin_mark = pin_mark,
                };
            }

            fn deinit(self: *ExpertCache) void {
                self.io_pool.destroy(self.a);
                self.a.free(self.pin_mark);
                self.a.free(self.use_count);
                self.a.free(self.last_tick);
                self.a.free(self.owner_exp);
                self.a.free(self.owner_layer);
                self.a.free(self.locs);
                for (self.slot_maps) |b| b.deinit();
                self.a.free(self.slot_maps);
                self.pool_down.deinit();
                self.pool_up.deinit();
                self.pool_gate.deinit();
                self.st.deinit();
            }

            fn ensureLayerExperts(self: *ExpertCache, li: usize, picks: []const u32) !void {
                self.pin_epoch += 1;
                const epoch = self.pin_epoch;
                const smap = self.slot_maps[li].slice(u32, self.experts_per_layer);

                var miss_list: [256]u32 = undefined;
                var miss_n: usize = 0;
                var seen: [256]bool = @splat(false);
                for (picks) |e| {
                    if (seen[e]) continue;
                    seen[e] = true;
                    const slot = smap[e];
                    if (slot != qmoe.unmapped_slot) {
                        self.hits += 1;
                        self.tick += 1;
                        self.last_tick[slot] = self.tick;
                        self.use_count[slot] +|= 1;
                        self.pin_mark[slot] = epoch;
                    } else {
                        self.misses += 1;
                        miss_list[miss_n] = e;
                        miss_n += 1;
                    }
                }
                if (miss_n == 0) return;

                const gw_all = self.pool_gate.w.slice(u8, @as(usize, self.pool_slots) * self.gw_stride);
                const gs_all = self.pool_gate.s.slice(u8, @as(usize, self.pool_slots) * self.gs_stride);
                const ggs_all = self.pool_gate.gs.slice(f32, self.pool_slots);
                const uw_all = self.pool_up.w.slice(u8, @as(usize, self.pool_slots) * self.gw_stride);
                const us_all = self.pool_up.s.slice(u8, @as(usize, self.pool_slots) * self.gs_stride);
                const ugs_all = self.pool_up.gs.slice(f32, self.pool_slots);
                const dw_all = self.pool_down.w.slice(u8, @as(usize, self.pool_slots) * self.dw_stride);
                const ds_all = self.pool_down.s.slice(u8, @as(usize, self.pool_slots) * self.ds_stride);
                const dgs_all = self.pool_down.gs.slice(f32, self.pool_slots);

                // Phase 1: assign LRU victim slots on the main thread (fast, metadata-only).
                var miss_slots: [256]u32 = undefined;
                for (miss_list[0..miss_n], 0..) |e, mi| {
                    var victim: u32 = 0;
                    var best_tick: u64 = std.math.maxInt(u64);
                    for (0..self.pool_slots) |s_idx| {
                        if (self.owner_layer[s_idx] == qmoe.unmapped_slot) {
                            victim = @intCast(s_idx);
                            break;
                        }
                        if (self.pin_mark[s_idx] == epoch) continue;
                        if (self.last_tick[s_idx] < best_tick) {
                            best_tick = self.last_tick[s_idx];
                            victim = @intCast(s_idx);
                        }
                    }

                    const old_l = self.owner_layer[victim];
                    if (old_l != qmoe.unmapped_slot) {
                        const old_map = self.slot_maps[old_l].slice(u32, self.experts_per_layer);
                        old_map[self.owner_exp[victim]] = qmoe.unmapped_slot;
                    }

                    const sv: usize = victim;
                    self.owner_layer[sv] = @intCast(li);
                    self.owner_exp[sv] = e;
                    self.tick += 1;
                    self.last_tick[sv] = self.tick;
                    self.use_count[sv] = 1;
                    self.pin_mark[sv] = epoch;
                    smap[e] = victim;
                    miss_slots[mi] = victim;
                }

                // Phase 2: enqueue coalesced zero-copy preadv spans into the persistent 8-reader NVMe pool.
                // Global scales (gs2/us2/ds2) are already preloaded in RAM (52 KB total -> 0 syscalls).
                // Contiguous gate+up weights and gate+up scales coalesce into 1 zero-copy preadv each (9 -> 4 syscalls/expert).
                var n_jobs: usize = 0;
                const jobs = &self.io_pool.jobs;
                for (miss_list[0..miss_n], miss_slots[0..miss_n]) |e, victim| {
                    const sv: usize = victim;
                    const loc = self.locs[li * self.experts_per_layer + e];
                    ggs_all[sv] = loc.gs2_val;
                    ugs_all[sv] = loc.us2_val;
                    dgs_all[sv] = loc.ds2_val;

                    const gw_ptr = gw_all.ptr + sv * self.gw_stride;
                    const uw_ptr = uw_all.ptr + sv * self.gw_stride;
                    if (loc.gw.file_idx == loc.uw.file_idx and loc.gw.offset + loc.gw.len == loc.uw.offset) {
                        jobs[n_jobs] = .{ .fd = self.st.fds[loc.gw.file_idx], .offset = loc.gw.offset, .dst0 = gw_ptr, .len0 = self.gw_stride, .dst1 = uw_ptr, .len1 = self.gw_stride };
                        n_jobs += 1;
                    } else {
                        jobs[n_jobs] = .{ .fd = self.st.fds[loc.gw.file_idx], .offset = loc.gw.offset, .dst0 = gw_ptr, .len0 = self.gw_stride };
                        jobs[n_jobs + 1] = .{ .fd = self.st.fds[loc.uw.file_idx], .offset = loc.uw.offset, .dst0 = uw_ptr, .len0 = self.gw_stride };
                        n_jobs += 2;
                    }

                    const gs_ptr = gs_all.ptr + sv * self.gs_stride;
                    const us_ptr = us_all.ptr + sv * self.gs_stride;
                    if (loc.gs_blk.file_idx == loc.us_blk.file_idx and loc.gs_blk.offset + loc.gs_blk.len == loc.us_blk.offset) {
                        jobs[n_jobs] = .{ .fd = self.st.fds[loc.gs_blk.file_idx], .offset = loc.gs_blk.offset, .dst0 = gs_ptr, .len0 = self.gs_stride, .dst1 = us_ptr, .len1 = self.gs_stride };
                        n_jobs += 1;
                    } else {
                        jobs[n_jobs] = .{ .fd = self.st.fds[loc.gs_blk.file_idx], .offset = loc.gs_blk.offset, .dst0 = gs_ptr, .len0 = self.gs_stride };
                        jobs[n_jobs + 1] = .{ .fd = self.st.fds[loc.us_blk.file_idx], .offset = loc.us_blk.offset, .dst0 = us_ptr, .len0 = self.gs_stride };
                        n_jobs += 2;
                    }

                    jobs[n_jobs] = .{ .fd = self.st.fds[loc.dw.file_idx], .offset = loc.dw.offset, .dst0 = dw_all.ptr + sv * self.dw_stride, .len0 = self.dw_stride };
                    jobs[n_jobs + 1] = .{ .fd = self.st.fds[loc.ds_blk.file_idx], .offset = loc.ds_blk.offset, .dst0 = ds_all.ptr + sv * self.ds_stride, .len0 = self.ds_stride };
                    n_jobs += 2;
                }
                try self.io_pool.runBatch(n_jobs);
            }
        };

        const LayerWeights = struct {
            in_norm: mtl.Buffer,
            post_norm: mtl.Buffer,
            qkv_w: mtl.Buffer, // packed [PW, hidden] BF16
            o_w: mtl.Buffer, // [hidden, nq*hd] BF16
            // Dense MLP (layer 0)
            dense_gate: ?mtl.Buffer = null,
            dense_up: ?mtl.Buffer = null,
            dense_down: ?mtl.Buffer = null,
            // MoE (layers 1..27)
            router_w: ?mtl.Buffer = null, // [experts, hidden] BF16
            router_bias: ?mtl.Buffer = null, // [experts] F32
            shared_gate: ?mtl.Buffer = null, // [moe_inter, hidden] BF16
            shared_up: ?mtl.Buffer = null, // [moe_inter, hidden] BF16
            shared_down: ?mtl.Buffer = null, // [hidden, moe_inter] BF16
            exp_gate: ?Nvfp4Stack = null,
            exp_up: ?Nvfp4Stack = null,
            exp_down: ?Nvfp4Stack = null,

            fn deinit(self: LayerWeights) void {
                if (self.exp_down) |x| x.deinit();
                if (self.exp_up) |x| x.deinit();
                if (self.exp_gate) |x| x.deinit();
                if (self.shared_down) |x| x.deinit();
                if (self.shared_up) |x| x.deinit();
                if (self.shared_gate) |x| x.deinit();
                if (self.router_bias) |x| x.deinit();
                if (self.router_w) |x| x.deinit();
                if (self.dense_down) |x| x.deinit();
                if (self.dense_up) |x| x.deinit();
                if (self.dense_gate) |x| x.deinit();
                self.o_w.deinit();
                self.qkv_w.deinit();
                self.post_norm.deinit();
                self.in_norm.deinit();
            }
        };

        a: std.mem.Allocator,
        cfg: Config,
        max_ctx: u32,
        max_rows: u32,
        device: mtl.Device,
        queue: mtl.Queue,
        kernels: mc.Kernels(mtl),
        moe: qmoe.Kernels(mtl),

        // Weights
        embed_w: mtl.Buffer,
        final_norm_w: mtl.Buffer,
        lm_head_w: mtl.Buffer,
        dense_q8: bool,
        layers: []LayerWeights,
        expert_cache: ?ExpertCache = null,

        // KV caches per layer: [max_ctx * nkv * hd] BF16
        k_caches: []mtl.Buffer,
        v_caches: []mtl.Buffer,
        inv_freq: mtl.Buffer,

        // Scratch buffers
        tok_buf: mtl.Buffer,
        x_buf: mtl.Buffer,
        norm_buf: mtl.Buffer,
        qkv_buf: mtl.Buffer,
        q_buf: mtl.Buffer,
        attn_out_buf: mtl.Buffer,
        part_out_buf: mtl.Buffer,
        part_ml_buf: mtl.Buffer,
        dense_gate_buf: mtl.Buffer,
        dense_up_buf: mtl.Buffer,
        router_logits_buf: mtl.Buffer,
        pick_buf: mtl.Buffer,
        weight_buf: mtl.Buffer,
        dummy_map_buf: mtl.Buffer,
        moe_tiles_buf: mtl.Buffer,
        max_moe_tiles: usize,
        cached_ids: std.ArrayList(u32) = .empty,
        exp_gate_buf: mtl.Buffer,
        exp_up_buf: mtl.Buffer,
        exp_down_buf: mtl.Buffer,
        shared_out_buf: mtl.Buffer,
        logits_buf: mtl.Buffer,

        pub fn load(a: std.mem.Allocator, dir_path: []const u8, max_ctx: u32, max_rows: u32) !Self {
            const cache_mb: usize = if (std.c.getenv("TF_MINICPM5_CACHE_MB")) |raw|
                std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0
            else
                0;
            return loadWithCache(a, dir_path, max_ctx, max_rows, cache_mb);
        }

        pub fn loadWithCache(a: std.mem.Allocator, dir_path: []const u8, max_ctx: u32, max_rows: u32, cache_mb: usize) !Self {
            const cfg_path = try std.fs.path.join(a, &.{ dir_path, "config.json" });
            defer a.free(cfg_path);
            const cfg_bytes = try SafetensorsDir.readAllFile(a, cfg_path);
            defer a.free(cfg_bytes);
            const cfg = try Config.parseJson(a, cfg_bytes);

            const nocache: bool = if (std.c.getenv("TF_MINICPM5_NOCACHE")) |raw|
                (std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0) != 0
            else
                false;

            var st = try SafetensorsDir.open(a, dir_path);
            var st_owned_by_cache = false;
            defer if (!st_owned_by_cache) st.deinit();
            if (nocache) st.setNoCache();

            const device = try mtl.Device.init();
            errdefer device.deinit();
            const queue = try device.queue();
            errdefer queue.deinit();

            var kernels = try mc.Kernels(mtl).load(device);
            errdefer kernels.deinit();
            var moe = try qmoe.Kernels(mtl).load(a, device);
            errdefer moe.deinit();

            const dense_q8 = if (std.c.getenv("TF_MINICPM5_DENSE_Q8")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
            const opts = mtl.ResourceOptions.shared;
            const embed_w = try loadBuf(device, &st, "model.embed_tokens.weight", @as(usize, cfg.vocab) * cfg.hidden * 2, opts);
            errdefer embed_w.deinit();
            const final_norm_w = try loadBuf(device, &st, "model.norm.weight", @as(usize, cfg.hidden) * 2, opts);
            errdefer final_norm_w.deinit();
            const lm_head_w = try loadDenseBuf(device, &st, "lm_head.weight", @as(usize, cfg.vocab) * cfg.hidden * 2, opts, dense_q8);
            errdefer lm_head_w.deinit();

            const layers = try a.alloc(LayerWeights, cfg.layers);
            var loaded_layers: usize = 0;
            errdefer {
                for (layers[0..loaded_layers]) |l| l.deinit();
                a.free(layers);
            }

            var name_buf: [256]u8 = undefined;
            for (0..cfg.layers) |li| {
                const in_norm = try loadBuf(device, &st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.input_layernorm.weight", .{li}), @as(usize, cfg.hidden) * 2, opts);
                errdefer in_norm.deinit();
                const post_norm = try loadBuf(device, &st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.post_attention_layernorm.weight", .{li}), @as(usize, cfg.hidden) * 2, opts);
                errdefer post_norm.deinit();

                // Each projection is group-aligned; concatenation preserves packed QKV row order.
                const q_bytes = @as(usize, cfg.nq) * 2 * cfg.hd * cfg.hidden * 2;
                const kv_bytes = @as(usize, cfg.nkv) * cfg.hd * cfg.hidden * 2;
                const qkv_n = if (dense_q8) (q_bytes + 2 * kv_bytes) / 128 * 68 else q_bytes + 2 * kv_bytes;
                const qkv_w = try device.buffer(qkv_n, opts);
                errdefer qkv_w.deinit();
                var qkv_off: usize = 0;
                for ([_][]const u8{ "q_proj", "k_proj", "v_proj" }, 0..) |proj, pi| {
                    const nb = if (pi == 0) q_bytes else kv_bytes;
                    const packed_n = if (dense_q8) nb / 128 * 68 else nb;
                    try readDense(&st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.{s}.weight", .{ li, proj }), qkv_w.slice(u8, qkv_n)[qkv_off..][0..packed_n], nb, dense_q8);
                    qkv_off += packed_n;
                }

                const o_w = try loadDenseBuf(device, &st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.o_proj.weight", .{li}), @as(usize, cfg.hidden) * cfg.nq * cfg.hd * 2, opts, dense_q8);
                errdefer o_w.deinit();

                var lw: LayerWeights = .{
                    .in_norm = in_norm,
                    .post_norm = post_norm,
                    .qkv_w = qkv_w,
                    .o_w = o_w,
                };
                errdefer lw.deinit();

                if (li < cfg.first_k_dense) {
                    lw.dense_gate = try loadDenseBuf(device, &st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.gate_proj.weight", .{li}), @as(usize, cfg.intermediate) * cfg.hidden * 2, opts, dense_q8);
                    lw.dense_up = try loadDenseBuf(device, &st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.up_proj.weight", .{li}), @as(usize, cfg.intermediate) * cfg.hidden * 2, opts, dense_q8);
                    lw.dense_down = try loadDenseBuf(device, &st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.down_proj.weight", .{li}), @as(usize, cfg.hidden) * cfg.intermediate * 2, opts, dense_q8);
                } else {
                    lw.router_w = try loadBuf(device, &st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.gate.weight", .{li}), @as(usize, cfg.experts) * cfg.hidden * 2, opts);
                    const rb = try device.buffer(@as(usize, cfg.experts) * @sizeOf(f32), opts);
                    try st.readF32Vec(try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.gate.e_score_correction_bias", .{li}), rb.slice(f32, cfg.experts));
                    lw.router_bias = rb;

                    lw.shared_gate = try loadDenseBuf(device, &st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.shared_experts.gate_proj.weight", .{li}), @as(usize, cfg.moe_intermediate) * cfg.hidden * 2, opts, dense_q8);
                    lw.shared_up = try loadDenseBuf(device, &st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.shared_experts.up_proj.weight", .{li}), @as(usize, cfg.moe_intermediate) * cfg.hidden * 2, opts, dense_q8);
                    lw.shared_down = try loadDenseBuf(device, &st, try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.shared_experts.down_proj.weight", .{li}), @as(usize, cfg.hidden) * cfg.moe_intermediate * 2, opts, dense_q8);

                    if (cache_mb == 0) {
                        lw.exp_gate = try loadNvfp4Stack(device, &st, li, "gate_proj", cfg.experts, cfg.moe_intermediate, cfg.hidden, opts);
                        lw.exp_up = try loadNvfp4Stack(device, &st, li, "up_proj", cfg.experts, cfg.moe_intermediate, cfg.hidden, opts);
                        lw.exp_down = try loadNvfp4Stack(device, &st, li, "down_proj", cfg.experts, cfg.hidden, cfg.moe_intermediate, opts);
                    }
                }
                layers[li] = lw;
                loaded_layers += 1;
            }

            const k_caches = try a.alloc(mtl.Buffer, cfg.layers);
            const v_caches = try a.alloc(mtl.Buffer, cfg.layers);
            const kv_cache_bytes = @as(usize, max_ctx) * cfg.nkv * cfg.hd * 2;
            for (0..cfg.layers) |li| {
                k_caches[li] = try device.buffer(kv_cache_bytes, opts);
                v_caches[li] = try device.buffer(kv_cache_bytes, opts);
            }

            const inv_freq = try device.buffer(@as(usize, cfg.hd / 2) * @sizeOf(f32), opts);
            mc.fillInvFreq(inv_freq.slice(f32, cfg.hd / 2), cfg.rope_theta);

            var expert_cache: ?ExpertCache = null;
            if (cache_mb > 0) {
                expert_cache = try ExpertCache.init(a, device, st, cfg, cache_mb, opts);
                st_owned_by_cache = true;
            }
            errdefer if (expert_cache) |*ec| ec.deinit();

            const max_inter = @max(cfg.intermediate, cfg.moe_intermediate);
            const dummy_map_buf = try device.buffer(16, opts);
            const max_moe_tiles: usize = @as(usize, cfg.experts) + (@as(usize, max_rows) * cfg.topk + 31) / 32;
            const moe_tiles_buf = try device.buffer(max_moe_tiles * @sizeOf(qmoe.ExpertTile), opts);
            return .{
                .a = a,
                .cfg = cfg,
                .max_ctx = max_ctx,
                .max_rows = max_rows,
                .device = device,
                .queue = queue,
                .kernels = kernels,
                .moe = moe,
                .embed_w = embed_w,
                .final_norm_w = final_norm_w,
                .lm_head_w = lm_head_w,
                .dense_q8 = dense_q8,
                .layers = layers,
                .expert_cache = expert_cache,
                .k_caches = k_caches,
                .v_caches = v_caches,
                .inv_freq = inv_freq,
                .tok_buf = try device.buffer(@as(usize, max_rows) * @sizeOf(u32), opts),
                .x_buf = try device.buffer(@as(usize, max_rows) * cfg.hidden * 2, opts),
                .norm_buf = try device.buffer(@as(usize, max_rows) * cfg.hidden * 2, opts),
                .qkv_buf = try device.buffer(@as(usize, max_rows) * cfg.pw() * 2, opts),
                .q_buf = try device.buffer(@as(usize, max_rows) * cfg.nq * cfg.hd * 2, opts),
                .attn_out_buf = try device.buffer(@as(usize, max_rows) * cfg.nq * cfg.hd * 2, opts),
                .part_out_buf = try device.buffer(@as(usize, max_rows) * cfg.nq * mc.default_parts * cfg.hd * @sizeOf(f32), opts),
                .part_ml_buf = try device.buffer(@as(usize, max_rows) * cfg.nq * mc.default_parts * 2 * @sizeOf(f32), opts),
                .dense_gate_buf = try device.buffer(@as(usize, max_rows) * max_inter * 2, opts),
                .dense_up_buf = try device.buffer(@as(usize, max_rows) * max_inter * 2, opts),
                .router_logits_buf = try device.buffer(@as(usize, max_rows) * cfg.experts * @sizeOf(f32), opts),
                .pick_buf = try device.buffer(@as(usize, max_rows) * cfg.topk * @sizeOf(u32), opts),
                .weight_buf = try device.buffer(@as(usize, max_rows) * (cfg.topk + 1) * @sizeOf(f32), opts),
                .dummy_map_buf = dummy_map_buf,
                .moe_tiles_buf = moe_tiles_buf,
                .max_moe_tiles = max_moe_tiles,
                .exp_gate_buf = try device.buffer(@as(usize, max_rows) * cfg.topk * cfg.moe_intermediate * 2, opts),
                .exp_up_buf = try device.buffer(@as(usize, max_rows) * cfg.topk * cfg.moe_intermediate * 2, opts),
                .exp_down_buf = try device.buffer(@as(usize, max_rows) * cfg.topk * cfg.hidden * 2, opts),
                .shared_out_buf = try device.buffer(@as(usize, max_rows) * cfg.hidden * 2, opts),
                .logits_buf = try device.buffer(@as(usize, cfg.vocab) * @sizeOf(f32), opts),
            };
        }

        pub fn deinit(self: *Self) void {
            self.logits_buf.deinit();
            self.shared_out_buf.deinit();
            self.exp_down_buf.deinit();
            self.exp_up_buf.deinit();
            self.exp_gate_buf.deinit();
            self.cached_ids.deinit(self.a);
            self.moe_tiles_buf.deinit();
            self.dummy_map_buf.deinit();
            self.weight_buf.deinit();
            self.pick_buf.deinit();
            self.router_logits_buf.deinit();
            self.dense_up_buf.deinit();
            self.dense_gate_buf.deinit();
            self.part_ml_buf.deinit();
            self.part_out_buf.deinit();
            self.attn_out_buf.deinit();
            self.q_buf.deinit();
            self.qkv_buf.deinit();
            self.norm_buf.deinit();
            self.x_buf.deinit();
            self.tok_buf.deinit();
            self.inv_freq.deinit();
            for (self.k_caches) |b| b.deinit();
            for (self.v_caches) |b| b.deinit();
            self.a.free(self.k_caches);
            self.a.free(self.v_caches);
            if (self.expert_cache) |*ec| ec.deinit();
            for (self.layers) |l| l.deinit();
            self.a.free(self.layers);
            self.lm_head_w.deinit();
            self.final_norm_w.deinit();
            self.embed_w.deinit();
            self.moe.deinit();
            self.kernels.deinit();
            self.queue.deinit();
            self.device.deinit();
        }

        fn loadBuf(device: mtl.Device, st: *const SafetensorsDir, name: []const u8, nbytes: usize, opts: usize) !mtl.Buffer {
            const b = try device.buffer(nbytes, opts);
            errdefer b.deinit();
            try st.readInto(name, b.slice(u8, nbytes));
            return b;
        }

        fn loadDenseBuf(device: mtl.Device, st: *const SafetensorsDir, name: []const u8, nb: usize, opts: usize, q8: bool) !mtl.Buffer {
            const n = if (q8) nb / 128 * 68 else nb;
            const buf = try device.buffer(n, opts);
            errdefer buf.deinit();
            try readDense(st, name, buf.slice(u8, n), nb, q8);
            return buf;
        }

        fn readDense(st: *const SafetensorsDir, name: []const u8, dst: []u8, nb: usize, q8: bool) !void {
            if (!q8) return st.readInto(name, dst);
            const loc = st.map.get(name) orelse return error.MissingTensor;
            if (!loc.dtype_bf16 or loc.len != nb or nb % 128 != 0 or dst.len != nb / 128 * 68) return error.Q8ShapeUnsupported;
            // Bounded 64 KiB staging; never retain a second full BF16 matrix while loading.
            var tmp: [65536]u8 = undefined;
            var off: usize = 0;
            while (off < nb) {
                const n = @min(tmp.len, nb - off);
                try SafetensorsDir.preadExact(st.fds[loc.file_idx], tmp[0..n], loc.offset + off);
                try @import("q8.zig").pack(tmp[0..n], dst[off / 128 * 68 ..][0 .. n / 128 * 68]);
                off += n;
            }
        }

        fn loadNvfp4Stack(
            device: mtl.Device,
            st: *const SafetensorsDir,
            layer_idx: usize,
            proj: []const u8,
            experts: u32,
            n: u32,
            k: u32,
            opts: usize,
        ) !Nvfp4Stack {
            const w_stride: usize = @as(usize, n) * (k / 2);
            const s_stride: usize = @as(usize, n) * (k / 16);
            const w_buf = try device.buffer(@as(usize, experts) * w_stride, opts);
            errdefer w_buf.deinit();
            const s_buf = try device.buffer(@as(usize, experts) * s_stride, opts);
            errdefer s_buf.deinit();
            const gs_buf = try device.buffer(@as(usize, experts) * @sizeOf(f32), opts);
            errdefer gs_buf.deinit();

            const w_all = w_buf.slice(u8, @as(usize, experts) * w_stride);
            const s_all = s_buf.slice(u8, @as(usize, experts) * s_stride);
            const gs_all = gs_buf.slice(f32, experts);

            var nb: [256]u8 = undefined;
            for (0..experts) |e| {
                try st.readInto(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ layer_idx, e, proj }), w_all[e * w_stride ..][0..w_stride]);
                try st.readInto(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.{s}.weight_scale", .{ layer_idx, e, proj }), s_all[e * s_stride ..][0..s_stride]);
                var gs_val: [1]f32 = undefined;
                try st.readF32Vec(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ layer_idx, e, proj }), &gs_val);
                gs_all[e] = gs_val[0];
            }
            return .{
                .w = w_buf,
                .s = s_buf,
                .gs = gs_buf,
                .w_stride = @intCast(w_stride),
                .s_stride = @intCast(s_stride),
            };
        }

        /// Run forward pass for `tokens` starting at `start_pos`, returning greedy next token ID
        /// and leaving the last token's FP32 logits in `self.logits()`.
        pub fn forward(self: *Self, tokens: []const u32, start_pos: u32) !u32 {
            const rows: u32 = @intCast(tokens.len);
            if (rows == 0 or rows > self.max_rows or start_pos + rows > self.max_ctx) return error.InvalidBatch;

            @memcpy(self.tok_buf.slice(u32, rows), tokens);

            var cmd = self.queue.commandBuffer();
            var enc = cmd.compute(.serial);
            const c = self.cfg;
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));

            self.kernels.encodeEmbed(enc, .{ .buffer = self.embed_w }, .{ .buffer = self.tok_buf }, .{ .buffer = self.x_buf }, .{ .hidden = c.hidden, .rows = rows });
            enc.barrier();

            for (self.layers, 0..) |lw, li| {
                // 1. Attention block
                self.kernels.encodeRmsNorm(enc, .{ .buffer = self.x_buf }, .{ .buffer = lw.in_norm }, .{ .buffer = self.norm_buf }, .{ .hidden = c.hidden, .rows = rows, .eps = c.eps });
                enc.barrier();
                self.kernels.encodeLinear(enc, .{ .buffer = self.norm_buf }, .{ .buffer = lw.qkv_w }, .{ .buffer = self.x_buf }, .{ .buffer = self.qkv_buf }, .{ .rows = rows, .n = c.pw(), .k = c.hidden, .weight_q8 = @intFromBool(self.dense_q8), .add_residual = 0 });
                enc.barrier();
                self.kernels.encodeAttnPrep(enc, .{ .buffer = self.qkv_buf }, .{ .buffer = self.inv_freq }, .{ .buffer = self.q_buf }, .{ .buffer = self.k_caches[li] }, .{ .buffer = self.v_caches[li] }, .{
                    .nq = c.nq,
                    .nkv = c.nkv,
                    .hd = c.hd,
                    .start = start_pos,
                    .rows = rows,
                    .pw = c.pw(),
                });
                enc.barrier();

                const attn_args: mc.AttnArgs = .{
                    .nq = c.nq,
                    .nkv = c.nkv,
                    .hd = c.hd,
                    .start = start_pos,
                    .rows = rows,
                    .pw = c.pw(),
                    .parts = mc.default_parts,
                    .scale = scale,
                };
                if (rows >= 4) {
                    self.kernels.encodeAttnPrefillFlash16(enc, .{ .buffer = self.q_buf }, .{ .buffer = self.qkv_buf }, .{ .buffer = self.k_caches[li] }, .{ .buffer = self.v_caches[li] }, .{ .buffer = self.attn_out_buf }, attn_args);
                } else if (start_pos + rows <= 256) {
                    self.kernels.encodeAttnDecodeFused(enc, .{ .buffer = self.q_buf }, .{ .buffer = self.qkv_buf }, .{ .buffer = self.k_caches[li] }, .{ .buffer = self.v_caches[li] }, .{ .buffer = self.attn_out_buf }, attn_args);
                } else {
                    self.kernels.encodeAttnDecodeSplit(enc, .{ .buffer = self.q_buf }, .{ .buffer = self.qkv_buf }, .{ .buffer = self.k_caches[li] }, .{ .buffer = self.v_caches[li] }, .{ .buffer = self.part_out_buf }, .{ .buffer = self.part_ml_buf }, .{ .buffer = self.attn_out_buf }, attn_args);
                }
                enc.barrier();

                self.kernels.encodeLinear(enc, .{ .buffer = self.attn_out_buf }, .{ .buffer = lw.o_w }, .{ .buffer = self.x_buf }, .{ .buffer = self.x_buf }, .{
                    .rows = rows,
                    .n = c.hidden,
                    .k = c.nq * c.hd,
                    .add_residual = 1,
                    .weight_q8 = @intFromBool(self.dense_q8),
                });
                enc.barrier();

                // 2. MLP / MoE block
                self.kernels.encodeRmsNorm(enc, .{ .buffer = self.x_buf }, .{ .buffer = lw.post_norm }, .{ .buffer = self.norm_buf }, .{ .hidden = c.hidden, .rows = rows, .eps = c.eps });
                enc.barrier();

                if (li < c.first_k_dense) {
                    self.kernels.encodeLinear(enc, .{ .buffer = self.norm_buf }, .{ .buffer = lw.dense_gate.? }, .{ .buffer = self.x_buf }, .{ .buffer = self.dense_gate_buf }, .{ .rows = rows, .n = c.intermediate, .k = c.hidden, .weight_q8 = @intFromBool(self.dense_q8), .add_residual = 0 });
                    self.kernels.encodeLinear(enc, .{ .buffer = self.norm_buf }, .{ .buffer = lw.dense_up.? }, .{ .buffer = self.x_buf }, .{ .buffer = self.dense_up_buf }, .{ .rows = rows, .n = c.intermediate, .k = c.hidden, .weight_q8 = @intFromBool(self.dense_q8), .add_residual = 0 });
                    enc.barrier();
                    self.kernels.encodeSwiGlu(enc, .{ .buffer = self.dense_gate_buf }, .{ .buffer = self.dense_up_buf }, .{ .buffer = self.dense_gate_buf }, rows * c.intermediate);
                    enc.barrier();
                    self.kernels.encodeLinear(enc, .{ .buffer = self.dense_gate_buf }, .{ .buffer = lw.dense_down.? }, .{ .buffer = self.x_buf }, .{ .buffer = self.x_buf }, .{ .rows = rows, .n = c.hidden, .k = c.intermediate, .weight_q8 = @intFromBool(self.dense_q8), .add_residual = 1 });
                    enc.barrier();
                } else {
                    // Shared expert
                    self.kernels.encodeLinear(enc, .{ .buffer = self.norm_buf }, .{ .buffer = lw.shared_gate.? }, .{ .buffer = self.x_buf }, .{ .buffer = self.dense_gate_buf }, .{ .rows = rows, .n = c.moe_intermediate, .k = c.hidden, .weight_q8 = @intFromBool(self.dense_q8), .add_residual = 0 });
                    self.kernels.encodeLinear(enc, .{ .buffer = self.norm_buf }, .{ .buffer = lw.shared_up.? }, .{ .buffer = self.x_buf }, .{ .buffer = self.dense_up_buf }, .{ .rows = rows, .n = c.moe_intermediate, .k = c.hidden, .weight_q8 = @intFromBool(self.dense_q8), .add_residual = 0 });
                    // Router logits in parallel
                    self.kernels.encodeLinearF32(enc, .{ .buffer = self.norm_buf }, .{ .buffer = lw.router_w.? }, .{ .buffer = self.router_logits_buf }, .{ .rows = rows, .n = c.experts, .k = c.hidden, .add_residual = 0 });
                    enc.barrier();

                    self.kernels.encodeSwiGlu(enc, .{ .buffer = self.dense_gate_buf }, .{ .buffer = self.dense_up_buf }, .{ .buffer = self.dense_gate_buf }, rows * c.moe_intermediate);
                    self.kernels.encodeRoute(enc, .{ .buffer = self.router_logits_buf }, .{ .buffer = lw.router_bias.? }, .{ .buffer = self.pick_buf }, .{ .buffer = self.weight_buf }, rows, .{
                        .experts = @intCast(c.experts),
                        .topk = @intCast(c.topk),
                        .ld = @intCast(c.experts),
                        .round_bf16 = 0,
                        .routed_scaling_factor = c.routed_scaling,
                        .eps = 1e-20,
                    });
                    enc.barrier();

                    self.kernels.encodeLinear(enc, .{ .buffer = self.dense_gate_buf }, .{ .buffer = lw.shared_down.? }, .{ .buffer = self.x_buf }, .{ .buffer = self.shared_out_buf }, .{ .rows = rows, .n = c.hidden, .k = c.moe_intermediate, .weight_q8 = @intFromBool(self.dense_q8), .add_residual = 0 });

                    // Routed NVFP4 experts (either full-resident or budgeted LRU cache + flash streaming)
                    var eg: Nvfp4Stack = undefined;
                    var eu: Nvfp4Stack = undefined;
                    var ed: Nvfp4Stack = undefined;
                    var map_buf: mtl.Buffer = self.dummy_map_buf;
                    var use_map: i32 = 0;

                    if (self.expert_cache) |*ec| {
                        // Sync to read routed expert IDs, stream misses into GPU pool, then resume
                        enc.end();
                        cmd.commit();
                        cmd.wait();
                        try ec.ensureLayerExperts(li, self.pick_buf.slice(u32, rows * c.topk));
                        cmd = self.queue.commandBuffer();
                        enc = cmd.compute(.serial);
                        eg = ec.pool_gate;
                        eu = ec.pool_up;
                        ed = ec.pool_down;
                        map_buf = ec.slot_maps[li];
                        use_map = 1;
                    } else {
                        eg = lw.exp_gate.?;
                        eu = lw.exp_up.?;
                        ed = lw.exp_down.?;
                    }

                    const slots: i32 = @intCast(rows * c.topk);
                    if (rows >= 2 and self.expert_cache != null and self.moe.hasSgGemm() and c.experts <= 256) {
                        const picks = self.pick_buf.slice(u32, rows * c.topk);
                        const tiles = self.moe_tiles_buf.slice(qmoe.ExpertTile, self.max_moe_tiles);
                        var active: [256]u32 = @splat(0xffff_ffff);
                        var n_tiles: usize = 0;
                        for (picks, 0..) |eid, s_idx| {
                            var ti = active[eid];
                            if (ti == 0xffff_ffff or tiles[ti].count == 32) {
                                ti = @intCast(n_tiles);
                                n_tiles += 1;
                                tiles[ti].eid = eid;
                                tiles[ti].count = 0;
                                active[eid] = ti;
                            }
                            const k_pos = tiles[ti].count;
                            tiles[ti].row[k_pos] = @intCast(s_idx / c.topk);
                            tiles[ti].out_idx[k_pos] = @intCast(s_idx);
                            tiles[ti].count = k_pos + 1;
                        }
                        try self.moe.encodeGateUpSg(
                            enc,
                            .{ .buffer = self.norm_buf },
                            .{ .buffer = eg.w },
                            .{ .buffer = eg.s },
                            .{ .buffer = eg.gs },
                            .{ .buffer = eu.w },
                            .{ .buffer = eu.s },
                            .{ .buffer = eu.gs },
                            .{ .buffer = self.moe_tiles_buf },
                            .{ .buffer = map_buf },
                            .{ .buffer = self.exp_gate_buf },
                            .{
                                .n_tiles = @intCast(n_tiles),
                                .n = @intCast(c.moe_intermediate),
                                .k = @intCast(c.hidden),
                                .use_map = use_map,
                                .use_gs_buf = 1,
                                .wg_stride = eg.w_stride,
                                .sg_stride = eg.s_stride,
                                .wu_stride = eu.w_stride,
                                .su_stride = eu.s_stride,
                            },
                            false,
                        );
                        try self.moe.encodeDownSg(
                            enc,
                            .{ .buffer = self.exp_gate_buf },
                            .{ .buffer = ed.w },
                            .{ .buffer = ed.s },
                            .{ .buffer = ed.gs },
                            .{ .buffer = self.moe_tiles_buf },
                            .{ .buffer = map_buf },
                            .{ .buffer = self.exp_down_buf },
                            .{
                                .n_tiles = @intCast(n_tiles),
                                .n = @intCast(c.hidden),
                                .k = @intCast(c.moe_intermediate),
                                .use_map = use_map,
                                .use_gs_buf = 1,
                                .w_stride = ed.w_stride,
                                .s_stride = ed.s_stride,
                            },
                            false,
                        );
                    } else {
                        self.moe.encodeForm(enc, .fast, .{ .buffer = self.norm_buf }, .{ .buffer = eg.w }, .{ .buffer = eg.s }, .{ .buffer = eg.gs }, .{ .buffer = self.pick_buf }, .{ .buffer = map_buf }, .{ .buffer = self.exp_gate_buf }, .{
                            .slots = slots,
                            .n = @intCast(c.moe_intermediate),
                            .k = @intCast(c.hidden),
                            .group = 16,
                            .repeat = @intCast(c.topk),
                            .use_map = use_map,
                            .use_gs_buf = 1,
                            .w_stride_bytes = eg.w_stride,
                            .s_stride_bytes = eg.s_stride,
                        });
                        self.moe.encodeForm(enc, .fast, .{ .buffer = self.norm_buf }, .{ .buffer = eu.w }, .{ .buffer = eu.s }, .{ .buffer = eu.gs }, .{ .buffer = self.pick_buf }, .{ .buffer = map_buf }, .{ .buffer = self.exp_up_buf }, .{
                            .slots = slots,
                            .n = @intCast(c.moe_intermediate),
                            .k = @intCast(c.hidden),
                            .group = 16,
                            .repeat = @intCast(c.topk),
                            .use_map = use_map,
                            .use_gs_buf = 1,
                            .w_stride_bytes = eu.w_stride,
                            .s_stride_bytes = eu.s_stride,
                        });
                        enc.barrier();

                        self.kernels.encodeSwiGlu(enc, .{ .buffer = self.exp_gate_buf }, .{ .buffer = self.exp_up_buf }, .{ .buffer = self.exp_gate_buf }, rows * c.topk * c.moe_intermediate);
                        enc.barrier();

                        self.moe.encodeForm(enc, .fast, .{ .buffer = self.exp_gate_buf }, .{ .buffer = ed.w }, .{ .buffer = ed.s }, .{ .buffer = ed.gs }, .{ .buffer = self.pick_buf }, .{ .buffer = map_buf }, .{ .buffer = self.exp_down_buf }, .{
                            .slots = slots,
                            .n = @intCast(c.hidden),
                            .k = @intCast(c.moe_intermediate),
                            .group = 16,
                            .repeat = 1,
                            .use_map = use_map,
                            .use_gs_buf = 1,
                            .w_stride_bytes = ed.w_stride,
                            .s_stride_bytes = ed.s_stride,
                        });
                        enc.barrier();
                    }

                    // Combine routed + shared_out + residual add directly into x_buf
                    self.kernels.encodeCombineAdd(enc, .{ .buffer = self.exp_down_buf }, .{ .buffer = self.weight_buf }, .{ .buffer = self.shared_out_buf }, .{ .buffer = self.x_buf }, .{
                        .hidden = c.hidden,
                        .topk = c.topk,
                        .rows = rows,
                    });
                    enc.barrier();
                }
            }

            // Final RMSNorm + lm_head on the last row only
            const last_off = @as(usize, rows - 1) * c.hidden * 2;
            self.kernels.encodeRmsNorm(enc, .{ .buffer = self.x_buf, .offset = last_off }, .{ .buffer = self.final_norm_w }, .{ .buffer = self.norm_buf }, .{ .hidden = c.hidden, .rows = 1, .eps = c.eps });
            enc.barrier();
            self.kernels.encodeLinearF32(enc, .{ .buffer = self.norm_buf }, .{ .buffer = self.lm_head_w }, .{ .buffer = self.logits_buf }, .{ .rows = 1, .n = c.vocab, .k = c.hidden, .weight_q8 = @intFromBool(self.dense_q8), .add_residual = 0 });
            enc.end();

            cmd.commit();
            cmd.wait();

            const lg = self.logits();
            var best_id: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            for (lg, 0..) |v, idx| {
                if (v > best_v) {
                    best_v = v;
                    best_id = @intCast(idx);
                }
            }
            return best_id;
        }

        pub fn reset(self: *Self) void {
            self.cached_ids.clearRetainingCapacity();
        }

        pub fn logits(self: *const Self) []const f32 {
            return self.logits_buf.slice(f32, self.cfg.vocab);
        }
    };
}
