//! The native forward owner borrows one backend; the shared lane core decides scheduling and accepted prefixes.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const graph = @import("graph.zig");
pub fn Engine(comptime G: type) type {
    const B = G.Storage;
    const Placed = @import("device_weights.zig").Placed(B);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const State_ = @import("state.zig").State(B);
    const Batch = @import("batch_state.zig").Batch(State_);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const Gpu = G;
        pub const State = State_;
        pub const Segment = Batch.Segment;
        pub const Tensor = Scratch.Tensor;
        pub const StreamsTap = @import("streams_tap.zig").Tap(B);
        pub const Slot = struct { state: State_, last: B.Buffer, leased: bool = false, has_logits: bool = false };
        const Stage = enum { empty, text, config, reader, weights, model, gpu, scratch, slots };
        a: std.mem.Allocator,
        backend: *B,
        o: admission.Options,
        stage: Stage = .empty,
        config_text: []u8 = undefined,
        c: cfg.Config = undefined,
        reader: @import("reader.zig").Reader = undefined,
        weights: Placed = undefined,
        model: Model = undefined,
        gpu: G = undefined,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        scratch: Scratch = undefined,
        /// Scratch beyond what one single-row forward is planned for: the room deferred writebacks may hold.
        retain_limit: usize = 0,
        /// The same for a forward of `r` rows (index r, 1 to 16): beyond what an r-row forward is planned for.
        /// A prefill window of r rows needs r rows' room below the retained writebacks, not one row's; with the
        /// single-row limit a 15-token window ran out of scratch in a later layer (Qwen4ScratchFull).
        retain_limits: [17]usize = @splat(0),
        plan: admission.Plan = undefined,
        slots: []Slot = undefined,
        created: usize = 0,
        failed: std.atomic.Value(bool) = .init(false),
        /// Null unless `tapStreams` was called: where every forward copies its rows' residual streams.
        streams_tap: ?StreamsTap = null,
        /// Rows up to which a forward reads the next layer's experts ahead (gpu_ops.zig); 2 while a drafted second
        /// token rides with every decode token (mtp_gpu.zig).
        ahead_rows: usize = 1,
        pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, b: *B, o: admission.Options, p: *cfg.Problem, loader: anytype) !*Self {
            // A supplied backend may not transfer pending work into a new engine's cold teardown path.
            try b.drain();
            const mem = @import("mem_report.zig");
            var steps = mem.Steps.start();
            steps.total("footprint_before_open");
            const e = try a.create(Self);
            e.* = .{ .a = a, .backend = b, .o = o };
            errdefer {
                e.drop();
                a.destroy(e);
            }
            const path = try std.fs.path.join(a, &.{ dir, "config.json" });
            defer a.free(path);
            e.config_text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
            e.stage = .text;
            if (o.config_digest) |expected| {
                var actual: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(e.config_text, &actual, .{});
                if (!std.mem.eql(u8, &expected, &actual)) return p.reject("config.json changed during admission");
            }
            e.c = try cfg.parse(a, e.config_text, p);
            e.stage = .config;
            _ = try admission.check(&e.c, G.kind, p);
            e.reader = try @import("reader.zig").Reader.open(a, io, dir, &e.c, p);
            e.stage = .reader;
            steps.mark("reader");
            const bytes = try Placed.measure(a, &e.reader, &e.c, p);
            e.plan = try admission.Plan.make(&e.c, G.kind, bytes, o, p);
            e.weights = try Placed.open(a, b, &e.reader, &e.c, e.plan.weights, p);
            e.stage = .weights;
            steps.mark("weights_and_expert_cache");
            e.model = try Model.init(a, &e.weights, p);
            e.stage = .model;
            steps.mark("model");
            if (G.kind == .cuda) @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
            // Lazily mapped (iOS): the model holds no checkpoint slice, so nothing stays mapped once it is built.
            if (e.reader.lazy) e.reader.checkpoint.unmapLazy();
            steps.mark("unmap_lazy");
            e.gpu = try loader.load(a, b, &e.c, p);
            e.stage = .gpu;
            steps.mark("gpu_kernels");
            e.scratch = try Scratch.open(b, e.plan.scratch, e.plan.scratch);
            e.stage = .scratch;
            steps.mark("scratch");
            // The fused decode keeps each layer's writeback operands until the next layer's norm, on top of what
            // the plan counts for a row; it may do so only in the scratch the plan holds beyond one single-row
            // forward (none with window 1 and one stream, where every layer flushes its writeback instead).
            var single = o;
            single.window = 1;
            single.streams = 1;
            single.budget = std.math.maxInt(u64);
            single.config_digest = null;
            e.retain_limit = e.plan.scratch -| (try admission.Plan.make(&e.c, G.kind, 0, single, p)).scratch;
            e.retain_limits[1] = e.retain_limit;
            for (2..@min(e.retain_limits.len, o.window * o.streams + 1)) |r| {
                single.window = r;
                e.retain_limits[r] = e.plan.scratch -| (try admission.Plan.make(&e.c, G.kind, 0, single, p)).scratch;
            }
            e.slots = try a.alloc(Slot, o.streams);
            e.stage = .slots;
            for (e.slots) |*slot| {
                var state = try State.openWithRows(a, b, &e.c, o.capacity, o.window, e.plan.state, o.lean, o.lean_rows);
                const last = b.allocate(e.plan.last_logits) catch |err| {
                    state.deinitDrained();
                    return err;
                };
                slot.* = .{ .state = state, .last = last };
                e.created += 1;
            }
            steps.mark("kv_state_and_logits");
            steps.total("footprint_after_open");
            if (mem.on()) {
                // Sizes as placed (MiB), what the footprint grows by once their pages are touched; mapped bytes are
                // clean file pages, not counted by jetsam.
                const w = &e.weights;
                const mapped: u64 = if (w.q8_store) |st| st.mapped else 0;
                const resident_placed: u64 = if (mapped > 0) 0 else w.q8_bytes;
                const cache_bytes: u64 = if (comptime Placed.cacheable) (if (w.expert_cache) |ec| ec.plan.slabs else 0) else 0;
                const l = e.slots[0].state.layout;
                const frames: u64 = if (o.lean) @max(@as(usize, 1), o.lean_rows) + 2 else o.window + 2;
                mem.size("resident_weights_placed", resident_placed);
                mem.size("resident_weights_mapped_clean", mapped);
                mem.size("expert_cache_slab", cache_bytes);
                mem.size("other_weights", e.plan.weights -| resident_placed -| cache_bytes);
                mem.size("scratch", e.plan.scratch);
                mem.size("kv_cache", l.kv_bytes * o.streams);
                mem.size("recurrent_frames", l.state_bytes * frames * o.streams);
                mem.size("logits", e.plan.last_logits * o.streams);
            }
            if (std.c.getenv("TF_QWEN4_MEM_REPORT") != null) {
                const l = e.slots[0].state.layout;
                std.debug.print("QWEN4_MEMORY streams={d} capacity={d} window={d} rows={d} weights_mb={d:.1} scratch_mb={d:.1} state_per_stream_mb={d:.1} (kv_mb={d:.1} frame_mb={d:.2} x{d} frames) logits_mb={d:.2} device_mb={d:.1}\n", .{ o.streams, o.capacity, o.window, e.plan.rows, mib(e.plan.weights), mib(e.plan.scratch), mib(e.plan.state), mib(l.kv_bytes), mib(l.state_bytes), if (o.lean) @max(@as(usize, 1), o.lean_rows) + 2 else o.window + 2, mib(e.plan.last_logits), mib(e.plan.device) });
            }
            return e;
        }
        fn atLeast(e: *const Self, stage: Stage) bool {
            return @backingInt(e.stage) >= @backingInt(stage);
        }
        /// Cold construction queues no inference; normal teardown proves completion before entering here.
        fn drop(e: *Self) void {
            if (e.streams_tap) |t| e.backend.release(t.buffer);
            if (e.stage == .slots) {
                for (e.slots[0..e.created]) |*slot| {
                    e.backend.release(slot.last);
                    slot.state.deinitDrained();
                }
                e.a.free(e.slots);
            }
            if (e.atLeast(.scratch)) e.backend.release(e.scratch.buffer);
            if (e.atLeast(.gpu)) e.gpu.deinitDrained();
            if (e.atLeast(.model)) e.model.deinit();
            if (e.atLeast(.weights)) e.weights.deinitDrained();
            if (e.atLeast(.reader)) e.reader.close();
            if (e.atLeast(.config)) e.c.deinit();
            if (e.atLeast(.text)) e.a.free(e.config_text);
        }
        /// From now on every forward and prefill leaves its rows' residual streams (before the final mixer) in
        /// `streams_tap`, up to `rows` rows between two resets of its count by the reader.
        pub fn tapStreams(e: *Self, rows: usize) !void {
            if (e.streams_tap != null) return error.Qwen4StreamsTapOpen;
            try e.backend.drain();
            e.streams_tap = try StreamsTap.open(e.backend, rows, e.c.wide() * 2);
        }
        pub fn healthy(e: *const Self) bool {
            return !e.failed.load(.acquire);
        }
        pub fn fail(e: *Self) void {
            e.failed.store(true, .release);
        }
        pub fn close(e: *Self) !void {
            try e.backend.drain();
            // The expert pipe holds the GPU's gate and scratch addresses; it is idle before either is released.
            if (comptime Placed.cacheable) if (e.atLeast(.weights)) if (e.weights.expert_cache) |ec| ec.quiesce() catch {};
            const a = e.a;
            e.drop();
            a.destroy(e);
        }
        pub fn lease(e: *Self) !*Slot {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            for (e.slots) |*slot| if (!slot.leased) {
                slot.leased = true;
                slot.has_logits = false;
                slot.state.reset() catch |err| {
                    e.fail();
                    return err;
                };
                return slot;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub const slotOf = own;
        fn own(e: *Self, state: *State) !*Slot {
            for (e.slots) |*slot| if (&slot.state == state and slot.leased) return slot;
            return error.Qwen4ForeignStream;
        }
        /// The callback queues draws of all verification rows before scratch can serve another shared round.
        pub fn forward(e: *Self, items: []const Segment, after: anytype, p: *cfg.Problem) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            var batch: Batch = .{ .items = items };
            const count = try batch.count();
            if (count > e.plan.rows) return error.Qwen4BatchRows;
            for (items) |item| {
                _ = try e.own(item.state);
                try item.state.canBegin(item.tokens.len);
                for (item.tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
            }
            const tokens = try e.a.alloc(u32, count);
            defer e.a.free(tokens);
            var off: usize = 0;
            for (items) |item| {
                @memcpy(tokens[off..][0..item.tokens.len], item.tokens);
                off += item.tokens.len;
            }
            var ls: [cfg.max_layers]graph.Layer = undefined;
            const geometry = try graph.geometry(&e.c, try graph.layers(&e.c, &ls));
            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                e.fail();
                batch.poison();
                for (items) |item| item.state.base_valid = false;
                e.gpu.discard();
                // A posted expert demand still reads this forward's picks (scratch) and sets the GPU's gate: wait
                // for the pipe, so no demand outlives the failed forward into a teardown that releases both.
                if (comptime Placed.cacheable) if (e.weights.expert_cache) |ec| ec.quiesce() catch {};
            }
            const timed = std.c.getenv("TF_QWEN4_TIME") != null;
            const t0 = if (timed) nowNs() else 0;
            try e.scratch.rewind(0);
            try batch.begin();
            const Ops = @import("gpu_ops.zig").Ops(G);
            var patches: [64]Ops.EmbedPatch = undefined;
            var patch_count: usize = 0;
            var patch_off: usize = 0;
            for (items) |item| {
                if (item.state.vision) |vis| {
                    const p0 = item.state.base_pos;
                    const n = item.tokens.len;
                    for (vis.spans) |sp| {
                        const lo = @max(p0, sp.at);
                        const hi = @min(p0 + n, @as(usize, sp.at) + sp.n);
                        if (lo < hi) {
                            if (patch_count >= patches.len) return error.Qwen4BatchRows;
                            patches[patch_count] = .{ .dst_row = patch_off + (lo - p0), .src = vis.rows, .src_row = sp.row + (lo - sp.at), .count = hi - lo };
                            patch_count += 1;
                        }
                    }
                }
                patch_off += item.tokens.len;
            }
            var ops: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = e.trace, .retain_limit = if (tokens.len < e.retain_limits.len) e.retain_limits[tokens.len] else 0, .embed_patches = patches[0..patch_count] };
            if (e.streams_tap) |*t| ops.streams_tap = t;
            ops.ahead_rows = e.ahead_rows;
            // NoDraw reads only each segment's last row, so the head skips the rest (a prefill window's other rows).
            var last_rows: [64]usize = undefined;
            if (@TypeOf(after) == NoDraw and e.trace == null and items.len <= last_rows.len) {
                var at: usize = 0;
                for (items, 0..) |item, i| {
                    at += item.tokens.len;
                    last_rows[i] = at - 1;
                }
                ops.head_rows = last_rows[0..items.len];
            }
            const logits = try graph.forward(&ops, geometry, &batch, tokens);
            off = 0;
            for (items) |item| {
                const slot = try e.own(item.state);
                const row = off + item.tokens.len - 1;
                try e.backend.copy(slot.last, 0, logits.buffer, logits.offset + row * e.c.vocab * 2, e.plan.last_logits);
                off += item.tokens.len;
            }
            try after.encode(&e.gpu, logits, items);
            const t1 = if (timed) nowNs() else 0;
            try e.gpu.submit();
            if (timed) {
                // Diagnostic only: draining here serializes the next forward behind this one.
                try e.backend.drain();
                const t2 = nowNs();
                std.debug.print("QWEN4_TIME rows={d} encode_us={d} gpu_wait_us={d}\n", .{ count, @divTrunc(t1 - t0, 1000), @divTrunc(t2 - t1, 1000) });
            }
            // A pipelined expert demand that fails still releases the GPU's gate, and its failure surfaces only at
            // the pipe's next post or quiesce; the last routed layer has no later demand in this forward. Wait for
            // the pipe so logits computed from a failed read never count (the errdefer fails the engine).
            if (comptime Placed.cacheable) if (e.weights.expert_cache) |ec| try ec.quiesce();
            for (items) |item| (try e.own(item.state)).has_logits = true;
        }
        /// Whole-prompt layer-major prefill when enabled and eligible; returns false to fall back to window-chunked forward.
        pub fn prefillLayerMajor(e: *Self, slot: *Slot, tokens: []const u32, p: *cfg.Problem) !bool {
            return e.prefillLayerMajorEach(slot, tokens, p, null);
        }
        /// The same, with `each.block(tokens)` after every macro block (prefill_layer_major.zig, `runEach`).
        pub fn prefillLayerMajorEach(e: *Self, slot: *Slot, tokens: []const u32, p: *cfg.Problem, each: anytype) !bool {
            const lm = @import("prefill_layer_major.zig");
            if (!lm.canUse(e, slot, tokens.len)) return false;
            try lm.runEach(e, slot, tokens, p, each);
            return true;
        }
        pub fn keep(e: *Self, slot: *Slot, count: usize) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            _ = try e.own(&slot.state);
            const all = count == slot.state.rows;
            slot.state.keep(count) catch |err| {
                e.fail();
                return err;
            };
            if (!all) slot.has_logits = false;
        }
        /// Releasing a stream retains its stable allocation for another request; teardown alone frees device storage.
        pub fn release(e: *Self, slot: *Slot) !void {
            _ = try e.own(&slot.state);
            if (slot.state.rows != 0) try e.keep(slot, 0);
            slot.state.vision = null;
            slot.leased = false;
            slot.has_logits = false;
        }
        pub const NoDraw = struct {
            pub fn encode(_: @This(), _: *G, _: Tensor, _: []const Segment) !void {}
        };
    };
}
fn mib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 20);
}
fn nowNs() i128 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(i128, t.sec) * std.time.ns_per_s + t.nsec;
}
