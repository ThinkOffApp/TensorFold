//! Backend-neutral placement keeps lexical tables mapped and uploads each projection in its stored weight format.
const std = @import("std");
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const Reader = @import("reader.zig").Reader;
const wo = @import("core").weight_only;
const st = @import("core").safetensors;
const quant = @import("core").quant;
const rf = @import("resident_file.zig");

pub fn centeredNorm(name: []const u8) bool {
    for ([_][]const u8{ ".hc_norm.weight", ".q_norm.weight", ".k_norm.weight", ".q_layernorm.weight", ".k_layernorm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight" }) |tail|
        if (std.mem.endsWith(u8, name, tail)) return true;
    return false;
}

/// B.upload finishes its host copy before returning. The owner drains all inference work before releasing buffers.
pub fn Placed(comptime B: type) type {
    return struct {
        const Self = @This();
        /// Only a host-visible backend on Darwin (Metal shared storage, F_NOCACHE reads; macOS and iOS) can stream experts.
        pub const cacheable = @import("builtin").os.tag.isDarwin() and @hasDecl(B, "fill");
        pub const Cache = if (cacheable) @import("expert_cache.zig").Cache(B) else void;
        pub const Matrix = struct {
            weight: B.Buffer,
            scales: B.Buffer,
            biases: B.Buffer,
            params: wo.Params,
            w_offset: usize = 0,
            s_offset: usize = 0,
            b_offset: usize = 0,
        };
        /// One layer's NVFP4 experts for one projection in a single strided pool (expert e at e * stride), with
        /// every expert's global scale in `globals`; the indexed expert kernels read it through `slot_map`.
        /// `w_offset` / `s_offset`: where slot 0's codes and scales start in `weight` / `scales` (a cached pool's slot
        /// holds all three projections, as the checkpoint stores them).
        /// `q2`: the codes are the cache's 2-bit ones (TF_QWEN4_EXPERT_Q2, expert_q2.zig), not NVFP4's.
        pub const Pool = struct { weight: B.Buffer, scales: B.Buffer, globals: B.Buffer, n: usize, k: usize, w_stride: usize, s_stride: usize, filled: usize = 0, host_globals: []f32, w_offset: usize = 0, s_offset: usize = 0, q2: bool = false };
        a: std.mem.Allocator,
        storage: std.heap.ArenaAllocator,
        backend: *B,
        reader: *Reader,
        c: *const cfg.Config,
        matrices: std.StringHashMapUnmanaged(Matrix) = .empty,
        pools: std.StringHashMapUnmanaged(Pool) = .empty,
        /// experts + 1 entries: expert e is pool slot e, and the route's sentinel id (= experts) is unmapped.
        slot_map: ?B.Buffer = null,
        slot_map_counted: bool = false,
        /// TF_QWEN4_EXPERT_CACHE_MB: the routed experts are cataloged, not placed; `expert_cache` streams them into
        /// a bounded slot pool whose buffers the pools then name and whose map is the slot map (layer-strided).
        cache_budget: ?u64 = null,
        expert_cache: if (cacheable) ?*Cache else ?*anyopaque = null,
        vectors: std.StringHashMapUnmanaged(B.Buffer) = .empty,
        allocations: std.ArrayList(B.Buffer) = .empty,
        dummy: B.Buffer = undefined,
        bytes: u64 = 0,
        dry: bool = true,
        q8_bytes: u64 = 0,
        q8_matrices: usize = 0,
        q4_matrices: usize = 0,
        /// TF_QWEN4_RESIDENT_Q8_FILE on a backend that can wrap mapped pages: the 8-bit matrices are not placed
        /// bytes (resident_file.zig), so they are not counted either.
        q8_file: bool = false,
        q8_store: ?rf.Store = null,
        q8_stale: bool = false,
        /// TF_QWEN4_RESIDENT_Q8_MAP=0: the file is read into placed buffers (counted), not mapped.
        q8_copy: bool = false,
        pub const wraps = @hasDecl(B, "wrap");
        fn cacheBudget() !?u64 {
            if (comptime !cacheable) return null;
            return @import("expert_cache.zig").budget();
        }
        pub fn measure(a: std.mem.Allocator, reader: *Reader, c: *const cfg.Config, problem: *cfg.Problem) !u64 {
            var out: Self = .{ .a = a, .storage = .init(a), .backend = undefined, .reader = reader, .c = c, .cache_budget = try cacheBudget(), .q8_file = wraps and rf.configured(), .q8_copy = rf.copies() };
            defer out.storage.deinit();
            try out.addBytes(4);
            try schema.walk(c, reader.namespace, &out, problem);
            try out.openCache();
            return out.bytes;
        }
        pub fn open(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, budget: u64, problem: *cfg.Problem) !Self {
            var out: Self = .{ .a = a, .storage = .init(a), .backend = backend, .reader = reader, .c = c, .cache_budget = try cacheBudget(), .q8_file = wraps and rf.configured(), .q8_copy = rf.copies() };
            errdefer out.drop();
            if (out.q8_file) {
                const dir = std.fs.path.dirname(reader.checkpoint.files.items[0].path) orelse ".";
                out.q8_store = try rf.Store.open(a, (try rf.path(a, dir, residentBits("") == 4)).?);
            }
            // The whole path is counted before the first device allocation, including widened scalar vectors.
            try out.addBytes(4);
            try schema.walk(c, reader.namespace, &out, problem);
            try out.openCache();
            if (out.bytes > budget) return error.Qwen4WeightsDoNotFit;
            // The dry walk has looked every 8-bit matrix up in the file: one missing or from another checkpoint
            // and the file is written anew.
            if (out.q8_stale) try out.q8_store.?.rewrite();
            const expected = out.bytes;
            out.bytes = 0;
            out.dry = false;
            out.pools = .empty;
            out.slot_map_counted = false;
            out.dummy = try out.put(&.{ 0, 0, 0, 0 });
            try schema.walk(c, reader.namespace, &out, problem);
            try out.openCache();
            if (out.bytes != expected) return error.Qwen4PlacementChanged;
            var mapped: u64 = 0;
            var wrote = false;
            if (out.q8_store) |*store| {
                wrote = store.writing;
                try store.finish();
                mapped = store.mapped;
            }
            if (out.q8_matrices > 0) std.debug.print("QWEN4_RESIDENT_Q8 matrices={d} four_bit={d} q8_mb={d:.1} placed_mb={d:.1} mapped_mb={d:.1} file={s}\n", .{ out.q8_matrices, out.q4_matrices, @as(f64, @floatFromInt(out.q8_bytes)) / (1 << 20), @as(f64, @floatFromInt(out.bytes)) / (1 << 20), @as(f64, @floatFromInt(mapped)) / (1 << 20), if (!out.q8_file) "off" else if (wrote) "written" else if (out.q8_copy) "copied" else "read" });
            return out;
        }
        fn layerPool(self: *Self, layer: usize, projection: []const u8) !*Pool {
            var kb: [320]u8 = undefined;
            const key = try std.fmt.bufPrint(&kb, "{s}layers.{d}.mlp.experts.{s}", .{ self.reader.namespace.prefix(), layer, projection });
            return self.pools.getPtr(key) orelse error.Qwen4ExpertPool;
        }
        /// After the walk has cataloged every pool: the slot slabs and the layer-strided map, counted like any
        /// placement; when not dry, the cache over them, and every pool naming the shared slabs.
        fn openCache(self: *Self) !void {
            if (comptime !cacheable) return;
            const requested = self.cache_budget orelse return;
            const ec = @import("expert_cache.zig");
            const c = self.c;
            if (!c.routed() or self.pools.count() == 0) return;
            // One slot holds an expert's three projections' codes (one slab) and scales (another), laid out as the
            // checkpoint stores them, so a miss is two reads; the global scales come from the host table.
            var strides: [ec.components]usize = .{ 0, 0 };
            for (ec.projections) |projection| {
                const first = try self.layerPool(0, projection);
                strides[0] += first.w_stride;
                strides[1] += first.s_stride;
            }
            // With a drafting head whose experts come at 4 bit (mtp_experts.zig), those are one more layer of keys
            // in the same slots.
            const head = @import("mtp_gpu.zig").on() and @import("mtp_experts.zig").attach(self.reader, c) == .attached;
            // TF_QWEN4_EXPERT_Q2 (fast mode): a slot's codes at 2 bits a weight, half the bytes
            const q2 = @import("expert_env.zig").q2();
            const q2_shift: u1 = @intFromBool(q2);
            if (q2) {
                if (strides[0] % 2 != 0) return error.Qwen4ExpertQ2Layout;
                strides[0] /= 2;
            }
            const layers = c.layers + @intFromBool(head);
            const plan = try ec.plan(requested, strides, layers, c.experts, c.top_k);
            var buffers: [ec.components]B.Buffer = undefined;
            for (&buffers, strides) |*buffer, stride| buffer.* = try self.allocate(try std.math.mul(usize, plan.slots, stride));
            var globals: [ec.projections.len]B.Buffer = undefined;
            for (&globals) |*buffer| buffer.* = try self.allocate(try std.math.mul(usize, plan.slots, 4));
            const map = try self.allocate(ec.mapBytes(layers, c.experts));
            if (self.dry) return;
            const cache = try Cache.open(self.a, &self.reader.checkpoint, self.reader.namespace.prefix(), c.layers, c.experts, c.top_k, plan, buffers, globals, map, if (head) @import("mtp_experts.zig").stem else null, q2);
            self.expert_cache = cache;
            self.slot_map = map;
            for (0..c.layers) |layer| for (ec.projections, 0..) |projection, p| {
                const pp = try self.layerPool(layer, projection);
                if (pp.w_stride != cache.layout.w_len[p] or pp.s_stride != cache.layout.s_len[p] or pp.host_globals.len != c.experts) return error.Qwen4ExpertPool;
                try cache.setGlobals(layer, p, pp.host_globals);
                pp.weight = buffers[0];
                pp.w_offset = cache.layout.w_off[p] >> q2_shift;
                pp.q2 = q2;
                pp.w_stride = strides[0];
                pp.scales = buffers[1];
                pp.s_offset = cache.layout.s_off[p];
                pp.s_stride = strides[1];
                pp.globals = globals[p];
            };
        }
        fn addBytes(self: *Self, len: usize) !void {
            self.bytes = try std.math.add(u64, self.bytes, try B.allocationBytes(len));
        }
        fn put(self: *Self, bytes: []const u8) !B.Buffer {
            try self.addBytes(bytes.len);
            const buffer = try self.backend.upload(bytes);
            errdefer self.backend.release(buffer);
            try self.allocations.append(self.a, buffer);
            return buffer;
        }
        fn allocate(self: *Self, n: usize) !B.Buffer {
            try self.addBytes(n);
            if (self.dry) return undefined;
            const buffer = try self.backend.allocate(n);
            errdefer self.backend.release(buffer);
            try self.allocations.append(self.a, buffer);
            return buffer;
        }
        /// TF_QWEN4_RESIDENT_Q8=1 (opt-in, off by default): large BF16 matrices (the output head, the linear-attention
        /// and attention projections, the hyper-connection mixes, ...) are stored as 8-bit affine codes with a BF16
        /// scale and bias per 64 weights (the existing mlx8 projection layout), quantized once at load. The router
        /// and the shared-expert gate keep BF16 (the fp32 router kernel reads BF16). Not bit-exact with BF16.
        fn residentQ8() bool {
            const v = std.c.getenv("TF_QWEN4_RESIDENT_Q8") orelse return false;
            return std.mem.eql(u8, std.mem.span(v), "1");
        }
        /// TF_QWEN4_RESIDENT_Q4=1 (opt-in, with TF_QWEN4_RESIDENT_Q8=1): the same matrices as 4-bit codes (the mlx4
        /// layout, 15 steps between a group's least and greatest weight), half the bytes of the 8-bit ones.
        /// TF_QWEN4_RESIDENT_Q4_KEEP8 names the exceptions: a comma-separated list, a matrix whose name contains
        /// one of the entries stays 8-bit. Not bit-exact with the 8-bit matrices.
        fn residentBits(name: []const u8) u8 {
            const v = std.c.getenv("TF_QWEN4_RESIDENT_Q4") orelse return 8;
            if (!std.mem.eql(u8, std.mem.span(v), "1")) return 8;
            const keep = std.mem.span(std.c.getenv("TF_QWEN4_RESIDENT_Q4_KEEP8") orelse return 4);
            var it = std.mem.tokenizeScalar(u8, keep, ',');
            while (it.next()) |part| if (std.mem.indexOf(u8, name, part) != null) return 8;
            return 4;
        }
        /// TF_QWEN4_RESIDENT_Q8_STEPS=N (a quality experiment, 1..255): the 8-bit matrices use only codes 0..N, so
        /// 63 has the rounding of 6-bit codes and 31 of 5-bit ones while the bytes and the kernels stay 8-bit.
        fn q8Steps() f32 {
            const v = std.c.getenv("TF_QWEN4_RESIDENT_Q8_STEPS") orelse return 255;
            return @floatFromInt(std.math.clamp(std.fmt.parseInt(u32, std.mem.span(v), 10) catch 255, 1, 255));
        }
        const q8_group = 64;
        const q8_min_weights = 1 << 20;
        fn q8Eligible(name: []const u8, want: schema.Want) bool {
            if (want.role != .matrix and want.role != .embedding) return false;
            if (want.recipe.format != .bf16 or want.shape.dims[1] % q8_group != 0) return false;
            if (want.shape.dims[0] * want.shape.dims[1] < q8_min_weights) return false;
            if (std.mem.endsWith(u8, name, ".mlp.gate") or std.mem.endsWith(u8, name, ".mlp.shared_expert_gate")) return false;
            return residentQ8();
        }
        fn bf16Bits(v: f32) u16 {
            const u: u32 = @bitCast(v);
            return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
        }
        fn fromBf16(h: u16) f32 {
            return @bitCast(@as(u32, h) << 16);
        }
        /// One row-major BF16 matrix to codes, scales and biases (group-major per row, as the mlx8 kernels read).
        pub fn quantizeQ8(src: []const u8, codes: []u8, scales: []u16, biases: []u16) void {
            quantize(8, src, codes, scales, biases);
        }
        /// The same with `bits` per code (8, or 4: two codes a byte, the first in the low half, the mlx4 layout).
        pub fn quantize(bits: u8, src: []const u8, codes: []u8, scales: []u16, biases: []u16) void {
            const groups = scales.len;
            const top: f32 = if (bits == 4) 15 else q8Steps();
            if (bits == 4) @memset(codes, 0);
            for (0..groups) |g| {
                const w = src[g * q8_group * 2 ..][0 .. q8_group * 2];
                var lo: f32 = std.math.inf(f32);
                var hi: f32 = -std.math.inf(f32);
                for (0..q8_group) |i| {
                    const v = fromBf16(std.mem.readInt(u16, w[2 * i ..][0..2], .little));
                    lo = @min(lo, v);
                    hi = @max(hi, v);
                }
                // The codes are fit to the stored (BF16-rounded) bias and scale the kernel will read.
                const bias_bits = bf16Bits(lo);
                const bias = fromBf16(bias_bits);
                const scale_bits = bf16Bits(@max(hi - bias, 0) / top);
                const scale = fromBf16(scale_bits);
                scales[g] = scale_bits;
                biases[g] = bias_bits;
                for (0..q8_group) |i| {
                    const v = fromBf16(std.mem.readInt(u16, w[2 * i ..][0..2], .little));
                    const q = if (scale > 0) @round((v - bias) / scale) else 0;
                    const code: u8 = @intFromFloat(std.math.clamp(q, 0, top));
                    const at = g * q8_group + i;
                    if (bits == 4) codes[at / 2] |= code << @as(u3, @intCast((at % 2) * 4)) else codes[at] = code;
                }
            }
        }
        fn takeQ8(self: *Self, name: []const u8, want: schema.Want) !void {
            const n = want.shape.dims[0];
            const k = want.shape.dims[1];
            const count = n * k;
            const groups = count / q8_group;
            const bits = residentBits(name);
            const code_bytes = count * bits / 8;
            const p: wo.Params = .{ .rows = 1, .n = @intCast(n), .k = @intCast(k), .format = if (bits == 4) .mlx4 else .mlx8, .group = q8_group, .scale_kind = .bf16 };
            _ = try wo.validate(p);
            if (comptime wraps) if (self.q8_file) return self.mapQ8(name, p, count, groups);
            if (self.dry) {
                try self.addBytes(code_bytes);
                try self.addBytes(groups * 2);
                try self.addBytes(groups * 2);
                return;
            }
            const t = try self.tensor(name, "weight");
            if (t.dtype != .bf16 or t.bytes.len != count * 2) return error.Qwen4Q8Source;
            const codes = try self.a.alloc(u8, code_bytes);
            defer self.a.free(codes);
            const scales = try self.a.alloc(u16, groups);
            defer self.a.free(scales);
            const biases = try self.a.alloc(u16, groups);
            defer self.a.free(biases);
            quantize(bits, t.bytes, codes, scales, biases);
            const weight = try self.put(codes);
            const scale = try self.put(std.mem.sliceAsBytes(scales));
            const bias = try self.put(std.mem.sliceAsBytes(biases));
            self.q8_bytes += code_bytes + 4 * groups;
            self.q8_matrices += 1;
            if (bits == 4) self.q4_matrices += 1;
            try self.matrices.put(self.storage.allocator(), try self.storage.allocator().dupe(u8, name), .{ .weight = weight, .scales = scale, .biases = bias, .params = p });
        }
        /// The 8-bit matrix through the resident file: mapped when the file has it, else quantized, written and
        /// then mapped, so the device reads file pages in either case.
        fn mapQ8(self: *Self, name: []const u8, p: wo.Params, count: usize, groups: usize) !void {
            const t = try self.tensor(name, "weight");
            if (t.dtype != .bf16 or t.bytes.len != count * 2) return error.Qwen4Q8Source;
            // The check reads only the source's edges, so a load from the file pages in almost none of it.
            const bits: u8 = if (p.format == .mlx4) 4 else 8;
            const code_bytes = count * bits / 8;
            var h = std.hash.Wyhash.init(q8_group + @as(u64, if (bits == 4) 4 else (255 - @as(u64, @intFromFloat(q8Steps()))) << 8));
            h.update(name);
            h.update(std.mem.asBytes(&[_]u64{ @intCast(p.n), @intCast(p.k), t.bytes.len }));
            const edge = @min(t.bytes.len, 4096);
            h.update(t.bytes[0..edge]);
            h.update(t.bytes[t.bytes.len - edge ..]);
            const check = h.final();
            if (self.dry and self.q8_copy) {
                try self.addBytes(code_bytes);
                try self.addBytes(groups * 2);
                try self.addBytes(groups * 2);
            }
            const store = if (self.q8_store) |*s| s else return; // measure(): no file is opened
            const found = store.find(name, check);
            if (self.dry) {
                if (found == null) self.q8_stale = true;
                return;
            }
            const e = found orelse blk: {
                const codes = try self.a.alloc(u8, code_bytes);
                defer self.a.free(codes);
                const scales = try self.a.alloc(u16, groups);
                defer self.a.free(scales);
                const biases = try self.a.alloc(u16, groups);
                defer self.a.free(biases);
                quantize(bits, t.bytes, codes, scales, biases);
                break :blk try store.add(name, check, .{ codes, std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(biases) });
            };
            if (e.parts[0].len != code_bytes or e.parts[1].len != groups * 2 or e.parts[2].len != groups * 2) return error.Qwen4ResidentFile;
            var buffers: [rf.parts]B.Buffer = undefined;
            for (&buffers, e.parts) |*buffer, part| {
                if (self.q8_copy) {
                    buffer.* = try self.allocate(@intCast(part.len));
                    try store.readPart(part, buffer.contents()[0..@intCast(part.len)]);
                    continue;
                }
                buffer.* = try self.backend.wrap(try store.map(part));
                errdefer self.backend.release(buffer.*);
                try self.allocations.append(self.a, buffer.*);
            }
            self.q8_bytes += code_bytes + 4 * groups;
            self.q8_matrices += 1;
            if (bits == 4) self.q4_matrices += 1;
            try self.matrices.put(self.storage.allocator(), try self.storage.allocator().dupe(u8, name), .{ .weight = buffers[0], .scales = buffers[1], .biases = buffers[2], .params = p });
        }
        fn poolEnabled() bool {
            const v = std.c.getenv("TF_QWEN4_EXPERT_POOL") orelse return true;
            return !std.mem.eql(u8, std.mem.span(v), "0");
        }
        /// A routed layer's NVFP4 expert projection goes into its pool instead of a buffer of its own.
        fn pooled(self: *Self, name: []const u8, want: schema.Want) !bool {
            const c = self.c;
            if (!c.routed() or want.role != .matrix or want.recipe.format != .nvfp4 or !poolEnabled()) return false;
            const at = std.mem.indexOf(u8, name, ".mlp.experts.") orelse return false;
            const rest = name[at + ".mlp.experts.".len ..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
            const e = std.fmt.parseInt(usize, rest[0..dot], 10) catch return false;
            const count = c.experts;
            if (e >= count) return error.Qwen4ExpertPool;
            const mem = self.storage.allocator();
            var kb: [320]u8 = undefined;
            const key = try std.fmt.bufPrint(&kb, "{s}.mlp.experts.{s}", .{ name[0..at], rest[dot + 1 ..] });
            if (self.cache_budget != null) {
                // Cataloged only: no expert byte is read or mapped here (lengths from the header), no slot is placed.
                // The 4-byte global scales are kept on the host (the cache writes a slot's own at each demand).
                const w_len = try self.extent(name, "weight");
                const s_len = try self.extent(name, "weight_scale");
                if (e == 0) {
                    if (self.pools.contains(key)) return error.Qwen4ExpertPool;
                    try self.pools.put(mem, try mem.dupe(u8, key), .{ .weight = undefined, .scales = undefined, .globals = undefined, .n = want.shape.dims[0], .k = want.shape.dims[1], .w_stride = w_len, .s_stride = s_len, .host_globals = if (self.dry) &.{} else try mem.alloc(f32, count) });
                }
                const pool_ = self.pools.getPtr(key) orelse return error.Qwen4ExpertPool;
                if (pool_.filled != e or w_len != pool_.w_stride or s_len != pool_.s_stride or try self.extent(name, "weight_scale_2") != 4 or want.shape.dims[0] != pool_.n or want.shape.dims[1] != pool_.k) return error.Qwen4ExpertPool;
                if (!self.dry) {
                    var gb: [320]u8 = undefined;
                    var g: [4]u8 = undefined;
                    const gs = try self.reader.slice(try std.fmt.bufPrint(&gb, "{s}.weight_scale_2", .{name}), 0, 4, &g);
                    pool_.host_globals[e] = @bitCast(std.mem.readInt(u32, gs[0..4], .little));
                    if (!std.math.isFinite(pool_.host_globals[e])) return error.Qwen4ExpertPool;
                }
                pool_.filled += 1;
                return true;
            }
            const w = try self.tensor(name, "weight");
            const sc = try self.tensor(name, "weight_scale");
            const gs = try self.tensor(name, "weight_scale_2");
            if (!self.slot_map_counted) {
                self.slot_map_counted = true;
                const map = try self.allocate((count + 1) * 4);
                if (!self.dry) {
                    const ids = try mem.alloc(u32, count + 1);
                    for (ids, 0..) |*v, i| v.* = if (i < count) @intCast(i) else 0xffff_ffff;
                    try self.backend.fill(map, 0, std.mem.sliceAsBytes(ids));
                    self.slot_map = map;
                }
            }
            if (e == 0) {
                if (self.pools.contains(key)) return error.Qwen4ExpertPool;
                const pool: Pool = .{
                    .weight = try self.allocate(try std.math.mul(usize, w.bytes.len, count)),
                    .scales = try self.allocate(try std.math.mul(usize, sc.bytes.len, count)),
                    .globals = try self.allocate(count * 4),
                    .n = want.shape.dims[0],
                    .k = want.shape.dims[1],
                    .w_stride = w.bytes.len,
                    .s_stride = sc.bytes.len,
                    .host_globals = try mem.alloc(f32, count),
                };
                try self.pools.put(mem, try mem.dupe(u8, key), pool);
            }
            const pool = self.pools.getPtr(key) orelse return error.Qwen4ExpertPool;
            if (pool.filled != e or w.bytes.len != pool.w_stride or sc.bytes.len != pool.s_stride or want.shape.dims[0] != pool.n or want.shape.dims[1] != pool.k) return error.Qwen4ExpertPool;
            pool.host_globals[e] = @bitCast(std.mem.readInt(u32, gs.bytes[0..4], .little));
            if (!std.math.isFinite(pool.host_globals[e])) return error.Qwen4ExpertPool;
            if (!self.dry) {
                try self.backend.fill(pool.weight, e * pool.w_stride, w.bytes);
                try self.backend.fill(pool.scales, e * pool.s_stride, sc.bytes);
            }
            pool.filled += 1;
            if (pool.filled == count and !self.dry) try self.backend.fill(pool.globals, 0, std.mem.sliceAsBytes(pool.host_globals));
            return true;
        }
        /// A tensor's byte length from the header (nothing mapped or read).
        fn extent(self: *Self, name: []const u8, tail: []const u8) !usize {
            var buf: [320]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail });
            const e = self.reader.header.get(key) orelse {
                std.log.err("checkpoint has no tensor {s}", .{key});
                return error.MissingTensor;
            };
            return e.end - e.begin;
        }
        fn tensor(self: *Self, name: []const u8, tail: []const u8) !st.Tensor {
            var buf: [320]u8 = undefined;
            return self.reader.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail }));
        }
        fn raw(self: *Self, name: []const u8, tail: []const u8) !B.Buffer {
            const t = try self.tensor(name, tail);
            if (self.dry) {
                try self.addBytes(t.bytes.len);
                return undefined;
            }
            return self.put(t.bytes);
        }
        pub fn take(self: *Self, name: []const u8, want: schema.Want) !void {
            // A lazily mapped checkpoint keeps no tensor mapped past its placement (everything here is copied).
            defer if (self.reader.lazy) self.reader.checkpoint.unmapLazy();
            return self.place(name, want);
        }
        fn place(self: *Self, name: []const u8, want: schema.Want) !void {
            if (want.role == .integer_vector) return;
            if (want.role == .embedding and !(self.c.tie_embeddings and std.mem.endsWith(u8, name, "embed_tokens"))) return;
            const mem = self.storage.allocator();
            if (want.role != .matrix and want.role != .embedding) {
                const t = try self.reader.get(name);
                const count = t.bytes.len / t.dtype.size();
                const bytes = try std.math.mul(usize, count, 4);
                if (self.dry) return self.addBytes(bytes);
                const widened = try mem.alloc(f32, count);
                for (widened, 0..) |*v, i| v.* = switch (t.dtype) {
                    .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16),
                    .f32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little)),
                    else => return error.Qwen4VectorStorage,
                };
                // These HF names store gamma, while the shared native kernels read the prepared F32 multiplier.
                if (centeredNorm(name) and self.c.norm_weights == .hf_gamma) for (widened) |*v| {
                    v.* = 1 + v.*;
                };
                const key = try mem.dupe(u8, name);
                try self.vectors.put(mem, key, try self.put(std.mem.sliceAsBytes(widened)));
                return;
            }
            if (comptime @hasDecl(B, "fill")) if (try self.pooled(name, want)) return;
            if (q8Eligible(name, want)) return self.takeQ8(name, want);
            const recipe = want.recipe;
            const scale = switch (recipe.format) {
                .bf16 => self.dummy,
                .mlx4, .mlx8 => try self.raw(name, "scales"),
                .fp8 => self.dummy,
                .nvfp4 => try self.raw(name, "weight_scale"),
            };
            const biases = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.raw(name, "biases") else self.dummy;
            const weight = try self.raw(name, "weight");
            if (self.dry) return;
            const kind: wo.Scale = if (recipe.format == .mlx4 or recipe.format == .mlx8) switch ((try self.tensor(name, "scales")).dtype) {
                .bf16 => .bf16,
                .f16 => .f16,
                .f32 => .f32,
                else => return error.Qwen4ScaleStorage,
            } else .bf16;
            const global: f32 = if (recipe.format == .fp8 or recipe.format == .nvfp4) blk: {
                const t = try self.tensor(name, if (recipe.format == .fp8) "weight_scale" else "weight_scale_2");
                break :blk @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
            } else 1;
            const p: wo.Params = .{
                .rows = 1,
                .n = @intCast(want.shape.dims[0]),
                .k = @intCast(want.shape.dims[1]),
                .format = @fromBackingInt(@intCast(@backingInt(recipe.format))),
                .group = if (recipe.format == .mlx4 or recipe.format == .mlx8) @intCast(recipe.group) else 64,
                .scale_kind = kind,
                .global_scale = global,
            };
            _ = try wo.validate(p);
            try self.matrices.put(mem, try mem.dupe(u8, name), .{ .weight = weight, .scales = scale, .biases = biases, .params = p });
        }
        /// The checkpoint's row is a lookup, not a projection: only the selected row is decoded and staged.
        pub fn lookup(self: *Self, name: []const u8, row: usize, out: []u16, problem: *cfg.Problem) !void {
            // A sharded table (admission proved the blocks are in order and add up) is read from the shard holding
            // the row; the scales stay the table's own.
            // Shapes come from the header; only the selected row's bytes are taken (read, when lazily mapped).
            var id = row;
            var whole: [320]u8 = undefined;
            var buf: [320]u8 = undefined;
            const whole_name = try std.fmt.bufPrint(&whole, "{s}.weight", .{name});
            const w_name: []const u8, const w: st.Entry = if (self.reader.header.get(whole_name)) |e| .{ whole_name, e } else blk: {
                const first_name = try std.fmt.bufPrint(&buf, "{s}.shard_0.weight", .{name});
                const first = self.reader.header.get(first_name) orelse {
                    std.log.err("checkpoint has no tensor {s}", .{first_name});
                    return error.MissingTensor;
                };
                if (first.rank != 2 or first.shape[0] == 0) return error.Qwen4LookupShape;
                var shard = id / first.shape[0];
                id -= shard * first.shape[0];
                var n = try std.fmt.bufPrint(&buf, "{s}.shard_{d}.weight", .{ name, shard });
                var t = self.reader.header.get(n) orelse return error.TokenOutOfRange;
                // Uneven blocks: walk on from the guess until the row lands inside one.
                while (id >= t.shape[0]) {
                    id -= t.shape[0];
                    shard += 1;
                    n = try std.fmt.bufPrint(&buf, "{s}.shard_{d}.weight", .{ name, shard });
                    t = self.reader.header.get(n) orelse return error.TokenOutOfRange;
                }
                break :blk .{ n, t };
            };
            if (w.rank != 2) return error.Qwen4LookupShape;
            if (id >= w.shape[0]) return error.TokenOutOfRange;
            const recipe = try self.c.quant.of(name, problem);
            const width = out.len;
            const stored_width = switch (recipe.format) {
                .bf16, .fp8 => w.shape[1],
                .mlx4 => try std.math.mul(usize, w.shape[1], 8),
                .mlx8 => try std.math.mul(usize, w.shape[1], 4),
                .nvfp4 => try std.math.mul(usize, w.shape[1], 2),
            };
            if (width != stored_width) return error.Qwen4LookupShape;
            if (recipe.format == .bf16 and w.shape[1] != width) return error.Qwen4LookupShape;
            // The row's bytes: `row[x - base]` is the table's byte x.
            const row_bits: usize = switch (recipe.format) {
                .bf16 => 16,
                .fp8, .mlx8 => 8,
                .mlx4, .nvfp4 => 4,
            };
            const base = id * width * row_bits / 8;
            const row_len = (width * row_bits + 7) / 8;
            var row_buf: [16384]u8 = undefined;
            const heap_row = if (self.reader.lazy and row_len > row_buf.len) try self.a.alloc(u8, row_len) else null;
            defer if (heap_row) |h| self.a.free(h);
            const row_bytes = try self.reader.slice(w_name, base, row_len, heap_row orelse &row_buf);
            if (recipe.format == .bf16) {
                for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, row_bytes[2 * i ..][0..2], .little);
                return;
            }
            const bits: usize = if (recipe.format == .mlx4) 4 else 8;
            const s = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.tensor(name, "scales") else try self.tensor(name, "weight_scale");
            const b: ?st.Tensor = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.tensor(name, "biases") else null;
            const global: f32 = if (recipe.format == .fp8 or recipe.format == .nvfp4) blk: {
                const t = try self.tensor(name, if (recipe.format == .fp8) "weight_scale" else "weight_scale_2");
                break :blk @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
            } else 1;
            for (out, 0..) |*value, i| {
                const at = id * width + i;
                const decoded: f32 = switch (recipe.format) {
                    .bf16 => unreachable,
                    .mlx4, .mlx8 => blk: {
                        const code = (row_bytes[at * bits / 8 - base] >> @as(u3, @intCast((at * bits) % 8))) & (if (bits == 4) @as(u8, 15) else 255);
                        const g = id * (width / recipe.group) + i / recipe.group;
                        break :blk @mulAdd(f32, @floatFromInt(code), scalar(s, g), scalar(b.?, g));
                    },
                    .fp8 => @as(f32, @floatCast(quant.fp8.e4m3(row_bytes[at - base]))) * global,
                    .nvfp4 => blk: {
                        const code: u4 = @truncate(row_bytes[at / 2 - base] >> @as(u3, @intCast((at % 2) * 4)));
                        break :blk (@as(f32, @floatCast(quant.nvfp4.e2m1(code))) * @as(f32, @floatCast(quant.fp8.e4m3(s.bytes[id * (width / 16) + i / 16])))) * global;
                    },
                };
                value.* = quant.convert.bf16(decoded);
            }
        }
        /// A failed drain retains every allocation and mapping owner for a retry or explicit engine teardown.
        pub fn close(self: *Self) !void {
            try self.backend.drain();
            self.drop();
        }
        /// Only an owner that has proved completion, or has queued no work, may release the borrowed views.
        pub fn deinitDrained(self: *Self) void {
            self.drop();
        }
        fn drop(self: *Self) void {
            if (comptime cacheable) if (self.expert_cache) |cache| cache.close();
            for (self.allocations.items) |buffer| self.backend.release(buffer);
            self.allocations.deinit(self.a);
            if (self.q8_store) |*store| store.close();
            self.storage.deinit();
            self.* = undefined;
        }
    };
}
fn scalar(t: st.Tensor, at: usize) f32 {
    return switch (t.dtype) {
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * at ..][0..2], .little)) << 16),
        .f16 => @as(f16, @bitCast(std.mem.readInt(u16, t.bytes[2 * at ..][0..2], .little))),
        .f32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * at ..][0..4], .little)),
        else => unreachable,
    };
}
