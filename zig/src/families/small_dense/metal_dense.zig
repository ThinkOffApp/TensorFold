//! Small dense models on Metal, every weight resident on the GPU: Llama-architecture checkpoints (MiniCPM5-2B ships as
//! LlamaForCausalLM) and LFM3 (Lfm3ForCausalLM: short-conv, full- and sliding-attention layers with sandwich norms).
//!
//! The checkpoint's BF16 matrices are quantized while loading to 4-bit affine group-64 format (64 weights per group,
//! bf16 scale + bf16 bias, w = q * scale + bias, round to nearest). Norm weights stay f32, the embedding stays in the
//! safetensors file and its rows are read per token. Residual stream is f32; projections read bf16 activations.
//!
//! One forward call runs n tokens at positions pos..pos+n-1 (n <= CHUNK): 1 token through dn_q4_gemv, multi-token
//! chunks through dn_q4_gemm (4 tokens per weight read).
const std = @import("std");
const M = @import("metal");

const msl_source = @embedFile("small_dense.metal");

pub const CHUNK: u32 = 64;
const D: u32 = 128;
pub const MAX_LAYERS = 64;

pub const Arch = enum { llama, lfm3 };
pub const Kind = enum(u8) { full, sliding, conv };

pub const Config = struct {
    arch: Arch,
    hidden: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    inter: u32,
    vocab: u32,
    eps: f32,
    tie: bool,
    sandwich: bool = false,
    kinds: [MAX_LAYERS]Kind = @splat(.full),
    theta_full: f64,
    freqs_full: u32,
    theta_sliding: f64 = 10000.0,
    freqs_sliding: u32 = 0,
    window: u32 = 0,
    conv_l: u32 = 0,
    eos: [8]u32 = undefined,
    n_eos: u32 = 0,

    pub fn isEos(cfg: *const Config, id: u32) bool {
        for (cfg.eos[0..cfg.n_eos]) |e| if (e == id) return true;
        return false;
    }

    fn addEos(cfg: *Config, v: ?std.json.Value) void {
        const val = v orelse return;
        switch (val) {
            .integer => |i| cfg.addEosId(i),
            .array => |arr| for (arr.items) |item| if (item == .integer) cfg.addEosId(item.integer),
            else => {},
        }
    }

    fn addEosId(cfg: *Config, i: i64) void {
        if (i < 0 or i >= cfg.vocab or cfg.n_eos >= cfg.eos.len) return;
        const id: u32 = @intCast(i);
        if (cfg.isEos(id)) return;
        cfg.eos[cfg.n_eos] = id;
        cfg.n_eos += 1;
    }

    pub fn qkvRows(cfg: *const Config) u32 {
        return (cfg.heads + 2 * cfg.kv_heads) * cfg.head_dim + (if (cfg.arch == .lfm3) cfg.heads else 0);
    }
};

fn field(obj: std.json.ObjectMap, key: []const u8) !std.json.Value {
    return obj.get(key) orelse error.ConfigMissingField;
}

fn num(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.ConfigBadNumber,
    };
}

fn uint(obj: std.json.ObjectMap, key: []const u8) !u32 {
    const v = try field(obj, key);
    if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return error.ConfigBadNumber;
    return @intCast(v.integer);
}

fn uintOr(obj: std.json.ObjectMap, key: []const u8, default: u32) !u32 {
    if (obj.get(key) == null or obj.get(key).? == .null) return default;
    return uint(obj, key);
}

/// The architecture a config.json names, or null for a checkpoint this engine does not run.
pub fn archOf(root: std.json.Value) ?Arch {
    if (root != .object) return null;
    const arr = root.object.get("architectures") orelse return null;
    if (arr != .array or arr.array.items.len == 0 or arr.array.items[0] != .string) return null;
    const name = arr.array.items[0].string;
    if (std.mem.eql(u8, name, "LlamaForCausalLM")) return .llama;
    if (std.mem.eql(u8, name, "Lfm3ForCausalLM")) return .lfm3;
    return null;
}

/// Whether the model folder holds a checkpoint for this engine (config.json names Llama or LFM3).
pub fn isDenseModel(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const t = arena.allocator();
    const path = std.fs.path.join(t, &.{ dir, "config.json" }) catch return false;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, t, .limited(1 << 20)) catch return false;
    const root = std.json.parseFromSliceLeaky(std.json.Value, t, bytes, .{}) catch return false;
    return archOf(root) != null;
}

pub fn parseConfig(a: std.mem.Allocator, config_json: []const u8, generation_json: ?[]const u8) !Config {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const t = arena.allocator();
    const root = try std.json.parseFromSliceLeaky(std.json.Value, t, config_json, .{});
    const arch = archOf(root) orelse return error.NotADenseModel;
    const o = root.object;
    const hidden = try uint(o, "hidden_size");
    const heads = try uint(o, "num_attention_heads");
    var cfg = Config{
        .arch = arch,
        .hidden = hidden,
        .layers = try uint(o, "num_hidden_layers"),
        .heads = heads,
        .kv_heads = try uintOr(o, "num_key_value_heads", heads),
        .head_dim = try uintOr(o, "head_dim", hidden / heads),
        .inter = try uint(o, "intermediate_size"),
        .vocab = try uint(o, "vocab_size"),
        .eps = 1e-6,
        .tie = false,
        .theta_full = 10000.0,
        .freqs_full = 0,
    };
    if (cfg.layers > MAX_LAYERS) return error.TooManyLayers;
    if (cfg.head_dim != D) return error.UnsupportedHeadDim;
    if (cfg.heads % cfg.kv_heads != 0) return error.BadGqa;
    if (cfg.hidden % 128 != 0 or cfg.inter % 128 != 0) return error.UnsupportedWidth;
    if (o.get("tie_word_embeddings")) |v| if (v == .bool) {
        cfg.tie = v.bool;
    };
    switch (arch) {
        .llama => {
            cfg.eps = @floatCast(try num(o.get("rms_norm_eps") orelse .{ .float = 1e-6 }));
            cfg.theta_full = try num(o.get("rope_theta") orelse .{ .float = 10000.0 });
            cfg.freqs_full = D / 2;
            if (o.get("rope_scaling")) |v| if (v != .null) return error.UnsupportedRopeScaling;
            if (o.get("attention_bias")) |v| if (v == .bool and v.bool) return error.UnsupportedBias;
            if (o.get("mlp_bias")) |v| if (v == .bool and v.bool) return error.UnsupportedBias;
            if (o.get("hidden_act")) |v| if (v != .string or !std.mem.eql(u8, v.string, "silu")) return error.UnsupportedActivation;
            for (0..cfg.layers) |i| cfg.kinds[i] = .full;
        },
        .lfm3 => {
            cfg.eps = @floatCast(try num(o.get("norm_eps") orelse .{ .float = 1e-5 }));
            if (o.get("tie_word_embeddings") == null) cfg.tie = true;
            if (o.get("use_sandwich_norm")) |v| if (v == .bool) {
                cfg.sandwich = v.bool;
            };
            if (o.get("conv_bias")) |v| if (v == .bool and v.bool) return error.UnsupportedBias;
            cfg.conv_l = try uint(o, "conv_L_cache");
            if (cfg.conv_l < 2 or cfg.conv_l > 8) return error.UnsupportedConvWidth;
            cfg.window = try uintOr(o, "sliding_window", 0);
            const types = try field(o, "layer_types");
            if (types != .array or types.array.items.len != cfg.layers) return error.BadLayerTypes;
            for (types.array.items, 0..) |v, i| {
                if (v != .string) return error.BadLayerTypes;
                cfg.kinds[i] = if (std.mem.eql(u8, v.string, "conv")) .conv else if (std.mem.eql(u8, v.string, "full_attention")) .full else if (std.mem.eql(u8, v.string, "sliding_attention")) .sliding else return error.BadLayerTypes;
            }
            const rp = try field(o, "rope_parameters");
            if (rp != .object) return error.BadRope;
            for ([_][]const u8{ "full_attention", "sliding_attention" }, 0..) |key, which| {
                const p = rp.object.get(key) orelse continue;
                if (p != .object) return error.BadRope;
                if (p.object.get("rope_type")) |rt| if (rt != .string or !std.mem.eql(u8, rt.string, "default")) return error.UnsupportedRopeScaling;
                const theta = try num(try field(p.object, "rope_theta"));
                const partial = try num(p.object.get("partial_rotary_factor") orelse .{ .float = 1.0 });
                const freqs: u32 = @intFromFloat(@floor(partial * @as(f64, D)) / 2.0);
                if (which == 0) {
                    cfg.theta_full = theta;
                    cfg.freqs_full = @min(freqs, D / 2);
                } else {
                    cfg.theta_sliding = theta;
                    cfg.freqs_sliding = @min(freqs, D / 2);
                }
            }
        },
    }
    cfg.addEos(o.get("eos_token_id"));
    if (generation_json) |g| {
        if (std.json.parseFromSliceLeaky(std.json.Value, t, g, .{})) |groot| {
            if (groot == .object) cfg.addEos(groot.object.get("eos_token_id"));
        } else |_| {}
    }
    return cfg;
}

// ---------------------------------------------------------------- safetensors

const Dtype = enum { bf16, f16, f32 };

const TensorInfo = struct {
    file: u32,
    off: u64,
    nbytes: u64,
    dtype: Dtype,
    shape: [4]u64 = .{ 0, 0, 0, 0 },
    ndim: u8 = 0,

    fn elems(t: TensorInfo) u64 {
        var n: u64 = 1;
        for (t.shape[0..t.ndim]) |s| n *= s;
        return n;
    }
};

const Ckpt = struct {
    arena: std.heap.ArenaAllocator,
    fds: [32]c_int = @splat(-1),
    nfiles: u32 = 0,
    map: std.StringHashMapUnmanaged(TensorInfo) = .empty,

    fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8) !*Ckpt {
        const ck = try a.create(Ckpt);
        ck.* = .{ .arena = std.heap.ArenaAllocator.init(a) };
        errdefer ck.close(a);
        const t = ck.arena.allocator();
        var shards: std.ArrayList([]const u8) = .empty;
        const index_path = try std.fs.path.join(t, &.{ dir, "model.safetensors.index.json" });
        if (std.Io.Dir.cwd().readFileAlloc(io, index_path, t, .limited(64 << 20))) |bytes| {
            const root = try std.json.parseFromSliceLeaky(std.json.Value, t, bytes, .{});
            if (root != .object) return error.BadIndex;
            const wm = root.object.get("weight_map") orelse return error.BadIndex;
            if (wm != .object) return error.BadIndex;
            var it = wm.object.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.* != .string) return error.BadIndex;
                const name = e.value_ptr.string;
                var seen = false;
                for (shards.items) |s| if (std.mem.eql(u8, s, name)) {
                    seen = true;
                };
                if (!seen) try shards.append(t, name);
            }
        } else |_| {
            try shards.append(t, "model.safetensors");
        }
        if (shards.items.len > ck.fds.len) return error.TooManyShards;
        for (shards.items) |shard| {
            if (std.mem.indexOfScalar(u8, shard, '/') != null) return error.BadIndex;
            const path = try std.fs.path.joinZ(t, &.{ dir, shard });
            const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.ShardOpenFailed;
            const fi = ck.nfiles;
            ck.fds[fi] = fd;
            ck.nfiles += 1;
            var len_bytes: [8]u8 = undefined;
            try preadAll(fd, &len_bytes, 0);
            const hlen = std.mem.readInt(u64, &len_bytes, .little);
            if (hlen == 0 or hlen > 256 << 20) return error.BadSafetensors;
            const hdr = try t.alloc(u8, @intCast(hlen));
            try preadAll(fd, hdr, 8);
            const root = try std.json.parseFromSliceLeaky(std.json.Value, t, hdr, .{});
            if (root != .object) return error.BadSafetensors;
            var it = root.object.iterator();
            while (it.next()) |e| {
                if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
                const v = e.value_ptr.*;
                if (v != .object) return error.BadSafetensors;
                const dt = (v.object.get("dtype") orelse return error.BadSafetensors);
                const dtype: Dtype = if (dt == .string and std.mem.eql(u8, dt.string, "BF16")) .bf16 else if (dt == .string and std.mem.eql(u8, dt.string, "F16")) .f16 else if (dt == .string and std.mem.eql(u8, dt.string, "F32")) .f32 else continue;
                const shape = v.object.get("shape") orelse return error.BadSafetensors;
                const offs = v.object.get("data_offsets") orelse return error.BadSafetensors;
                if (shape != .array or offs != .array or offs.array.items.len != 2 or shape.array.items.len > 4) return error.BadSafetensors;
                var info = TensorInfo{ .file = fi, .off = 0, .nbytes = 0, .dtype = dtype };
                for (shape.array.items, 0..) |s, i| {
                    if (s != .integer or s.integer < 0) return error.BadSafetensors;
                    info.shape[i] = @intCast(s.integer);
                }
                info.ndim = @intCast(shape.array.items.len);
                if (offs.array.items[0] != .integer or offs.array.items[1] != .integer) return error.BadSafetensors;
                const b: u64 = @intCast(offs.array.items[0].integer);
                const e2: u64 = @intCast(offs.array.items[1].integer);
                if (e2 < b) return error.BadSafetensors;
                info.off = 8 + hlen + b;
                info.nbytes = e2 - b;
                const esz: u64 = if (dtype == .f32) 4 else 2;
                if (info.elems() * esz != info.nbytes) return error.BadSafetensors;
                try ck.map.put(t, try t.dupe(u8, e.key_ptr.*), info);
            }
        }
        return ck;
    }

    fn close(ck: *Ckpt, a: std.mem.Allocator) void {
        for (ck.fds[0..ck.nfiles]) |fd| if (fd >= 0) {
            _ = std.c.close(fd);
        };
        ck.arena.deinit();
        a.destroy(ck);
    }

    fn get(ck: *const Ckpt, name: []const u8) !TensorInfo {
        return ck.map.get(name) orelse {
            std.debug.print("METAL_DENSE missing tensor {s}\n", .{name});
            return error.MissingTensor;
        };
    }

    fn has(ck: *const Ckpt, name: []const u8) bool {
        return ck.map.contains(name);
    }

    fn read(ck: *const Ckpt, info: TensorInfo, from: u64, buf: []u8) !void {
        if (from + buf.len > info.nbytes) return error.ShortRead;
        try preadAll(ck.fds[info.file], buf, info.off + from);
    }
};

fn preadAll(fd: c_int, buf: []u8, off: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(off + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

// ---------------------------------------------------------------- Metal buffers & Q4 quantizer

pub fn bitsFromEnv() u32 {
    if (std.c.getenv("TF_DENSE_BITS")) |raw| {
        const v = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 8;
        if (v == 4 or v == 8) return v;
    }
    return 8;
}

pub fn groupSizeFromEnv(bits: u32) u32 {
    if (std.c.getenv("TF_DENSE_GROUP_SIZE")) |raw| {
        const v = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 64;
        if (v == 64 or v == 32 or v == 16) return v;
    }
    return if (bits == 8) 64 else 32;
}

const Q4Mat = struct {
    n: u32,
    k: u32,
    bits: u32,
    gs: u32,
    w: M.Buffer,
    s: M.Buffer,
    b: M.Buffer,

    fn alloc(dev: M.Device, n: u32, k: u32, bits: u32, gs: u32) !Q4Mat {
        const elems: usize = @as(usize, n) * k;
        const w_bytes = if (bits == 8) elems else elems / 2;
        const w = try dev.buffer(@max(w_bytes, 16), M.ResourceOptions.shared);
        errdefer w.deinit();
        const s = try dev.buffer(@max((elems / gs) * 2, 16), M.ResourceOptions.shared);
        errdefer s.deinit();
        const b = try dev.buffer(@max((elems / gs) * 2, 16), M.ResourceOptions.shared);
        return .{ .n = n, .k = k, .bits = bits, .gs = gs, .w = w, .s = s, .b = b };
    }

    fn deinit(m: Q4Mat) void {
        m.w.deinit();
        m.s.deinit();
        m.b.deinit();
    }
};

pub fn bf(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn roundBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

pub fn quantQ8Rows(raw: []const u8, w_out: []u8, sc_out: []u16, bi_out: []u16, rows: usize, k: usize, gs: usize) void {
    const ng = rows * (k / gs);
    for (0..ng) |g| {
        const base = g * gs;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        var vals: [64]f32 = undefined;
        for (0..gs) |i| {
            const v = bf(std.mem.readInt(u16, raw[(base + i) * 2 ..][0..2], .little));
            vals[i] = v;
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const span = hi - lo;
        const scale = if (span > 0) span / 255.0 else 0.0;
        const sc_bf = roundBf16(scale);
        const bi_bf = roundBf16(lo);
        sc_out[g] = sc_bf;
        bi_out[g] = bi_bf;
        const sc_f = bf(sc_bf);
        const bi_f = bf(bi_bf);
        const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
        for (0..gs) |i| {
            w_out[base + i] = @intFromFloat(@min(@max(@round((vals[i] - bi_f) * inv), 0.0), 255.0));
        }
    }
}

pub fn quantQ4Rows(raw: []const u8, w_out: []u8, sc_out: []u16, bi_out: []u16, rows: usize, k: usize, gs: usize) void {
    const ng = rows * (k / gs);
    for (0..ng) |g| {
        const base = g * gs;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        var vals: [64]f32 = undefined;
        for (0..gs) |i| {
            const v = bf(std.mem.readInt(u16, raw[(base + i) * 2 ..][0..2], .little));
            vals[i] = v;
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const span = hi - lo;
        const scale = if (span > 0) span / 15.0 else 0.0;
        const sc_bf = roundBf16(scale);
        const bi_bf = roundBf16(lo);
        sc_out[g] = sc_bf;
        bi_out[g] = bi_bf;
        const sc_f = bf(sc_bf);
        const bi_f = bf(bi_bf);
        const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
        var i: usize = 0;
        while (i < gs) : (i += 2) {
            const q0: u8 = @intFromFloat(@min(@max(@round((vals[i] - bi_f) * inv), 0.0), 15.0));
            const q1: u8 = @intFromFloat(@min(@max(@round((vals[i + 1] - bi_f) * inv), 0.0), 15.0));
            w_out[base / 2 + i / 2] = q0 | (q1 << 4);
        }
    }
}

const QJob = struct { src: TensorInfo, src_row: u32, rows: u32, dst: Q4Mat, dst_row: u32 };

const QPool = struct {
    ck: *const Ckpt,
    jobs: []const QJob,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),

    fn run(p: *QPool, scratch: []u8) void {
        while (true) {
            const i = p.next.fetchAdd(1, .monotonic);
            if (i >= p.jobs.len or p.failed.load(.monotonic)) return;
            const j = p.jobs[i];
            const k: usize = j.dst.k;
            const bytes = @as(usize, j.rows) * k * 2;
            p.ck.read(j.src, @as(u64, j.src_row) * k * 2, scratch[0..bytes]) catch {
                p.failed.store(true, .monotonic);
                return;
            };
            const gpr = k / j.dst.gs;
            const r0: usize = j.dst_row;
            const w_ptr = j.dst.w.contents();
            const s_sl = j.dst.s.slice(u16, @as(usize, j.dst.n) * gpr);
            const b_sl = j.dst.b.slice(u16, @as(usize, j.dst.n) * gpr);
            if (j.dst.bits == 8) {
                quantQ8Rows(
                    scratch[0..bytes],
                    w_ptr[r0 * k ..][0 .. j.rows * k],
                    s_sl[r0 * gpr ..][0 .. j.rows * gpr],
                    b_sl[r0 * gpr ..][0 .. j.rows * gpr],
                    j.rows,
                    k,
                    j.dst.gs,
                );
            } else {
                quantQ4Rows(
                    scratch[0..bytes],
                    w_ptr[r0 * (k / 2) ..][0 .. j.rows * (k / 2)],
                    s_sl[r0 * gpr ..][0 .. j.rows * gpr],
                    b_sl[r0 * gpr ..][0 .. j.rows * gpr],
                    j.rows,
                    k,
                    j.dst.gs,
                );
            }
        }
    }
};

const JOB_BYTES: usize = 4 << 20;

fn runJobs(a: std.mem.Allocator, ck: *const Ckpt, jobs: []const QJob) !void {
    var pool = QPool{ .ck = ck, .jobs = jobs };
    const ncpu = std.Thread.getCpuCount() catch 4;
    const nthreads: usize = @max(1, @min(ncpu, 8));
    const scratch = try a.alloc(u8, JOB_BYTES * nthreads);
    defer a.free(scratch);
    var threads: [8]?std.Thread = @splat(null);
    for (1..nthreads) |i| {
        threads[i] = std.Thread.spawn(.{}, QPool.run, .{ &pool, scratch[i * JOB_BYTES ..][0..JOB_BYTES] }) catch null;
    }
    pool.run(scratch[0..JOB_BYTES]);
    for (threads[1..nthreads]) |th| if (th) |t| t.join();
    if (pool.failed.load(.monotonic)) return error.ShortRead;
}

fn addJobs(a: std.mem.Allocator, jobs: *std.ArrayList(QJob), src: TensorInfo, dst: Q4Mat, dst_row: u32) !void {
    if (src.dtype != .bf16 or src.ndim != 2 or src.shape[1] != dst.k or dst_row + src.shape[0] > dst.n) {
        std.debug.print("METAL_DENSE bad matrix shape {any} dtype {s} for [{d}][{d}] at row {d}\n", .{ src.shape[0..src.ndim], @tagName(src.dtype), dst.n, dst.k, dst_row });
        return error.BadTensorShape;
    }
    const rows: u32 = @intCast(src.shape[0]);
    const per: u32 = @intCast(@max(1, JOB_BYTES / (@as(usize, dst.k) * 2)));
    var r: u32 = 0;
    while (r < rows) : (r += per) {
        try jobs.append(a, .{ .src = src, .src_row = r, .rows = @min(per, rows - r), .dst = dst, .dst_row = dst_row + r });
    }
}

fn loadF32Vec(a: std.mem.Allocator, dev: M.Device, ck: *const Ckpt, name: []const u8, expect: usize) !M.Buffer {
    const info = try ck.get(name);
    if (info.elems() != expect) return error.BadTensorShape;
    const raw = try a.alloc(u8, @intCast(info.nbytes));
    defer a.free(raw);
    try ck.read(info, 0, raw);
    const buf = try dev.buffer(@max(expect * 4, 16), M.ResourceOptions.shared);
    errdefer buf.deinit();
    const dst = buf.slice(f32, expect);
    switch (info.dtype) {
        .bf16 => for (0..expect) |i| {
            dst[i] = bf(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        },
        .f16 => for (0..expect) |i| {
            dst[i] = f16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        },
        .f32 => for (0..expect) |i| {
            dst[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        },
    }
    return buf;
}

fn loadF32Pair(a: std.mem.Allocator, dev: M.Device, ck: *const Ckpt, name_a: []const u8, name_b: []const u8, len: usize) !M.Buffer {
    const buf = try dev.buffer(@max(len * 2 * 4, 16), M.ResourceOptions.shared);
    errdefer buf.deinit();
    const dst = buf.slice(f32, len * 2);
    for ([_][]const u8{ name_a, name_b }, 0..) |name, which| {
        const info = try ck.get(name);
        if (info.elems() != len) return error.BadTensorShape;
        const raw = try a.alloc(u8, @intCast(info.nbytes));
        defer a.free(raw);
        try ck.read(info, 0, raw);
        const base = which * len;
        switch (info.dtype) {
            .bf16 => for (0..len) |i| {
                dst[base + i] = bf(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            },
            .f16 => for (0..len) |i| {
                dst[base + i] = f16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            },
            .f32 => for (0..len) |i| {
                dst[base + i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            },
        }
    }
    return buf;
}

fn buildRopeTable(dev: M.Device, max_ctx: u32, theta: f64, freqs: u32) !M.Buffer {
    const h2 = D / 2;
    const count: usize = @as(usize, max_ctx) * h2 * 2;
    const buf = try dev.buffer(@max(count * 4, 16), M.ResourceOptions.shared);
    const dst = buf.slice(f32, count);
    var inv: [h2]f32 = undefined;
    for (0..h2) |i| {
        if (i < freqs) {
            const exp_val = 2.0 * @as(f64, @floatFromInt(i)) / @as(f64, D);
            inv[i] = @floatCast(1.0 / std.math.pow(f64, theta, exp_val));
        } else {
            inv[i] = 0.0;
        }
    }
    for (0..max_ctx) |p| {
        const pf: f32 = @floatFromInt(p);
        for (0..h2) |i| {
            const ang: f64 = @floatCast(pf * inv[i]);
            const cs_bf = roundBf16(@floatCast(@cos(ang)));
            const sn_bf = roundBf16(@floatCast(@sin(ang)));
            dst[(p * h2 + i) * 2 + 0] = bf(cs_bf);
            dst[(p * h2 + i) * 2 + 1] = bf(sn_bf);
        }
    }
    return buf;
}

// ---------------------------------------------------------------- Kernel params

const Q4GemvParams = extern struct { n: u32, k: u32, gs: u32 };
const Q4GemmParams = extern struct { n: u32, k: u32, n_tok: u32, y_stride: u32, gs: u32 };
const NormParams = extern struct { n: u32, eps: f32, in_tok: u32 };
const ResidParams = extern struct { n: u32, eps: f32, mode: u32 };
const PrepParams = extern struct { nh: u32, nkv: u32, qkv_stride: u32, pos0: u32, qk_norm: u32, eps: f32 };
const AttnParams = extern struct { nh: u32, nkv: u32, pos0: u32, window: u32, scale: f32, qkv_stride: u32, gate_off: u32 };
const SwigluParams = extern struct { inter: u32 };
const ConvParams = extern struct { h: u32, n_tok: u32, l: u32 };

// ---------------------------------------------------------------- Engine

const Layer = struct {
    kind: Kind,
    op_norm: M.Buffer,
    ffn_norm: M.Buffer,
    post_op: ?M.Buffer = null,
    post_ffn: ?M.Buffer = null,
    mix_in: Q4Mat,
    mix_out: Q4Mat,
    ffn_gu: Q4Mat,
    ffn_dn: Q4Mat,
    // Attention only
    qk_norm: ?M.Buffer = null,
    k_cache: ?M.Buffer = null,
    v_cache: ?M.Buffer = null,
    // Conv only
    conv_w: ?M.Buffer = null,
    conv_st: ?M.Buffer = null,

    fn deinit(l: *Layer) void {
        l.op_norm.deinit();
        l.ffn_norm.deinit();
        if (l.post_op) |b| b.deinit();
        if (l.post_ffn) |b| b.deinit();
        l.mix_in.deinit();
        l.mix_out.deinit();
        l.ffn_gu.deinit();
        l.ffn_dn.deinit();
        if (l.qk_norm) |b| b.deinit();
        if (l.k_cache) |b| b.deinit();
        if (l.v_cache) |b| b.deinit();
        if (l.conv_w) |b| b.deinit();
        if (l.conv_st) |b| b.deinit();
    }
};

pub const MetalDense = struct {
    a: std.mem.Allocator,
    device: M.Device,
    queue: M.Queue,
    lib: M.Library,
    p_gemv: M.Pipeline,
    p_gemm: M.Pipeline,
    p_q8_gemv: M.Pipeline,
    p_q8_gemm: M.Pipeline,
    p_norm: M.Pipeline,
    p_resid: M.Pipeline,
    p_prep: M.Pipeline,
    p_attn: M.Pipeline,
    p_swiglu: M.Pipeline,
    p_conv: M.Pipeline,

    cfg: Config,
    bits: u32,
    group_size: u32,
    max_ctx: u32,
    ck: *Ckpt,
    embed: TensorInfo,
    layers: []Layer,
    final_norm: M.Buffer,
    lm_head: Q4Mat,
    rope_full: M.Buffer,
    rope_sliding: ?M.Buffer,
    dummy_buf: M.Buffer,

    // Scratch buffers
    r_buf: M.Buffer, // [CHUNK * H] f32 residual
    x_buf: M.Buffer, // [CHUNK * H] bf16 norm output / attn out
    qkv_buf: M.Buffer, // [CHUNK * max(qkvRows, 3*H)] bf16
    q_buf: M.Buffer, // [CHUNK * nh * D] f32
    o_buf: M.Buffer, // [CHUNK * H] bf16
    gu_buf: M.Buffer, // [CHUNK * 2 * I] bf16
    a_buf: M.Buffer, // [CHUNK * I] bf16
    logits_buf: M.Buffer, // [vocab] bf16
    row_tmp: []u8, // [H * 4] host scratch for pread embedding

    pos: u32 = 0,
    total_gpu_bytes: u64 = 0,

    pub fn open(a: std.mem.Allocator, io: std.Io, device: M.Device, queue: M.Queue, dir: []const u8, max_ctx_req: usize) !*MetalDense {
        const pool = M.objc.Pool.push();
        defer pool.pop();

        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ta = arena.allocator();

        const cfg_path = try std.fs.path.join(ta, &.{ dir, "config.json" });
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, ta, .limited(4 << 20));
        const gen_path = try std.fs.path.join(ta, &.{ dir, "generation_config.json" });
        const gen_bytes: ?[]const u8 = std.Io.Dir.cwd().readFileAlloc(io, gen_path, ta, .limited(1 << 20)) catch null;

        const cfg = try parseConfig(a, cfg_bytes, gen_bytes);
        const bits = bitsFromEnv();
        const gs = groupSizeFromEnv(bits);
        const max_ctx: u32 = @intCast(@max(256, max_ctx_req));

        const ck = try Ckpt.open(a, io, dir);
        errdefer ck.close(a);
        const embed = try ck.get("model.embed_tokens.weight");
        if (embed.ndim != 2 or embed.shape[0] != cfg.vocab or embed.shape[1] != cfg.hidden) return error.BadTensorShape;

        const lib = try M.Library.fromSource(device, msl_source, M.CompileOptions.mlx());
        errdefer lib.deinit();

        const p_gemv = try M.Pipeline.init(device, lib, "dn_q4_gemv", false);
        errdefer p_gemv.deinit();
        const p_gemm = try M.Pipeline.init(device, lib, "dn_q4_gemm", false);
        errdefer p_gemm.deinit();
        const p_q8_gemv = try M.Pipeline.init(device, lib, "dn_q8_gemv", false);
        errdefer p_q8_gemv.deinit();
        const p_q8_gemm = try M.Pipeline.init(device, lib, "dn_q8_gemm", false);
        errdefer p_q8_gemm.deinit();
        const p_norm = try M.Pipeline.init(device, lib, "dn_norm", false);
        errdefer p_norm.deinit();
        const p_resid = try M.Pipeline.init(device, lib, "dn_resid", false);
        errdefer p_resid.deinit();
        const p_prep = try M.Pipeline.init(device, lib, "dn_prep", false);
        errdefer p_prep.deinit();
        const p_attn = try M.Pipeline.init(device, lib, "dn_attn", false);
        errdefer p_attn.deinit();
        const p_swiglu = try M.Pipeline.init(device, lib, "dn_swiglu", false);
        errdefer p_swiglu.deinit();
        const p_conv = try M.Pipeline.init(device, lib, "dn_conv", false);
        errdefer p_conv.deinit();

        const layers = try a.alloc(Layer, cfg.layers);
        errdefer a.free(layers);
        var built_layers: usize = 0;
        errdefer for (layers[0..built_layers]) |*l| l.deinit();

        var jobs: std.ArrayList(QJob) = .empty;
        defer jobs.deinit(a);

        const llama = cfg.arch == .llama;
        const H = cfg.hidden;
        const I = cfg.inter;
        const qkv_rows = cfg.qkvRows();
        const kv_elems: usize = @as(usize, max_ctx) * cfg.kv_heads * D;

        var name_buf: [128]u8 = undefined;
        var name_buf2: [128]u8 = undefined;

        for (0..cfg.layers) |li| {
            const kind = cfg.kinds[li];
            const n1_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.{s}", .{ li, if (llama) "input_layernorm.weight" else "operator_norm.weight" });
            const op_norm = try loadF32Vec(a, device, ck, n1_name, H);
            errdefer op_norm.deinit();

            const n2_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.{s}", .{ li, if (llama) "post_attention_layernorm.weight" else "ffn_norm.weight" });
            const ffn_norm = try loadF32Vec(a, device, ck, n2_name, H);
            errdefer ffn_norm.deinit();

            var post_op: ?M.Buffer = null;
            errdefer if (post_op) |b| b.deinit();
            var post_ffn: ?M.Buffer = null;
            errdefer if (post_ffn) |b| b.deinit();
            if (cfg.sandwich) {
                const po_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.post_operator_norm.weight", .{li});
                post_op = try loadF32Vec(a, device, ck, po_name, H);
                const pf_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.post_ffn_norm.weight", .{li});
                post_ffn = try loadF32Vec(a, device, ck, pf_name, H);
            }

            const ffn_gu = try Q4Mat.alloc(device, 2 * I, H, bits, gs);
            errdefer ffn_gu.deinit();
            const ffn_dn = try Q4Mat.alloc(device, H, I, bits, gs);
            errdefer ffn_dn.deinit();

            const g_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.{s}", .{ li, if (llama) "mlp.gate_proj.weight" else "feed_forward.w1.weight" });
            try addJobs(a, &jobs, try ck.get(g_name), ffn_gu, 0);
            const u_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.{s}", .{ li, if (llama) "mlp.up_proj.weight" else "feed_forward.w3.weight" });
            try addJobs(a, &jobs, try ck.get(u_name), ffn_gu, I);
            const d_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.{s}", .{ li, if (llama) "mlp.down_proj.weight" else "feed_forward.w2.weight" });
            try addJobs(a, &jobs, try ck.get(d_name), ffn_dn, 0);

            if (kind == .conv) {
                const mix_in = try Q4Mat.alloc(device, 3 * H, H, bits, gs);
                errdefer mix_in.deinit();
                const mix_out = try Q4Mat.alloc(device, H, H, bits, gs);
                errdefer mix_out.deinit();

                const in_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.conv.in_proj.weight", .{li});
                try addJobs(a, &jobs, try ck.get(in_name), mix_in, 0);
                const out_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.conv.out_proj.weight", .{li});
                try addJobs(a, &jobs, try ck.get(out_name), mix_out, 0);

                const cw_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.conv.conv.weight", .{li});
                const conv_w = try loadF32Vec(a, device, ck, cw_name, @as(usize, H) * cfg.conv_l);
                errdefer conv_w.deinit();

                const st_bytes: usize = @as(usize, H) * (cfg.conv_l - 1) * 4;
                const conv_st = try device.buffer(@max(st_bytes, 16), M.ResourceOptions.shared);
                @memset(conv_st.contents()[0..st_bytes], 0);

                layers[li] = .{
                    .kind = kind,
                    .op_norm = op_norm,
                    .ffn_norm = ffn_norm,
                    .post_op = post_op,
                    .post_ffn = post_ffn,
                    .mix_in = mix_in,
                    .mix_out = mix_out,
                    .ffn_gu = ffn_gu,
                    .ffn_dn = ffn_dn,
                    .conv_w = conv_w,
                    .conv_st = conv_st,
                };
            } else {
                const mix_in = try Q4Mat.alloc(device, qkv_rows, H, bits, gs);
                errdefer mix_in.deinit();
                const mix_out = try Q4Mat.alloc(device, H, cfg.heads * D, bits, gs);
                errdefer mix_out.deinit();

                const q_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.q_proj.weight", .{li});
                try addJobs(a, &jobs, try ck.get(q_name), mix_in, 0);
                const k_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.k_proj.weight", .{li});
                try addJobs(a, &jobs, try ck.get(k_name), mix_in, cfg.heads * D);
                const v_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.v_proj.weight", .{li});
                try addJobs(a, &jobs, try ck.get(v_name), mix_in, (cfg.heads + cfg.kv_heads) * D);
                if (!llama) {
                    const gate_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.gate_proj.weight", .{li});
                    try addJobs(a, &jobs, try ck.get(gate_name), mix_in, (cfg.heads + 2 * cfg.kv_heads) * D);
                }
                const o_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.o_proj.weight", .{li});
                try addJobs(a, &jobs, try ck.get(o_name), mix_out, 0);

                var qk_norm: ?M.Buffer = null;
                errdefer if (qk_norm) |b| b.deinit();
                if (!llama) {
                    const qn = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.q_norm.weight", .{li});
                    const kn = try std.fmt.bufPrint(&name_buf2, "model.layers.{d}.self_attn.k_norm.weight", .{li});
                    qk_norm = try loadF32Pair(a, device, ck, qn, kn, D);
                }

                const k_cache = try device.buffer(@max(kv_elems * 2, 16), M.ResourceOptions.shared);
                errdefer k_cache.deinit();
                const v_cache = try device.buffer(@max(kv_elems * 2, 16), M.ResourceOptions.shared);

                layers[li] = .{
                    .kind = kind,
                    .op_norm = op_norm,
                    .ffn_norm = ffn_norm,
                    .post_op = post_op,
                    .post_ffn = post_ffn,
                    .mix_in = mix_in,
                    .mix_out = mix_out,
                    .ffn_gu = ffn_gu,
                    .ffn_dn = ffn_dn,
                    .qk_norm = qk_norm,
                    .k_cache = k_cache,
                    .v_cache = v_cache,
                };
            }
            built_layers += 1;
        }

        const final_name = if (llama) "model.norm.weight" else "model.embedding_norm.weight";
        const final_norm = try loadF32Vec(a, device, ck, final_name, H);
        errdefer final_norm.deinit();

        const lm_head = try Q4Mat.alloc(device, cfg.vocab, H, bits, gs);
        errdefer lm_head.deinit();
        const lm_name = if (!cfg.tie and ck.has("lm_head.weight")) "lm_head.weight" else "model.embed_tokens.weight";
        try addJobs(a, &jobs, try ck.get(lm_name), lm_head, 0);

        // Quantize all BF16 matrices in parallel into the resident Metal buffers.
        try runJobs(a, ck, jobs.items);

        const rope_full = try buildRopeTable(device, max_ctx, cfg.theta_full, cfg.freqs_full);
        errdefer rope_full.deinit();
        const rope_sliding: ?M.Buffer = if (!llama and cfg.freqs_sliding > 0) try buildRopeTable(device, max_ctx, cfg.theta_sliding, cfg.freqs_sliding) else null;
        errdefer if (rope_sliding) |b| b.deinit();

        const dummy_buf = try device.buffer(64, M.ResourceOptions.shared);
        errdefer dummy_buf.deinit();

        const qkv_max = @max(qkv_rows, 3 * H);
        const r_buf = try device.buffer(@as(usize, CHUNK) * H * 4, M.ResourceOptions.shared);
        errdefer r_buf.deinit();
        const x_buf = try device.buffer(@as(usize, CHUNK) * H * 2, M.ResourceOptions.shared);
        errdefer x_buf.deinit();
        const qkv_buf = try device.buffer(@as(usize, CHUNK) * qkv_max * 2, M.ResourceOptions.shared);
        errdefer qkv_buf.deinit();
        const q_buf = try device.buffer(@as(usize, CHUNK) * cfg.heads * D * 4, M.ResourceOptions.shared);
        errdefer q_buf.deinit();
        const o_buf = try device.buffer(@as(usize, CHUNK) * cfg.heads * D * 2, M.ResourceOptions.shared);
        errdefer o_buf.deinit();
        const gu_buf = try device.buffer(@as(usize, CHUNK) * 2 * I * 2, M.ResourceOptions.shared);
        errdefer gu_buf.deinit();
        const a_buf = try device.buffer(@as(usize, CHUNK) * I * 2, M.ResourceOptions.shared);
        errdefer a_buf.deinit();
        const logits_buf = try device.buffer(@as(usize, cfg.vocab) * 2, M.ResourceOptions.shared);
        errdefer logits_buf.deinit();

        const row_tmp = try a.alloc(u8, @as(usize, H) * 4);
        errdefer a.free(row_tmp);

        const self = try a.create(MetalDense);
        self.* = .{
            .a = a,
            .device = device,
            .queue = queue,
            .lib = lib,
            .p_gemv = p_gemv,
            .p_gemm = p_gemm,
            .p_q8_gemv = p_q8_gemv,
            .p_q8_gemm = p_q8_gemm,
            .p_norm = p_norm,
            .p_resid = p_resid,
            .p_prep = p_prep,
            .p_attn = p_attn,
            .p_swiglu = p_swiglu,
            .p_conv = p_conv,
            .cfg = cfg,
            .bits = bits,
            .group_size = gs,
            .max_ctx = max_ctx,
            .ck = ck,
            .embed = embed,
            .layers = layers,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .rope_full = rope_full,
            .rope_sliding = rope_sliding,
            .dummy_buf = dummy_buf,
            .r_buf = r_buf,
            .x_buf = x_buf,
            .qkv_buf = qkv_buf,
            .q_buf = q_buf,
            .o_buf = o_buf,
            .gu_buf = gu_buf,
            .a_buf = a_buf,
            .logits_buf = logits_buf,
            .row_tmp = row_tmp,
            .total_gpu_bytes = device.allocated(),
        };
        std.debug.print("METAL_DENSE opened arch={s} layers={d} H={d} I={d} nh={d} nkv={d} vocab={d} ctx={d} bits={d} gs={d} gpu_mb={d:.1}\n", .{
            @tagName(cfg.arch), cfg.layers, cfg.hidden, cfg.inter, cfg.heads, cfg.kv_heads, cfg.vocab, max_ctx, bits, gs,
            @as(f64, @floatFromInt(self.total_gpu_bytes)) / (1024.0 * 1024.0),
        });
        return self;
    }

    pub fn deinit(self: *MetalDense) void {
        self.a.free(self.row_tmp);
        self.logits_buf.deinit();
        self.a_buf.deinit();
        self.gu_buf.deinit();
        self.o_buf.deinit();
        self.q_buf.deinit();
        self.qkv_buf.deinit();
        self.x_buf.deinit();
        self.r_buf.deinit();
        self.dummy_buf.deinit();
        if (self.rope_sliding) |b| b.deinit();
        self.rope_full.deinit();
        self.lm_head.deinit();
        self.final_norm.deinit();
        for (self.layers) |*l| l.deinit();
        self.a.free(self.layers);
        self.ck.close(self.a);
        self.p_conv.deinit();
        self.p_swiglu.deinit();
        self.p_attn.deinit();
        self.p_prep.deinit();
        self.p_resid.deinit();
        self.p_norm.deinit();
        self.p_q8_gemm.deinit();
        self.p_q8_gemv.deinit();
        self.p_gemm.deinit();
        self.p_gemv.deinit();
        self.lib.deinit();
        self.a.destroy(self);
    }

    pub fn reset(self: *MetalDense) void {
        self.pos = 0;
        for (self.layers) |*l| {
            if (l.conv_st) |st| {
                const bytes: usize = @as(usize, self.cfg.hidden) * (self.cfg.conv_l - 1) * 4;
                @memset(st.contents()[0..bytes], 0);
            }
        }
    }

    fn encodeMatmul(self: *const MetalDense, enc: M.ComputeEncoder, mat: Q4Mat, x: M.Buffer, y: M.Buffer, n_tok: u32, y_stride: u32) void {
        if (n_tok == 1) {
            enc.setPipeline(if (mat.bits == 8) self.p_q8_gemv else self.p_gemv);
            enc.setBuffer(mat.w, 0, 0);
            enc.setBuffer(mat.s, 0, 1);
            enc.setBuffer(mat.b, 0, 2);
            enc.setBuffer(x, 0, 3);
            enc.setBuffer(y, 0, 4);
            enc.setValue(Q4GemvParams{ .n = mat.n, .k = mat.k, .gs = mat.gs }, 5);
            const rows_per_tg: u32 = if (mat.bits == 8) 8 else 4;
            enc.dispatchGroups(M.Size.of((mat.n + rows_per_tg - 1) / rows_per_tg, 1, 1), M.Size.of(128, 1, 1));
        } else {
            enc.setPipeline(if (mat.bits == 8) self.p_q8_gemm else self.p_gemm);
            enc.setBuffer(mat.w, 0, 0);
            enc.setBuffer(mat.s, 0, 1);
            enc.setBuffer(mat.b, 0, 2);
            enc.setBuffer(x, 0, 3);
            enc.setBuffer(y, 0, 4);
            enc.setValue(Q4GemmParams{ .n = mat.n, .k = mat.k, .n_tok = n_tok, .y_stride = y_stride, .gs = mat.gs }, 5);
            enc.dispatchGroups(M.Size.of((mat.n + 31) / 32, (n_tok + 31) / 32, 1), M.Size.of(128, 1, 1));
        }
    }

    /// Runs `tokens` (1 <= tokens.len <= CHUNK) at positions pos..pos+n-1.
    /// When `want_logits` is true, computes the final norm + lm_head for the last token in the chunk.
    pub fn forward(self: *MetalDense, tokens: []const u32, want_logits: bool) ![]const u16 {
        const n_tok: u32 = @intCast(tokens.len);
        if (n_tok == 0 or n_tok > CHUNK) return error.BadChunkSize;
        if (self.pos + n_tok > self.max_ctx) return error.ContextFull;

        const pool = M.objc.Pool.push();
        defer pool.pop();

        const H = self.cfg.hidden;
        const I = self.cfg.inter;
        const esz: usize = if (self.embed.dtype == .f32) 4 else 2;
        const row_bytes: usize = @as(usize, H) * esz;
        const r_dst = self.r_buf.slice(f32, @as(usize, n_tok) * H);

        for (tokens, 0..) |tok_id, ti| {
            if (tok_id >= self.cfg.vocab) return error.TokenOutOfRange;
            try self.ck.read(self.embed, @as(u64, tok_id) * row_bytes, self.row_tmp[0..row_bytes]);
            const base = ti * H;
            switch (self.embed.dtype) {
                .bf16 => for (0..H) |i| {
                    r_dst[base + i] = bf(std.mem.readInt(u16, self.row_tmp[i * 2 ..][0..2], .little));
                },
                .f16 => for (0..H) |i| {
                    r_dst[base + i] = f16ToF32(std.mem.readInt(u16, self.row_tmp[i * 2 ..][0..2], .little));
                },
                .f32 => for (0..H) |i| {
                    r_dst[base + i] = @bitCast(std.mem.readInt(u32, self.row_tmp[i * 4 ..][0..4], .little));
                },
            }
        }

        const cb = self.queue.commandBuffer();
        const enc = cb.compute(.serial);
        const pos0 = self.pos;
        const qkv_stride = self.cfg.qkvRows();
        const gate_off: u32 = if (self.cfg.arch == .lfm3) (self.cfg.heads + 2 * self.cfg.kv_heads) * D else 0xffffffff;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, D));

        for (self.layers) |*lay| {
            // Pre-operator norm: R -> X
            enc.setPipeline(self.p_norm);
            enc.setBuffer(self.r_buf, 0, 0);
            enc.setBuffer(lay.op_norm, 0, 1);
            enc.setBuffer(self.x_buf, 0, 2);
            enc.setValue(NormParams{ .n = H, .eps = self.cfg.eps, .in_tok = 0 }, 3);
            enc.dispatchGroups(M.Size.of(n_tok, 1, 1), M.Size.of(256, 1, 1));

            if (lay.kind == .conv) {
                // BCx = in_proj @ X -> qkv_buf
                self.encodeMatmul(enc, lay.mix_in, self.x_buf, self.qkv_buf, n_tok, 3 * H);
                // Short gated conv -> o_buf
                enc.setPipeline(self.p_conv);
                enc.setBuffer(self.qkv_buf, 0, 0);
                enc.setBuffer(lay.conv_w.?, 0, 1);
                enc.setBuffer(lay.conv_st.?, 0, 2);
                enc.setBuffer(self.o_buf, 0, 3);
                enc.setValue(ConvParams{ .h = H, .n_tok = n_tok, .l = self.cfg.conv_l }, 4);
                enc.dispatchGroups(M.Size.of((H + 63) / 64, 1, 1), M.Size.of(64, 1, 1));
                // out_proj @ o_buf -> x_buf
                self.encodeMatmul(enc, lay.mix_out, self.o_buf, self.x_buf, n_tok, H);
            } else {
                // QKV(+gate) = mix_in @ X -> qkv_buf
                self.encodeMatmul(enc, lay.mix_in, self.x_buf, self.qkv_buf, n_tok, qkv_stride);

                // Prep: qk_norm + RoPE + KV cache write
                const rope_buf = if (lay.kind == .sliding and self.rope_sliding != null) self.rope_sliding.? else self.rope_full;
                enc.setPipeline(self.p_prep);
                enc.setBuffer(self.qkv_buf, 0, 0);
                enc.setBuffer(self.q_buf, 0, 1);
                enc.setBuffer(lay.k_cache.?, 0, 2);
                enc.setBuffer(lay.v_cache.?, 0, 3);
                enc.setBuffer(rope_buf, 0, 4);
                enc.setBuffer(lay.qk_norm orelse self.dummy_buf, 0, 5);
                enc.setValue(PrepParams{
                    .nh = self.cfg.heads,
                    .nkv = self.cfg.kv_heads,
                    .qkv_stride = qkv_stride,
                    .pos0 = pos0,
                    .qk_norm = if (lay.qk_norm != null) 1 else 0,
                    .eps = self.cfg.eps,
                }, 6);
                enc.dispatchGroups(M.Size.of(self.cfg.heads + self.cfg.kv_heads, n_tok, 1), M.Size.of(64, 1, 1));

                // Causal GQA attention -> o_buf
                enc.setPipeline(self.p_attn);
                enc.setBuffer(self.q_buf, 0, 0);
                enc.setBuffer(lay.k_cache.?, 0, 1);
                enc.setBuffer(lay.v_cache.?, 0, 2);
                enc.setBuffer(self.qkv_buf, 0, 3);
                enc.setBuffer(self.o_buf, 0, 4);
                enc.setValue(AttnParams{
                    .nh = self.cfg.heads,
                    .nkv = self.cfg.kv_heads,
                    .pos0 = pos0,
                    .window = if (lay.kind == .sliding) self.cfg.window else 0,
                    .scale = attn_scale,
                    .qkv_stride = qkv_stride,
                    .gate_off = gate_off,
                }, 5);
                enc.dispatchGroups(M.Size.of(self.cfg.heads, n_tok, 1), M.Size.of(128, 1, 1));

                // o_proj @ o_buf -> x_buf
                self.encodeMatmul(enc, lay.mix_out, self.o_buf, self.x_buf, n_tok, H);
            }

            // Residual add (optional sandwich norm)
            enc.setPipeline(self.p_resid);
            enc.setBuffer(self.x_buf, 0, 0);
            enc.setBuffer(lay.post_op orelse self.dummy_buf, 0, 1);
            enc.setBuffer(self.r_buf, 0, 2);
            enc.setValue(ResidParams{ .n = H, .eps = self.cfg.eps, .mode = if (lay.post_op != null) 1 else 0 }, 3);
            enc.dispatchGroups(M.Size.of(n_tok, 1, 1), M.Size.of(256, 1, 1));

            // Pre-FFN norm: R -> X
            enc.setPipeline(self.p_norm);
            enc.setBuffer(self.r_buf, 0, 0);
            enc.setBuffer(lay.ffn_norm, 0, 1);
            enc.setBuffer(self.x_buf, 0, 2);
            enc.setValue(NormParams{ .n = H, .eps = self.cfg.eps, .in_tok = 0 }, 3);
            enc.dispatchGroups(M.Size.of(n_tok, 1, 1), M.Size.of(256, 1, 1));

            // Fused gate|up -> gu_buf
            self.encodeMatmul(enc, lay.ffn_gu, self.x_buf, self.gu_buf, n_tok, 2 * I);

            // SwiGLU -> a_buf
            enc.setPipeline(self.p_swiglu);
            enc.setBuffer(self.gu_buf, 0, 0);
            enc.setBuffer(self.a_buf, 0, 1);
            enc.setValue(SwigluParams{ .inter = I }, 2);
            enc.dispatchGroups(M.Size.of((I + 255) / 256, n_tok, 1), M.Size.of(256, 1, 1));

            // down_proj -> x_buf
            self.encodeMatmul(enc, lay.ffn_dn, self.a_buf, self.x_buf, n_tok, H);

            // Residual add (optional sandwich norm)
            enc.setPipeline(self.p_resid);
            enc.setBuffer(self.x_buf, 0, 0);
            enc.setBuffer(lay.post_ffn orelse self.dummy_buf, 0, 1);
            enc.setBuffer(self.r_buf, 0, 2);
            enc.setValue(ResidParams{ .n = H, .eps = self.cfg.eps, .mode = if (lay.post_ffn != null) 1 else 0 }, 3);
            enc.dispatchGroups(M.Size.of(n_tok, 1, 1), M.Size.of(256, 1, 1));
        }

        if (want_logits) {
            // Final norm on the last token of the chunk -> X[0]
            enc.setPipeline(self.p_norm);
            enc.setBuffer(self.r_buf, 0, 0);
            enc.setBuffer(self.final_norm, 0, 1);
            enc.setBuffer(self.x_buf, 0, 2);
            enc.setValue(NormParams{ .n = H, .eps = self.cfg.eps, .in_tok = n_tok - 1 }, 3);
            enc.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(256, 1, 1));

            // lm_head on X[0] -> logits_buf
            self.encodeMatmul(enc, self.lm_head, self.x_buf, self.logits_buf, 1, self.cfg.vocab);
        }

        enc.end();
        cb.commit();
        cb.wait();
        if (cb.status() == .@"error") {
            if (cb.failure()) |msg| std.debug.print("METAL_DENSE gpu error: {s}\n", .{msg});
            return error.MetalCommandFailed;
        }
        self.pos += n_tok;
        return self.logits_buf.slice(u16, self.cfg.vocab);
    }

    pub fn logitsBf16(self: *const MetalDense) []const u16 {
        return self.logits_buf.slice(u16, self.cfg.vocab);
    }
};
