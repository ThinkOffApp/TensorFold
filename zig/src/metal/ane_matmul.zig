//! Dynamic-loaded CoreML ANE FP16 matrix multiplication (zero-copy IOSurface <-> Metal).
//! Uses 100% public CoreML + CoreVideo + Metal APIs loaded via dlopen from the dyld shared cache
//! on both macOS and iOS (zero build-system framework dependencies, zero embedded weights).
const std = @import("std");
const objc = @import("objc.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("device.zig").Buffer;

extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn objc_getClass(name: [*:0]const u8) ?objc.Class;
extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
extern "c" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;

const kCVPixelFormatType_OneComponent16Half: u32 = 0x4c303068; // 'L00h'
const MLComputeUnitsCPUAndNeuralEngine: isize = 3;

const CVPixelBufferCreateFn = *const fn (?*anyopaque, usize, usize, u32, ?*anyopaque, *?*anyopaque) callconv(.c) i32;
const CVPixelBufferLockFn = *const fn (*anyopaque, u64) callconv(.c) i32;
const CVPixelBufferUnlockFn = *const fn (*anyopaque, u64) callconv(.c) i32;
const CVPixelBufferGetBaseAddressFn = *const fn (*anyopaque) callconv(.c) ?*anyopaque;
const CVPixelBufferGetBytesPerRowFn = *const fn (*anyopaque) callconv(.c) usize;
const CVPixelBufferReleaseFn = *const fn (*anyopaque) callconv(.c) void;
const NSTemporaryDirectoryFn = *const fn () callconv(.c) ?objc.Id;

var loaded: bool = false;
var available: bool = false;

var cls_ml_model: ?objc.Class = null;
var cls_ml_cfg: ?objc.Class = null;
var cls_ml_arr: ?objc.Class = null;
var cls_ml_dict_prov: ?objc.Class = null;
var cls_ml_pred_opts: ?objc.Class = null;
var cls_ns_string: ?objc.Class = null;
var cls_ns_url: ?objc.Class = null;
var cls_ns_number: ?objc.Class = null;
var cls_ns_array: ?objc.Class = null;
var cls_ns_dict: ?objc.Class = null;

var fn_cv_create: ?CVPixelBufferCreateFn = null;
var fn_cv_lock: ?CVPixelBufferLockFn = null;
var fn_cv_unlock: ?CVPixelBufferUnlockFn = null;
var fn_cv_base: ?CVPixelBufferGetBaseAddressFn = null;
var fn_cv_bpr: ?CVPixelBufferGetBytesPerRowFn = null;
var fn_cv_release: ?CVPixelBufferReleaseFn = null;
var fn_ns_temp_dir: ?NSTemporaryDirectoryFn = null;
var key_iosurface_props: ?*anyopaque = null;
var key_metal_compat: ?*anyopaque = null;

pub fn ensureLoaded() bool {
    if (loaded) return available;
    loaded = true;
    const h_ml = dlopen("/System/Library/Frameworks/CoreML.framework/CoreML", 1);
    const h_cv = dlopen("/System/Library/Frameworks/CoreVideo.framework/CoreVideo", 1);
    const h_fn = dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", 1);
    if (h_ml == null or h_cv == null or h_fn == null) return false;

    cls_ml_model = objc_getClass("MLModel");
    cls_ml_cfg = objc_getClass("MLModelConfiguration");
    cls_ml_arr = objc_getClass("MLMultiArray");
    cls_ml_dict_prov = objc_getClass("MLDictionaryFeatureProvider");
    cls_ml_pred_opts = objc_getClass("MLPredictionOptions");
    cls_ns_string = objc_getClass("NSString");
    cls_ns_url = objc_getClass("NSURL");
    cls_ns_number = objc_getClass("NSNumber");
    cls_ns_array = objc_getClass("NSArray");
    cls_ns_dict = objc_getClass("NSDictionary");

    fn_cv_create = @ptrCast(@alignCast(dlsym(h_cv, "CVPixelBufferCreate") orelse return false));
    fn_cv_lock = @ptrCast(@alignCast(dlsym(h_cv, "CVPixelBufferLockBaseAddress") orelse return false));
    fn_cv_unlock = @ptrCast(@alignCast(dlsym(h_cv, "CVPixelBufferUnlockBaseAddress") orelse return false));
    fn_cv_base = @ptrCast(@alignCast(dlsym(h_cv, "CVPixelBufferGetBaseAddress") orelse return false));
    fn_cv_bpr = @ptrCast(@alignCast(dlsym(h_cv, "CVPixelBufferGetBytesPerRow") orelse return false));
    fn_cv_release = @ptrCast(@alignCast(dlsym(h_cv, "CVPixelBufferRelease") orelse return false));
    fn_ns_temp_dir = @ptrCast(@alignCast(dlsym(h_fn, "NSTemporaryDirectory") orelse return false));

    const p_iso: *const ?*anyopaque = @ptrCast(@alignCast(dlsym(h_cv, "kCVPixelBufferIOSurfacePropertiesKey") orelse return false));
    const p_mtl: *const ?*anyopaque = @ptrCast(@alignCast(dlsym(h_cv, "kCVPixelBufferMetalCompatibilityKey") orelse return false));
    key_iosurface_props = p_iso.*;
    key_metal_compat = p_mtl.*;

    available = cls_ml_model != null and cls_ml_cfg != null and cls_ml_arr != null and
        cls_ml_dict_prov != null and cls_ml_pred_opts != null and cls_ns_string != null and
        cls_ns_url != null and cls_ns_number != null and cls_ns_array != null and cls_ns_dict != null and
        key_iosurface_props != null and key_metal_compat != null;
    return available;
}

const SurfaceSlot = struct {
    rows: usize = 0,
    cols: usize = 0,
    pb: ?*anyopaque = null,
    ml_arr: ?objc.Id = null,
    mtl_buf: ?Buffer = null,

    fn deinit(s: *SurfaceSlot) void {
        if (s.mtl_buf) |b| b.deinit();
        if (s.ml_arr) |a| objc.release(a);
        if (s.pb) |pb| if (fn_cv_release) |rel| rel(pb);
        s.* = .{};
    }

    fn ensure(s: *SurfaceSlot, device: Device, rows: usize, cols: usize) ?Buffer {
        if (s.pb != null and s.rows == rows and s.cols == cols) return s.mtl_buf;
        s.deinit();
        const empty_dict = objc.msg(?objc.Id, cls_ns_dict.?, "dictionary", .{}) orelse return null;
        const num_true = objc.msg(?objc.Id, cls_ns_number.?, "numberWithBool:", .{true}) orelse return null;
        var keys = [_]objc.Id{ @ptrCast(key_iosurface_props.?), @ptrCast(key_metal_compat.?) };
        var vals = [_]objc.Id{ empty_dict, num_true };
        const attrs = objc.msg(?objc.Id, cls_ns_dict.?, "dictionaryWithObjects:forKeys:count:", .{ &vals[0], &keys[0], @as(usize, 2) }) orelse return null;

        var pb: ?*anyopaque = null;
        if (fn_cv_create.?(null, cols, rows, kCVPixelFormatType_OneComponent16Half, attrs, &pb) != 0 or pb == null) return null;
        errdefer fn_cv_release.?(pb.?);

        _ = fn_cv_lock.?(pb.?, 0);
        const base = fn_cv_base.?(pb.?);
        const bpr = fn_cv_bpr.?(pb.?);
        _ = fn_cv_unlock.?(pb.?, 0);
        if (base == null or bpr != cols * 2) {
            fn_cv_release.?(pb.?);
            return null;
        }
        const byte_len = bpr * rows;
        if ((byte_len & 16383) != 0) {
            fn_cv_release.?(pb.?);
            return null;
        }

        // MTLResourceStorageModeShared = 0
        const mtl_id = objc.msg(?objc.Id, device.id, "newBufferWithBytesNoCopy:length:options:deallocator:", .{ base.?, byte_len, @as(usize, 0), @as(?*anyopaque, null) }) orelse {
            fn_cv_release.?(pb.?);
            return null;
        };

        const n1 = objc.msg(?objc.Id, cls_ns_number.?, "numberWithUnsignedLong:", .{@as(usize, 1)}) orelse {
            objc.release(mtl_id);
            fn_cv_release.?(pb.?);
            return null;
        };
        const nr = objc.msg(?objc.Id, cls_ns_number.?, "numberWithUnsignedLong:", .{rows}) orelse {
            objc.release(mtl_id);
            fn_cv_release.?(pb.?);
            return null;
        };
        const nc = objc.msg(?objc.Id, cls_ns_number.?, "numberWithUnsignedLong:", .{cols}) orelse {
            objc.release(mtl_id);
            fn_cv_release.?(pb.?);
            return null;
        };
        var shape_objs = [_]objc.Id{ n1, n1, nr, nc };
        const shape_arr = objc.msg(?objc.Id, cls_ns_array.?, "arrayWithObjects:count:", .{ &shape_objs[0], @as(usize, 4) }) orelse {
            objc.release(mtl_id);
            fn_cv_release.?(pb.?);
            return null;
        };
        const arr_alloc = objc.msg(?objc.Id, cls_ml_arr.?, "alloc", .{}) orelse {
            objc.release(mtl_id);
            fn_cv_release.?(pb.?);
            return null;
        };
        const ml_arr = objc.msg(?objc.Id, arr_alloc, "initWithPixelBuffer:shape:", .{ pb.?, shape_arr }) orelse {
            objc.release(mtl_id);
            fn_cv_release.?(pb.?);
            return null;
        };

        s.rows = rows;
        s.cols = cols;
        s.pb = pb;
        s.ml_arr = ml_arr;
        s.mtl_buf = .{ .id = mtl_id };
        return s.mtl_buf;
    }
};

const ModelEntry = struct {
    b: usize = 1,
    m: usize = 0,
    k: usize = 0,
    n: usize = 0,
    model: ?objc.Id = null,
};

var model_cache: [32]ModelEntry = @splat(.{});
var model_count: usize = 0;

/// Room for every surface a prefill uses (Qwen4: 7 weight shapes, and the x / y shapes of each row bucket, 40 at
/// most), so none is evicted and created again: each surface the ANE has read stays charged to the process for a
/// while after its release, and with 8 slots a 3601-token prefill churned them into a +1.3 to 1.6 GB footprint
/// transient (macOS, measured). Kept surfaces hold ~190 MB after a 1024-row prefill (~100 MB more than 8 slots).
var surface_cache: [48]SurfaceSlot = @splat(.{});
var surface_count: usize = 0;

fn getSurface(device: Device, rows: usize, cols: usize, exclude_a: ?usize, exclude_b: ?usize) ?usize {
    for (0..surface_count) |i| {
        if (exclude_a != null and exclude_a.? == i) continue;
        if (exclude_b != null and exclude_b.? == i) continue;
        if (surface_cache[i].pb != null and surface_cache[i].rows == rows and surface_cache[i].cols == cols) return i;
    }
    const idx: usize = if (surface_count < surface_cache.len) blk: {
        const i = surface_count;
        surface_count += 1;
        break :blk i;
    } else blk: {
        // Evict first slot not excluded.
        var pick: usize = 0;
        while ((exclude_a != null and exclude_a.? == pick) or (exclude_b != null and exclude_b.? == pick)) pick += 1;
        break :blk pick;
    };
    if (surface_cache[idx].ensure(device, rows, cols) == null) return null;
    return idx;
}

pub fn bucketM(m: usize) ?usize {
    if (m < 256 or m > 1024) return null;
    if (m <= 256) return 256;
    if (m <= 512) return 512;
    return 1024;
}

const PbBuf = struct {
    data: [256]u8 = undefined,
    len: usize = 0,

    fn putByte(b: *PbBuf, v: u8) void {
        if (b.len < b.data.len) {
            b.data[b.len] = v;
            b.len += 1;
        }
    }
    fn putSlice(b: *PbBuf, s: []const u8) void {
        for (s) |c| b.putByte(c);
    }
    fn putVarint(b: *PbBuf, val: u64) void {
        var v = val;
        while (true) {
            const byte: u8 = @truncate(v & 0x7F);
            v >>= 7;
            if (v != 0) b.putByte(byte | 0x80) else {
                b.putByte(byte);
                break;
            }
        }
    }
    fn putFieldVarint(b: *PbBuf, num: u64, val: u64) void {
        b.putVarint((num << 3) | 0);
        b.putVarint(val);
    }
    fn putFieldBytes(b: *PbBuf, num: u64, s: []const u8) void {
        b.putVarint((num << 3) | 2);
        b.putVarint(s.len);
        b.putSlice(s);
    }
};

fn buildArrayFeatureBatched(name: []const u8, b: usize, d0: usize, d1: usize) PbBuf {
    var arr: PbBuf = .{};
    arr.putFieldVarint(1, 1);
    arr.putFieldVarint(1, b);
    arr.putFieldVarint(1, d0);
    arr.putFieldVarint(1, d1);
    arr.putFieldVarint(2, 65552); // FLOAT16
    var ft: PbBuf = .{};
    ft.putFieldBytes(5, arr.data[0..arr.len]);
    var fd: PbBuf = .{};
    fd.putFieldBytes(1, name);
    fd.putFieldBytes(3, ft.data[0..ft.len]);
    return fd;
}

fn buildBmmModelBatched(b: usize, m: usize, k: usize, n: usize) PbBuf {
    var bmm: PbBuf = .{};
    bmm.putFieldVarint(2, 1); // transposeMatrixB = true

    var layer: PbBuf = .{};
    layer.putFieldBytes(1, "matmul0");
    layer.putFieldBytes(2, "x");
    layer.putFieldBytes(2, "w");
    layer.putFieldBytes(3, "y");
    layer.putFieldBytes(1045, bmm.data[0..bmm.len]); // batchedMatmul

    var nn: PbBuf = .{};
    nn.putFieldBytes(1, layer.data[0..layer.len]);
    nn.putFieldVarint(5, 1); // EXACT_ARRAY_MAPPING

    const fx = buildArrayFeatureBatched("x", b, m, k);
    const fw = buildArrayFeatureBatched("w", b, n, k);
    const fy = buildArrayFeatureBatched("y", b, m, n);
    var desc: PbBuf = .{};
    desc.putFieldBytes(1, fx.data[0..fx.len]);
    desc.putFieldBytes(1, fw.data[0..fw.len]);
    desc.putFieldBytes(10, fy.data[0..fy.len]);

    var model: PbBuf = .{};
    model.putFieldVarint(1, 7); // specificationVersion = 7 (FP16)
    model.putFieldBytes(2, desc.data[0..desc.len]);
    model.putFieldBytes(500, nn.data[0..nn.len]);
    return model;
}

fn getOrCompileModel(m: usize, k: usize, n: usize) ?objc.Id {
    return getOrCompileModelBatched(1, m, k, n);
}

fn getOrCompileModelBatched(b: usize, m: usize, k: usize, n: usize) ?objc.Id {
    for (model_cache[0..model_count]) |e| {
        if (e.b == b and e.m == m and e.k == k and e.n == n) return e.model;
    }
    if (model_count >= model_cache.len) return null;

    const tmp_ns = fn_ns_temp_dir.?() orelse return null;
    const tmp_cstr = objc.msg(?[*:0]const u8, tmp_ns, "UTF8String", .{}) orelse return null;
    var path_buf: [512]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&path_buf, "{s}tf_ane_bmm_{d}_{d}_{d}_{d}.mlmodel", .{ std.mem.span(tmp_cstr), b, m, k, n }, 0) catch return null;

    const pb = buildBmmModelBatched(b, m, k, n);
    const f = std.c.fopen(path.ptr, "wb") orelse return null;
    const wrote = std.c.fwrite(@ptrCast(&pb.data[0]), 1, pb.len, f);
    _ = std.c.fclose(f);
    if (wrote != pb.len) return null;

    const ns_path = objc.msg(?objc.Id, cls_ns_string.?, "stringWithUTF8String:", .{path.ptr}) orelse return null;
    const url = objc.msg(?objc.Id, cls_ns_url.?, "fileURLWithPath:", .{ns_path}) orelse return null;
    var err: ?objc.Id = null;
    const compiled = objc.msg(?objc.Id, cls_ml_model.?, "compileModelAtURL:error:", .{ url, &err }) orelse return null;

    const cfg_alloc = objc.msg(?objc.Id, cls_ml_cfg.?, "alloc", .{}) orelse return null;
    const cfg = objc.msg(?objc.Id, cfg_alloc, "init", .{}) orelse return null;
    defer objc.release(cfg);
    objc.msg(void, cfg, "setComputeUnits:", .{MLComputeUnitsCPUAndNeuralEngine});

    err = null;
    const model = objc.msg(?objc.Id, cls_ml_model.?, "modelWithContentsOfURL:configuration:error:", .{ compiled, cfg, &err }) orelse return null;
    _ = objc.msg(objc.Id, model, "retain", .{});

    model_cache[model_count] = .{ .b = b, .m = m, .k = k, .n = n, .model = model };
    model_count += 1;
    return model;
}

pub const Prepared = struct {
    x_buf: Buffer,
    w_buf: Buffer,
    y_buf: Buffer,
    x_arr: objc.Id,
    w_arr: objc.Id,
    y_arr: objc.Id,
    model: objc.Id,
};

/// Pre-compile standard Qwen4 ANE matmul shapes at model load so Turn 1 prefill pays zero compile latency.
pub fn warmUp() void {
    if (!ensureLoaded()) return;
    const shapes = [_][3]usize{
        .{ 1024, 2048, 12288 }, // gdn qkv+z, qsa q
        .{ 1024, 4096, 2048 },  // gdn out
        .{ 1024, 6144, 2048 },  // qsa out
        .{ 1024, 8192, 256 },   // hc down
        .{ 1024, 256, 8192 },   // hc up
        .{ 1024, 2048, 1024 },  // shared gate+up
        .{ 1024, 512, 2048 },   // shared down
    };
    for (shapes) |s| _ = getOrCompileModel(s[0], s[1], s[2]);
    if (std.c.getenv("TF_WO_ANE_MOE")) |v| if (!std.mem.eql(u8, std.mem.span(v), "0")) {
        const m_w: usize = if (std.c.getenv("TF_WO_ANE_MOE_M")) |ptr| blk_w: {
            const mv = std.fmt.parseInt(usize, std.mem.span(ptr), 10) catch 128;
            break :blk_w if (mv == 64 or mv == 128) mv else 128;
        } else 128;
        _ = getOrCompileModelBatched(4, m_w, 2048, 1024);
        _ = getOrCompileModelBatched(4, m_w, 512, 2048);
    };
}

/// Prepare zero-copy IOSurface-backed Metal buffers + compiled ANE model for Y [m_pad, n] = X [m_pad, k] @ W [n, k]^T.
pub fn prepare(device: Device, m_pad: usize, n: usize, k: usize) ?Prepared {
    if (!ensureLoaded()) return null;
    if (n > 16384 or k > 16384) return null;
    const model = getOrCompileModel(m_pad, k, n) orelse return null;
    const xi = getSurface(device, m_pad, k, null, null) orelse return null;
    const wi = getSurface(device, n, k, xi, null) orelse return null;
    const yi = getSurface(device, m_pad, n, xi, wi) orelse return null;
    return .{
        .x_buf = surface_cache[xi].mtl_buf.?,
        .w_buf = surface_cache[wi].mtl_buf.?,
        .y_buf = surface_cache[yi].mtl_buf.?,
        .x_arr = surface_cache[xi].ml_arr.?,
        .w_arr = surface_cache[wi].ml_arr.?,
        .y_arr = surface_cache[yi].ml_arr.?,
        .model = model,
    };
}

/// Execute the prepared ANE matmul synchronously (Metal command buffer writing x_buf/w_buf must already be drained).
pub fn execute(prep: Prepared) bool {
    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);

    const kx = objc.msg(?objc.Id, cls_ns_string.?, "stringWithUTF8String:", .{"x"}) orelse return false;
    const kw = objc.msg(?objc.Id, cls_ns_string.?, "stringWithUTF8String:", .{"w"}) orelse return false;
    const ky = objc.msg(?objc.Id, cls_ns_string.?, "stringWithUTF8String:", .{"y"}) orelse return false;

    var in_keys = [_]objc.Id{ kx, kw };
    var in_vals = [_]objc.Id{ prep.x_arr, prep.w_arr };
    const in_dict = objc.msg(?objc.Id, cls_ns_dict.?, "dictionaryWithObjects:forKeys:count:", .{ &in_vals[0], &in_keys[0], @as(usize, 2) }) orelse return false;

    var err: ?objc.Id = null;
    const prov_alloc = objc.msg(?objc.Id, cls_ml_dict_prov.?, "alloc", .{}) orelse return false;
    const prov = objc.msg(?objc.Id, prov_alloc, "initWithDictionary:error:", .{ in_dict, &err }) orelse return false;
    defer objc.release(prov);

    var out_keys = [_]objc.Id{ky};
    var out_vals = [_]objc.Id{prep.y_arr};
    const out_dict = objc.msg(?objc.Id, cls_ns_dict.?, "dictionaryWithObjects:forKeys:count:", .{ &out_vals[0], &out_keys[0], @as(usize, 1) }) orelse return false;

    const opts_alloc = objc.msg(?objc.Id, cls_ml_pred_opts.?, "alloc", .{}) orelse return false;
    const opts = objc.msg(?objc.Id, opts_alloc, "init", .{}) orelse return false;
    defer objc.release(opts);
    objc.msg(void, opts, "setOutputBackings:", .{out_dict});

    err = null;
    const res = objc.msg(?objc.Id, prep.model, "predictionFromFeatures:options:error:", .{ prov, opts, &err });
    return res != null;
}

// ============================================================================
// Concurrent CPU+ANE Batched MoE Pass 2 Runner (B=8 experts per ANE call).
// Runs in parallel with Metal GPU on disjoint expert subsets (zero GPU drains).
// ============================================================================

pub const MoeJob = struct {
    eid: u32,
    count: u32,
    rows: []const u32,
    out_idx: []const u32,
};

pub const MoePoolDesc = struct {
    w: [*]const u8,
    s: [*]const u8,
    gs: [*]const f32,
    w_stride: usize,
    s_stride: usize,
    q2: bool,
};

const CpuSurface = struct {
    b: usize = 0,
    r: usize = 0,
    c: usize = 0,
    pb: ?*anyopaque = null,
    ml_arr: ?objc.Id = null,
    ptr: ?[*]f16 = null,

    fn deinit(s: *CpuSurface) void {
        if (s.ml_arr) |a| objc.release(a);
        if (s.pb) |pb| if (fn_cv_release) |rel| rel(pb);
        s.* = .{};
    }

    fn ensure(s: *CpuSurface, b: usize, r: usize, c: usize) ?[*]f16 {
        if (s.pb != null and s.b == b and s.r == r and s.c == c) return s.ptr;
        s.deinit();
        const empty_dict = objc.msg(?objc.Id, cls_ns_dict.?, "dictionary", .{}) orelse return null;
        const num_true = objc.msg(?objc.Id, cls_ns_number.?, "numberWithBool:", .{true}) orelse return null;
        var keys = [_]objc.Id{ @ptrCast(key_iosurface_props.?), @ptrCast(key_metal_compat.?) };
        var vals = [_]objc.Id{ empty_dict, num_true };
        const attrs = objc.msg(?objc.Id, cls_ns_dict.?, "dictionaryWithObjects:forKeys:count:", .{ &vals[0], &keys[0], @as(usize, 2) }) orelse return null;

        var pb: ?*anyopaque = null;
        if (fn_cv_create.?(null, c, b * r, kCVPixelFormatType_OneComponent16Half, attrs, &pb) != 0 or pb == null) return null;
        _ = fn_cv_lock.?(pb.?, 0);
        const base = fn_cv_base.?(pb.?);
        const bpr = fn_cv_bpr.?(pb.?);
        _ = fn_cv_unlock.?(pb.?, 0);
        if (base == null or bpr != c * 2) {
            fn_cv_release.?(pb.?);
            return null;
        }
        const n1 = objc.msg(?objc.Id, cls_ns_number.?, "numberWithUnsignedLong:", .{@as(usize, 1)}) orelse { fn_cv_release.?(pb.?); return null; };
        const nb = objc.msg(?objc.Id, cls_ns_number.?, "numberWithUnsignedLong:", .{b}) orelse { fn_cv_release.?(pb.?); return null; };
        const nr = objc.msg(?objc.Id, cls_ns_number.?, "numberWithUnsignedLong:", .{r}) orelse { fn_cv_release.?(pb.?); return null; };
        const nc = objc.msg(?objc.Id, cls_ns_number.?, "numberWithUnsignedLong:", .{c}) orelse { fn_cv_release.?(pb.?); return null; };
        var shape_objs = [_]objc.Id{ n1, nb, nr, nc };
        const shape_arr = objc.msg(?objc.Id, cls_ns_array.?, "arrayWithObjects:count:", .{ &shape_objs[0], @as(usize, 4) }) orelse { fn_cv_release.?(pb.?); return null; };
        const arr_alloc = objc.msg(?objc.Id, cls_ml_arr.?, "alloc", .{}) orelse { fn_cv_release.?(pb.?); return null; };
        const ml_arr = objc.msg(?objc.Id, arr_alloc, "initWithPixelBuffer:shape:", .{ pb.?, shape_arr }) orelse { fn_cv_release.?(pb.?); return null; };

        s.b = b;
        s.r = r;
        s.c = c;
        s.pb = pb;
        s.ml_arr = ml_arr;
        s.ptr = @ptrCast(@alignCast(base.?));
        return s.ptr;
    }
};

var moe_gu_x: CpuSurface = .{};
var moe_gu_w: CpuSurface = .{};
var moe_gu_y: CpuSurface = .{};
var moe_dn_x: CpuSurface = .{};
var moe_dn_w: CpuSurface = .{};
var moe_dn_y: CpuSurface = .{};

const fp8_e4m3_lut: [256]f32 = blk: {
    @setEvalBranchQuota(4000);
    var t: [256]f32 = undefined;
    for (0..256) |code| {
        const c: u32 = @intCast(code);
        const e = (c >> 3) & 15;
        const m = c & 7;
        const sign = (c & 128) << 24;
        if (e == 15 and m == 7) {
            t[code] = 0.0;
        } else if (e == 0) {
            const v: f32 = @as(f32, @floatFromInt(m)) * (1.0 / 512.0);
            t[code] = @bitCast(@as(u32, @bitCast(v)) | sign);
        } else {
            t[code] = @bitCast(sign | ((e + 120) << 23) | (m << 20));
        }
    }
    break :blk t;
};

const q2_lut = [4]f32{ 1.0772, 3.9342, -1.0772, -3.9342 };
const fp4_lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

fn dequantExpertRows(pool: MoePoolDesc, pslot: usize, rows: usize, k: usize, dst: [*]f16) void {
    const gs = pool.gs[pslot];
    const w_base = pool.w + pslot * pool.w_stride;
    const s_base = pool.s + pslot * pool.s_stride;
    const ng = k >> 4;
    if (pool.q2) {
        const w_row_bytes = k >> 2;
        for (0..rows) |r| {
            const wr = w_base + r * w_row_bytes;
            const sr = s_base + r * ng;
            const dr = dst + r * k;
            for (0..ng) |g| {
                const sc = fp8_e4m3_lut[sr[g]] * gs;
                const lut = [4]f16{
                    @floatCast(q2_lut[0] * sc),
                    @floatCast(q2_lut[1] * sc),
                    @floatCast(q2_lut[2] * sc),
                    @floatCast(q2_lut[3] * sc),
                };
                const wg = wr + g * 4;
                const dg = dr + g * 16;
                inline for (0..4) |j| {
                    const b = wg[j];
                    dg[j * 4 + 0] = lut[b & 3];
                    dg[j * 4 + 1] = lut[(b >> 2) & 3];
                    dg[j * 4 + 2] = lut[(b >> 4) & 3];
                    dg[j * 4 + 3] = lut[(b >> 6) & 3];
                }
            }
        }
    } else {
        const w_row_bytes = k >> 1;
        for (0..rows) |r| {
            const wr = w_base + r * w_row_bytes;
            const sr = s_base + r * ng;
            const dr = dst + r * k;
            for (0..ng) |g| {
                const sc = fp8_e4m3_lut[sr[g]] * gs;
                const wg = wr + g * 8;
                const dg = dr + g * 16;
                inline for (0..8) |j| {
                    const b = wg[j];
                    dg[j * 2 + 0] = @floatCast(fp4_lut[b & 15] * sc);
                    dg[j * 2 + 1] = @floatCast(fp4_lut[b >> 4] * sc);
                }
            }
        }
    }
}

fn runAneModel(model: objc.Id, x_arr: objc.Id, w_arr: objc.Id, y_arr: objc.Id) bool {
    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);

    const kx = objc.msg(?objc.Id, cls_ns_string.?, "stringWithUTF8String:", .{"x"}) orelse return false;
    const kw = objc.msg(?objc.Id, cls_ns_string.?, "stringWithUTF8String:", .{"w"}) orelse return false;
    const ky = objc.msg(?objc.Id, cls_ns_string.?, "stringWithUTF8String:", .{"y"}) orelse return false;

    var in_keys = [_]objc.Id{ kx, kw };
    var in_vals = [_]objc.Id{ x_arr, w_arr };
    const in_dict = objc.msg(?objc.Id, cls_ns_dict.?, "dictionaryWithObjects:forKeys:count:", .{ &in_vals[0], &in_keys[0], @as(usize, 2) }) orelse return false;

    var err: ?objc.Id = null;
    const prov_alloc = objc.msg(?objc.Id, cls_ml_dict_prov.?, "alloc", .{}) orelse return false;
    const prov = objc.msg(?objc.Id, prov_alloc, "initWithDictionary:error:", .{ in_dict, &err }) orelse return false;
    defer objc.release(prov);

    var out_keys = [_]objc.Id{ky};
    var out_vals = [_]objc.Id{y_arr};
    const out_dict = objc.msg(?objc.Id, cls_ns_dict.?, "dictionaryWithObjects:forKeys:count:", .{ &out_vals[0], &out_keys[0], @as(usize, 1) }) orelse return false;

    const opts_alloc = objc.msg(?objc.Id, cls_ml_pred_opts.?, "alloc", .{}) orelse return false;
    const opts = objc.msg(?objc.Id, opts_alloc, "init", .{}) orelse return false;
    defer objc.release(opts);
    objc.msg(void, opts, "setOutputBackings:", .{out_dict});

    err = null;
    return objc.msg(?objc.Id, model, "predictionFromFeatures:options:error:", .{ prov, opts, &err }) != null;
}

/// Run a slice of routed MoE jobs on CPU+ANE in B=8 batches (zero Metal drains, safe to overlap with GPU!).
pub fn runMoeJobs(
    jobs: []const MoeJob,
    m_tile: usize,
    hidden: usize,
    inter: usize,
    mix_bf16: [*]const u16,
    ys_bf16: [*]u16,
    slot_map: [*]const u32,
    gate: MoePoolDesc,
    up: MoePoolDesc,
    down: MoePoolDesc,
) bool {
    if (jobs.len == 0) return true;
    if (!ensureLoaded()) return false;
    const B: usize = 4;
    const gu_model = getOrCompileModelBatched(B, m_tile, hidden, 2 * inter) orelse return false;
    const dn_model = getOrCompileModelBatched(B, m_tile, inter, hidden) orelse return false;

    const gu_x = moe_gu_x.ensure(B, m_tile, hidden) orelse return false;
    const gu_w = moe_gu_w.ensure(B, 2 * inter, hidden) orelse return false;
    const gu_y = moe_gu_y.ensure(B, m_tile, 2 * inter) orelse return false;
    const dn_x = moe_dn_x.ensure(B, m_tile, inter) orelse return false;
    const dn_w = moe_dn_w.ensure(B, hidden, inter) orelse return false;
    const dn_y = moe_dn_y.ensure(B, m_tile, hidden) orelse return false;

    var idx: usize = 0;
    while (idx < jobs.len) : (idx += B) {
        const take = @min(B, jobs.len - idx);
        const batch = jobs[idx..][0..take];

        // 1. Gather X (bf16 -> f16) and dequant gate+up weights for B experts in parallel (4 threads).
        const GuCtx = struct {
            batch: []const MoeJob,
            m_tile: usize,
            hidden: usize,
            inter: usize,
            mix_bf16: [*]const u16,
            slot_map: [*]const u32,
            gate: MoePoolDesc,
            up: MoePoolDesc,
            gu_x: [*]f16,
            gu_w: [*]f16,
            fn run(ctx: *const @This(), lo: usize, hi: usize) void {
                for (lo..hi) |bi| {
                    const job = ctx.batch[bi];
                    const pslot = ctx.slot_map[job.eid];
                    if (pslot == 0xffff_ffff) continue;
                    const x_dst = ctx.gu_x + bi * ctx.m_tile * ctx.hidden;
                    for (0..job.count) |r| {
                        const src = ctx.mix_bf16 + @as(usize, job.rows[r]) * ctx.hidden;
                        const dst = x_dst + r * ctx.hidden;
                        for (0..ctx.hidden) |d| dst[d] = @floatCast(bf16ToF32(src[d]));
                    }
                    const w_dst = ctx.gu_w + bi * (2 * ctx.inter) * ctx.hidden;
                    dequantExpertRows(ctx.gate, pslot, ctx.inter, ctx.hidden, w_dst);
                    dequantExpertRows(ctx.up, pslot, ctx.inter, ctx.hidden, w_dst + ctx.inter * ctx.hidden);
                }
            }
        };
        const gu_ctx: GuCtx = .{
            .batch = batch,
            .m_tile = m_tile,
            .hidden = hidden,
            .inter = inter,
            .mix_bf16 = mix_bf16,
            .slot_map = slot_map,
            .gate = gate,
            .up = up,
            .gu_x = gu_x,
            .gu_w = gu_w,
        };
        var threads: [3]?std.Thread = .{ null, null, null };
        if (take >= 4) {
            const step = (take + 3) / 4;
            for (0..3) |ti| {
                const lo = (ti + 1) * step;
                if (lo < take) {
                    const hi = @min(take, lo + step);
                    threads[ti] = std.Thread.spawn(.{}, GuCtx.run, .{ &gu_ctx, lo, hi }) catch null;
                }
            }
            gu_ctx.run(0, @min(take, step));
            for (threads) |th| if (th) |t| t.join();
        } else {
            gu_ctx.run(0, take);
        }

        // 2. Run ANE gate+up batchedMatmul.
        if (!runAneModel(gu_model, moe_gu_x.ml_arr.?, moe_gu_w.ml_arr.?, moe_gu_y.ml_arr.?)) return false;

        // 3. SwiGLU(gu_y -> dn_x) + dequant down weights in parallel (4 threads).
        const DnCtx = struct {
            batch: []const MoeJob,
            m_tile: usize,
            hidden: usize,
            inter: usize,
            slot_map: [*]const u32,
            down: MoePoolDesc,
            gu_y: [*]const f16,
            dn_x: [*]f16,
            dn_w: [*]f16,
            fn run(ctx: *const @This(), lo: usize, hi: usize) void {
                for (lo..hi) |bi| {
                    const job = ctx.batch[bi];
                    const pslot = ctx.slot_map[job.eid];
                    if (pslot == 0xffff_ffff) continue;
                    const y_src = ctx.gu_y + bi * ctx.m_tile * (2 * ctx.inter);
                    const x_dst = ctx.dn_x + bi * ctx.m_tile * ctx.inter;
                    for (0..job.count) |r| {
                        const gs = y_src + r * (2 * ctx.inter);
                        const us = gs + ctx.inter;
                        const ad = x_dst + r * ctx.inter;
                        for (0..ctx.inter) |d| {
                            const g: f32 = @floatCast(gs[d]);
                            const u: f32 = @floatCast(us[d]);
                            const silu = g / (1.0 + @exp(-g));
                            ad[d] = @floatCast(silu * u);
                        }
                    }
                    const w_dst = ctx.dn_w + bi * ctx.hidden * ctx.inter;
                    dequantExpertRows(ctx.down, pslot, ctx.hidden, ctx.inter, w_dst);
                }
            }
        };
        const dn_ctx: DnCtx = .{
            .batch = batch,
            .m_tile = m_tile,
            .hidden = hidden,
            .inter = inter,
            .slot_map = slot_map,
            .down = down,
            .gu_y = gu_y,
            .dn_x = dn_x,
            .dn_w = dn_w,
        };
        threads = .{ null, null, null };
        if (take >= 4) {
            const step = (take + 3) / 4;
            for (0..3) |ti| {
                const lo = (ti + 1) * step;
                if (lo < take) {
                    const hi = @min(take, lo + step);
                    threads[ti] = std.Thread.spawn(.{}, DnCtx.run, .{ &dn_ctx, lo, hi }) catch null;
                }
            }
            dn_ctx.run(0, @min(take, step));
            for (threads) |th| if (th) |t| t.join();
        } else {
            dn_ctx.run(0, take);
        }

        // 4. Run ANE down batchedMatmul.
        if (!runAneModel(dn_model, moe_dn_x.ml_arr.?, moe_dn_w.ml_arr.?, moe_dn_y.ml_arr.?)) return false;

        // 5. Scatter dn_y (f16 -> bf16) into disjoint ys_bf16[out_idx * hidden].
        for (0..take) |bi| {
            const job = batch[bi];
            const pslot = slot_map[job.eid];
            const y_src = dn_y + bi * m_tile * hidden;
            for (0..job.count) |r| {
                const dst = ys_bf16 + @as(usize, job.out_idx[r]) * hidden;
                if (pslot == 0xffff_ffff) {
                    @memset(dst[0..hidden], 0);
                } else {
                    const src = y_src + r * hidden;
                    for (0..hidden) |d| dst[d] = f32ToBf16(@floatCast(src[d]));
                }
            }
        }
    }
    return true;
}
