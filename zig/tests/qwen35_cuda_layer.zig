//! One isolated MLX layer, real Mac chunk inputs, with synchronous snapshots before scratch reuse.
const std = @import("std");
const cuda = @import("cuda");
const E = @import("qwen35").engine;
const trace = E.layer_trace;
const Entry = struct { layer: usize, name: []const u8, first: u32, rows: u32, width: u32, dtype: []const u8, file: []const u8 };
const Index = struct { version: u32, layout: []const u8, entries: []Entry };
const Diff = struct { name: []const u8, first_row: usize, rows: usize, width: usize, dtype: []const u8, count: usize, first_index: ?usize, max_abs: f64, nonfinite_pairs: usize, bit_equal: bool };
const Probe = struct {
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    entries: []const Entry,
    layer: usize,
    first: usize = 0,
    fed: bool,
    cache: *E.Cache,
    results: std.ArrayList(Diff) = .empty,
    mixer_rows: std.ArrayList(u8) = .empty,
    block_rows: std.ArrayList(u8) = .empty,

    fn read(p: *Probe, name: []const u8, rows: usize, width: usize, f32_: bool) ![]u8 {
        for (p.entries) |entry| {
            if (entry.layer != p.layer or entry.first != p.first or !std.mem.eql(u8, entry.name, name)) continue;
            if (entry.rows != rows or entry.width != width or !std.mem.eql(u8, entry.dtype, if (f32_) "f32" else "bf16")) return error.LayerPlaneShape;
            const path = try std.fmt.allocPrint(p.a, "{s}/{s}", .{ p.dir, entry.file });
            defer p.a.free(path);
            const data = try std.Io.Dir.cwd().readFileAlloc(p.io, path, p.a, .limited(1 << 30));
            if (data.len != rows * width * (if (f32_) @as(usize, 4) else 2)) return error.LayerPlaneBytes;
            return data;
        }
        std.debug.print("missing Mac plane: layer {d} first {d} {s}\n", .{ p.layer, p.first, name });
        return error.MissingLayerPlane;
    }
    fn upload(e: *E.Engine, ptr: u64, data: []const u8) !void {
        const view: cuda.DeviceBuffer = .{ .d = e.d, .ptr = ptr, .len = data.len, .borrowed = true };
        try view.upload(0, data);
    }
    fn compare(p: *Probe, name: []const u8, got: []const u8, want: []const u8, rows: usize, width: usize, f32_: bool) !void {
        if (got.len != want.len) return error.LayerPlaneBytes;
        const size: usize = if (f32_) 4 else 2;
        var d: Diff = .{ .name = name, .first_row = p.first, .rows = rows, .width = width, .dtype = if (f32_) "f32" else "bf16", .count = 0, .first_index = null, .max_abs = 0, .nonfinite_pairs = 0, .bit_equal = true };
        for (0..got.len / size) |i| {
            const g = got[i * size ..][0..size];
            const w = want[i * size ..][0..size];
            if (!std.mem.eql(u8, g, w)) {
                d.count += 1;
                if (d.first_index == null) d.first_index = i;
            }
            const gv = value(g, f32_);
            const wv = value(w, f32_);
            if (!std.math.isFinite(gv) or !std.math.isFinite(wv)) d.nonfinite_pairs += 1 else d.max_abs = @max(d.max_abs, @abs(@as(f64, gv) - wv));
        }
        d.bit_equal = d.count == 0;
        try p.results.append(p.a, d);
    }
    fn value(bytes: []const u8, f32_: bool) f32 {
        const bits: u32 = if (f32_) std.mem.readInt(u32, bytes[0..4], .little) else @as(u32, std.mem.readInt(u16, bytes[0..2], .little)) << 16;
        return @bitCast(bits);
    }
    fn hook(ctx: *anyopaque, e: *E.Engine, name: []const u8, address: u64, rows: usize, width: usize, f32_: bool) !void {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        try e.stream.synchronize();
        const want = try p.read(name, rows, width, f32_);
        defer p.a.free(want);
        const got = try p.a.alloc(u8, want.len);
        defer p.a.free(got);
        if (std.mem.eql(u8, name, "attn.krope")) {
            // CUDA writes rotated K into a head-major cache, not a row-major scratch tensor.
            if (p.cache.paged != null) return error.LayerReplayNeedsWholeCache;
            const dim = width / e.g.kv_heads;
            const slab = try p.a.alloc(u8, rows * dim * 2);
            defer p.a.free(slab);
            for (0..e.g.kv_heads) |head| {
                const ptr = p.cache.kv.ptr + (head * p.cache.cap + p.first) * dim * 2;
                try cuda.memory.download(e.d, ptr, slab);
                for (0..rows) |row| @memcpy(got[(row * width + head * dim) * 2 ..][0 .. dim * 2], slab[row * dim * 2 ..][0 .. dim * 2]);
                if (p.fed) {
                    for (0..rows) |row| @memcpy(slab[row * dim * 2 ..][0 .. dim * 2], want[(row * width + head * dim) * 2 ..][0 .. dim * 2]);
                    try upload(e, ptr, slab);
                }
            }
        } else {
            const ptr = if (address == 0 and std.mem.eql(u8, name, "state.out")) p.cache.state.ptr else address;
            if (ptr == 0) return error.UnknownLayerProbe;
            try cuda.memory.download(e.d, ptr, got);
            if (p.fed) try upload(e, ptr, want);
        }
        try p.compare(name, got, want, rows, width, f32_);
    }
    fn take(ctx: *anyopaque, rows: usize, bytes: []u8) !void {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        const width = bytes.len / (rows * 4);
        for ([_][]const u8{ "input.h", "input.r" }, 0..) |name, i| {
            const plane = try p.read(name, rows, width, false);
            defer p.a.free(plane);
            @memcpy(bytes[i * plane.len ..][0..plane.len], plane);
        }
    }
    fn give(ctx: *anyopaque, rows: usize, bytes: []const u8) !void {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        const plane = bytes.len / 2;
        const width = plane / (rows * 2);
        const got = try p.a.alloc(u8, plane);
        defer p.a.free(got);
        for (0..plane / 2) |i| {
            const sum = value(bytes[i * 2 ..][0..2], false) + value(bytes[plane + i * 2 ..][0..2], false);
            const bits: u32 = @bitCast(sum);
            const rounded: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
            std.mem.writeInt(u16, got[i * 2 ..][0..2], rounded, .little);
        }
        const path = try std.fmt.allocPrint(p.a, "{s}/l{d:0>2}.block.bf16", .{ p.dir, p.layer });
        defer p.a.free(path);
        const whole = try std.Io.Dir.cwd().readFileAlloc(p.io, path, p.a, .limited(1 << 30));
        defer p.a.free(whole);
        const start = p.first * width * 2;
        if (whole.len < start + plane) return error.LayerBoundaryBytes;
        try p.compare("block", got, whole[start..][0..plane], rows, width, false);
        try p.mixer_rows.appendSlice(p.a, bytes[0..plane]);
        try p.block_rows.appendSlice(p.a, got);
    }
};

/// <model> layer <capture dir> <layer>=1.. <baseline|mac-fed> <out.json>
pub fn run(init: std.process.Init, a: std.mem.Allocator, args: []const [:0]const u8) !u8 {
    if (args.len != 7) return error.LayerUsage;
    const layer = try std.fmt.parseInt(usize, args[4], 10);
    const fed = std.mem.eql(u8, args[5], "mac-fed");
    const untraced = std.mem.eql(u8, args[5], "untraced");
    const prompt_warm = std.mem.eql(u8, args[5], "prompt-warm");
    const generic_warm = std.mem.eql(u8, args[5], "generic-warm");
    if (layer == 0 or (!fed and !untraced and !prompt_warm and !generic_warm and !std.mem.eql(u8, args[5], "baseline"))) return error.LayerUsage;
    const path = try std.fmt.allocPrint(a, "{s}/layer-index.json", .{args[3]});
    const text = try std.Io.Dir.cwd().readFileAlloc(init.io, path, a, .limited(16 << 20));
    const index = (try std.json.parseFromSlice(Index, a, text, .{})).value;
    if (index.version != 1) return error.LayerIndexVersion;
    var chunks: std.ArrayList(Entry) = .empty;
    var total: usize = 0;
    var capacity: usize = 0;
    for (index.entries) |entry| if (entry.layer == layer and std.mem.eql(u8, entry.name, "input.h")) {
        if (entry.first != total or entry.rows < 2) return error.LayerChunksNotContiguous;
        try chunks.append(a, entry);
        total += entry.rows;
        capacity = @max(capacity, entry.rows);
    };
    if (total == 0) return error.MissingLayerPlane;
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const e = blk: {
        trace.skip_warmup = !generic_warm;
        defer trace.skip_warmup = false;
        break :blk E.Engine.initStage(init.gpa, init.io, &ctx, args[1], false, null, capacity, .{ .first = layer, .end = layer + 1, .heads = false }, null) catch |err| {
            std.debug.print("layer replay engine initialization failed: {s}\n", .{@errorName(err)});
            return err;
        };
    };
    defer e.deinit();
    if (e.g.hidden != chunks.items[0].width) return error.LayerModelShape;
    if (prompt_warm) try warmPrompt(init.gpa, e);
    var cache = E.Cache.init(init.gpa, e, total + 64) catch |err| {
        std.debug.print("layer replay cache initialization failed: {s}\n", .{@errorName(err)});
        return err;
    };
    defer cache.deinit(init.gpa);
    var p: Probe = .{ .a = a, .io = init.io, .dir = args[3], .entries = index.entries, .layer = layer, .fed = fed, .cache = &cache };
    e.hop = .{ .ctx = &p, .take = Probe.take, .give = Probe.give };
    trace.active = if (untraced) null else .{ .ctx = &p, .f = Probe.hook };
    defer trace.active = null;
    const ids = try a.alloc(u32, capacity);
    @memset(ids, 0); // embedding/head are absent; ids only establish row counts and linear positions.
    for (chunks.items) |chunk| {
        p.first = chunk.first;
        if (fed and e.g.deltas() == 1) {
            const state = try p.read("state.in", 1, e.g.recBytes() / 4, true);
            defer a.free(state);
            const conv = try p.read("conv.in", 1, e.g.convBytes() / 2, false);
            defer a.free(conv);
            try Probe.upload(e, cache.state.ptr, state);
            try Probe.upload(e, cache.state.ptr + e.g.recBytes(), conv);
        }
        e.forward(&.{.{ .cache = &cache, .rows = chunk.rows }}, ids[0..chunk.rows], .last) catch |err| {
            std.debug.print("layer replay forward at {d} failed: {s}\n", .{ chunk.first, @errorName(err) });
            return err;
        };
    }
    for ([_]struct { suffix: []const u8, bytes: []const u8 }{
        .{ .suffix = "mixer", .bytes = p.mixer_rows.items },
        .{ .suffix = "block", .bytes = p.block_rows.items },
    }) |output| {
        const filename = try std.fmt.allocPrint(a, "{s}.{s}.bf16", .{ args[6], output.suffix });
        try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = filename, .data = output.bytes });
    }
    var first_difference: ?[]const u8 = null;
    for (p.results.items) |d| if (!d.bit_equal and first_difference == null) {
        first_difference = d.name;
    };
    const result = try std.json.Stringify.valueAlloc(a, .{ .version = 1, .layer = layer, .rows = total, .mode = args[5], .chunk_rows = capacity, .transport = "file-backed Hop; no network", .timing_qualified = false, .startup_warmup = if (generic_warm) "generic decode/tree warmup" else if (prompt_warm) "prompt-only warmup; generic decode/tree warmup skipped" else "generic decode/tree warmup skipped in this test-only root", .recording_enabled = !untraced, .first_difference = first_difference, .all_bit_equal = first_difference == null, .tensors = p.results.items }, .{});
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[6], .data = result });
    std.debug.print("RESULT layer {d} {s}: {d} rows, {d} comparisons, first difference {s}\n", .{ layer, args[5], total, p.results.items.len, first_difference orelse "none" });
    return 0; // a measurement command, never an exactness gate.
}

fn warmPrompt(gpa: std.mem.Allocator, e: *E.Engine) !void {
    const Zero = struct {
        fn take(_: *anyopaque, _: usize, bytes: []u8) !void {
            @memset(bytes, 0);
        }
        fn give(_: *anyopaque, _: usize, _: []const u8) !void {}
    };
    var context: u8 = 0;
    const before = e.hop;
    e.hop = .{ .ctx = &context, .take = Zero.take, .give = Zero.give };
    defer e.hop = before;
    var cache = try E.Cache.init(gpa, e, 64);
    defer cache.deinit(gpa);
    const ids: [32]u32 = @splat(0);
    try e.forward(&.{.{ .cache = &cache, .rows = ids.len }}, &ids, .last);
    try e.stream.synchronize();
}
