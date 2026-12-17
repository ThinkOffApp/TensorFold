//! TF_QWEN4_TG32 (bits, default 0): projections dispatched on threadgroups of one simdgroup (kernels/metal/qwen4/
//! tg32.metal), where an A18 Pro runs the same arithmetic about a third faster than on the maintained kernels'
//! threadgroups of 128 threads. The values are the maintained kernels', bit for bit.
//!   1  the 8-bit projections that tf_wo_mlx8_gemv_wide computes (TF_QWEN4_RESIDENT_Q8's matrices through
//!      Gpu.project: the head, the linear attention and attention inputs and outputs, the shared expert's down, and
//!      with TF_QWEN4_FUSED=0 the mixer's and the shared expert's other projections)
//!   2  the routed experts' 4-bit projections (metal_moe.zig's forms): qwen4_nvfp4_experts_fast becomes
//!      qwen4_nvfp4_experts_tg32, and TF_QWEN4_MOE_SERIAL's one-thread-a-column form
//!      qwen4_nvfp4_experts_serial_tg32, which keeps no threadgroup memory
//! Not covered: the fused kernels (hc_fused.metal keeps its threadgroups of 256), a projection whose column count
//! is not a multiple of 4, the grouped expert kernel (more than 10 slots: a prompt), and the BF16 projections.
const std = @import("std");
const wo = @import("core").weight_only;

pub fn bits() u32 {
    const S = struct {
        var value: ?u32 = null;
    };
    if (S.value == null) S.value = if (std.c.getenv("TF_QWEN4_TG32")) |raw| std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0 else 0;
    return S.value.?;
}

/// TF_QWEN4_TG32_MULTIROW=1 restores dispatching the 1-row GEMV on multi-row prefill (for A/B comparison).
/// Default off: rows > 1 fall through to the tiled 4-row prefill GEMM (tf_wo_mlx8_gemm_wide_4r).
fn allowMultiRow() bool {
    const S = struct {
        var value: ?bool = null;
    };
    if (S.value == null) S.value = if (std.c.getenv("TF_QWEN4_TG32_MULTIROW")) |raw| !std.mem.eql(u8, std.mem.span(raw), "0") else false;
    return S.value.?;
}

/// TF_QWEN4_GEMV4_LANES=1 (default 0): a one-row 4-bit projection (TF_QWEN4_RESIDENT_Q4) on qwen4_mlx4_gemv_lanes32,
/// _lanes8 or _lanes4 (the first whose lanes divide its 64-groups): a column's 64-group on one lane, from 16-byte code
/// loads, with qwen4_mlx4_gemv_tg32's values bit for bit (tests/qwen4/gemv4_bench_test.zig).
/// Tests set this to run both forms in one process.
pub var force_lanes: ?bool = null;
pub fn lanes() bool {
    if (force_lanes) |v| return v;
    const S = struct {
        var value: ?bool = null;
    };
    if (S.value == null) S.value = if (std.c.getenv("TF_QWEN4_GEMV4_LANES")) |raw| !std.mem.eql(u8, std.mem.span(raw), "0") else false;
    return S.value.?;
}

pub fn source(a: std.mem.Allocator) ![]u8 {
    const template = @embedFile("../../../kernels/metal/qwen4/tg32.metal");
    const marker = "// TF_WEIGHT_ONLY_HEADER";
    if (std.mem.count(u8, template, marker) != 1) return error.Qwen4Tg32Source;
    return std.mem.replaceOwned(u8, a, template, marker, @embedFile("../../../kernels/metal/core/weight_only.h"));
}

pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: metal.Buffer, offset: usize = 0, len: usize };
        device: metal.Device,
        mlx8: metal.Pipeline,
        /// The same values for two rows a threadgroup (a decode token and the token drafted after it).
        mlx8_r2: metal.Pipeline,
        /// Both for 4-bit codes (TF_QWEN4_RESIDENT_Q4).
        mlx4: metal.Pipeline,
        mlx4_r2: metal.Pipeline,
        /// qwen4_mlx4_gemv_lanes32, _lanes8, _lanes4 (TF_QWEN4_GEMV4_LANES).
        mlx4_lanes: [3]metal.Pipeline,
        /// Multi-row (2..8 rows) variants reading each weight once across verify rows.
        mlx4_lanes_mr: [3]metal.Pipeline,

        pub fn load(a: std.mem.Allocator, device: metal.Device) !Self {
            const text = try source(a);
            defer a.free(text);
            const lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const mlx8 = try metal.Pipeline.init(device, lib, "qwen4_mlx8_gemv_tg32", false);
            errdefer mlx8.deinit();
            if (mlx8.maxThreads() < 32 or mlx8.simdWidth() != 32) return error.Qwen4Tg32Threads;
            const mlx8_r2 = try metal.Pipeline.init(device, lib, "qwen4_mlx8_gemv_tg32_r2", false);
            errdefer mlx8_r2.deinit();
            if (mlx8_r2.maxThreads() < 32 or mlx8_r2.simdWidth() != 32) return error.Qwen4Tg32Threads;
            const mlx4 = try metal.Pipeline.init(device, lib, "qwen4_mlx4_gemv_tg32", false);
            errdefer mlx4.deinit();
            const mlx4_r2 = try metal.Pipeline.init(device, lib, "qwen4_mlx4_gemv_tg32_r2", false);
            errdefer mlx4_r2.deinit();
            if (mlx4.maxThreads() < 32 or mlx4.simdWidth() != 32 or mlx4_r2.maxThreads() < 32 or mlx4_r2.simdWidth() != 32) return error.Qwen4Tg32Threads;
            var four_lanes: [3]metal.Pipeline = undefined;
            var made: usize = 0;
            errdefer for (four_lanes[0..made]) |q| q.deinit();
            for ([_][:0]const u8{ "qwen4_mlx4_gemv_lanes32", "qwen4_mlx4_gemv_lanes8", "qwen4_mlx4_gemv_lanes4" }, 0..) |name, i| {
                four_lanes[i] = try metal.Pipeline.init(device, lib, name, false);
                made += 1;
                if (four_lanes[i].maxThreads() < 128 or four_lanes[i].simdWidth() != 32) return error.Qwen4Tg32Threads;
            }
            var four_lanes_mr: [3]metal.Pipeline = undefined;
            var made_mr: usize = 0;
            errdefer for (four_lanes_mr[0..made_mr]) |q| q.deinit();
            for ([_][:0]const u8{ "qwen4_mlx4_gemv_lanes32_mr", "qwen4_mlx4_gemv_lanes8_mr", "qwen4_mlx4_gemv_lanes4_mr" }, 0..) |name, i| {
                four_lanes_mr[i] = try metal.Pipeline.init(device, lib, name, false);
                made_mr += 1;
                if (four_lanes_mr[i].maxThreads() < 128 or four_lanes_mr[i].simdWidth() != 32) return error.Qwen4Tg32Threads;
            }
            return .{ .device = device, .mlx8 = mlx8, .mlx8_r2 = mlx8_r2, .mlx4 = mlx4, .mlx4_r2 = mlx4_r2, .mlx4_lanes = four_lanes, .mlx4_lanes_mr = four_lanes_mr };
        }

        pub fn deinit(k: *Self) void {
            for (k.mlx4_lanes_mr) |q| q.deinit();
            for (k.mlx4_lanes) |q| q.deinit();
            k.mlx4_r2.deinit();
            k.mlx4.deinit();
            k.mlx8_r2.deinit();
            k.mlx8.deinit();
            k.* = undefined;
        }

        fn range(k: *const Self, v: View) !wo.Range {
            if (v.buffer.deviceId() != k.device.id) return error.WeightOnlyContext;
            if (v.offset > v.buffer.length() or v.len > v.buffer.length() - v.offset) return error.WeightOnlyBuffer;
            return .{ .address = try std.math.add(usize, @intCast(v.buffer.gpuAddress()), v.offset), .len = v.len };
        }

        /// Encodes the projection on qwen4_mlx8_gemv_tg32 and returns true, or returns false with nothing encoded
        /// when the kernel does not take it (the caller then encodes the maintained kernel). The buffers are
        /// checked as the maintained encoder checks them. `pair`: two rows are a decode token and its drafted
        /// successor, which qwen4_mlx8_gemv_tg32_r2 takes (else two rows are a prompt's, as any other count).
        pub fn project(k: *const Self, enc: metal.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, pair: bool) !bool {
            const four = p.format == .mlx4;
            const mr = pair and four and p.rows >= 2 and p.rows <= 8 and lanes();
            const two = pair and p.rows == 2;
            if (p.rows != 1 and !two and !mr and !allowMultiRow()) return false;
            if ((p.format != .mlx8 and p.format != .mlx4) or p.group != 64 or p.scale_kind != .bf16 or @rem(p.k, 64) != 0 or @rem(p.n, 4) != 0) return false;
            if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
            const views = [_]View{ x, w, s, b, out };
            var ranges: [5]wo.Range = undefined;
            for (views, &ranges) |v, *r| r.* = try k.range(v);
            try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
            for ([_]usize{ 0, 2, 3, 4 }) |i| if (ranges[i].address % 2 != 0) return false;
            if (four and (p.rows == 1 or mr) and lanes()) {
                // lanes 32, 8, 4: the first that divides the 64-groups, with n a multiple of its columns a threadgroup
                const groups: usize = @intCast(@divExact(p.k, 64));
                const n: usize = @intCast(p.n);
                const pipes = if (mr) k.mlx4_lanes_mr else k.mlx4_lanes;
                for ([_]usize{ 32, 8, 4 }, pipes) |l, pipe| {
                    if (groups % l != 0 or n % (128 / l) != 0 or ranges[1].address % 16 != 0 or ranges[0].address % 16 != 0) continue;
                    enc.setPipeline(pipe);
                    for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                    enc.setBytes(std.mem.asBytes(&p), 5);
                    enc.dispatchGroups(metal.Size.of(n / (128 / l), 1, 1), metal.Size.of(128, 1, 1));
                    enc.barrier();
                    return true;
                }
                if (mr and !two and !allowMultiRow()) return false;
            }
            enc.setPipeline(if (two) (if (four) k.mlx4_r2 else k.mlx8_r2) else if (four) k.mlx4 else k.mlx8);
            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
            enc.setBytes(std.mem.asBytes(&p), 5);
            enc.dispatchGroups(metal.Size.of(@as(usize, @intCast(p.n)) / 4, if (two) 1 else @intCast(p.rows), 1), metal.Size.of(32, 1, 1));
            enc.barrier();
            return true;
        }
    };
}
