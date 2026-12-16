//! Metal indexed NVFP4 expert kernel (with optional FSR pool-slot indirection) + CUDA-exact Qwen4 route/combine.
const std = @import("std");

pub const ExpertsArgs = extern struct {
    slots: i32,
    n: i32,
    k: i32,
    group: i32,
    repeat: i32,
    use_map: i32,
    use_gs_buf: i32,
    pad0: i32 = 0,
    w_stride_bytes: u64,
    s_stride_bytes: u64,
    global_scale: f32 = 1.0,
    pad1: i32 = 0,
};

pub const RouteArgs = extern struct {
    experts: i32,
    topk: i32,
    ld: i32,
    has_shared_gate: i32,
};

pub const CombineArgs = extern struct {
    hidden: i32,
    topk: i32,
    shared_in_out: i32,
    pad: i32 = 0,
};

pub const unmapped_slot: u32 = 0xffff_ffff;

pub fn source(a: std.mem.Allocator) ![]u8 {
    const header = @embedFile("../../../kernels/metal/core/weight_only.h");
    const template = @embedFile("../../../kernels/metal/qwen4/moe_nvfp4.metal");
    const marker = "// TF_WEIGHT_ONLY_HEADER";
    if (std.mem.count(u8, template, marker) != 1) return error.Qwen4MoeSourceMarker;
    return std.mem.replaceOwned(u8, a, template, marker, header);
}

pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const Buf = struct { buffer: metal.Buffer, offset: usize = 0 };

        const max_group_slots: i32 = 512;
        const group_header_bytes: usize = 16;
        const group_task_bytes: usize = 32;
        const group_buf_bytes: usize = group_header_bytes + @as(usize, @intCast(max_group_slots)) * group_task_bytes;

        device: metal.Device,
        experts: metal.Pipeline,
        experts_fast: metal.Pipeline,
        group_slots: metal.Pipeline,
        experts_grouped: metal.Pipeline,
        group_buf: metal.Buffer,
        route: metal.Pipeline,
        combine: metal.Pipeline,

        pub fn load(a: std.mem.Allocator, device: metal.Device) !Self {
            const text = try source(a);
            defer a.free(text);
            const lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const experts = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts", false);
            errdefer experts.deinit();
            const experts_fast = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_fast", false);
            errdefer experts_fast.deinit();
            const group_slots = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_group_slots", false);
            errdefer group_slots.deinit();
            const experts_grouped = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_grouped", false);
            errdefer experts_grouped.deinit();
            const group_buf = try device.buffer(group_buf_bytes, metal.ResourceOptions.private);
            errdefer group_buf.deinit();
            const route = try metal.Pipeline.init(device, lib, "qwen4_route", false);
            errdefer route.deinit();
            const combine = try metal.Pipeline.init(device, lib, "qwen4_combine", false);
            errdefer combine.deinit();
            if (experts.maxThreads() < 128 or experts.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (experts_fast.maxThreads() < 128 or experts_fast.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (group_slots.maxThreads() < 256 or experts_grouped.maxThreads() < 128 or experts_grouped.simdWidth() != 32) return error.Qwen4MoeThreads;
            return .{
                .device = device,
                .experts = experts,
                .experts_fast = experts_fast,
                .group_slots = group_slots,
                .experts_grouped = experts_grouped,
                .group_buf = group_buf,
                .route = route,
                .combine = combine,
            };
        }

        pub fn deinit(self: *Self) void {
            self.combine.deinit();
            self.route.deinit();
            self.group_buf.deinit();
            self.experts_grouped.deinit();
            self.group_slots.deinit();
            self.experts_fast.deinit();
            self.experts.deinit();
            self.* = undefined;
        }

        /// Indexed NVFP4 expert projection: slot i reads expert `ids[i]` (mapped via `slot_map` if `use_map != 0`)
        /// on input row `i / repeat`, bit-exact with `tf_weight_only_projection` at format=4.
        pub fn encodeExperts(
            self: *const Self,
            e: metal.ComputeEncoder,
            x: Buf,
            w: Buf,
            s: Buf,
            global_scales: Buf,
            ids: Buf,
            slot_map: Buf,
            out: Buf,
            args: ExpertsArgs,
        ) !void {
            if (args.slots <= 0 or args.n <= 0 or args.k <= 0 or args.group <= 0 or args.repeat <= 0) return error.InvalidQwen4MoeArgs;
            if (@rem(args.k, 16) != 0) return error.InvalidQwen4MoeArgs;
            const use_fast = args.group == 64 and @rem(args.k, 64) == 0 and blk: {
                const raw = std.c.getenv("TF_QWEN4_MOE_FAST");
                break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else true;
            };
            const use_grouped = use_fast and args.slots > 10 and args.slots <= max_group_slots and blk: {
                const raw = std.c.getenv("TF_QWEN4_MOE_GROUPED");
                break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else true;
            };
            if (use_grouped) {
                e.setPipeline(self.group_slots);
                e.setBuffer(ids.buffer, ids.offset, 0);
                e.setBuffer(slot_map.buffer, slot_map.offset, 1);
                e.setBuffer(self.group_buf, 0, 2);
                e.setBuffer(self.group_buf, group_header_bytes, 3);
                e.setBytes(std.mem.asBytes(&args), 4);
                e.dispatchGroups(metal.Size.of(1, 1, 1), metal.Size.of(256, 1, 1));
                e.barrier();

                e.setPipeline(self.experts_grouped);
                e.setBuffer(x.buffer, x.offset, 0);
                e.setBuffer(w.buffer, w.offset, 1);
                e.setBuffer(s.buffer, s.offset, 2);
                e.setBuffer(global_scales.buffer, global_scales.offset, 3);
                e.setBuffer(self.group_buf, 0, 4);
                e.setBuffer(self.group_buf, group_header_bytes, 5);
                e.setBuffer(out.buffer, out.offset, 6);
                e.setBytes(std.mem.asBytes(&args), 7);
                const gx: usize = @intCast(@divTrunc(args.n + 15, 16));
                const gy: usize = @intCast(args.slots);
                e.dispatchGroups(metal.Size.of(gx, gy, 1), metal.Size.of(128, 1, 1));
                return;
            }
            e.setPipeline(if (use_fast) self.experts_fast else self.experts);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w.buffer, w.offset, 1);
            e.setBuffer(s.buffer, s.offset, 2);
            e.setBuffer(global_scales.buffer, global_scales.offset, 3);
            e.setBuffer(ids.buffer, ids.offset, 4);
            e.setBuffer(slot_map.buffer, slot_map.offset, 5);
            e.setBuffer(out.buffer, out.offset, 6);
            e.setBytes(std.mem.asBytes(&args), 7);
            const gx: usize = if (use_fast) @intCast(@divTrunc(args.n + 15, 16)) else @intCast(@divTrunc(args.n + 3, 4));
            const gy: usize = @intCast(args.slots);
            e.dispatchGroups(metal.Size.of(gx, gy, 1), metal.Size.of(128, 1, 1));
        }

        /// CUDA route_rows.cu exact parity: fp32 logits [rows, ld], top-k softmax only, single bf16 round.
        pub fn encodeRoute(
            self: *const Self,
            e: metal.ComputeEncoder,
            logits: Buf,
            pick: Buf,
            weight: Buf,
            rows: usize,
            args: RouteArgs,
        ) !void {
            if (rows == 0 or args.experts <= 0 or args.experts > 1024 or args.topk <= 0 or args.topk > 16) return error.InvalidQwen4MoeArgs;
            e.setPipeline(self.route);
            e.setBuffer(logits.buffer, logits.offset, 0);
            e.setBuffer(pick.buffer, pick.offset, 1);
            e.setBuffer(weight.buffer, weight.offset, 2);
            e.setBytes(std.mem.asBytes(&args), 3);
            const tg: usize = @max(@as(usize, 32), (@as(usize, @intCast(args.experts)) + 31) / 32 * 32);
            e.dispatchGroups(metal.Size.of(rows, 1, 1), metal.Size.of(tg, 1, 1));
        }

        /// CUDA flashnext_hc.cu exact parity: fp32 FMA chain 0..topk ascending, shared last, single bf16 round.
        pub fn encodeCombine(
            self: *const Self,
            e: metal.ComputeEncoder,
            y: Buf,
            weight: Buf,
            out: Buf,
            rows: usize,
            args: CombineArgs,
        ) !void {
            if (rows == 0 or args.hidden <= 0 or args.topk <= 0) return error.InvalidQwen4MoeArgs;
            e.setPipeline(self.combine);
            e.setBuffer(y.buffer, y.offset, 0);
            e.setBuffer(weight.buffer, weight.offset, 1);
            e.setBuffer(out.buffer, out.offset, 2);
            e.setBytes(std.mem.asBytes(&args), 3);
            const hidden: usize = @intCast(args.hidden);
            e.dispatchThreads(metal.Size.of(hidden, rows, 1), metal.Size.of(@min(hidden, 256), 1, 1));
        }
    };
}
